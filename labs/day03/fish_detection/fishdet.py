"""어류 위치 탐지 공통 함수: 마스크→상자 변환, 데이터셋, 모델, 채점, 예측."""
from pathlib import Path
import json

import numpy as np
import torch
from PIL import Image, ImageFilter, ImageOps
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import box_iou, nms
from torchvision.transforms.v2 import functional as F

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "SUIM"
OUT = ROOT / "outputs"
FISH = 6                 # 마스크에서 어류·척추동물(FV)의 번호
MIN_AREA_RATIO = 0.0003  # 사진 넓이의 0.03%보다 작은 덩어리는 잡티로 보고 '무시'로 표시


def _runs(hit):
    """가로로 이어진 구간과, 구간마다 속한 덩어리의 대표 번호를 구한다."""
    hit = np.pad(hit.astype(np.int8), ((0, 0), (1, 1)))
    step = np.diff(hit, axis=1)
    ys, x1 = np.nonzero(step == 1)     # 가로로 이어진 구간의 시작
    _, x2 = np.nonzero(step == -1)     # 구간의 끝(포함하지 않음)
    parent = list(range(len(ys)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = np.searchsorted(ys, np.arange(hit.shape[0] + 1))
    for y in range(1, hit.shape[0]):
        i, i_end, j, j_end = first[y - 1], first[y], first[y], first[y + 1]
        while i < i_end and j < j_end:
            if x1[i] <= x2[j] and x1[j] <= x2[i]:   # 대각선으로 닿아도 같은 덩어리
                parent[find(j)] = find(i)
            if x2[i] < x2[j]:
                i += 1
            else:
                j += 1
    return ys, x1, x2, np.array([find(k) for k in range(len(ys))], dtype=np.int64)


def label_components(hit):
    """이어진 덩어리마다 1, 2, ...로 번호를 매긴 그림과 덩어리 개수."""
    ys, x1, x2, root = _runs(hit)
    ids = np.unique(root, return_inverse=True)[1] + 1 if len(root) else root
    lab = np.zeros(hit.shape, np.int32)
    for y, a, b, i in zip(ys, x1, x2, ids):
        lab[y, a:b] = i
    return lab, int(ids.max()) if len(ids) else 0


def mask_to_boxes(mask, target=FISH):
    """이어진 픽셀 덩어리(8방향)마다 [x1, y1, x2, y2]와 넓이를 돌려준다."""
    ys, x1, x2, root = _runs(mask == target)
    groups = {}
    for k in range(len(ys)):
        r = root[k]
        g = groups.setdefault(r, [x1[k], ys[k], x2[k], ys[k] + 1, 0])
        g[0] = min(g[0], x1[k]); g[1] = min(g[1], ys[k])
        g[2] = max(g[2], x2[k]); g[3] = max(g[3], ys[k] + 1)
        g[4] += x2[k] - x1[k]
    arr = np.array(list(groups.values()), dtype=np.int64).reshape(-1, 5)
    return arr[:, :4], arr[:, 4]


def load_photo(path):
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


class FishDataset(torch.utils.data.Dataset):
    def __init__(self, records, augment=False, overlap=0.0):
        self.records, self.augment, self.overlap = records, augment, overlap
        self.bank = None
        if overlap:
            from overlap import Bank
            self.bank = Bank("train")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        photo, found = load_photo(DATA / r["image"]), r["boxes"]
        if self.bank and torch.rand(1) < self.overlap:
            from overlap import add_overlaps
            rng = np.random.default_rng(int(torch.randint(2**31, (1,))))
            photo, found, _ = add_overlaps(photo, r, self.bank, rng)
        img = F.to_dtype(F.to_image(photo), torch.float32, scale=True)
        boxes = torch.tensor(found, dtype=torch.float32).reshape(-1, 4)
        if self.augment:
            if torch.rand(1) < 0.5:
                w = img.shape[-1]
                img = F.horizontal_flip(img)
                boxes = torch.stack([w - boxes[:, 2], boxes[:, 1], w - boxes[:, 0], boxes[:, 3]], 1)
            # 물빛과 밝기가 다른 사진에도 견디도록 색을 조금씩 바꾼다.
            f = lambda s: float(1 + (torch.rand(1) * 2 - 1) * s)
            img = F.adjust_brightness(img, f(0.3))
            img = F.adjust_contrast(img, f(0.3))
            img = F.adjust_saturation(img, f(0.3))
            img = F.adjust_hue(img, float((torch.rand(1) * 2 - 1) * 0.03))
        return img, {"boxes": boxes, "labels": torch.ones(len(boxes), dtype=torch.int64)}


def collate(batch):
    return tuple(zip(*batch))


def build_model(pretrained=True):
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1 if pretrained else None
    model = fasterrcnn_resnet50_fpn_v2(weights=weights, weights_backbone=None)
    dim = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(dim, 2)  # 배경, 어류
    return model


def load_records(split, version=1):
    """version 1: 덩어리마다 상자 하나, version 2: 맞닿은 물고기를 나눈 정답."""
    return json.loads((OUT / ("boxes.json" if version == 1 else "boxes_v2.json")).read_text())[split]


def load_trained(path=None, device="cuda"):
    ck = torch.load(path or OUT / "best_model.pt", map_location="cpu", weights_only=True)
    model = build_model(pretrained=False)
    model.load_state_dict(ck["model"])
    model.roi_heads.nms_thresh = 0.6    # 겹친 물고기의 후보를 남겨 두고 select_boxes에서 정리한다
    return model.to(device).eval(), ck


@torch.inference_mode()
def predict(model, photo, device="cuda"):
    """사진 한 장 → (상자 N×4, 확신도 N). 확신도가 높은 순서."""
    img = F.to_dtype(F.to_image(photo), torch.float32, scale=True).to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
        out = model([img])[0]
    return out["boxes"].float().cpu(), out["scores"].float().cpu()


def match(boxes, truth, ignore, thr):
    """확신도 순 예측을 정답과 1:1로 짝짓는다. 1=맞음, 0=틀림, -1=채점 제외."""
    result = np.zeros(len(boxes), dtype=int)
    used = np.zeros(len(truth), dtype=bool)
    iou = box_iou(boxes, truth).numpy() if len(truth) and len(boxes) else np.zeros((len(boxes), len(truth)))
    if len(ignore) and len(boxes):
        # 작아서 제외한 덩어리를 찾아낸 예측은 틀렸다고 하지 않는다.
        ig = box_iou(boxes, ignore).max(1).values.numpy()
    else:
        ig = np.zeros(len(boxes))
    for i in range(len(boxes)):
        cand = np.where(used, -1, iou[i]) if len(truth) else np.array([])
        if len(cand) and cand.max() >= thr:
            used[cand.argmax()] = True
            result[i] = 1
        elif ig[i] >= thr:
            result[i] = -1
    return result


def average_precision(preds, records, thr=0.5):
    """COCO와 같은 101점 보간 AP. preds는 사진 순서대로 (boxes, scores)."""
    scores, hits, total = [], [], 0
    for (b, s), r in zip(preds, records):
        t = torch.tensor(r["boxes"], dtype=torch.float32).reshape(-1, 4)
        g = torch.tensor(r["ignore"], dtype=torch.float32).reshape(-1, 4)
        m = match(b, t, g, thr)
        scores.append(s.numpy()[m >= 0]); hits.append(m[m >= 0]); total += len(t)
    s, h = np.concatenate(scores), np.concatenate(hits)
    h = h[np.argsort(-s, kind="stable")]
    tp = np.cumsum(h)
    recall, precision = tp / total, tp / np.arange(1, len(h) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    idx = np.searchsorted(recall, np.linspace(0, 1, 101), side="left")
    ap = np.mean([envelope[i] if i < len(envelope) else 0.0 for i in idx])
    return float(ap), recall, precision


def summary(preds, records):
    aps = {t: average_precision(preds, records, t)[0] for t in np.arange(0.5, 0.96, 0.05).round(2)}
    return {"AP50": aps[0.5], "AP75": aps[0.75], "AP50_95": float(np.mean(list(aps.values())))}


def counts_at(preds, records, conf, thr=0.5):
    """확신도 conf 이상만 남겼을 때의 맞음·틀림·놓침."""
    tp = fp = total = 0
    for (b, s), r in zip(preds, records):
        keep = s >= conf
        t = torch.tensor(r["boxes"], dtype=torch.float32).reshape(-1, 4)
        g = torch.tensor(r["ignore"], dtype=torch.float32).reshape(-1, 4)
        m = match(b[keep], t, g, thr)
        tp += int((m == 1).sum()); fp += int((m == 0).sum()); total += len(t)
    p, q = tp / max(tp + fp, 1), tp / max(total, 1)
    return {"conf": float(conf), "correct": tp, "wrong": fp, "missed": total - tp,
            "precision": p, "recall": q, "f1": 2 * p * q / max(p + q, 1e-9)}


SMALL_SIDE = 50   # 긴 변이 이보다 짧으면 확대해도 알아보기 어렵다


def crop_fish(photo, box, side=640, pad=0.15):
    """상자 둘레에 여백을 조금 두고 잘라 긴 변이 side가 되도록 크기를 맞춘다."""
    x1, y1, x2, y2 = box
    p = pad * max(x2 - x1, y2 - y1)
    c = photo.crop((int(max(0, x1 - p)), int(max(0, y1 - p)),
                    int(np.ceil(min(photo.width, x2 + p))), int(np.ceil(min(photo.height, y2 + p)))))
    k = side / max(c.size)
    return c.resize((max(1, round(c.width * k)), max(1, round(c.height * k))), Image.LANCZOS)


def enhance(crop, strength=0.5):
    """물빛 줄이기 → 대비 높이기 → 무늬 강조 → 윤곽 강조. strength 0이면 원본 그대로, 1이면 가장 강하게."""
    a = np.asarray(crop, dtype=np.float32) / 255
    mean = a.mean((0, 1))
    tint = np.clip(mean.mean() / np.maximum(mean, 0.02), 0.7, 1.6)
    b = a * (1 + 0.6 * (tint - 1))
    y = b.mean(-1)
    lo, hi = np.percentile(y, [1, 99])
    y2 = np.clip((y - lo) / max(hi - lo, 0.4), 0, 1)       # 대비를 최대 2.5배까지만 높인다
    b = b + (y2 - y)[..., None]                            # 밝기만 바꿔 색이 과하게 진해지지 않게 한다
    mixed = np.clip(a + strength * (b - a), 0, 1)
    out = Image.fromarray((mixed * 255).round().astype(np.uint8))
    side = max(out.size)     # 확대한 크기에 맞춰 강조할 무늬의 굵기를 정한다
    out = out.filter(ImageFilter.UnsharpMask(radius=side / 25, percent=round(70 * strength), threshold=0))
    return out.filter(ImageFilter.UnsharpMask(radius=side / 200, percent=round(120 * strength), threshold=3))


def select_boxes(boxes, scores, conf, low=0.6, inside=0.85, apart=0.4, cover=0.7):
    """확신도 conf 이상인 상자를 고르되, 여러 마리를 한꺼번에 감싼 상자는 개별 상자로 바꾼다.

    큰 상자 안에 서로 거의 겹치지 않는 상자(확신도 low 이상)가 둘 이상 있고 그것들이 큰 상자를
    대부분 채우면, 큰 상자를 지우고 안쪽 상자들을 남긴다. 그다음 남은 중복을 지운다(NMS).
    """
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep, gone = scores >= conf, torch.zeros(len(boxes), dtype=torch.bool)
    iou = box_iou(boxes, boxes)
    for i in torch.argsort(-area).tolist():
        if not keep[i]:
            continue
        b = boxes[i]
        lt, rb = torch.maximum(boxes[:, :2], b[:2]), torch.minimum(boxes[:, 2:], b[2:])
        part = (rb - lt).clamp(min=0).prod(1)
        inner = (scores >= low) & ~gone & (part >= inside * area) & (area < 0.8 * area[i])
        inner[i] = False
        chosen = []
        for j in torch.nonzero(inner).flatten().tolist():      # 이미 확신도 순서
            if all(iou[j, q] < apart for q in chosen):
                chosen.append(j)
        if len(chosen) < 2:
            continue
        g = torch.zeros(48, 48, dtype=torch.bool)              # 안쪽 상자들이 큰 상자를 채우는 정도
        for q in boxes[chosen]:
            x1, y1, x2, y2 = ((q - b[[0, 1, 0, 1]]) / (b[[2, 3, 2, 3]] - b[[0, 1, 0, 1]]) * 48).round().clamp(0, 48).int().tolist()
            g[y1:y2, x1:x2] = True
        if g.float().mean() >= cover:
            keep[i], gone[i] = False, True
            keep[chosen] = True
    boxes, scores = boxes[keep], scores[keep]
    k = nms(boxes, scores, 0.5)
    return boxes[k], scores[k]


def remove_noise(photo, radius=2, sigma=1.5, tone=0.08):
    """윤곽은 남기고 거친 자국을 줄인다(bilateral). 보는 용도로만 쓴다: 탐지 전에 쓰면 정확도가 떨어졌다."""
    a = np.asarray(photo, dtype=np.float32) / 255
    p = np.pad(a, ((radius, radius), (radius, radius), (0, 0)), mode="edge")
    total, weight = np.zeros_like(a), np.zeros(a.shape[:2] + (1,), np.float32)
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            q = p[dy:dy + a.shape[0], dx:dx + a.shape[1]]
            near = ((dy - radius) ** 2 + (dx - radius) ** 2) / (2 * sigma ** 2)
            k = np.exp(-((q - a) ** 2).mean(-1, keepdims=True) / (2 * tone ** 2) - near)
            total += k * q; weight += k
    return Image.fromarray((total / weight * 255).round().astype(np.uint8))
