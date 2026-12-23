"""겹친 물고기 학습용: 물고기를 오려 다른 물고기 위에 일부 겹치게 붙인다."""
import json
import numpy as np
from PIL import Image, ImageFilter
from fishdet import DATA, OUT, load_photo


def inst_path(r):
    return OUT / "instances" / (r["image"].replace("/", "_").replace(".jpg", ".png"))


def load_inst(r):
    return np.array(Image.open(inst_path(r)))


def solidity(m):
    """넓이 / 볼록 껍질 넓이. 한 마리는 대체로 높고 여러 마리 덩어리는 낮다."""
    y, x = np.nonzero(m)
    pts = sorted({p for r in np.unique(y) for p in ((int(x[y == r].min()), int(r)), (int(x[y == r].max()) + 1, int(r)))})
    def half(ps):
        h = []
        for p in ps:
            while len(h) > 1 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(p)
        return h[:-1]
    h = np.array(half(pts) + half(pts[::-1]), float)
    if len(h) < 3:
        return 0.0
    a, b = h, np.roll(h, -1, 0)
    return len(y) / max(abs((a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1]).sum()) / 2, 1)


def cutout(photo, inst, i, box):
    x1, y1, x2, y2 = box
    rgba = photo.crop(box).convert("RGBA")
    rgba.putalpha(Image.fromarray(((inst[y1:y2, x1:x2] == i) * 255).astype(np.uint8)))
    return rgba


def jitter(cut, long_side, rng, flip):
    k = long_side / max(cut.size)
    c = cut.resize((max(4, round(cut.width * k)), max(4, round(cut.height * k))), Image.BILINEAR)
    if flip:
        c = c.transpose(Image.FLIP_LEFT_RIGHT)
    return c.rotate(float(rng.uniform(-15, 15)), expand=True, resample=Image.BILINEAR)


def paste(photo, inst, cut, x, y, new_id, min_visible=0.45):
    """(x, y)에 붙인다. 가려진 물고기가 너무 조금 남거나 화면 밖이 많으면 붙이지 않는다."""
    a = np.array(cut)[..., 3] > 127
    H, W = inst.shape
    X1, Y1, X2, Y2 = max(x, 0), max(y, 0), min(x + cut.width, W), min(y + cut.height, H)
    if X2 <= X1 or Y2 <= Y1:
        return False
    m = a[Y1 - y:Y2 - y, X1 - x:X2 - x]
    if m.sum() < 0.6 * a.sum() or m.sum() < 60:
        return False
    region = inst[Y1:Y2, X1:X2]
    for i in np.unique(region[m]):
        if i and (region[m] == i).sum() > (1 - min_visible) * (inst == i).sum():
            return False
    soft = cut.getchannel("A").filter(ImageFilter.GaussianBlur(0.8))
    photo.paste(cut.convert("RGB"), (x, y), soft)
    region[m] = new_id
    return True


def side_by_side(photo, inst, base_id, cut, rng, new_id, scale=(0.7, 1.3)):
    """base_id 물고기와 일부 겹치는 자리를 찾아 붙인다."""
    ys, xs = np.nonzero(inst == base_id)
    if not len(ys):
        return False
    bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    c = jitter(cut, max(bw, bh) * rng.uniform(*scale), rng, rng.random() < 0.3)
    cx, cy = xs.mean(), ys.mean()
    m = np.array(c)[..., 3] > 127
    for _ in range(12):
        t, f = rng.uniform(0, 2 * np.pi), rng.uniform(0.35, 0.95)
        x = int(cx + np.cos(t) * f * (bw + c.width) / 2 - c.width / 2)
        y = int(cy + np.sin(t) * f * (bh + c.height) / 2 - c.height / 2)
        X1, Y1, X2, Y2 = max(x, 0), max(y, 0), min(x + c.width, inst.shape[1]), min(y + c.height, inst.shape[0])
        if X2 <= X1 or Y2 <= Y1:
            continue
        hit = ((inst[Y1:Y2, X1:X2] == base_id) & m[Y1 - y:Y2 - y, X1 - x:X2 - x]).sum()
        if hit >= 0.03 * min(len(ys), m.sum()) and paste(photo, inst, c, x, y, new_id):
            return True
    return False


def boxes_of(inst, ids):
    out = []
    for i in ids:
        y, x = np.nonzero(inst == i)
        if len(y):
            out.append([int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1])
    return out


class Bank:
    def __init__(self, name):
        self.items = json.loads((OUT / "cutouts.json").read_text())[name]

    def pick(self, rng):
        c = self.items[int(rng.integers(len(self.items)))]
        r = {"image": c["image"]}
        return cutout(load_photo(DATA / r["image"]), load_inst(r), c["id"], c["box"])


def add_overlaps(photo, record, bank, rng, groups=None):
    """사진에 겹친 물고기를 추가하고 (사진, 상자들, 새로 만든 쌍의 상자들)을 돌려준다."""
    photo, inst = photo.copy(), load_inst(record).astype(np.int32)
    H, W = inst.shape
    ids = [int(i) for i in np.unique(inst) if i]
    nxt, pairs = max(ids, default=0) + 1, []
    for _ in range(groups or int(rng.integers(1, 4))):
        cut = bank.pick(rng)
        large = [i for i, b in zip(ids, boxes_of(inst, ids)) if max(b[2] - b[0], b[3] - b[1]) >= 40]
        if large and groups is None and rng.random() < 0.5:
            base = int(rng.choice(large))                       # 원래 있던 물고기 옆에
        else:
            c = jitter(cut, max(H, W) * rng.uniform(0.08, 0.35), rng, rng.random() < 0.5)
            if c.width >= W or c.height >= H or not paste(photo, inst, c, int(rng.integers(0, W - c.width)),
                                                          int(rng.integers(0, H - c.height)), nxt):
                continue
            base = nxt; ids.append(nxt); nxt += 1
        other = cut if rng.random() < 0.6 else bank.pick(rng)   # 무리는 같은 종이 많다
        if side_by_side(photo, inst, base, other, rng, nxt):
            ids.append(nxt); pairs.append((base, nxt)); nxt += 1
    return photo, boxes_of(inst, ids), [boxes_of(inst, p) for p in pairs]
