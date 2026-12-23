"""이전 모델(v1)과 새 모델(v2)을 같은 문제로 비교한다. 확신도 기준은 각 모델의 검증 사진에서 고른다."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from torchvision.ops import box_iou, nms
from fishdet import DATA, OUT, counts_at, load_photo, load_records, load_trained, predict, select_boxes, summary
from overlap import Bank, add_overlaps

torch.cuda.set_per_process_memory_fraction(0.2)
val, test = load_records("val", 2), load_records("test", 2)
pool = ThreadPoolExecutor(8)
photos = {k: list(pool.map(load_photo, [DATA / r["image"] for r in rs])) for k, rs in [("val", val), ("test", test)]}

# 겹친 쌍 시험: TEST 사진과 TEST 물고기만으로 만든다. 학습에 쓴 물고기는 들어가지 않는다.
bank = Bank("test")
def scene(n):
    rng = np.random.default_rng(1000 + n)
    i = int(rng.integers(len(test)))
    im, _, pairs = add_overlaps(photos["test"][i], test[i], bank, rng, groups=1)
    return im, pairs
made = [(im, p) for im, ps in pool.map(scene, range(150)) for p in ps]
touching = [(photos["test"][i], g) for i, r in enumerate(test) for g in r["touching"]]

def separated(boxes, group):
    """묶음 안의 물고기마다 서로 다른 상자가 하나씩 있으면 성공."""
    if len(boxes) < len(group):
        return False
    iou = box_iou(torch.tensor(group, dtype=torch.float32), boxes)
    used = set()
    for row in iou:
        j = next((int(j) for j in row.argsort(descending=True) if int(j) not in used), None)
        if j is None or row[j] < 0.5:
            return False
        used.add(j)
    return True

def plain(p, c):
    """이전 방식: 확신도로 거르고 중복만 지운다."""
    b, s = p[0][p[1] >= c], p[1][p[1] >= c]
    k = nms(b, s, 0.5)
    return b[k], s[k]

result = {}
for name, path, choose in [("v1", OUT / "best_model.pt", plain), ("v2", OUT / "v2" / "best_model.pt", lambda p, c: select_boxes(*p, c))]:
    model, ck = load_trained(path)
    raw = {k: [predict(model, im) for im in photos[k]] for k in photos}
    grid = np.arange(0.3, 0.96, 0.05).round(2)
    conf = float(max(grid, key=lambda c: counts_at([choose(p, c) for p in raw["val"]], val, 0)["f1"]))
    final = [choose(p, conf) for p in raw["test"]]
    empty = [len(b) > 0 for (b, _), r in zip(final, test) if not r["boxes"] and not r["ignore"]]
    size = {"small": [0, 0], "medium": [0, 0], "large": [0, 0]}
    for (b, _), r in zip(final, test):
        for t, a in zip(r["boxes"], r["area"]):
            q = a / (r["size"][0] * r["size"][1])
            z = size["small" if q < 0.003 else "medium" if q < 0.03 else "large"]
            z[1] += 1; z[0] += int(len(b) > 0 and float(box_iou(torch.tensor([t], dtype=torch.float32), b).max()) >= 0.5)
    result[name] = {
        "epoch": ck["epoch"], **summary([plain(p, 0) for p in raw["test"]], test), **counts_at(final, test, 0), "conf": conf,
        "made_pairs": [sum(separated(choose(predict(model, im), conf)[0], g) for im, g in made), len(made)],
        "touching": [sum(separated(choose(predict(model, im), conf)[0], g) for im, g in touching), len(touching)],
        "false_alarm_photos": [sum(empty), len(empty)], "size": size}
(OUT / "v2" / "compare.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
for k, v in result.items():
    print(k, {a: round(b, 3) if isinstance(b, float) else b for a, b in v.items()})
