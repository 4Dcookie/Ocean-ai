"""1차 모델의 채점 기록용. 지금은 두 모델을 함께 채점하는 compare.py를 쓴다.
확신도 기준은 검증 사진에서 정한다."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from fishdet import DATA, OUT, counts_at, load_photo, load_records, load_trained, predict, summary

torch.cuda.set_per_process_memory_fraction(0.2)
model, ck = load_trained()

def run(records):
    with ThreadPoolExecutor(8) as ex:
        return [predict(model, p) for p in ex.map(load_photo, [DATA / r["image"] for r in records])]

val, test = load_records("val"), load_records("test")
pv, pt = run(val), run(test)
# 기준은 검증 사진에서만 고른다. TEST를 보고 고르면 점수가 부풀려진다.
conf = max(np.arange(0.1, 0.96, 0.05).round(2), key=lambda c: counts_at(pv, val, c)["f1"])
res = {"epoch": ck["epoch"], "conf": float(conf), "val": {**summary(pv, val), **counts_at(pv, val, conf)},
       "test": {**summary(pt, test), **counts_at(pt, test, conf)}}

# 크기별로 얼마나 찾았는지 (사진 넓이 대비 물고기 픽셀 비율)
size = {"small (<0.3%)": [0, 0], "medium (0.3-3%)": [0, 0], "large (>3%)": [0, 0]}
from torchvision.ops import box_iou
empty = [0, 0]
for (b, s), r in zip(pt, test):
    k = s >= conf
    if not r["boxes"] and not r["ignore"]:
        empty[1] += 1; empty[0] += int(k.sum() > 0)
    for t, a in zip(r["boxes"], r["area"]):
        q = a / (r["size"][0] * r["size"][1])
        name = list(size)[0 if q < 0.003 else 1 if q < 0.03 else 2]
        size[name][1] += 1
        if k.sum() and box_iou(b[k], torch.tensor([t], dtype=torch.float32)).max() >= 0.5:
            size[name][0] += 1
res["test_found_by_size"] = {k: {"found": f, "total": n} for k, (f, n) in size.items()}
res["test_empty_photos"] = {"false_alarm": empty[0], "total": empty[1]}
(OUT / "metrics.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
torch.save([{"boxes": b, "scores": s} for b, s in pt], OUT / "test_predictions.pt")
print(json.dumps(res, indent=2, ensure_ascii=False))
