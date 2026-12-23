"""TEST에서 틀린 상자가 무엇 위에 그려졌는지 센다. 사용법: python false_alarms.py v2"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import json
from collections import Counter
import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision.ops import box_iou, nms
from fishdet import DATA, OUT, crop_fish, load_photo, load_records, load_trained, match, predict, select_boxes

NAMES = ["물(배경)", "다이버", "수중 식물", "난파선", "로봇·장비", "산호초", "어류", "해저·암석"]
torch.cuda.set_per_process_memory_fraction(0.15)
run = sys.argv[1] if len(sys.argv) > 1 else "v2"
model, _ = load_trained(OUT / "best_model.pt" if run == "v1" else OUT / run / "best_model.pt")
cmp = json.loads((OUT / "v2" / "compare.json").read_text())[run]
def choose(b, s, c):
    if run != "v1":
        return select_boxes(b, s, c)
    b, s = b[s >= c], s[s >= c]
    k = nms(b, s, 0.5)
    return b[k], s[k]

test, why, sheet, table = load_records("test", 2), Counter(), [], {}
for r in test:
    photo = load_photo(DATA / r["image"])
    b, s = predict(model, photo)
    mask = np.array(Image.open(DATA / r["image"].replace("images", "masks").replace(".jpg", ".bmp")))
    t = torch.tensor(r["boxes"], dtype=torch.float32).reshape(-1, 4); g = torch.tensor(r["ignore"], dtype=torch.float32).reshape(-1, 4)
    for c in (cmp["conf"], 0.9, 0.95):
        bb, ss = choose(b, s, c); m = match(bb, t, g, 0.5)
        x = table.setdefault(c, [0, 0, 0]); x[0] += int((m == 1).sum()); x[1] += int((m == 0).sum()); x[2] += len(t)
        if c != cmp["conf"]:
            continue
        for i in np.nonzero(m == 0)[0]:
            x1, y1, x2, y2 = bb[i].round().int().clamp(min=0).tolist()
            share = np.bincount(mask[y1:y2 + 1, x1:x2 + 1].ravel(), minlength=8) / max(mask[y1:y2 + 1, x1:x2 + 1].size, 1)
            iou = float(box_iou(bb[i:i + 1], t).max()) if len(t) else 0.0
            if share[6] >= 0.15 or iou >= 0.1:
                why["물고기 위: 상자 크기·개수가 정답과 다름"] += 1
                continue
            obj = [k for k in (1, 3, 4) if share[k] >= 0.25]         # 상자 안에 뚜렷한 다른 물체가 있는지
            k = max(obj, key=lambda q: share[q]) if obj else int(share.argmax())
            why[NAMES[k]] += 1; sheet.append((crop_fish(photo, [x1, y1, x2, y2], 150, 0.25), f"{NAMES[k]}|{float(ss[i]):.2f}|{r['image'][12:]}", k))
print(run, "확신도별 (맞음, 틀림, 정답 수):", {c: (*v, f"정확 {v[0]/(v[0]+v[1]):.0%} 찾음 {v[0]/v[2]:.0%}") for c, v in table.items()})
for k, v in why.most_common():
    print(f"  {k}: {v}개 ({v / sum(why.values()):.0%})")
(OUT / "v2" / f"false_alarms_{run}.json").write_text(json.dumps({"why": why, "by_conf": {str(c): v for c, v in table.items()}}, ensure_ascii=False, indent=1))
sheet.sort(key=lambda q: q[2])
W = Image.new("RGB", (12 * 155, (len(sheet) + 11) // 12 * 172 or 1), "white"); d = ImageDraw.Draw(W)
EN = ["water", "diver", "plant", "wreck", "robot", "reef", "fish", "floor"]
for n, (im, txt, k) in enumerate(sheet):
    W.paste(im, (n % 12 * 155, n // 12 * 172 + 14)); d.text((n % 12 * 155, n // 12 * 172 + 1), f"{n} {EN[k]} {txt.split('|')[1]} {txt.split('|')[2]}"[:26], fill="black")
W.save(OUT / "v2" / f"false_alarms_{run}.png")
