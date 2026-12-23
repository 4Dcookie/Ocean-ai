"""맞닿은 물고기를 나눠 새 정답(boxes_v2.json)과 개체별 마스크, 오려 붙일 물고기 목록을 만든다."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image
from fishdet import DATA, FISH, MIN_AREA_RATIO, OUT, load_records, label_components
from overlap import inst_path, solidity
from splitfish import split_component

def convert(r):
    mask = np.array(Image.open(DATA / r["image"].replace("images", "masks").replace(".jpg", ".bmp")))
    lab, n = label_components(mask == FISH)
    inst, nxt = np.zeros(mask.shape, np.uint16), 1
    boxes, area, ignore, natural, cuts = [], [], [], [], []
    H, W = mask.shape
    for c in range(1, n + 1):
        ys, xs = np.nonzero(lab == c)
        x1, y1, x2, y2 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        if len(ys) < MIN_AREA_RATIO * mask.size:
            ignore.append([int(v) for v in (x1, y1, x2, y2)]); continue
        part = split_component(lab[y1:y2, x1:x2] == c)
        group = []
        for k in range(1, part.max() + 1):
            py, px = np.nonzero(part == k)
            b = [int(v) for v in (x1 + px.min(), y1 + py.min(), x1 + px.max() + 1, y1 + py.max() + 1)]
            inst[y1 + py, x1 + px] = nxt
            boxes.append(b); area.append(len(py)); group.append(b)
            if max(b[2] - b[0], b[3] - b[1]) >= 60 and min(b[0], b[1]) > 0 and b[2] < W and b[3] < H \
                    and part.max() == 1 and solidity(part == k) >= 0.72 and len(py) < 0.25 * mask.size:
                cuts.append({"image": r["image"], "id": nxt, "box": b})
            nxt += 1
        if len(group) > 1:
            natural.append(group)
    Image.fromarray(inst).save(inst_path(r))
    return {**r, "boxes": boxes, "area": area, "ignore": ignore, "touching": natural}, cuts

if __name__ == "__main__":
    (OUT / "instances").mkdir(exist_ok=True)
    out, bank = {}, {}
    with ProcessPoolExecutor(12) as ex:
        for name in ["train", "val", "test"]:
            res = list(ex.map(convert, load_records(name), chunksize=8))
            out[name] = [r for r, _ in res]; bank[name] = [c for _, cs in res for c in cs]
            old = sum(len(r["boxes"]) for r in load_records(name)); new = sum(len(r["boxes"]) for r in out[name])
            print(f"{name:5s} 상자 {old} -> {new}, 나눈 덩어리 {sum(len(r['touching']) for r in out[name])}, 오려 쓸 물고기 {len(bank[name])}")
    (OUT / "boxes_v2.json").write_text(json.dumps(out)); (OUT / "cutouts.json").write_text(json.dumps(bank))
