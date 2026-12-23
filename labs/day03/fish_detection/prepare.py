"""SUIM.zip을 풀고 어류 마스크를 상자로 바꿔 outputs/boxes.json에 저장한다."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import json, zipfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image
from fishdet import DATA, MIN_AREA_RATIO, OUT, ROOT, mask_to_boxes

def dhash(path):
    a = np.asarray(Image.open(path).convert("L").resize((17, 16), Image.BILINEAR), dtype=int)
    return (a[:, 1:] > a[:, :-1]).ravel()

def convert(p):
    mask = np.array(Image.open(p))
    boxes, area = mask_to_boxes(mask)
    big = area >= MIN_AREA_RATIO * mask.size
    img = p.parent.parent / "images" / (p.stem + ".jpg")
    rec = {"image": str(img.relative_to(DATA)), "size": [mask.shape[1], mask.shape[0]],
           "boxes": boxes[big].tolist(), "ignore": boxes[~big].tolist(), "area": area[big].tolist()}
    return rec, dhash(img)

if __name__ == "__main__":
    if not DATA.exists():
        zipfile.ZipFile(ROOT.parent / "SUIM.zip").extractall(DATA.parent)
    OUT.mkdir(exist_ok=True)
    res = {}
    with ProcessPoolExecutor(8) as ex:
        for name in ["train_val", "TEST"]:
            res[name] = list(ex.map(convert, sorted((DATA / name / "masks").glob("*.bmp")), chunksize=16))
    recs = [r for r, _ in res["train_val"]]
    H = np.array([h for _, h in res["train_val"]]); T = np.array([h for _, h in res["TEST"]])
    dist = lambda a, b: (a[:, None] != b[None]).sum(-1)
    # 거의 같은 사진(연속 촬영 등)은 한 묶음으로 두어 학습과 검증에 갈라지지 않게 한다.
    # TEST와 거의 같은 사진은 학습·검증에서 뺀다. 남겨 두면 본 문제로 채점하게 된다.
    near = dist(H, T)
    leak = near.min(1) <= 60
    print("TEST와 비슷해 학습·검증에서 뺀 사진:", int(leak.sum()), "장 / 관련된 TEST 사진:", int((near.min(0) <= 60).sum()), "장")
    (OUT / "excluded_from_training.txt").write_text("\n".join(r["image"] for r, l in zip(recs, leak) if l) + "\n")
    recs = [r for r, l in zip(recs, leak) if not l]; H = H[~leak]
    D = dist(H, H); group = np.arange(len(recs))
    for i, j in zip(*np.nonzero(np.triu(D <= 52, 1))):
        a, b = group[i], group[j]
        if a != b: group[group == max(a, b)] = min(a, b)
    rng = np.random.default_rng(0); order = rng.permutation(np.unique(group))
    val, n = set(), 0
    for g in order:
        if n >= 0.15 * len(recs): break
        size = int((group == g).sum())
        if size <= 40: val.add(int(g)); n += size
    out = {"train": [r for r, g in zip(recs, group) if int(g) not in val],
           "val": [r for r, g in zip(recs, group) if int(g) in val],
           "test": [r for r, _ in res["TEST"]]}
    (OUT / "boxes.json").write_text(json.dumps(out))
    sizes = np.bincount(group); print("비슷한 사진 묶음: 2장 이상", int((sizes > 1).sum()), "개, 최대", sizes.max(), "장")
    for k, v in out.items():
        nb = [len(r["boxes"]) for r in v]
        print(f"{k:5s} 사진 {len(v)} (어류 있음 {sum(b > 0 for b in nb)}) 상자 {sum(nb)} 최대 {max(nb)} 제외한 잡티 {sum(len(r['ignore']) for r in v)}")
