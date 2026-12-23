"""맞닿아 한 덩어리가 된 물고기 마스크를 나눈다.

opening(깎았다가 되돌리기)처럼 가는 연결부에서 끊는다. 다만 고정된 크기로 깎으면 꼬리까지
떨어지므로, 덩어리마다 가장자리까지의 거리(몸통 두께)를 구해 두 조건을 모두 만족할 때만 나눈다.
  1) 양쪽 몸통이 모두 충분히 두껍다   → 꼬리·지느러미는 얇아서 따로 떼지 않는다
  2) 연결부가 몸통보다 뚜렷하게 가늘다 → 한 마리의 완만한 굴곡에서는 자르지 않는다
"""
import numpy as np
from PIL import Image

PEAK = 0.60    # 작은 쪽 몸통 두께 / 가장 두꺼운 몸통 두께의 최솟값
NECK = 0.70    # 연결부 두께 / 작은 쪽 몸통 두께의 최댓값
SHARE = 0.30   # 조각 넓이 / 가장 큰 조각 넓이의 최솟값 (꼬리는 대개 이보다 작다)
WORK = 96      # 계산용으로 줄인 긴 변의 길이


def distance(m):
    """각 칸에서 가장 가까운 바깥 칸까지의 거리."""
    p = np.pad(m, 1)
    edge = ~p & (np.roll(p, 1, 0) | np.roll(p, -1, 0) | np.roll(p, 1, 1) | np.roll(p, -1, 1))
    ey, ex = np.nonzero(edge)
    y, x = np.nonzero(p)
    d = np.zeros(p.shape, np.float32)
    for k in range(0, len(y), 2048):
        a, b = y[k:k + 2048], x[k:k + 2048]
        d[a, b] = np.sqrt(((a[:, None] - ey) ** 2 + (b[:, None] - ex) ** 2).min(1))
    return d[1:-1, 1:-1]


def split_component(m, peak=PEAK, neck=NECK, share=SHARE):
    """한 덩어리(bool 배열)를 받아 1, 2, ...로 번호를 매긴 배열을 돌려준다."""
    H, W = m.shape
    whole = m.astype(np.int32)
    if max(H, W) < 16:
        return whole
    k = min(1.0, WORK / max(H, W))
    s = m if k == 1 else np.array(Image.fromarray(m).resize((max(1, round(W * k)), max(1, round(H * k))), Image.NEAREST))
    d = distance(s)
    top = d.max()
    if top < 3:
        return whole
    # 두꺼운 칸부터 물을 채우다가 두 웅덩이가 만나는 곳(연결부)에서 나눌지 합칠지 정한다.
    h, w = d.shape
    lab = np.zeros((h + 2, w + 2), np.int32)
    order = np.argsort(-d, axis=None, kind="stable")[: int(s.sum())]
    parent, high = [0], [0.0]

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for o in order:
        y, x = divmod(int(o), w)
        v = d[y, x]
        near = {find(q) for q in lab[y:y + 3, x:x + 3].ravel().tolist() if q}
        if not near:
            parent.append(len(parent)); high.append(v); lab[y + 1, x + 1] = len(parent) - 1
            continue
        near = sorted(near, key=lambda q: -high[q])
        for q in near[1:]:
            if high[q] < peak * top or v > neck * high[q]:
                parent[q] = near[0]
        lab[y + 1, x + 1] = near[0]
    root = np.array([find(i) for i in range(len(parent))])
    r = root[lab[1:-1, 1:-1]]
    ids, n = np.unique(r[s], return_counts=True)
    keep = ids[n >= share * n.max()]
    if len(keep) < 2:
        return whole
    # 원래 크기의 각 칸을 가장 가까운 조각에 배정한다.
    py, px = np.nonzero(np.isin(r, keep))
    pl = np.searchsorted(keep, r[py, px]) + 1
    full = np.zeros((H, W), np.int32)
    fy, fx = np.nonzero(m)
    sy, sx = np.minimum((fy + .5) * h / H, h - 1).astype(int), np.minimum((fx + .5) * w / W, w - 1).astype(int)
    table = np.zeros((h, w), np.int32); table[py, px] = pl
    val = table[sy, sx]
    miss = np.nonzero(val == 0)[0]
    for j in range(0, len(miss), 2048):
        q = miss[j:j + 2048]
        val[q] = pl[((sy[q][:, None] - py) ** 2 + (sx[q][:, None] - px) ** 2).argmin(1)]
    full[fy, fx] = val
    return full
