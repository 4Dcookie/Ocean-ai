"""사전학습된 Faster R-CNN을 어류용으로 추가 학습한다. 검증 AP50이 가장 높은 모델을 저장."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import argparse, csv, math, time
import torch
from fishdet import OUT, FishDataset, build_model, collate, load_photo, load_records, predict, summary, DATA

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=16)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--lr", type=float, default=0.01)
ap.add_argument("--limit", type=int, default=0, help="시험 실행용: 사진 수 제한")
ap.add_argument("--labels", type=int, default=2, choices=[1, 2], help="1: 덩어리 정답, 2: 맞닿은 물고기를 나눈 정답")
ap.add_argument("--overlap", type=float, default=0.5, help="겹친 물고기를 붙여 넣을 사진의 비율")
ap.add_argument("--out", default="v2", help="outputs 아래 저장할 폴더")
a = ap.parse_args()

def main():
    torch.manual_seed(0)
    torch.cuda.set_per_process_memory_fraction(0.45)  # 함께 쓰는 GPU라 메모리 상한을 둔다
    train, val = load_records("train", a.labels), load_records("val", a.labels)
    if a.limit:
        train, val = train[:a.limit], val[:a.limit]
    loader = torch.utils.data.DataLoader(FishDataset(train, augment=True, overlap=a.overlap), a.batch, shuffle=True,
                                         num_workers=8, collate_fn=collate, drop_last=True, pin_memory=True)
    model = build_model().cuda()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=a.lr, momentum=0.9, weight_decay=1e-4)
    total, warm = a.epochs * len(loader), min(200, len(loader))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
        0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
    out = OUT / a.out; out.mkdir(exist_ok=True)
    prefix = "trial_" if a.limit else ""
    best, rows = -1, []
    for epoch in range(1, a.epochs + 1):
        model.train()
        for m in model.modules():   # 작은 묶음에서는 배치 정규화 통계를 고정하는 편이 안정적이다
            if isinstance(m, torch.nn.BatchNorm2d):
                m.eval()
        t0, run = time.time(), 0.0
        for imgs, targets in loader:
            imgs = [i.cuda(non_blocking=True) for i in imgs]
            targets = [{k: v.cuda(non_blocking=True) for k, v in t.items()} for t in targets]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = sum(model(imgs, targets).values())
            if not torch.isfinite(loss):
                raise RuntimeError(f"손실이 비정상입니다: {loss.item()}")
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            opt.step(); sched.step(); run += loss.item()
        train_s = time.time() - t0
        model.eval()
        s = summary([predict(model, load_photo(DATA / r["image"])) for r in val], val)
        rows.append({"epoch": epoch, "loss": run / len(loader), **s, "train_s": train_s})
        print(f"{epoch:2d}/{a.epochs} loss {run/len(loader):.3f} | val AP50 {s['AP50']:.3f} AP75 {s['AP75']:.3f} "
              f"AP50-95 {s['AP50_95']:.3f} | {train_s:.0f}s, peak {torch.cuda.max_memory_allocated()/2**30:.1f}GiB", flush=True)
        with open(out / f"{prefix}history.csv", "w", newline="") as f:
            w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
        if s["AP50"] > best:
            best = s["AP50"]
            torch.save({"model": model.state_dict(), "epoch": epoch, "val": s}, out / f"{prefix}best_model.pt")

if __name__ == "__main__":
    main()
