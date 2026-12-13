#!/usr/bin/env python
"""Step 2 - ONE training run: one backbone, one fold, one seed, one learning rate.

Example (laptop smoke test):
    python bench.py --data cache_grouped.npz --model resnet18.a1_in1k --init pretrained \
        --fold 0 --seed 0 --lr 3e-4 --epochs 3 --batch-size 16 --out results.csv

The recipe is identical for every backbone (only --model/--init/--lr change):
AdamW + 1 warm-up epoch + cosine decay, class-weighted cross-entropy (--class-weight), flips + small shifts.
The test fold is touched only once, with the weights of the best validation epoch.
Validation chips come from the training part of the fold, split by the same groups, and the
split depends only on the fold number (not on model or seed), so all models share it.
"""
import argparse
import copy
import csv
import json
import math
import os
import platform
import random
import time
from datetime import datetime, timezone

import numpy as np
import timm
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold

FIELDS = [
    "timestamp", "stage", "model", "pretrained", "in_chans", "fold", "seed", "lr", "wd", "epochs",
    "batch_size", "class_weight", "best_epoch", "val_f1", "test_f1", "test_acc", "test_f1_last", "train_seconds",
    "params_m", "device", "classes", "recall_json", "cm_json", "history_json", "data_id",
    "n_train", "n_val", "n_test", "torch", "timm",
]
KEY = ["stage", "model", "pretrained", "fold", "seed", "lr", "epochs", "batch_size", "in_chans", "class_weight",
       "data_id"]


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=None)
    ap.add_argument("--model", default=None, help="timm name, e.g. resnet18.a1_in1k (tag pins the weights)")
    ap.add_argument("--init", choices=["pretrained", "scratch"], default="pretrained")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--in-chans", type=int, choices=[1, 3], default=1,
                    help="1: timm sums the first-layer weights; 3: the chip is repeated 3x (same result, slower)")
    ap.add_argument("--shift", type=int, default=8, help="max random translation in pixels (0 = off)")
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--class-weight", choices=["sqrt", "inv", "none"], default="sqrt",
                    help="loss weight per class from training counts: sqrt = 1/sqrt(n) (default), "
                         "inv = 1/n (strong), none")
    ap.add_argument("--stage", default="adhoc", help="sweep / final / adhoc: a label stored in the results file")
    ap.add_argument("--out", default="results.csv")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = PyTorch default)")
    ap.add_argument("--no-amp", action="store_true", help="disable mixed precision on GPU")
    ap.add_argument("--deterministic", action="store_true", help="request deterministic kernels (slower)")
    ap.add_argument("--quiet", action="store_true")
    return ap


def make_args(**kw):
    ns = build_parser().parse_args([])
    for k, v in kw.items():
        setattr(ns, k.replace("-", "_"), v)
    return ns


def set_seed(seed, deterministic=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def split_indices(d, fold, val_frac):
    fold_arr, y, group = d["fold"], d["y"], d["group"]
    test = np.where(fold_arr == fold)[0]
    pool = np.where(fold_arr != fold)[0]
    n_splits = max(2, round(1 / val_frac))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=1000 + fold)
    tr_l, va_l = next(sgkf.split(pool, y[pool], groups=group[pool]))
    return pool[tr_l], pool[va_l], test


def augment(xb, shift):
    b = xb.shape[0]
    f = torch.rand(b, device=xb.device) < 0.5
    xb = torch.where(f[:, None, None, None], xb.flip(-1), xb)
    f = torch.rand(b, device=xb.device) < 0.5
    xb = torch.where(f[:, None, None, None], xb.flip(-2), xb)
    if shift > 0:
        sh = torch.randint(-shift, shift + 1, (b, 2)).tolist()
        xb = torch.stack([torch.roll(xb[i], shifts=(sh[i][0], sh[i][1]), dims=(-2, -1)) for i in range(b)])
    return xb


def already_done(path, row_key):
    if not os.path.exists(path):
        return False
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            ok = True
            for k in KEY:
                a, b = r.get(k), row_key[k]
                if k == "lr":
                    ok &= a not in (None, "") and math.isclose(float(a), float(b), rel_tol=1e-9)
                else:
                    ok &= str(a) == str(b)
            if ok:
                return True
    return False


def check_results_file(path):
    if os.path.exists(path):
        with open(path, newline="") as f:
            header = next(csv.reader(f), [])
        if header != FIELDS:
            raise SystemExit(f"{path} was written by an older version of these scripts (different columns). "
                             "Use a new --out file, or delete the old one.")


def append_row(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in FIELDS})


def run_one(a):
    check_results_file(a.out)  # fail before training, not after
    d = np.load(a.data, allow_pickle=False)
    classes = [str(c) for c in d["classes"]]
    data_id = str(d["data_id"])
    k = len(classes)
    row_key = {"stage": a.stage, "model": a.model, "pretrained": int(a.init == "pretrained"), "fold": a.fold,
               "seed": a.seed, "lr": a.lr, "epochs": a.epochs, "batch_size": a.batch_size,
               "in_chans": a.in_chans, "class_weight": a.class_weight, "data_id": data_id}
    if a.skip_existing and already_done(a.out, row_key):
        print(f"[skip] already in {a.out}: {a.model} {a.init} fold={a.fold} seed={a.seed} lr={a.lr}")
        return None

    if a.threads:
        torch.set_num_threads(a.threads)
    set_seed(a.seed, a.deterministic)
    device = torch.device("cuda" if (a.device == "auto" and torch.cuda.is_available()) else
                          ("cpu" if a.device == "auto" else a.device))

    X, y = d["X"], d["y"].astype(np.int64)
    tr, va, te = split_indices(d, a.fold, a.val_frac)
    xs = X[tr].astype(np.float32)
    mean, std = float(xs.mean()), float(xs.std()) + 1e-6  # statistics from training chips only
    Xd = torch.from_numpy(X).to(device)
    yd = torch.from_numpy(y).to(device)

    def batch(idx, train):
        xb = Xd[idx].float()[:, None]
        if train:
            xb = augment(xb, a.shift)
        xb = (xb - mean) / std
        return xb.repeat(1, 3, 1, 1) if a.in_chans == 3 else xb

    model = timm.create_model(a.model, pretrained=(a.init == "pretrained"), num_classes=k,
                              in_chans=a.in_chans).to(device)
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps_per_epoch = math.ceil(len(tr) / a.batch_size)
    total, warm = a.epochs * steps_per_epoch, int(a.warmup_epochs * steps_per_epoch)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    if a.class_weight == "none":
        w = None
    else:
        cnt = np.bincount(y[tr], minlength=k).astype(np.float32)
        power = 1.0 if a.class_weight == "inv" else 0.5
        w = torch.tensor(1.0 / np.maximum(cnt, 1) ** power, device=device)
        w = w / w.mean()

    use_amp = device.type == "cuda" and not a.no_amp
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    @torch.no_grad()
    def evaluate(idx):
        model.eval()
        preds = []
        for i in range(0, len(idx), 128):
            ii = torch.from_numpy(idx[i:i + 128]).to(device)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                preds.append(model(batch(ii, False)).argmax(1).cpu())
        p = torch.cat(preds).numpy()
        t = y[idx]
        return {"f1": f1_score(t, p, average="macro", labels=range(k), zero_division=0),
                "acc": accuracy_score(t, p),
                "recall": recall_score(t, p, average=None, labels=range(k), zero_division=0),
                "cm": confusion_matrix(t, p, labels=range(k))}

    g = torch.Generator().manual_seed(a.seed)
    history, best_f1, best_state, best_ep = [], -1.0, None, 0
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        order = tr[torch.randperm(len(tr), generator=g).numpy()]
        losses = []
        for i in range(0, len(order), a.batch_size):
            ii = order[i:i + a.batch_size]
            if len(ii) < 2:  # BatchNorm cannot train on a single sample
                continue
            ii = torch.from_numpy(ii).to(device)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                loss = F.cross_entropy(model(batch(ii, True)), yd[ii], weight=w)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
        v = evaluate(va)
        history.append({"epoch": ep, "train_loss": float(np.mean(losses)), "val_f1": float(v["f1"]),
                        "val_acc": float(v["acc"]), "secs": round(time.time() - t0, 1)})
        if v["f1"] > best_f1:
            best_f1, best_ep = v["f1"], ep
            best_state = {n: t.detach().cpu().clone() for n, t in model.state_dict().items()}
        if not a.quiet:
            print(f"  {a.model} {a.init} f{a.fold} s{a.seed} lr={a.lr:g} ep {ep + 1}/{a.epochs} "
                  f"loss {history[-1]['train_loss']:.3f} val-F1 {v['f1']:.3f} ({history[-1]['secs']:.0f}s)", flush=True)
    train_seconds = time.time() - t0

    last = evaluate(te)  # diagnostic only: test score of the final epoch
    model.load_state_dict(best_state)
    t = evaluate(te)  # the number we report: weights of the best validation epoch

    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), "stage": a.stage, "model": a.model,
        "pretrained": int(a.init == "pretrained"), "in_chans": a.in_chans, "fold": a.fold, "seed": a.seed,
        "lr": a.lr, "wd": a.wd, "epochs": a.epochs, "batch_size": a.batch_size, "class_weight": a.class_weight,
        "best_epoch": best_ep,
        "val_f1": round(best_f1, 5), "test_f1": round(float(t["f1"]), 5), "test_acc": round(float(t["acc"]), 5),
        "test_f1_last": round(float(last["f1"]), 5), "train_seconds": round(train_seconds, 1),
        "params_m": round(params_m, 3), "device": device.type if device.type != "cpu" else platform.processor() or "cpu",
        "classes": json.dumps(classes),
        "recall_json": json.dumps({c: round(float(r), 4) for c, r in zip(classes, t["recall"])}),
        "cm_json": json.dumps(t["cm"].tolist()), "history_json": json.dumps(history), "data_id": data_id,
        "n_train": len(tr), "n_val": len(va), "n_test": len(te), "torch": torch.__version__, "timm": timm.__version__,
    }
    append_row(a.out, row)
    print(f"[done] {a.model} {a.init} fold={a.fold} seed={a.seed} lr={a.lr:g}: "
          f"val-F1 {best_f1:.3f} (epoch {best_ep + 1}) -> test macro-F1 {row['test_f1']:.3f}, acc {row['test_acc']:.3f}",
          flush=True)
    return row


if __name__ == "__main__":
    args = build_parser().parse_args()
    if not args.data or not args.model:
        raise SystemExit("--data and --model are required")
    run_one(args)
