#!/usr/bin/env python
"""Step 3 - run the whole comparison, resumable.

  python run_all.py --data cache_grouped.npz --stage sweep    # equal learning-rate sweep, one fold
  python run_all.py --data cache_grouped.npz --stage final    # best LR per model, all folds x seeds
  python run_all.py --data cache_grouped.npz --stage all      # both

Finished runs are skipped, so you can stop and restart (e.g. when a Colab session ends).
The pretrained weights are pinned by timm tag, so all five start from ImageNet-1k weights.
Final runs loop seed -> fold -> model -> init, so unfinished work still leaves complete
model-vs-model comparisons for every fold that finished.
"""
import argparse
import itertools
import traceback

import numpy as np

import bench

MODELS = [
    "vgg11_bn.tv_in1k",
    "resnet18.a1_in1k",
    "densenet121.ra_in1k",
    "tf_efficientnetv2_s.in1k",
    "convnext_tiny.fb_in1k",
]


def pick_lr(results, model, init, data_id, epochs, batch_size, class_weight):
    import csv
    rows = []
    with open(results, newline="") as f:
        for r in csv.DictReader(f):
            if (r["stage"] == "sweep" and r["model"] == model and r["pretrained"] == str(int(init == "pretrained"))
                    and r["data_id"] == data_id and int(r["epochs"]) == epochs and int(r["batch_size"]) == batch_size
                    and r.get("class_weight") == class_weight):
                rows.append((float(r["lr"]), float(r["val_f1"])))
    if not rows:
        raise RuntimeError(f"No sweep results for {model} ({init}). Run --stage sweep first.")
    by_lr = {}
    for lr, v in rows:
        by_lr.setdefault(lr, []).append(v)
    return max(by_lr, key=lambda lr: np.mean(by_lr[lr]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results.csv")
    ap.add_argument("--stage", choices=["sweep", "final", "all"], default="all")
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--inits", nargs="+", default=["pretrained"], choices=["pretrained", "scratch"],
                    help="scratch runs need many more epochs (e.g. --inits scratch --epochs 30, separate invocation)")
    ap.add_argument("--lrs", nargs="+", type=float, default=[1e-4, 3e-4, 1e-3])
    ap.add_argument("--sweep-fold", type=int, default=0)
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--in-chans", type=int, default=1)
    ap.add_argument("--class-weight", choices=["sqrt", "inv", "none"], default="sqrt")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()

    common = dict(data=a.data, out=a.out, epochs=a.epochs, batch_size=a.batch_size, in_chans=a.in_chans,
                  class_weight=a.class_weight, device=a.device, threads=a.threads, skip_existing=True)
    data_id = str(np.load(a.data, allow_pickle=False)["data_id"])

    def attempt(**kw):
        try:
            bench.run_one(bench.make_args(**common, **kw))
        except Exception:
            err = traceback.format_exc()
            print("[FAILED]", kw, "\n", err, flush=True)
            with open("failures.log", "a") as f:
                f.write(f"{kw}\n{err}\n")

    if a.stage in ("sweep", "all"):
        for model, init, lr in itertools.product(a.models, a.inits, a.lrs):
            attempt(stage="sweep", model=model, init=init, lr=lr, fold=a.sweep_fold, seed=0)

    if a.stage in ("final", "all"):
        chosen = {}
        for model, init in itertools.product(a.models, a.inits):
            try:
                chosen[(model, init)] = pick_lr(a.out, model, init, data_id, a.epochs, a.batch_size, a.class_weight)
            except RuntimeError as e:
                print("[skip final]", e)
        print("Chosen learning rates:", {f"{m} {i}": lr for (m, i), lr in chosen.items()}, flush=True)
        for seed, fold in itertools.product(a.seeds, a.folds):
            for model, init in itertools.product(a.models, a.inits):
                if (model, init) in chosen:
                    attempt(stage="final", model=model, init=init, lr=chosen[(model, init)], fold=fold, seed=seed)


if __name__ == "__main__":
    main()
