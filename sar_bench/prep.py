#!/usr/bin/env python
"""Step 1 - turn the FUSAR-Ship folder into ONE cached array file plus fixed CV folds.

Every later run (all backbones, all seeds) reads the same cache, so every model sees
exactly the same pixels and exactly the same train/test chips.

Example:
    python prep.py --root FUSAR_Ship1.0 --out cache_grouped.npz --top-k 5
    python prep.py --root FUSAR_Ship1.0 --out cache_random.npz --top-k 5 --split random   # leakage comparison

What it does:
  * reads meta.csv, keeps the chosen classes (the folder path, e.g. "Cargo/BulkCarrier")
  * log-transforms and percentile-stretches each chip, centre-crops, resizes
  * builds folds. "grouped" keeps chips from the same ship (MMSI) and the same scene
    proxy (look angle + pixel size + polarisation) together, so they never straddle
    train and test. "random" is a plain stratified split, only for measuring leakage.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

NEEDED = {"id", "mmsi", "path", "centerLookAngle", "heightspace", "widthspace", "polarMode"}


def read_meta(root: Path) -> pd.DataFrame:
    csv = root / "meta.csv"
    if csv.exists():
        df = None
        for sep in ("\t", ",", ";"):
            try:
                cand = pd.read_csv(csv, sep=sep)
            except Exception:
                continue
            cand.columns = [str(c).strip() for c in cand.columns]
            if NEEDED <= set(cand.columns):
                df = cand
                break
        if df is None:  # last resort: let pandas sniff the separator
            df = pd.read_csv(csv, sep=None, engine="python")
    else:
        xls = next((root / n for n in ("meta.xls", "meta.xlsx") if (root / n).exists()), None)
        if xls is None:
            raise SystemExit(f"No meta.csv / meta.xls found in {root}")
        df = pd.read_excel(xls)  # needs openpyxl (xlsx) or xlrd (xls)
    df.columns = [str(c).strip() for c in df.columns]
    missing = NEEDED - set(df.columns)
    if missing:
        raise SystemExit(f"meta file is missing columns {sorted(missing)}; found {list(df.columns)}")
    df["path"] = df["path"].astype(str).str.strip().str.replace("\\", "/", regex=False)
    df["id"] = df["id"].astype(str).str.strip()
    return df


def load_chip(p: Path, crop: int, size: int) -> np.ndarray:
    x = tifffile.imread(p).astype(np.float32)
    if x.ndim == 3:  # keep the first channel (channel axis = the smallest one)
        ax = int(np.argmin(x.shape))
        x = np.take(x, 0, axis=ax)
    x = np.log1p(np.clip(x, 0, None))
    lo, hi = np.percentile(x, [1, 99])  # stats over the whole chip (mostly sea background)
    x = np.clip((x - lo) / max(float(hi - lo), 1e-6), 0, 1).astype(np.float32)
    h, w = x.shape
    c = min(crop, h, w)
    y0, x0 = (h - c) // 2, (w - c) // 2
    x = x[y0:y0 + c, x0:x0 + c]
    t = torch.from_numpy(np.ascontiguousarray(x))[None, None]
    if c != size:
        t = F.interpolate(t, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
    return t[0, 0].numpy()


def make_groups(df: pd.DataFrame, mode: str) -> np.ndarray:
    """Union-find: chips sharing a scene proxy and/or an MMSI end up in one group."""
    parent = {}

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for i, (s, m) in enumerate(zip(df["scene"], df["mmsi"])):
        node = ("chip", i)
        find(node)
        if mode in ("scene", "both"):
            union(node, ("scene", s))
        if mode in ("mmsi", "both") and m > 0:
            union(node, ("mmsi", int(m)))
    roots = [find(("chip", i)) for i in range(len(df))]
    ids = {}
    return np.array([ids.setdefault(r, len(ids)) for r in roots], dtype=np.int64)


def choose_groups(df, mode, folds):
    """Pick the strictest grouping that still leaves enough, small enough groups to build balanced folds.

    Linking chips by BOTH scene proxy and MMSI is the strictest, but a ship seen in several scenes can chain
    all scenes into one giant group. 'auto' therefore falls back: both -> scene -> mmsi.
    """
    modes = ["both", "scene", "mmsi"] if mode == "auto" else [mode]
    print("\nGrouping chips so that related chips stay in the same fold:")
    for m in modes:
        g = make_groups(df, m)
        sizes = np.bincount(g)
        ok = sizes.max() <= 0.3 * len(df) and len(sizes) >= 3 * folds
        print(f"  group-by {m:<5}: {len(sizes)} groups, largest = {sizes.max()} chips "
              f"({100 * sizes.max() / len(df):.1f}%) -> {'ok' if ok else 'too coarse'}")
        if ok:
            if m != "both":
                print(f"  NOTE: using '{m}' only, so leakage through the other link is NOT controlled. "
                      "Mention this in your write-up.")
            return g, m
    if mode != "auto" and len(sizes) >= folds:
        print("  WARNING: grouping is coarse, so folds will be unbalanced.")
        return g, mode
    raise SystemExit("No grouping gave enough small groups for balanced folds. The scene proxy and MMSI link too many "
                     "chips together. Options: fewer --folds, or send me this output and we adapt the grouping.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="FUSAR_Ship1.0")
    ap.add_argument("--out", default="cache.npz")
    ap.add_argument("--level", choices=["sub", "category"], default="sub",
                    help="'category' merges all subfolders of a category (Cargo/*, Tanker/*, ...) into one class")
    ap.add_argument("--classes", nargs="+", default=None,
                    help='explicit class names at the chosen --level, e.g. Cargo Fishing Tanker '
                         '(or "Cargo/BulkCarrier" with --level sub)')
    ap.add_argument("--top-k", type=int, default=5, help="if --classes is not given, use the k largest classes")
    ap.add_argument("--crop", type=int, default=192, help="centre crop in pixels (chips are 512x512)")
    ap.add_argument("--size", type=int, default=192, help="final input size; equal to --crop keeps native resolution")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--split", choices=["grouped", "random"], default="grouped")
    ap.add_argument("--group-by", choices=["auto", "both", "scene", "mmsi"], default="auto")
    ap.add_argument("--seed", type=int, default=0, help="seed for the fold assignment")
    ap.add_argument("--list-classes", action="store_true", help="print class counts and exit")
    a = ap.parse_args()

    root = Path(a.root)
    df = read_meta(root)
    if a.level == "category":
        df["path"] = df["path"].str.split("/").str[0]
    counts = df["path"].value_counts()
    if a.list_classes:
        print(counts.to_string())
        return
    print("Largest classes in meta.csv:\n" + counts.head(25).to_string() + "\n")

    classes = a.classes if a.classes else list(counts.index[:a.top_k])
    bad = [c for c in classes if c not in counts.index]
    if bad:
        raise SystemExit(f"Unknown class path(s) {bad}. Run with --list-classes to see valid names.")
    df = df[df["path"].isin(classes)].reset_index(drop=True)
    print(f"Using {len(classes)} classes, {len(df)} chips: {classes}")

    index = {}
    for p in root.rglob("*"):
        if p.suffix.lower() in (".tif", ".tiff"):
            index.setdefault(p.stem, p)
    keep = df["id"].isin(index.keys())
    if (~keep).any():
        print(f"WARNING: {(~keep).sum()} chips listed in meta have no image file; dropping them.")
    df = df[keep].reset_index(drop=True)

    df["mmsi"] = pd.to_numeric(df["mmsi"], errors="coerce").fillna(0).astype(np.int64)
    df["scene"] = df[["centerLookAngle", "heightspace", "widthspace", "polarMode"]].astype(str).agg("|".join, axis=1)
    y = df["path"].map({c: i for i, c in enumerate(classes)}).to_numpy(dtype=np.int64)

    X = np.zeros((len(df), a.size, a.size), dtype=np.float16)
    for i, cid in enumerate(df["id"]):
        X[i] = load_chip(index[cid], a.crop, a.size)
        if (i + 1) % 500 == 0 or i + 1 == len(df):
            print(f"  loaded {i + 1}/{len(df)} chips", flush=True)

    if a.split == "grouped":
        group, used_mode = choose_groups(df, a.group_by, a.folds)
    else:  # random split: every chip is its own group, so the validation split is random too
        group, used_mode = np.arange(len(df), dtype=np.int64), "none"

    fold = np.full(len(df), -1, dtype=np.int64)
    if a.split == "grouped":
        splitter = StratifiedGroupKFold(n_splits=a.folds, shuffle=True, random_state=a.seed)
        parts = splitter.split(df, y, groups=group)
    else:
        splitter = StratifiedKFold(n_splits=a.folds, shuffle=True, random_state=a.seed)
        parts = splitter.split(df, y)
    for k, (_, te) in enumerate(parts):
        fold[te] = k

    table = pd.crosstab(pd.Series([classes[i] for i in y], name="class"), pd.Series(fold, name="fold"))
    print("\nChips per class and fold:\n" + table.to_string())

    te, tr = fold == 0, fold != 0
    leak_m = np.isin(df["mmsi"][te & (df["mmsi"] > 0)], df["mmsi"][tr]).mean() if (te & (df["mmsi"] > 0)).any() else 0.0
    leak_s = np.isin(df["scene"][te], df["scene"][tr]).mean()
    print(f"\nLeakage check, fold 0 test chips whose ship (MMSI) also occurs in train: {100 * leak_m:.1f}%")
    print(f"Leakage check, fold 0 test chips whose scene proxy also occurs in train: {100 * leak_s:.1f}%")
    if a.split == "grouped":
        print(f"(grouped split, linked by '{used_mode}': the linked quantity should show 0%; "
              "the other one can be above 0%)")

    data_id = hashlib.md5(X.tobytes() + y.tobytes() + fold.tobytes()).hexdigest()[:12]
    cfg = vars(a) | {"classes_used": classes, "n": int(len(df)), "group_mode_used": used_mode}
    np.savez_compressed(
        a.out, X=X, y=y, fold=fold, group=group, mmsi=df["mmsi"].to_numpy(),
        ids=df["id"].to_numpy().astype(str), scene=df["scene"].to_numpy().astype(str),
        classes=np.array(classes), data_id=np.array(data_id), config=np.array(json.dumps(cfg)),
    )
    print(f"\nSaved {a.out}  (data_id={data_id}, X={X.shape} float16, {X.nbytes / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
