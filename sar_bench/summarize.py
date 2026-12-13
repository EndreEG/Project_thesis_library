#!/usr/bin/env python
"""Step 5 - turn results.csv (+ cost.csv) into tables, plots and a decision summary.

    python summarize.py --results results.csv --cost cost.csv --outdir report

Reported numbers use only the 'final' stage. For each backbone x init, the runs are first averaged
over seeds within each fold, and the mean +- std is then taken over folds. (Seeds on one fold are not
independent samples, so folds are the honest unit.)
"""
import argparse
import json
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# Reference categorical palette, slots 1-2 (validated adjacent pair), light surface.
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COLORS = {"pretrained": BLUE, "scratch": ORANGE}
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": AXIS, "figure.facecolor": "white",
                     "axes.facecolor": "white"})


def short(m):
    return m.split(".")[0]


def style_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results.csv")
    ap.add_argument("--cost", default="cost.csv")
    ap.add_argument("--stage", default="final")
    ap.add_argument("--outdir", default="report")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    df = pd.read_csv(a.results)
    df = df[df["stage"] == a.stage].copy()
    if "class_weight" not in df:
        df["class_weight"] = "n/a"
    if df.empty:
        raise SystemExit(f"No rows with stage == '{a.stage}' in {a.results}")
    df["name"] = df["model"].map(short)
    df["init"] = np.where(df["pretrained"] == 1, "pretrained", "scratch")
    classes = json.loads(df["classes"].iloc[0])

    # fold-level scores (average seeds inside each fold first)
    fold_f1 = df.groupby(["name", "init", "fold"])[["test_f1", "test_acc"]].mean().reset_index()
    fold_wide = fold_f1.pivot_table(index="fold", columns=["name", "init"], values="test_f1")
    fold_wide.to_csv(f"{a.outdir}/per_fold_f1.csv")

    g = fold_f1.groupby(["name", "init"])
    summ = pd.DataFrame({
        "f1_mean": g["test_f1"].mean(), "f1_std": g["test_f1"].std(ddof=1).fillna(0.0),
        "acc_mean": g["test_acc"].mean(), "folds": g["fold"].nunique(),
    })
    meta = df.groupby(["name", "init"]).agg(runs=("test_f1", "size"), lr=("lr", "first"), cw=("class_weight", "first"),
                                            params_m=("params_m", "first"), best_epoch=("best_epoch", "mean"),
                                            train_s=("train_seconds", "mean"))
    summ = summ.join(meta)

    rec = df.assign(r=df["recall_json"].map(json.loads)).groupby(["name", "init"])["r"].apply(
        lambda s: pd.DataFrame(list(s)).mean())
    rec = rec.unstack() if isinstance(rec.index, pd.MultiIndex) and rec.index.nlevels == 3 else rec
    summ = summ.join(rec)

    cost = None
    if os.path.exists(a.cost):
        cost = pd.read_csv(a.cost)
        cost["name"] = cost["model"].map(short)
        cost = cost.set_index("name")[["gflops", "cpu_latency_ms_b1", "cpu_throughput_ips_b32"]]
        summ = summ.join(cost, on="name")
    summ = summ.sort_values(["init", "f1_mean"], ascending=[False, False])
    summ.round(4).to_csv(f"{a.outdir}/summary.csv")

    # pretraining effect, paired by fold
    gain_txt = ""
    if {"pretrained", "scratch"} <= set(fold_f1["init"]):
        pw = fold_f1.pivot_table(index=["name", "fold"], columns="init", values="test_f1").dropna()
        gain = (pw["pretrained"] - pw["scratch"]).groupby("name").agg(["mean", "std"]).round(4)
        gain.columns = ["gain_mean", "gain_std"]
        gain_txt = "\nEffect of ImageNet pretraining (pretrained - scratch macro-F1, paired by fold):\n" + gain.to_string()

    # decision rule fixed in advance: best mean F1; anything within 1 std of the best is a tie; pick the cheapest tie
    lines = []
    for init, sub in summ.reset_index().groupby("init"):
        sub = sub.sort_values("f1_mean", ascending=False)
        best = sub.iloc[0]
        ties = sub[sub["f1_mean"] >= best["f1_mean"] - best["f1_std"]]
        key = "cpu_latency_ms_b1" if "cpu_latency_ms_b1" in ties and ties["cpu_latency_ms_b1"].notna().all() else "params_m"
        cheap = ties.sort_values(key).iloc[0]
        lines.append(f"[{init}] best mean macro-F1: {best['name']} ({best['f1_mean']:.3f} +- {best['f1_std']:.3f}). "
                     f"Within one std of it: {', '.join(ties['name'])}. Cheapest of those by {key}: {cheap['name']}.")

    show = ["f1_mean", "f1_std", "acc_mean", "folds", "runs", "lr", "cw", "params_m", "best_epoch", "train_s"]
    if cost is not None:
        show += ["gflops", "cpu_latency_ms_b1"]
    show += [c for c in classes if c in summ.columns]
    disp = summ[show].round(3)
    disp["lr"] = summ["lr"].map(lambda v: f"{v:g}")  # keep 3e-4 readable
    text = ("Backbone comparison (test macro-F1, mean +- std over folds)\n\n" +
            disp.to_string() + "\n" + gain_txt + "\n\nDecision rule (fixed in advance):\n" +
            "\n".join(lines) + "\n")
    open(f"{a.outdir}/summary.txt", "w").write(text)
    print(text)

    # ---- plot 1: F1 by backbone ------------------------------------------------------------
    order = list(summ.xs("pretrained", level="init").index) if "pretrained" in summ.index.get_level_values("init") \
        else list(summ.index.get_level_values("name").unique())
    fig, ax = plt.subplots(figsize=(8, 4.5))
    inits = [i for i in ("pretrained", "scratch") if i in summ.index.get_level_values("init")]
    off = np.linspace(-0.15, 0.15, len(inits)) if len(inits) > 1 else [0.0]
    for o, init in zip(off, inits):
        for xi, name in enumerate(order):
            if (name, init) not in summ.index:
                continue
            r = summ.loc[(name, init)]
            pts = fold_f1[(fold_f1["name"] == name) & (fold_f1["init"] == init)]["test_f1"]
            ax.scatter(np.full(len(pts), xi + o), pts, s=14, color=COLORS[init], alpha=0.35, zorder=2, lw=0)
            ax.errorbar(xi + o, r["f1_mean"], yerr=r["f1_std"], fmt="o", ms=8, color=COLORS[init], mec="white",
                        mew=1.5, elinewidth=2, capsize=0, zorder=3)
    for init in inits:
        ax.scatter([], [], s=64, color=COLORS[init], label=init)
    ax.set_xticks(range(len(order)), order)
    ax.set_ylabel("Test macro-F1 (mean +- std over folds)")
    ax.set_title("Backbone comparison on FUSAR-Ship chips", loc="left", color=INK, fontsize=12)
    style_axes(ax)
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, loc="upper right", ncol=2, labelcolor=INK2)
    fig.text(0.01, 0.01, "Small dots: individual folds", color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(f"{a.outdir}/f1_by_backbone.png", dpi=160)
    plt.close(fig)

    # ---- plot 2: F1 vs CPU latency -----------------------------------------------------------
    if cost is not None:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for init in inits:
            sub = summ.xs(init, level="init")
            ax.scatter(sub["cpu_latency_ms_b1"], sub["f1_mean"], s=64, color=COLORS[init], edgecolor="white",
                       linewidth=1.5, zorder=3, label=init)
            if init == inits[0]:
                for name, r in sub.iterrows():
                    ax.annotate(name, (r["cpu_latency_ms_b1"], r["f1_mean"]), xytext=(6, 6),
                                textcoords="offset points", color=INK, fontsize=9)
        ax.set_xscale("log")
        ax.set_xlabel("CPU latency, batch 1 (ms, log scale) - lower is better")
        ax.set_ylabel("Test macro-F1 - higher is better")
        ax.set_title("Accuracy vs cost", loc="left", color=INK, fontsize=12)
        style_axes(ax)
        fig.legend(*ax.get_legend_handles_labels(), frameon=False, loc="upper right", ncol=2, labelcolor=INK2)
        fig.tight_layout()
        fig.savefig(f"{a.outdir}/f1_vs_latency.png", dpi=160)
        plt.close(fig)

    # ---- plot 3: confusion matrices (row-normalised, summed over runs) -----------------------
    cmap = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#338ced", "#0e3d7e"])
    init = inits[0]
    names = [n for n in order if (n, init) in summ.index]
    fig, axes = plt.subplots(1, len(names), figsize=(3.4 * len(names), 3.8), squeeze=False)
    for ax, name in zip(axes[0], names):
        sub = df[(df["name"] == name) & (df["init"] == init)]
        cm = np.sum([np.array(json.loads(c)) for c in sub["cm_json"]], axis=0).astype(float)
        cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(cmn, cmap=cmap, vmin=0, vmax=1)
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if cmn[i, j] > 0.5 else INK)
        ax.set_title(name, color=INK, fontsize=10)
        ax.set_xticks(range(len(classes)), [c.split("/")[-1] for c in classes], rotation=60, ha="right", fontsize=7)
        ax.set_yticks(range(len(classes)), [c.split("/")[-1] for c in classes] if ax is axes[0][0] else [], fontsize=7)
        ax.set_xlabel("predicted", fontsize=8)
    axes[0][0].set_ylabel("true", fontsize=8)
    fig.suptitle(f"Confusion matrices ({init}; rows sum to 1)", x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{a.outdir}/confusion.png", dpi=160)
    plt.close(fig)
    print(f"Wrote tables and plots to {a.outdir}/")


if __name__ == "__main__":
    main()
