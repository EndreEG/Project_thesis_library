#!/usr/bin/env python
"""Step 4 - cost of each backbone: parameters, FLOPs, latency, throughput. Writes cost.csv.

Run it on the machine whose speed matters (e.g. your laptop CPU) - latency is hardware specific.
    python cost.py --size 192 --threads 4
FLOPs come from PyTorch's counter and count a multiply-add as 2 FLOPs.
"""
import argparse
import csv
import platform
import statistics
import time

import timm
import torch
from torch.utils.flop_counter import FlopCounterMode

from run_all import MODELS


def cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "cpu"


@torch.no_grad()
def time_it(model, x, iters, warmup, sync):
    for _ in range(warmup):
        model(x)
    ts = []
    for _ in range(iters):
        sync()
        t = time.perf_counter()
        model(x)
        sync()
        ts.append(time.perf_counter() - t)
    return ts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--size", type=int, default=192)
    ap.add_argument("--in-chans", type=int, default=1)
    ap.add_argument("--classes", type=int, default=5)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--out", default="cost.csv")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    rows = []
    for name in a.models:
        m = timm.create_model(name, pretrained=False, num_classes=a.classes, in_chans=a.in_chans).eval()
        x1 = torch.randn(1, a.in_chans, a.size, a.size)
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            m(x1)
        lat = time_it(m, x1, a.iters, 10, lambda: None)
        x32 = torch.randn(32, a.in_chans, a.size, a.size)
        thr = time_it(m, x32, 5, 2, lambda: None)
        row = {"model": name, "params_m": round(sum(p.numel() for p in m.parameters()) / 1e6, 3),
               "gflops": round(fc.get_total_flops() / 1e9, 3),
               "cpu_latency_ms_b1": round(1000 * statistics.median(lat), 2),
               "cpu_throughput_ips_b32": round(32 / statistics.median(thr), 1),
               "gpu_latency_ms_b1": "", "size": a.size, "in_chans": a.in_chans,
               "threads": torch.get_num_threads(), "cpu": cpu_name(), "torch": torch.__version__}
        if torch.cuda.is_available():
            mg, xg = m.cuda(), x1.cuda()
            g = time_it(mg, xg, a.iters, 10, torch.cuda.synchronize)
            row["gpu_latency_ms_b1"] = round(1000 * statistics.median(g), 2)
        rows.append(row)
        print(row, flush=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
