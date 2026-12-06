#!/usr/bin/env python3
"""Recompute the paper's policy-comparison metrics from raw per-trial result files.

Adds threshold-independent reliability views: request- and program-level
deadline-miss curves over a sweep of fixed thresholds, and program goodput.

Usage:
  python benchmarks/ispass_analysis.py RESULTS_DIR [--configs fcfs,sjf_prompt,...]
      [--req-thresholds 5,10,...] [--prog-thresholds 10,20,...] [--trials 5]
"""
import argparse
import json
import os

import numpy as np
from scipy import stats

DEFAULT_CONFIGS = "fcfs,sjf_prompt,plas_noguard,plas_guard_t5,plas_guard_t10"


def load(path):
    with open(path) as f:
        return [r for r in json.load(f) if "latency_s" in r]


def trial_metrics(recs, req_th, prog_th):
    lat = np.array([r["latency_s"] for r in recs])
    t0 = min(r["arrival_wall_time"] for r in recs)
    t1 = max(r["finish_time"] for r in recs)
    progs = {}
    for r in recs:
        p = progs.setdefault(r["pid"], [r["arrival_wall_time"], r["finish_time"], 0])
        p[0] = min(p[0], r["arrival_wall_time"])
        p[1] = max(p[1], r["finish_time"])
        p[2] += 1
    comp = np.array([v[1] - v[0] for v in progs.values()])
    size = np.array([v[2] for v in progs.values()])
    q25, q75 = np.percentile(size, [25, 75])
    m = {
        "avg": lat.mean(),
        "p50": np.percentile(lat, 50),
        "p95": np.percentile(lat, 95),
        "p99": np.percentile(lat, 99),
        "max": lat.max(),
        "prog_mean": comp.mean(),
        "prog_p95": np.percentile(comp, 95),
        "heavy_light": comp[size >= q75].mean() / comp[size <= q25].mean(),
        "throughput_rps": len(recs) / (t1 - t0),
        "mean_client_wait": np.mean([r.get("queue_wait_s", 0.0) for r in recs]),
    }
    for th in req_th:
        m[f"req_miss@{th:g}"] = 100.0 * (lat > th).mean()
    for th in prog_th:
        m[f"prog_miss@{th:g}"] = 100.0 * (comp > th).mean()
        m[f"prog_goodput@{th:g}"] = (comp <= th).sum() / (t1 - t0)
    return m


def holm(pvals, alpha=0.05):
    order = np.argsort(pvals)
    m = len(pvals)
    survive = np.zeros(m, dtype=bool)
    for rank, i in enumerate(order):
        if pvals[i] < alpha / (m - rank):
            survive[i] = True
        else:
            break
    return survive


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir")
    ap.add_argument("--configs", default=DEFAULT_CONFIGS)
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--req-thresholds", default="5,10,15,20,30,40,60")
    ap.add_argument("--prog-thresholds", default="10,15,20,30,45,60,90")
    args = ap.parse_args()
    req_th = [float(x) for x in args.req_thresholds.split(",")]
    prog_th = [float(x) for x in args.prog_thresholds.split(",")]
    configs = [c for c in args.configs.split(",")
               if os.path.exists(os.path.join(args.results_dir, f"{c}.trial0.json"))]

    data = {}
    for c in configs:
        rows = [trial_metrics(load(os.path.join(args.results_dir, f"{c}.trial{t}.json")),
                              req_th, prog_th) for t in range(args.trials)]
        data[c] = {k: np.array([r[k] for r in rows]) for k in rows[0]}

    keys = list(next(iter(data.values())).keys())
    print(f"# {args.results_dir}  (mean ± std over {args.trials} trials)\n")
    print("| metric | " + " | ".join(configs) + " |")
    print("|---|" + "---|" * len(configs))
    for k in keys:
        cells = [f"{data[c][k].mean():.3f} ± {data[c][k].std(ddof=1):.3f}" for c in configs]
        print(f"| {k} | " + " | ".join(cells) + " |")

    if "fcfs" in data:
        print("\n## FCFS vs each alternative (Welch two-sided; Mann-Whitney U cross-check)\n")
        primary = ["p99", "prog_mean"] + [k for k in keys if k.startswith(("req_miss@", "prog_miss@"))]
        tests = []
        for k in primary:
            for c in configs:
                if c == "fcfs":
                    continue
                a, b = data["fcfs"][k], data[c][k]
                if np.allclose(a, b):
                    p_w, p_u = 1.0, 1.0
                else:
                    p_w = stats.ttest_ind(a, b, equal_var=False).pvalue
                    p_u = stats.mannwhitneyu(a, b, alternative="two-sided").pvalue
                d = (b.mean() - a.mean())
                tests.append((k, c, d, p_w, p_u))
        surv = holm(np.array([t[3] for t in tests]))
        print("| metric | vs | alt − FCFS | Welch p | MWU p | Holm (family) |")
        print("|---|---|---|---|---|---|")
        for (k, c, d, pw, pu), s in zip(tests, surv):
            print(f"| {k} | {c} | {d:+.3f} | {pw:.4g} | {pu:.4g} | {'survives' if s else '—'} |")
        print(f"\nHolm family size: {len(tests)}")


if __name__ == "__main__":
    main()
