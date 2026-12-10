#!/usr/bin/env python3
"""exp07 join: time of every method on a board with its error.
Usage: join_accuracy.py <board campaign> <exp02 raw folder> <out.csv>
(revision 2026-12-07: reads every raw/e02_accuracy*.csv, one file per class and the
OzBLAS rows of ozblas_accuracy; before, one e02_accuracy.csv)"""
import csv
import glob
import os
import statistics
import sys
from collections import defaultdict

camp, accf, outf = sys.argv[1:4]
CLASS = "uniform"


def rows(p):
    try:
        return list(csv.DictReader(open(p)))
    except OSError:
        return []


acc = defaultdict(list)
for r in (x for f in sorted(glob.glob(os.path.join(accf, "e02_accuracy*.csv"))) for x in rows(f)):
    if r["class"] == CLASS and r["status"] == "ok":
        acc[(r["method"], r["moduli"], int(r["n"]))].append(r)


def err(method, moduli, n):
    ns = sorted({k[2] for k in acc if k[0] == method and k[1] == moduli})
    if not ns:
        return "", "", ""
    use = max([x for x in ns if x <= n] or [ns[0]])
    g = acc[(method, moduli, use)]
    return (statistics.median(float(x["max_scaled"]) for x in g),
            statistics.median(float(x["norm_rel"]) for x in g), use)


out = []
for r in rows(os.path.join(camp, "exp06_throughput", "clean", "summary.csv")):
    if r.get("class") != CLASS:
        continue
    e = err("ozaki2", r["moduli"], int(r["n"]))
    out.append({"method": "ozaki2_ours", "config": f"{r.get('ime_workers')}i{r.get('rvv_workers')}r_{r.get('schedule')}",
                "moduli": r["moduli"], "n": r["n"], "t_median_s": r["t_total_median_s"],
                "ci95_low_s": r["t_total_ci95_low_s"], "ci95_high_s": r["t_total_ci95_high_s"],
                "gflops": r.get("gflops_median", ""), "error_max_scaled": e[0], "error_norm_rel": e[1],
                "error_n": e[2], "error_source": "exp02 (bit-identical on the board)"})
for r in rows(os.path.join(camp, "exp01_engines", "clean", "summary.csv")):
    if r.get("library") != "openblas":
        continue
    m = "native_fp64" if r["prec"] == "d" else "native_fp32"
    e = err(m, "", int(r["n"]))
    out.append({"method": f"openblas_{r['prec']}gemm", "config": f"threads{r.get('threads')}", "moduli": "",
                "n": r["n"], "t_median_s": r["t_total_median_s"], "ci95_low_s": r["t_total_ci95_low_s"],
                "ci95_high_s": r["t_total_ci95_high_s"], "gflops": r.get("gflops_median", ""),
                "error_max_scaled": e[0], "error_norm_rel": e[1], "error_n": e[2],
                "error_source": "STAND-IN: host native loop error, not the OpenBLAS output"})
for r in rows(os.path.join(camp, "exp08_prior_implementations", "clean", "summary.csv")):
    if r.get("library") != "ozblas":
        continue
    e = err(f"ozblas_{r['variant']}_fast{r['fastmode']}", "", int(r["n"]))
    out.append({"method": f"ozblas_{r['variant']}", "config": f"fast{r['fastmode']}_threads{r.get('threads')}",
                "moduli": "", "n": r["n"], "t_median_s": r["t_total_median_s"],
                "ci95_low_s": r["t_total_ci95_low_s"], "ci95_high_s": r["t_total_ci95_high_s"],
                "gflops": r.get("gflops_median", ""), "error_max_scaled": e[0], "error_norm_rel": e[1],
                "error_n": e[2], "error_source": "exp02 OzBLAS rows (same OzBLAS commit on the PC, exp02 inputs)"
                if e[0] != "" else "PENDING: run exp02 with ACC_OZBLAS=1"})
cols = ["method", "config", "moduli", "n", "t_median_s", "ci95_low_s", "ci95_high_s", "gflops",
        "error_max_scaled", "error_norm_rel", "error_n", "error_source"]
with open(outf, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(out)
print(f"{len(out)} rows -> {outf}")
