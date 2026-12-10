#!/usr/bin/env python3
"""Statistics of the Ozaki-II GEMM experiment application (standard library only).

  stats.py need <raw dir> <label> <runs so far> <reps max> <ci rel max> <long run s>
      prints how many more timed runs the setting needs (0 = enough)
  stats.py summarize <experiment dir>
      writes clean/summary.csv: one row per setting with the median, the 95%
      confidence interval of the median, min, max, stage medians, GFLOPS,
      number of distinct result checksums and the status counts

Median and its 95% interval follow the non-parametric rank method used in
Hoefler and Belli, "Scientific Benchmarking of Parallel Computing Systems",
SC'15 (ranks floor((n - 1.96 sqrt n)/2) and ceil(1 + (n + 1.96 sqrt n)/2)).
"""
import csv
import glob
import math
import os
import statistics
import sys
from collections import defaultdict

VARYING = {"run", "status", "digest", "gflops_total", "gflops", "gops", "busy_ime_s", "busy_rvv_s",
           "products_ime", "products_rvv", "int64_mismatches", "work_bytes", "cpu"}


def median_ci(v):
    v = sorted(v)
    n = len(v)
    if n == 0:
        return math.nan, math.nan, math.nan
    med = statistics.median(v)
    if n < 6:                       # too few runs for a 95% interval: report the range
        return med, v[0], v[-1]
    z = 1.96
    lo = max(int(math.floor((n - z * math.sqrt(n)) / 2)), 1)
    hi = min(int(math.ceil(1 + (n + z * math.sqrt(n)) / 2)), n)
    return med, v[lo - 1], v[hi - 1]


def read_rows(files):
    rows = []
    for f in files:
        try:
            with open(f, newline="") as fh:
                for r in csv.DictReader(fh):
                    if None in r or None in r.values():   # malformed line (wrong field count)
                        print(f"WARNING: malformed row skipped in {f}", file=sys.stderr)
                        continue
                    r["_file"] = f
                    rows.append(r)
        except OSError:
            pass
    return rows


def timed(r):
    return r.get("run", "0") not in ("", "-1") and r.get("t_total_s", "") not in ("", "nan")


def label_of(path):
    return os.path.basename(path).split(".b")[0]


def group(rows):
    """One group per setting: same label and same values in every column that
    does not change from run to run (times, checksum, status, actual cpu ...)."""
    g = defaultdict(list)
    for r in rows:
        if not timed(r):
            continue
        key = (("label", label_of(r["_file"])),) + tuple(
            (k, r[k]) for k in sorted(r) if k != "_file" and k not in VARYING and not k.startswith("t_"))
        g[key].append(r)
    return g


def need(raw, label, total, reps_max, ci_rel, long_s):
    rows = read_rows(sorted(glob.glob(os.path.join(raw, f"{label}.b*.csv"))))
    worst = 0
    for key, v in group(rows).items():
        t = [float(r["t_total_s"]) for r in v if r.get("status", "ok") == "ok"]
        if not t:
            continue
        med, lo, hi = median_ci(t)
        if med >= long_s or len(t) >= reps_max:
            continue
        if (hi - lo) > ci_rel * med:
            worst = max(worst, min(reps_max - len(t), max(len(t) // 2, 5)))
    return worst


def summarize(exp):
    files = sorted(glob.glob(os.path.join(exp, "raw", "*.b*.csv")))
    out, cols = [], []
    for key, v in sorted(group(read_rows(files)).items()):
        rec = dict(key)
        rec["cpus_seen"] = " ".join(sorted({r.get("cpu", "") for r in v if r.get("cpu", "")}))
        ok = [r for r in v if r.get("status", "ok") == "ok"]
        t = [float(r["t_total_s"]) for r in ok]
        med, lo, hi = median_ci(t)
        rec.update({"runs_ok": len(ok), "runs_other": len(v) - len(ok), "t_total_median_s": med,
                    "t_total_ci95_low_s": lo, "t_total_ci95_high_s": hi,
                    "ci95_rel_width": (hi - lo) / med if t and med > 0 else "",
                    "t_total_min_s": min(t) if t else "", "t_total_max_s": max(t) if t else "",
                    "digests": len({r.get("digest", "") for r in ok}),
                    "digest_values": " ".join(sorted({r["digest"] for r in ok if r.get("digest")}))})
        for c in sorted({k for r in ok for k in r if k.startswith("t_") and k != "t_total_s"}):
            vals = [float(r[c]) for r in ok if r.get(c, "") not in ("", "nan")]
            rec[c[:-2] + "_median_s"] = statistics.median(vals) if vals else ""
        try:
            m, n, k = (float(rec[x]) for x in ("m", "n", "k"))
            rec["gflops_median"] = 2 * m * n * k / med / 1e9 if t else ""
        except (KeyError, ValueError):
            pass
        out.append(rec)
    for r in out:
        for c in r:
            if c not in cols and c != "digest_values":
                cols.append(c)
    os.makedirs(os.path.join(exp, "clean"), exist_ok=True)
    path = os.path.join(exp, "clean", "summary.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(out)
    # the same input and number of moduli must give the same bits in every configuration
    same = defaultdict(set)
    for r in out:
        if r.get("digest_values"):
            same[(r.get("class"), r.get("param"), r.get("seed"), r.get("m"), r.get("n"), r.get("k"),
                  r.get("moduli"))] |= set(r["digest_values"].split())
    cross = [k for k, v in same.items() if len(v) > 1]
    for r in out:
        r.pop("digest_values", None)
    if cross:
        print(f"WARNING: {len(cross)} inputs give different result checksums in different configurations")
    else:
        print(f"result checksums: identical across all configurations ({len(same)} inputs)" if same else "")
    wide = [r for r in out if r.get("ci95_rel_width") not in ("", None) and r["ci95_rel_width"] > 0.05]
    bad = [r for r in out if r.get("digests", 1) > 1]
    print(f"summary: {len(out)} settings -> {path}")
    if wide:
        print(f"note: {len(wide)} settings keep a 95% interval wider than 5% (long runs or the run limit)")
    if bad:
        print(f"WARNING: {len(bad)} settings have more than one result checksum")
    return out


if __name__ == "__main__":
    if len(sys.argv) >= 8 and sys.argv[1] == "need":
        print(need(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6]),
                   float(sys.argv[7])))
    elif len(sys.argv) == 3 and sys.argv[1] == "summarize":
        summarize(sys.argv[2])
    else:
        sys.exit(__doc__)
