#!/usr/bin/env python3
"""Dry-run time estimate: estimate.py <plan file>. Rates come from the board
settings (environment). Rough by design: it tells whether a campaign takes
minutes, hours or days before it is started."""
import os
import sys

E = os.environ
R = {k: float(E.get(k, "1") or 1) for k in ("RATE_IME_INT8_GOPS", "RATE_RVV_INT8_GOPS", "RATE_FP64_GFLOPS",
                                            "RATE_FP32_GFLOPS", "PRODUCT_SHARE", "RATE_MPFR_GFLOPS")}


def gemm(n, rate, cores):
    return 2.0 * n ** 3 / (rate * 1e9 * max(cores, 1))


def per_run(spec):
    f = spec.split(":")
    kind = f[0]
    if kind == "oz2":      # oz2:<rvv|ime|ref>:<n>:<moduli>:<cores>
        rate = R["RATE_IME_INT8_GOPS"] if f[1] == "ime" else R["RATE_RVV_INT8_GOPS"]
        return int(f[3]) * gemm(int(f[2]), rate, int(f[4])) / R["PRODUCT_SHARE"]
    if kind == "oz2h":     # oz2h:<n>:<moduli>:<n_ime>:<n_rvv>
        rate = int(f[3]) * R["RATE_IME_INT8_GOPS"] + int(f[4]) * R["RATE_RVV_INT8_GOPS"]
        return int(f[2]) * gemm(int(f[1]), rate, 1) / R["PRODUCT_SHARE"]
    if kind == "int8":     # int8:<rvv|ime>:<n>:<cores>
        rate = R["RATE_IME_INT8_GOPS"] if f[1] == "ime" else R["RATE_RVV_INT8_GOPS"]
        return gemm(int(f[2]), rate, int(f[3]))
    if kind == "blas":     # blas:<d|s>:<n>:<cores>
        rate = R["RATE_FP64_GFLOPS"] if f[1] == "d" else R["RATE_FP32_GFLOPS"]
        return gemm(int(f[2]), rate, int(f[3]))
    if kind == "ozb":      # ozb:<d|ds>:<n>:<cores>  OzBLAS: about 16 GEMMs, 10 calls per run
        return 11 * 16 * gemm(int(f[2]), R["RATE_FP64_GFLOPS"], int(f[3])) / 0.9
    if kind == "dd":       # dd:<n>:<cores>  plain-loop double-double GEMM: about 30x a DGEMM
        return 30 * gemm(int(f[1]), R["RATE_FP64_GFLOPS"], int(f[2]))
    if kind == "s5":       # s5:<sizes comma>:<threads>  64 kernels x 2 packings
        return sum(128 * gemm(int(n), (R["RATE_FP64_GFLOPS"] + R["RATE_FP32_GFLOPS"]) / 2, int(f[2]))
                   for n in f[1].split(","))
    if kind == "acc":      # acc:<sizes>:<classes>:<seeds>:<moduli count>
        tot = 0.0
        for n in f[1].split(","):
            n = int(n)
            ref = 2.0 * n ** 3 / (R["RATE_MPFR_GFLOPS"] * 1e9)
            tot += int(f[2]) * int(f[3]) * (ref + int(f[4]) * gemm(n, 1.0, 1))
        return tot
    if kind == "lu":       # lu:<n>:<moduli>:<n_ime>:<n_rvv>  exp10 LU, Ozaki-II update (2/3 n^3 of
        # GEMM work, small K: half the product share) + the serial panel and trsm (1.5 n^2 nb)
        f2 = ["oz2h", f[1], f[2], f[3], f[4]]
        return per_run(":".join(f2)) * (2.0 / 3.0) / 0.5 + 1.5 * int(f[1]) ** 2 * 256 / 1e9
    if kind == "lub":      # lub:<n>:<cores>  exp10 LU, OpenBLAS update
        return gemm(int(f[1]), R["RATE_FP64_GFLOPS"], int(f[2])) / 3 + 1.5 * int(f[1]) ** 2 * 256 / 1e9
    if kind == "fixed":    # fixed:<seconds>
        return float(f[1])
    return 0.0


def main(path):
    rows, total = [], 0.0
    for line in open(path):
        label, spec, warm, reps = line.strip().split("|")
        t = per_run(spec) * (int(warm) + int(reps))
        total += t
        rows.append((label, spec, int(reps), t))
    w = max([len(r[0]) for r in rows] + [10])
    print(f"{'setting':<{w}}  {'runs':>4}  {'estimate':>10}")
    for label, spec, reps, t in rows:
        print(f"{label:<{w}}  {reps:>4}  {fmt(t):>10}")
    print(f"{'TOTAL':<{w}}  {'':>4}  {fmt(total):>10}   ({len(rows)} settings; repetition extensions not included)")


def fmt(s):
    return f"{s:.0f} s" if s < 120 else (f"{s / 60:.0f} min" if s < 7200 else f"{s / 3600:.1f} h")


if __name__ == "__main__":
    main(sys.argv[1])
