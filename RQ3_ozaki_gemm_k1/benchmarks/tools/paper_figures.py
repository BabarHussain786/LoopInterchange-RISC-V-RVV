#!/usr/bin/env python3
"""Paper figures (IEEE format) from an ozbench board campaign and the exp02 accuracy rows.

    python3 paper_figures.py --campaign <board campaign> --accuracy <folder or csv of e02 rows>
                             --src <src folder> --out <figures folder> [--only 1,2,9]

Revision 2026-12-08. Every number comes from campaign files; each figure folder holds
figNN.pdf (vector, fonts embedded), figNN.png and sources.json (the files used and the
filters applied). IEEE sizes: single column 3.5 in, double column 7.16 in; STIX (Times
compatible) 7-8 pt. Colours: the validated categorical palette (data-viz six checks,
all pairs) for the engine mixes, a validated single-hue ramp for ordered levels, black
and greys for the baselines, and a marker or line style on every series (grayscale).

Settings at n = 4096 are left out wherever their runs gave more than one result
checksum (exp06, exp11, exp12 of the 2026-12-07 campaign); every other setting used has
one checksum over all runs (summary column "digests").
"""
import argparse
import csv
import glob
import json
import math
import os
import statistics
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator  # noqa: E402

COL1, COL2 = 3.5, 7.16                       # IEEE column widths (inches)
MIX = {"8i0r": ("#2a78d6", "o", "8 IME cores"),    # categorical, all-pairs validated
       "4i4r": ("#eb6834", "s", "4 IME + 4 RVV cores"),
       "0i8r": ("#1baf7a", "^", "8 RVV cores")}
STAGE_COL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]   # adjacent-validated
RAMP = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]                     # ordinal, validated
INK, INK2, GRID = "#111111", "#55534e", "#dddcd6"
CLASSES = ["uniform", "gaussian", "wide_exponent", "cancellation", "outliers"]
CLASS_NAME = {"uniform": "uniform", "gaussian": "Gaussian", "wide_exponent": "wide exponent",
              "cancellation": "cancellation", "outliers": "outliers"}

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
    "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.6,
    "lines.linewidth": 1.1, "lines.markersize": 3.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#444444", "axes.labelcolor": INK,
    "xtick.color": "#333333", "ytick.color": "#333333", "legend.frameon": False,
    "savefig.dpi": 300, "figure.dpi": 150, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.4, "axes.axisbelow": True, "legend.handlelength": 1.6,
})


def rd(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def fl(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


class Ctx:
    def __init__(self, campaign, acc, src, out):
        self.c, self.acc, self.src, self.out = Path(campaign), acc, Path(src), Path(out)

    def summary(self, exp):
        p = next(iter(sorted(self.c.glob(f"{exp}*/clean/summary.csv"))), None)
        return (rd(p), p) if p else ([], None)


def stable(r):
    return r.get("digests", "1") == "1"


def finish(fig, ctx, num, name, sources, notes=""):
    folder = ctx.out / f"fig{num:02d}_{name}"
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(folder / f"fig{num:02d}.{ext}", bbox_inches="tight", pad_inches=0.02,
                    facecolor="white")
    plt.close(fig)
    (folder / "sources.json").write_text(json.dumps(
        {"campaign": str(ctx.c), "files": [str(s) for s in sources], "notes": notes}, indent=1))
    print(f"figure {num}: {folder}")


def logticks(ax, axis, vals, fmt=str):
    a = getattr(ax, f"{axis}axis")
    a.set_major_locator(FixedLocator(vals))
    a.set_ticklabels([fmt(v) for v in vals])
    a.set_minor_locator(NullLocator())
    a.set_minor_formatter(NullFormatter())


# ---------------------------------------------------------------- 1 pipeline
def fig1(ctx):
    fig, ax = plt.subplots(figsize=(COL2, 1.55))
    ax.set_xlim(0, 7.16)
    ax.set_ylim(0, 1.55)
    ax.axis("off")
    ax.grid(False)
    rvv = ("#e3f5ee", "#1baf7a")
    ime = ("#e2ecf9", "#2a78d6")
    neu = ("#f2f1ed", "#8a8984")

    def box(x, y, w, h, kind, title, sub, cost=None):
        fc, ec = kind
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                    fc=fc, ec=ec, lw=0.7))
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=7.5, color=INK,
                fontweight="bold")
        ax.text(x + w / 2, y + h * 0.3, sub, ha="center", va="center", fontsize=6.5, color=INK2,
                linespacing=1.15)
        if cost:
            ax.text(x + w / 2, 0.2, cost, ha="center", va="center", fontsize=7, color=INK2)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.7, color="#444444",
                                                           shrinkA=0, shrinkB=0, mutation_scale=7))

    y, h, w = 0.55, 0.62, 0.86
    xs = [0.02, 1.02, 2.02, 3.13, 4.36, 5.36, 6.30]
    box(xs[0], y, 0.78, h, neu, "Inputs", "$A, B$\nFP64")
    box(xs[1], y, w, h, rvv, "1 Shift", "$2^{s_i}$ rows of $A$\n$2^{t_j}$ columns of $B$", "$O(n^2)$")
    box(xs[2], y, w, h, rvv, "2 Convert", "$A', B'$ mod $m_\\ell$\nINT8, $\\ell = 1..N$", "$O(Nn^2)$")
    box(xs[3], 0.93, 1.0, 0.44, ime, "3 IME workers", "INT8 $\\rightarrow$ INT32", None)
    box(xs[3], 0.35, 1.0, 0.44, rvv, "3 RVV workers", "INT8 $\\rightarrow$ INT32", None)
    ax.text(xs[3] + 0.5, 1.47, "$N$ products, dynamic queue", ha="center", va="center", fontsize=6.5,
            color=INK2)
    ax.text(xs[3] + 0.5, 0.2, "$O(Nn^3)$", ha="center", va="center", fontsize=7, color=INK)
    box(xs[4], y, w, h, rvv, "4 Reduce", "$C'_\\ell$ mod $m_\\ell$", "$O(Nn^2)$")
    box(xs[5], y, 0.86, h, rvv, "5 CRT", "exact integer $X$\n$|X| \\leq (P-1)/2$", "$O(N^2n^2)$")
    box(xs[6], y, 0.84, h, neu, "6 Scale back", "$2^{-(s_i+t_j)}X$\nFP64 or hi+lo", "$O(n^2)$")
    ym = y + h / 2
    arrow(xs[0] + 0.78, ym, xs[1], ym)
    arrow(xs[1] + w, ym, xs[2], ym)
    arrow(xs[2] + w, ym, xs[3], 1.15)
    arrow(xs[2] + w, ym, xs[3], 0.57)
    arrow(xs[3] + 1.0, 1.15, xs[4], ym)
    arrow(xs[3] + 1.0, 0.57, xs[4], ym)
    arrow(xs[4] + w, ym, xs[5], ym)
    arrow(xs[5] + 0.86, ym, xs[6], ym)
    finish(fig, ctx, 1, "pipeline", [], "design figure (Ozaki, Uchino, Imamura 2025, Algorithm 1, "
           "as implemented in src/ozaki_scheme2/src/oz2.h); no measured data")


# ---------------------------------------------------------------- 2 accuracy
def accuracy_rows(ctx):
    p = Path(ctx.acc)
    files = [p] if p.is_file() else sorted(p.glob("e02_accuracy*.csv")) + sorted(p.glob("**/e02_accuracy*.csv"))
    files = sorted(set(files))
    rows = [r for f in files for r in rd(f)]
    sys.path.insert(0, str(ctx.src / "campaign_tools"))
    import summaries
    tmp = Path(tempfile.mkdtemp())
    summaries.accuracy_summary([r for r in rows if r["method"] in
                                ("ozaki2", "ozaki2_dd", "native_fp64", "native_fp32")], tmp)
    return rd(tmp / "accuracy_summary.csv"), rd(tmp / "settings_selected.csv"), files


def fig2(ctx):
    summ, sel, files = accuracy_rows(ctx)
    if not summ:
        return "no accuracy rows"
    n = max(int(r["n"]) for r in summ)
    floor = 1e-34
    fig, axes = plt.subplots(1, 5, figsize=(COL2, 1.75), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, cls in zip(axes, CLASSES):
        def series(meth):
            return sorted((int(r["moduli"]), fl(r["max_scaled_max"])) for r in summ
                          if r["method"] == meth and r["class"] == cls and int(r["n"]) == n)
        for meth, col, mk, lab in (("ozaki2", MIX["8i0r"][0], "o", "Ozaki-II, FP64 result"),
                                   ("ozaki2_dd", "#eb6834", "s", "Ozaki-II, double-double result")):
            s = series(meth)
            x = [a for a, _ in s]
            y = [b if b > 0 else floor for _, b in s]
            ax.plot(x, y, color=col, marker=mk, ms=2.6, lw=1.0, label=lab, zorder=3)
            z = [(a, floor) for a, b in s if b == 0]
            if z:
                ax.plot([a for a, _ in z], [b for _, b in z], ls="none", marker=mk, ms=2.6, mfc="white",
                        mec=col, mew=0.8, zorder=4)
        for meth, ls, lab in (("native_fp64", "--", "native FP64"), ("native_fp32", ":", "native FP32")):
            v = [fl(r["max_scaled_max"]) for r in summ if r["method"] == meth and r["class"] == cls
                 and int(r["n"]) == n]
            if v:
                ax.axhline(v[0], color=INK, ls=ls, lw=0.8, label=lab)
        ax.axhline(2 * n * 2.0 ** -104, color=INK2, ls="-.", lw=0.7, label="double-double bound $2n\\,2^{-104}$")
        for s in sel:
            if s["class"] == cls and s["n"] == str(n) and s["target"] == "dd" and s["moduli"] != "none":
                ax.axvline(int(s["moduli"]), color="#eb6834", lw=0.5, ls=(0, (1, 1.5)))
        ax.set_yscale("log")
        ax.set_ylim(floor / 3, 1.0)
        logticks(ax, "y", [1e-32, 1e-24, 1e-16, 1e-8], lambda v: f"$10^{{{int(round(math.log10(v)))}}}$")
        ax.set_xlim(4, 42)
        logticks(ax, "x", [10, 20, 30, 40])
        ax.set_title(CLASS_NAME[cls], pad=2)
    axes[0].set_ylabel("max scaled error")
    fig.supxlabel("number of moduli $N$ (= INT8 products per GEMM)", fontsize=8, y=-0.06)
    axes[0].text(5, floor * 1.2, "0", fontsize=6, color=INK2, va="bottom")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.12), fontsize=6.8,
               columnspacing=1.0, handlelength=1.8)
    finish(fig, ctx, 2, "accuracy_vs_moduli", files,
           f"n = {n}; worst of 5 seeds; error 0 (open marker at the floor) = equal to the exact result "
           "rounded to 106 bits (MPFR reference); vertical dotted line = fewest moduli reaching the "
           "double-double bound for every seed (summaries.py rule)")


# ---------------------------------------------------------------- 3 native tuning
def fig3(ctx):
    p = next(iter(ctx.c.glob("exp01*/raw/e01c_tune.csv")), None)
    if not p:
        return "no e01c_tune.csv"
    rows = rd(p)
    gate = next(iter(ctx.c.glob("exp00*/raw/g_s5_check*")), None)
    excluded = set()
    if gate:
        for line in open(gate, errors="replace"):
            if "FAIL" in line or "fail" in line:
                for tok in line.split():
                    if tok.startswith(("dgemm_kernel", "sgemm_kernel")):
                        excluded.add(tok.strip(":,"))
    g = defaultdict(list)
    for r in rows:
        if r["status"] == "ok":
            g[(r["precision"], r["tile"], r["lmul"], int(r["unroll"]), r["kernel"])].append(fl(r["gflops_total"]))
    ob = {}
    s01, p01 = ctx.summary("exp01")
    for r in s01:
        for prec, key in (("fp64", "e01d_openblas_dgemm_1t_n512"), ("fp32", "e01d_openblas_sgemm_1t_n512")):
            if r["label"] == key:
                ob[prec] = fl(r["gflops_median"])
    order = ["mf2", "1", "2", "4", "8"]
    fig, axes = plt.subplots(1, 4, figsize=(COL2, 1.65), gridspec_kw={"wspace": 0.32})
    for ax, (prec, tile) in zip(axes, [("fp64", "8x4"), ("fp64", "8x8"), ("fp32", "8x4"), ("fp32", "8x8")]):
        lm = [l for l in order if any(k[0] == prec and k[1] == tile and k[2] == l for k in g)]
        for j, u in enumerate((1, 2, 4, 8)):
            xs, ys, xx = [], [], []
            for i, l in enumerate(lm):
                k = [k for k in g if k[:4] == (prec, tile, l, u)]
                if not k:
                    continue
                x = i + (j - 1.5) * 0.2
                if k[0][4] in excluded:
                    xx.append(x)
                    continue
                xs.append(x)
                ys.append(statistics.median(g[k[0]]))
            ax.bar(xs, ys, width=0.19, color=RAMP[j], edgecolor="white", lw=0.3, label=f"unroll {u}")
            for x in xx:
                ax.text(x, 0.3, "×", ha="center", va="bottom", fontsize=7, color="#c0392b")
        if prec in ob:
            ax.axhline(ob[prec], color=INK, ls="--", lw=0.8, label="OpenBLAS, 1 core")
        ax.set_xticks(range(len(lm)))
        ax.set_xticklabels(["1/2" if l == "mf2" else l for l in lm])
        ax.set_xlabel("LMUL", labelpad=1)
        ax.set_title(f"{prec.upper()} {tile.replace('x', '×')}", pad=2)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, max([ob.get(prec, 0)] + [statistics.median(v) for k, v in g.items() if k[0] == prec]) * 1.12)
    axes[0].set_ylabel("GFLOP/s (1 core, $n=512$)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.1), fontsize=6.8)
    finish(fig, ctx, 3, "native_baselines", [p, p01] + ([gate] if gate else []),
           f"median of the timed runs per kernel, 1 core, n = 512; × = kernel excluded by the gate "
           f"(wrong result with GCC at -O3): {sorted(excluded)}")


# ---------------------------------------------------------------- 4 time breakdown
def fig4(ctx):
    rows, p = ctx.summary("exp03")
    if not rows:
        return "no exp03"
    want = [("e03_rvv_1c_fp64_n2048", "1 RVV core"), ("e03_ime_1c_fp64_n2048", "1 IME core"),
            ("e03_hetero_0i8r_dynamic_fp64_n2048", "8 RVV cores"),
            ("e03_hetero_4i4r_dynamic_fp64_n2048", "4 IME + 4 RVV"),
            ("e03_hetero_8i0r_dynamic_fp64_n2048", "8 IME cores")]
    stages = [("t_shift_median_s", "shift"), ("t_convert_median_s", "convert"),
              ("t_products_median_s", "INT8 products"), ("t_reduce_median_s", "reduce"),
              ("t_reconstruct_median_s", "CRT reconstruct")]
    R = {r["label"]: r for r in rows}
    fig, ax = plt.subplots(figsize=(3.17, 1.55))
    for i, (lab, name) in enumerate(want):
        r = R.get(lab)
        if not r or not stable(r):
            continue
        tot = fl(r["t_total_median_s"])
        left = 0
        for j, (col, sname) in enumerate(stages):
            v = fl(r.get(col))
            if not v == v or v <= 0:
                continue
            w = 100 * v / tot
            ax.barh(i, w, left=left, color=STAGE_COL[j], edgecolor="white", lw=0.5, height=0.62,
                    label=sname if i == 0 else None)
            if w > 12:
                ax.text(left + w / 2, i, f"{w:.0f}%", ha="center", va="center", fontsize=6.3, color=INK)
            left += w
        ax.text(101.5, i, f"{tot:.1f} s", va="center", fontsize=6.8, color=INK)
    ax.set_yticks(range(len(want)))
    ax.set_yticklabels([w[1] for w in want])
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of the total time (%), FP64 level (15 moduli), $n=2048$")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", ncol=5, bbox_to_anchor=(0.45, 1.25), fontsize=6.3, handlelength=1.0,
              columnspacing=0.8)
    finish(fig, ctx, 4, "time_breakdown", [p], "median stage times; the rest up to 100% (unlisted "
           "work such as allocation) is not drawn; total time at the right")


# ---------------------------------------------------------------- 6 time vs size + model
def model_rows(ctx):
    out = []
    for e in ("exp03", "exp06"):
        rows, _ = ctx.summary(e)
        for r in rows:
            if r.get("class") != "uniform" or not r.get("t_total_median_s") or not stable(r):
                continue
            r = dict(r)
            r["backend"] = (f"hetero_{r.get('ime_workers')}i{r.get('rvv_workers')}r_{r.get('schedule')}"
                            if r.get("backend") == "hetero" else f"{r.get('backend')}_1c")
            out.append(r)
    u = {}
    for r in out:
        u[(r["backend"], r["n"], r["moduli"])] = r
    return list(u.values())


def fig6(ctx):
    sys.path.insert(0, str(ctx.src / "campaign_tools"))
    import perf_model
    rows = model_rows(ctx)
    tmp = Path(tempfile.mkdtemp())
    perf_model.fit_and_predict(rows, tmp)
    fit = json.loads((tmp / "model_fit.json").read_text())
    s06, p06 = ctx.summary("exp06")
    s01, p01 = ctx.summary("exp01")
    s08, p08 = ctx.summary("exp08")
    fig, axes = plt.subplots(1, 2, figsize=(3.62, 1.9), sharey=True, gridspec_kw={"wspace": 0.1})
    for ax, (lvl, mods) in zip(axes, (("fp32", 8), ("fp64", 15))):
        for mix, (col, mk, lab) in MIX.items():
            pts = sorted((int(r["n"]), fl(r["t_total_median_s"])) for r in s06
                         if f"_{mix}_dynamic_{lvl}_" in r["label"] and stable(r) and int(r["n"]) <= 2048)
            ax.plot([a for a, _ in pts], [b for _, b in pts], ls="none", marker=mk, color=col, label=lab, ms=3.4)
            f = fit.get(f"hetero_{mix[0]}i{mix[2]}r_dynamic")
            if f:
                ns = [2 ** (8 + i / 8) for i in range(25)]
                ax.plot(ns, [perf_model.predict(f, x, mods) for x in ns], color=col, lw=0.8, alpha=0.9)
        ob = sorted((int(r["n"]), fl(r["t_total_median_s"])) for r in s01
                    if r["label"].startswith(f"e01d_openblas_{'d' if lvl == 'fp64' else 's'}gemm_all_n")
                    and int(r["n"]) <= 2048)
        ax.plot([a for a, _ in ob], [b for _, b in ob], color=INK, ls="--", marker="x", ms=3,
                label=f"OpenBLAS {'d' if lvl == 'fp64' else 's'}gemm, 8 cores")
        if lvl == "fp64":
            oz = sorted((int(r["n"]), fl(r["t_total_median_s"])) for r in s08
                        if r["label"].startswith("e08_ozblas_dgemm_fast0_all_n") and int(r["n"]) <= 2048)
            ax.plot([a for a, _ in oz], [b for _, b in oz], color=INK2, ls=":", marker="D", ms=2.6,
                    label="OzBLAS dgemm, 8 cores")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        logticks(ax, "x", [256, 512, 1024, 2048])
        ax.set_title(f"{lvl.upper()} level ({mods} moduli)", pad=2)
        ax.set_xlabel("matrix size $n$")
    logticks(axes[0], "y", [1e-3, 1e-2, 1e-1, 1, 10], lambda v: f"$10^{{{int(round(math.log10(v)))}}}$")
    axes[0].set_ylabel("time (s)")
    h, lab = [], []
    for ax in axes:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in lab:
                h.append(hh)
                lab.append(ll)
    fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=6.6)
    finish(fig, ctx, 6, "time_vs_size_model", [p06, p01, p08],
           "markers: measured medians (uniform inputs, dynamic schedule); lines: stage model "
           "(campaign_tools/perf_model.py) fitted to exp03 + exp06 settings with one checksum; "
           "n = 4096 left out (more than one checksum); model fit: " +
           "; ".join(f"{k} median rel. err {v['total_median_rel_err']:.1%}" for k, v in fit.items()))


# ---------------------------------------------------------------- 7 heterogeneous split
def fig7(ctx):
    rows, p = ctx.summary("exp04")
    s06, p06 = ctx.summary("exp06")
    if not rows:
        return "no exp04"
    fig, axes = plt.subplots(1, 2, figsize=(3.84, 1.85), sharey=False, gridspec_kw={"wspace": 0.3})
    split_col = {"6": ("#2a78d6", "o"), "4": ("#eb6834", "s"), "2": ("#1baf7a", "^")}
    for ax, n in zip(axes, ("1024", "2048")):
        for ni, (col, mk) in split_col.items():
            nr = str(8 - int(ni))
            pts = sorted((fl(r["ime_share"]), fl(r["t_total_median_s"])) for r in rows
                         if r["schedule"] == "static" and r["ime_workers"] == ni and r["n"] == n
                         and r["moduli"] == "15" and stable(r))
            ax.plot([a for a, _ in pts], [b for _, b in pts], color=col, marker=mk, ms=2.8,
                    label=f"{ni} IME + {nr} RVV, static share")
            d = [fl(r["t_total_median_s"]) for r in rows if r["schedule"] == "dynamic" and r["ime_workers"] == ni
                 and r["rvv_workers"] == nr and r["n"] == n and r["moduli"] == "15"]
            if d:
                ax.plot([1.12], d, marker="D", color=col, ms=3.2, ls="none", clip_on=False)
        a8 = [fl(r["t_total_median_s"]) for r in rows if r["schedule"] == "dynamic" and r["ime_workers"] == "8"
              and r["n"] == n and r["moduli"] == "15"]
        if a8:
            ax.axhline(a8[0], color=INK, ls="--", lw=0.8, label="8 IME cores")
        ax.set_yscale("log")
        lo, hi = ax.get_ylim()
        logticks(ax, "y", [v for v in (0.2, 0.3, 0.5, 1, 2, 3, 5, 10, 20) if lo <= v <= hi], lambda v: f"{v:g}")
        ax.set_xlim(-0.04, 1.18)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0, 1.12])
        ax.set_xticklabels(["0", ".25", ".5", ".75", "1", "dyn."])
        ax.get_xticklabels()[-1].set_fontsize(6)
        ax.set_xlabel("share of products on IME workers")
        ax.set_title(f"$n={n}$, FP64 level", pad=2)
        ax.yaxis.set_minor_formatter(NullFormatter())
    axes[0].set_ylabel("time (s)")
    h, lab = axes[1].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=6.6)
    finish(fig, ctx, 7, "heterogeneous_split", [p, p06],
           "static: fixed share of the N products on the IME workers; diamond (dyn.): dynamic queue; "
           "dashed: 8 IME cores (dynamic); 15 moduli, uniform inputs")


# ---------------------------------------------------------------- 9 beyond FP64
def fig9(ctx):
    s11, p11 = ctx.summary("exp11")
    s08, p08 = ctx.summary("exp08")
    dd = {int(r["n"]): fl(r["t_total_median_s"]) for r in s08 if r["label"].startswith("e08_ddgemm_all_n")}
    fig, ax = plt.subplots(figsize=(COL1, 1.85))
    ns, mods = (1024, 2048), (40, 30, 20)
    w = 0.24
    for j, m in enumerate(mods):
        xs, ys = [], []
        for i, n in enumerate(ns):
            r = [r for r in s11 if r["label"] == f"e11_8i0r_dynamic_m{m}_dd_n{n}" and stable(r)]
            if r and n in dd:
                xs.append(i + (j - 1) * w)
                ys.append(dd[n] / fl(r[0]["t_total_median_s"]))
        ax.bar(xs, ys, width=w * 0.92, color=RAMP[j + 1], edgecolor="white", lw=0.3,
               label=f"{m} moduli" + (" (double-double accuracy)" if m == 20 else ""))
        for x, y in zip(xs, ys):
            ax.text(x, y + 0.05, f"{y:.1f}×", ha="center", va="bottom", fontsize=6.6, color=INK)
    ax.axhline(1, color=INK, lw=0.8, ls="--", label="dd GEMM, 8 cores (= 1)")
    ax.set_xticks(range(len(ns)))
    ax.set_xticklabels([f"$n={n}$" for n in ns])
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(0, 4)
    ax.set_ylabel("speed-up over dd GEMM")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=6.4, columnspacing=1.0)
    finish(fig, ctx, 9, "beyond_fp64", [p11, p08],
           "Ozaki-II with double-double output on 8 IME cores (dynamic) vs the double-double GEMM "
           "baseline (benchmarks/tools/dd_time.c) on 8 cores; medians; 'double-double accuracy': "
           "exp02 reaches the dd bound with at most 19 moduli for every class (n <= 256 so far)")


# ---------------------------------------------------------------- 10 ablation
def fig10(ctx):
    rows, p = ctx.summary("exp13")
    if not rows:
        return "no exp13"
    steps = [("A", "old, row, 1 thread"), ("B", "old, transposed, 1 thread"),
             ("C", "new, row, 1 thread"), ("D", "new, transposed, 1 thread"),
             ("E", "new, row, all threads"), ("F", "new, transposed, all threads")]
    R = {r["label"]: r for r in rows}
    fig, ax = plt.subplots(figsize=(2.9, 1.95))
    for k, (mix, off) in enumerate((("8i0r", -0.19), ("4i4r", 0.19))):
        col, mk, lab = MIX[mix]
        for i, (s, _) in enumerate(steps):
            r = R.get(f"e13_{s}_{mix}_dynamic_fp64_n2048")
            if not r:
                continue
            t = fl(r["t_total_median_s"])
            ax.barh(i + off, t, height=0.36, color=col, edgecolor="white", lw=0.3, label=lab if i == 0 else None)
            ax.text(t + 0.15, i + off, f"{t:.1f}", va="center", fontsize=6.2, color=INK)
    ax.set_yticks(range(len(steps)))
    ax.set_yticklabels([f"{s}  {t}" for s, t in steps], fontsize=6.6)
    ax.invert_yaxis()
    ax.set_xlabel("time (s), FP64 level, $n=2048$\n(stage code old/new, layout of $A$, stage threads)", fontsize=7)
    ax.grid(axis="y", visible=False)
    a = fl(R["e13_A_8i0r_dynamic_fp64_n2048"]["t_total_median_s"])
    f = fl(R["e13_F_8i0r_dynamic_fp64_n2048"]["t_total_median_s"])
    ax.set_xlim(0, 14.5)
    ax.legend(loc="lower right", fontsize=6.6, title=f"A → F: {a / f:.2f}× (8 IME)", title_fontsize=6.6)
    finish(fig, ctx, 10, "ablation", [p], "medians of the timing protocol; all six settings give the "
           "same result checksum (exp13 log)")


# ---------------------------------------------------------------- 11 kernel sweep
def fig11(ctx):
    camp = next(iter(ctx.c.glob("exp12*")), None)
    if not camp:
        return "no exp12"
    rank = rd(camp / "clean/screen_ranking.csv")
    rows, p = ctx.summary("exp12")
    R = {r["label"]: r for r in rows}
    fig, axes = plt.subplots(1, 3, figsize=(COL2, 1.9), gridspec_kw={"wspace": 0.42, "width_ratios": [2.3, 1, 1.5]})
    win = {l.split(":")[0].replace("best ", ""): l.split(":")[1].strip()
           for l in open(camp / "clean/winners.txt") if ":" in l}
    configured = {"rvv": "igemm_kernel_8x4_zvl256b_lmulmf8_unroll2", "ime": "ime_kernel_8x4_zvl256b_lmul1_unroll1"}

    def short(k):
        t = "8×8" if "8x8" in k else "8×4"
        l = k.split("lmul")[1].split("_")[0].replace("mf", "1/")
        u = k.split("unroll")[1]
        return t, l, u
    for ax, eng, col in ((axes[0], "rvv", MIX["0i8r"][0]), (axes[1], "ime", MIX["8i0r"][0])):
        rs = sorted((r for r in rank if r["engine"] == eng), key=lambda r: fl(r["median_s"]))
        ys = [fl(r["median_s"]) for r in rs]
        cols = []
        for r in rs:
            cols.append(INK if r["kernel"] == configured[eng] else col)
        ax.bar(range(len(ys)), ys, color=cols, width=0.8, edgecolor="none")
        t, l, u = short(rs[0]["kernel"])
        best = f"best: {t}" + (f", LMUL {l}" if eng == "rvv" else "") + f", unroll {u}"
        ax.set_xticks([])
        ax.grid(axis="x", visible=False)
        ax.set_xlabel(f"{len(ys)} {eng.upper()} kernels, fastest first\n{best}", fontsize=7)
        if eng == "rvv":
            ax.set_yscale("log")
            lo, hi = ax.get_ylim()
            logticks(ax, "y", [v for v in (0.3, 0.5, 1, 2, 3, 5, 10) if lo <= v <= hi], lambda v: f"{v:g}")
        else:
            ax.set_ylim(0, max(ys) * 1.25)
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color=INK, label="configured kernel")], loc="upper left", fontsize=6.4)
        ax.set_title(f"{eng.upper()} engine only, $n=1024$", pad=2)
    axes[0].set_ylabel("time (s), FP64 level")
    if axes[0].get_yscale() == "log":
        axes[0].yaxis.set_minor_formatter(NullFormatter())
    ax = axes[2]
    mixes = [("8i0r", "8 IME"), ("4i4r", "4+4"), ("0i8r", "8 RVV")]
    for j, (tag, col) in enumerate((("configured", "#9b9a95"), ("best", "#2a78d6"))):
        xs, ys = [], []
        for i, (m, _) in enumerate(mixes):
            r = R.get(f"e12_final_{tag}_{m}_n2048")
            if r and stable(r):
                xs.append(i + (j - 0.5) * 0.36)
                ys.append(fl(r["t_total_median_s"]))
        ax.bar(xs, ys, width=0.34, color=col, edgecolor="white", lw=0.3,
               label="configured pair" if tag == "configured" else "best pair")
    for i, (m, _) in enumerate(mixes):
        a, b = R.get(f"e12_final_configured_{m}_n2048"), R.get(f"e12_final_best_{m}_n2048")
        if a and b:
            ax.text(i + 0.2, fl(b["t_total_median_s"]) + 0.08,
                    f"{fl(a['t_total_median_s']) / fl(b['t_total_median_s']):.2f}×", ha="center",
                    va="bottom", fontsize=6)
    ax.set_xticks(range(len(mixes)))
    ax.set_xticklabels([m[1] for m in mixes])
    ax.set_ylabel("time (s)")
    ax.set_title("kernel pair, $n=2048$", pad=2)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", fontsize=6.4)
    finish(fig, ctx, 11, "kernel_sweep", [camp / "clean/screen_ranking.csv", camp / "clean/winners.txt", p],
           "screen: median of 3 runs, n = 1024, FP64 level, RVV kernels with 8 RVV cores, IME kernels with "
           "8 IME cores; every kernel passed its gate first; right: full protocol, n = 2048; winners: "
           + json.dumps(win))


# ---------------------------------------------------------------- 12 LU application
def fig12(ctx):
    rows, p = ctx.summary("exp10")
    if not rows:
        return "no exp10"
    fig, axes = plt.subplots(1, 2, figsize=(COL1, 1.75), gridspec_kw={"wspace": 0.55})
    series = [(f"e10_lu_oz2_{m}_dynamic_n", MIX[m][0], MIX[m][1], "Ozaki-II, " + MIX[m][2].replace(" cores", ""))
              for m in ("8i0r", "4i4r", "0i8r")] + [("e10_lu_blas_all_n", INK, "x", "OpenBLAS, 8 cores")]
    for pre, col, mk, lab in series:
        pts = sorted((int(r["n"]), fl(r["t_update_median_s"]), fl(r["backward_error"])) for r in rows
                     if r["label"].startswith(pre) and stable(r))
        ls = "--" if "blas" in pre else "-"
        axes[0].plot([a for a, _, _ in pts], [b for _, b, _ in pts], color=col, marker=mk, ls=ls, ms=3, label=lab)
        axes[1].plot([a for a, _, _ in pts], [c for _, _, c in pts], color=col, marker=mk, ls=ls, ms=3)
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        logticks(ax, "x", [1024, 2048, 4096], lambda v: f"{v // 1024}k" if v >= 1024 else str(v))
        ax.set_xlabel("matrix size $n$")
        ax.yaxis.set_minor_formatter(NullFormatter())
    axes[0].set_ylabel("trailing-update time (s)")
    axes[1].set_ylabel("backward error")
    axes[1].set_ylim(1e-16, 1e-13)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.2),
               fontsize=6.5)
    finish(fig, ctx, 12, "lu_application", [p], "blocked LU with partial pivoting, block 256 "
           "(benchmarks/tools/lu_time.c); only the trailing update differs between methods; the "
           "Ozaki-II factors are the same bits in every engine mix; medians")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--campaign", required=True)
    a.add_argument("--accuracy", required=True)
    a.add_argument("--src", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--only", default="")
    o = a.parse_args()
    ctx = Ctx(o.campaign, o.accuracy, o.src, o.out)
    jobs = {1: fig1, 2: fig2, 3: fig3, 4: fig4, 6: fig6, 7: fig7, 9: fig9, 10: fig10, 11: fig11, 12: fig12}
    only = {int(x) for x in o.only.split(",")} if o.only else set(jobs)
    for k in sorted(only):
        msg = jobs[k](ctx)
        if msg:
            print(f"figure {k}: skipped ({msg})")


if __name__ == "__main__":
    main()
