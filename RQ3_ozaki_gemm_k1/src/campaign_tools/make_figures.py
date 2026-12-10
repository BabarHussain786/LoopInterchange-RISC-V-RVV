#!/usr/bin/env python3
"""Figures 2-8 of Ozaki-II GEMM (roadmap Section 5) from the clean campaign data.

    python3 make_figures.py --accuracy <host campaign> --performance <K1 campaign> --out ../figures
    python3 make_figures.py --from-manifest <results folder> --out ../figures [--only 2,4]

--from-manifest takes, for each figure, the newest campaign listed in MANIFEST.csv with
status "collected". Every figure is drawn only from campaign files (no hand-entered
numbers); a figure whose data is missing is skipped with the reason. Figures from a
dry run (QEMU or --quick) carry a "NOT VALID" banner.

Figure 1 (pipeline mapping) is a design figure, not data, and is not drawn here.
Output per figure: <out>/figNN_<name>/figNN.png and .pdf, and sources.json (the
campaign files used).
"""
import argparse
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

# Palette (dataviz reference palette, light surface; first three categorical slots
# validate all-pairs; the stacked stages use the adjacent order of slots 1-5).
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
ORDINAL = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]       # blue steps 250/400/550/700
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
CRIT = "#d03b3b"
FIG = {2: "fig02_accuracy_vs_products", 3: "fig03_native_baselines", 4: "fig04_time_breakdown",
       5: "fig05_accuracy_vs_time_pareto", 6: "fig06_size_breakeven_model", 7: "fig07_heterogeneous_split",
       8: "fig08_validation_summary"}
CLASSES = ["uniform", "gaussian", "outliers", "cancellation", "wide_exponent"]


def rd(path):
    try:
        with open(path, newline="") as f:
            return list(csv.DictReader(f))
    except OSError:
        return []


def fl(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#b9b8b2")
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)


def dry(campaign):
    st = json.loads((campaign / "metadata/stages.json").read_text())
    o = st.get("options", {})
    return bool(o.get("qemu") or o.get("quick"))


def finish(fig, num, out, sources, invalid):
    folder = out / FIG[num]
    folder.mkdir(parents=True, exist_ok=True)
    if invalid:
        fig.suptitle("NOT VALID: dry run (QEMU or --quick), not a result", color=CRIT, fontsize=9, y=0.995)
    fig.patch.set_facecolor(SURFACE)
    for ext in ("png", "pdf"):
        fig.savefig(folder / f"fig{num:02d}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    (folder / "sources.json").write_text(json.dumps({"files": [str(s) for s in sources], "dry_run": invalid},
                                                    indent=1))
    print(f"figure {num}: {folder}")


# ------------------------------------------------------------------ fig 2
def fig2(acc, out):
    rows = rd(acc / "clean/accuracy_summary.csv")
    if not rows:
        return "no accuracy summary"
    n = max(int(r["n"]) for r in rows)
    fig, axes = plt.subplots(1, 5, figsize=(13, 3), sharey=True)
    for ax, cls in zip(axes, CLASSES):
        style(ax)
        oz = sorted((int(r["int8_products"]), fl(r["max_scaled_median"]), fl(r["max_scaled_max"]))
                    for r in rows if r["method"] == "ozaki2" and r["class"] == cls and int(r["n"]) == n)
        if oz:
            x = [a for a, _, _ in oz]
            ax.plot(x, [max(b, 1e-30) for _, b, _ in oz], color=SLOTS[0], lw=1.5, marker="o", ms=4,
                    label="Scheme II (median over seeds)")
            ax.fill_between(x, [max(b, 1e-30) for _, b, _ in oz], [max(c, 1e-30) for _, _, c in oz],
                            color=SLOTS[0], alpha=0.15, lw=0, label="largest over seeds")
        for method, ls, lab in (("native_fp64", "--", "native FP64"), ("native_fp32", ":", "native FP32")):
            v = [fl(r["max_scaled_median"]) for r in rows if r["method"] == method and r["class"] == cls
                 and int(r["n"]) == n]
            if v:
                ax.axhline(v[0], color=INK2, ls=ls, lw=1)
                ax.annotate(lab, (1.0, v[0]), xycoords=("axes fraction", "data"), ha="right", va="bottom",
                            fontsize=7, color=INK2)
        ax.set_yscale("log")
        ax.set_title(cls.replace("_", " "), fontsize=9, color=INK)
        ax.set_xlabel("INT8 products", fontsize=8)
    axes[0].set_ylabel("max scaled error |C−c| / (|A||B|)", fontsize=8)
    axes[0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.text(0.5, 1.02, f"Error versus number of INT8 products (n = {n})", ha="center", fontsize=10, color=INK)
    finish(fig, 2, out, [acc / "clean/accuracy_summary.csv"], dry(acc))


# ------------------------------------------------------------------ fig 3
def fig3(perf, out):
    rows = [r for r in rd(perf / "clean/p2_native_summary.csv") if r["source"] == "p2_tuning.csv"]
    if not rows:
        return "no native tuning data (P2)"
    sel = json.loads((perf / "clean/p2_selected.json").read_text()) if (perf / "clean/p2_selected.json").exists() else {}
    panels = [(p, t) for p in ("fp64", "fp32") for t in ("8x4", "8x8")]
    fig, axes = plt.subplots(2, 2, figsize=(13, 6.5), sharey="row", gridspec_kw={"hspace": 0.45})
    for ax, (prec, tile) in zip(axes.flat, panels):  # noqa: B007
        style(ax)
        rr = [r for r in rows if r["precision"] == prec and r["tile"] == tile]
        lmul_order = {"mf2": 0, "1": 1, "2": 2, "4": 3, "8": 4}
        keys = sorted({(r["lmul"], int(r["unroll"])) for r in rr}, key=lambda k: (lmul_order[k[0]], k[1]))
        xs = range(len(keys))
        for i, pack in enumerate(("rq2", "once")):
            v = {(r["lmul"], int(r["unroll"])): fl(r["gflops_median"]) for r in rr if r["packing"] == pack}
            ax.bar([x + (i - 0.5) * 0.4 for x in xs], [v.get(k, 0) for k in keys], width=0.38,
                   color=SLOTS[i], label=f"packing {pack}", edgecolor=SURFACE, linewidth=1)
        best = sel.get(prec)
        if best and f"_{tile}_" in best["kernel"]:
            k = best["kernel"].split("lmul")[1]
            lm, un = k.split("_unroll")
            if (lm, int(un)) in keys:
                xb = keys.index((lm, int(un)))
                ax.annotate("selected", (xb, ax.get_ylim()[1] * 0.95), ha="center", fontsize=7, color=INK)
        ax.set_xticks(list(xs))
        ax.set_xticklabels([f"{l}/{u}" for l, u in keys], fontsize=6, rotation=90)
        ax.set_title(f"{prec.upper()} {tile}", fontsize=9, color=INK)
    for ax in axes[:, 0]:
        ax.set_ylabel("GFLOP/s (median)", fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel("LMUL / unroll", fontsize=8)
    axes[0, 0].legend(fontsize=7, frameon=False)
    n = rows[0]["n"]
    fig.text(0.5, 1.0, f"Native RVV GEMM kernels, 1 thread, n = {n}", ha="center", fontsize=10, color=INK)
    finish(fig, 3, out, [perf / "clean/p2_native_summary.csv", perf / "clean/p2_selected.json"], dry(perf))


# ------------------------------------------------------------------ fig 4
STAGES = [("t_shift_median_s", "shifts"), ("t_convert_median_s", "conversion"),
          ("t_products_median_s", "INT8 products (incl. packing)"), ("t_reduce_median_s", "reduction mod m"),
          ("t_reconstruct_median_s", "reconstruction (CRT)")]


def chosen(perf, cls="uniform", target="fp64"):
    p = perf / "clean/p5_chosen_settings.json"
    if p.exists():
        d = json.loads(p.read_text())
        if d.get(cls, {}).get(target):
            return str(d[cls][target])
    return None


def fig4(perf, out):
    rows = [r for r in rd(perf / "clean/scheme2_stage_medians.csv") if r["stage"] in ("P3", "P5")
            and r["class"] == "uniform" and r["backend"] in ("rvv", "ime")]
    if not rows:
        return "no Scheme II timing (P3/P5)"
    mods = chosen(perf) or max((r["moduli"] for r in rows), key=lambda m: sum(x["moduli"] == m for x in rows))
    rows = [r for r in rows if r["moduli"] == mods]
    rows.sort(key=lambda r: r["stage"] != "P3")   # P3 first; P5 only where P3 has no entry
    bars = sorted({(r["backend"], int(r["n"])) for r in rows})
    fig, ax = plt.subplots(figsize=(8, 3.6))
    style(ax)
    for i, (b, n) in enumerate(bars):
        r = next(x for x in rows if x["backend"] == b and int(x["n"]) == n)
        tot = fl(r["t_total_median_s"])
        left = 0
        for j, (col, lab) in enumerate(STAGES):
            w = fl(r[col]) / tot * 100
            ax.barh(i, w, left=left, color=SLOTS[j], edgecolor=SURFACE, linewidth=1.5, label=lab if i == 0 else None)
            left += w
        ax.annotate(f"{tot:.3g} s", (101, i), va="center", fontsize=7, color=INK2, annotation_clip=False)
    ax.set_yticks(range(len(bars)))
    ax.set_yticklabels([f"{b.upper()}-only, n = {n}" for b, n in bars], fontsize=8)
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of the total time (%)", fontsize=8)
    ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    ax.set_title(f"Scheme II time per stage, {mods} moduli (uniform inputs)", fontsize=10, color=INK)
    finish(fig, 4, out, [perf / "clean/scheme2_stage_medians.csv"], dry(perf))


# ------------------------------------------------------------------ fig 5
def fig5(acc, perf, out):
    a = rd(acc / "clean/accuracy_summary.csv") if acc else []
    t = rd(perf / "clean/scheme2_stage_medians.csv") if perf else []
    nat = rd(perf / "clean/p2_native_summary.csv") if perf else []
    if not a or not t:
        return "needs the accuracy summary (A3) and Scheme II timing (P3)"
    t = [r for r in t if r["class"] == "uniform" and r["backend"] in ("rvv", "ime") and r["stage"] == "P3"]
    na = {int(r["n"]) for r in a}
    common = sorted(na & {int(r["n"]) for r in t})
    n = common[-1] if common else max(int(r["n"]) for r in t)
    na_n = n if n in na else max(na)
    err = {r["moduli"]: fl(r["max_scaled_median"]) for r in a if r["method"] == "ozaki2" and r["class"] == "uniform"
           and int(r["n"]) == na_n}
    fig, ax = plt.subplots(figsize=(6.5, 4))
    style(ax)
    for i, b in enumerate(("rvv", "ime")):
        pts = sorted((fl(r["t_total_median_s"]), err[r["moduli"]], r["moduli"]) for r in t
                     if r["backend"] == b and int(r["n"]) == n and r["moduli"] in err)
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=SLOTS[i], lw=1.5, marker="o", ms=5,
                    label=f"Scheme II, {b.upper()}-only")
            for x, y, m in pts:
                ax.annotate(m, (x, y), textcoords="offset points", xytext=(4, 2), fontsize=6, color=INK2)
    for prec, mk, method in (("fp64", "s", "native_fp64"), ("fp32", "D", "native_fp32")):
        tt = [fl(r["t_total_median_s"]) for r in nat if r["source"] == "p2_native.csv" and r["precision"] == prec
              and int(r["n"]) == n and r["threads"] == "1"]
        ee = [fl(r["max_scaled_median"]) for r in a if r["method"] == method and r["class"] == "uniform"
              and int(r["n"]) == na_n]
        if tt and ee:
            ax.plot(tt[0], ee[0], mk, color=INK, ms=7, label=f"native {prec.upper()} (tuned, 1 thread)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("time (s, median)", fontsize=8)
    ax.set_ylabel("max scaled error (median)", fontsize=8)
    ax.legend(fontsize=7, frameon=False)
    note = "" if na_n == n else f"; error at n = {na_n}"
    ax.set_title(f"Accuracy versus time, uniform inputs, n = {n}{note} (labels: moduli)", fontsize=9, color=INK)
    finish(fig, 5, out, [acc / "clean/accuracy_summary.csv", perf / "clean/scheme2_stage_medians.csv",
                         perf / "clean/p2_native_summary.csv"], dry(acc) or dry(perf))


# ------------------------------------------------------------------ fig 6
def fig6(perf, out):
    t = [r for r in rd(perf / "clean/scheme2_stage_medians.csv") if r["class"] == "uniform"
         and r["backend"] in ("rvv", "ime") and r["stage"] in ("P3", "P5")]
    pred = rd(perf / "clean/model_predictions.csv")
    nat = [r for r in rd(perf / "clean/p2_native_summary.csv") if r["source"] == "p2_native.csv" and r["threads"] == "1"]
    if not t:
        return "no Scheme II timing"
    mods = chosen(perf) or max((r["moduli"] for r in t), key=lambda m: sum(x["moduli"] == m for x in t))
    fig, ax = plt.subplots(figsize=(6.5, 4))
    style(ax)
    for i, b in enumerate(("rvv", "ime")):
        by_n = {}
        for r in sorted(t, key=lambda r: r["stage"] != "P3"):   # P3 first, P5 only for missing sizes
            if r["backend"] == b and r["moduli"] == mods:
                by_n.setdefault(int(r["n"]), fl(r["t_total_median_s"]))
        pts = sorted(by_n.items())
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "o", color=SLOTS[i], ms=6,
                    label=f"Scheme II {b.upper()}-only, measured")
        pp = sorted({(int(r["n"]), fl(r["predicted_s"])) for r in pred if r["backend"] == b and r["moduli"] == mods
                     and r["class"] == "uniform"})
        if pp:
            ax.plot([p[0] for p in pp], [p[1] for p in pp], "-", color=SLOTS[i], lw=1.5, label="model")
    for prec, ls in (("fp64", "--"), ("fp32", ":")):
        pts = sorted({(int(r["n"]), fl(r["t_total_median_s"])) for r in nat if r["precision"] == prec})
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], ls, color=INK, lw=1.2, marker="s", ms=4,
                    label=f"native {prec.upper()} (tuned, 1 thread)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("matrix size n (m = k = n)", fontsize=8)
    ax.set_ylabel("time (s, median)", fontsize=8)
    ax.legend(fontsize=7, frameon=False)
    ax.set_title(f"Time versus size, {mods} moduli (uniform inputs)", fontsize=9, color=INK)
    finish(fig, 6, out, [perf / "clean/scheme2_stage_medians.csv", perf / "clean/model_predictions.csv",
                         perf / "clean/p2_native_summary.csv"], dry(perf))


# ------------------------------------------------------------------ fig 7
def fig7(perf, out):
    rows = [r for r in rd(perf / "clean/scheme2_stage_medians.csv") if r["stage"] == "P4"]
    if not rows:
        return "no split sweep (P4)"
    sizes = sorted({int(r["n"]) for r in rows})
    fig, ax = plt.subplots(figsize=(6.5, 4))
    style(ax)
    for i, n in enumerate(sizes):
        rr = [r for r in rows if int(r["n"]) == n]
        st = sorted((fl(r["split"].split(":")[1]), fl(r["t_total_median_s"])) for r in rr
                    if r["split"].startswith("static"))
        col = ORDINAL[min(i, 3) if len(sizes) <= 4 else int(i * 3 / (len(sizes) - 1))]
        if st:
            ax.plot([s[0] for s in st], [s[1] for s in st], "-o", color=col, lw=1.5, ms=4, label=f"n = {n}")
        dy = [fl(r["t_total_median_s"]) for r in rr if r["split"].startswith("dynamic")]
        if dy:
            ax.plot([1.08], dy, "D", color=col, ms=6)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1, 1.08])
    ax.set_xticklabels(["0\nRVV only", "0.25", "0.5", "0.75", "1\nIME only", "dyn."], fontsize=7)
    ax.set_xlabel("share of the INT8 products given to the IME workers", fontsize=8)
    ax.set_ylabel("time (s, median)", fontsize=8)
    ax.set_yscale("log")
    ax.legend(fontsize=7, frameon=False)
    m = rows[0]["moduli"]
    sim = any(r.get("ime_as_rvv") == "1" for r in rows)
    ax.set_title(f"Heterogeneous split, {m} moduli" + (" (IME workers simulated with RVV)" if sim else ""),
                 fontsize=9, color=INK)
    finish(fig, 7, out, [perf / "clean/scheme2_stage_medians.csv"], dry(perf) or sim)


# ------------------------------------------------------------------ fig 8
def fig8(acc, perf, out):
    items = []
    if acc:
        items += [("host A1: " + r["check"], r["status"]) for r in rd(acc / "raw/a1_gate.csv")]
    if perf:
        items += [("performance P1: " + r["check"], r["status"]) for r in rd(perf / "raw/p1_gate.csv")]
        bi = rd(perf / "clean/scheme2_bit_identity.csv")
        if bi:
            same = sum(r["distinct_digests"] == "1" for r in bi)
            items.append((f"performance P3-P5: one result per input over all back-ends and runs ({same}/{len(bi)})",
                          "pass" if same == len(bi) else "fail"))
    if not items:
        return "no gate data"
    fig, ax = plt.subplots(figsize=(8, 0.28 * len(items) + 0.8))
    ax.axis("off")
    good = {"pass", "identical"}
    for i, (what, st) in enumerate(reversed(items)):
        ok = st in good
        sym, colr = ("✓", "#0ca30c") if ok else (("–", INK2) if st == "unavailable" else ("✗", CRIT))
        ax.text(0.0, i, sym, color=colr, fontsize=10, va="center", fontweight="bold")
        ax.text(0.03, i, what, color=INK, fontsize=8, va="center")
        ax.text(0.97, i, st, color=INK2, fontsize=8, va="center", ha="right")
    ax.set_ylim(-0.7, len(items) - 0.3)
    ax.set_xlim(0, 1)
    ax.set_title("Validation summary (exactness and bit-equality gates)", fontsize=10, color=INK, loc="left")
    srcs = ([acc / "raw/a1_gate.csv"] if acc else []) + ([perf / "raw/p1_gate.csv"] if perf else [])
    finish(fig, 8, out, srcs, (dry(acc) if acc else False) or (dry(perf) if perf else False))


def from_manifest(ds):
    acc = perf = None
    rows = [r for r in rd(Path(ds) / "MANIFEST.csv") if r["status"] == "collected"]
    for r in rows:
        p = Path(ds) / r["dataset_folder"]
        if r["dataset_folder"].startswith("accuracy_host/"):
            acc = p if not acc or p.name > acc.name else acc
        if r["dataset_folder"].startswith("performance_k1/"):
            perf = p if not perf or p.name > perf.name else perf
    return acc, perf


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--accuracy")
    ap.add_argument("--performance")
    ap.add_argument("--from-manifest", help="results folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only")
    a = ap.parse_args()
    acc = Path(a.accuracy) if a.accuracy else None
    perf = Path(a.performance) if a.performance else None
    if a.from_manifest:
        ma, mp = from_manifest(a.from_manifest)
        acc, perf = acc or ma, perf or mp
    out = Path(a.out)
    only = {int(x) for x in a.only.split(",")} if a.only else set(FIG)
    jobs = {2: lambda: fig2(acc, out) if acc else "no accuracy campaign",
            3: lambda: fig3(perf, out) if perf else "no performance campaign",
            4: lambda: fig4(perf, out) if perf else "no performance campaign",
            5: lambda: fig5(acc, perf, out),
            6: lambda: fig6(perf, out) if perf else "no performance campaign",
            7: lambda: fig7(perf, out) if perf else "no performance campaign",
            8: lambda: fig8(acc, perf, out)}
    skipped = 0
    for num in sorted(only & set(jobs)):
        why = jobs[num]()
        if why:
            print(f"figure {num}: skipped ({why})")
            skipped += 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
