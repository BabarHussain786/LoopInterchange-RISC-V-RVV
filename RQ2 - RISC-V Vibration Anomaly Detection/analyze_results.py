"""Generate F1–F6 and T1–T3 from real measurements (or an explicit host smoke run)."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from run_campaign import PROTOCOL, scheduled_loads


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def table(path, rows):
    if not rows:
        raise ValueError(f"No data for {path.name}")
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save(fig, out, stem):
    fig.savefig(out / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def dataset_rows(reference, label):
    settings = json.loads((reference / "reference.json").read_text())
    groups = defaultdict(list)
    for row in read_rows(reference / "split.csv"):
        groups[row["split"]].append(row)
    result = []
    for split, rows in sorted(groups.items()):
        healthy = {r["recording"]: float(r.get("duration_s", 30 if label == "Jinan" else 4)) for r in rows if r["state"] == "healthy"}
        result.append({"dataset": label, "split": split, "groups": len({r["group"] for r in rows}),
                       "recordings": len(rows), "healthy_recordings": len(healthy),
                       "healthy_seconds": sum(healthy.values()),
                       "window_samples": settings["steps"] * settings["samples_per_step"],
                       "stride_samples": settings["stride"] * settings["samples_per_step"]})
    return result


def detection_summary(rows, label):
    groups = defaultdict(list)
    for row in rows:
        if row["split"] in ("test", "ramp_down"):
            groups[row["split"], row["detector"], row["state"]].append(row)
    return [{"dataset": label, "split": split, "detector": detector, "state": state,
             "recordings": len({r["recording"] for r in cases}), "windows": len(cases),
             "alerts": sum(int(r["alert"]) for r in cases),
             "alert_fraction": sum(int(r["alert"]) for r in cases) / len(cases)}
            for (split, detector, state), cases in sorted(groups.items())]


def workflow(out):
    fig, axis = plt.subplots(figsize=(7.1, 1.65))
    labels = ["Vibration\nwindows", "Ready\nqueue", "Dispatch\nRVV or IME", "GRU\nreconstruction", "Score\nand alert"]
    for i, label in enumerate(labels):
        box = FancyBboxPatch((i * 1.51, 0), 1.28, .65, boxstyle="round,pad=0.04",
                             facecolor="#e8f0f7", edgecolor="#284e70", linewidth=1)
        axis.add_patch(box)
        axis.text(i * 1.51 + .64, .32, label, ha="center", va="center")
        if i:
            axis.annotate("", (i * 1.51 - .045, .32), (i * 1.51 - .19, .32),
                          arrowprops={"arrowstyle": "->", "lw": 1})
    axis.set(xlim=(-.12, 7.5), ylim=(-.15, .81))
    axis.axis("off")
    save(fig, out, "F1_system")


def detection_figure(out, summary):
    fig, axes = plt.subplots(2, 1, figsize=(7.15, 5), sharey=True)
    for ax, split, label in zip(axes, ("test", "ramp_down"), ("Matched test profiles", "Unseen ramp-down profiles")):
        selected = [r for r in summary if r["split"] == split]
        states = sorted({r["state"] for r in selected}, key=lambda x: (x != "healthy", x))
        for index, (mode, legend, color) in enumerate((("rms", "RMS", "#777777"), ("gru_fp32", "FP32 GRU", "#185282"))):
            values = {r["state"]: r["alert_fraction"] for r in selected if r["detector"] == mode}
            ax.bar(np.arange(len(states)) + (index - .5) * .32, [values[s] for s in states], .32,
                   label=legend, color=color)
        ax.set(xticks=range(len(states)), xticklabels=[s.replace("_", " ") for s in states],
               ylim=(0, 1.05), title=label, ylabel="Alert fraction")
        ax.tick_params(axis="x", labelrotation=19)
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, out, "F2_detection_gru_rms")


def precision_figure(out, rows):
    def keyed(name):
        return {(r["recording"], r["sample_offset"]): r for r in rows
                if r["split"] == "test" and r["detector"] == name}
    fp, original, quant = (keyed(name) for name in ("gru_fp32", "gru_int8_original", "gru_int8"))
    if not fp or not fp.keys() == original.keys() == quant.keys():
        raise ValueError("FP32 and INT8 held-out window IDs differ")
    keys = sorted(fp)
    x = np.array([float(fp[k]["score"]) for k in keys])
    y = np.array([float(quant[k]["score"]) for k in keys])
    old = np.array([fp[k]["alert"] != original[k]["alert"] for k in keys])
    new = np.array([fp[k]["alert"] != quant[k]["alert"] for k in keys])
    changed = np.flatnonzero(old | new)
    sample = np.linspace(0, len(keys) - 1, min(10000, len(keys)), dtype=int)
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    ax.scatter(x[sample], y[sample], s=5, alpha=.28, color="#1e6091", rasterized=True, label="Test windows")
    if len(changed):
        ax.scatter(x[changed], y[changed], s=9, marker="x", color="#a23509", rasterized=True,
                   label="Alert changed at either threshold")
    ax.axvline(float(next(iter(fp.values()))["threshold"]), ls=":", color="0.35", label="FP32 threshold")
    ax.axhline(float(next(iter(quant.values()))["threshold"]), ls="--", color="0.25", label="INT8 threshold")
    ax.set(xlabel="FP32 reconstruction score", ylabel="INT8 reconstruction score")
    ax.legend(frameon=False, fontsize=8)
    save(fig, out, "F3_precision_and_alerts")
    return {"held_out_windows": len(keys), "changed_fixed_threshold": int(old.sum()),
            "changed_recalibrated": int(new.sum())}


def timing_data(campaigns, smoke):
    metadata = []
    capture = defaultdict(list)
    for campaign in campaigns:
        if not (campaign / "_SUCCESS").is_file():
            raise ValueError(f"Incomplete campaign: {campaign}")
        config = json.loads((campaign / "campaign.json").read_text())
        metadata.append(config)
        for row in read_rows(campaign / "timing.csv"):
            capture[row["board"], row["mode"], int(row["streams"])].append(row)
    boards = {item["board"] for item in metadata}
    if not smoke and (boards != {"k1", "k3"} or any(not item["actual_native"] for item in metadata)):
        raise ValueError("Provide both completed native K1 and K3 campaigns.")
    if not smoke and any(item.get("protocol") != PROTOCOL
                         or item.get("mode_loads") != scheduled_loads(item["streams"], native=True)
                         for item in metadata):
        raise ValueError("Both native campaigns must use the single-stream scalar and batched RVV protocol.")
    if len(boards) != len(metadata):
        raise ValueError("Provide one complete campaign per board")
    comparable = ("protocol", "modes", "mode_loads", "dataset", "trace_sha256", "model_sha256", "streams", "reps", "phase",
                  "deadline_ns", "miss_budget", "release_period_ns", "max_batch", "max_wait_ns")
    for item in metadata[1:]:
        if any(item.get(field) != metadata[0].get(field) for field in comparable):
            raise ValueError("Board campaigns used different workloads or scheduling settings")
    results = []
    for (board, mode, size), rows in sorted(capture.items()):
        per_round = defaultdict(list)
        for row in rows:
            per_round[row["rep"]].append(int(row["miss"]))
        config = next(item for item in metadata if item["board"] == board)
        results.append({
            "board": board, "mode": mode, "streams": size, "count": len(rows),
            "p99_ms": np.quantile([int(r["latency_ns"]) for r in rows], .99) / 1e6,
            "miss_fraction": np.mean([int(r["miss"]) for r in rows]),
            "worst_round_miss_fraction": max(np.mean(v) for v in per_round.values()),
            "ime_window_fraction": np.mean([r["backend"] == "ime" for r in rows]),
            "matrix": np.mean([int(r["matrix_ns"]) for r in rows]) / 1e6 if "matrix_ns" in rows[0] else None,
            "idle_wakeup": np.mean([int(r["idle_wakeup_ns"]) for r in rows]) / 1e6
                           if "idle_wakeup_ns" in rows[0] else None,
            "eligible": int(all(np.mean(v) <= config["miss_budget"] for v in per_round.values())),
            **{stage: np.mean([int(r[f"{stage}_ns"]) for r in rows]) / 1e6
               for stage in ("queue", "packing", "inference", "scoring")},
        })
    return metadata, results


def board_figures(out, metadata, summary):
    boards = [config["board"] for config in metadata]
    modes = sorted({r["mode"] for r in summary})
    capacity_modes = [mode for mode in modes if mode != "scalar"] if all(
        config["actual_native"] for config in metadata) else modes
    colors = {"scalar": "#888888", "rvv": "#2363a0", "rvv-batch": "#753984",
              "ime": "#bd470c", "dispatch": "#147653"}
    fig, axes = plt.subplots(1, len(boards), figsize=(3.6 * len(boards), 3.1), squeeze=False)
    for board, ax in zip(boards, axes[0]):
        conf = next(x for x in metadata if x["board"] == board)
        for mode in modes:
            rows = [r for r in summary if r["board"] == board and r["mode"] == mode]
            ax.plot([r["streams"] for r in rows], [r["p99_ms"] for r in rows],
                    color=colors[mode], marker="o", label=mode)
        ax.axhline(conf["deadline_ns"] / 1e6, color="black", ls="--", lw=.9, label="Deadline")
        ax.set(xlabel="Concurrent streams", ylabel="p99 latency (ms)", title=board.upper(),
               xticks=conf["streams"])
        ax.ticklabel_format(axis="y", style="plain")
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, out, "F4_p99_latency_scaling")

    fig, axes = plt.subplots(1, len(boards), figsize=(3.7 * len(boards), 3.1), squeeze=False)
    figc, axc = plt.subplots(figsize=(6, 3.2))
    stage_colors = ["#9ab7cf", "#deaa77", "#2c5579", "#6a967d"]
    capacity = []
    for i, (board, ax) in enumerate(zip(boards, axes[0])):
        board_rows = [r for r in summary if r["board"] == board]
        size = max(r["streams"] for r in board_rows)
        group = [r for r in board_rows if r["streams"] == size]
        base = np.zeros(len(group))
        for stage, color in zip(("queue", "packing", "inference", "scoring"), stage_colors):
            values = np.array([r[stage] for r in group])
            ax.bar([r["mode"] for r in group], values, bottom=base, label=stage, color=color)
            base += values
        ax.set(title=f"{board.upper()}, {size} streams", ylabel="Mean time per window (ms)")
        ax.tick_params(axis="x", labelrotation=15)
        limits = []
        for mode in capacity_modes:
            tests = [r for r in board_rows if r["mode"] == mode]
            eligible = [r["streams"] for r in tests if r["eligible"]]
            limit = max(eligible, default=0)
            limits.append(limit)
            capacity.append({"board": board, "mode": mode, "highest_passing_tested_count": limit,
                             "largest_tested_count": max((r["streams"] for r in tests), default=0)})
        width = .72 / len(boards)
        axc.bar(np.arange(len(capacity_modes)) + width * (i - (len(boards) - 1) / 2),
                limits, width, label=board.upper())
    axes[0][0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, out, "F5_time_breakdown")
    axc.set(xticks=range(len(capacity_modes)), xticklabels=capacity_modes, ylabel="Highest passing load (streams)")
    axc.legend(frameon=False)
    save(figc, out, "F6_tested_capacity")
    table(out / "capacity_data.csv", capacity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--int8", required=True, type=Path)
    parser.add_argument("--campaign", required=True, nargs="+", type=Path)
    parser.add_argument("--paderborn-reference", type=Path)
    parser.add_argument("--paderborn-int8", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--host-smoke", action="store_true")
    args = parser.parse_args()
    if bool(args.paderborn_reference) != bool(args.paderborn_int8):
        parser.error("Provide both Paderborn analysis folders together")
    args.out.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "pdf.fonttype": 42})
    rows = read_rows(args.reference / "fp32_scores.csv") + read_rows(args.int8 / "int8_scores.csv")
    summary = detection_summary(rows, "Jinan")
    dataset = dataset_rows(args.reference, "Jinan")
    if args.paderborn_reference:
        peer = read_rows(args.paderborn_reference / "fp32_scores.csv") + read_rows(args.paderborn_int8 / "int8_scores.csv")
        summary.extend(detection_summary(peer, "Paderborn"))
        dataset.extend(dataset_rows(args.paderborn_reference, "Paderborn"))
    metadata, timing = timing_data(args.campaign, args.host_smoke)
    workflow(args.out)
    detection_figure(args.out, summary)
    agreement = precision_figure(args.out, rows)
    board_figures(args.out, metadata, timing)
    table(args.out / "T1_datasets_and_splits.csv", dataset)
    table(args.out / "T2_board_configuration.csv", [
        {"board": item["board"], "cpu": item["cpu"], "system": item["system"],
         "cpu_details": json.dumps(item.get("cpu_details", {})), "online_cpus": item.get("online_cpus"),
         "cache": json.dumps(item["cache"]), "governor": item["governor"], "ime_profile": item["native_ime_profile"]}
        for item in metadata
    ])
    table(args.out / "T3_detection_summary.csv", summary)
    table(args.out / "latency_data.csv", timing)
    (args.out / "precision_agreement.json").write_text(json.dumps(agreement, indent=2) + "\n", encoding="utf-8")
    print(f"Figures and tables saved to {args.out}")


if __name__ == "__main__":
    main()
