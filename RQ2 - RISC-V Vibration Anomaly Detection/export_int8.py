"""Export one matched signed-INT8 model and score its FP32 and INT8 decisions."""
import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch

from train_reference import Detector, read_csv, read_windows, score_rows, write_csv


def quantize(values, axis):
    peak = np.max(np.abs(values), axis=axis, keepdims=True)
    scale = np.where(peak > 0, np.maximum(peak / np.float32(127), np.finfo(np.float32).tiny), 1)
    scaled = values / scale
    rounded = np.copysign(np.floor(np.abs(scaled) + np.float32(.5)), scaled)
    return np.clip(rounded, -127, 127).astype(np.int8), scale.astype(np.float32)


def project_weights(linear):
    matrix = np.ascontiguousarray(linear.weight.detach().numpy().T, dtype=np.float32)
    weights, scale = quantize(matrix, axis=0)
    return weights, scale.ravel(), linear.bias.detach().numpy()


def layer_arrays(model):
    return [project_weights(linear) for layer in model.layers for linear in (layer.input, layer.hidden)] + [
        project_weights(model.output)
    ]


def project(values, proj):
    q, scale = quantize(values, axis=-1)
    w, wscale, bias = proj
    accum = q.astype(np.int32) @ w.astype(np.int32)
    return accum.astype(np.float32) * (scale * wscale) + bias


def sigmoid(values):
    return 1 / (1 + np.exp(-np.clip(values, -80, 80)))


def int8_scores(array, values, batch_size):
    results = []
    for first in range(0, len(values), batch_size):
        original = values[first:first + batch_size]
        sequence = original
        for layer in range(4):
            xg = project(sequence, array[2 * layer])
            width = xg.shape[-1] // 3
            hidden = np.zeros((len(original), width), dtype=np.float32)
            outputs = []
            for t in range(sequence.shape[1]):
                xz, xr, xn = np.split(xg[:, t, :], 3, axis=-1)
                hz, hr, hn = np.split(project(hidden, array[2 * layer + 1]), 3, axis=-1)
                z = sigmoid(xz + hz)
                r = sigmoid(xr + hr)
                hidden = z * hidden + (1 - z) * np.maximum(0, xn + r * hn)
                outputs.append(hidden)
            if layer == 1:
                sequence = np.broadcast_to(hidden[:, None, :], (len(original), original.shape[1], width))
            else:
                sequence = np.stack(outputs, axis=1)
        prediction = project(sequence, array[-1])
        diff = original.astype(np.float64) - prediction
        results.append(np.square(diff).mean(axis=(1, 2)).astype(np.float32))
    return np.concatenate(results)


def write_model(path, run, projections, threshold):
    with path.open("wb") as file:
        file.write(struct.pack("<4s5If", b"RVA1", run["steps"], *run["widths"], threshold))
        for weights, scale, bias in projections:
            file.write(weights.tobytes(order="C"))
            file.write(np.asarray(scale, dtype="<f4").tobytes())
            file.write(np.asarray(bias, dtype="<f4").tobytes())


def write_trace(path, values, period_ns):
    streams, windows, steps, axes = values.shape
    if axes != 3 or not 1 <= streams <= 64 or not windows:
        raise ValueError(f"Invalid replay trace shape {values.shape}")
    with path.open("wb") as file:
        file.write(struct.pack("<4sIIIQ", b"RVT1", steps, streams, windows, period_ns))
        file.write(np.asarray(values, dtype="<f4").tobytes(order="C"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--streams", type=int, default=64)
    parser.add_argument("--trace-windows", type=int, default=64,
                        help="Timing windows per stream. Use 0 for the shortest full recording.")
    parser.add_argument("--golden-windows", type=int, default=4)
    parser.add_argument("--quality-replay", action="store_true", help="Export all scored test and ramp-down windows for board replay")
    args = parser.parse_args()
    if not 1 <= args.streams <= 64 or args.trace_windows < 0 or args.golden_windows < 1:
        parser.error("Streams must be 1..64, timing windows nonnegative and golden windows positive.")
    args.out.mkdir(parents=True, exist_ok=False)
    run = json.loads((args.reference / "reference.json").read_text())
    if run.get("validation_only"):
        raise ValueError("An export requires the completed held-out reference run")
    rows = read_csv(args.reference / "split.csv")
    model = Detector(run["widths"])
    model.load_state_dict(torch.load(args.reference / "model_fp32.pt", map_location="cpu", weights_only=True))
    model.eval()
    projections = layer_arrays(model)
    validation = []
    measured = []
    validation_trace = []
    test_trace = []
    quality_traces = []
    if args.quality_replay:
        (args.out / "quality").mkdir()
    # Seeded shuffle avoids ordering the timing load by fault file name.
    candidates = [r["recording"] for r in rows if r["split"] == "test"]
    rng = np.random.default_rng(run["seed"])
    selected = list(rng.permutation(candidates)[:args.streams])
    if not selected:
        raise ValueError("No held-out recordings were found.")
    wanted = set(selected)

    for row in rows:
        if row["split"] == "train" or (row["split"] == "val" and row["state"] != "healthy"):
            continue
        starts, values = read_windows(args.dataset_dir, run, row, run["eval_limit"])
        scores = int8_scores(projections, values, run["batch_size"])
        measured.append((row, starts, scores))
        if args.quality_replay and row["split"] in ("test", "ramp_down"):
            relative = f"quality/recording_{len(quality_traces):04}.bin"
            write_trace(args.out / relative, values[None, :, :, :], run["period_ns"])
            quality_traces.append({"recording": row["recording"], "trace": relative})
        is_val = row["split"] == "val"
        if is_val:
            validation.append(scores)
        if is_val or row["recording"] in wanted:
            contiguous = read_windows(args.dataset_dir, run, row)[1] if run["eval_limit"] else values
            limit = args.trace_windows or None
            if is_val:
                # Full-duration timing does not need longer service calibration traces.
                validation_trace.append(contiguous[:limit if limit is not None else 64].copy())
            else:
                test_trace.append((row["recording"], contiguous[:limit].copy()))

    threshold = float(np.float32(np.quantile(np.concatenate(validation), run["quantile"])))
    original_threshold = run["thresholds"]["gru_fp32"]
    prediction_rows = [
        item for row, starts, scores in measured
        for name, value in (("gru_int8_original", original_threshold), ("gru_int8", threshold))
        for item in score_rows(row, starts, scores, value, name, run)
    ]
    write_csv(args.out / "int8_scores.csv", prediction_rows)
    if args.quality_replay:
        write_csv(args.out / "quality_manifest.csv", quality_traces)
    write_model(args.out / "model_int8.bin", run, projections, threshold)

    test_by_name = dict(test_trace)
    common_windows = min(len(values) for values in test_by_name.values())
    timing = np.stack([test_by_name[name][:common_windows] for name in selected])
    cal_windows = min(len(values) for values in validation_trace)
    # Validation traces may repeat during service calibration. Measured replay
    # streams each use a distinct held-out recording.
    calibration = np.stack([validation_trace[i % len(validation_trace)][:cal_windows]
                            for i in range(len(timing))])
    write_trace(args.out / "timing.bin", timing, run["period_ns"])
    write_trace(args.out / "calibration.bin", calibration, run["period_ns"])
    golden = timing[:min(len(timing), 8), :args.golden_windows]
    write_trace(args.out / "golden.bin", golden, run["period_ns"])
    with (args.out / "golden_scores.txt").open("w", encoding="utf-8", newline="\n") as file:
        for i in range(golden.shape[1]):
            for score in int8_scores(projections, golden[:, i, :, :], len(golden)):
                file.write(f"{score:.9g} {int(score >= threshold)}\n")
    manifest = {
        "dataset": run["dataset"], "sample_rate_hz": run["sample_rate_hz"],
        "period_ns": run["period_ns"], "steps": run["steps"], "streams": len(timing),
        "windows_per_stream": common_windows, "test_recordings": selected,
        "release_span_seconds": (common_windows - 1) * run["period_ns"] / 1e9,
        "threshold_fp32": original_threshold, "threshold_int8": threshold,
    }
    (args.out / "export.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"INT8 model, scores and replay traces saved to {args.out}")


if __name__ == "__main__":
    main()
