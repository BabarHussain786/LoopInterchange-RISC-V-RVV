"""Train the FP32 recurrent detector and evaluate GRU/RMS on held-out recordings."""
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn


AXES = ("X", "Y", "Z")
RATES = {"jinan": 20_000, "paderborn": 64_000}
JINAN_HOLDOUT = {"manual": (1, 1), "steady": (1, 1), "ramp_up": (1, 1),
                 "sine": (4, 5), "triangle": (5, 4)}


class GRULayer(nn.Module):
    """Reset-after GRU with ReLU candidate and sigmoid update/reset gates."""
    def __init__(self, input_size, width):
        super().__init__()
        self.input = nn.Linear(input_size, width * 3)
        self.hidden = nn.Linear(width, width * 3)

    def forward(self, sequence):
        x_gates = self.input(sequence)
        state = sequence.new_zeros(sequence.shape[0], self.hidden.in_features)
        states = []
        for term in x_gates.unbind(dim=1):
            xz, xr, xn = term.chunk(3, dim=-1)
            hz, hr, hn = self.hidden(state).chunk(3, dim=-1)
            z = torch.sigmoid(xz + hz)
            r = torch.sigmoid(xr + hr)
            state = z * state + (1 - z) * torch.relu(xn + r * hn)
            states.append(state)
        return torch.stack(states, dim=1)


class Detector(nn.Module):
    def __init__(self, widths):
        super().__init__()
        self.layers = nn.ModuleList(
            GRULayer(previous, width) for previous, width in zip((3, *widths), widths)
        )
        self.output = nn.Linear(widths[-1], 3)

    def forward(self, x):
        steps = x.shape[1]
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i == 1:
                x = x[:, -1:, :].expand(-1, steps, -1)
        return self.output(x)


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No records to write to {path}")
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def jinan_split(dataset_dir, rng):
    verified = json.loads((dataset_dir / "prepared" / "waveform_validation.json").read_text())
    if not verified["waveforms_validated"]:
        raise ValueError("Validate the raw waveforms with prepare_dataset.py first.")
    rows = read_csv(dataset_dir / "prepared" / "recordings.csv")
    profiles = read_csv(dataset_dir / "prepared" / "shared_profiles.csv")
    by_type = defaultdict(list)
    for profile in profiles:
        by_type[profile["condition_type"]].append(profile["profile"])
    if set(by_type) != set(JINAN_HOLDOUT):
        raise ValueError(f"Unexpected profile families: {list(by_type)}")
    split = {}
    for family, ids in sorted(by_type.items()):
        shuffled = rng.permutation(sorted(ids))
        val, test = JINAN_HOLDOUT[family]
        if len(ids) <= val + test:
            raise ValueError(f"Too few profiles in {family}")
        for i, profile in enumerate(shuffled):
            split[profile] = "val" if i < val else "test" if i < val + test else "train"
    result = []
    for row in rows:
        result.append({
            "recording": f"{Path(row['hdf5_file']).stem}/{row['profile']}",
            "group": row["profile"],
            "location": f"raw/{row['hdf5_file']}",
            "trace": row["profile"],
            "state": row["health_state"],
            "family": row["condition_type"],
            "duration_s": row["duration_s"],
            "split": split.get(row["profile"], "ramp_down"),
        })
    return result


def paderborn_split(dataset_dir, rng):
    tagged = []
    pattern = re.compile(r"(N\d+_M\d+_F\d+)_(K(?:00|A|I|B)\d+)_(\d+)$", re.I)
    for path in sorted(dataset_dir.rglob("*.mat")):
        match = pattern.fullmatch(path.stem)
        if match:
            condition, bearing, _ = match.groups()
            bearing = bearing.upper()
            is_healthy = bearing.startswith("K00")
            tagged.append({
                "recording": path.stem,
                "group": bearing,
                "location": path.relative_to(dataset_dir).as_posix(),
                "trace": "",
                "state": "healthy" if is_healthy else bearing[:2],
                "family": condition,
                "duration_s": 4,
            })
    if len({r["recording"] for r in tagged}) != len(tagged):
        raise ValueError("Duplicate Paderborn recording names")
    healthy = sorted({r["group"] for r in tagged if r["state"] == "healthy"})
    if len(healthy) < 3 or not any(r["state"] != "healthy" for r in tagged):
        raise ValueError("Extract Paderborn files with at least three healthy bearings and faulty bearings")
    healthy = rng.permutation(healthy)
    assignment = {bearing: "train" if i < len(healthy) - 2 else "val" if i == len(healthy) - 2 else "test"
                  for i, bearing in enumerate(healthy)}
    return [{**r, "split": assignment.get(r["group"], "test")} for r in tagged]


def load_signal(dataset_dir, dataset, row, samples_per_step):
    path = dataset_dir / row["location"]
    if dataset == "jinan":
        import h5py
        with h5py.File(path, "r") as source:
            group = source[row["trace"]]
            signal = np.column_stack([group[axis][:] for axis in AXES])
    else:
        from scipy.io import loadmat
        data = loadmat(path, simplify_cells=True, variable_names=[path.stem])
        channels = data[path.stem]["Y"]
        wanted = ("vibration_1", "phase_current_1", "phase_current_2")
        signals = {str(c["Name"]).strip().casefold(): c["Data"] for c in channels}
        try:
            axes = [np.ravel(signals[key]) for key in wanted]
        except KeyError as error:
            raise ValueError(f"Missing Paderborn channel {error} in {path} (found {list(signals)})") from error
        if len({len(axis) for axis in axes}) != 1:
            lengths = dict(zip(wanted, map(len, axes)))
            raise ValueError(f"Check the channel time alignment in {path}: {lengths}")
        signal = np.column_stack(axes)
    signal = np.asarray(signal, dtype=np.float32)
    if not np.isfinite(signal).all():
        raise ValueError(f"Nonfinite samples in {row['recording']}")
    n = len(signal) // samples_per_step
    return signal[:n * samples_per_step].reshape(n, samples_per_step, 3).mean(axis=1)


def windows_for(signal, steps, stride, max_windows=0):
    starts = np.arange(0, len(signal) - steps + 1, stride)
    if max_windows and len(starts) > max_windows:
        starts = starts[np.linspace(0, len(starts) - 1, max_windows, dtype=int)]
    view = np.lib.stride_tricks.sliding_window_view(signal, steps, axis=0).swapaxes(1, 2)
    return starts, np.ascontiguousarray(view[starts], dtype=np.float32)


def read_windows(dataset_dir, run, row, limit=0):
    signal = load_signal(dataset_dir, run["dataset"], row, run["samples_per_step"])
    signal = (signal - np.asarray(run["mean"], np.float32)) / np.asarray(run["scale"], np.float32)
    return windows_for(signal, run["steps"], run["stride"], limit)


def fp_scores(model, values, batch_size):
    result = []
    with torch.inference_mode():
        for first in range(0, len(values), batch_size):
            x = torch.from_numpy(values[first:first + batch_size])
            result.append((model(x) - x).square().mean((1, 2)).numpy())
    return np.concatenate(result)


def score_rows(row, starts, scores, threshold, detector, run):
    return [{
        "recording": row["recording"], "profile": row["group"], "family": row["family"],
        "split": row["split"], "state": row["state"], "detector": detector,
        "sample_offset": int(start) * run["samples_per_step"],
        "score": float(score), "threshold": threshold, "alert": int(score >= threshold),
    } for start, score in zip(starts, scores)]


def fit_model(args, run, rows, rng):
    train_signals = [load_signal(args.dataset_dir, args.dataset, row, args.samples_per_step)
                     for row in rows if row["split"] == "train" and row["state"] == "healthy"]
    if not train_signals or any(len(signal) < args.steps for signal in train_signals):
        raise ValueError("Insufficient healthy training samples for the chosen window")
    pool = np.concatenate(train_signals)
    mean = np.mean(pool, axis=0, dtype=np.float64).astype(np.float32)
    scale = np.maximum(np.std(pool, axis=0, dtype=np.float64), 1e-8).astype(np.float32)
    run.update(mean=mean.tolist(), scale=scale.tolist())
    del pool
    values = np.concatenate([windows_for((x - mean) / scale, args.steps, args.stride,
                                          args.max_train_windows)[1] for x in train_signals])
    del train_signals
    model = Detector(args.widths)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(args.epochs):
        loss_sum = 0.0
        permutation = rng.permutation(len(values))
        for first in range(0, len(values), args.batch_size):
            batch = torch.from_numpy(values[permutation[first:first + args.batch_size]])
            optimizer.zero_grad(set_to_none=True)
            loss = (model(batch) - batch).square().mean()
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(batch)
        print(f"epoch {epoch + 1}: healthy train MSE {loss_sum / len(values):.6g}", flush=True)
    return model


def evaluate_model(model, args, run, rows):
    model.eval()
    calibration = {"gru_fp32": [], "rms": []}
    scored = []
    for row in rows:
        if run["validation_only"] and row["split"] != "val":
            continue
        healthy_validation = row["split"] == "val" and row["state"] == "healthy"
        if row["split"] == "train" or (row["split"] == "val"
                                      and not (healthy_validation or args.validation_study)):
            continue
        starts, values = read_windows(args.dataset_dir, run, row, run["eval_limit"])
        scores = {"gru_fp32": fp_scores(model, values, run["batch_size"]),
                  "rms": np.sqrt(np.square(values).mean(axis=(1, 2)))}
        if healthy_validation:
            for name, result in scores.items():
                calibration[name].append(result)
        scored.append((row, starts, scores))

    run["thresholds"] = {name: float(np.quantile(np.concatenate(result), run["quantile"]))
                         for name, result in calibration.items()}
    return [
        item for row, starts, scores in scored for name, result in scores.items()
        for item in score_rows(row, starts, result, run["thresholds"][name], name, run)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=RATES, default="jinan")
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--samples-per-step", type=int, default=16)
    parser.add_argument("--stride", type=int, default=32, help="GRU timesteps between windows")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-train-windows", type=int, default=128, help="Per healthy recording")
    parser.add_argument("--eval-limit", type=int, default=0, help="Per recording, 0 scores every window")
    parser.add_argument("--widths", type=int, nargs=4, default=[100, 50, 50, 100])
    parser.add_argument("--quantile", type=float, default=.95)
    parser.add_argument("--seed", type=int, default=1991)
    validation = parser.add_mutually_exclusive_group()
    validation.add_argument("--validation-only", action="store_true",
                            help="Score only the healthy validation windows")
    validation.add_argument("--validation-study", action="store_true",
                            help="Score healthy and faulty validation windows, with healthy-only calibration")
    parser.add_argument("--score-reference", type=Path,
                        help="Reuse the saved model, split and settings in this reference directory")
    args = parser.parse_args()
    if (not 1 <= args.steps <= 4096 or not 1 <= args.stride <= args.steps or args.samples_per_step < 1
        or args.epochs < 1 or args.batch_size < 1 or args.threads < 1 or args.max_train_windows < 1
        or args.eval_limit < 0 or any(not 1 <= n <= 256 for n in args.widths)
        or not 0 < args.quantile < 1):
        parser.error("Invalid model, window or calibration settings")
    if args.score_reference:
        run = json.loads((args.score_reference / "reference.json").read_text())
        rows = read_csv(args.score_reference / "split.csv")
    else:
        run = {key: getattr(args, key) for key in ("dataset", "steps", "samples_per_step", "stride", "epochs",
                "batch_size", "threads", "max_train_windows", "eval_limit", "widths", "quantile", "seed")}
        run["sample_rate_hz"] = RATES[args.dataset]
        run["period_ns"] = round(args.stride * args.samples_per_step * 1e9 / RATES[args.dataset])
        rng = np.random.default_rng(args.seed)
        rows = (jinan_split if args.dataset == "jinan" else paderborn_split)(args.dataset_dir, rng)
    if args.validation_study and not any(row["split"] == "val" and row["state"] != "healthy" for row in rows):
        parser.error("The split contains no faulty validation recordings for the detector study")

    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(run["seed"])
    torch.set_num_threads(run["threads"])
    torch.use_deterministic_algorithms(True)
    run["validation_only"] = args.validation_only or args.validation_study
    run["validation_study"] = args.validation_study
    run["torch_version"] = str(torch.__version__)
    run["numpy_version"] = np.__version__
    write_csv(args.out / "split.csv", rows)
    if args.score_reference:
        model = Detector(run["widths"])
        model.load_state_dict(torch.load(args.score_reference / "model_fp32.pt",
                                         map_location="cpu", weights_only=True))
    else:
        model = fit_model(args, run, rows, rng)
    prediction_rows = evaluate_model(model, args, run, rows)
    torch.save(model.state_dict(), args.out / "model_fp32.pt")
    write_csv(args.out / "fp32_scores.csv", prediction_rows)
    (args.out / "reference.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    print(f"FP32 reference and RMS saved to {args.out}")


if __name__ == "__main__":
    main()
