"""Calibrate service costs, run correctness checks and collect one E5–E7 campaign."""
import argparse
import csv
import hashlib
import io
import json
import random
import statistics
import subprocess
from pathlib import Path


STREAM_COUNTS = (1, 4, 8, 16, 32, 64)
NATIVE_MODES = ("scalar", "rvv", "rvv-batch", "ime", "dispatch")
PROTOCOL = "batched-rvv-v3"


def scheduled_loads(streams, native):
    if not native:
        return {"scalar": list(streams)}
    return {mode: [1] if mode == "scalar" else list(streams)
            for mode in NATIVE_MODES if mode != "scalar" or 1 in streams}


def invoke(command):
    return subprocess.run(command, check=True, stdout=subprocess.PIPE,
                          text=True, encoding="utf-8").stdout


def quantile_hi(values, probability):
    if not values:
        raise ValueError("No service observations")
    values = sorted(values)
    index = min(len(values) - 1, int(probability * len(values)))
    return values[index]


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_optional(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None



def replay_quality(args, detector, pin, model, idx):
    traces = list(csv.DictReader((args.artifact / "quality_manifest.csv").read_text(
        encoding="utf-8").splitlines()))
    expected = {}
    with (args.artifact / "int8_scores.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["detector"] == "gru_int8" and row["split"] in ("test", "ramp_down"):
                expected.setdefault(row["recording"], []).append(row)
    if {r["recording"] for r in traces} != expected.keys():
        raise ValueError("Quality replay does not cover the held-out prediction rows")
    mode = "scalar" if args.board == "host" else "rvv"
    keys = ("board", "dataset", "recording", "state", "split", "sample_offset",
            "score", "alert", "alert_at_fp32_threshold", "reference_score")
    with (args.out / "quality_scores.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        for item in traces:
            output = invoke([*pin, str(detector), "score", str(model),
                             str(args.artifact / item["trace"]), mode])
            found = list(csv.DictReader(io.StringIO(output)))
            reference = expected[item["recording"]]
            if len(found) != len(reference):
                raise RuntimeError(f"Incomplete quality replay for {item['recording']}")
            for i, (actual, baseline) in enumerate(zip(found, reference)):
                score, original = float(actual["score"]), float(baseline["score"])
                if (int(actual["stream"]) != 0 or int(actual["window"]) != i
                    or abs(score - original) > 1e-4 * max(1.0, abs(original))
                    or actual["alert"] != baseline["alert"]):
                    raise RuntimeError(f"Quality replay mismatch for {item['recording']} window {i}")
                writer.writerow({"board": args.board, "dataset": idx["dataset"],
                    **{k: baseline[k] for k in ("recording", "state", "split", "sample_offset")},
                    "score": score, "alert": actual["alert"], "reference_score": original,
                    "alert_at_fp32_threshold": int(score >= idx["threshold_fp32"])})
    (args.out / "_SUCCESS").write_text("Complete held-out quality replay.\n", encoding="utf-8")
    print(f"Verified board scores for {len(traces)} held-out recordings", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--board", choices=("host", "k1", "k3"), required=True)
    parser.add_argument("--exe-dir", required=True, type=Path)
    parser.add_argument("--artifact", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--service-reps", type=int, default=12)
    parser.add_argument("--max-batch", type=int, default=8, help="Common cap for both batched backends")
    parser.add_argument("--streams", nargs="+", type=int, default=list(STREAM_COUNTS))
    parser.add_argument("--deadline-ns", type=int, help="Defaults to one window release period")
    parser.add_argument("--max-wait-ns", type=int, help="Defaults to one quarter of the deadline")
    parser.add_argument("--phase", choices=("aligned", "staggered"), default="staggered")
    parser.add_argument("--miss-budget", type=float, default=0.0, help="Predeclared maximum fraction of misses")
    parser.add_argument("--quality-only", action="store_true", help="Replay held-out scored windows without timing")
    args = parser.parse_args()
    idx = json.loads((args.artifact / "export.json").read_text())
    if (args.board != "host" and (args.cpu is None or args.cpu < 0)) or (
        args.board == "k1" and args.cpu not in {0, 1, 2, 3}
    ):
        parser.error("Provide a verified IME1 CPU. On K1 use a cluster 0 CPU (0–3).")
    if not args.quality_only and (args.reps < 1 or args.service_reps < 1 or not 1 <= args.max_batch <= idx["streams"]
        or any(not 1 <= n <= idx["streams"] for n in args.streams)
        or len(set(args.streams)) != len(args.streams) or not 0 <= args.miss_budget <= 1):
        parser.error("Invalid repeats, stream counts, batch size or miss budget")
    deadline = idx["period_ns"] if args.deadline_ns is None else args.deadline_ns
    wait = deadline // 4 if args.max_wait_ns is None else args.max_wait_ns
    if not 0 <= wait <= deadline <= 10_000_000_000 or deadline <= 0:
        parser.error("Invalid deadline or maximum wait")

    detector = args.exe_dir.resolve() / "detector"
    tests = args.exe_dir.resolve() / "test_backends"
    pin = [] if args.cpu is None else ["taskset", "-c", str(args.cpu)]
    model = args.artifact / "model_int8.bin"
    trace = args.artifact / "timing.bin"
    native = args.board != "host"
    args.out.mkdir(parents=True, exist_ok=False)
    check_command = [*pin, str(tests), str(model), str(args.artifact / "golden.bin"),
                     str(args.artifact / "golden_scores.txt"), *(["--native"] if native else [])]
    correctness = invoke(check_command)
    (args.out / "correctness.txt").write_text(correctness, encoding="utf-8")
    print(correctness.strip(), flush=True)

    if args.quality_only:
        replay_quality(args, detector, pin, model, idx)
        return

    cpu = Path(f"/sys/devices/system/cpu/cpu{args.cpu}")
    caches = {}
    if args.cpu is not None:
        for index in sorted((cpu / "cache").glob("index*")):
            caches[index.name] = {field: read_optional(index / field)
                                  for field in ("level", "type", "size", "shared_cpu_list")}
    cpu_details = {}
    for block in (read_optional("/proc/cpuinfo") or "").split("\n\n"):
        fields = {k.strip(): v.strip() for k, v in
                  (line.split(":", 1) for line in block.splitlines() if ":" in line)}
        if fields.get("processor") == str(args.cpu):
            cpu_details = {k: fields[k] for k in ("processor", "model name", "uarch", "isa", "hart")
                           if k in fields}
            break
    loads = scheduled_loads(args.streams, native)
    campaign = {
        "dataset": idx["dataset"], "board": args.board, "cpu": args.cpu, "actual_native": native,
        "protocol": PROTOCOL, "modes": list(loads), "mode_loads": loads,
        "max_batch": args.max_batch, "streams": args.streams, "reps": args.reps, "phase": args.phase,
        "release_period_ns": idx["period_ns"], "deadline_ns": deadline, "max_wait_ns": wait,
        "miss_budget": args.miss_budget, "windows_per_stream": idx["windows_per_stream"],
        "source_rate_hz": idx["sample_rate_hz"],
        "governor": read_optional(cpu / "cpufreq" / "scaling_governor"), "cache": caches,
        "model_sha256": sha256(model), "trace_sha256": sha256(trace), "exe_sha256": sha256(detector),
        "test_sha256": sha256(tests), "system": invoke(["uname", "-a"]).strip(),
        "cpu_details": cpu_details,
        "online_cpus": read_optional("/sys/devices/system/cpu/online"),
        "native_ime_profile": "IME1 4x4x8, VLEN 256; arithmetic probe passed" if native else None,
    }
    (args.out / "campaign.json").write_text(json.dumps(campaign, indent=2) + "\n", encoding="utf-8")
    costs_path = args.out / "service_costs.txt"
    if native:
        service = args.artifact / "calibration.bin"
        logs = []
        with costs_path.open("w", encoding="utf-8", newline="\n") as costs_file:
            for size in range(1, args.max_batch + 1):
                measured = []
                for mode in ("rvv", "ime"):
                    result = invoke([*pin, str(detector), "calibrate", str(model), str(service),
                                     mode, str(size), str(args.service_reps)])
                    values = [int(row["service_ns"]) for row in csv.DictReader(io.StringIO(result))]
                    measured.append(quantile_hi(values, .95))
                    logs.append({"batch": size, "mode": mode, "median_ns": statistics.median(values),
                                 "p95_ns": measured[-1], "reps": len(values)})
                costs_file.write(f"{size} {measured[0]} {measured[1]}\n")
        with (args.out / "service_calibration.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(logs[0]))
            writer.writeheader()
            writer.writerows(logs)

    rng = random.Random(1991)
    expected_scores = {}
    with (args.out / "timing.csv").open("w", encoding="utf-8", newline="") as file:
        writer = None
        for rep in range(1, args.reps + 1):
            cases = [(streams, mode) for mode, counts in loads.items() for streams in counts]
            rng.shuffle(cases)
            for streams, mode in cases:
                batch_cap = min(streams, args.max_batch)
                output = invoke([*pin, str(detector), "replay", str(model), str(trace), mode, str(streams),
                                 str(deadline), str(wait), str(batch_cap), str(costs_path), args.phase])
                entries = list(csv.DictReader(io.StringIO(output)))
                count = streams * idx["windows_per_stream"]
                keys = {(int(row["stream"]), int(row["window"])) for row in entries}
                if keys != {(s, w) for s in range(streams) for w in range(idx["windows_per_stream"])} or len(entries) != count:
                    raise RuntimeError(f"Incomplete or duplicated replay rows for {streams}/{mode}")
                for row in entries:
                    key = (row["stream"], row["window"])
                    pair = (row["score"], row["alert"])
                    if expected_scores.setdefault(key, pair) != pair:
                        raise RuntimeError(f"E4 score or alert disagreement in replay window {key}")
                    record = {"board": args.board, "mode": mode, "streams": streams, "rep": rep, **row}
                    if writer is None:
                        writer = csv.DictWriter(file, fieldnames=list(record))
                        writer.writeheader()
                    writer.writerow(record)
                file.flush()
                misses = sum(int(row["miss"]) for row in entries)
                print(f"{args.board} round {rep} {mode} streams={streams}: {misses}/{count} late", flush=True)
    (args.out / "_SUCCESS").write_text("Complete E5–E7 replay and E4 group/alert checks.\n", encoding="utf-8")


if __name__ == "__main__":
    main()
