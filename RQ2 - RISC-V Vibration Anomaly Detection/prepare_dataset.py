"""Download and validate the University of Jinan gearbox dataset, release 2."""
import argparse
import csv
import hashlib
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
from pathlib import Path, PurePosixPath
from urllib.request import Request, urlopen


DATASET_ID = "gwdwjyyk39"
VERSION = 2
DOI = "10.17632/gwdwjyyk39.2"
API = f"https://data.mendeley.com/public-api/datasets/{DATASET_ID}"
SAMPLE_RATE = 20_000
QUALITY_DOC_SHA256 = "49f757dbdbc733f770cdc9f6c6030f6af49f7e52f7a0953ed4d6be6c43c83ee7"
RANGE_SIZE = 8 * 1024 * 1024
CHANNELS = {"X", "Y", "Z", "Single"}
PROFILE_FIELDS = (
    "condition_type", "center_rpm", "start_rpm", "end_rpm",
    "mod_amplitude_rpm", "mod_freq_hz", "ramp_slope_rpm_per_s",
)


def open_release_url(url, timeout, byte_range=None):
    headers = {"User-Agent": "Mozilla/5.0"}
    if byte_range is not None:
        headers["Range"] = byte_range
    return urlopen(Request(url, headers=headers), timeout=timeout)


def download_ranges(relative, partial, url, size):
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > size:
        raise ValueError(f"Oversized partial download: {partial}")
    with partial.open("ab") as target:
        while offset < size:
            end = min(offset + RANGE_SIZE, size) - 1
            byte_range = f"{offset}-{end}"
            with open_release_url(url, timeout=65, byte_range=f"bytes={byte_range}") as response:
                if response.status != 206 or response.headers.get("Content-Range") != f"bytes {byte_range}/{size}":
                    raise ValueError(f"Unexpected byte range returned for {relative}")
                block = response.read()
            if len(block) != end - offset + 1:
                raise ValueError(f"Incomplete byte range for {relative}")
            target.write(block)
            target.flush()
            offset = end + 1
            if offset % (8 * RANGE_SIZE) == 0 or offset == size:
                print(f"{relative}: {offset:,} / {size:,} bytes", flush=True)


def fetch_file(root, relative, url, size):
    path = root / relative
    if path.is_file() and path.stat().st_size == size:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    for attempt in range(3):
        try:
            print(f"Downloading {relative}", flush=True)
            if size > RANGE_SIZE:
                download_ranges(relative, partial, url, size)
            else:
                with open_release_url(url, timeout=45) as response, partial.open("wb") as target:
                    shutil.copyfileobj(response, target, length=1024 * 1024)
            if partial.stat().st_size != size:
                raise ValueError(f"{relative} has an unexpected download size")
            partial.replace(path)
            print(f"Downloaded {relative} ({size:,} bytes)", flush=True)
            return
        except (OSError, ValueError, IncompleteRead):
            if attempt == 2:
                raise


def read_json(url):
    with open_release_url(url, timeout=45) as response:
        return json.load(response)


def download_release(root, metadata_only):
    folders = read_json(f"{API}/folders/{VERSION}")
    selected = {"metadata", "docs"}.union(() if metadata_only else {"data"})
    folder_ids = {"": "root"}
    folder_ids.update({f["name"]: f["id"] for f in folders if f["name"] in selected})
    if set(folder_ids) != selected | {""}:
        raise ValueError("The release is missing an expected directory")
    downloads = []
    for folder, folder_id in folder_ids.items():
        listing = read_json(f"{API}/files?folder_id={folder_id}&version={VERSION}")
        for item in listing:
            name = item["filename"]
            if name != Path(name).name or not re.fullmatch(r"[a-zA-Z0-9._-]+", name):
                raise ValueError(f"Unexpected release filename: {name}")
            relative = Path(folder) / name
            downloads.append((relative, item["content_details"]["download_url"], item["size"]))
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(fetch_file, root, *download) for download in downloads]
        for job in jobs:
            job.result()


def checked_digests(raw, expected):
    manifest = {}
    for line in (raw / "MD5SUMS.txt").read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            manifest[name.strip().removeprefix("*")] = digest.lower()
    result = {}
    for relative in sorted(expected):
        path = raw / relative
        if relative not in manifest:
            raise ValueError(f"Missing publisher checksum for {relative}")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "md5").hexdigest()
        if digest != manifest[relative]:
            raise ValueError(f"Publisher checksum mismatch: {path}")
        result[relative] = digest
        print(f"Checksum OK: {relative}", flush=True)
    return result


def read_recordings(index):
    with index.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("The publisher index is empty")
    grouped = defaultdict(dict)
    for row in rows:
        file = row["hdf5_file"]
        group, channel = row["hdf5_path"].rsplit("/", 1)
        file_parts = PurePosixPath(file).parts
        if (len(file_parts) != 2 or file_parts[0] != "data"
                or not re.fullmatch(r"Gearbox_Vibration_[a-z0-9_]+\.h5", file_parts[1])
                or not re.fullmatch(r"/[A-Za-z0-9_.-]+", group)):
            raise ValueError(f"Unexpected HDF5 location: {file} {group}")
        channels = grouped[file, group[1:]]
        if channel not in CHANNELS or channel in channels:
            raise ValueError(f"Invalid or duplicate channel at {file}{group}/{channel}")
        channels[channel] = row

    recordings = []
    for (file, profile), channels in sorted(grouped.items()):
        if set(channels) != CHANNELS:
            raise ValueError(f"Missing channels in {file}/{profile}")
        x = channels["X"]
        for field in ("state", "n_samples", *PROFILE_FIELDS):
            if any(row[field] != x[field] for row in channels.values()):
                raise ValueError(f"Channel metadata differs for {field} in {file}/{profile}")
        samples = int(x["n_samples"])
        if samples <= 0:
            raise ValueError(f"Invalid sample count in {file}/{profile}")
        recordings.append({
            "hdf5_file": file,
            "profile": profile,
            "health_state": Path(file).stem.removeprefix("Gearbox_Vibration_"),
            "source_state": x["state"],
            "n_samples": samples,
            "duration_s": samples / SAMPLE_RATE,
            **{field: x[field] for field in PROFILE_FIELDS},
        })
    return rows, recordings


def find_shared_profiles(recordings):
    all_states = {record["health_state"] for record in recordings}
    profiles = defaultdict(list)
    for record in recordings:
        profiles[record["profile"]].append(record)
    shared = []
    for name, records in sorted(profiles.items()):
        states = {record["health_state"] for record in records}
        definitions = {tuple(record[field] for field in PROFILE_FIELDS) for record in records}
        if states == all_states and len(definitions) == 1:
            shared.append({
                "profile": name,
                **{field: records[0][field] for field in PROFILE_FIELDS},
                "health_states": len(states),
            })
    if not shared:
        raise ValueError("The index contains no speed profiles shared by all states")
    return profiles, shared


def validate_waveforms(raw, recordings):
    import h5py
    import numpy as np

    by_file = defaultdict(list)
    for record in recordings:
        by_file[record["hdf5_file"]].append(record)
    for file, records in sorted(by_file.items()):
        with h5py.File(raw / file, "r") as source:
            if source.attrs["fs_hz"] != SAMPLE_RATE:
                raise ValueError(f"Unexpected sampling rate in {file}")
            if set(source) != {record["profile"] for record in records}:
                raise ValueError(f"Profile groups differ from the index in {file}")
            for record in records:
                group = source[record["profile"]]
                if set(group) != CHANNELS:
                    raise ValueError(f"Channel set differs in {file}/{group.name}")
                for channel in sorted(CHANNELS):
                    trace = group[channel]
                    if (trace.shape != (record["n_samples"],)
                            or trace.dtype.kind != "f" or trace.dtype.itemsize != 4):
                        raise ValueError(f"Invalid shape or type for {file}{trace.name}")
                    if not np.isfinite(trace[:]).all():
                        raise ValueError(f"Nonfinite samples in {file}{trace.name}")
        print(f"Waveforms OK: {file} ({len(records)} four-channel recordings)", flush=True)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path,
                        default=Path(__file__).resolve().parent / "datasets" / "jinan_v2")
    parser.add_argument("--download", action="store_true", help="Fetch the pinned public release")
    parser.add_argument("--metadata-only", action="store_true", help="Verify and count index entries only")
    args = parser.parse_args()
    raw = args.dataset_dir / "raw"
    if args.download:
        download_release(raw, args.metadata_only)
    metadata_files = {
        "metadata/file_index.csv", "metadata/health_states.csv", "metadata/speed_profiles.csv",
        "docs/data_structure.md", "docs/units_and_scaling.md",
    }
    validated = checked_digests(raw, metadata_files)
    # The release's MD5SUMS.txt contains a stale digest for this document.
    quality_doc = raw / "docs" / "data_quality.md"
    if hashlib.sha256(quality_doc.read_bytes()).hexdigest() != QUALITY_DOC_SHA256:
        raise ValueError(f"Mendeley release SHA-256 mismatch: {quality_doc}")
    print("SHA-256 OK: docs/data_quality.md (publisher MD5 differs)", flush=True)
    rows, recordings = read_recordings(raw / "metadata" / "file_index.csv")
    profiles, shared = find_shared_profiles(recordings)
    shared_names = {profile["profile"] for profile in shared}
    for record in recordings:
        record["evaluation_set"] = "matched" if record["profile"] in shared_names else "unmatched"

    print(f"\nShared profiles ({len(shared)}):", flush=True)
    for profile in shared:
        print(f"{profile['condition_type']:12} {profile['profile']}", flush=True)

    if not args.metadata_only:
        validated.update(checked_digests(raw, {record["hdf5_file"] for record in recordings}))
        validate_waveforms(raw, recordings)

    prepared = args.dataset_dir / "prepared"
    prepared.mkdir(parents=True, exist_ok=True)
    write_csv(prepared / "recordings.csv", recordings)
    write_csv(prepared / "shared_profiles.csv", shared)
    counts = Counter(record["evaluation_set"] for record in recordings)
    summary = {
        "doi": DOI,
        "waveforms_validated": not args.metadata_only,
        "sampling_rate_hz": SAMPLE_RATE,
        "model_channels": ["X", "Y", "Z"],
        "indexed_channel_traces": len(rows),
        "recordings": len(recordings),
        "profile_groups": len(profiles),
        "shared_profiles": len(shared),
        "matched_recordings": counts["matched"],
        "unmatched_recordings": counts["unmatched"],
        "healthy_recordings": sum(record["health_state"] == "healthy" for record in recordings),
        "verified_publisher_md5": validated,
        "documentation_md5_mismatch": "docs/data_quality.md",
        "verified_documentation_sha256": QUALITY_DOC_SHA256,
    }
    report = "metadata_validation.json" if args.metadata_only else "waveform_validation.json"
    (prepared / report).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n{len(recordings)} recordings, {len(shared)} shared profiles, "
          f"{counts['matched']} matched and {counts['unmatched']} unmatched", flush=True)
    print(f"Validation report: {prepared / report}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ImportError, ValueError, KeyError) as error:
        sys.exit(f"Dataset preparation failed: {error}")
