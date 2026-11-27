"""Run an isolated Criterion campaign and report its build break-even."""

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import ceil
import os
from pathlib import Path
import platform
import subprocess
import tempfile


REPO = Path(__file__).resolve().parents[1]
MANIFEST = "campaign.json"


@dataclass(frozen=True)
class Measurement:
    median_ns: float
    elements: int


def measurement_files(directory: Path) -> dict[str, str]:
    files = {}
    for metadata in sorted(directory.glob("**/new/benchmark.json")):
        estimates = metadata.with_name("estimates.json")
        if estimates.is_file():
            for path in (metadata, estimates):
                files[path.relative_to(directory).as_posix()] = sha256(path.read_bytes()).hexdigest()
    return files


def run_campaign(args: argparse.Namespace) -> Path:
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    dirty = bool(subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=REPO, text=True
    ).strip())
    rust = subprocess.check_output(["rustc", "--version"], cwd=REPO, text=True).strip()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    args.output_root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix=f"{stamp}-", dir=args.output_root.resolve()))
    flags = ["cargo", "bench", "--bench", "pgm_vs_binary"]
    if args.offline:
        flags.append("--offline")
    if args.features:
        flags.extend(["--features", args.features])
    flags.append("--")
    if args.filter:
        flags.append(args.filter)
    if args.quick:
        flags.append("--quick")
    env = os.environ | {
        "CRITERION_HOME": str(directory),
        "RAYON_NUM_THREADS": str(args.threads),
    }
    print(f"Criterion output: {directory}", flush=True)
    subprocess.run(flags, cwd=REPO, env=env, check=True)
    metadata = {
        "revision": revision,
        "dirty": dirty,
        "rust": rust,
        "platform": platform.platform(),
        "threads": args.threads,
        "features": args.features,
        "filter": args.filter,
        "quick": args.quick,
        "started_utc": stamp,
        "rustflags": env.get("CARGO_ENCODED_RUSTFLAGS") or env.get("RUSTFLAGS"),
        "measurement_files": measurement_files(directory),
    }
    temporary = directory / (MANIFEST + ".tmp")
    temporary.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    temporary.replace(directory / MANIFEST)
    return directory


def read_measurements(criterion_dir: Path) -> dict[tuple[str, str], Measurement]:
    measurements = {}
    for metadata_path in sorted(criterion_dir.glob("**/new/benchmark.json")):
        estimates_path = metadata_path.with_name("estimates.json")
        if not estimates_path.is_file():
            continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        elements = (metadata.get("throughput") or {}).get("Elements")
        function = metadata.get("function_id")
        if function not in {"binary", "pgm"} or not elements:
            continue
        estimates = json.loads(estimates_path.read_text(encoding="utf-8"))
        measurements[(metadata["group_id"], function)] = Measurement(
            estimates["median"]["point_estimate"], elements
        )
    return measurements


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("criterion_dir", nargs="?", type=Path, help="completed campaign directory")
    parser.add_argument("--run", action="store_true", help="run Criterion in a fresh directory")
    parser.add_argument("--output-root", type=Path, default=REPO / "target" / "benchmark-runs")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--features", default="")
    parser.add_argument("--filter", default="")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if args.run:
        if args.criterion_dir is not None or args.threads < 1:
            parser.error("--run requires a positive thread count and no campaign directory")
        try:
            run_campaign(args)
        except subprocess.CalledProcessError as error:
            parser.exit(error.returncode, f"Campaign failed: {error}\n")
        return

    if args.criterion_dir is None:
        parser.error("specify --run or the directory of a completed campaign")
    metadata_path = args.criterion_dir / MANIFEST
    if not metadata_path.is_file():
        parser.error(f"missing {MANIFEST}; record a fresh campaign with --run")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("measurement_files") != measurement_files(args.criterion_dir):
        parser.error("campaign measurements have changed; record a fresh campaign with --run")
    measurements = read_measurements(args.criterion_dir)
    rows = []
    for (group, function), pgm in sorted(measurements.items()):
        parts = group.split("/")
        if function != "pgm" or len(parts) != 4 or parts[0] not in {"single", "lower_bound"}:
            continue
        operation, pattern, size, _ = parts
        binary = measurements.get((group, "binary"))
        if binary is None or binary.elements != pgm.elements:
            continue
        binary_ns = binary.median_ns / binary.elements
        pgm_ns = pgm.median_ns / pgm.elements
        saved_ns = binary_ns - pgm_ns
        if operation == "lower_bound":
            # The index's bound methods search the slice without using the model.
            build_ms = "-"
            break_even = "n/a"
        else:
            build = measurements.get((f"build/{pattern}/{size}", "pgm"))
            if build is None:
                continue
            build_ms = f"{build.median_ns / 1_000_000:.3f}"
            break_even = f"{ceil(build.median_ns / saved_ns):,}" if saved_ns > 0 else "none"
        rows.append((group, binary_ns, pgm_ns, build_ms, break_even))

    if not rows:
        parser.error(f"no complete lookup measurements under {args.criterion_dir}")

    revision = metadata["revision"]
    source = f"{revision} (dirty)" if metadata["dirty"] else revision
    features = metadata["features"] or "default"
    print(f"Source {source} | {metadata['rust']} | {metadata['platform']}")
    print(f"Rayon threads {metadata['threads']} | features {features} | quick {metadata['quick']}")
    print(
        f"{'workload':45} {'binary ns':>10} {'PGM ns':>10} {'build ms':>10} "
        f"{'queries to break even':>22}"
    )
    for workload, binary_ns, pgm_ns, build_ms, break_even in rows:
        print(f"{workload:45} {binary_ns:10.2f} {pgm_ns:10.2f} {build_ms:>10} {break_even:>22}")


if __name__ == "__main__":
    main()
