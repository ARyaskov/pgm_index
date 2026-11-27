"""Summarize matched Criterion measurements and estimate build break-even."""

import argparse
from dataclasses import dataclass
import json
from math import ceil
from pathlib import Path


@dataclass(frozen=True)
class Measurement:
    median_ns: float
    elements: int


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
    parser.add_argument("criterion_dir", nargs="?", type=Path, default=Path("target/criterion"))
    args = parser.parse_args()
    measurements = read_measurements(args.criterion_dir)
    rows = []
    for (group, function), pgm in sorted(measurements.items()):
        parts = group.split("/")
        if function != "pgm" or len(parts) != 4 or parts[0] not in {"single", "lower_bound"}:
            continue
        _, pattern, size, _ = parts
        binary = measurements.get((group, "binary"))
        build = measurements.get((f"build/{pattern}/{size}", "pgm"))
        if binary is None or build is None or binary.elements != pgm.elements:
            continue
        binary_ns = binary.median_ns / binary.elements
        pgm_ns = pgm.median_ns / pgm.elements
        saved_ns = binary_ns - pgm_ns
        break_even = f"{ceil(build.median_ns / saved_ns):,}" if saved_ns > 0 else "none"
        rows.append((group, binary_ns, pgm_ns, build.median_ns / 1_000_000, break_even))

    if not rows:
        parser.error(f"no matching build and lookup measurements under {args.criterion_dir}")

    print(f"{'workload':45} {'binary ns':>10} {'PGM ns':>10} {'build ms':>10} {'queries to break even':>22}")
    for workload, binary_ns, pgm_ns, build_ms, break_even in rows:
        print(f"{workload:45} {binary_ns:10.2f} {pgm_ns:10.2f} {build_ms:10.3f} {break_even:>22}")


if __name__ == "__main__":
    main()
