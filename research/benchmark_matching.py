"""Compare matching implementations on one saved diagnostic catalog."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from sda.detection_pipeline import match_candidates


def read_points(path):
    with path.open(newline="") as handle:
        return [(float(row["y"]), float(row["x"])) for row in csv.DictReader(handle)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Existing diagnostics run")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")

    directory = args.directory
    radius = json.loads((directory / "run.json").read_text())["config"]["match_radius"]
    gabor, fft, expected = (read_points(directory / f"{name}.csv")
                            for name in ("gabor", "fft", "matched"))
    timings = {method: [] for method in ("brute-force", "kdtree")}
    # Alternate execution order to reduce ordering effects on timing.
    for i in range(args.repeats):
        methods = list(timings)
        if i % 2:
            methods.reverse()
        for method in methods:
            start = perf_counter()
            actual = match_candidates(gabor, fft, radius, method=method)
            timings[method].append(perf_counter() - start)
            if actual != expected:
                raise SystemExit(f"{method}: ordered coordinates differ from saved matched.csv")

    print(f"Exact ordered match: {len(expected)} candidates")
    for method, seconds in timings.items():
        print(f"{method:12} seconds: {', '.join(f'{s:.6f}' for s in seconds)}"
              f"; median {median(seconds):.6f}")
    print(f"Median matching-stage speedup: {median(timings['brute-force']) / median(timings['kdtree']):.1f}x")


if __name__ == "__main__":
    main()
