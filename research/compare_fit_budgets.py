"""Compare ordered catalogs and per-candidate fit outcomes across budget runs."""
import argparse
import csv
import json
from pathlib import Path


CATALOGS = ("gabor", "fft", "matched", "fitted", "final")


def load_run(directory):
    directory = Path(directory)
    metadata = json.loads((directory / "run.json").read_text())
    catalogs = {}
    for name in CATALOGS:
        with (directory / f"{name}.csv").open(newline="") as handle:
            catalogs[name] = list(csv.reader(handle))
        if not catalogs[name] or len(catalogs[name]) - 1 != metadata["counts"][name]:
            raise ValueError(f"{directory}: {name}.csv row count disagrees with run.json")
    with (directory / "fit_diagnostics.csv").open(newline="") as handle:
        diagnostics = list(csv.DictReader(handle))
    matched = catalogs["matched"]
    if matched[0] != ["x", "y"] or len(diagnostics) != len(matched) - 1:
        raise ValueError(f"{directory}: diagnostic rows do not align with matched.csv")

    successes = set()
    failed_seconds = 0.0
    nfev = []
    # PR #3 runs do not record the budget; their fixed limit was 10,000.
    budget = metadata["config"].get("fit_max_nfev", 10000)
    for i, (row, point) in enumerate(zip(diagnostics, matched[1:])):
        if int(row["candidate_index"]) != i or [row["x"], row["y"]] != point:
            raise ValueError(f"{directory}: diagnostic row {i} does not match candidate")
        if row["status"] == "converged":
            successes.add(i)
            nfev.append(int(row["nfev"]))
        else:
            failed_seconds += float(row["elapsed_seconds"])
    if len(successes) != metadata["counts"]["fitted"]:
        raise ValueError(f"{directory}: success count disagrees with fitted.csv")
    if nfev and max(nfev) > budget:
        raise ValueError(f"{directory}: successful nfev exceeds the recorded budget")
    outcomes = [(row["status"], row["ier"], row["covariance_finite"])
                for row in diagnostics]
    return dict(directory=directory, metadata=metadata, catalogs=catalogs,
                successes=successes, budget=budget, failed_seconds=failed_seconds,
                max_successful_nfev=max(nfev, default=None), outcomes=outcomes)


def compare_runs(control, experiment):
    ignored = {"output", "no_show", "fit_max_nfev"}
    configs = [{k: v for k, v in run["metadata"]["config"].items() if k not in ignored}
               for run in (control, experiment)]
    differences = []
    if configs[0] != configs[1]:
        differences.append("non-budget configuration differs")
    if control["metadata"].get("versions") != experiment["metadata"].get("versions"):
        differences.append("NumPy/SciPy versions differ")
    for name in CATALOGS:
        if control["catalogs"][name] != experiment["catalogs"][name]:
            differences.append(f"{name}.csv differs (ordered rows/values)")
    # Index comparisons are meaningful only when the matched list is unchanged.
    if control["catalogs"]["matched"] == experiment["catalogs"]["matched"]:
        lost = sorted(control["successes"] - experiment["successes"])
        gained = sorted(experiment["successes"] - control["successes"])
        if lost:
            differences.append(f"{len(lost)} formerly successful fits lost: {lost[:10]}")
        if gained:
            differences.append(f"{len(gained)} new successful fits: {gained[:10]}")
        changed = [i for i, (a, b) in enumerate(zip(control["outcomes"],
                                                   experiment["outcomes"])) if a != b]
        if changed:
            differences.append(f"{len(changed)} fit status/termination/covariance flags changed: {changed[:10]}")
    else:
        differences.append("candidate indices cannot be compared")
    return differences


def print_timing(run):
    metadata = run["metadata"]
    print(f"{run['directory']}: budget={run['budget']}, "
          f"fitted/final={metadata['counts']['fitted']}/{metadata['counts']['final']}, "
          f"fitting={metadata['stage_seconds']['fitting']:.3f} s, "
          f"total={metadata['compute_seconds']:.3f} s, "
          f"failed fit time={run['failed_seconds']:.3f} s, "
          f"max successful nfev={run['max_successful_nfev']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("experiments", type=Path, nargs="+")
    args = parser.parse_args()
    failed = False
    try:
        control = load_run(args.control)
        print("Control:")
        print_timing(control)
        for directory in args.experiments:
            experiment = load_run(directory)
            print_timing(experiment)
            differences = compare_runs(control, experiment)
            if differences:
                failed = True
                for difference in differences:
                    print(f"  DIFFERENCE: {difference}")
            else:
                print("  PASS: all ordered catalogs and successful candidate indices match")
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Comparison failed: {exc}\n")
    if failed:
        parser.exit(1, "One or more budget runs differ; investigate before changing defaults.\n")


if __name__ == "__main__":
    main()
