"""Score junction indentation throughout the 54 measured paths used in Figure 4c."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from summarize import read

DATA = Path(__file__).resolve().parent / "data"
METHODS = ("curvature", "other_groups", "uniform")


def whole_history_scores(data=DATA):
    curves = read("whole_histories.json.gz", data)
    groups = read("matched_calibration.json", data)["blocks"]
    tracking = read("movie_tracking.json", data)["cases"]
    if set(curves) != set(groups) or set(curves) != set(tracking):
        raise ValueError("Every tracked path needs measurements, forecasts and a dependence group.")
    observed = {n: np.asarray(v["measured"], dtype=float) for n, v in curves.items()}
    group_errors = defaultdict(list)
    durations = {}
    for name, values in curves.items():
        y = observed[name]
        if len(y) != tracking[name]["last_frame"] - tracking[name]["start_frame"] + 1:
            raise ValueError(f"Frame count differs for {name}.")
        peers = [peer for peer in observed if groups[peer] != groups[name] and observed[peer][0] > 0]
        typical = []
        for age in range(len(y)):
            by_group = defaultdict(list)
            for peer in peers:
                other = observed[peer]
                if age < len(other):
                    by_group[groups[peer]].append(1 - other[age] / other[0])
            if len(by_group) < 5:
                break
            typical.append(y[0] * (1 - np.median([np.median(v) for v in by_group.values()])))
        end = len(typical)
        if end < 2:
            raise ValueError(f"No supported exposure interval for {name}.")
        durations[name] = end - 1
        observed_change = y[:end] - y[0]
        estimates = [values["curvature"], typical, values["uniform"]]
        errors = []
        for series in estimates:
            pred = np.asarray(series[:end])
            if not np.isfinite(pred).all() or len(pred) != end:
                raise ValueError(f"Incomplete forecast for {name}.")
            error = 100 * abs((pred - pred[0]) - observed_change)
            errors.append(np.trapz(error) / (end - 1))
        group_errors[groups[name]].append(errors)
    matrix = np.asarray([np.mean(v, axis=0) for v in group_errors.values()])
    rng = np.random.default_rng(6317763)
    draws = matrix[rng.integers(len(matrix), size=(8000, len(matrix)))].mean(axis=1)
    return dict(means=matrix.mean(axis=0), by_group=matrix, intervals=np.quantile(draws, [.025, .975], axis=0),
                histories=len(curves), groups=len(matrix), scored_exposures=sum(durations.values())+len(curves),
                available_exposures=sum(map(len, observed.values())),
                improvement_interval=np.quantile(draws[:,1]-draws[:,0], [.025, .975]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    results = whole_history_scores(parser.parse_args().data)
    print(f"{results['histories']} histories in {results['groups']} groups, "
          f"{results['scored_exposures']}/{results['available_exposures']} supported exposures")
    for name, mean, interval in zip(METHODS, results["means"], results["intervals"].T):
        print(f"{name}: {mean:.4f} pp (95% within-film interval {interval[0]:.2f} to {interval[1]:.2f})")
