"""Recompute the reported medians and family-weighted errors from central microscope and solver series."""
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path

import numpy as np


DATA = Path(__file__).resolve().parent / "data"


def read(filename, directory=DATA):
    path = directory / filename
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as stream:
        return json.load(stream)


def shape_change(first, last):
    h0, q0 = first["H"][1], first["Q"]
    h, q = last["H"][1], last["Q"]
    return np.array([100 * (1 - h / h0), 100 * (1 - q / q0), 100 * (h0 - h)])


def summarize(names, age_for_case, cases, observed, computed):
    losses = defaultdict(list)
    errors = defaultdict(lambda: defaultdict(list))
    wins = 0
    for name in names:
        age = age_for_case(name)
        change = shape_change(observed[name][0], observed[name][age])
        losses["measured"].append(change)
        paired = {}
        for law in ("phase_field", "interior", "exterior", "separate_hole_rate"):
            curve = computed[name][law]["scores"]
            forecast = shape_change(curve["0"], curve[str(age)])
            losses[law].append(forecast)
            paired[law] = abs(forecast[2] - change[2])
            errors[law][cases[name]["group"]].append(paired[law])
        wins += paired["phase_field"] < paired["interior"]
    result = {}
    for label, values in losses.items():
        medians = np.median(values, axis=0)
        result[label] = {"median_dent_loss_percent": float(medians[0]),
                         "median_elongation_loss_percent": float(medians[1])}
        if label in errors:
            result[label]["mean_absolute_error_pp_by_family"] = float(np.mean(
                [np.mean(group) for group in errors[label].values()]))
    return {"histories":len(names), "families":len({cases[n]["group"] for n in names}),
            "local_closer_than_interior":int(wins), "results":result}


def elapsed_time_estimates(cases, observed, tracking, archive, targets):
    """Return the predicted change in indentation in points of hull area."""
    families = {name: case["family"] for name, case in cases.items()}
    dents = {name: [r["H"][1] if r.get("Q") is not None else None for r in rows]
             for name, rows in observed.items()}
    for name, extra in archive["additional_dent_histories"].items():
        families[name] = extra["family"]
        dents[name] = extra["dent_fraction"]
    if set(dents) != set(tracking) or any(
            len(dents[n]) != t["last_frame"] - t["start_frame"] + 1 for n, t in tracking.items()):
        raise ValueError("Elapsed-time estimates require every reviewed track for its full observed lifetime.")

    estimated_change = {}
    for target in targets:
        age = cases[target]["last_age"]
        peers = defaultdict(list)
        for name, series in dents.items():
            if families[name] == families[target] or age >= len(series):
                continue
            first, last = series[0], series[age]
            if first is not None and first >= 0.015 and last is not None:
                peers[families[name]].append((first - last) / first)
        if len(peers) < 3:
            raise ValueError(f"Fewer than three readable comparison families for {target}")
        fraction = np.median([np.median(values) for values in peers.values()])
        estimated_change[target] = 100 * dents[target][0] * fraction
    return estimated_change


def compare_elapsed_time(cases, observed, tracking, local_errors):
    archive = json.loads((DATA.parent / "figure_data/elapsed_time_comparison.json").read_text())
    estimates = elapsed_time_estimates(cases, observed, tracking, archive, local_errors)
    time_errors = {}
    for name, estimate in estimates.items():
        first, last = observed[name][0], observed[name][cases[name]["last_age"]]
        time_errors[name] = abs(estimate - shape_change(first, last)[2])

    central = archive["paired_errors_by_tracing"]["50/2"]
    if set(central) != set(local_errors):
        raise ValueError("Central timing comparison and recontact cohort differ.")
    for name, row in central.items():
        np.testing.assert_allclose([local_errors[name], time_errors[name]],
                                   [row["curvature_error_pp"], row["elapsed_time_error_pp"]],
                                   rtol=0, atol=1e-7)

    readings = {}
    for tracing, rows in archive["paired_errors_by_tracing"].items():
        by_family = defaultdict(list)
        for row in rows.values():
            by_family[row["family"]].append(row["elapsed_time_error_pp"] - row["curvature_error_pp"])
        groups = [by_family[key] for key in sorted(by_family)]
        sizes = np.array([len(group) for group in groups])
        totals = np.array([sum(group) for group in groups])
        draws = np.random.default_rng(319117).integers(len(groups), size=(5000, len(groups)))
        gains = totals[draws].sum(axis=1) / sizes[draws].sum(axis=1)
        readings[tracing] = {"histories": len(rows), "families": len(groups),
                             "mean_gain_pp": float(totals.sum() / sizes.sum()),
                             "family_95_gain_pp": np.percentile(gains, [2.5, 97.5]).tolist()}
    return {"histories": len(local_errors), "curvature_mae_pp": float(np.mean(list(local_errors.values()))),
            "elapsed_time_mae_pp": float(np.mean(list(time_errors.values()))),
            "curvature_closer": int(sum(local_errors[n] < v - 1e-12 for n, v in time_errors.items())),
            "readings": readings}


def endpoint_groups(tracking, exposure_seconds):
    result = {}
    for endpoint in ("another merger", "movie end"):
        group = [track for track in tracking.values() if track["end_reason"] == endpoint]
        minutes = [(t["last_frame"] - t["start_frame"]) * exposure_seconds / 60 for t in group]
        losses = [shape_change(t["first_shape"], t["last_shape"])[0] for t in group]
        result[endpoint] = {"histories": len(group), "median_followup_minutes": float(np.median(minutes)),
                            "median_dent_loss_percent": float(np.median(losses))}
    return result


def main():
    inputs = read("cases.json")
    cases = inputs["cases"]
    split = read("matched_calibration.json")
    observed = read("microscope_series.json.gz")
    computed = read("reference_forecasts.json.gz")
    cohorts = {"next_contact": (split["repeat"], lambda n: cases[n]["last_age"])}
    cohorts["next_contact_start_after_110"] = (
        [name for name in split["repeat"] if cases[name]["start"] > 110],
        lambda n: cases[n]["last_age"])
    for age in (16, 64):
        eligible = [n for n in split["fixed"] if cases[n]["last_age"] >= age]
        cohorts[f"{age}_exposures"] = eligible, lambda n, age=age: age
    results = {label:summarize(names, age, cases, observed, computed)
               for label, (names, age) in cohorts.items()}
    with (DATA.parent / "figure_data/fig2_losses.csv").open() as stream:
        controls = {row["case"]: row for row in csv.DictReader(stream)}
    if set(controls) != set(split["repeat"]):
        raise ValueError("Uniform-growth controls must cover the same next-contact histories.")
    local_errors, uniform_errors = {}, {}
    for name, row in controls.items():
        age = cases[name]["last_age"]
        measured = shape_change(observed[name][0], observed[name][age])[2]
        curve = computed[name]["separate_hole_rate"]["scores"]
        local_errors[name] = abs(shape_change(curve["0"], curve[str(age)])[2] - measured)
        uniform_errors[name] = abs(float(row["uniform_H_change_pp"]) - measured)
    results["uniform_control"] = {
        "median_loss_percent": {key: float(np.median([float(r[f"uniform_{key}_loss_pct"]) for r in controls.values()]))
                                for key in ("H", "Q")},
        "mean_absolute_dent_error_pp_by_history": {"local": float(np.mean(list(local_errors.values()))),
                                                    "uniform": float(np.mean(list(uniform_errors.values())))},
        "local_closer": int(sum(local_errors[n] < uniform_errors[n] for n in local_errors)),
    }
    tracking = read("movie_tracking.json")["cases"]
    results["endpoint_groups"] = endpoint_groups(tracking, inputs["exposure_s"])
    results["elapsed_time_comparison"] = compare_elapsed_time(cases, observed, tracking, local_errors)
    checks = json.loads((DATA.parent / "figure_data/calibration_checks.json").read_text())
    depth_errors = list(checks["site_mean_absolute_depth_errors_nm"].values())
    results["calibration_sensitivity"] = {
        "sites": len(depth_errors), "families": checks["families"],
        "mean_absolute_depth_error_nm": {key: float(np.mean([row[key] for row in depth_errors]))
                                        for key in depth_errors[0]}}
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

