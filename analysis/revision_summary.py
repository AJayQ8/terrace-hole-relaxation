"""Recompute event ordering, separate-hole rate sensitivity and measured-area scores."""
from collections import Counter, defaultdict
import json

import numpy as np

from summarize import DATA, read, shape_change
from solver.separate_holes import regression

FIGURES = DATA.parent / "figure_data"


def confirm_half(dents):
    half = dents[0] / 2
    return next((i for i in range(2, len(dents))
                 if all(d is not None and d <= half for d in dents[i - 1:i + 1])), None)


def first_events(tracking, observed, extra, evidence, blocks):
    events = []
    third_frame = Counter()
    for name, track in tracking.items():
        if name in observed:
            dents = [r["H"][1] if r.get("Q") is not None else None for r in observed[name]]
        else:
            dents = extra[name]["dent_fraction"]
        first = track["start_frame"]
        last = track["last_frame"] - first
        if len(dents) != last + 1 or dents[0] < 0.015:
            raise ValueError(f"{name}: invalid dent history or first outline")
        confirmed = confirm_half(dents)
        if confirmed != evidence["archived_half_states"][name].get("confirmed_at"):
            raise ValueError(f"{name}: first sustained half-filling differs from archival analysis")
        reason = track["end_reason"]
        if reason == "scan or overlay boundary":
            continue
        if confirmed is not None:
            age, kind = confirmed, "half"
        elif reason == "another merger":
            age, kind = track["next_contact"]["frame"] - first, "contact"
        else:
            age, kind = last, "censored"
        events.append({"kind": kind, "age": age, "block": blocks[name], "case": name})

        initial_contact = int(name.split("_", 1)[0][1:])
        offset = initial_contact + 3 - first
        if offset not in (0, 1) or dents[offset] is None or dents[offset] < 0.015:
            raise ValueError(f"{name}: no readable third-frame indentation")
        if confirm_half(dents[offset:]) is not None:
            alternative = "half"
        else:
            alternative = "contact" if reason == "another merger" else "censored"
        third_frame[alternative] += 1
        third_frame["changed_class"] += int(alternative != kind)
    counts = Counter(e["kind"] for e in events)
    expected = evidence["imaging_counts"]["50/2"]
    if counts != {k: expected[k] for k in ("half", "contact", "censored")}:
        raise ValueError("Event totals differ from the archived analysis.")
    return events, dict(third_frame)


def incidence(events):
    """Aalen–Johansen curves. Apply events before same-age administrative censoring."""
    by_age = defaultdict(Counter)
    for e in events:
        by_age[e["age"]][e["kind"]] += 1
    risk, surviving, half, contact = len(events), 1.0, 0.0, 0.0
    rows = [{"age": 0, "half": half, "contact": contact, "at_risk": risk}]
    for age, outcomes in sorted(by_age.items()):
        half += surviving * outcomes["half"] / risk
        contact += surviving * outcomes["contact"] / risk
        surviving *= 1 - (outcomes["half"] + outcomes["contact"]) / risk
        rows.append({"age": age, "half": half, "contact": contact, "at_risk": risk})
        risk -= outcomes.total()
    return rows


def errors(changes, targets, blocks):
    groups = defaultdict(list)
    values = []
    for name, change in changes.items():
        err = float(abs(change - targets[name]))
        groups[blocks[name]].append(err)
        values.append(err)
    return {"mae_pp": float(np.mean(values)), "family_mae_pp": float(np.mean([np.mean(g) for g in groups.values()]))}


def figure3_curvature_sensitivity(intervals):
    cutoff = 4.5
    readings = [(r, 2 * np.pi / r["mean_P_um"]) for r in intervals]
    retained = [r for r, curvature in readings if curvature <= cutoff]
    full, trimmed = regression(intervals), regression(retained)
    return {
        "horizontal_axis": "2*pi/mean_P_um",
        "exclude_if_greater_than_per_um": cutoff,
        "full": full,
        "trimmed": trimmed,
        "retained_hole_tracks": len({r["track"] for r in retained}),
        "removed_intervals": [{"track": r["track"], "window": r["window"], "curvature_per_um": curvature}
                              for r, curvature in readings if curvature > cutoff],
        "relative_change_percent": 100 * (trimmed["B_um2_s"] / full["B_um2_s"] - 1),
        "smallest_perimeter_equivalent_radius_nm_each_window": [
            min(1000 / curvature for r, curvature in readings if r["window"] == w) for w in full["by_group"]
        ],
    }


def summary(data=DATA, figures=FIGURES):
    cases = read("cases.json", data)
    movie = read("movie_tracking.json", data)["cases"]
    match = read("matched_calibration.json", data)
    observed = read("microscope_series.json.gz", data)
    evidence = read("revision_evidence.json", figures)
    extra = read("elapsed_time_comparison.json", figures)["additional_dent_histories"]
    blocks = match["blocks"]
    events, third_frame = first_events(movie, observed, extra, evidence, blocks)
    repeat = match["repeat"]
    separate = read("separate_hole_intervals.json", data)
    final_calibration_frame = max(r["end"] for r in separate["intervals"])
    later = [name for name in repeat if movie[name]["start_frame"] > final_calibration_frame]
    last = {name: cases["cases"][name]["last_age"] for name in repeat}
    scan = []
    for rate in evidence["rates_um2_s"]:
        archived = evidence["curvature_scan_changes_pp"]
        row = {"rate_um2_s": rate}
        for key, names in (("next_contact", repeat), ("later_starts", later), ("28_min", evidence["fixed_64_cases"])):
            ages = {name: (64 if key == "28_min" else last[name]) for name in names}
            changes = {n: archived[n][str(rate)][str(a)] for n, a in ages.items()}
            targets = {n: shape_change(observed[n][0], observed[n][a])[2] for n, a in ages.items()}
            row[key] = errors(changes, targets, blocks)["family_mae_pp"]
        scan.append(row)

    measured_area = read("observed_area_results.json", figures)
    if set(measured_area) != set(repeat):
        raise ValueError("Area diagnostic is missing a forecast case.")
    area = {}
    for label, names in (("all", repeat), ("later", later)):
        targets = {n: shape_change(observed[n][0], observed[n][last[n]]) for n in names}
        fit = {}
        for model in ("curvature", "uniform"):
            change = {n: shape_change(measured_area[n][model]["first"], measured_area[n][model]["last"])
                      for n in names}
            fit[model] = errors({n: v[2] for n, v in change.items()},
                                {n: v[2] for n, v in targets.items()}, blocks)
            fit[model]["median_loss_percent"] = np.median(list(change.values()), axis=0)[:2].tolist()
        gain = np.array([[measured_area[n]["observed_gain_um2"], measured_area[n]["forecast_gain_um2"]]
                         for n in names])
        area[label] = {"observed_median_loss_percent": np.median(list(targets.values()), axis=0)[:2].tolist(),
                       "models": fit, "n": len(names),
                       "median_area_gain_um2": np.median(gain, axis=0).tolist(),
                       "area_forecast_mae_um2": float(np.mean(abs(gain[:, 0] - gain[:, 1])))}
    area["max_numerical_area_error_um2"] = max(r["max_numerical_area_error_um2"] for r in measured_area.values())
    endpoints = {}
    for endpoint in ("another merger", "movie end"):
        rows = [r for r in movie.values() if r["end_reason"] == endpoint]
        losses = np.array([shape_change(r["first_shape"], r["last_shape"]) for r in rows])
        endpoints[endpoint] = {"n": len(rows),
                               "median_loss_percent": np.median(losses, axis=0)[:2].tolist(),
                               "dent_loss_larger": int(np.count_nonzero(losses[:, 0] > losses[:, 1]))}
    return {"first_events": events, "third_frame_start": third_frame,
            "incidence": incidence(events), "rate_scan": scan,
            "figure3_curvature_sensitivity": figure3_curvature_sensitivity(separate["intervals"]),
            "area": area, "endpoints": endpoints}


if __name__ == "__main__":
    print(json.dumps(summary(), indent=2))
