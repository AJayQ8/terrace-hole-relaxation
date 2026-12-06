"""Recover the archived half-filling and matched-law evidence for manuscript v005."""
import argparse
from collections import Counter
import json
from pathlib import Path

from extract_figure_data import BEFORE, BERGER, digest, write_json
from replay import read


def event_counts(rows):
    counts = Counter()
    for row in rows.values():
        if row["reason"] == "scan or overlay boundary":
            counts["boundary"] += 1
            continue
        half = row.get("all_frames_halves", {}).get("H", {})
        if half.get("state") == "crossed":
            counts["half"] += 1
        elif half.get("state") != "no sustained half seen":
            counts["unreadable"] += 1
        elif row["reason"] == "another merger":
            counts["contact"] += 1
        elif row["reason"] == "movie end":
            counts["censored"] += 1
        else:
            raise ValueError(f"Unexpected track endpoint: {row['reason']}")
    return dict(counts)


def export(research):
    hashes = {}

    def source(relative):
        path = research / relative
        hashes[str(relative)] = digest(path)
        return json.loads(path.read_text())

    before = source(BEFORE / "scores.json")["records"]
    match = source(BERGER / "calibration.json")
    scores = source(BERGER / "scores.json")["summary"]
    uncertainty = source(BERGER / "fixed_time_uncertainty.json")
    inputs = read("cases.json")
    repeat = match["repeat"]
    fixed = [name for name in match["fixed"] if inputs["cases"][name]["last_age"] >= 64]
    if set(fixed) != set(uncertainty["64"]["cases"]):
        raise ValueError("Rate sweep uses the published 28-minute test cohort.")
    separate = read("separate_hole_intervals.json")["fit"]["B_um2_s"]
    # Omit 2.4800e-5, the rounded duplicate of the exact separate-hole fit.
    rates = sorted({separate} | {r for r, _ in match["locked"]["phase_field"]["candidates"]
                                if 1.24e-5 <= r <= 3.51e-5 and r != 2.48e-5})
    cache_folder = BERGER / match["cache"]
    rate_scan = {}
    for name in sorted(set(repeat) | set(fixed)):
        ages = ({inputs["cases"][name]["last_age"]} if name in repeat else set())
        if name in fixed:
            ages.add(64)
        rate_scan[name] = {}
        for path in sorted((research / cache_folder).glob(f"{name}_phase_field_50_normal_*.json")):
            row = json.loads(path.read_text())
            rate = row["coefficient"]
            if rate not in rates:
                continue
            series = row["scores"]
            relative = path.relative_to(research)
            hashes[str(relative)] = digest(path)
            rate_scan[name][str(rate)] = {str(a): 100 * (series["0"]["H"][1] - series[str(a)]["H"][1])
                                         for a in sorted(ages)}
        if len(rate_scan[name]) != len(rates):
            raise ValueError(f"{name}: incomplete archived rate sweep.")
    sharp = {
        grid: {law: {"rate": calibration[law]["rate"],
                     "training_error_pp": calibration[law]["training_H_error_pp"],
                     "endpoint_error_pp": scores[report]["models"][law]["family_MAE_H_pp"]}
               for law in ("local_limit", "interior", "exterior")}
        for grid, calibration, report in (
            ("central", match["locked"], "locked"),
            ("finer", match["fine_early"], "recalibrated_fine"),
        )
    }
    return {
        "source_sha256": hashes,
        "imaging_counts": {key: event_counts(before[key]) for key in ("35/2", "50/2", "70/2")},
        "archived_half_states": {name: row["all_frames_halves"]["H"] for name, row in before["50/2"].items()},
        "rates_um2_s": rates,
        "curvature_scan_changes_pp": rate_scan,
        "fixed_64_cases": fixed,
        "sharp_comparison": sharp,
        "exterior_64_joint_interval_pp": uncertainty["64"]["early_and_late_family_uncertainty"]
                                                ["exterior"]["rival_minus_local_pp_95"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research", required=True, type=Path)
    args = parser.parse_args()
    write_json("revision_evidence.json", export(args.research))
