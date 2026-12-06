"""Copy the manuscript figure data from the archived Murphy evidence."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from contourpy import contour_generator
import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull


DEST = Path(__file__).resolve().parent / "figure_data"
LONG = Path("results/longitudinal_rounding")
DENTS = LONG / "dents_and_elongation"
BEFORE = DENTS / "before_next_contact"
BERGER = DENTS / "berger_comparison"
SIZE = BERGER / "size_scaling"
HISTORY = "f92_p40_31"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(name, data):
    (DEST / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def write_csv(name, rows, line_ending="\r\n"):
    with (DEST / name).open("w", newline="") as output:
        out = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator=line_ending)
        out.writeheader()
        out.writerows(rows)


def registered_contour(mask, pitch, read_shapes):
    """Restore the common movie coordinates of the archived two-pixel contour."""
    row, col = np.nonzero(mask)
    x0, y0 = int(col.min()), int(row.min())
    selection = np.s_[y0:row.max() + 1, x0:col.max() + 1]
    field = np.pad(ndimage.binary_fill_holes(mask[selection]), 5)
    level_field = ndimage.gaussian_filter(field.astype(float), .65)
    loops = [p for p in contour_generator(z=level_field).lines(.5)
             if len(p) > 15 and np.linalg.norm(p[-1] - p[0]) < .02]
    if len(loops) != 1:
        raise ValueError("Expected a single exterior loop in the illustrated movie component")
    p = loops[0]
    z = (p[:, 0] + 1j * p[:, 1]) * pitch
    if (z.conj() * np.roll(z, -1)).imag.sum() < 0:
        z = z[::-1]
    arclength = np.r_[0., np.cumsum(np.abs(np.diff(z)))]
    length = arclength[-1]
    n = max(64, int(np.ceil(length / .016)))
    sample = np.arange(n) * length / n
    z = np.interp(sample, arclength, z.real) + 1j * np.interp(sample, arclength, z.imag)
    freq = 2 * np.pi * np.fft.fftfreq(n, d=length / n)
    smoothed = np.fft.ifft(np.fft.fft(z) * np.exp(-.5 * (freq * 2 * pitch)**2))
    xy = np.column_stack((smoothed.real + (x0 - 5) * pitch,
                          smoothed.imag + (y0 - 5) * pitch))
    archived = read_shapes(field, pitch)[2].loops[0]
    np.testing.assert_allclose(xy - xy.mean(axis=0), archived - archived.mean(axis=0), rtol=0, atol=2e-12)
    return xy


def extract_outlines(paper, readings, track, inventory):
    from dent_and_elongation import hull_gap
    from grim_shape_rate import read_shapes
    from merger_necks import labels, pair_links
    from movie_data import FRAME_SECONDS, PIXEL
    from run_merger_lifetimes import NATIVE_PIXEL, read_mask
    from spatial_movie import scan_series, valid_scan

    record = readings[HISTORY]
    first, last = track["frames"][0], track["frames"][-1]
    after = record["next"]
    frames = (first["frame"], last["frame"], after["frame"])
    if after["frame"] != last["frame"] + 1 or frames != (94, 133, 134):
        raise ValueError("The archived illustration changed")
    masks = scan_series(50)
    valid = valid_scan()
    mapped = [labels(masks[frame] & valid) for frame in frames]
    before, following = mapped[1], mapped[2]
    donors, _ = pair_links(before[0], following[0], before[1], following[1])
    real_donors = {lab for lab, _ in donors[after["child"]] if lab in after["parents"]}
    if real_donors != set(after["parents"]) or len(real_donors) != 2 or last["label"] not in real_donors:
        raise ValueError("The next contact did not reproduce the archived identity")
    neighbor_label = (real_donors - {last["label"]}).pop()
    registered_first = mapped[0][0] == first["label"]
    registered_last = before[0] == last["label"]
    neighbor = before[0] == neighbor_label
    child = following[0] == after["child"]
    relative = LONG / "masks_50" / f"{HISTORY}.npz"
    mask_path = paper / relative
    if digest(mask_path) != inventory["mask_sources"][str(relative)]:
        raise ValueError("The archived outline mask changed")
    with np.load(mask_path) as saved:
        for original, label, age in ((registered_first, first, 0), (registered_last, last, record["end_age"])):
            x0, y0, x1, y1 = label["box"]
            np.testing.assert_array_equal(original[y0:y1, x0:x1], read_mask(saved, label, age))
    parts = [
        [dict(role="tracked", label=first["label"], mask=registered_first)],
        [dict(role="tracked", label=last["label"], mask=registered_last),
         dict(role="neighbor", label=neighbor_label, mask=neighbor)],
        [dict(role="joined", label=after["child"], mask=child)],
    ]
    panels = []
    for i, (frame, component_set) in enumerate(zip(frames, parts)):
        panel = {"frame": frame, "minutes_from_first_joined_outline": (frame - frames[0]) * FRAME_SECONDS / 60,
                 "outlines": []}
        for component in component_set:
            xy = registered_contour(component["mask"], PIXEL, read_shapes)
            shape = {"role": component["role"], "label": component["label"], "vertices_um": xy.tolist()}
            if component["role"] == "tracked":
                observed = record[("initial", "last")[i]]
                check, _ = hull_gap(xy)
                np.testing.assert_allclose(check, observed["H"], atol=2e-12, rtol=0)
                shape.update(hull_vertices_um=xy[ConvexHull(xy).vertices].tolist(),
                             hull_fraction_missing=observed["H"], elongation=observed["Q"])
            panel["outlines"].append(shape)
        panels.append(panel)
    overlap = {name: float((mask & child).sum() / mask.sum())
               for name, mask in (("tracked", registered_last), ("neighbor", neighbor))}
    return {"case": HISTORY, "source": "Murphy et al. 2023, AFM Video S1",
            "source_doi": "10.1021/acsnano.2c11672.s002", "temperature_c": 200,
            "seconds_per_frame": FRAME_SECONDS, "original_contact_frame": record["contact"],
            "render_pixel_um": PIXEL, "native_afm_pixel_um": NATIVE_PIXEL,
            "display_rotation_degrees": 90, "last_parent_area_overlap_with_following_child": overlap,
            "observed_fraction_loss": {key: record["observed"][key]["fraction_lost"] for key in ("H", "Q")},
            "panels": panels}


def extract_fraction_losses(readings, events, clock):
    event_of = {event["case"]: event for event in events}
    targets = {name: rec for name, rec in readings.items() if rec["reason"] == "another merger"}
    if set(targets) != set(event_of) or len(targets) != 29:
        raise ValueError("The figure should use exactly the original 29 histories")
    result = []
    for name, rec in sorted(targets.items()):
        event = event_of[name]
        row = {"case": name, "dependence_block": event["block"], "start_frame": rec["start"],
               "last_separate_frame": rec["start"] + rec["end_age"], "next_contact_frame": rec["next"]["frame"],
               "minutes": rec["end_age"] * clock / 60}
        for key in ("H", "Q"):
            measured = 100 * rec["observed"][key]["fraction_lost"]
            forecast = 100 * rec["model"]["changes"][key]["fraction_lost"]
            np.testing.assert_allclose(measured, event["observed"][f"{key}_fraction"], rtol=0, atol=2e-10)
            np.testing.assert_allclose(forecast, event["separate_hole_rate"]["phase_field"][f"{key}_fraction"],
                                       rtol=0, atol=2e-9)
            row[f"measured_{key}_loss_pct"] = measured
            row[f"forecast_{key}_loss_pct"] = forecast
            uniform = rec["uniform_growth"]["changes"][key]
            row[f"uniform_{key}_loss_pct"] = 100 * uniform["fraction_lost"]
        row["uniform_H_change_pp"] = 100 * rec["uniform_growth"]["changes"]["H"]["absolute_loss"]
        result.append(row)
    return result


def extract_elapsed_time_data(inventory, original, read):
    """Complete the donor pool and retain the paired errors for the nine image readings."""
    published_cases = json.loads((DEST.parent / "data/cases.json").read_text())["cases"]
    extra = {}
    for name in sorted(inventory["cases"].keys() - published_cases.keys()):
        case = read(BEFORE / inventory["folder"] / f"{name}.json")
        extra[name] = {
            "family": inventory["cases"][name]["family"],
            "dent_fraction": [r["H"][1] if r.get("Q") is not None else None
                              for r in case["observations"]["50"]],
        }
    readings = {}
    for tracing, records in original["records"].items():
        readings[tracing] = {
            name: {"family": r["family"], "curvature_error_pp": r["model"]["H_error_points"],
                   "elapsed_time_error_pp": r["other_families_H_error_points"]}
            for name, r in records.items() if r["reason"] == "another merger"
        }
    return {"additional_dent_histories": extra, "paired_errors_by_tracing": readings}


def extract_model_comparison(scores, calibration_endpoint, fixed_time_uncertainty):
    cohorts = {"next_contact": scores["events"], "later_64": scores["fixed_time_events"]["later_64"]}
    if [len(group) for group in cohorts.values()] != [29, 10]:
        raise ValueError("The compared datasets changed")
    rows, panel_stats = [], []
    for group, cases in cohorts.items():
        within_family = {}
        for case in cases:
            observed = case["observed"]
            local, interior = [case["locked"][name] for name in ("phase_field", "interior")]
            local_error = abs(local["H_change"] - observed["H_change"])
            interior_error = abs(interior["H_change"] - observed["H_change"])
            within_family.setdefault(case["block"], []).append([local_error, interior_error])
            rows.append({"cohort": group, "case": case["case"], "dependence_block": case["block"],
                         "start_frame": case["start"], "ages_in_frames": case["age"], "minutes": case["minutes"],
                         "observed_H_change_pp": observed["H_change"], "local_H_change_pp": local["H_change"],
                         "interior_H_change_pp": interior["H_change"], "observed_H_fraction_pct": observed["H_fraction"],
                         "local_H_fraction_pct": local["H_fraction"], "interior_H_fraction_pct": interior["H_fraction"]})
        local_mae, interior_mae = np.mean([np.mean(group, axis=0) for group in within_family.values()], axis=0)
        estimate = interior_mae - local_mae
        source = (calibration_endpoint["comparison"] if group == "next_contact"
                  else fixed_time_uncertainty["64"]["early_and_late_family_uncertainty"])
        lo, hi = source["interior"]["rival_minus_local_pp_95"]
        panel_stats.append({"cohort": group, "histories": len(cases), "blocks": len(within_family),
                            "local_mae_pp": float(local_mae), "interior_mae_pp": float(interior_mae),
                            "advantage_pp": float(estimate), "joint_ci_lower_pp": lo, "joint_ci_upper_pp": hi})
    return rows, panel_stats


def extract_size_data(paper, read):
    with (paper / SIZE / "histories.csv").open() as stream:
        rows = [{key: row[key] for key in ("history", "dependence_block", "dent_length_um", "state",
                                         "lower_minutes", "upper_minutes", "confirmed_minutes", "followup_minutes")}
                for row in csv.DictReader(stream)]
    scores = read(SIZE / "scores.json")
    result = scores["primary"]
    write_csv("figS1_half_fill.csv", rows)
    scaling = {key: result[key] for key in ("fits", "counts", "blocks", "histories", "leave_one_block_out")}
    scaling["family_interval_95_exponent"] = result["uncertainty"]["exponent_interval_95"]
    scaling["alternate_length_lateral_depth"] = scores["sensitivity"]["initial_mean_dent_depth"]["fit"]
    write_json("figS1_scaling.json", scaling)


def extract_calibration_checks(read):
    folder = LONG / "junction_dents/rounding_physics/independent_sites"
    source = read(folder / "calibration.json")
    disjoint = source["fits"]["distinct"]
    tested = set(source["all_test_roots"])
    selected = {track for track in source["fits"]["original"]["tracks"]
                if tested.isdisjoint(source["track_roots"][str(track)])}
    if selected != set(disjoint["tracks"]):
        raise ValueError("Separate-hole calibration membership disagrees with visible ancestry.")
    depths = read(folder / "scores.json")["cohorts"]["all"]
    supply = read(folder / "local_supply/merger_transfer/scores.json")
    later = supply["groups"]["all"]
    if set(depths["events"]) != set(later["events"]):
        raise ValueError("Supply and ancestry comparisons must use the same 15 merger sites.")
    site_errors = {}
    for name, errors in depths["events"].items():
        refit = later["events"][name]
        site_errors[name] = {"all_holes": errors["original_territory"],
                             "disjoint_holes": errors["distinct_territory"],
                             "common_drive_complete_territories": refit["curvature_territory_mae_nm"],
                             "local_drive_complete_territories": refit["both_territory_mae_nm"]}
    lock = read(LONG / "later_separate_rates/early_lock.json")
    return {"within_film_B_95_um2_s": lock["early_fit"]["within_field_spatial_tile_95pct_um2_s"],
            "excluded_related_tracks": sorted(set(source["fits"]["original"]["tracks"]) - selected),
            "disjoint_tracks": sorted(selected), "disjoint_intervals": disjoint["segments"],
            "disjoint_B_um2_s": disjoint["fit"]["B_um2_s"],
            "complete_territory_intervals": supply["calibration_rows"],
            "complete_territory_tracks": supply["calibration_tracks"],
            "complete_territory_B_um2_s": {k: supply["rates_um2_s"][k] for k in ("curvature", "both")},
            "sites": depths["n"], "families": depths["families"], "side_times": depths["side_times"],
            "site_mean_absolute_depth_errors_nm": site_errors}


def extract_external_checks(read):
    """Export individual readings behind Supplementary Table S2, in percent of each starting feature."""
    grim = read(DENTS / "grim_timing/unchanged_rate.json")
    ids = set(grim["primary"]["paired_ids"])
    grim_rows = [row for row in grim["comparisons"]["central/printed/2"] if row["event"] in ids]
    if {row["event"] for row in grim_rows} != ids or len(grim_rows) != 8:
        raise ValueError("Expected all eight readable Grim junctions.")
    for kind in ("observed", "forecast"):
        for shape in ("H", "Q"):
            np.testing.assert_allclose(np.median([r[kind][shape] for r in grim_rows]),
                                       grim["primary"][kind]["median_percent_loss"][shape], atol=1e-10)
    coul = read(DENTS / "scores.json")["Coulon"]["2"]
    co = coul["central"]
    cf = coul["forecasts"]["unchanged_Murphy"]
    kim = []
    for film, specimen in read(DENTS / "kim_2011/summary.json").items():
        for site in specimen["tracks"]:
            if not site["coverage_strong_neck_and_Q_readable"]:
                continue
            measured = site["readings"]["coverage_225"]
            calculated = site["forecast"]["coverage_225/coarse"]["murphy"]
            shapes = ("H", "Q") if site["coverage_strong_neck_and_H_readable"] else ("Q",)
            kim.append({"film": film, "site": site["id"],
                        "observed": {s: measured[s+"_loss_pct"] for s in shapes},
                        "forecast": {s: calculated[s+"_loss_pct"] for s in shapes}})
    joint = read(DENTS / "kim_2011/shared_rate/scores.json")["groups"]["neat/coverage_225/coarse/fixed"]
    return {"units": "percent loss of the feature's starting value",
            "Grim": {"figure": 2, "area_input": "measured change", "rows": grim_rows},
            "Coulon": {"figure": 2, "site": 2, "minutes": 4000, "area_input": "fixed",
                       "observed": {"H": co["dent_loss_percent"], "Q": co["elongation_loss_percent"]},
                       "forecast": {"H": cf["loss_H_percent"], "Q": cf["loss_Q_percent"]}},
            "Kim_and_Green": {"figure": 2, "area_input": "fixed", "rows": kim,
                              "neat_joint_fit": {key: joint[key] for key in
                                                 ("sites", "optimum_factor", "direct_joint_Q", "individual")}}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research", type=Path, required=True, help="Path to the Murphy research directory")
    paper = parser.parse_args().research.resolve()
    common_dir = subprocess.check_output(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                         cwd=paper, text=True).strip()
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(paper), str(Path(common_dir) / "aj-compute" / "current")]
    inputs = {}

    def read(relative):
        source = paper / relative
        inputs[str(relative)] = digest(source)
        return json.loads(source.read_text())

    inventory = read(BEFORE / "inventory.json")
    original = read(BEFORE / "scores.json")
    comparison = read(BERGER / "scores.json")
    observations = original["records"]["50/2"]
    tracks = read(LONG / "tracks_50.json")
    track = next(t for t in tracks["events"] if t["event"] == HISTORY)
    for path in (Path("data/masks/murphy_red_overlays.npz"), LONG / "tracks_50.json"):
        checked = digest(paper / path)
        if inventory["sources"][str(path)] != checked:
            raise ValueError(f"The original masks or tracks changed: {path}")
        inputs[str(path)] = checked
    example_mask = LONG / "masks_50" / f"{HISTORY}.npz"
    inputs[str(example_mask)] = digest(paper / example_mask)
    inputs[str(SIZE / "histories.csv")] = digest(paper / SIZE / "histories.csv")
    DEST.mkdir(exist_ok=True)
    outlines = extract_outlines(paper, observations, track, inventory)
    write_json("fig1_outlines.json", outlines)
    write_csv("fig2_losses.csv", extract_fraction_losses(observations, comparison["events"],
                                                          original["seconds_per_frame"]), line_ending="\n")
    write_json("elapsed_time_comparison.json", extract_elapsed_time_data(inventory, original, read))
    predictions, differences = extract_model_comparison(comparison, read(BERGER / "two_stage_uncertainty.json"),
                                                         read(BERGER / "fixed_time_uncertainty.json"))
    write_csv("fig3_predictions.csv", predictions)
    write_csv("fig3_uncertainty.csv", differences)
    extract_size_data(paper, read)
    write_json("calibration_checks.json", extract_calibration_checks(read))
    write_json("independent_films.json", extract_external_checks(read))
    write_json("source_hashes.json", {"source": "Murphy terracing research directory", "sha256": inputs})


if __name__ == "__main__":
    main()
