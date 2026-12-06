"""Use measured area, with the rate and shape forecast settings held fixed."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from replay import HERE, measurements, read, simulate
from summarize import shape_change


def guard():
    if os.environ.get("AJ_COMPUTE_RUN_ID"):
        from shared_compute import checkpoint_guard

        checkpoint_guard()


def uniform_outline(mask, pixels):
    # Same signed-distance ranking and row-major tie break as the archived comparator.
    distance = distance_transform_edt(mask) - distance_transform_edt(~mask)
    order = np.argsort(-distance.ravel(), kind="stable")
    outline = np.zeros_like(mask)
    outline.ravel()[order[:pixels]] = True
    return outline


def run_case(task):
    name, mask, case, material, pixel, period, counts, settings, archived_uniform = task
    ages = sorted(int(age) for age in settings["scores"])
    last = ages[-1]
    if len(counts) != last + 1 or counts[0] != int(mask.sum()):
        raise ValueError(f"{name}: measured area does not match the archived interval and start")

    rate = settings["rate"]
    forecast_gain = -case["capacity_um2"] * np.expm1(-case["precontact_rate_s"] * last * period)
    predicted_pixels = int(mask.sum()) + round(forecast_gain / pixel**2)
    uniform_first = measurements(mask)
    uniform_forecast = measurements(uniform_outline(mask, predicted_pixels))
    np.testing.assert_allclose(
        shape_change(uniform_first, uniform_forecast), archived_uniform, rtol=0, atol=1e-8,
    )
    measured_gains = (np.asarray(counts) - counts[0]) * pixel**2

    def gain(seconds):
        age = round(seconds / period)
        if abs(seconds - age * period) > 1e-7:
            raise ValueError("Measured area requires camera-time block endpoints.")
        return float(measured_gains[age])

    local, closure_error, _ = simulate(
        mask, case, material, pixel, period, ages, "phase_field", rate, guard, area_gain=gain,
    )
    for metric in ("H", "Q"):
        np.testing.assert_allclose(local[0][metric], settings["scores"]["0"][metric], rtol=0, atol=1e-8)
    uniform_last = measurements(uniform_outline(mask, counts[-1]))
    return name, {
        "frames": last,
        "forecast_gain_um2": float(forecast_gain),
        "observed_gain_um2": float(measured_gains[-1]),
        "max_numerical_area_error_um2": closure_error,
        "curvature": {"first": local[0], "last": local[last]},
        "uniform": {"first": uniform_first, "last": uniform_last},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", help="Replay a single registered merger")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import csv

    inputs = read("cases.json")
    area = read("observed_area_pixels.json")["cases"]
    reference = read("reference_forecasts.json.gz")
    with (HERE / "figure_data/fig2_losses.csv").open() as stream:
        uniform = {r["case"]: [float(r[k]) for k in (
            "uniform_H_loss_pct", "uniform_Q_loss_pct", "uniform_H_change_pp",
        )] for r in csv.DictReader(stream)}
    if set(area) != set(uniform):
        raise ValueError("Measured-area and forecast comparison cohorts differ.")
    names = [args.case] if args.case else sorted(area)
    if names[0] not in area:
        parser.error("Unknown case. Use a name from data/observed_area_pixels.json.")
    with np.load(HERE / "data/starting_masks.npz", allow_pickle=False) as masks:
        tasks = [(
            n, masks[n], inputs["cases"][n], inputs["material"], inputs["pixel_um"],
            inputs["exposure_s"], area[n], reference[n]["separate_hole_rate"], uniform[n],
        ) for n in names]

    guard()
    workers = int(os.environ.get("AJ_COMPUTE_WORKERS", "1"))
    if workers == 1:
        rows = dict(map(run_case, tasks))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = dict(pool.map(run_case, tasks))
    guard()
    args.output.write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    print(f"Replayed {len(rows)} measured-area histories.", flush=True)


if __name__ == "__main__":
    main()
