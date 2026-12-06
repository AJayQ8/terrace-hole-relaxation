"""Replay the calibrated terrace-step models from the deposited experimental outlines."""
import argparse
import gzip
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from scipy.special import expit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "solver"))
from contours import curve_samples, read_shapes
from geometry import _signed_area
from metrics import geometry_mask, measurements
from phase_field import FastCurvature, distance_grid, image_values
from pressure import advance, start_curve
from separate_holes import regression


def read(name):
    path = HERE / "data" / name
    if path.suffix == ".gz":
        return json.loads(gzip.decompress(path.read_bytes()))
    return json.loads(path.read_text())


def simulate(mask, case, material, pixel, period, ages, law, rate, guard, *, area_gain=None):
    def gain(seconds):
        if area_gain is not None:
            return area_gain(seconds)
        return float(-case["capacity_um2"] * np.expm1(-case["precontact_rate_s"] * seconds))

    if law == "phase_field":
        distance, spacing = distance_grid(mask, pixel, material["dx"])
        model = SimpleNamespace(spacing=spacing, epsilon=material["eps"], mobility=rate,
                                step_fraction=material["step_fraction"])
        engine = FastCurvature(model, expit(distance / model.epsilon)[None, :, :])
        initial_area = engine.area()
        def to_mask():
            return image_values(engine.state[0], mask.shape) > 0.5
    else:
        curve = start_curve(curve_samples(mask, 0.60 * pixel)[0], 0.057, mask.sum() * pixel**2)
        initial_area = _signed_area(curve)
        def to_mask():
            return geometry_mask(curve, mask.shape)

    mask_at_age = to_mask()
    results = {0: measurements(mask_at_age)}
    past = 0
    worst_area_error = 0.0
    for age in sorted(set(ages) - {0}):
        if law == "phase_field":
            for first in range(past, age, 4):
                t, end = first * period, min(first + 4, age) * period
                engine.advance(end - t, gain(end) - gain(t), guard)
            area = engine.area()
        else:
            curve, _, _ = advance(curve, past * period, age * period, rate, law, gain, period, guard)
            area = _signed_area(curve)
        worst_area_error = max(worst_area_error, abs(area - initial_area - gain(age * period)))
        if worst_area_error > 1e-8:
            raise ArithmeticError("Prescribed numerical area differs by more than 1e-8 square micrometers.")
        mask_at_age = to_mask()
        if mask_at_age[[0, -1], :].any() or mask_at_age[:, [0, -1]].any():
            raise ArithmeticError("Predicted patch touched the outer box.")
        results[age] = measurements(mask_at_age)
        past = age
    return results, worst_area_error, mask_at_age


def write_figure1_outline(path, inventory, mask, forecast_mask, scores):
    """Put the final forecast on the original movie coordinates using only the starting crop."""
    from extract_figure_data import registered_contour

    figure = json.loads((HERE / "figure_data/fig1_outlines.json").read_text())
    case = inventory["cases"][figure["case"]]
    pixel = inventory["pixel_um"]
    padding = int(np.ceil(inventory["added_padding_um"] / pixel))
    offset = (np.array(case["registered_box_xyxy"][:2]) - padding) * pixel
    initial = registered_contour(mask, pixel, read_shapes) + offset
    measured = np.asarray(figure["panels"][0]["outlines"][0]["vertices_um"])
    np.testing.assert_allclose(initial, measured, atol=2e-12, rtol=0)
    age = max(scores)
    frame = case["start"] + age
    if frame != figure["panels"][1]["frame"]:
        raise ValueError("The forecast and observed endpoints must have the same source frame.")
    outline = registered_contour(forecast_mask, pixel, read_shapes) + offset
    data = {"case": figure["case"], "frame": frame, "law": "separate_hole_rate",
            "vertices_um": outline.tolist(), "hull_fraction_missing": scores[age]["H"][1],
            "elongation": scores[age]["Q"]}
    path.write_text(json.dumps(data, indent=2) + "\n")


def main(guard=lambda: None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--case", default="f92_p40_31", help="Registered merger identifier (default is Figure 1).")
    group.add_argument("--all", action="store_true", help="Replay every central forecast used in Figures 2 and 3.")
    parser.add_argument("--law", choices=["phase_field", "interior", "exterior", "local_limit", "separate_hole_rate"],
                        help="By default all archived laws and calibrations are replayed.")
    parser.add_argument("--figure1-outline", type=Path,
                        help="Export the separate-hole-rate forecast for Figure 1 on the movie coordinates.")
    args = parser.parse_args()
    if args.figure1_outline:
        if args.all or args.case != "f92_p40_31" or args.law not in (None, "separate_hole_rate"):
            parser.error("--figure1-outline uses the Figure 1 case and the separate-hole rate.")
        args.law = "separate_hole_rate"
    inventory = read("cases.json")
    reference = read("reference_forecasts.json.gz")
    separate = read("separate_hole_intervals.json")
    fitted = regression(separate["intervals"])
    if not np.isclose(fitted["B_um2_s"], separate["fit"]["B_um2_s"], atol=1e-14, rtol=0):
        raise AssertionError("Separate-hole regression differs from the archived estimate.")
    print(f"Separate-hole coefficient from {fitted['n']} intervals: B={fitted['B_um2_s']:.10g} µm²/s", flush=True)
    names = sorted(reference) if args.all else [args.case]
    if names[0] not in reference:
        parser.error("Unknown test case. Inspect data/cases.json and data/matched_calibration.json for identifiers.")
    max_error, area_error, count = 0.0, 0.0, 0
    with np.load(HERE / "data" / "starting_masks.npz", allow_pickle=False) as masks:
        for name in names:
            guard()
            for label, settings in reference[name].items():
                if args.law and label != args.law:
                    continue
                law = "phase_field" if label == "separate_hole_rate" else label
                scores = settings["scores"]
                result, area, final_mask = simulate(masks[name], inventory["cases"][name], inventory["material"],
                                                    inventory["pixel_um"], inventory["exposure_s"],
                                                    [int(s) for s in scores], law, settings["rate"], guard)
                for age, observed in result.items():
                    for key in ("H", "Q"):
                        delta = np.subtract(observed[key], scores[str(age)][key])
                        max_error = max(max_error, float(np.max(abs(delta))))
                area_error = max(area_error, area)
                count += 1
                if args.figure1_outline:
                    if max_error > 1.e-8:
                        raise AssertionError("Illustrated forecast differs from archived H or Q.")
                    write_figure1_outline(args.figure1_outline, inventory, masks[name], final_mask, result)
                if not args.all:
                    end = result[max(result)]
                    print(f"{name:15s} {label:18s} {max(result):3d} exposures  H={end['H'][1]:.5f}  Q={end['Q']:.5f}")
    if count == 0 or max_error > 1.e-8:
        raise AssertionError(f"Central replay disagrees with archived predictions. Curves={count}, max difference={max_error:.3g}")
    print(f"Verified {count} trajectories on {len(names)} starts. Largest absolute H/Q difference {max_error:.3g}.")
    print(f"Largest prescribed area error {area_error:.3g} µm².")


if __name__ == "__main__":
    main()

