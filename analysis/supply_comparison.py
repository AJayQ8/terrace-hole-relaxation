"""Compare spatial distributions of the same total area gain on shared sharp grids (SI S2)."""
import argparse

import numpy as np
from scipy.ndimage import binary_fill_holes
from scipy.spatial import cKDTree

from replay import HERE, advance, curve_samples, geometry_mask, measurements, read, read_shapes, regression, start_curve
from geometry import _signed_area

LAWS = {"local": "local_limit", "harmonic_local": "local_harmonic",
        "uniform_pressure": "exterior", "harmonic_pressure": "exterior_harmonic"}
LOCAL_LAWS = ("local", "harmonic_local")


def centered_outline(mask, pixel):
    y, x = np.nonzero(mask)
    crop = binary_fill_holes(mask[y.min():y.max()+1, x.min():x.max()+1])
    shape = read_shapes(np.pad(crop, 5), pixel)[2]
    if len(shape.loops) != 1:
        raise ValueError("Expected one boundary.")
    return shape.loops[0], shape.area


def resample(points):
    closed = np.vstack([points, points[0]])
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))]
    positions = np.linspace(0, arc[-1], int(np.ceil(arc[-1] / .008)), endpoint=False)
    return np.column_stack([np.interp(positions, arc, closed[:, j]) for j in (0, 1)])


def directed_distances(points, boundary):
    distances, index = cKDTree(boundary).query(points)
    for offset in (-1, 1):
        origin = boundary[index]
        edge = boundary[(index + offset) % len(boundary)] - origin
        delta = points - origin
        fraction = np.clip((delta * edge).sum(axis=1) / (edge**2).sum(axis=1), 0, 1)
        distances = np.minimum(distances, np.linalg.norm(delta - fraction[:, None] * edge, axis=1))
    return distances


def boundary_error_nm(predicted, observed, pixel):
    p, a = centered_outline(predicted, pixel)
    q, b = centered_outline(observed, pixel)
    p, q = resample(p * np.sqrt(b / a)), resample(q)
    return 500 * (directed_distances(p, q).mean() + directed_distances(q, p).mean())


def endpoint(mask, case, pixel, period, grid, name, rate, age, guard):
    initial = start_curve(curve_samples(mask, .60 * pixel)[0], grid["spacing_um"], mask.sum() * pixel**2)

    def gain(seconds):
        return -case["capacity_um2"] * np.expm1(-case["precontact_rate_s"] * seconds)

    final, _, _ = advance(initial, 0, age * period, rate, LAWS[name], gain,
                          period * grid["max_step_exposures"], guard)
    np.testing.assert_allclose(_signed_area(final) - _signed_area(initial), gain(age * period),
                               rtol=0, atol=1e-8, err_msg="Prescribed area gain")
    first_mask, last_mask = (geometry_mask(z, mask.shape) for z in (initial, final))
    return 100 * (measurements(first_mask)["H"][1] - measurements(last_mask)["H"][1]), last_mask


def mixed_supply_interval():
    """Refit rate and spatial mixture on resampled early groups, score later edge distances."""
    with np.load(HERE / "data/mixed_supply_profiles.npz") as profiles:
        early, later = len(profiles["early_cases"]), len(profiles["later_cases"])
        rng = np.random.default_rng(581114)
        train_draws = rng.integers(early, size=(10000, early))
        test_draws = rng.integers(later, size=(10000, later))
        estimates = []
        for law in ("local", "pressure"):
            training = profiles[law + "_early_dent_pp"]
            testing = profiles[law + "_later_edge_nm"]
            fits = np.concatenate([training[:, batch].mean(axis=2).argmin(axis=0)
                                   for batch in np.array_split(train_draws, 50)])
            estimates.append(testing[fits[:, None], test_draws].mean(axis=1))
    return np.quantile(estimates[1] - estimates[0], [.025, .975])


def fitted_rates(grid, training_cases):
    rates = {}
    for law in LAWS:
        profile = grid["training"][law]
        if profile["case_order"] != training_cases:
            raise ValueError(f"{law} calibration does not use the matched training cases.")
        means = np.mean(profile["absolute_errors_pp"], axis=1)
        rate = profile["rates"][int(np.argmin(means))]
        np.testing.assert_allclose(rate, grid["rates"][law], rtol=0, atol=1e-16)
        rates[law] = rate
    return rates


def main(guard=lambda: None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="Solve the ten later cases at both grids and compare outlines.")
    parser.add_argument("--case", help="Limit numerical replay to one of the ten 28-minute cases.")
    args = parser.parse_args()
    if args.case and not args.replay:
        parser.error("--case requires --replay")
    interval = mixed_supply_interval()
    print(f"Refitted supply, pressure minus curvature edge error: {interval[0]:.2f} to {interval[1]:.2f} nm")
    record = read("supply_comparison.json.gz")
    inventory = read("cases.json")
    histories = read("whole_histories.json.gz")
    training_cases = read("matched_calibration.json")["train"]
    test = record["test"]
    training_groups = {inventory["cases"][n]["group"] for n in training_cases}
    test_groups = {c["group"] for c in test.values()}
    if len(test) != len(test_groups) or training_groups & test_groups:
        raise ValueError("The later sample must contain one history per group and no training groups.")
    fixed = record["separate_hole_B"]
    if fixed["test"].keys() != test.keys():
        raise ValueError("Both calibrations must use the same later cases.")
    separate = regression(read("separate_hole_intervals.json")["intervals"])
    np.testing.assert_allclose(separate["B_um2_s"], fixed["rate_um2_s"], rtol=0, atol=1e-14)
    if args.case and args.case not in test:
        parser.error("Unknown 28-minute case.")
    replay_names = ([args.case] if args.case else list(test)) if args.replay else []
    with (np.load(HERE / "data/starting_masks.npz") as starts,
          np.load(HERE / "data/supply_test_outlines.npz") as outlines):
        for grid_name, grid in record["grids"].items():
            comparisons = (
                ("merger fit", fitted_rates(grid, training_cases), test),
                ("separate-hole B", dict.fromkeys(LOCAL_LAWS, separate["B_um2_s"]), fixed["test"]),
            )
            for calibration, rates, cases in comparisons:
                for law, rate in rates.items():
                    for n in replay_names:
                        change, mask = endpoint(starts[n], inventory["cases"][n], inventory["pixel_um"],
                                                inventory["exposure_s"], grid, law, rate, 64, guard)
                        obs = histories[n]["measured"]
                        dent = abs(change - 100 * (obs[0] - obs[64]))
                        distance = boundary_error_nm(mask, outlines[n], inventory["pixel_um"])
                        case = cases[n][grid_name][law]
                        np.testing.assert_allclose([dent, distance], [case["dent_error_pp"], case["boundary_error_nm"]],
                                                   atol=1e-7, rtol=0, err_msg=f"{n}, {grid_name}, {law}, {calibration}")
                    scores = [c[grid_name][law] for c in cases.values()]
                    print(f"{grid_name:5s} {calibration:15s} {law:17s} rate {rate:.8g}  "
                          f"{np.mean([v['dent_error_pp'] for v in scores]):.4f} pp  "
                          f"{np.mean([v['boundary_error_nm'] for v in scores]):.2f} nm", flush=True)
    if replay_names:
        print(f"Verified six comparisons on both grids across {len(replay_names)} later cases.")


if __name__ == "__main__":
    main()
