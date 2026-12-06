"""Replay the curvature and uniform-expansion forecasts at the original camera exposures."""
import argparse
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.special import expit

from replay import HERE, FastCurvature, distance_grid, image_values, read, regression
from metrics import measurements


def replay_history(mask, case, material, pixel, period, rate, expected, guard):
    distance, dx = distance_grid(mask, pixel, material["dx"])
    model = SimpleNamespace(spacing=dx, epsilon=material["eps"], mobility=rate,
                            step_fraction=material["step_fraction"])
    engine = FastCurvature(model, expit(distance / model.epsilon)[None, :, :])
    uniform_distance = distance_transform_edt(mask) - distance_transform_edt(~mask)
    ranking = np.argsort(-uniform_distance.ravel(), kind="stable")
    initial_pixels = int(mask.sum())
    initial_area = engine.area()
    def gain(age):
        return -case["capacity_um2"] * np.expm1(-case["precontact_rate_s"] * age * period)
    def check(age):
        predicted = image_values(engine.state[0], mask.shape) > .5
        uniform = np.zeros_like(mask)
        count = initial_pixels + round(gain(age) / pixel**2)
        if not 0 < count <= mask.size:
            raise ValueError("Uniform growth exceeds the crop.")
        uniform.ravel()[ranking[:count]] = True
        actual = [measurements(v)["H"][1] for v in (predicted, uniform)]
        np.testing.assert_allclose(actual, [expected[k][age] for k in ("curvature", "uniform")],
                                   rtol=0, atol=1e-8)
        if abs(engine.area() - initial_area - gain(age)) > 1e-8:
            raise ArithmeticError("Numerical area drift during replay.")
    check(0)
    end = len(expected["measured"]) - 1
    for first in range(0, end, 4):
        checkpoint = engine.state.copy()
        for age in range(first + 1, min(first + 4, end) + 1):
            engine.state[...] = checkpoint
            engine.advance((age - first) * period, gain(age) - gain(first), guard)
            check(age)


def main(guard=lambda: None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", help="Run only this registered merger. The default replays all 54.")
    args = ap.parse_args()
    inventory = read("cases.json")
    cases = {**inventory["cases"], **read("additional_supply.json")}
    observed = read("whole_histories.json.gz")
    names = [args.case] if args.case else sorted(observed)
    rate = regression(read("separate_hole_intervals.json")["intervals"])["B_um2_s"]
    data = HERE / "data"
    with np.load(data / "starting_masks.npz") as main_masks, np.load(data / "additional_starting_masks.npz") as extra:
        for name in names:
            guard()
            mask = main_masks[name] if name in main_masks else extra[name]
            replay_history(mask, cases[name], inventory["material"], inventory["pixel_um"],
                           inventory["exposure_s"], rate, observed[name], guard)
    print(f"Replayed {len(names)} histories at {sum(len(observed[n]['measured']) for n in names)} camera exposures.")


if __name__ == "__main__":
    main()
