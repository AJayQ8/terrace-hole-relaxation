"""Rebuild the per-side lateral-depth comparison from the published Movie S1 and the packaged starting records.

Install the distributed analysis/requirements.txt, then run
python analysis/replay_depths.py --movie MOVIE.mp4 --out DIRECTORY
"""

import argparse
import csv
import gzip
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.spatial import ConvexHull

SMOOTHING_WIDTHS_UM = (0.12, 2 * (5 / 154), 0.10, 0.14)
NATIVE_UM = 20 / 512


def read_json(path):
    return json.loads(
        gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_text()
    )


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def area_centroid(p):
    z = p - p[0]
    q = np.roll(z, -1, axis=0)
    cross = z[:, 0] * q[:, 1] - z[:, 1] * q[:, 0]
    return p[0] + np.sum((z + q) * cross[:, None], axis=0) / (3 * cross.sum())


def write_csv(path, entries):
    with path.open("w", newline="") as out:
        w = csv.DictWriter(out, fieldnames=list(entries[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(entries)


def recover(analysis, movie, out, primary_only, guard):
    sys.path[:0] = [str(analysis), str(analysis / "solver")]
    from check_movie import component_signature, overlap_links
    from contours import curve_samples
    from phase_field import build
    from replay import simulate
    from run_observed_area import uniform_outline
    from separate_holes import regression

    # Build the bundled kernel before reserving memory for the full decoded image stack.
    build()
    data = analysis / "data"
    inv = read_json(data / "cases.json")
    manifest = read_json(data / "movie_tracking.json")
    if sha(movie) != inv["movie_sha256"]:
        raise ValueError("Movie differs from the public file named in the ZIP.")
    ref = read_json(data / "reference_forecasts.json.gz")
    names = [r["case"] for r in csv.DictReader((data / "per_merger.csv").open())]
    p = inv["pixel_um"]
    dt = inv["exposure_s"]
    valid = np.load(data / "scan_roi.npz")["usable_scan"]
    x0, x1, y0, y1 = inv["movie_scan_bounds_xxyy"]
    rows = manifest["frame_count"]
    maps = np.zeros((rows, *valid.shape), dtype=np.uint16)
    prop = []
    pa = []
    ch = []
    cap = cv.VideoCapture(str(movie))
    cv.setNumThreads(1)
    for n in range(rows):
        guard()
        ok, image = cap.read()
        if not ok:
            raise ValueError(f"Missing input frame {n}.")
        h, s, v = cv.split(cv.cvtColor(image[y0:y1, x0:x1], cv.COLOR_BGR2HSV))
        binary = (
            ((h <= 12) | (h >= 168)) & (s >= manifest["saturation"]) & (v >= 40) & valid
        )
        _, m, st, ctr = cv.connectedComponentsWithStats(
            binary.astype("uint8"), connectivity=8
        )
        maps[n] = m
        prop.append((st, ctr))
        if n:
            parents, children = overlap_links(
                maps[n - 1], m, prop[n - 1][0][:, 4], st[:, 4]
            )
        else:
            parents = children = {}
        pa.append(parents)
        ch.append(children)
    cap.release()
    amin = np.pi * (0.1 / p) ** 2
    controls = inv["material"]
    B = regression(read_json(data / "separate_hole_intervals.json")["intervals"])[
        "B_um2_s"
    ]
    with np.load(data / "starting_masks.npz") as mz:
        polys = {}
        records = {}
        for name in names:
            a = inv["cases"][name]
            m = manifest["cases"][name]
            st = a["start"]
            end = m["last_frame"]
            ct = a["contact"]
            x, y = m["seed_xy"]
            label = int(maps[st, y, x])
            child = label
            for t in range(st, ct, -1):
                prev = [z for z, ov in pa[t][child] if prop[t - 1][0][z, 4] >= amin]
                assert len(prev) == 1, (name, t, prev)
                child = prev[0]
            overlaps = {
                z: int(ov) for z, ov in pa[ct][child] if prop[ct - 1][0][z, 4] >= amin
            }
            donors = sorted(overlaps, key=lambda z: (-overlaps[z], z))
            assert len(donors) == 2, (name, ct, donors)
            key = list(
                map(int, re.fullmatch(r"f(\d+)_p(\d+)_(\d+)", name).groups()[1:])
            )
            order = "decreasing_number_of_overlap_pixels"
            suffix_rank_matches = bool((key[0] < key[1]) == (donors[0] < donors[1]))
            pp = np.array([prop[ct - 1][1][z] for z in donors])
            last = label
            for t in range(st + 1, end + 1):
                kids = [z for z in ch[t][last] if prop[t][0][z, 4] >= amin]
                assert len(kids) == 1, (name, t, kids)
                last = kids[0]
            pad = int(np.ceil(inv["added_padding_um"] / p))
            bx, by, ex, ey = a["registered_box_xyxy"]
            off = (np.array([bx, by]) - pad) * p
            initial = mz[name]
            original = np.pad(maps[st, by:ey, bx:ex] == label, pad)
            assert np.array_equal(initial, original)
            observed = maps[end] == last
            precenters = pp * p
            ages = sorted(map(int, ref[name]["separate_hole_rate"]["scores"]))
            assert max(ages) == end - st
            fcast, closure, curv = simulate(
                initial,
                a,
                controls,
                p,
                dt,
                [0, end - st],
                "phase_field",
                B,
                guard,
            )
            expected = ref[name]["separate_hole_rate"]["scores"][str(end - st)]
            np.testing.assert_allclose(
                fcast[end - st]["H"], expected["H"], atol=1e-12, rtol=0
            )
            np.testing.assert_allclose(
                fcast[end - st]["Q"], expected["Q"], atol=1e-12, rtol=0
            )
            _, _, curv_start = simulate(
                initial, a, controls, p, dt, [0], "phase_field", B, guard
            )
            gain = -a["capacity_um2"] * np.expm1(
                -a["precontact_rate_s"] * (end - st) * dt
            )
            uni = uniform_outline(initial, int(initial.sum()) + round(gain / p**2))
            records[name] = {
                "contact": ct,
                "start": st,
                "end": end,
                "seed_xy": [x, y],
                "child_label": child,
                "start_label": label,
                "end_label": last,
                "donors": donors,
                "suffix": key,
                "order": order,
                "donor_overlap_pixels": [overlaps[z] for z in donors],
                "suffix_order_matches_raw_scan_rank": suffix_rank_matches,
                "centers_xy_um": precenters.tolist(),
                "donor_signatures": [
                    component_signature(ct - 1, maps[ct - 1], prop[ct - 1][0], z)
                    for z in donors
                ],
                "max_area_error_um2": closure,
                "pixel_um": p,
                "mask_areas_um2": {},
            }
            for keymask, mask, offset in [
                ("start", initial, off),
                ("end", observed, 0.0),
                ("curvature_start", curv_start, off),
                ("curvature", curv, off),
                ("uniform", uni, off),
            ]:
                # Use a compact crop with the same five-pixel exterior margin as the
                # released movie tracer. FFT contour smoothing is specified in micrometers.
                yy, xx = np.nonzero(mask)
                xl, yt = int(xx.min()), int(yy.min())
                kept = np.pad(mask[yt : yy.max() + 1, xl : xx.max() + 1], 5)
                delta = np.asarray(offset) + (np.array([xl, yt]) - 5) * p
                for smoothing in (0.12,) if primary_only else SMOOTHING_WIDTHS_UM:
                    curve = curve_samples(kept, smoothing)[0]
                    local = np.column_stack((curve.real, curve.imag))
                    polys[f"{name}_{keymask}_{smoothing:.3f}"] = local + delta
                records[name]["mask_areas_um2"][keymask] = int(mask.sum()) * p**2
        np.savez_compressed(out / "outlines.npz", **polys)
    (out / "movie_crosswalk.json").write_text(json.dumps(records, indent=1))


def directional_extrema(poly, columns):
    a, b = poly, np.roll(poly, -1, axis=0)
    out = np.stack([np.full(len(columns), np.inf), np.full(len(columns), -np.inf)])
    for x, y, X, Y in np.column_stack((a, b)):
        if x == X:
            continue
        begin = np.searchsorted(columns, min(x, X), side="left")
        end = np.searchsorted(columns, max(x, X), side="right")
        if begin >= end:
            continue
        crossing = y + (columns[begin:end] - x) * (Y - y) / (X - x)
        out[0, begin:end] = np.minimum(out[0, begin:end], crossing)
        out[1, begin:end] = np.maximum(out[1, begin:end], crossing)
    if not np.isfinite(out).all():
        raise ValueError("Non-intersecting vertical line inside a closed silhouette")
    return out


def profile(poly, axis):
    # Normalize each outline separately before transporting the longitudinal junction coordinate.
    center = area_centroid(poly)
    p = poly - center
    q = np.roll(p, -1, axis=0)
    radius = np.sqrt(abs(np.sum(p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0])) / (2 * np.pi))
    rescaled = p @ axis / radius
    lo = int(np.ceil(100 * rescaled[:, 0].min() + 1e-8))
    hi = int(np.floor(100 * rescaled[:, 0].max() - 1e-8))
    x = np.arange(lo, hi + 1) / 100
    hull = rescaled[ConvexHull(rescaled).vertices]
    measured = directional_extrema(rescaled, x)
    outer = directional_extrema(hull, x)
    depths = np.maximum(
        np.array([measured[0] - outer[0], outer[1] - measured[1]]) * radius, 0
    )
    return x, depths, center, radius


def scorer(out, slim=False):
    meta = read_json(out / "movie_crosswalk.json")
    geo = np.load(out / "outlines.npz")
    factors = [0.12] if slim else SMOOTHING_WIDTHS_UM
    summaries = {}
    for smoothing in factors:
        rows = []
        for name, d in meta.items():
            centers = np.array(d["centers_xy_um"])
            u = centers[1] - centers[0]
            u /= np.linalg.norm(u)
            axis = np.stack((u, [-u[1], u[0]]), axis=1)
            profiles = {
                tag: profile(geo[f"{name}_{tag}_{smoothing:.3f}"], axis)
                for tag in ("start", "end", "curvature_start", "curvature", "uniform")
            }
            xc, dd, center, rad = profiles["start"]
            a, b = np.sort((centers - center) @ u / rad)
            between = np.flatnonzero((xc >= a) & (xc <= b))
            for side in (0, 1):
                ix = between[np.argmax(dd[side, between])]
                reference = xc[ix]
                mark = 1000 * dd[side, ix]
                row = {
                    "case": name,
                    "side": side,
                    "contact": d["contact"],
                    "start_frame": d["start"],
                    "end_frame": d["end"],
                    "axis_x": u[0],
                    "axis_y": u[1],
                    "initial_x_over_R": reference,
                    "mark_nm": mark,
                }
                for tag, (x, depth, _, radius) in profiles.items():
                    box = np.abs(x - reference) <= 0.30 + 1e-10
                    row[tag + "_nm"] = float(1000 * np.max(depth[side, box]))
                    row[tag + "_R_um"] = radius
                row.update(
                    observed_loss_nm=row["start_nm"] - row["end_nm"],
                    curvature_loss_nm=row["curvature_start_nm"] - row["curvature_nm"],
                    uniform_loss_nm=row["start_nm"] - row["uniform_nm"],
                )
                row.update(
                    curvature_error_nm=abs(
                        row["curvature_loss_nm"] - row["observed_loss_nm"]
                    ),
                    uniform_error_nm=abs(
                        row["uniform_loss_nm"] - row["observed_loss_nm"]
                    ),
                )
                # Both first depth measures were required to be resolved in the original protocol.
                row["margin_nm"] = (
                    min(row["mark_nm"], row["start_nm"]) - 2 * 1000 * NATIVE_UM
                )
                row["retained"] = row["margin_nm"] >= 0
                rows.append(row)
        summary = {}
        for nt in (2.0,) if slim else (1.0, 1.5, 2.0, 2.5, 3.0):
            by = defaultdict(list)
            for row in rows:
                if min(row["mark_nm"], row["start_nm"]) >= nt * 1000 * NATIVE_UM:
                    by[row["case"]].append(row)
            stat = {"n_sides": sum(map(len, by.values())), "n_cases": len(by)}
            for k, agg in [
                ("observed_loss_nm", np.median),
                ("curvature_error_nm", np.mean),
                ("uniform_error_nm", np.mean),
            ]:
                stat[k] = float(
                    agg([np.mean([r[k] for r in rr]) for rr in by.values()])
                )
            summary[str(nt)] = stat
        summaries[str(smoothing)] = summary
        write_csv(out / f"scores_sigma{smoothing:.3f}.csv", rows)
        if smoothing == 0.12:
            write_csv(out / "per_side.csv", rows)
            write_csv(
                out / "crosswalk.csv",
                [
                    {
                        "case": name,
                        "contact": v["contact"],
                        "donor_0_label": v["donors"][0],
                        "donor_1_label": v["donors"][1],
                        "donor_0_hash": v["donor_signatures"][0]["sha256"],
                        "donor_1_hash": v["donor_signatures"][1]["sha256"],
                        "parent0_x_um": v["centers_xy_um"][0][0],
                        "parent0_y_um": v["centers_xy_um"][0][1],
                        "parent1_x_um": v["centers_xy_um"][1][0],
                        "parent1_y_um": v["centers_xy_um"][1][1],
                        "case_id_pair": str(v["suffix"]),
                        "overlap_at_contact": str(v["donor_overlap_pixels"]),
                    }
                    for name, v in meta.items()
                ],
            )
    (out / "scores.json").write_text(json.dumps(summaries, indent=1))
    print(json.dumps(summaries["0.12"]["2.0"]))


def controls():
    base = np.array(
        [
            [-2, -1],
            [-0.6, -1],
            [0, -0.82],
            [0.6, -1],
            [2, -1],
            [2, 1],
            [0.8, 1],
            [0, 0.6],
            [-0.8, 1],
            [-2, 1],
        ]
    )
    for angle, scale in [(0, 1), (0.72, 2.3)]:
        u = np.array([np.cos(angle), np.sin(angle)])
        axis = np.stack((u, [-u[1], u[0]]), axis=1)
        p = (base * scale) @ axis.T + np.array([7.0, -4.0])
        x, gaps, _, _ = profile(p, axis)
        np.testing.assert_allclose(
            gaps[:, np.argmin(abs(x))],
            np.array([0.18, 0.4]) * scale,
            atol=1e-12,
            rtol=0,
        )
    theta = 2 * np.pi * np.arange(256) / 256
    _, g, _, _ = profile(
        np.stack((np.cos(theta), 0.7 * np.sin(theta)), axis=1), np.eye(2)
    )
    assert g.max() < 1e-12


def main(guard=lambda: None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="directory containing analysis/ (defaults to this source package)",
    )
    parser.add_argument("--movie", type=Path, help="original Movie S1, required to recover outlines")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument(
        "--primary-only",
        action="store_true",
        help="skip alternate smoothing and threshold tables",
    )
    args = parser.parse_args()
    if not args.score_only and args.movie is None:
        parser.error("--movie is required unless --score-only reads previously recovered outlines")
    a = args.source.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    controls()
    if not args.score_only:
        recover(a / "analysis", args.movie.resolve(), out, args.primary_only, guard)
    scorer(out, args.primary_only)


if __name__ == "__main__":
    main()
