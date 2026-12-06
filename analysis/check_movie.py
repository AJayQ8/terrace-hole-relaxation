"""Retrace the reviewed Murphy mergers and check their measured shapes against Video S1."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy import ndimage


HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
sys.path.insert(0, str(HERE / "solver"))
from contours import curve_samples  # noqa: E402
from metrics import read_outline  # noqa: E402


GEOMETRY_ATOL = 1e-10
BOUNDARY_CLEARANCE_UM = 0.12
MIN_COMPONENT_RADIUS_UM = 0.10
TRACK_SMOOTHING_UM = 0.12
RECONTACT = "another merger"
MOVIE_END = "movie end"


def load_json(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as stream:
            return json.load(stream)
    return json.loads(path.read_text())


def file_digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def box_slice(box):
    left, top, right, bottom = box
    return np.s_[top:bottom, left:right]


def connected(mask):
    _, field, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return field, stats


def component_box(stats, label, shape, margin=0):
    x, y, width, height = map(int, stats[label, :4])
    return [max(0, x - margin), max(0, y - margin),
            min(shape[1], x + width + margin), min(shape[0], y + height + margin)]


def hash_outline(checksum, frame, box, mask):
    """Include the image coordinate system, frame, and exact row-major binary outline."""
    checksum.update(np.asarray([frame, *box], dtype="<u4").tobytes())
    checksum.update(np.packbits(mask, bitorder="big").tobytes())


def component_signature(frame, field, stats, label):
    box = component_box(stats, label, field.shape)
    checksum = hashlib.sha256()
    hash_outline(checksum, frame, box, field[box_slice(box)] == label)
    return {"box_xyxy": box, "area_pixels": int(stats[label, cv2.CC_STAT_AREA]), "sha256": checksum.hexdigest()}


def overlap_links(previous, current, old_areas, areas):
    """Connect labels sharing ≥3 px and ≥25% of the smaller component."""
    common = (previous > 0) & (current > 0)
    codes, overlaps = np.unique(previous[common].astype(np.int64) * len(areas) + current[common],
                                return_counts=True)
    parents, children = defaultdict(list), defaultdict(list)
    for code, pixels in zip(codes, overlaps):
        old, new = divmod(int(code), len(areas))
        if pixels >= max(3, .25 * min(old_areas[old], areas[new])):
            parents[new].append((old, int(pixels)))
            children[old].append(new)
    return parents, children


def reject_outline(mask, safe, minimum_area):
    """Apply the original tracing gates after topology is checked."""
    if np.any(mask & ~safe):
        return "scan or overlay boundary"
    interior = ndimage.binary_fill_holes(mask) & ~mask
    if interior.any():
        _, holes = connected(interior)
        if np.max(holes[1:, cv2.CC_STAT_AREA], initial=0) >= minimum_area:
            return "resolved inner boundary"
    if mask[[0, -1], :].any() or mask[:, [0, -1]].any():
        return "unresolved outline"
    curve = curve_samples(mask, TRACK_SMOOTHING_UM)
    if curve is None:
        return "unresolved outline"
    points, _, curvature, _ = curve
    following = np.roll(points, -1)
    length = np.abs(following - points)
    turn = .5 * (length + np.roll(length, 1)) @ curvature
    if abs(turn - 2 * np.pi) > .15 or np.sum((points.conj() * following).imag) <= 0:
        return "unresolved outline"
    return None


def measured_shape(mask, pitch):
    try:
        readings = read_outline(mask, pitch)
    except ValueError:
        readings = {}
    return {"H": [readings.get(str(width), {}).get("H") for width in (1, 2, 3)],
            "Q": next((reading["Q"] for reading in readings.values()), None)}


def recovered_contact(frame, previous, old_stats, current, stats, child, contributors, tracked):
    result = {"frame": frame, "child": component_signature(frame, current, stats, child), "donors": []}
    for label, overlap in contributors:
        donor = {"role": "tracked" if label == tracked else "neighbor", "overlap_pixels": overlap,
                 "outline": component_signature(frame - 1, previous, old_stats, label)}
        result["donors"].append(donor)
    result["donors"].sort(key=lambda donor: (donor["role"] != "tracked", donor["outline"]["sha256"]))
    return result


def recover_tracks(video, inputs, manifest, valid, expected_starts):
    """Trace forward from the reviewed start seeds. Endpoint data play no role in tracking."""
    pitch = inputs["pixel_um"]
    safe = ndimage.distance_transform_edt(np.pad(valid, 1))[1:-1, 1:-1] * pitch >= BOUNDARY_CLEARANCE_UM
    minimum_area = np.pi * (MIN_COMPONENT_RADIUS_UM / pitch)**2
    padding = int(np.ceil(inputs["added_padding_um"] / pitch))
    x0, x1, y0, y1 = inputs["movie_scan_bounds_xxyy"]
    starts = defaultdict(list)
    for name, case in manifest["cases"].items():
        starts[case["start_frame"]].append((name, case["seed_xy"]))
    records = {name: {"readings": [], "mask_digest": hashlib.sha256()}
               for name in manifest["cases"]}
    active = {}
    previous, old_stats = None, None
    checked_starts = 0
    frame = 0
    cv2.setNumThreads(1)
    capture = cv2.VideoCapture(str(video))
    try:
        while True:
            ok, image = capture.read()
            if not ok:
                break
            h, s, v = cv2.split(cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2HSV))
            red = ((h <= 12) | (h >= 168)) & (s >= manifest["saturation"]) & (v >= 40) & valid
            current, stats = connected(red)
            areas = stats[:, cv2.CC_STAT_AREA]
            candidates = {}
            if active:
                old_areas = old_stats[:, cv2.CC_STAT_AREA]
                parents, children = overlap_links(previous, current, old_areas, areas)
                for name, old in active.items():
                    kids = [label for label in children.get(old, ()) if areas[label] >= minimum_area]
                    if len(kids) != 1:
                        records[name]["end_reason"] = "resolved split" if kids else "lost label"
                        continue
                    child = kids[0]
                    donors = [(label, overlap) for label, overlap in parents[child]
                              if old_areas[label] >= minimum_area]
                    if any(label != old for label, _ in donors):
                        if old not in {label for label, _ in donors}:
                            raise AssertionError(f"Tracked component is missing as a resolved donor for {name} at {frame}.")
                        records[name]["end_reason"] = RECONTACT
                        records[name]["next_contact"] = recovered_contact(frame, previous, old_stats, current,
                                                                          stats, child, donors, old)
                    else:
                        candidates[name] = child
            for name, (x, y) in starts[frame]:
                label = int(current[y, x])
                if label == 0:
                    raise AssertionError(f"The registered seed for {name} is outside a hole at exposure {frame}.")
                candidates[name] = label
                if name in expected_starts:
                    case = inputs["cases"][name]
                    if frame != case["start"]:
                        raise AssertionError(f"The start exposure for {name} disagrees with the forecast inventory.")
                    initial_box = box_slice(case["registered_box_xyxy"])
                    actual = np.pad(current[initial_box] == label, padding)
                    if not np.array_equal(actual, expected_starts[name]):
                        raise AssertionError(f"Published starting mask at exposure {frame} differs for {name}.")
                    checked_starts += 1
            if len(set(candidates.values())) != len(candidates):
                raise AssertionError(f"Two reviewed histories followed the same active label at exposure {frame}.")

            active = {}
            for name, label in candidates.items():
                box = component_box(stats, label, current.shape, margin=5)
                crop = box_slice(box)
                mask = current[crop] == label
                tracked = records[name]
                reason = reject_outline(mask, safe[crop], minimum_area)
                if reason:
                    tracked["end_reason"] = reason
                    continue
                active[name] = label
                hash_outline(tracked["mask_digest"], frame, box, mask)
                tracked["last_frame"] = frame
                tracked["readings"].append(measured_shape(mask, pitch))
            previous, old_stats = current, stats
            frame += 1
    finally:
        capture.release()
    if frame != manifest["frame_count"]:
        raise AssertionError(f"The movie decoded {frame} exposures instead of {manifest['frame_count']}.")
    for name in active:
        records[name]["end_reason"] = MOVIE_END
    return records, checked_starts


def compare_shape(actual, reference, case, frame):
    a = [*actual["H"], actual["Q"]]
    b = [*reference.get("H", [None] * 3), reference.get("Q")]
    differences = []
    for key, aa, bb in zip(("H (1 px)", "H (2 px)", "H (3 px)", "Q"), a, b):
        if aa is None and bb is None:
            continue
        if aa is None or bb is None or not np.isclose(aa, bb, rtol=0, atol=GEOMETRY_ATOL):
            raise AssertionError(f"{key} differs from the archived measurement for {case}, exposure {frame}: {aa} vs {bb}.")
        differences.append(abs(aa - bb))
    return max(differences, default=0.), len(differences)


def verify_tracks(records, manifest, observations, archived_names, inputs, checked_starts):
    if checked_starts != len(archived_names) or set(observations) != archived_names:
        raise AssertionError("The forecast masks, measurement series and checked starts have different memberships.")
    outcomes, merged_goals = Counter(), set()
    counts, audited = Counter(), {}
    max_geometry_error = 0.
    for name, actual in records.items():
        reference = manifest["cases"][name]
        first_frame = reference["start_frame"]
        readings = actual["readings"]
        digest = actual["mask_digest"].hexdigest()
        if not readings or actual["end_reason"] != reference["end_reason"] or actual["last_frame"] != reference["last_frame"]:
            raise AssertionError(f"Recovered lifetime differs from the archived track of {name}.")
        if digest != reference["outline_series_sha256"]:
            raise AssertionError(f"Recovered outline pixels differ from the archive for {name}.")
        if actual["last_frame"] != first_frame + len(readings) - 1:
            raise AssertionError(f"Recovered track for {name} is discontinuous.")
        contact = actual.get("next_contact")
        if contact != reference.get("next_contact"):
            raise AssertionError(f"Recovered recontact contributors or child differ from the archive for {name}.")
        if contact:
            merged_goals.add((contact["frame"], contact["child"]["sha256"]))
            counts["histories_with_two_resolved_donors"] += (len(contact["donors"]) == 2)
        reason = actual["end_reason"]
        outcomes[reason] += 1
        counts["traced_outlines"] += len(readings)
        if name in observations:
            expected = observations[name]
            if len(expected) != len(readings):
                raise AssertionError(f"The archived experiment series is a different length for {name}.")
            for i, (got, want) in enumerate(zip(readings, expected)):
                error, n = compare_shape(got, want, name, first_frame + i)
                max_geometry_error = max(max_geometry_error, error)
                counts["shape_values"] += n
            counts["histories_with_full_measurement_series"] += 1
        for endpoint, reading, frame in (("first", readings[0], first_frame), ("last", readings[-1], actual["last_frame"])):
            error, n = compare_shape(reading, reference[f"{endpoint}_shape"], name, frame)
            max_geometry_error = max(max_geometry_error, error)
            counts["endpoint_shape_values"] += n
        audited[name] = {"start_frame": first_frame, "last_frame": actual["last_frame"], "end_reason": reason,
                         "elapsed_minutes": (actual["last_frame"] - first_frame) * inputs["exposure_s"] / 60,
                         "first_shape": readings[0], "last_shape": readings[-1],
                         "outline_series_sha256": digest, "next_contact": contact}
    return {"source_movie_sha256": inputs["movie_sha256"], "decoded_frames": manifest["frame_count"],
            "forecast_start_masks_checked": checked_starts, "reviewed_histories": len(audited),
            "outcomes": dict(outcomes), "distinct_next_contacts": len(merged_goals), **counts,
            "largest_shape_difference": max_geometry_error, "histories": audited}


def verify_primary_changes(histories, reference):
    primary = {name: track for name, track in histories.items() if track["end_reason"] == RECONTACT}
    if set(primary) != set(reference):
        raise AssertionError("The recovered recontact cohort differs from the archived per-history comparison.")
    loss_pairs = []
    largest = 0.
    for name, track in primary.items():
        h0, q0 = track["first_shape"]["H"][1], track["first_shape"]["Q"]
        ht, qt = track["last_shape"]["H"][1], track["last_shape"]["Q"]
        loss = [100 * (1 - ht / h0), 100 * (1 - qt / q0)]
        wanted = [float(reference[name][f"observed_{variable}_fraction_pct"]) for variable in ("H", "Q")]
        np.testing.assert_allclose(loss, wanted, rtol=0, atol=1e-7, err_msg=f"Recontact losses for {name}")
        largest = max(largest, float(np.max(np.abs(np.subtract(loss, wanted)))))
        track["fractional_loss_pct"] = dict(zip(("H", "Q"), loss))
        loss_pairs.append(loss)
    loss_pairs = np.asarray(loss_pairs)
    return {"median_dent_loss_pct": float(np.median(loss_pairs[:, 0])),
            "median_elongation_loss_pct": float(np.median(loss_pairs[:, 1])),
            "dent_loss_exceeds_elongation_loss": int(np.count_nonzero(loss_pairs[:, 0] > loss_pairs[:, 1])),
            "largest_discrepancy_in_fractional_loss_pct": largest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="Original MP4 from DOI 10.1021/acsnano.2c11672.s002")
    parser.add_argument("--report", type=Path, help="Optional new JSON file for verified endpoints and donor matches")
    args = parser.parse_args()
    inputs = load_json(DATA / "cases.json")
    if file_digest(args.video) != inputs["movie_sha256"]:
        raise ValueError("Expected the original published MP4. Its SHA-256 differs from this file.")
    manifest = load_json(DATA / "movie_tracking.json")
    if manifest["schema_version"] != 1 or manifest["saturation"] != 50:
        raise ValueError("Expected the version-1 tracking inventory for the central saturation threshold.")
    with np.load(DATA / "scan_roi.npz", allow_pickle=False) as roi:
        valid = roi["usable_scan"]
    with np.load(DATA / "starting_masks.npz", allow_pickle=False) as expected_starts:
        tracks, checked = recover_tracks(args.video, inputs, manifest, valid, expected_starts)
        names = set(expected_starts.files)
    result = verify_tracks(tracks, manifest, load_json(DATA / "microscope_series.json.gz"), names, inputs, checked)
    timing = load_json(DATA.parent / "figure_data/elapsed_time_comparison.json")["additional_dent_histories"]
    if set(timing) != tracks.keys() - names:
        raise AssertionError("Additional elapsed-time histories must complete the reviewed roster.")
    timing_values = 0
    for name, record in timing.items():
        measured = [r["H"][1] if r["Q"] is not None else None for r in tracks[name]["readings"]]
        np.testing.assert_allclose(np.asarray(measured, dtype=float), np.asarray(record["dent_fraction"], dtype=float),
                                   rtol=0, atol=GEOMETRY_ATOL, equal_nan=True, err_msg=name)
        timing_values += len(measured)
    result["additional_timing_histories"] = len(timing)
    result["additional_timing_exposures_checked"] = timing_values
    with (DATA / "per_merger.csv").open(newline="") as stream:
        result["recontact_scores"] = verify_primary_changes(result["histories"],
                                                            {row["case"]: row for row in csv.DictReader(stream)})
    print(f"Verified all {checked} deposited forecast starting masks pixel for pixel against the published movie.")
    print(f"Retraced {result['reviewed_histories']} reviewed histories across {result['decoded_frames']} exposures. "
          f"Verified {result['traced_outlines']} archived outline masks.")
    for reason, count in sorted(result["outcomes"].items()):
        print(f"  {reason}: {count}")
    print(f"Verified {result['distinct_next_contacts']} distinct recontacts and the matching child and two donors "
          f"for each of {result['histories_with_two_resolved_donors']} interrupted histories.")
    print(f"Recomputed endpoint H/Q for all histories and checked {result['shape_values']} H/Q values along "
          f"{result['histories_with_full_measurement_series']} deposited series. "
          f"Largest absolute H/Q difference {result['largest_shape_difference']:.3g}.")
    primary = result["recontact_scores"]
    print(f"At the last separate exposure, median dent loss was {primary['median_dent_loss_pct']:.2f}% "
          f"and median elongation loss was {primary['median_elongation_loss_pct']:.2f}%. "
          f"Dent loss was greater in {primary['dent_loss_exceeds_elongation_loss']} of {result['outcomes'][RECONTACT]} histories.")
    if args.report is not None:
        with args.report.open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")


if __name__ == "__main__":
    main()
