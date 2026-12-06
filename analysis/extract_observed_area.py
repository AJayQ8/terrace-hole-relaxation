"""Derive the measured-area input from the original registered component masks."""
import argparse
import json
from pathlib import Path

import numpy as np

from extract_figure_data import BEFORE, LONG, digest
from replay import HERE, read


def extract(research):
    inventory = json.loads((research / BEFORE / "inventory.json").read_text())
    track_path = LONG / "tracks_50.json"
    track_hash = digest(research / track_path)
    if track_hash != inventory["sources"][str(track_path)]:
        raise ValueError("Track file differs from the original shape analysis.")
    tracks = json.loads((research / track_path).read_text())["events"]
    cases = read("cases.json")
    movie = read("movie_tracking.json")["cases"]
    names = read("matched_calibration.json")["repeat"]
    observed = {}
    sources = {}
    with np.load(HERE / "data/starting_masks.npz", allow_pickle=False) as initial:
        for track in tracks:
            name = track["event"]
            if name not in names:
                continue
            path = LONG / "masks_50" / f"{name}.npz"
            checksum = digest(research / path)
            if checksum != inventory["mask_sources"][str(path)]:
                raise ValueError(f"{name}: archival component masks changed.")
            count = []
            with np.load(research / path, allow_pickle=False) as archive:
                for age, frame in enumerate(track["frames"]):
                    if frame["frame"] != cases["cases"][name]["start"] + age:
                        raise ValueError(f"{name}: mask ages are misaligned.")
                    left, top, right, bottom = frame["box"]
                    bits = np.unpackbits(archive[str(age)], count=(right - left) * (bottom - top))
                    count.append(int(bits.sum()))
            last = next(d["outline"]["area_pixels"] for d in movie[name]["next_contact"]["donors"]
                        if d["role"] == "tracked")
            if count[0] != initial[name].sum() or count[-1] != last:
                raise ValueError(f"{name}: measured start or end differs from the movie verification.")
            observed[name] = count
            sources[str(path)] = checksum
    if set(observed) != set(names):
        raise ValueError("Measured-area input requires every archived interrupted history.")
    return {"tracks_sha256": track_hash, "mask_sha256": sources, "cases": observed}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research", required=True, type=Path)
    args = parser.parse_args()
    output = HERE / "data/observed_area_pixels.json"
    output.write_text(json.dumps(extract(args.research), indent=2, sort_keys=True) + "\n")
