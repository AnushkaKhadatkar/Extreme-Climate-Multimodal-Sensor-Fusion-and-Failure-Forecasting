"""STF sequences as a time axis for severity schedules (DESIGN.md section 4, open question 4).

The converted dataset's `ImageSets/id_mapping.csv` maps each KITTI id to its STF sequence and frame number. Labelled frames
inside a sequence are SPARSE: in our splits the gap between consecutive labelled frames of one sequence is at least 10 frame
numbers and usually 100, and a sequence holds a median of 3 to 9 labelled frames (`python -m corruption.sequences <csv>`
prints the numbers). A schedule can therefore only be sampled at those frames, and how long a sequence lasts in seconds
depends on STF's frame rate, which is NOT yet confirmed: every seconds conversion here takes `fps` explicitly and there
is no default, so no result can quietly use an assumed rate.
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_sequences(id_mapping_csv: Path, split: str | None = None) -> dict:
    """-> {stf_sequence: [(kitti_id, stf_frame_number), ...]} sorted by frame number, optionally for one split."""
    seqs = defaultdict(list)
    with open(id_mapping_csv, newline="") as f:
        for row in csv.DictReader(f):
            if split is None or row["split"] == split:
                seqs[row["stf_sequence"]].append((row["kitti_id"], int(row["stf_frame"])))
    return {s: sorted(v, key=lambda x: x[1]) for s, v in seqs.items()}


def frame_times(sequence: list, fps: float) -> np.ndarray:
    """Seconds from the first labelled frame of the sequence, for each labelled frame (frame number / fps)."""
    if fps <= 0:
        raise ValueError("fps must be positive; STF's frame rate is not confirmed, so there is no default")
    n = np.array([f for _, f in sequence], dtype=float)
    return (n - n[0]) / fps


def coverage(seqs: dict, fps: float, min_frames: int, min_span_s: float) -> dict:
    """How many sequences (and frames) can host a schedule that needs `min_frames` labelled frames spread over at least
    `min_span_s` seconds."""
    ok = [s for s, v in seqs.items() if len(v) >= min_frames and frame_times(v, fps)[-1] >= min_span_s]
    return {"sequences": len(seqs), "usable_sequences": len(ok), "frames": sum(len(v) for v in seqs.values()),
            "usable_frames": sum(len(seqs[s]) for s in ok)}


def main() -> int:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    path = Path(sys.argv[1])
    for split in ("train", "val", "test_clear", "test_light_fog", "test_dense_fog"):
        seqs = load_sequences(path, split)
        if not seqs:
            continue
        gaps = [b[1] - a[1] for v in seqs.values() for a, b in zip(v, v[1:])]
        lens = sorted(len(v) for v in seqs.values())
        print(f"{split:<15} {sum(lens):>5} frames {len(seqs):>4} sequences; labelled frames per sequence median {lens[len(lens) // 2]}, "
              f"max {lens[-1]}; frame-number gap between neighbours min {min(gaps) if gaps else '-'}, "
              f"median {int(np.median(gaps)) if gaps else '-'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
