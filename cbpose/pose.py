"""SkillCorner body pose: streaming, orientation and grounding.

The full archives (~620 MB zipped, ~3.3 GB JSON per match) live on the Hugging
Face Hub. They are downloaded once into ``$SKILLCORNER_BODYPOSE_DIR`` (default
``bodypose/`` in the repo root, git-ignored) and streamed frame by frame.

Facts this module relies on (checked against the data):

* joint ``xyz[0:2]`` are pitch coordinates (neck is ~7 cm from the player's x/y);
* ``xyz[2]`` is only accurate relative to the player's centroid, so bodies are
  grounded by putting the lowest foot joint on the pitch for display;
* pose runs at 25 fps, tracking/events at 10 fps: ``pose_frame = 2.5 * tracking_frame``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import urllib.request
import zipfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from cbpose.data import REPO_ROOT

POSE_FPS = 25
TRACKING_FPS = 10
HF_BASE = "https://huggingface.co/datasets/SkillCorner/opendata-bodypose/resolve/main"
POSE_FILES = {
    1925299: ("raw/1925299.jsonl.zip", "0415665098d594fb5681815000f7a6312037788a3237910a9f41bb8de5c336a0"),
    1996435: ("raw/1996435.jsonl.zip", "64bcab2be9776172d062521d9a97e0e6f391fc9cacb331f9e42a6fe88cf8434b"),
}
POSE_DIR = Path(os.environ.get("SKILLCORNER_BODYPOSE_DIR", REPO_ROOT / "bodypose"))

JOINTS = (
    "nose", "neck", "lEye", "rEye", "lEar", "rEar", "lShoulder", "rShoulder", "lElbow", "rElbow",
    "lWrist", "rWrist", "lThumb", "rThumb", "lPinky", "rPinky", "midHip", "lHip", "rHip", "lKnee",
    "rKnee", "lAnkle", "rAnkle", "lHeel", "rHeel", "lBigToe", "rBigToe", "lSmallToe", "rSmallToe",
)
#: Bones, as in the official src/data/pose_loading.py SKELETON.
SKELETON = (
    ("nose", "neck"), ("nose", "lEye"), ("nose", "rEye"), ("lEye", "lEar"), ("rEye", "rEar"),
    ("neck", "lShoulder"), ("neck", "rShoulder"), ("neck", "midHip"),
    ("lShoulder", "lElbow"), ("lElbow", "lWrist"), ("rShoulder", "rElbow"), ("rElbow", "rWrist"),
    ("lWrist", "lThumb"), ("lWrist", "lPinky"), ("rWrist", "rThumb"), ("rWrist", "rPinky"),
    ("midHip", "lHip"), ("midHip", "rHip"), ("lHip", "lKnee"), ("lKnee", "lAnkle"), ("rHip", "rKnee"), ("rKnee", "rAnkle"),
    ("lAnkle", "lHeel"), ("lAnkle", "lBigToe"), ("lBigToe", "lSmallToe"),
    ("rAnkle", "rHeel"), ("rAnkle", "rBigToe"), ("rBigToe", "rSmallToe"),
)
FOOT_JOINTS = ("lAnkle", "rAnkle", "lHeel", "rHeel", "lBigToe", "rBigToe", "lSmallToe", "rSmallToe")
_FRAME_RE = re.compile(rb'"frame":\s*(\d+)')


@dataclass(frozen=True)
class PoseGate:
    """Quality gates for orientation estimates (see the official pose_orientation.py)."""

    max_err_cm: float = 15.0
    ear_width_m: tuple[float, float] = (0.08, 0.35)
    shoulder_width_m: tuple[float, float] = (0.15, 0.60)
    hip_width_m: tuple[float, float] = (0.10, 0.50)


def tracking_to_pose_frame(frame: int) -> int:
    return int(round(frame * POSE_FPS / TRACKING_FPS))


def pose_to_tracking_frame(pose_frame: int) -> int:
    return math.floor(pose_frame * TRACKING_FPS / POSE_FPS + 0.5)


def pose_archive(match_id: int, download: bool = True) -> Path:
    """Local path of a match's pose archive, downloading and verifying it if needed."""
    rel, sha = POSE_FILES[match_id]
    path = POSE_DIR / rel
    if path.exists() or not download:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(f"{HF_BASE}/{rel}", tmp)
    h = hashlib.sha256()
    with open(tmp, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != sha:
        tmp.unlink()
        raise RuntimeError(f"checksum mismatch for {rel}")
    tmp.rename(path)
    return path


def iter_pose_frames(match_id: int, frames: Iterable[int] | None = None) -> Iterator[dict]:
    """Stream pose frames (dicts) in order, parsing only the requested pose frame numbers."""
    wanted = None if frames is None else set(frames)
    last = max(wanted) if wanted else None
    with zipfile.ZipFile(pose_archive(match_id)) as zf, zf.open(f"{match_id}.jsonl") as fh:
        for line in fh:
            if wanted is not None:
                m = _FRAME_RE.search(line[:64])
                if not m:
                    continue
                f = int(m.group(1))
                if f not in wanted:
                    if last is not None and f > last:
                        return
                    continue
            yield json.loads(line)


def facing_deg(joints: dict | None, left: str, right: str, width_m: tuple[float, float], max_err_cm: float) -> float | None:
    """Ground-plane facing of a left/right joint pair: the left->right axis rotated +90 deg."""
    if not joints or left not in joints or right not in joints:
        return None
    jl, jr = joints[left], joints[right]
    if max(jl["p90_mae_cm"], jr["p90_mae_cm"]) > max_err_cm:
        return None
    (lx, ly, _), (rx, ry, _) = jl["xyz"], jr["xyz"]
    if not width_m[0] <= math.hypot(rx - lx, ry - ly) <= width_m[1]:
        return None
    return math.degrees(math.atan2(rx - lx, -(ry - ly)))


def head_yaw(joints: dict | None, gate: PoseGate = PoseGate()) -> float | None:
    return facing_deg(joints, "lEar", "rEar", gate.ear_width_m, gate.max_err_cm)


def shoulder_yaw(joints: dict | None, gate: PoseGate = PoseGate()) -> float | None:
    return facing_deg(joints, "lShoulder", "rShoulder", gate.shoulder_width_m, gate.max_err_cm)


def hip_yaw(joints: dict | None, gate: PoseGate = PoseGate()) -> float | None:
    return facing_deg(joints, "lHip", "rHip", gate.hip_width_m, gate.max_err_cm)


def ground_offset(joints: dict) -> float:
    """z shift that puts the lowest foot joint (or lowest joint) on the pitch."""
    feet = [joints[j]["xyz"][2] for j in FOOT_JOINTS if j in joints]
    zs = feet or [j["xyz"][2] for j in joints.values()]
    return -min(zs)
