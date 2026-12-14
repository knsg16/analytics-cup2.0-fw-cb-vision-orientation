"""Load SkillCorner open data (football).

Uses the local clone in ``opendata/`` when present (fast, offline) and falls back
to downloading from GitHub otherwise, so the project runs out of the box in a
clean environment without committing any data.
"""

import io
import json
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
from kloppy import skillcorner

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_DATA_DIR = REPO_ROOT / "opendata" / "data"
RAW_URL = "https://raw.githubusercontent.com/SkillCorner/opendata/master/data"
MEDIA_URL = "https://media.githubusercontent.com/media/SkillCorner/opendata/master/data"


def _local_tracking_available(match_id: int) -> bool:
    path = LOCAL_DATA_DIR / "matches" / str(match_id) / f"{match_id}_tracking_extrapolated.jsonl"
    # Without `git lfs pull` the file is a ~130 byte pointer, not real data
    return path.exists() and path.stat().st_size > 1024


def _path_or_url(relative: str, lfs: bool = False) -> str:
    local = LOCAL_DATA_DIR / relative
    if local.exists():
        return str(local)
    return f"{MEDIA_URL if lfs else RAW_URL}/{relative}"


def iter_lines(relative: str, lfs: bool = False) -> Iterator[str]:
    """Yield the text lines of a data file, streamed from GitHub when there is no local copy."""
    local = LOCAL_DATA_DIR / relative
    if local.exists() and (not lfs or local.stat().st_size > 1024):
        with open(local, encoding="utf-8") as fh:
            yield from fh
        return
    with urllib.request.urlopen(f"{MEDIA_URL if lfs else RAW_URL}/{relative}") as resp:
        yield from io.TextIOWrapper(resp, encoding="utf-8")


def match_ids() -> list[int]:
    matches = pd.read_json(_path_or_url("matches.json"))
    return matches["id"].tolist()


def load_match_meta(match_id: int) -> dict:
    """The raw ``{id}_match.json`` (lineups, pitch size, periods)."""
    return json.loads("".join(iter_lines(f"matches/{match_id}/{match_id}_match.json")))


def load_tracking(match_id: int, **kwargs):
    """Return a kloppy TrackingDataset. kwargs are passed to kloppy (e.g. sample_rate, limit, coordinates)."""
    if _local_tracking_available(match_id):
        match_dir = LOCAL_DATA_DIR / "matches" / str(match_id)
        return skillcorner.load(
            meta_data=str(match_dir / f"{match_id}_match.json"),
            raw_data=str(match_dir / f"{match_id}_tracking_extrapolated.jsonl"),
            **kwargs,
        )
    return skillcorner.load_open_data(match_id=match_id, **kwargs)


def load_dynamic_events(match_id: int) -> pd.DataFrame:
    return pd.read_csv(_path_or_url(f"matches/{match_id}/{match_id}_dynamic_events.csv"), low_memory=False)


def load_phases_of_play(match_id: int) -> pd.DataFrame:
    return pd.read_csv(_path_or_url(f"matches/{match_id}/{match_id}_phases_of_play.csv"))
