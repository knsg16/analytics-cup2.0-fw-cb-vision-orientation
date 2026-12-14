"""cbpose: loaders and body-pose features shared by ``cbattack`` and ``orient``.

- ``data``, ``tracking``, ``context``: SkillCorner loaders, tracking arrays, the per-match table
- ``pose``, ``pose_frames``: body-pose streaming, head / shoulder / hip direction per player-frame (cached)
- ``metrics``, ``scout``: body-pose observations used to check the estimated directions
"""

__version__ = "0.2.0"
