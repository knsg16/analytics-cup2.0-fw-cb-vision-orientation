"""Slide GIFs: two moments that look the same in tracking (2D dots) and differ in body pose (3D skeletons).

    python scripts/make_compare_gif.py fw      # -> docs/figures/compare_fw.gif
    python scripts/make_compare_gif.py cb      # -> docs/figures/compare_cb.gif

Each GIF has two rows (two scenes) and two columns: the tracking dots on the left, the same frames as body pose
on the right, with the centre-back's 120 deg field of view (head) and hip direction drawn on the ground.
Scenes are runs in behind from the two pose matches (measured pose, not estimated).
``sbatch scripts/slurm/compare_gif.sh`` runs both.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager as fm
from matplotlib.animation import FuncAnimation, PillowWriter

from cbattack import score
from cbpose.data import REPO_ROOT, load_match_meta
from cbpose.pose import SKELETON, head_yaw, hip_yaw, iter_pose_frames, shoulder_yaw, tracking_to_pose_frame
from cbpose.tracking import load_match_tracking

WORK = REPO_ROOT / "outputs" / "gif"
OUT = REPO_ROOT / "docs" / "figures"
JP_FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
PRE, POST, HOLD = 20, 20, 6  # tracking frames (10 fps) before the start / after the end of the run; frames held
GIF_FPS = 5  # half speed
SURFACE, INK, MUTED, LINE, GROUND = "#ffffff", "#1a1a1a", "#555555", "#c9c8c2", "#f1f3f5"
ATT, DEF, OTHER = "#1f5fbf", "#e0662b", "#b9bec6"
CONE_R = 7.0  # m

SCENES = {
    "fw": dict(
        out="compare_fw.gif",
        note="既存データ：危険なランニング、パスは来なかった",
        rows=[
            dict(match=1996435, fw=797295, cb=998256, f0=43932, f1=43966, label="場面1　CBの視野の中から走り出した"),
            dict(match=1996435, fw=797295, cb=998256, f0=54232, f1=54276, label="場面2　CBの背後（視野の外）から走り出した"),
        ]),
    "cb": dict(
        out="compare_cb.gif",
        note="既存データ：危険なランニング、CBが止めた",
        rows=[
            dict(match=1925299, fw=966112, cb=69111, f0=23644, f1=23662, label="場面1　FWが見えていて、デュエルで止めた"),
            dict(match=1996435, fw=51686, cb=998256, f0=19662, f1=19690, label="場面2　背後を取られたが、並走してパスを取った"),
        ]),
}


LANG = ["ja"]  # "en" writes compare_*_en.gif with English labels
EN = {
    "既存データ：危険なランニング、パスは来なかった": "Existing data: dangerous run, no pass played",
    "既存データ：危険なランニング、CBが止めた": "Existing data: dangerous run, stopped by the CB",
    "場面1　CBの視野の中から走り出した": "Scene 1: run started inside the CB's field of view",
    "場面2　CBの背後（視野の外）から走り出した": "Scene 2: run started behind the CB's back (out of view)",
    "場面1　FWが見えていて、デュエルで止めた": "Scene 1: FW in view, stopped in a duel",
    "場面2　背後を取られたが、並走してパスを取った": "Scene 2: back taken, ran alongside and took the pass",
    "走り出しの時点：FWはCBの視野の外": "At the start of the run: FW is outside the CB's view",
    "走り出しの時点：FWはCBの視野の中": "At the start of the run: FW is inside the CB's view",
    "トラッキング（2D）": "Tracking (2D)",
    "ボディポーズ（3D）": "Body pose (3D)",
    "塗り：CBの視野120°　矢印：CBの腰の向き": "Shaded: CB's 120° view   Arrow: CB's hip direction",
    "秒": "s", "走り出し後": "after the start", "走り出し前": "before the start",
}


def tr(text: str) -> str:
    return EN.get(text, text) if LANG[0] == "en" else text


def scene_frames(s: dict) -> np.ndarray:
    return np.arange(s["f0"] - PRE, s["f1"] + POST + 1)


def load_pose(match: int, tframes: set[int]) -> dict[int, dict[int, dict]]:
    """{tracking frame: {player id: joints}} for the frames asked, cached (the archive is streamed once)."""
    cache = WORK / f"compare_pose_{match}.pkl"
    have = pickle.loads(cache.read_bytes()) if cache.exists() else {}
    need = {f for f in tframes if f not in have}
    if need:
        want = {tracking_to_pose_frame(f): f for f in need}
        for fr in iter_pose_frames(match, frames=want.keys()):
            have[want[fr["frame"]]] = {int(p["player_id"]): p["joints"] for p in fr["player_data"] if p["joints"]}
        for f in need:
            have.setdefault(f, {})
        WORK.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(pickle.dumps(have))
    return have


def prepare(s: dict, pose: dict) -> dict:
    trk, meta = load_match_tracking(s["match"]), load_match_meta(s["match"])
    names = {p["id"]: p["short_name"] for p in meta["players"]}
    frames = scene_frames(s)
    fw, cb = s["fw"], s["cb"]
    team = trk.team_of[fw]
    att = trk.attack_dir[(team, int(trk.period[s["f0"]]))]
    on = [int(p) for p in trk.player_ids if not np.isnan(trk.xy[s["f0"], trk.idx(p), 0])]
    idx = [trk.idx(p) for p in on]
    xy = trk.xy[frames][:, idx] * att
    ball = trk.ball[frames].copy()
    ball[:, :2] *= att
    mine = np.array([trk.team_of.get(p) == team for p in on])
    turn = (lambda y: score.wrap(y + 180.0)) if att < 0 else (lambda y: y)
    view, hip, joints = [], [], []
    for f in frames:
        J = pose.get(int(f), {})
        jc = J.get(cb)
        v = head_yaw(jc)
        v = shoulder_yaw(jc) if v is None else v
        h = hip_yaw(jc)
        view.append(np.nan if v is None else float(turn(v)))
        hip.append(np.nan if h is None else float(turn(h)))
        joints.append({pid: {k: np.array(j["xyz"]) * np.array([att, att, 1.0]) for k, j in jj.items()} for pid, jj in J.items()})
    view, hip = (pd.Series(a).ffill(limit=4).bfill(limit=4).to_numpy() for a in (view, hip))
    i_fw, i_cb = on.index(fw), on.index(cb)
    out = score.out_of_view(view[PRE], xy[PRE, i_cb], xy[PRE, i_fw])  # the reading at the start of the run
    verdict = "" if np.isnan(out) else "走り出しの時点：FWはCBの視野の" + ("外" if out == 1 else "中")
    verdict = tr(verdict)
    print(s["match"], s["f0"], verdict, flush=True)
    dist = np.nanmax(np.hypot(*(xy[:, i_fw] - xy[:, i_cb]).T))
    return dict(s=s, frames=frames, xy=xy, ball=ball, mine=mine, on=on, i_fw=i_fw, i_cb=i_cb, view=view, hip=hip, joints=joints,
                names=names, verdict=verdict, span=float(np.clip(dist / 2 + 1.2, 3.2, 6.5)),
                centre2d=(xy[PRE, i_fw] + xy[PRE, i_cb]) / 2, half=(meta["pitch_length"] / 2, meta["pitch_width"] / 2))


def draw_2d(ax, d: dict, k: int, half_w: float, half_h: float) -> None:
    ax.cla()
    ax.set_facecolor(SURFACE)
    hx, hy = d["half"]
    lines = [[(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy), (-hx, -hy)], [(0, -hy), (0, hy)]]
    for sg in (-1, 1):
        lines += [[(sg * hx, -20.16), (sg * (hx - 16.5), -20.16), (sg * (hx - 16.5), 20.16), (sg * hx, 20.16)],
                  [(sg * hx, -9.16), (sg * (hx - 5.5), -9.16), (sg * (hx - 5.5), 9.16), (sg * hx, 9.16)]]
    for ln in lines:
        ax.plot(*zip(*ln), color=LINE, lw=1.2, zorder=1)
    t = np.linspace(0, 2 * np.pi, 80)
    ax.plot(9.15 * np.cos(t), 9.15 * np.sin(t), color=LINE, lw=1.2, zorder=1)
    p, mine, i_fw, i_cb = d["xy"][k], d["mine"], d["i_fw"], d["i_cb"]
    rest = np.ones(len(p), bool)
    rest[[i_fw, i_cb]] = False
    ax.scatter(*p[rest & mine].T, s=70, color=ATT, edgecolors=SURFACE, linewidths=1.0, zorder=3)
    ax.scatter(*p[rest & ~mine].T, s=70, color=DEF, edgecolors=SURFACE, linewidths=1.0, zorder=3)
    ax.plot(d["xy"][: k + 1, i_fw, 0], d["xy"][: k + 1, i_fw, 1], ls=(0, (1, 2.5)), color=ATT, lw=2, zorder=2)
    ax.scatter(*p[i_fw], s=170, color=ATT, edgecolors=INK, linewidths=1.8, zorder=5)
    ax.scatter(*p[i_cb], s=170, color=DEF, edgecolors=INK, linewidths=1.8, zorder=5)
    if not np.isnan(d["ball"][k, 0]):
        ax.scatter(*d["ball"][k, :2], s=36, color=INK, edgecolors=SURFACE, linewidths=1.2, zorder=6)
    up = 1.0 if p[i_fw, 1] >= p[i_cb, 1] else -1.0  # each name on the side away from the other player
    ax.text(p[i_fw, 0], p[i_fw, 1] + up * 1.6, "FW", fontsize=14, color=INK, weight="bold", ha="center", va="bottom" if up > 0 else "top", zorder=7)
    ax.text(p[i_cb, 0], p[i_cb, 1] - up * 1.6, "CB", fontsize=14, color=INK, weight="bold", ha="center", va="top" if up > 0 else "bottom", zorder=7)
    cx, cy = d["centre2d"]
    ax.set_xlim(cx - half_w, cx + half_w)
    ax.set_ylim(cy - half_h, cy + half_h)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(LINE)
    sec = (d["frames"][k] - d["s"]["f0"]) / 10
    ax.text(0.015, 0.95, f"{sec:+.1f} {tr('秒')}  " + tr("走り出し後" if sec >= 0 else "走り出し前"), transform=ax.transAxes, fontsize=14, color=INK,
            ha="left", va="top", zorder=8)


TEST_FRAMES: list[int] = []
ELEV, AZIM = np.radians(16.0), np.radians(20.0)  # camera: looks across the pitch, slightly from above


def project(P, centre) -> np.ndarray:
    """Pitch points (..., 3) to the picture plane (..., 2) and depth (...,): an orthographic view from the side."""
    P = np.asarray(P, dtype=float)
    x, y, z = P[..., 0] - centre[0], P[..., 1] - centre[1], P[..., 2]
    xr = x * np.cos(AZIM) + y * np.sin(AZIM)
    yr = -x * np.sin(AZIM) + y * np.cos(AZIM)
    return np.stack([xr, z * np.cos(ELEV) + yr * np.sin(ELEV)], -1), yr


def skeleton(ax, J: dict, centre, color: str, lw: float, z: float) -> None:
    for a, b in SKELETON:
        if a in J and b in J:
            uv, _ = project(np.stack([J[a], J[b]]), centre)
            ax.plot(uv[:, 0], uv[:, 1], color=color, lw=lw, solid_capstyle="round", zorder=z)
    head = [J[k] for k in ("nose", "lEar", "rEar") if k in J]
    if head:
        uv, _ = project(np.mean(head, axis=0), centre)
        ax.scatter(uv[0], uv[1], s=9 * lw ** 2, color=color, zorder=z, linewidths=0)


def draw_3d(ax, d: dict, k: int, half_w: float, half_h: float) -> None:
    ax.cla()
    ax.set_facecolor(GROUND)
    p, i_fw, i_cb, span = d["xy"][k], d["i_fw"], d["i_cb"], d["span"]
    c = (p[i_fw] + p[i_cb]) / 2
    g = lambda pts: project(np.c_[np.asarray(pts, dtype=float), np.zeros(len(pts))], c)[0]  # ground points
    view, hip = d["view"][k], d["hip"][k]
    cbp = p[i_cb]
    if not np.isnan(view):
        a = np.radians(np.linspace(view - score.VIEW_HALF_DEG, view + score.VIEW_HALF_DEG, 40))
        ax.add_patch(plt.Polygon(g([cbp] + [cbp + CONE_R * np.array([np.cos(t), np.sin(t)]) for t in a]), color=DEF, alpha=0.25, lw=0, zorder=2))
    if not np.isnan(hip):
        h = np.radians(hip)
        a0, a1 = g([cbp, cbp + 2.4 * np.array([np.cos(h), np.sin(h)])])
        ax.annotate("", xy=a1, xytext=a0, arrowprops=dict(arrowstyle="-|>", color=INK, lw=3, mutation_scale=22), zorder=3)
    J = d["joints"][k]
    people = []
    for pid, jj in J.items():
        if "midHip" not in jj:
            continue
        main = pid in (d["s"]["fw"], d["s"]["cb"])
        m = jj["midHip"]
        if main or abs(project(m, c)[1]) < span + 2.0:
            people.append((project(m, c)[1], pid, jj, main))
    for depth, pid, jj, main in sorted(people, key=lambda t: -t[0]):  # far to near
        if not main:
            skeleton(ax, jj, c, OTHER, 1.4, 4)
            continue
        color, tag = (DEF, "CB") if pid == d["s"]["cb"] else (ATT, "FW")
        skeleton(ax, jj, c, color, 2.6, 6)
        top = max((v for v in jj.values()), key=lambda v: v[2])
        uv, _ = project(top, c)
        ax.text(uv[0], uv[1] + 0.22, tag, fontsize=14, color=INK, weight="bold", ha="center", va="bottom", zorder=8)
    b = d["ball"][k]
    if not np.isnan(b[0]) and abs(b[1] - c[1]) < span:
        uv, _ = project(np.array([b[0], b[1], max(b[2], 0.11)]), c)
        ax.scatter(uv[0], uv[1], s=60, color=INK, edgecolors=SURFACE, linewidths=1.0, zorder=7)
    lo = -span * np.sin(ELEV) - 0.5
    ax.set_xlim(-half_w, half_w)
    ax.set_ylim(lo, lo + 2 * half_h)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(LINE)
    ax.text(0.015, 0.95, d["verdict"], transform=ax.transAxes, fontsize=14, color=INK, ha="left", va="top", zorder=9)


def make(key: str) -> None:
    if Path(JP_FONT).exists():  # English labels render with the default font when it is missing
        fm.fontManager.addfont(JP_FONT)
        plt.rcParams["font.family"] = fm.FontProperties(fname=JP_FONT).get_name()
    cfg = SCENES[key]
    by_match: dict[int, set[int]] = {}
    for s in cfg["rows"]:
        by_match.setdefault(s["match"], set()).update(int(f) for f in scene_frames(s))
    pose = {m: load_pose(m, fr) for m, fr in by_match.items()}
    data = [prepare(s, pose[s["match"]]) for s in cfg["rows"]]

    fig = plt.figure(figsize=(16.0, 6.6), dpi=100)
    fig.patch.set_facecolor(SURFACE)
    top, h, gap = 0.90, 0.385, 0.075
    ax2 = [fig.add_axes([0.01, top - h - r * (h + gap), 0.475, h]) for r in range(2)]
    ax3 = [fig.add_axes([0.515, top - h - r * (h + gap), 0.475, h]) for r in range(2)]
    fig.text(0.01, 0.955, tr("トラッキング（2D）"), fontsize=16, color=INK, weight="bold", va="center")
    fig.text(0.19, 0.955, tr(cfg["note"]), fontsize=14, color=MUTED, va="center")
    fig.text(0.515, 0.955, tr("ボディポーズ（3D）"), fontsize=16, color=INK, weight="bold", va="center")
    fig.text(0.70, 0.955, tr("塗り：CBの視野120°　矢印：CBの腰の向き"), fontsize=14, color=MUTED, va="center")
    for r, s in enumerate(cfg["rows"]):
        fig.text(0.01, top - h - r * (h + gap) - 0.012, tr(s["label"]), fontsize=14, color=INK, va="top")
    half_w = 30.0
    panel = (16.0 * 0.475) / (6.6 * h)  # width / height of one panel
    half_h = half_w / panel
    n = max(len(d["frames"]) for d in data)

    def draw(k: int):
        for r, d in enumerate(data):
            kk = min(k, len(d["frames"]) - 1)
            draw_2d(ax2[r], d, kk, half_w, half_h)
            hh = d["span"] * np.sin(ELEV) + 1.6
            draw_3d(ax3[r], d, kk, hh * panel, hh)
        return ()

    if TEST_FRAMES:
        for k in TEST_FRAMES:
            draw(k)
            fig.savefig(WORK / f"test_{key}_{k}{'_en' if LANG[0] == 'en' else ''}.png")
        return
    path = OUT / (cfg["out"].replace(".gif", "_en.gif") if LANG[0] == "en" else cfg["out"])
    path.parent.mkdir(parents=True, exist_ok=True)
    FuncAnimation(fig, draw, frames=n + HOLD, blit=False).save(path, writer=PillowWriter(fps=GIF_FPS))
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB, {n + HOLD} frames)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which", nargs="*", help="fw, cb (default: both)")
    ap.add_argument("--test", type=int, nargs="*", default=[], help="save these frame numbers as PNG instead of the GIF")
    ap.add_argument("--lang", choices=["ja", "en"], default="ja", help="label language (en -> compare_*_en.gif)")
    args = ap.parse_args()
    LANG[0] = args.lang
    TEST_FRAMES.extend(args.test)
    for key in args.which or list(SCENES):
        make(key)


if __name__ == "__main__":
    main()
