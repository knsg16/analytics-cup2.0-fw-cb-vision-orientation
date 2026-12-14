"""Compute the ten pose metrics for every defender in the body-pose matches, validate them, and run the evidence studies.

    python -m cbpose.scout                     # both pose matches -> outputs/scout/

Writes per-observation tables (``*.parquet``, used for clips), ``player_metrics.csv`` (one row per defender:
pose metrics, sample sizes, percentiles among defenders, and the conventional tracking / event numbers
SkillCorner already provides) and ``validation.md`` / ``validation.json``:
reliability (first vs second half, and matches needed), what tracking alone would say, face validity,
and evidence E1-E3.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from cbpose.context import CB_POSITIONS, DEFENDER_POSITIONS, build_context
from cbpose.metrics import (approach_frames, ball_beyond_events, blindside_runs, body_shape_frames, engagement_events, lane_coverage, marking_passing_options,
                            marking_view_frames, open_play_stance, ready_stance_frames, retreat_danger, retreat_frames, retreat_onset_events,
                            scan_events, set_play_frames)
from cbpose.pose import POSE_FILES

POSE_FPS = 25.0
TARGET_RELIABILITY = 0.7


@dataclass(frozen=True)
class Metric:
    key: str
    label: str
    sample: str  # column holding the sample size
    min_sample: float
    better: str | None  # "high", "low" or None (a style: no better direction)
    question: str = ""  # the scouting question it answers


METRICS = [
    Metric("scans_per_min", "A1 Scans per minute", "head_minutes", 5.0, "high", "Does he turn his head to check around him?"),
    Metric("blind_monitor_share", "A2 Blind-side monitoring", "blind_minutes", 0.5, "high", "When his man is out of the ball's line, does he keep him in view?"),
    Metric("retreat_ball_sight", "A3 Ball sight while retreating", "retreat_head_minutes", 0.5, "high", "When he runs back, does he keep the ball in view?"),
    Metric("half_open_share", "B1 Half-open body", "shape_minutes", 3.0, None, "Is his chest half-turned so he can see the ball and the space behind?"),
    Metric("backpedal_share", "B2 Backpedal when retreating", "retreat_minutes", 0.5, "low", "When he has to drop, does he backpedal instead of turning to run?"),
    Metric("turn_latency_s", "B3 Hip turn after a retreat starts (s)", "n_onsets", 10, "low", "How quickly do his hips turn to goal once he starts dropping?"),
    Metric("ready_stance", "C1 Ready stance height (ball within 15 m)", "ready_minutes", 1.0, "low", "Is he low and ready when the ball is near?"),
    Metric("ready_width", "C2 Base width (ball within 15 m)", "ready_minutes", 1.0, None, "How wide is his base when the ball is near?"),
    Metric("ready_lean", "C3 Torso lean (ball within 15 m, deg)", "ready_minutes", 1.0, None, "Does he lean into play when the ball is near?"),
    Metric("approach_stance", "C4 Stance when a carrier runs at him", "approach_minutes", 0.3, "low", "Does he get low when a dribbler comes at him?"),
]
# tried and not reliable / not valid on two matches: reported in validation only
CANDIDATES = [
    Metric("neck_turn_deg", "x Neck rotation (head vs shoulders, deg)", "head_minutes", 5.0, None, ""),
    Metric("ball_watch_share", "x Ball in view while defending", "head_minutes", 5.0, None, ""),
    Metric("sideways_retreat_share", "x Side-on retreat share", "retreat_minutes", 0.5, None, ""),
    Metric("approach_side_on_share", "x Side-on to a dribbler", "approach_minutes", 0.3, "high", ""),
    Metric("jockey_share", "x Jockey while giving ground", "giving_minutes", 0.1, "high", ""),
    Metric("approach_width", "x Base width when a carrier runs at him", "approach_minutes", 0.3, None, ""),
    Metric("duel_stance_drop", "x Stance drop in duels (vs open play)", "duels_n", 5, "high", ""),
]
METRIC = {m.key: m for m in METRICS}


# ------------------------------------------------------------------ per match


def conventional_numbers(ctx, defenders) -> pd.DataFrame:
    """What SkillCorner already offers without pose: physical output from tracking and engagement outcomes from Dynamic Events."""
    vel = ctx.trk.velocity()
    speed = np.linalg.norm(vel, axis=2)
    rows = []
    obe = ctx.events[ctx.events.event_type == "on_ball_engagement"]
    for p in defenders:
        i = ctx.trk.idx(p)
        on = np.isfinite(ctx.trk.xy[:, i, 0]) & (ctx.trk.period > 0)
        minutes = max(on.sum() / 10 / 60, 1e-9)
        s = np.where(on, np.nan_to_num(speed[:, i]), 0.0)
        e = obe[obe.player_id == p]
        rows.append(dict(match_id=ctx.match_id, player_id=p, minutes=minutes, distance_per90=s.sum() / 10 / minutes * 90,
                         hsr_per90=s[s >= 5.56].sum() / 10 / minutes * 90,
                         top_speed=float(pd.Series(speed[on, i]).rolling(5).mean().max()) if on.any() else np.nan,
                         first_step_accel=float(np.nanquantile(np.abs(np.gradient(np.where(on, speed[:, i], np.nan)) * 10), 0.95)) if on.sum() > 20 else np.nan,
                         engagements_per90=len(e) / minutes * 90,
                         regain_rate=float(e.end_type.isin(["direct_regain", "indirect_regain"]).mean()) if len(e) else np.nan,
                         beaten_rate=float((e.beaten_by_possession == True).mean()) if len(e) else np.nan,  # noqa: E712
                         force_backward_rate=float((e.force_backward == True).mean()) if len(e) else np.nan))  # noqa: E712
    return pd.DataFrame(rows)


def conventional_by_half(ctx, defenders) -> pd.DataFrame:
    """The physical numbers again, split by half, so their reliability can be compared with the pose metrics."""
    vel = ctx.trk.velocity()
    speed = np.linalg.norm(vel, axis=2)
    rows = []
    for p in defenders:
        i = ctx.trk.idx(p)
        for period in (1, 2):
            on = np.isfinite(ctx.trk.xy[:, i, 0]) & (ctx.trk.period == period)
            if on.sum() < 200:
                continue
            minutes = on.sum() / 10 / 60
            s = np.where(on, np.nan_to_num(speed[:, i]), 0.0)
            rows.append(dict(match_id=ctx.match_id, player_id=p, period=period, minutes=minutes,
                             distance_per90=s.sum() / 10 / minutes * 90,
                             top_speed=float(pd.Series(speed[on, i]).rolling(5).mean().max()),
                             first_step_accel=float(np.nanquantile(np.abs(np.gradient(np.where(on, speed[:, i], np.nan)) * 10), 0.95))))
    return pd.DataFrame(rows)


def compute_match(match_id: int) -> dict[str, pd.DataFrame]:
    t = time.time()
    ctx = build_context(match_id)
    defenders = [int(p) for p in ctx.trk.player_ids if ctx.trk.position_of.get(int(p)) in DEFENDER_POSITIONS]
    out = {}
    out["scans"], out["scan_exposure"] = scan_events(ctx, defenders)
    out["marking_view"] = marking_view_frames(ctx, defenders)
    out["body_shape"] = body_shape_frames(ctx, defenders)
    out["retreats"] = retreat_frames(ctx, defenders)
    out["retreat_onsets"] = retreat_danger(ctx, retreat_onset_events(ctx, defenders))
    out["ready_stance"] = ready_stance_frames(ctx, defenders)
    out["engagements"] = engagement_events(ctx, defenders)
    out["stance_baseline"] = open_play_stance(ctx, defenders, out["engagements"])
    out["approach"] = approach_frames(ctx, defenders)
    out["ball_beyond"] = ball_beyond_events(ctx, defenders)
    out["marking_options"] = marking_passing_options(ctx, defenders)
    out["runs_against"] = blindside_runs(ctx, defenders)
    out["set_play_frames"], out["set_plays"] = set_play_frames(ctx, defenders)
    outfield = [int(p) for p in ctx.trk.player_ids if ctx.trk.position_of.get(int(p)) not in (None, "GK")]
    out["lanes"] = lane_coverage(ctx, outfield)  # every outfield screener, so the effect has power; the metric uses defenders only
    out["conventional"] = conventional_numbers(ctx, defenders)
    out["conventional_half"] = conventional_by_half(ctx, defenders)
    teams = {ctx.meta["home_team"]["id"]: ctx.meta["home_team"]["short_name"], ctx.meta["away_team"]["id"]: ctx.meta["away_team"]["short_name"]}
    out["players"] = pd.DataFrame([dict(match_id=match_id, player_id=p, name=ctx.names.get(p), team=teams.get(ctx.trk.team_of[p]),
                                        position=ctx.trk.position_of.get(p)) for p in defenders])
    print(f"{match_id}: " + ", ".join(f"{k} {len(v)}" for k, v in out.items()) + f" ({time.time() - t:.0f}s)", flush=True)
    return out


# ------------------------------------------------------------------ aggregation


def _minutes(s: pd.Series) -> float:
    return len(s) / POSE_FPS / 60


def aggregate(tables: dict[str, pd.DataFrame], by: list[str]) -> pd.DataFrame:
    """One row per ``by`` group (player, or player + period) with every metric and its sample size."""
    parts = []
    exp = tables["scan_exposure"].groupby(by).minutes.sum().rename("head_minutes")
    sc = tables["scans"]
    a = pd.concat([exp, sc.groupby(by).size().rename("n_scans"), sc.groupby(by).opponent_in_view.mean().rename("useful_scan_share")], axis=1)
    a["n_scans"] = a.n_scans.fillna(0)
    a["scans_per_min"] = a.n_scans / a.head_minutes
    ex = tables["scan_exposure"].groupby(by)[["frames", "neck_sum", "watch_frames"]].sum()
    a["neck_turn_deg"] = ex.neck_sum / ex.frames
    a["ball_watch_share"] = ex.watch_frames / ex.frames
    parts.append(a)

    mv = tables["marking_view"]
    blind = mv[mv.stance_angle_deg >= 45]
    parts.append(blind.groupby(by).agg(blind_minutes=("in_view", _minutes), blind_monitor_share=("in_view", "mean"),
                                       proxy_blind_monitor_share=("proxy_in_view", "mean")))
    bs = tables["body_shape"]
    parts.append(bs.groupby(by).agg(shape_minutes=("half_open", _minutes), half_open_share=("half_open", "mean")))
    parts.append(bs[bs.moving].groupby(by).agg(proxy_half_open_share=("proxy_half_open", "mean"), moving_half_open_share=("half_open", "mean")))
    rt = tables["retreats"]
    parts.append(rt.groupby(by).agg(retreat_minutes=("backpedal", _minutes), backpedal_share=("backpedal", "mean"), sideways_retreat_share=("sideways", "mean")))
    rth = rt.dropna(subset=["ball_in_view"])
    parts.append(rth.groupby(by).agg(retreat_head_minutes=("ball_in_view", _minutes), retreat_ball_sight=("ball_in_view", "mean")))
    ro = tables["retreat_onsets"]
    if len(ro):
        parts.append(ro.groupby(by).agg(n_onsets=("turn_latency_s", "size"), turn_latency_s=("turn_latency_s", lambda s: s.fillna(1.5).median())))
    rs = tables["ready_stance"]
    parts.append(rs.groupby(by).agg(ready_minutes=("stance", _minutes), ready_stance=("stance", "median"), ready_width=("foot_spread", "median"),
                                    ready_lean=("lean", "median")))
    en = tables["engagements"]
    if len(en):
        g = en.groupby(by).agg(duels_n=("event_id", "size"), duel_stance=("stance", "median"))
        base = tables["stance_baseline"]
        base = base.groupby(by).open_play_stance.median()
        g["open_play_stance"] = base.reindex(g.index)
        g["duel_stance_drop"] = g.open_play_stance - g.duel_stance
        parts.append(g)
    ap = tables["approach"]
    if len(ap):
        parts.append(ap.groupby(by).agg(approach_minutes=("side_on", _minutes), approach_side_on_share=("side_on", "mean"),
                                        proxy_approach_side_on_share=("proxy_side_on", "mean"),
                                        approach_stance=("stance", "median"), approach_width=("foot_spread", "median")))
        parts.append(ap[ap.giving_ground].groupby(by).agg(giving_minutes=("jockey", _minutes), jockey_share=("jockey", "mean"),
                                                          turned_away_share=("turned_away", "mean")))
    return pd.concat(parts, axis=1)


def sample_ok(df: pd.DataFrame, scale: float = 1.0) -> pd.DataFrame:
    return pd.DataFrame({m.key: (df[m.sample].fillna(0) >= m.min_sample * scale) if m.sample in df else False for m in METRICS + CANDIDATES}, index=df.index)


def matches_needed(r_half: float, target: float = TARGET_RELIABILITY) -> float:
    """Spearman-Brown: halves needed for ``target`` given the reliability of one half, returned in matches (2 halves)."""
    if not np.isfinite(r_half) or r_half <= 0:
        return np.inf
    return target * (1 - r_half) / (r_half * (1 - target)) / 2


POSITION_GROUP = {"LCB": "CB", "RCB": "CB", "CB": "CB", "LB": "FB", "RB": "FB", "LWB": "FB", "RWB": "FB", "DM": "DM", "LDM": "DM", "RDM": "DM"}


def tier_of(one_match: float) -> str:
    """core: reliability >= 0.7 from one match; developing: >= 0.5 (about two matches); experimental: below."""
    if not np.isfinite(one_match):
        return "experimental"
    return "core" if one_match >= 0.7 else "developing" if one_match >= 0.5 else "experimental"


def reliability(tables, n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Half-vs-half rank correlation of players within their position group (CB / full-back / DM).

    Each half's values are ranked inside the player's position group, so stable differences between positions
    (e.g. full-backs retreating differently from CBs) cannot inflate the reliability; the pooled correlation is kept
    for comparison. CIs resample players."""
    per = aggregate(tables, ["player_id", "period"])
    group = tables["players"].drop_duplicates("player_id").set_index("player_id").position.map(POSITION_GROUP)
    ok = sample_ok(per, scale=0.5)
    rng = np.random.default_rng(seed)
    rows = []
    for m in METRICS + CANDIDATES:
        row = dict(key=m.key, metric=m.label, players=0)
        if m.key in per:
            w = per.loc[ok[m.key] & per[m.key].notna(), m.key].unstack("period")
            if 1 in w and 2 in w:
                w = w[[1, 2]].dropna()
                row["players"] = len(w)
                if len(w) >= 8:
                    wr = w.groupby(group.reindex(w.index)).rank(pct=True)
                    r = spearmanr(wr[1], wr[2]).statistic
                    boots = []
                    for _ in range(n_boot):
                        s = wr.iloc[rng.integers(0, len(wr), len(wr))]
                        boots.append(spearmanr(s[1], s[2]).statistic)
                    pooled = spearmanr(w[1], w[2]).statistic
                    row.update(half_vs_half=r, ci_low=np.nanquantile(boots, 0.025), ci_high=np.nanquantile(boots, 0.975),
                               one_match=2 * r / (1 + r) if r > 0 else np.nan, matches_for_0_7=matches_needed(r),
                               pooled_half_vs_half=pooled, pooled_one_match=2 * pooled / (1 + pooled) if pooled > 0 else np.nan)
        row["tier"] = tier_of(row.get("one_match", np.nan))
        rows.append(row)
    return pd.DataFrame(rows)


def boot_diff(df: pd.DataFrame, group_col: str, a, b, outcome: str, cluster: str = "player_id", n: int = 2000, seed: int = 0) -> dict:
    """Mean outcome in group a minus group b, 95% CI resampling players (clusters)."""
    d = df[df[group_col].isin([a, b])].dropna(subset=[outcome])
    point = d[d[group_col] == a][outcome].mean() - d[d[group_col] == b][outcome].mean()
    rng = np.random.default_rng(seed)
    groups = [g for _, g in d.groupby(cluster)]
    diffs = []
    for _ in range(n):
        s = pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        x, y = s[s[group_col] == a][outcome], s[s[group_col] == b][outcome]
        if len(x) and len(y):
            diffs.append(x.mean() - y.mean())
    return dict(outcome=outcome, a=str(a), b=str(b), n_a=int((d[group_col] == a).sum()), n_b=int((d[group_col] == b).sum()),
                players=len(groups), mean_a=float(d[d[group_col] == a][outcome].mean()), mean_b=float(d[d[group_col] == b][outcome].mean()),
                diff=float(point), ci_low=float(np.quantile(diffs, 0.025)) if diffs else np.nan, ci_high=float(np.quantile(diffs, 0.975)) if diffs else np.nan)


def continuous_effect(d: pd.DataFrame, x: str, outcome: str, controls: list[str], cluster: str = "player_id",
                       per: float = 10.0, n: int = 2000, seed: int = 0) -> dict:
    """OLS slope of ``outcome`` on ``x`` (reported per ``per`` units) with controls; 95% CI resampling clusters."""
    def fit(s):
        X = np.column_stack([np.ones(len(s)), s[x].to_numpy(float)] + [s[c].to_numpy(float) for c in controls])
        beta, *_ = np.linalg.lstsq(X, s[outcome].to_numpy(float), rcond=None)
        return beta[1]

    point = fit(d)
    rng = np.random.default_rng(seed)
    groups = [g for _, g in d.groupby(cluster)]
    boots = [fit(pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))])) for _ in range(n)]
    return dict(effect_per_10cm=point * per, ci_low=float(np.quantile(boots, 0.025) * per), ci_high=float(np.quantile(boots, 0.975) * per))


def adjusted_group_effects(df: pd.DataFrame, group: str, ref, outcome: str, controls: list[str], cluster: str = "player_id",
                           n: int = 2000, seed: int = 0) -> pd.DataFrame:
    """OLS of outcome on group dummies (vs ``ref``) plus controls; 95% CI resampling players (clusters)."""
    d = df.dropna(subset=[outcome, group] + controls)
    levels = [g for g in sorted(d[group].unique()) if g != ref]

    def fit(x):
        X = np.column_stack([np.ones(len(x))] + [(x[group] == g).to_numpy(float) for g in levels] + [x[c].to_numpy(float) for c in controls])
        beta, *_ = np.linalg.lstsq(X, x[outcome].to_numpy(float), rcond=None)
        return beta[1 : 1 + len(levels)]

    point = fit(d)
    rng = np.random.default_rng(seed)
    groups = [g for _, g in d.groupby(cluster)]
    boots = []
    for _ in range(n):
        s = pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if all((s[group] == g).any() for g in levels + [ref]):
            boots.append(fit(s))
    boots = np.array(boots)
    return pd.DataFrame(dict(group=levels, vs=ref, adjusted_diff=point, ci_low=np.quantile(boots, 0.025, axis=0), ci_high=np.quantile(boots, 0.975, axis=0),
                             n=[int((d[group] == g).sum()) for g in levels], controls=", ".join(controls)))


def _md(df, **kw) -> str:
    return df.round(3).to_markdown(**kw)


# ------------------------------------------------------------------ main


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matches", type=int, nargs="*", default=list(POSE_FILES))
    ap.add_argument("--out", default="outputs/scout")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    per_match = [compute_match(m) for m in args.matches]
    tables = {k: pd.concat([pm[k] for pm in per_match if len(pm[k])] or [pd.DataFrame()], ignore_index=True) for k in per_match[0]}
    for k, v in tables.items():
        v.to_parquet(out / f"{k}.parquet", index=False)

    # player table
    pm = aggregate(tables, ["match_id", "player_id"])
    pm = tables["players"].set_index(["match_id", "player_id"]).join(pm, how="left").join(tables["conventional"].set_index(["match_id", "player_id"]))
    ok = sample_ok(pm)
    for m in METRICS:
        pm[f"{m.key}_enough"] = ok[m.key] & pm[m.key].notna()
        pct = pm.loc[pm[f"{m.key}_enough"], m.key].rank(pct=True)
        pm[f"{m.key}_pct"] = (1 - pct + 1 / max(len(pct), 1)) if m.better == "low" else pct
    pm = pm.reset_index()
    pm.to_csv(out / "player_metrics.csv", index=False)

    results = {}
    lines = ["# Body-pose metrics for centre-back scouting: validation", "",
             f"Matches: {args.matches}; defenders: {len(pm)} (centre-backs: {pm.position.isin(CB_POSITIONS).sum()})", ""]

    # 1. reliability
    rel = reliability(tables)
    lines += ["## 1. Reliability: first half vs second half, within position group", "",
              "Spearman correlation of player ranks (within CB / full-back / DM) between halves, defenders with enough sample in both halves;",
              f"95% CI resampling players; `one_match` = Spearman-Brown for a full match; `matches_for_0_7` = matches needed for {TARGET_RELIABILITY};",
              "`tier`: core >= 0.7 from one match, developing >= 0.5, experimental below; `pooled_*` = ranks across all defenders (inflated by position differences).", "",
              _md(rel, index=False), ""]
    results["reliability"] = rel.to_dict(orient="records")

    # 2. what tracking alone would say
    prox = []
    for key, proxy, desc in [("blind_monitor_share", "proxy_blind_monitor_share", "head points at the ball"),
                             ("moving_half_open_share", "proxy_half_open_share", "body faces the direction of movement"),
                             ("approach_side_on_share", "proxy_approach_side_on_share", "body faces the direction of movement")]:
        if key not in pm or proxy not in pm:
            continue
        d = pm[[key, proxy]].dropna()
        if len(d) >= 8:
            prox.append(dict(metric=key, tracking_proxy=desc, players=len(d), pose_mean=d[key].mean(), proxy_mean=d[proxy].mean(),
                             player_spearman=spearmanr(d[key], d[proxy]).statistic, mean_abs_diff=(d[key] - d[proxy]).abs().mean()))
    prox = pd.DataFrame(prox)
    lines += ["## 2. Could tracking alone give the same number?", "",
              "Tracking has no body orientation, so the best stand-in assumes the body faces where the player moves or the ball.",
              "A low player-level correlation means the pose metric ranks players differently from what tracking can compute.", "",
              _md(prox, index=False), ""]
    results["proxies"] = prox.to_dict(orient="records")
    conv_cols = ["distance_per90", "hsr_per90", "top_speed", "engagements_per90", "regain_rate", "beaten_rate"]
    corr = {}
    for m in METRICS:
        d = pm[pm[f"{m.key}_enough"]]
        corr[m.label] = {c: spearmanr(d[m.key], d[c], nan_policy="omit").statistic if len(d) >= 8 else np.nan for c in conv_cols}
    corr = pd.DataFrame(corr).T
    lines += ["### Correlation of pose metrics with conventional SkillCorner numbers (defenders, Spearman)", "", _md(corr), ""]
    results["conventional_corr"] = corr.to_dict()

    # 3. face validity
    fv = []
    ex = tables["scan_exposure"].groupby(["player_id", "near"]).minutes.sum().unstack()
    sc = tables["scans"].groupby(["player_id", "near"]).size().unstack().reindex(ex.index).fillna(0)
    rate = (sc / ex).where(ex >= 2).dropna()
    results["scans_near_far"] = dict(far=float(rate[False].median()), near=float(rate[True].median()))
    ex2 = tables["scan_exposure"].groupby(["player_id", "blind_opponent"]).minutes.sum().unstack()
    sc2 = tables["scans"].groupby(["player_id", "blind_opponent"]).size().unstack().reindex(ex2.index).fillna(0)
    r2 = (sc2 / ex2).where(ex2 >= 1).dropna()
    if True in r2 and False in r2:
        fv.append(dict(check="A1 scans/min: opponent within 10 m behind his head vs not", value_a=r2[True].median(), value_b=r2[False].median(),
                       players_a_gt_b=(r2[True] > r2[False]).mean(), players=len(r2)))
    sct = tables["scans"]
    tgt = sct.groupby("player_id")[["opponent_in_view", "opponent_in_mirrored_view"]].mean()
    tgt = tgt[sct.groupby("player_id").size() >= 10]
    fv.append(dict(check="A1 scans that find an opponent within 15 m: actual look vs same look mirrored across the ball", value_a=tgt.opponent_in_view.median(),
                   value_b=tgt.opponent_in_mirrored_view.median(), players_a_gt_b=(tgt.opponent_in_view > tgt.opponent_in_mirrored_view).mean(), players=len(tgt)))
    rt = tables["retreats"]
    band = pd.cut(rt.speed, [2.5, 4, 20], labels=["slow", "fast"])
    bp = rt.groupby([rt.player_id, band], observed=True).backpedal.mean().unstack().dropna()
    fv.append(dict(check="B2 backpedal share: retreat 2.5-4 m/s vs > 4 m/s", value_a=bp["slow"].median(), value_b=bp["fast"].median(), players_a_gt_b=(bp["slow"] > bp["fast"]).mean(), players=len(bp)))
    rs = tables["ready_stance"]
    near = rs.groupby([rs.player_id, rs.dist_ball < 5]).stance.median().unstack().dropna()
    fv.append(dict(check="C1 stance height: ball 5-15 m vs < 5 m", value_a=near[False].median(), value_b=near[True].median(), players_a_gt_b=(near[False] > near[True]).mean(), players=len(near)))
    wl = rs.groupby([rs.player_id, rs.dist_ball < 5])[["foot_spread", "lean"]].median().unstack().dropna()
    fv.append(dict(check="C2 base width: ball < 5 m vs 5-15 m", value_a=wl["foot_spread"][True].median(), value_b=wl["foot_spread"][False].median(),
                   players_a_gt_b=(wl["foot_spread"][True] > wl["foot_spread"][False]).mean(), players=len(wl)))
    fv.append(dict(check="C3 torso lean: ball < 5 m vs 5-15 m", value_a=wl["lean"][True].median(), value_b=wl["lean"][False].median(),
                   players_a_gt_b=(wl["lean"][True] > wl["lean"][False]).mean(), players=len(wl)))
    rth = rt.dropna(subset=["ball_in_view"])
    bsig = rth.groupby([rth.player_id, pd.cut(rth.speed, [2.5, 4, 20], labels=["slow", "fast"])], observed=True).ball_in_view.mean().unstack().dropna()
    fv.append(dict(check="A3 ball sight: retreat 2.5-4 m/s vs > 4 m/s", value_a=bsig["slow"].median(), value_b=bsig["fast"].median(),
                   players_a_gt_b=(bsig["slow"] > bsig["fast"]).mean(), players=len(bsig)))
    mvv = tables["marking_view"]
    mvb = mvv[mvv.stance_angle_deg >= 45]
    close = mvb.groupby([mvb.player_id, mvb.distance_m < 2.5]).in_view.mean().unstack().dropna()
    fv.append(dict(check="A2 blind-side monitoring: opponent < 2.5 m vs 2.5-5 m", value_a=close[True].median(), value_b=close[False].median(),
                   players_a_gt_b=(close[True] > close[False]).mean(), players=len(close)))
    c1 = pm[["open_play_stance", "duel_stance"]].dropna()
    fv.append(dict(check="Stance height: open play vs SkillCorner engagements", value_a=c1.open_play_stance.median(), value_b=c1.duel_stance.median(), players_a_gt_b=(c1.open_play_stance > c1.duel_stance).mean(), players=len(c1)))
    appr = tables["approach"]
    if len(appr):
        st = appr.dropna(subset=["stance"]).groupby([appr.player_id, appr.distance_m < 4]).stance.median().unstack().dropna()
        fv.append(dict(check="C4 stance height: carrier 4-8 m vs < 4 m", value_a=st[False].median(), value_b=st[True].median(), players_a_gt_b=(st[False] > st[True]).mean(), players=len(st)))
        cl = appr[appr.giving_ground].groupby([appr.player_id, appr.distance_m < 4]).jockey.mean().unstack().dropna()
        fv.append(dict(check="x jockey share: carrier < 4 m vs 4-8 m", value_a=cl[True].median(), value_b=cl[False].median(), players_a_gt_b=(cl[True] > cl[False]).mean(), players=len(cl)))
    fv = pd.DataFrame(fv)
    lines += ["## 3. Face validity (does the metric move the way football logic says?)", "", _md(fv, index=False), ""]
    results["face_validity"] = fv.to_dict(orient="records")

    # 4. evidence
    ev = []
    ro = tables["retreat_onsets"]
    rog = ro.dropna(subset=["runner_gain_m"]) if len(ro) else ro
    if len(rog):
        for b in ["backpedal", "side"]:
            ev.append(dict(study="E1 ground lost to a runner in 1.5 s (m)", **boot_diff(rog, "start_body", b, "turned", "runner_gain_m")))
    bb = tables["ball_beyond"]
    if len(bb):
        bb = bb[bb.goalward_speed_0.abs() < 1.5].assign(  # not already running: how much he speeds up
            speed_gain_05=lambda x: x.goalward_speed_05 - x.goalward_speed_0, speed_gain_10=lambda x: x.goalward_speed_10 - x.goalward_speed_0)
        for o in ["speed_gain_05", "speed_gain_10"]:
            ev.append(dict(study="E2 goalward speed after the ball is played beyond (m/s)", **boot_diff(bb, "body", "half-turned", "facing play", o)))
    mo = tables["marking_options"]
    if len(mo) and mo.in_view.notna().any():
        m4 = mo.dropna(subset=["in_view"]).assign(seen=np.where(mo.dropna(subset=["in_view"]).in_view, "in view", "out of view"))
        for o in ["targeted", "received", "dangerous", "lead_to_shot", "xthreat"]:
            ev.append(dict(study="E4 marked attacker as a passing option (SkillCorner)",
                           **boot_diff(m4.assign(**{o: m4[o].astype(float)}), "seen", "in view", "out of view", o)))
    ro5 = tables["retreat_onsets"]
    if len(ro5) and "box_entry_5s" in ro5:
        for o in ["box_entry_5s", "shot_5s"]:
            for b in ["backpedal", "side"]:
                ev.append(dict(study="E5 opponent danger within 5 s of a retreat start",
                               **boot_diff(ro5.assign(**{o: ro5[o].astype(float)}), "start_body", b, "turned", o)))
        sight = ro5.dropna(subset=["ball_sight_share"]).copy()
        sight["sight"] = np.where(sight.ball_sight_share >= sight.ball_sight_share.median(), "ball in view", "ball out of view")
        for o in ["box_entry_5s", "shot_5s"]:
            ev.append(dict(study="E5 opponent danger within 5 s of a retreat start",
                           **boot_diff(sight.assign(**{o: sight[o].astype(float)}), "sight", "ball out of view", "ball in view", o)))
    en = tables["engagements"].copy()
    if len(en):
        rel_stance = en.stance - en.groupby("player_id").stance.transform("median")
        en["stance_group"] = np.where(rel_stance < 0, "lower than usual", "higher than usual")
        for o in ["regain", "beaten_by_possession", "force_backward", "reduce_danger"]:
            ev.append(dict(study="E3 engagement outcome rate (SkillCorner label)",
                           **boot_diff(en.assign(**{o: en[o].astype(float)}), "stance_group", "lower than usual", "higher than usual", o)))
    ev = pd.DataFrame(ev)
    lines += ["## 4. Evidence: do these body shapes matter?", "",
              "Mean in group a minus group b; 95% CI resampling players.",
              "E1: retreat starts by body orientation. E2: goalward speed after a forward ball beyond him (defenders moving < 1.5 m/s at the pass).",
              "E3: SkillCorner engagement outcomes when the defender is lower vs higher than his own usual duel stance.",
              "E4: SkillCorner passing options to an attacker the defender is marking, by whether the defender had him in view.",
              "E5: what the opponent gets in the 5 s after a retreat starts (ball inside the penalty area, shot).", "",
              _md(ev, index=False), ""]
    if len(rog):
        adj = adjusted_group_effects(rog, "start_body", "turned", "runner_gain_m", ["runner_distance_m", "runner_goalward_speed", "defender_goalward_speed"])
        lines += ["E1 adjusted for the runner's distance and goalward speed and the defender's speed at the start (OLS, CI resampling players)", "", _md(adj, index=False), ""]
        results["e1_adjusted"] = adj.to_dict(orient="records")
    if len(ro):
        lines += ["E1 context: retreat starts by body orientation", "", _md(ro.groupby("start_body").agg(
            runner_distance=("runner_distance_m", "mean"), runner_speed=("runner_goalward_speed", "mean"),
            n=("turn_latency_s", "size"), with_runner=("runner_gain_m", lambda s: s.notna().sum()), defender_speed=("defender_goalward_speed", "mean"),
            turned_within=("turned_within_horizon", "mean"), turn_latency=("turn_latency_s", "median"))), ""]
    if len(bb):
        lines += ["E2 context", "", _md(bb.groupby("body")[["goalward_speed_0", "goalward_speed_05", "goalward_speed_10"]].agg(["mean", "size"])), ""]
    results["evidence"] = ev.to_dict(orient="records")

    # E4 adjusted: same marking geometry, does seeing him still matter?
    if len(mo) and mo.in_view.notna().any():
        m4 = mo.dropna(subset=["in_view", "stance_angle_deg"]).copy()
        m4["seen"] = np.where(m4.in_view, "in view", "out of view")
        adj4 = []
        for o in ["dangerous", "xthreat"]:
            a4 = adjusted_group_effects(m4.assign(**{o: m4[o].astype(float)}), "seen", "out of view", o, ["stance_angle_deg", "distance_m", "xpass_completion"])
            adj4.append(a4.assign(outcome=o))
        adj4 = pd.concat(adj4, ignore_index=True)
        lines += ["E4 adjusted for the marking geometry (angle between ball and attacker, distance) and SkillCorner's pass-completion model", "",
                  _md(adj4, index=False), ""]
        results["e4_adjusted"] = adj4.to_dict(orient="records")

    # E6: does first-step acceleration make up for a poor body at the retreat start?
    if len(rog) and "first_step_accel" in rog:
        r6 = rog.dropna(subset=["first_step_accel"]).copy()
        adj6 = adjusted_group_effects(r6, "start_body", "turned", "runner_gain_m",
                                      ["first_step_accel", "runner_distance_m", "runner_goalward_speed", "defender_goalward_speed"])
        fast = r6.first_step_accel >= r6.first_step_accel.median()
        r6["profile"] = np.where(r6.start_body == "turned", "body ok", "body late") + np.where(fast, " + quick first step", " + slow first step")
        grid = r6.groupby("profile").agg(n=("runner_gain_m", "size"), runner_gain=("runner_gain_m", "mean"), accel=("first_step_accel", "mean"))
        comp = [boot_diff(r6, "profile", "body late + quick first step", "body ok + quick first step", "runner_gain_m"),
                boot_diff(r6, "profile", "body late + slow first step", "body ok + slow first step", "runner_gain_m"),
                boot_diff(r6, "profile", "body late + quick first step", "body late + slow first step", "runner_gain_m")]
        lines += ["## 5. Does a quick first step make up for a late body? (E6)", "",
                  "Retreat starts with a runner nearby, split by the defender's goalward acceleration over the first second (median split).",
                  "`adjusted_diff` repeats E1 with acceleration as a control: the cost of a late body that acceleration does not explain.", "",
                  _md(adj6, index=False), "", _md(grid), "", _md(pd.DataFrame(comp), index=False), ""]
        results["e6"] = dict(adjusted=adj6.to_dict(orient="records"), grid=grid.reset_index().to_dict(orient="records"), contrasts=comp)

    # Q2: do opponent runs start in the defender's blind moment, and does that change what the run produces?
    rn = tables["runs_against"]
    if len(rn):
        base = rn.dropna(subset=["baseline_in_view"])
        base = base[base.baseline_frames >= 5]
        paired = pd.DataFrame(dict(at_run_start=base.in_view.astype(float), own_baseline=base.baseline_in_view))
        lines += ["## 5. Do opponent runs start when the defender is not looking? (questions.md #2)", "",
                  f"{len(base)} SkillCorner off-ball runs with a defender within 25 m and a usable head direction.",
                  "`at_run_start`: runner inside the defender's ±60 deg view the moment the run starts.",
                  "`own_baseline`: the same pair over the 4 to 1 seconds before, so each run is compared with that defender's own view of that runner.", "",
                  _md(pd.DataFrame(dict(mean=paired.mean(), median=paired.median())).T), "",
                  _md(base.groupby("subtype").agg(runs=("in_view", "size"), at_run_start=("in_view", "mean"),
                                                  own_baseline=("baseline_in_view", "mean"), received=("received", "mean"))), ""]
        attacking = base[base.subtype.isin(["behind", "run_ahead_of_the_ball", "cross_receiver", "pulling_wide", "underlap", "pulling_half_space"])]
        lines += [f"Runs that attack space behind or wide ({len(attacking)}): in view at the start {attacking.in_view.mean():.3f} "
                  f"vs the defenders' own baseline {attacking.baseline_in_view.mean():.3f}; "
                  f"runs towards the ball ({len(base) - len(attacking)}): {base[~base.index.isin(attacking.index)].in_view.mean():.3f} "
                  f"vs {base[~base.index.isin(attacking.index)].baseline_in_view.mean():.3f}", ""]
        boot = [boot_diff(base.assign(**{o: base[o].astype(float)}), "in_view", True, False, o) for o in
                ("targeted", "received", "dangerous", "lead_to_shot", "xthreat", "line_gain")]
        boot = pd.DataFrame(boot)
        lines += ["What a run produces when it starts inside the defender's view vs outside it (95% CI resampling defenders)", "",
                  _md(boot, index=False), ""]
        # same comparison with the geometry held fixed: how far and at what angle the runner was, his speed, and the run type
        adj = base.copy()
        adj["seen"] = np.where(adj.in_view, "in view", "out of view")
        for st in [x for x in adj.subtype.value_counts().index[:6]]:
            adj[f"is_{st}"] = (adj.subtype == st).astype(float)
        controls = ["distance_m", "stance_angle_deg", "runner_depth_m", "runner_speed"] + [f"is_{x}" for x in adj.subtype.value_counts().index[:6]]
        adj_rows = []
        for o in ("dangerous", "xthreat", "line_gain"):
            a = adjusted_group_effects(adj.assign(**{o: adj[o].astype(float)}), "seen", "out of view", o, controls)
            adj_rows.append(a.assign(outcome=o))
        adj_rows = pd.concat(adj_rows, ignore_index=True)
        adj_rows["controls"] = "distance, angle to the ball line, depth, runner speed, run type"
        lines += ["Adjusted for the geometry (distance, angle between ball and runner, how far behind the defender the runner is,",
                  "runner speed) and the run type", "", _md(adj_rows, index=False), ""]
        results["q2_blindside_runs"] = dict(paired=paired.mean().to_dict(), outcomes=boot.to_dict(orient="records"),
                                            adjusted=adj_rows.to_dict(orient="records"))

    ln = tables["lanes"].dropna(subset=["blocked_width_m"]) if "lanes" in tables else pd.DataFrame()
    if len(ln):
        ln = ln.copy()
        ln["width_cm"] = ln.blocked_width_m * 100
        ln["body"] = np.where(ln.blocked_width_m >= 0.38, "square to the lane", np.where(ln.blocked_width_m <= 0.3, "edge-on", "half"))
        lines += ["## 7. Cover shadow: how much of the lane does his body actually block? (questions.md #31)", "",
                  f"{len(ln)} defender x passing-option pairs where the defender stands in the lane (within 2 m of the line, lane at least 6 m).",
                  "Standing in the lane is geometry; the width his body presents across it is not. Square to the lane screens about 45 cm, edge-on about 25 cm.", "",
                  _md(ln.groupby("body").agg(pairs=("event_id", "size"), width_m=("blocked_width_m", "mean"), lane_m=("lane_m", "mean"),
                                             perp_m=("perp_m", "mean"), targeted=("targeted", "mean"), received=("received", "mean"),
                                             dangerous=("dangerous", "mean"))), ""]
        boot = pd.DataFrame([boot_diff(ln.assign(**{o: ln[o].astype(float)}), "body", "square to the lane", "edge-on", o)
                             for o in ("targeted", "received", "dangerous", "xthreat")])
        adjusted = []
        for o in ("targeted", "received", "dangerous"):
            a = adjusted_group_effects(ln.assign(**{o: ln[o].astype(float)}), "body", "edge-on", o,
                                       ["lane_m", "perp_m", "along_lane_m", "xpass_completion"])
            adjusted.append(a.assign(outcome=o))
        adjusted = pd.concat(adjusted, ignore_index=True)
        lines += ["Square to the lane vs edge-on (95% CI resampling defenders)", "", _md(boot, index=False), "",
                  "Adjusted for the geometry of the same lane (length, how far off the line he is, how far along it, and SkillCorner's pass-completion model)", "",
                  _md(adjusted, index=False), ""]
        cont = []
        for o in ("targeted", "received", "dangerous"):
            d = ln.dropna(subset=[o, "width_cm", "lane_m", "perp_m", "along_lane_m", "xpass_completion"]).copy()
            d[o] = d[o].astype(float)
            cont.append(dict(outcome=o, n=len(d), players=d.player_id.nunique(),
                             **continuous_effect(d, "width_cm", o, ["lane_m", "perp_m", "along_lane_m", "xpass_completion"])))
        cont = pd.DataFrame(cont)
        lines += ["Continuous version: change in the outcome per 10 cm of extra body width across the lane, same controls,",
                  "every outfield screener included (95% CI resampling the screening players)", "", _md(cont, index=False), "",
                  f"Defenders only: {int(ln.position.isin(DEFENDER_POSITIONS).sum())} of {len(ln)} pairs.", ""]
        results["q31_cover_shadow"] = dict(raw=boot.to_dict(orient="records"), adjusted=adjusted.to_dict(orient="records"),
                                           continuous=cont.to_dict(orient="records"))

    sp = tables["set_plays"]
    if len(sp):
        per_player = sp.groupby("player_id").agg(set_plays=("play_no", "nunique"), seconds=("seconds", "sum"),
                                                 ball_watch_share=("ball_watch_share", "mean"), checks=("checks", "sum"))
        per_player["checks_per_min"] = per_player.checks / (per_player.seconds / 60)
        per_player = per_player.join(tables["players"].drop_duplicates("player_id").set_index("player_id")[["name", "position"]])
        per_player = per_player[per_player.seconds >= 20]
        lines += ["## 6. Defending set plays: does he watch the ball or find his man? (questions.md #11)", "",
                  f"{sp.play_no.nunique()} defending set plays, {len(sp)} defender-appearances with a usable head direction within 25 m of his own goal.",
                  "Tracking puts every defender in the box; only pose says where they are looking.", "",
                  _md(per_player[per_player.position.isin(CB_POSITIONS)][["name", "position", "set_plays", "seconds", "ball_watch_share", "checks_per_min"]]
                      .sort_values("ball_watch_share"), index=False), "",
                  f"All defenders: ball-watch share median {per_player.ball_watch_share.median():.2f} "
                  f"(range {per_player.ball_watch_share.min():.2f}-{per_player.ball_watch_share.max():.2f}), "
                  f"glances at the man {per_player.checks_per_min.median():.1f}/min "
                  f"(range {per_player.checks_per_min.min():.1f}-{per_player.checks_per_min.max():.1f})", ""]
        results["q11_set_plays"] = per_player.reset_index().to_dict(orient="records")

    cbs = pm[pm.position.isin(CB_POSITIONS)]
    lines += ["## Centre-backs", "", _md(cbs[["name", "team", "position"] + [m.key for m in METRICS if m.key in cbs]], index=False), ""]
    (out / "validation.md").write_text("\n".join(lines))
    (out / "validation.json").write_text(json.dumps(results, indent=1, default=float))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
