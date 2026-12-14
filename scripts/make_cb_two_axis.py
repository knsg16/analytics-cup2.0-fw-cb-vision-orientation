"""Centre-backs on two axes, drawn with SkillCorner's skillcornerviz scatter plot.

    python scripts/make_cb_two_axis.py     # after python -m cbattack.defend -> docs/figures/cb_two_axis.png

x: runs in behind per 90 minutes that started on his back (outside his 120 deg view) while his hips
   needed more than a 90 deg turn to follow ("追えない体勢で背後を取られた")
y: pass interceptions per 90 minutes (SkillCorner player_possession events with start_type pass_interception)

Minutes and interceptions are taken from the matches in which he played centre-back.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter
from skillcornerviz.standard_plots import scatter_plot

from cbpose.data import REPO_ROOT, load_dynamic_events, load_match_meta

OUT = REPO_ROOT / "outputs" / "attack20"
FIG = REPO_ROOT / "docs" / "figures" / "cb_two_axis.png"
X, Y = "back_cannot_follow_p90", "interceptions_p90"
JP_FONTS = ("Noto Sans CJK JP", "Noto Sans JP", "IPAexGothic", "IPAGothic", "TakaoGothic", "VL Gothic")


def table() -> pd.DataFrame:
    runs = pd.read_parquet(OUT / "defend_runs.parquet")
    defending = pd.read_parquet(OUT / "defending.parquet")
    cbs = pd.read_csv(OUT / "defend_by_centre_back.csv")[["cb_id", "cb"]]
    rows = []
    for m, g in defending[defending.cb_id.isin(cbs.cb_id)].groupby("match_id"):
        minutes = {p["id"]: (p.get("playing_time") or {}).get("total") or {} for p in load_match_meta(int(m))["players"]}
        ev = load_dynamic_events(int(m))
        icp = ev[(ev.event_type == "player_possession") & (ev.start_type == "pass_interception")].groupby("player_id").size()
        for cb in g.cb_id.unique():
            rows.append(dict(cb_id=cb, match_id=m, minutes=minutes.get(cb, {}).get("minutes_played", 0.0), interceptions=int(icp.get(cb, 0))))
    per = pd.DataFrame(rows).groupby("cb_id").agg(matches=("match_id", "nunique"), minutes=("minutes", "sum"), interceptions=("interceptions", "sum"))
    taken = runs[(runs.back == 1) & (runs.cb_must_turn == 1)].groupby("cb_id").size().rename("back_cannot_follow")
    t = cbs.merge(per, on="cb_id").merge(taken, on="cb_id", how="left").fillna({"back_cannot_follow": 0})
    t["back_cannot_follow"] = t.back_cannot_follow.astype(int)
    t[X] = t.back_cannot_follow / t.minutes * 90
    t[Y] = t.interceptions / t.minutes * 90
    return t.sort_values(X).reset_index(drop=True)


def japanese_font() -> str | None:
    have = {f.name for f in font_manager.fontManager.ttflist}
    return next((f for f in JP_FONTS if f in have), None)


def save(fig, path) -> None:
    """Write a skillcornerviz figure whose labels are Japanese (its Shentox font has no Japanese glyphs)."""
    jp = japanese_font()
    for txt in fig.findobj(matplotlib.text.Text):
        s = txt.get_text()
        if s.startswith(r"$\bf{") and s.endswith("}$"):  # the corner labels: mathtext cannot hold Japanese or a line break
            s = s[5:-2].replace(r"\ ", " ")
            txt.set_text(s)
            txt.set_fontweight("bold")
        if "Average" in s:
            s = "平均"
            txt.set_text(s)
        if jp and any(ord(c) > 0x2E7F for c in s):
            txt.set_fontfamily(jp)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"wrote {path} (japanese font: {jp})")



def main() -> None:
    t = table()
    t.to_csv(OUT / "cb_two_axis.csv", index=False)
    print(t.to_markdown(index=False, floatfmt=".2f"))
    # fewer is better on x: plot it negated so that the top right corner is the best one, and label the ticks unsigned
    fig, ax = scatter_plot.plot_scatter(
        t.assign(**{X: -t[X]}), x_metric=X, y_metric=Y, data_point_id="cb", data_point_label="cb",
        x_label="追えない体勢で背後を取られた回数（90分あたり、右ほど少ない）", y_label="インターセプトの回数（90分あたり）",
        custom_annotation=["背後を取られ\nインターセプトも少ない", "インターセプトは多いが\n背後を取られる",
                           "背後を取られず\nインターセプトも多い", "背後は取られないが\nインターセプトは少ない"],
        annotation_fontsize=7, primary_highlight_group=list(t.cb), figsize=(8, 4.6))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{abs(v):.1f}"))
    save(fig, FIG)


if __name__ == "__main__":
    main()
