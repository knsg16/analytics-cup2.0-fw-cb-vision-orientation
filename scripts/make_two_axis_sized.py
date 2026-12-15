"""Two-axis scatter plots whose points carry playing time (size) and, for forwards, coming short (colour).

    python scripts/make_two_axis_sized.py            # after python -m cbattack --estimated and python -m cbattack.defend
        -> docs/figures/fw_view_two_axis.png, docs/figures/cb_two_axis_sized.png
    python scripts/make_two_axis_sized.py --lang en  # English labels -> the same names with _en

Centre-forwards
    x: share of his runs in behind that started outside the centre-back's 120 deg view, among the runs whose nearest
       centre-back was within 10 m and had a known head direction (the opposing CB of README.md)
    y: runs in behind recorded by SkillCorner (off_ball_run, subtype behind) per 10 minutes of attack
    size: minutes played in those matches, colour: coming short runs per 10 minutes of attack
Centre-backs
    the axes of make_cb_two_axis.py, size: minutes played
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from skillcornerviz.standard_plots import scatter_plot

import make_cb_two_axis
import make_fw_drop_axis
import make_fw_two_axis
from cbpose.data import REPO_ROOT, load_match_meta
from make_cb_two_axis import save

OUT = REPO_ROOT / "outputs" / "attack20"
FIG = REPO_ROOT / "docs" / "figures"
TEXT = "#001400"
AREA_PER_MINUTE = 0.5  # scatter area (pt^2) per minute played
BLUES = LinearSegmentedColormap.from_list("light_to_navy", ["#DCE8F5", "#9FB3D1", "#0B2A66"])

LANG = ["ja"]  # "en" writes *_en.png with English labels
EN = {
    "平均": "Average",
    "分": " min",
    "点の大きさ：出場時間": "Point size: minutes played",
    "点の色：降りてきて受けるラン\n（攻撃時間10分あたり）": "Point colour: coming-short runs\n(per 10 min of attack)",
    "背後へのランのうちCBの視野外から始まった割合": "Share of his runs in behind that started outside the CB's view",
    "SkillCornerが背後へのランと判定した回数（攻撃時間10分あたり）": "Runs in behind recorded by SkillCorner (per 10 min of attack)",
    "背後をとる回数は少なく\nCBの視野からも外れない": "Few runs in behind,\nstays in the CB's view",
    "背後をとる回数は多いが\nCBの視野からは外れない": "Many runs in behind,\nbut stays in the CB's view",
    "背後をとる回数は多く\nCBの視野からも外れる": "Many runs in behind,\nand out of the CB's view",
    "背後をとる回数は少ないが\nCBの視野からは外れる": "Few runs in behind,\nbut out of the CB's view",
    "追えない体勢で背後を取られた回数（90分あたり、右ほど少ない）": "Back taken while unable to follow (per 90 min, fewer to the right)",
    "インターセプトの回数（90分あたり）": "Interceptions (per 90 min)",
    "背後を取られ\nインターセプトも少ない": "Back taken,\nfew interceptions",
    "インターセプトは多いが\n背後を取られる": "Many interceptions,\nbut back taken",
    "背後を取られず\nインターセプトも多い": "Back not taken,\nmany interceptions",
    "背後は取られないが\nインターセプトは少ない": "Back not taken,\nbut few interceptions",
}


def tr(text: str) -> str:
    return EN[text] if LANG[0] == "en" else text


def out_path(name: str):
    return FIG / (name.replace(".png", "_en.png") if LANG[0] == "en" else name)


def write(fig, path) -> None:
    """Save the figure. English labels need no font swap, only the corner labels taken out of mathtext."""
    if LANG[0] == "ja":
        return save(fig, path)
    for txt in fig.findobj(matplotlib.text.Text):
        t = txt.get_text()
        if t.startswith(r"$\bf{") and t.endswith("}$"):
            txt.set_text(t[5:-2].replace(r"\ ", " "))
            txt.set_fontweight("bold")
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"wrote {path}")


def fw_table() -> pd.DataFrame:
    t = make_fw_two_axis.table().merge(make_fw_drop_axis.table()[["fw_id", "coming_short", "coming_short_per10"]], on="fw_id")
    played = pd.read_parquet(OUT / "frames.parquet", columns=["match_id", "fw_id"]).drop_duplicates()
    played = played[played.fw_id.isin(t.fw_id)]
    minutes: dict[int, float] = {}
    for m, g in played.groupby("match_id"):
        per = {p["id"]: ((p.get("playing_time") or {}).get("total") or {}).get("minutes_played", 0.0) for p in load_match_meta(int(m))["players"]}
        for fw in g.fw_id:
            minutes[fw] = minutes.get(fw, 0.0) + (per.get(fw) or 0.0)
    t["minutes"] = t.fw_id.map(minutes)
    # the share counts only runs with an opposing CB (nearest, within 10 m) whose head direction is known: a run with
    # no CB that close, or with no direction, says nothing about his view and stays out of the numerator and denominator
    r = pd.read_parquet(OUT / "runs.parquet", columns=["fw_id", "near", "out_view"])
    r = r[r.near & r.out_view.notna()].groupby("fw_id").out_view
    t["runs_near_known"] = t.fw_id.map(r.size()).fillna(0).astype(int)
    t["out_of_view_near"] = t.fw_id.map(r.apply(lambda v: int((v == 1).sum()))).fillna(0).astype(int)
    t["out_of_view_share"] = t.out_of_view_near / t.runs_near_known * 100
    return t


def restyle(fig, ax, t: pd.DataFrame, legend_minutes: list[int], colour: str | None = None, colour_title: str = "") -> None:
    """Size the points by minutes played (and colour them), and draw the legends to the right of the plot."""
    base, points = ax.collections[0], ax.collections[1]
    base.remove()
    points.set_sizes(t.minutes.to_numpy() * AREA_PER_MINUTE)
    points.set_clip_on(False)
    if colour:
        norm = Normalize(0, t[colour].max())
        points.set_facecolors(BLUES(norm(t[colour].to_numpy())))
    if ax.get_legend():
        ax.get_legend().remove()
    for lg in list(fig.legends):
        lg.remove()

    kw = dict(frameon=False, fontsize=7, labelcolor=TEXT, loc="upper left", borderaxespad=0)
    avg = ax.legend([Line2D([], [], color=TEXT, alpha=0.6, lw=1, ls="--")], [tr("平均")], bbox_to_anchor=(1.02, 0.94), **kw)
    ax.add_artist(avg)
    handles = [Line2D([], [], ls="", marker="o", mfc="white", mec="black", mew=0.5, ms=(m * AREA_PER_MINUTE) ** 0.5) for m in legend_minutes]
    sizes = ax.legend(handles, [f"{m}{tr('分')}" for m in legend_minutes], bbox_to_anchor=(1.02, 0.82), labelspacing=2.0, handletextpad=1.6,
                      borderpad=0.6, title=(f"{tr('点の大きさ：出場時間')}\n({t.minutes.min():.0f}-{t.minutes.max():.0f} min)" if LANG[0] == "en"
                             else f"点の大きさ：出場時間\n（{t.minutes.min():.0f}〜{t.minutes.max():.0f}分）"), title_fontsize=7, **kw)
    sizes.get_title().set_color(TEXT)
    sizes._legend_box.sep = 14
    if colour:
        ax.add_artist(sizes)
        cax = ax.inset_axes([1.03, 0.12, 0.16, 0.022])
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=BLUES), cax=cax, orientation="horizontal")
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=6, colors=TEXT, length=3)
        cax.set_title(colour_title, fontsize=7, color=TEXT, loc="left", pad=8)


def forwards() -> None:
    t = fw_table()
    t.to_csv(OUT / "fw_view_two_axis.csv", index=False)
    print(t.to_markdown(index=False, floatfmt=".2f"))
    x, y = "out_of_view_share", "skillcorner_runs_per10"
    fig, ax = scatter_plot.plot_scatter(
        t, x_metric=x, y_metric=y, data_point_id="fw", data_point_label="fw",
        x_label=tr("背後へのランのうちCBの視野外から始まった割合"), y_label=tr("SkillCornerが背後へのランと判定した回数（攻撃時間10分あたり）"),
        custom_annotation=[tr("背後をとる回数は少なく\nCBの視野からも外れない"), tr("背後をとる回数は多いが\nCBの視野からは外れない"), tr("背後をとる回数は多く\nCBの視野からも外れる"), tr("背後をとる回数は少ないが\nCBの視野からは外れる")],
        annotation_fontsize=7, primary_highlight_group=list(t.fw), figsize=(8, 4.6))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    restyle(fig, ax, t, [100, 200, 400, 600], colour="coming_short_per10", colour_title=tr("点の色：降りてきて受けるラン\n（攻撃時間10分あたり）"))
    write(fig, out_path("fw_view_two_axis.png"))


def centre_backs() -> None:
    t = make_cb_two_axis.table()
    x, y = make_cb_two_axis.X, make_cb_two_axis.Y
    fig, ax = scatter_plot.plot_scatter(
        t.assign(**{x: -t[x]}), x_metric=x, y_metric=y, data_point_id="cb", data_point_label="cb",
        x_label=tr("追えない体勢で背後を取られた回数（90分あたり、右ほど少ない）"), y_label=tr("インターセプトの回数（90分あたり）"),
        custom_annotation=[tr("背後を取られ\nインターセプトも少ない"), tr("インターセプトは多いが\n背後を取られる"), tr("背後を取られず\nインターセプトも多い"), tr("背後は取られないが\nインターセプトは少ない")],
        annotation_fontsize=7, primary_highlight_group=list(t.cb), figsize=(8, 4.6))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{abs(v):.1f}"))
    restyle(fig, ax, t, [100, 200, 300, 500])
    write(fig, out_path("cb_two_axis_sized.png"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", choices=["ja", "en"], default="ja", help="label language (en -> *_en.png)")
    LANG[0] = ap.parse_args().lang
    forwards()
    centre_backs()
