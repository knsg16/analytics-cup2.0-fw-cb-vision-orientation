"""Centre-forwards on two axes, drawn with SkillCorner's skillcornerviz scatter plot.

    python scripts/make_fw_two_axis.py     # after python -m cbattack --estimated -> docs/figures/fw_two_axis.png

x: runs in behind recorded by SkillCorner (off_ball_run events, subtype behind) per 10 minutes of attack
y: runs in behind that started on the centre-back's back (outside his 120 deg view) per 10 minutes of attack

Attack time and matches are those of the run-in-behind profile (profile_by_centre_forward.csv).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import pandas as pd
from skillcornerviz.standard_plots import scatter_plot

from cbpose.data import REPO_ROOT, load_dynamic_events
from make_cb_two_axis import save

OUT = REPO_ROOT / "outputs" / "attack20"
FIG = REPO_ROOT / "docs" / "figures" / "fw_two_axis.png"
X, Y = "skillcorner_runs_per10", "out_of_view_per10"


def table() -> pd.DataFrame:
    p = pd.read_csv(OUT / "profile_by_centre_forward.csv")[["fw_id", "fw", "matches", "attack_min", "runs", "out_of_view", Y]]
    played = pd.read_parquet(OUT / "frames.parquet", columns=["match_id", "fw_id"]).drop_duplicates()
    played = played[played.fw_id.isin(p.fw_id)]
    n = {}
    for m, g in played.groupby("match_id"):
        ev = load_dynamic_events(int(m))
        behind = ev[(ev.event_type == "off_ball_run") & (ev.event_subtype == "behind")].groupby("player_id").size()
        for fw in g.fw_id:
            n[fw] = n.get(fw, 0) + int(behind.get(fw, 0))
    p["skillcorner_runs"] = p.fw_id.map(n).fillna(0).astype(int)
    p[X] = p.skillcorner_runs / p.attack_min * 10
    return p


def main() -> None:
    t = table()
    t.to_csv(OUT / "fw_two_axis.csv", index=False)
    print(t.to_markdown(index=False, floatfmt=".2f"))
    fig, _ = scatter_plot.plot_scatter(
        t, x_metric=X, y_metric=Y, data_point_id="fw", data_point_label="fw",
        x_label="SkillCornerが裏へのランと判定した回数（攻撃時間10分あたり）", y_label="CBの背後を取った飛び出しの回数（攻撃時間10分あたり）",
        custom_annotation=["どちらも少ない", "SkillCorner判定のランは少ないが\n背後を取っている", "SkillCorner判定のランも多く\n背後も取っている", "SkillCorner判定のランは多いが\n背後は取っていない"],
        annotation_fontsize=7, primary_highlight_group=list(t.fw), figsize=(8, 4.6))
    save(fig, FIG)


if __name__ == "__main__":
    main()
