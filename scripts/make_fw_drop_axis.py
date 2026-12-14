"""Centre-forwards on two axes: coming short against taking the centre-back's back (skillcornerviz scatter plot).

    python scripts/make_fw_drop_axis.py     # after python -m cbattack --estimated -> docs/figures/fw_drop_two_axis.png

x: runs towards the ball carrier recorded by SkillCorner (off_ball_run events, subtype coming_short) per 10 minutes of attack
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
FIG = REPO_ROOT / "docs" / "figures" / "fw_drop_two_axis.png"
X, Y = "coming_short_per10", "out_of_view_per10"


def table() -> pd.DataFrame:
    p = pd.read_csv(OUT / "profile_by_centre_forward.csv")[["fw_id", "fw", "matches", "attack_min", "runs", "out_of_view", Y]]
    played = pd.read_parquet(OUT / "frames.parquet", columns=["match_id", "fw_id"]).drop_duplicates()
    played = played[played.fw_id.isin(p.fw_id)]
    n = {}
    for m, g in played.groupby("match_id"):
        ev = load_dynamic_events(int(m))
        short = ev[(ev.event_type == "off_ball_run") & (ev.event_subtype == "coming_short")].groupby("player_id").size()
        for fw in g.fw_id:
            n[fw] = n.get(fw, 0) + int(short.get(fw, 0))
    p["coming_short"] = p.fw_id.map(n).fillna(0).astype(int)
    p[X] = p.coming_short / p.attack_min * 10
    return p


def main() -> None:
    t = table()
    t.to_csv(OUT / "fw_drop_two_axis.csv", index=False)
    print(t.to_markdown(index=False, floatfmt=".2f"))
    fig, _ = scatter_plot.plot_scatter(
        t, x_metric=X, y_metric=Y, data_point_id="fw", data_point_label="fw",
        x_label="降りてくるランの回数（SkillCornerの coming short、攻撃時間10分あたり）", y_label="CBの背後を取った飛び出しの回数（攻撃時間10分あたり）",
        custom_annotation=["どちらも少ない", "降りてこず\n背後を取る", "降りてきて\n背後も取る", "降りてくるが\n背後は取らない"],
        annotation_fontsize=7, primary_highlight_group=list(t.fw), figsize=(8, 4.6))
    save(fig, FIG)


if __name__ == "__main__":
    main()
