# Evaluating Forwards and Centre-Backs Beyond Position Through Vision and Body Orientation

## Abstract

#### Introduction

Existing data rates a run in behind the last line by its result. It cannot say whether the centre-back (CB) saw the forward, or whether his body was set to follow. Body pose can. We read the CB's view and hips when the run starts and lay this over the existing results. This finds forwards whose movement is good even when the run fails, and shows how a CB stopped a run.

#### Methods

**Data.** SkillCorner Open Data, 20 A-League matches with tracking (10 fps) and Dynamic Events. Two have body pose, 29 joints at 25 fps.

**Two directions from 29 joints.** Head direction is the line between the ears turned by 90°. Hip direction uses the hip joints likewise. Readings with a joint error above 15 cm, or head and shoulders more than 100° apart, are dropped.

**Run in behind.** In the opponent's half, the forward moves towards goal at 12.6 km/h or more, stays within 6 m of the offside line and gets within 2 m of it. The run lasts at least 0.6 s and gains at least 3 m. The opposing CB is the nearest one within 10 m. Runs come from tracking, so those SkillCorner does not record are included. A run is *dangerous* when SkillCorner records it with xThreat of 2% or more.

**Two verdicts at the start of the run.**

- *Back taken.* The forward is outside the CB's field of view, 60° to each side of his head direction.
- *Unable to follow.* The CB's hips and the forward's running direction differ by more than 90°.

**How the CB stopped it.** He took the pass meant for the forward, or won the ball after the forward received it.

- *Speed.* The forward gained 0.5 m or more on him in 1.5 s. He ran at 20 km/h or more and took the pass.
- *Alongside.* The forward never got ahead. He took the pass.
- *Position.* The forward got ahead. He stood in the passing lane.
- *Duel.* He won the ball from the forward.

**From 2 to 20 matches.** A model estimates both directions from tracking alone, with pose in the two matches as labels.

- *No future frames.* The future would measure a reaction, not what the CB could see.
- *LightGBM.* Features of the player, the ball and the three nearest team-mates and opponents over the last 2 s. It predicts the angle relative to the movement direction.
- *Sequence network.* The last 1 s of the player, 10 team-mates, 11 opponents and the ball. Attention pools the players at each frame and a transformer reads the frames. It outputs a distribution over 36 directions. Three seeds and LightGBM are averaged.
- *Validation.* Trained on one and a half matches, tested on the held-out half. The baseline assumes the CB looks at the ball. The final model is trained on both matches and applied to all 20.

#### Results

**Validation on the held-out half.** Estimated verdicts agreed with measured ones in 34 of 37 runs for the view and 33 of 35 for the hips. Over 6,243 frames the estimated view matched the measured one in 91%, against 86% for the baseline. In the 138 frames where the CB really looked at the forward, the estimate said so in 85% and the baseline in 48%. Across 13 forwards, the share of eligible frames out of view ranked as with measured pose (Spearman 0.96, baseline 0.86). Retraining moves these counts by one or two.

**Forwards.** The 17 centre-forwards made 643 runs in behind. SkillCorner records 150. In 332 the forward got on the CB's back. In 64 the CB was unable to follow. Fig. 1 shows examples.

<figure>
  <img alt="Fig. 1" src="docs/figures/fig1_run_in_behind_en.gif" />
  <figcaption>Fig. 1 - Runs that look the same in existing data and differ in body pose (left tracking, right pose). (a) Two dangerous runs by L. Jovanovic, no pass played. In scene 1 he starts in the CB's view, in scene 2 on his back. (b) Two dangerous runs stopped by the CB. H. Bility in a duel, K. Shaw alongside.</figcaption>
</figure>

Fig. 2a gives four types.

- *Many recorded runs, out of view.* K. Barbarouses, N. Botić, M. Caputo.
- *Few recorded runs, but out of view.* B. Fornaroli (62%), K. Rahmani (75%). Event counts miss them.
- *Many runs, but in view.* N. Vergos, A. Kuen, H. Ishige.
- *Few runs, in view.* G. May, J. Brimmer, Z. Machach.

**Centre-backs.** The 29 CBs faced 1,244 runs. Of the dangerous ones, 134 started on the CB's back and 87 in his view. The CB stopped 17 and 10 of these. With the forward in view, 9 of the 10 stops were duels. With his back taken, he stopped the run alongside (6), by speed (4), in a duel (4) or by position (3).

Fig. 2b adds interceptions.

- *Back not taken, many interceptions.* K. Boli, A. Šušnjar, B. Hamill. The first two never had their back taken while unable to follow.
- *Many interceptions, but back taken.* H. Bility, D. Leonard, P. Kikianis.
- *Back not taken, few interceptions.* D. Hall, I. Hughes, S. Souprayen.
- *Back taken, few interceptions.* B. Kaltak, N. Pijnaker, A. Lebib.

<figure>
  <img alt="Fig. 2" src="docs/figures/fig2_two_axis_en.png" />
  <figcaption>Fig. 2 - Players on two axes across all 20 matches, drawn with skillcornerviz. (a) 17 centre-forwards. (b) 29 centre-backs.</figcaption>
</figure>

#### Conclusion

1. **Forwards.** Rated on whether he got on the CB's back, also when no pass comes.
2. **Centre-backs.** Rated on the state he defended from and how he stopped the run.
3. **Directions from tracking.** A model trained on two pose matches carries the evaluation to all 20.
4. **Handling pose.** 29 joints become two verdicts that combine directly with existing events.

Estimated directions miss short glances.

#### How to run

```bash
git clone https://github.com/knsg16/analytics-cup2.0-fw-cb-vision-orientation.git && cd analytics-cup2.0-fw-cb-vision-orientation
pip install -e ".[dev,nn]"
bash scripts/reproduce.sh
```
