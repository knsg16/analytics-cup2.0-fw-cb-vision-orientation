#!/bin/bash
# Reproduce everything in README.md, from a clean clone:
#
#     pip install -e ".[dev,nn]"
#     bash scripts/reproduce.sh
#
# The SkillCorner open data and the two body-pose archives download on first use.
# Steps (run all by default, or pick some: STEPS="profile figures" bash scripts/reproduce.sh):
#
#   pose      runs in behind in the two body-pose matches, measured head and hips -> outputs/attack/
#   orient    train the tracking-only head / hip estimator and apply it         -> outputs/orient/
#             (LightGBM + a small sequence network; a GPU is recommended)
#   validate  measured vs estimated verdicts on the held-out half match         -> outputs/attack/validation_*.csv
#   profile   the profile on all 20 matches with the estimated directions       -> outputs/attack20/
#   figures   the README figures (Fig. 1 GIFs, Fig. 2 scatter plots)            -> docs/figures/
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
STEPS=${STEPS:-"pose orient validate profile figures"}
NN="--past 10 --ref motion"   # the sequence network: one second of history, no look-ahead
export PYTHONUNBUFFERED=1

step() { [[ " ${STEPS} " == *" $1 "* ]]; }
run() { echo ">>> python -m $*"; ${PY} -m "$@"; }

if step pose; then
    run cbattack
fi

if step orient; then
    run orient.dataset
    for fold in A full; do   # A holds out the second half of match 1996435 (validation); full is the final model
        run orient.predict fit-gbm --fold "${fold}"
        for seed in 0 1 2; do
            run orient.seqnet --fold "${fold}" ${NN} --seed "${seed}"
        done
        run orient.seqnet --fold "${fold}" ${NN} --wdev 2 --seed 0
    done
    run orient.predict apply --fold A --matches 1996435
    run orient.predict apply --fold full
fi

if step validate; then
    run cbattack.validate
fi

if step profile; then
    run cbattack --estimated
    run cbattack.defend   # the same runs read from the centre-back -> outputs/attack20/defend_*.csv
fi

if step figures; then
    export PYTHONPATH=.
    echo ">>> README figures"
    ${PY} scripts/make_compare_gif.py --lang en      # Fig. 1 panels: compare_fw_en.gif, compare_cb_en.gif
    ${PY} scripts/make_two_axis_sized.py --lang en   # Fig. 2 panels: fw_view_two_axis_en.png, cb_two_axis_sized_en.png
    ${PY} scripts/make_readme_figures.py --lang en   # joined: fig1_run_in_behind_en.gif, fig2_two_axis_en.png
fi
