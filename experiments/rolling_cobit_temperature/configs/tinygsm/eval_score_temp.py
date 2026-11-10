"""GSM8K sweeps of the score temperature (rolling/sampler.py, ``score_temp``) on the 250k TinyGSM checkpoint.

    ST_SWEEP=A torchrun --standalone --nproc_per_node=4 scripts/eval_gsm8k.py \\
        --config configs/tinygsm/eval_score_temp.py --tag st_A        # ST_SWEEP: baseline | A | B | C (below)

Every point: the trained checkpoint (EMA weights, its own learned ramp), all 1319 GSM8K test problems, one answer per
problem, seed 42 with per-sample noise (same initial noise per problem for every point), EOS stop, carried
self-conditioning, the S-FLM sandbox.  Readout and self-conditioning use the unsharpened prediction (the paper's).

* ``baseline``  tau = 1 at S in {2, 4, 8}, eta in {0, 1}     (eta = 1 at S = 2/4/8 is the training config's default)
* ``A``         S = 4, eta in {0, 1}, tau in {1, 0.7, 0.5, 0.3}  -- coarse; refine around the best tau afterwards
* ``B``         eta = 1, S in {2, 8, 16}, tau in {1, TAU_B}     -- set TAU_B from A (env, comma list)
* ``C``         S = 4, eta in {0.5, 2}, tau in {1, TAU_C}       -- eta = 0 / 1 are in A; set TAU_C from A
Estimated wall time on one 4 x GH200 node (TINYGSM.md, sampling ~18 ms per denoiser call per micro-batch, ~88
micro-batches per GPU): S = 2 ~12 min, S = 4 ~20 min, S = 8 ~35 min, S = 16 ~70 min per point.
"""
import os

from configs.tinygsm.rolling_w24 import EXPERIMENT, get_config as _train_config


def _taus(env, default):
    v = os.environ.get(env, "")
    return [float(x) for x in v.split(",")] if v else default


SWEEPS = {
    "baseline": [{"solver": "sde_euler", "substeps": [2, 4, 8], "etas": [1.0], "score_temps": [1.0]},
                 {"solver": "ode_euler", "substeps": [2, 4, 8], "etas": [0.0], "score_temps": [1.0]}],
    "A": [{"solver": "sde_euler", "substeps": [4], "etas": [1.0], "score_temps": [1.0, 0.7, 0.5, 0.3]},
          {"solver": "ode_euler", "substeps": [4], "etas": [0.0], "score_temps": [1.0, 0.7, 0.5, 0.3]}],
    "B": [{"solver": "sde_euler", "substeps": [2, 8, 16], "etas": [1.0], "score_temps": [1.0] + _taus("TAU_B", [])}],
    "C": [{"solver": "sde_euler", "substeps": [4], "etas": [0.5, 2.0], "score_temps": [1.0] + _taus("TAU_C", [])}],
}


def get_config():
    cfg = _train_config()
    e = cfg.evaluation
    e.checkpoint_path = f"runs/{EXPERIMENT}/checkpoints/step=000250000.pt"
    e.sweep = os.environ.get("ST_SWEEP", "baseline")
    e.specs = SWEEPS[e.sweep]
    return cfg
