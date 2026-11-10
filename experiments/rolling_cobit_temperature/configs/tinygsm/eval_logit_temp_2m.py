"""GSM8K at the milestones of the 2M-step TinyGSM run with DeepMind's logit temperature (rolling/sampler.py).

    EVAL_STEP=250000 torchrun --standalone --nproc_per_node=4 scripts/eval_gsm8k.py \\
        --config configs/tinygsm/eval_logit_temp_2m.py --tag lt
    # milestones agreed with Georgios (12 Oct 2026): EVAL_STEP in {250000, 500000, 750000, 1000000}

Temperature as in Deschenaux et al., "Simplex Diffusion Models" (arXiv:2609.35553, App. I.1, eq. 25): the denoiser's
token logits are divided by T, softmax over the valid vocabulary codes, at every step; the sharpened prediction
replaces the prediction in the update (readout included).  Their TinyGSM headline uses T = 0.1.

Every point: EMA weights, the checkpoint's own learned ramp, all 1319 problems, one answer per problem, seed 42 with
per-sample noise (identical initial noise per problem for every point), EOS stop, carried self-conditioning, the
S-FLM sandbox.  Sampler: the training probe's SDE (ancestral bridge, eta = 1) at S = 4 substeps.  Comparisons
between T values are paired (scripts/gsm8k_frontier.py).
"""
import os

from configs.tinygsm.rolling_w24_2m import EXPERIMENT, get_config as _train_config

STEP = int(os.environ.get("EVAL_STEP", 250_000))
LOGIT_TEMPS = [float(t) for t in os.environ.get("LOGIT_TEMPS", "1,0.5,0.3,0.1").split(",")]


def get_config():
    cfg = _train_config()
    e = cfg.evaluation
    e.checkpoint_path = f"runs/{EXPERIMENT}/checkpoints/step={STEP:09d}.pt"
    e.out_dir = f"runs/{EXPERIMENT}/evaluation_step{STEP:09d}"
    e.specs = [{"solver": "sde_euler", "substeps": [4], "etas": [1.0], "logit_temps": LOGIT_TEMPS}]
    return cfg
