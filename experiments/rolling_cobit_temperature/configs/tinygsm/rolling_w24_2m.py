"""TinyGSM -> GSM8K, rolling W=24, 12 x 768: the rolling_w24 run, configured for 2M steps (Georgios, 12 Oct 2026).

Identical to configs/tinygsm/rolling_w24.py in every respect except the step budget: same model, data, ramp
controller and optimiser.  The LR is constant after the 2.5k warm-up (WarmupCosine with min_lr = lr), so the schedule
does not depend on total_steps: continuing the 250k run from its last.pt under this config is the same as having
configured 2M steps from the start.  Plan: evaluate on GSM8K at 250k, 500k, 750k and 1M, then decide whether to
continue; stop earlier on a genuine plateau.

The run directory was renamed from ``..._250k`` to ``..._2m``; ``runs/tinygsm/rolling_w24_p3_adaptive_12x768_b512_250k``
is kept as a symlink to it, so rolling_w24.py and eval_score_temp.py still resolve.

    CONFIG=configs/tinygsm/rolling_w24_2m.py sbatch --account=<project> scripts/slurm/isambard_train_tinygsm.sh
"""
from configs.tinygsm.rolling_w24 import get_config as _w24_config

TOTAL = 2_000_000
EXPERIMENT = "tinygsm/rolling_w24_p3_adaptive_12x768_b512_2m"


def get_config():
    cfg = _w24_config()
    cfg.experiment = EXPERIMENT
    cfg.optim.total_steps = TOTAL
    cfg.evaluation.checkpoint_path = f"runs/{EXPERIMENT}/checkpoints/step=000250000.pt"
    cfg.evaluation.out_dir = f"runs/{EXPERIMENT}/evaluation_step000250000"
    return cfg
