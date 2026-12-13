"""LM1B CoBit-S: covariance-shaped churn ("Can one JVP improve CoBit sampling?", Dec 2026).

Wraps dgc_sweep.py (released checkpoint, shipped entropy-rate table, Table 1 sampler settings, carry), so a base
cell here repeats dgc_sweep/cobit/<seed>_c<cells> and, with the same seed, every arm shares its initial noise and churn
draws (paired). The correction lives in DDIMSampler (cfg.evaluation.jvp_churn, diffusion/continuous/samplers.py):
step i draws step i+1's churn noise xi and adds alpha * b/(2 sqrt h) * C xi, C xi = sigma_hat^2 J_D xi (one JVP) for
kind=jvp, p(1-p) xi for the kind=diag control.

Env vars:
  JC_KIND    base | jvp | diag        JC_ALPHA  strength (default 0.5)
  JC_SIGMA_LO, JC_SIGMA_HI           apply only at grid sigmas in this band (default everywhere)
  JC_RATIO_MAX                       skip steps whose overshoot factor b/(4h) exceeds this (default none)
  CELLS      "nfe:gamma/..."     EVAL_SEED  seed (default 42)     DGC_NUM_SAMPLES  smoke only
"""
import os

from ml_collections import config_dict


def get_config():
    os.environ["SCHEDULE"] = "cobit"
    from configs.lm1b.continuous.eval.dgc_sweep import get_config as get_base
    cfg = get_base()
    ev = cfg.evaluation
    kind = os.environ.get("JC_KIND", "base").strip().lower()
    label = "base"
    if kind != "base":
        alpha = float(os.environ.get("JC_ALPHA", 0.5))
        lo = float(os.environ.get("JC_SIGMA_LO", 0.0))
        hi = float(os.environ.get("JC_SIGMA_HI", 1e9))
        rmax = float(os.environ.get("JC_RATIO_MAX", 1e9))
        ev.jvp_churn = config_dict.ConfigDict(dict(kind=kind, alpha=alpha, sigma_lo=lo, sigma_hi=hi, ratio_max=rmax))
        label = f"{kind}_a{alpha:g}"
        if lo > 0.0 or hi < 1e9:
            label += f"_s{lo:g}-{hi:g}"
        if rmax < 1e9:
            label += f"_r{rmax:g}"
    leaf = os.path.basename(ev.out_dir)                     # seed<s>_c<cells>[_smoke]
    ev.out_dir = f"runs/{cfg.experiment}/jvp_churn/{label}/{leaf}"
    ev.samples_dir = f"{ev.out_dir}/samples"
    ev.results_csv = f"{ev.out_dir}/results.csv"
    ev.shared_text_cache_dir = f"{ev.out_dir}/shared_text_cache"
    ev.external_ppl.shared_cache_dir = ev.shared_text_cache_dir
    return cfg
