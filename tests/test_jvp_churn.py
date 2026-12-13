"""Covariance-shaped churn in DDIMSampler (cfg.evaluation.jvp_churn, Dec 2026).

* no block / alpha = 0 is the current sampler bit for bit;
* a vanishing alpha reproduces the baseline, so step i+1's churn draw really is the one made at step i (global RNG
  stream and per-step churn_noise_seed generators);
* the state the denoiser sees at step i+1 differs from the baseline by exactly alpha * b/(2 sqrt h) * C xi, with
  C xi = sigma_hat^2 J_D xi (checked against central differences) or p(1-p) xi for the diag control;
* unsupported settings are refused.
"""
import math

import pytest
import torch
from ml_collections import config_dict

import diffusion.continuous.samplers as smp
from diffusion.continuous.processes import ContinuousForwardProcess
from diffusion.continuous.samplers import DDIMSampler
from evaluation.tasks._task_common import configure_stochastic
from tests._sampler_harness import TinyBinaryDenoiser, make_conditioning, make_cpu_cfg

B, S, NP, STEPS, GAMMA = 2, 16, 4, 10, 0.2


def _sampler(jc=None):
    cfg = make_cpu_cfg(num_steps=STEPS)
    configure_stochastic(cfg, mode="stochastic", gamma=GAMMA, num_steps=STEPS)
    cfg.evaluation.stochastic.window_mode = "full"          # no entropy table in the CPU harness
    if jc is not None:
        cfg.evaluation.jvp_churn = config_dict.ConfigDict(jc)
    return DDIMSampler(TinyBinaryDenoiser(S, seed=1), ContinuousForwardProcess(cfg), cfg)


def _run(sampler, seed_kw=None):
    pf, pm = make_conditioning(B, S, NP, seed=7)
    states, steps, orig = [], [], sampler._integrate_step

    def spy(x_state, h, d_cur, **k):
        states.append(x_state.clone())
        return orig(x_state, h, d_cur, **k)

    sampler._integrate_step = spy
    torch.manual_seed(0)
    x, p = sampler.sample(num_samples=B, seq_len=S, conditioning_prefix_full=pf, cond_prefix_mask=pm,
                          num_steps=STEPS, schedule="karras", sc_refresh_mode="carry", ati_eta=0.0,
                          return_probs=True, progress=False,
                          step_callback=lambda **kw: steps.append({k: v for k, v in kw.items()}),
                          **(seed_kw or {}))
    return states, steps, x, p, pm


def test_alpha_zero_is_the_baseline_bit_for_bit():
    assert _sampler().sigmas.resolve_stochastic_cfg().enabled
    _, _, x0, p0, _ = _run(_sampler())
    _, _, x1, p1, _ = _run(_sampler(dict(kind="jvp", alpha=0.0)))
    assert torch.equal(x0, x1) and torch.equal(p0, p1)


@pytest.mark.parametrize("seed_kw", [None, {"churn_noise_seed": 123}])
@pytest.mark.parametrize("kind", ["jvp", "diag"])
def test_vanishing_alpha_reuses_the_next_churn_draw(kind, seed_kw):
    _, b_steps, x0, p0, _ = _run(_sampler(), seed_kw)
    s = _sampler(dict(kind=kind, alpha=1e-9))
    _, j_steps, x1, p1, _ = _run(s, seed_kw)
    assert s.jvp_churn_stats["applied"] == STEPS - 2        # every interval with a next interval: 9 intervals, 8 lookaheads
    assert torch.allclose(x0, x1, atol=1e-6) and torch.allclose(p0, p1, atol=1e-6)
    for a, b in zip(b_steps, j_steps):
        if a["eps"] is not None:
            assert torch.allclose(a["eps"], b["eps"], atol=0, rtol=0)


@pytest.mark.parametrize("kind", ["jvp", "diag"])
def test_correction_is_alpha_b_over_2sqrth_times_C_xi(kind, monkeypatch):
    alpha = 0.7
    seen = []
    orig = smp._jvp_denoise

    def rec(gdn, x, sig, tangent, **kw):
        D, JD = orig(gdn, x, sig, tangent, **kw)
        d = 1e-3
        fd = (gdn.denoise(x + d * tangent, sig, **kw).D - gdn.denoise(x - d * tangent, sig, **kw).D) / (2 * d)
        seen.append((JD, fd))
        return D, JD

    monkeypatch.setattr(smp, "_jvp_denoise", rec)
    b_states, b_steps, *_ = _run(_sampler())
    j_states, j_steps, _, _, pm = _run(_sampler(dict(kind=kind, alpha=alpha)))
    free = ~pm
    # step 0 is untouched; step 1's churned state carries the correction built at step 0
    assert torch.equal(b_states[0], j_states[0])
    s0, s1 = j_steps[0], j_steps[1]
    sig_hat0, sig1, sig_hat1 = float(s0["sigma"]), float(s0["sigma_next"]), float(s1["sigma"])
    s_noise = float(_sampler().sigmas.resolve_stochastic_cfg().s_noise)
    sqrt_h = s_noise * math.sqrt(sig_hat1 ** 2 - sig1 ** 2)
    b = (1.0 - sig1 / sig_hat0) ** 2
    xi = s1["eps"] / s_noise
    if kind == "jvp":
        JD, fd = seen[0]
        assert torch.allclose(JD, fd, atol=1e-4, rtol=1e-3)
        cxi = sig_hat0 ** 2 * JD
        assert (JD[free].abs() > 0).any()
    else:
        p = s0["D"]
        cxi = p * (1 - p) * xi
    want = alpha * b / (2 * sqrt_h) * cxi
    got = j_states[1] - b_states[1]
    assert torch.allclose(got[free], want[free], atol=1e-5, rtol=1e-4)
    assert torch.all(got[pm] == 0)


def test_needs_churn():
    s = _sampler(dict(kind="jvp", alpha=0.5))
    configure_stochastic(s.cfg, mode="deterministic", gamma=0.0, num_steps=STEPS)
    with pytest.raises(ValueError, match="churn"):
        _run(s)


def test_unknown_kind_is_rejected():
    with pytest.raises(ValueError, match="kind"):
        _run(_sampler(dict(kind="lanczos", alpha=0.5)))


def test_ratio_and_sigma_window_skip_steps():
    s = _sampler(dict(kind="diag", alpha=0.5, ratio_max=0.0))
    _run(s)
    assert s.jvp_churn_stats["applied"] == 0 and s.jvp_churn_stats["skipped"] == STEPS - 2
    s = _sampler(dict(kind="diag", alpha=0.5, sigma_lo=1e6))
    _run(s)
    assert s.jvp_churn_stats["applied"] == 0
