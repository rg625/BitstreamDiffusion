"""Event-aligned reverse SDE / probability-flow ODE samplers for the rolling model.

All samplers step on the descending grid ``schedule.aligned_grid(substeps)``
which contains every integer event exactly, so a token is finalised (hard
quantised and re-encoded into the clean KV cache) at the instant its variance
reaches zero and a token enters the window at the instant its variance drops
below ``sigma_max^2``.

Generalised reverse SDE with stochasticity ``eta`` (``eta = 0`` -> PF-ODE,
``eta = 1`` -> the standard reverse SDE).  Writing ``a = (1 + eta^2) / 2`` and
``D`` for the posterior mean ``E[z | x_t, context]``, the SDE for a coordinate
with variance ``q`` is ``dx = a (D - x)/q dq + eta sqrt(|dq|) dW`` (q decreasing).
For constant ``D`` it is linear and solves exactly over a step ``q_t -> q_s``::

    x_s = D + (q_s/q_t)^a (x_t - D) + sqrt( q_s (1 - (q_s/q_t)^(eta^2)) ) xi

(``eta = 0``: DDIM; ``eta = 1``: the Brownian-bridge transition).  We use this
exponential-integrator form for every step.  It is exact when ``D`` is constant
over the step and, crucially, returns exactly ``D`` when ``q_s = 0`` so token
finalisation is a pure denoise rather than a half-step (the variance-Euler
update ``x + dQ * score`` would leave ``(x_t + D)/2``).  ``*_midpoint``
variants evaluate ``D`` a second time at the time-midpoint predictor
(DPM-Solver-2 style; two NFEs).  Token finalisation, cache updates and the
carried self-conditioning tensor are updated only after a full step.

Finalisation is a per-bit argmax: the step onto ``q = 0`` returns ``D`` at the
token's last noise level ``sigma_last = ramp(1 / (W * substeps))`` and the bits are
then hard-quantised.  Any posterior mass left at ``sigma_last`` is therefore
rounded, not sampled (``tests/test_oracle.py`` quantifies this on exact posteriors).

Self-conditioning (``self_condition``, on by default)
------------------------------------------------------
``True`` (**carried**, :data:`SC_CARRIED`): every denoiser call of a step receives, for
each active token, the posterior mean of that token from the *previous* step's last
denoiser call (clipped to ``self_condition_clip``); a token entering the window gets
zeros.  This differs from training, where the self-conditioning input is a no-grad
posterior mean computed from the *same* noisy input (and supplied for half of the
sequences).  ``False`` (**off**, :data:`SC_OFF`): the model receives no state (its input
is the all-zero self-conditioning vector, exactly as for the training sequences that
were drawn without it).  ``"two_pass"`` (:data:`SC_TWO_PASS`): the training construction at
every denoiser call -- a pass without self-conditioning, then a pass given that pass's
clipped posterior mean from the *same* input -- at twice the model forwards per call.
``"refine"`` / ``"refine2"`` (:data:`SC_REFINE`): carried self-conditioning plus one (two) refinement
passes per call -- the first pass is given the carried, stale estimate, each further pass is given the
previous pass's clipped posterior mean, and the last pass's mean is used and carried on.

Churn
-----
Optional **EDM-style churn** (:class:`ChurnCfg`, off by default) reproduces
CoBit's stochastic sampler (EDM Algorithm 2) for the rolling schedule.  Before
the denoiser call, an active coordinate whose noise level lies in the window
``[sigma_min, sigma_max]`` is noised *up*::

    sigma_hat = sigma * (1 + gamma),   x += sqrt(sigma_hat^2 - sigma^2) * s_noise * eps

and the step is then taken from ``sigma_hat`` instead of ``sigma`` (``gamma`` is
capped at ``sqrt(2) - 1`` as in EDM).  The rolling time ``t`` and the cache
boundary are *not* moved, so the denoiser sees per-token noise levels the training
ramp never lays out jointly.  ``mode = "legacy"`` is the historical behaviour, in which
the token entering the window at ``sigma_max`` is queried at ``(1 + gamma) sigma_max``
(187.2 for ``gamma = 0.17``, above the training maximum 160).  ``mode = "bounded"``
clamps ``sigma_hat`` at ``cap`` (default: the schedule's ``sigma_max``) and injects
exactly ``sqrt(sigma_hat^2 - sigma^2)`` for the clamped value.  Clamping only removes
the out-of-range noise *levels*; it does not make the jointly perturbed window a
trained configuration (see :class:`QueryDiagnostics`).

* the active window already spans a *range* of noise levels at every step, so
  the window selects a sub-band of the active tokens rather than a set of steps
  -- this is the natural home for CoBit's entropy-CDF gating;
* coordinates that reach ``q = 0`` on this step are **never** churned.  Their
  step is the finalisation denoise, after which the bit is hard-quantised and
  frozen into the clean KV cache, so injecting noise there would corrupt a
  permanent decision.  (CoBit sidesteps this with ``terminal_sigma``; we
  finalise at exactly zero and so must exclude these coordinates explicitly.)

Optional **early commitment** (``commit_sigma > 0``, off by default) is the rolling
analogue of CoBit's terminal sigma.  When a token's noise level crosses
``commit_sigma`` its bits are decided by an argmax, ``c = sign(D)``, and from then on
its denoiser output is replaced by ``c``: the token follows the exact conditional
path (the bridge) to ``c``, so its state stays a properly noised version of the
decision -- neighbours see ``c + sigma * noise`` at its current label -- and it
finalises at exactly ``c``.  (Freezing the *state* at ``+-1`` instead would show
neighbours an observation that is nearly uninformative at a large sigma label.)
The noise level of the argmax then no longer equals ``ramp(1/(W*substeps))``, so
the ramp and this temperature-like knob can be varied independently.

Score temperature
-----------------
``score_temp = tau`` (1 = off, the default; the code path is then untouched) is the score temperature (ST) of
Yang et al., "Large Language Continuous Diffusion Models" (arXiv:2610.02665, eq. ST and Prop. "Guidance and
temperature commute"): the score is rescaled by ``1/tau`` at every noise level, which by Tweedie's formula is the
affine map of the mean prediction ``e^tau = z/alpha + (e - z/alpha)/tau``.  Our process is variance-exploding
(``alpha = 1``, ``x = z + sqrt(q) eps``, score ``(D - x)/q``), so for every active coordinate::

    D^tau = x + (D - x) / tau          <=>      (D^tau - x) / q = score / tau

with ``x`` the state the denoiser was evaluated at (after churn; ``x_m`` for the midpoint's second call).
``tau`` is a constant: no dependence on the diffusion time or noise level (unlike CoBit's ``score_temp_tau``,
whose multiplier ``(v + sigma^2)/(tau v + sigma^2)`` tends to 1 at high noise).  ``tau < 1`` sharpens; the
sharpened mean may leave [-1, 1], as the paper's leaves the unit ball.  As in the paper, ``D^tau`` replaces the
mean prediction inside the unchanged update (``eta = 0``: DDIM; ``eta = 1``: the ancestral bridge), while the
self-conditioning carry and the readout use the unsharpened prediction: a coordinate finalised on this step
(``q_s = 0``) is set to its unsharpened ``D`` and rounded (the paper reads tokens out as the argmax of the
conditional prediction), and committed decisions (``commit_sigma``) are untouched.
``score_temp_readout = "sharpened"`` rounds ``D^tau`` instead (not the paper's choice; an ablation).

``score_temp_form = "exponent"`` (PF-ODE only) integrates the score-tempered ODE itself instead: with the score divided
by ``tau`` the probability-flow ODE is ``dx/dsigma = (x - D) / (tau sigma)``, i.e. the untempered ODE in the variable
``sigma^(1/tau)``, whose exponential step for constant ``D`` is ``x_s = D + (sigma_s/sigma_t)^(1/tau) (x_t - D)``: the
DDIM step with the ratio raised to ``1/tau`` and the unsharpened ``D``.  It agrees with the default (``"sharpened"``:
``x_t + (1 - sigma_s/sigma_t)(D - x_t)/tau``) to first order in the step and differs on long steps, where the
default overshoots ``D`` once ``1 - sigma_s/sigma_t > tau``.  Its steps compose into steps of the same form with a
mean prediction that stays in [-1, 1], which is what a flow map distils (rolling/flowmap.py).

Logit temperature (DeepMind SDM)
--------------------------------
``logit_temp = T`` (1 = off, the default; the code path is then untouched) is the sampling temperature of
Deschenaux et al., "Simplex Diffusion Models" (arXiv:2609.35553, App. I.1, eq. 25): every sampler "scales the
logits zeta of the denoiser by a temperature T, i.e. uses softmax(zeta/T) instead of softmax(zeta)", and the
scaled prediction replaces the prediction inside the reverse transition, at every step (T -> 0: greedy).

On a bitstream the denoiser's distribution over a token's code c in {-1,+1}^D is the product of its per-bit
posteriors, logit_b = 2x_b/q + r_b (the full logit: analytic channel term plus learned residual), so the token
logits are ``zeta(c) = 1/2 sum_b logit_b c_b`` up to a constant.  With ``logit_temp_codebook`` [V, D] (the valid
vocabulary codes, e.g. ``ids_to_pm1(arange(V), D)``) the sharpened prediction is the mean code under
``softmax(zeta / T)`` over those V codes, exactly the paper's operation on our vocabulary.  Without a codebook it
is ``tanh(logit / 2T)`` per bit, which is the same operation over all 2^D codes (including invalid ones).  The
sharpened mean replaces ``D`` in the update, including the final readout (T -> 0 is greedy decoding); the
self-conditioning carry keeps the unsharpened mean.  Unlike ``score_temp`` it never leaves [-1, 1].

Prior tempering (Ambrogioni, local prior tempering)
---------------------------------------------------
``prior_power = alpha`` (1 = off, the default; the code path is then untouched) samples from the tempered prior
q(c) ~ p(c)^alpha instead of p(c).  Ambrogioni's notebook recovers local posterior weights r_c(x) from score probes,
divides out the Gaussian likelihood (log p_c = log r_c + |x - c|^2 / 2 sigma^2), raises the prior to alpha and
rebuilds the VE score from w_c ~ p_c^alpha exp(-|x - c|^2 / 2 sigma^2).  Our denoiser's per-bit logit is already
split into the channel (likelihood) term and the learned residual, logit_b = 2x_b/q + r_b, and on {-1,+1}^D the
likelihood is exp(x . c / q) up to a constant, so the recovered log prior is exactly 1/2 r . c and the recipe is
closed form: the tempered prediction is the mean code under softmax(1/2 (2x/q + alpha r) . c) over the valid codes
(``logit_temp_codebook``; all 2^D codes, i.e. per-bit ``tanh``, without one).  No probes or solves are needed;
the candidate set is the whole vocabulary (Ambrogioni's radius -> infinity limit, where his method is exact).  It
tempers the prior only, unlike ``logit_temp`` (which also sharpens the likelihood: posterior tempering).  It
composes with ``logit_temp``: softmax((2x/q + alpha r) . c / 2T).  The sharpened mean replaces ``D`` in the update,
including the final readout; the self-conditioning carry keeps the unsharpened mean.  The channel term is clipped
at ``prior_logit_clip`` exactly as in the untempered prediction.

Greedy rounding (Ambrogioni, after Clock Diffusion's greedy sampler)
--------------------------------------------------------------------
``greedy = True`` rounds the denoiser's prediction to the nearest bitstream, ``D -> sign(D)``, at every step, and
leaves the update unchanged: the sampler commits to the most likely bits under the current conditioning while later
steps can still revise them.  It is the ``logit_temp -> 0`` limit over all 2^D codes.  The self-conditioning carry
keeps the unrounded mean.  It composes with ``score_temp`` (applied to the rounded prediction) but not with the
logit temperature or prior tempering.

Randomness
----------
``seed`` alone gives the historical single-generator stream (``legacy_chunk_v0`` when
driven by ``scripts/evaluate.py``).  ``noise=`` (:class:`rolling.rng.SampleNoise`) makes
every random input a function of the sample's global id instead; see :mod:`rolling.rng`.
"""
from __future__ import annotations

import inspect
import math
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
import torch

from .losses import bit_prior_logit, posterior_mean, quantise_bits
from .model import KVCache, RollingDiT
from .rng import LegacyNoise, SampleNoise, grid_id
from .schedule import RollingSchedule, prompted_horizon

SOLVERS: Dict[str, dict] = {
    "sde_euler": {"kind": "sde", "stages": 1, "label": "SDE exponential Euler"},
    "sde_midpoint": {"kind": "sde", "stages": 2, "label": "SDE exponential midpoint"},
    "ode_euler": {"kind": "ode", "stages": 1, "label": "PF-ODE exponential Euler (DDIM)"},
    "ode_midpoint": {"kind": "ode", "stages": 2, "label": "PF-ODE exponential midpoint"},
}

SIGMA_FLOOR = 1e-4

SC_CARRIED = ("carried: each active token receives its own posterior mean from the previous step's last "
              "denoiser call (clipped), zeros on window entry; training instead used a same-input no-grad pass")
SC_OFF = "off: all-zero self-conditioning input (the training no-self-conditioning branch)"
SC_TWO_PASS = ("two_pass: every call is a pass without self-conditioning followed by a pass given its clipped "
               "posterior mean from the same input (the training construction); 2 model forwards per call")
SC_REFINE = ("refine: carried self-conditioning, then each call is re-run given its own clipped posterior mean "
             "(refine: 1 extra pass, refine2: 2); the last pass is used and carried")
SC_MODES = {"carried": SC_CARRIED, "off": SC_OFF, "two_pass": SC_TWO_PASS, "refine": SC_REFINE, "refine2": SC_REFINE}
REFINE_PASSES = {"refine": 1, "refine2": 2}


def self_condition_mode(value, model_has_sc: bool = True) -> str:
    """``True``/``"carried"`` -> carried, ``False``/``"off"`` -> off, ``"two_pass"``; off for a model without it."""
    if isinstance(value, str):
        v = value.strip().lower()
        v = {"true": "carried", "false": "off", "on": "carried", "none": "off"}.get(v, v)
    else:
        v = "carried" if value else "off"
    if v not in SC_MODES:
        raise ValueError(f"self_condition must be one of {sorted(SC_MODES)} (or a bool), got {value!r}")
    return v if model_has_sc else "off"
CHURN_MODES = ("legacy", "bounded")
ST_READOUTS = ("unsharpened", "sharpened")
ST_FORMS = ("sharpened", "exponent")


def score_temperature(x: torch.Tensor, D: torch.Tensor, tau: float) -> torch.Tensor:
    """Score temperature on a variance-exploding state: ``x + (D - x) / tau`` (the score divided by ``tau``)."""
    return x + (D - x) / float(tau)


def logit_temperature_mean(logits: torch.Tensor, T: float, codebook: Optional[torch.Tensor] = None,
                           chunk: int = 2048) -> torch.Tensor:
    """Mean code under softmax(zeta / T), zeta(c) = 1/2 logits . c (DeepMind SDM eq. 25; module docstring).

    ``logits`` [..., D] full per-bit log-odds; ``codebook`` [V, D] in {-1,+1} (None: every 2^D code, i.e. per-bit
    ``tanh(logits / 2T)``).  Returns the sharpened posterior mean [..., D] in [-1, 1], fp32.
    """
    T = float(T)
    if codebook is None:
        return torch.tanh(0.5 * logits.float() / T)
    shape = logits.shape
    flat = logits.reshape(-1, shape[-1]).float()
    C = codebook.to(device=flat.device, dtype=torch.float32)
    out = torch.empty_like(flat)
    for a in range(0, flat.shape[0], int(chunk)):          # [rows, V] scores; chunked to bound memory
        z = (flat[a:a + chunk] @ C.T) * (0.5 / T)
        out[a:a + chunk] = torch.softmax(z, dim=-1) @ C
    return out.reshape(shape)


@dataclass(frozen=True)
class ChurnCfg:
    """EDM Algorithm-2 churn restricted to a noise window (CoBit's stochastic sampler).

    ``gamma`` is the *per-step* inflation factor, i.e. CoBit's ``gamma_target``
    (it reports ``s_churn = gamma_target * num_intervals`` and then recovers
    ``gamma = min(s_churn / num_intervals, sqrt(2) - 1)``).  ``gamma <= 0``
    disables churn entirely.  ``sigma_min``/``sigma_max`` select the coordinates by
    their *pre-churn* noise level.  ``mode = "bounded"`` additionally clamps the churned
    level at ``cap`` (``None`` = the schedule's ``sigma_max``).
    """
    gamma: float = 0.0
    s_noise: float = 1.0
    sigma_min: float = 0.0
    sigma_max: float = float("inf")
    mode: str = "legacy"
    cap: Optional[float] = None

    def __post_init__(self):
        if self.mode not in CHURN_MODES:
            raise ValueError(f"churn mode must be one of {CHURN_MODES}, got {self.mode!r}")
        if self.cap is not None and not (self.cap > 0):
            raise ValueError("churn cap must be positive")

    @property
    def enabled(self) -> bool:
        return float(self.gamma) > 0.0

    def effective_gamma(self) -> float:
        return min(float(self.gamma), math.sqrt(2.0) - 1.0)

    def to_dict(self) -> dict:
        return {"churn_gamma": float(self.gamma), "churn_gamma_effective": self.effective_gamma(),
                "churn_s_noise": float(self.s_noise), "churn_sigma_min": float(self.sigma_min),
                "churn_sigma_max": float(self.sigma_max), "churn_mode": self.mode,
                "churn_cap": None if self.cap is None else float(self.cap)}


@dataclass
class QueryDiagnostics:
    """What the denoiser was actually asked, relative to the trained ramp.

    ``max_sigma``: largest noise level passed to the denoiser.  ``above_train_max``: token
    queries with sigma above the schedule's ``sigma_max`` (the training maximum).  For churned
    steps, ``churn_rms_log_dev`` is the RMS over queried tokens of ``log(sigma_query / sigma_ramp(t))``
    at the step's own time, and ``churn_best_shift_rms_log_dev`` the same after the best time shift
    ``|tau - t| <= 1.5`` (a small value means the churned window is close to *some* trained layout,
    apart from the time label the model is given; it does not certify the joint noise is trained).
    """
    max_sigma: float = 0.0
    token_queries: int = 0
    above_train_max: int = 0
    churn_steps: int = 0
    churn_rms_log_dev_sum: float = 0.0
    churn_best_shift_rms_log_dev_sum: float = 0.0
    churn_best_shift_sum: float = 0.0

    def record(self, schedule: RollingSchedule, sigma: np.ndarray) -> None:
        """``sigma``: the per-token noise levels of one denoiser call (host array; batch-shared)."""
        s = np.asarray(sigma, dtype=np.float64)
        self.max_sigma = max(self.max_sigma, float(s.max()))
        self.token_queries += int(s.size)
        self.above_train_max += int(np.count_nonzero(s > float(schedule.sigma_max) * (1.0 + 1e-6)))

    def record_churn(self, schedule: RollingSchedule, ids: np.ndarray, t: float, sigma_query: torch.Tensor) -> None:
        lq = np.log(np.maximum(sigma_query.detach().double().cpu().numpy(), SIGMA_FLOOR))
        pos = ids.astype(np.float64)
        shifts = np.concatenate(([0.0], np.linspace(-1.5, 1.5, 301)))            # [0] = the step's own time
        frac = np.clip((t + shifts[:, None] - pos[None, :]) / schedule.W, 0.0, 1.0)
        ref = schedule.sigma_of_frac(frac.reshape(-1)).reshape(frac.shape)       # one vectorised lookup
        vals = np.sqrt(np.mean(np.square(lq[None, :] - np.log(np.maximum(ref, SIGMA_FLOOR))), axis=1))
        j = 1 + int(np.argmin(vals[1:]))
        self.churn_steps += 1
        self.churn_rms_log_dev_sum += float(vals[0])
        self.churn_best_shift_rms_log_dev_sum += float(vals[j])
        self.churn_best_shift_sum += float(shifts[j])

    def summary(self) -> dict:
        n = max(self.churn_steps, 1)
        return {"max_query_sigma": self.max_sigma, "token_queries": self.token_queries,
                "queries_above_train_sigma_max": self.above_train_max, "churn_steps": self.churn_steps,
                "churn_rms_log_sigma_dev": self.churn_rms_log_dev_sum / n if self.churn_steps else 0.0,
                "churn_best_shift_rms_log_sigma_dev": self.churn_best_shift_rms_log_dev_sum / n if self.churn_steps else 0.0,
                "churn_best_time_shift": self.churn_best_shift_sum / n if self.churn_steps else 0.0}


@dataclass
class SampleStats:
    nfe: int = 0                      # denoiser evaluations per sample
    active_token_evals: int = 0       # sum over evaluations of |active window|
    clean_token_evals: int = 0        # clean re-encodings of answer tokens (the prompt is prefill)
    clean_forwards: int = 0           # clean-stream passes that re-encode answer tokens (one per step when batched)
    skipped_clean_tokens: int = 0     # finalised after the last prediction, so never re-encoded
    prefill_forwards: int = 0         # clean-stream passes over the prompt (1 with a prompt / prefix, else 0)
    prefill_tokens: int = 0
    steps: int = 0
    model_forwards: int = 0           # network passes per sample (= nfe, 2x nfe with two-pass self-conditioning)
    churn_token_evals: int = 0   # active coordinates actually churned
    wall_time_s: float = 0.0
    peak_mem_gib: float = 0.0
    stopped_early: bool = False        # stop_code: every row finalised its stop token before t = 0
    finalised_tokens: int = 0          # stop_code: tokens finalised (prompt included) when sampling ended
    trajectory: List = field(default_factory=list)
    queries: QueryDiagnostics = field(default_factory=QueryDiagnostics)
    local_prior: Optional[object] = None   # LocalPriorStats when local_prior is used


def _noise_source(generator):
    """A torch.Generator (or None) -> the legacy adapter; anything with ``draw`` (SampleNoise) passes through."""
    if isinstance(generator, LegacyNoise) or hasattr(generator, "draw"):
        return generator
    return LegacyNoise(generator)


def _randn(src, kind: str, stage: int, ids: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    if isinstance(src, LegacyNoise):
        return torch.randn(like.shape, device=like.device, generator=src.generator)
    return src.draw(kind, stage, ids, like.shape[-1]).to(like.device, like.dtype)


@dataclass(frozen=True)
class PerRow:
    """A sampler knob that differs between the rows of one batch ("lanes"): ``values`` [B] (float64, CPU) and, per
    distinct value, its row mask [B,1,1] on the sampling device.  Every operation the knob enters is elementwise per
    row, so a row is computed exactly as in a run where the whole batch has its value: the update is evaluated once
    per distinct value on the full batch and each row keeps its own (same per-sample noise, bit-identical rows)."""
    values: torch.Tensor
    groups: tuple

    @classmethod
    def make(cls, values: torch.Tensor, device) -> "PerRow":
        return cls(values, tuple((float(u), (values == u).to(device).view(-1, 1, 1))
                                 for u in torch.unique(values).tolist()))


def per_row(value, name: str, allow_zero: bool, count: Optional[int] = None, device=None):
    """``value``: a float, or one value per batch row (sequence / 1-D tensor / :class:`PerRow`).  Returns the float,
    or a :class:`PerRow` when the rows differ; rows that all agree collapse to the float (the scalar code path)."""
    if isinstance(value, PerRow):
        return value
    if np.ndim(value) == 0:
        v = float(value)
        if not (np.isfinite(v) and (v >= 0 if allow_zero else v > 0)):
            raise ValueError(f"{name} must be finite and {'>=' if allow_zero else '>'} 0")
        return v
    vals = torch.as_tensor(np.asarray(value, dtype=np.float64)).reshape(-1)
    if count is not None and vals.numel() != int(count):
        raise ValueError(f"per-row {name} has {vals.numel()} values for {count} rows")
    if not bool((torch.isfinite(vals) & ((vals >= 0) if allow_zero else (vals > 0))).all()):
        raise ValueError(f"{name} must be finite and {'>=' if allow_zero else '>'} 0")
    if bool((vals == vals[0]).all()):
        return float(vals[0])
    return PerRow.make(vals, device if device is not None else "cpu")


def _exp_update(x, D, ratio, eta, qs, noise: Optional[Callable[[], torch.Tensor]]):
    """x_s = D + ratio^a (x - D) + sqrt(qs (1 - ratio^(eta^2))) xi   (ratio = qs/qt in [0,1)).

    ``eta`` a :class:`PerRow`: the update of each distinct eta on the full batch, one shared noise draw."""
    if isinstance(eta, PerRow):
        drawn = []

        def once():
            if not drawn:
                drawn.append(noise())
            return drawn[0]

        out = None
        for e, mask in eta.groups:
            part = _exp_update(x, D, ratio, e, qs, once)
            out = part if out is None else torch.where(mask, part, out)
        return out
    a = 0.5 * (1.0 + eta * eta)
    out = D + ratio.pow(a) * (x - D)
    if eta > 0:
        var = (qs * (1.0 - ratio.pow(eta * eta))).clamp_min(0.0)
        out = out + var.sqrt() * noise()
    return out


def rolling_step(
    x: torch.Tensor,
    t: float,
    s: float,
    schedule: RollingSchedule,
    denoise_fn: Callable[[torch.Tensor, float, torch.Tensor, torch.Tensor], torch.Tensor],
    method: str,
    generator=None,
    eta: float = 1.0,
    churn: Optional[ChurnCfg] = None,
    commit_sigma: float = 0.0,
    commit_buf: Optional[torch.Tensor] = None,
    diagnostics: Optional[QueryDiagnostics] = None,
    n_free: Optional[int] = None,
    score_temp: float = 1.0,
    score_temp_readout: str = "unsharpened",
    score_temp_form: str = "sharpened",
):
    """One reverse step of the full state ``x`` [B,N,D] from time ``t`` to ``s``.

    ``score_temp``: score temperature ``tau`` (module docstring); 1 = off.  ``score_temp_readout``:
    ``"unsharpened"`` (the paper's readout) or ``"sharpened"`` for the coordinates finalised on this step.
    ``eta`` and ``score_temp`` may also be one value per batch row (a sequence, 1-D tensor or :class:`PerRow`):
    several sampler settings ("lanes") in one batch, each row exactly as in a run of its own setting.

    ``n_free``: only canonical ids ``< n_free`` are stepped (a clean prompt occupies the rest);
    ``None`` = every id.

    ``generator``: a ``torch.Generator`` (historical stream), ``None`` (global RNG) or a
    :class:`rolling.rng.SampleNoise` positioned at this step (``noise.step``).

    ``commit_buf`` [B,N,D] (required when ``commit_sigma > 0``) holds committed decisions
    (+-1) and 0 for undecided coordinates; it is updated in place.

    ``denoise_fn(x_active, time, ids, sigma) -> D [B,A,D]`` (posterior mean) is
    called with the *active* slice only.  Returns
    ``(x_new, n_evaluations, active_ids, n_churned)``.
    """
    spec = SOLVERS[method]
    eta = per_row(eta, "eta", True, x.shape[0], x.device) if spec["kind"] == "sde" else 0.0
    st = per_row(score_temp, "score_temp", False, x.shape[0], x.device)
    st_on = isinstance(st, PerRow) or st != 1.0
    if score_temp_readout not in ST_READOUTS:
        raise ValueError(f"score_temp_readout must be one of {ST_READOUTS}, got {score_temp_readout!r}")
    if score_temp_form not in ST_FORMS:
        raise ValueError(f"score_temp_form must be one of {ST_FORMS}, got {score_temp_form!r}")
    exponent = st_on and score_temp_form == "exponent"
    if exponent and (spec["stages"] != 1 or isinstance(eta, PerRow) or eta != 0.0):
        raise ValueError("score_temp_form='exponent' is the PF-ODE step: one stage and eta = 0")
    src = _noise_source(generator)
    qt_np, qs_np = schedule.q(t), schedule.q(s)
    ids_np = np.flatnonzero(qt_np > qs_np)
    if n_free is not None:
        ids_np = ids_np[ids_np < int(n_free)]
    if len(ids_np) == 0:
        return x, 0, ids_np, 0
    dev = x.device
    ids = torch.as_tensor(ids_np, device=dev, dtype=torch.long)
    col = lambda a: torch.as_tensor(a[ids_np], device=dev, dtype=torch.float32)[None, :, None]
    qt, qs = col(qt_np), col(qs_np)
    sigma_t = qt[0, :, 0].sqrt().clamp_min(SIGMA_FLOOR)
    sigma_host = np.maximum(np.sqrt(qt_np[ids_np]), SIGMA_FLOOR)       # diagnostics without a device sync
    x_t = x[:, ids].float()
    committed = crossing = None
    if commit_sigma > 0:
        if commit_buf is None:
            raise ValueError("commit_sigma > 0 needs commit_buf [B,N,D] (0 = undecided)")
        sig_t_raw, sig_s_raw = qt[0, :, 0].sqrt(), qs[0, :, 0].sqrt()
        committed = (sig_t_raw < commit_sigma)[None, :, None]              # decided on an earlier step
        crossing = ((~committed[0, :, 0]) & (sig_s_raw < commit_sigma))[None, :, None]  # decided now
    n_churned = 0
    if churn is not None and churn.enabled:
        gamma = churn.effective_gamma()
        # never churn a coordinate that is finalised on this step (q_s == 0): its
        # denoise is the permanent hard decision written into the clean cache.
        in_window = ((sigma_t >= float(churn.sigma_min)) & (sigma_t <= float(churn.sigma_max))
                     & (qs[0, :, 0] > 0.0))
        if committed is not None:
            in_window = in_window & ~committed[0, :, 0]    # below the threshold: never churned
        if bool(in_window.any()):
            if churn.mode == "legacy":
                sigma_hat = torch.where(in_window, sigma_t * (1.0 + gamma), sigma_t)
                churned = in_window
            else:                                           # bounded: never above the cap, never below sigma_t
                cap = float(schedule.sigma_max if churn.cap is None else churn.cap)
                sigma_hat = torch.where(in_window, torch.maximum(sigma_t, (sigma_t * (1.0 + gamma)).clamp_max(cap)),
                                        sigma_t)
                churned = sigma_hat > sigma_t
            delta = (sigma_hat.square() - sigma_t.square()).clamp_min(0.0).sqrt()
            noise = _randn(src, "churn", 0, ids, x_t)
            x_t = x_t + float(churn.s_noise) * delta[None, :, None] * noise
            sigma_t = sigma_hat
            qt = sigma_hat.square()[None, :, None]
            n_churned = int(churned.sum())
            if diagnostics is not None:
                sigma_host = sigma_t.detach().double().cpu().numpy()
                if n_churned:
                    diagnostics.record_churn(schedule, ids_np, float(t), sigma_t)
    if diagnostics is not None:
        diagnostics.record(schedule, sigma_host)
    D_t = denoise_fn(x_t, float(t), ids, sigma_t).float()
    decided = None
    if committed is not None:
        prev = commit_buf[:, ids].float()
        has = prev != 0                                   # a decision is actually stored
        crossing = (committed | crossing) & ~has          # below threshold but undecided (e.g. prefix start): decide now
        committed = committed & has
        hard = torch.where(D_t >= 0, torch.ones_like(D_t), -torch.ones_like(D_t))
        decided = torch.where(committed, prev, hard)      # c for every decided coordinate
        D_t = torch.where(committed | crossing, decided, D_t)
    # coordinates whose step to q_s = 0 is their readout keep the unsharpened prediction (paper: argmax readout of
    # the conditional prediction); committed decisions are never sharpened
    final = (qs == 0.0) if (st_on and score_temp_readout == "unsharpened") else None

    def sharpen(x_eval, D_eval, hold):
        if not st_on:
            return D_eval
        if committed is not None:
            hold = (committed | crossing) if hold is None else (hold | committed | crossing)
        if isinstance(st, PerRow):                        # rows at tau = 1 keep D_eval itself, as the scalar path
            D_st = D_eval
            for v, mask in st.groups:
                if v != 1.0:
                    D_st = torch.where(mask, score_temperature(x_eval, D_eval, v), D_st)
        else:
            D_st = score_temperature(x_eval, D_eval, st)
        return D_st if hold is None else torch.where(hold, D_eval, D_st)

    ratio = qs / qt
    if exponent:                                          # the tempered ODE's own step: ratio^(1/tau), unsharpened D
        D = D_t
        if isinstance(st, PerRow):
            inv = torch.ones((x.shape[0], 1, 1), device=dev)
            for v, mask in st.groups:
                inv = torch.where(mask, torch.full_like(inv, 1.0 / v), inv)
        else:
            inv = 1.0 / st
        ratio = ratio.pow(inv)
    elif spec["stages"] == 1:
        D = sharpen(x_t, D_t, final)
    else:
        m = 0.5 * (t + s)
        qm = col(schedule.q(m))
        x_m = _exp_update(x_t, sharpen(x_t, D_t, None), qm / qt, eta, qm, lambda: _randn(src, "sde", 1, ids, x_t))
        sigma_m = qm[0, :, 0].sqrt().clamp_min(SIGMA_FLOOR)
        if diagnostics is not None:
            diagnostics.record(schedule, np.maximum(np.sqrt(schedule.q(m)[ids_np]), SIGMA_FLOOR))
        D = denoise_fn(x_m, float(m), ids, sigma_m).float()
        if decided is not None:
            D = torch.where(committed | crossing, decided, D)
        D = sharpen(x_m, D, final)
    result = _exp_update(x_t, D, ratio, eta, qs, lambda: _randn(src, "sde", 0, ids, x_t))
    if crossing is not None:
        cur = commit_buf[:, ids]
        commit_buf[:, ids] = torch.where(crossing, decided.to(cur.dtype), cur)
    out = x.clone()
    out[:, ids] = result.to(x.dtype)
    return out, spec["stages"], ids_np, n_churned


@torch.inference_mode()
def sample_rolling(
    model: RollingDiT,
    *,
    method: str = "ode_midpoint",
    substeps: int = 1,
    count: int,
    seed: Optional[int] = None,
    eta: float = 1.0,
    churn: Optional[ChurnCfg] = None,
    commit_sigma: float = 0.0,
    self_condition=True,
    kv_dtype: Optional[torch.dtype] = None,
    amp_dtype: Optional[torch.dtype] = None,
    prefix: Optional[torch.Tensor] = None,
    trace_every: int = 0,
    track_memory: bool = False,
    noise: Optional[SampleNoise] = None,
    grid_warp: float = 1.0,
    prompt: Optional[torch.Tensor] = None,
    stop_code: Optional[torch.Tensor] = None,
    fill_code: Optional[torch.Tensor] = None,
    score_temp: float = 1.0,
    score_temp_readout: str = "unsharpened",
    score_temp_form: str = "sharpened",
    logit_temp: float = 1.0,
    logit_temp_codebook: Optional[torch.Tensor] = None,
    prior_power: float = 1.0,
    local_prior=None,
    greedy: bool = False,
    event_stride: int = 1,
    workspace_mask: str = "full",
    map_steps: int = 0,
    commit: str = "hard",
    diagonal: bool = False,
    clean_append: str = "batched",
) -> tuple[torch.Tensor, SampleStats]:
    """Generate ``count`` canonical sequences [B,N,D] in {-1,+1}.

    ``prefix``: optional [B,c,D] canonical *suffix* (= physical prefix, already
    in canonical descending order ``N-1, N-2, ...``) to condition on.  The
    reverse process then starts at ``t = N - c`` with the remaining partially
    noised coordinates initialised as pure noise (approximation, see README).

    ``prompt``: the same [B,c,D] layout, for a model trained on prompted sequences
    (:func:`rolling.schedule.pack_windows` with ``prompt_len``).  The prompt stays clean, only the
    answer ids ``< N - c`` are stepped, and the process starts at ``t_c = N - c - 1 + W`` where every
    answer token is fully noised -- the exact conditional start.  One ``c`` per call: batch prompts
    of different lengths separately (:func:`rolling.evaluation.prompted.generate_prompted`).

    ``stop_code`` [D] (+-1, e.g. the EOS token's code) with ``fill_code`` [D] (e.g. PAD): every
    token physically after a row's first finalised ``stop_code`` is set to ``fill_code``, and
    sampling stops once every row has finalised one.  The output of a row does not depend on
    the rest of the batch; tokens before the stop token are those of the run without stopping.
    Requires ``prompt`` or no conditioning.

    ``score_temp`` / ``score_temp_readout`` / ``score_temp_form``: score temperature (module docstring; 1 = off).
    ``eta`` / ``score_temp`` per row (lanes): a sequence or 1-D tensor of ``count`` values, so several settings share
    one batch (rows agreeing collapse to the scalar path); needs ``noise=``, not with ``local_prior``.
    ``logit_temp`` / ``logit_temp_codebook``: DeepMind SDM logit temperature (module docstring; 1 = off).
    ``prior_power``: prior tempering exponent alpha, q ~ p^alpha (module docstring; 1 = off; uses the same codebook).
    ``local_prior``: a :class:`rolling.local_prior.LocalPriorCfg` -- the same alpha by Ambrogioni's probe-based local
    recovery (finite candidate radius, extra denoiser calls) instead of the closed form; needs the codebook.
    ``greedy``: round the prediction to +-1 at every step (module docstring).
    ``event_stride = k > 1``: one step spans ``k`` window events (``schedule.stride_grid`` from the start time;
    ``substeps`` must be 1).  The step's active set is its whole jump workspace: the window at ``t`` plus the
    ``k - 1`` tokens that enter before ``s`` (still at ``sigma_max``), ``k`` tokens finalise together at ``s``.
    A flow-map model (``cfg.flow_map``, rolling/flowmap.py) also receives every token's jump fraction
    ``rho = 1 - sigma(s) / sigma(t)``; a teacher simply takes one exponential step over the jump.
    ``map_steps = n > 0``: Rolling Flow Maps' whole-horizon schedule, exactly ``n`` steps from the prompted start to
    the end with ``spacing="uniform_tau"`` (equal total-progress increments on the response clock; ``maps.
    map_boundaries`` of rolling_flow_maps_code); needs substeps 1 and no ``prefix=``.  Without ``prompt=``
    (unconditional) the response is the whole sequence, ``L = N``, and the maps run from ``T`` to 0.  ``commit``: ``"hard"`` (finalised
    tokens are rounded to +-1 before re-encoding) or ``"soft"`` (their continuous values are re-encoded and every bit
    is rounded only at the end; no stop token).  ``diagonal``: a flow-map student is queried with destination = source
    time (its instantaneous posterior; Floor's ``student_diagonal_ode``).
    ``clean_append``: ``"batched"`` (one causal clean-stream forward per step for all the tokens it finalises; none
    after the last prediction or once every row has stopped) or ``"sequential"`` (the historical one forward per
    finalised token, including the final ones).  The trajectories agree; only the cache work differs.
    ``workspace_mask``: ``"full"`` (every active token sees every other) or ``"sparse"`` (the tokens of the window at
    ``t`` do not see the later entrants, which see the window and themselves; Rolling Flow Maps Sec. 4.2).

    Block layout (``model.schedule.layout == "block"``, rolling/schedule.py): the same sampler on the block clock,
    aligned to the response start of each call (``prompt=``; unconditional: ``L = N``).  Each step moves one block, the
    block's last step finalises all its tokens together (one clean-cache append), and the next block starts from pure
    noise.  ``substeps = S``: the aligned grid, ``S W`` steps per block (``S`` per token, as the rolling grid);
    ``map_steps = n``: ``n`` equal steps over the whole response, which must be a multiple of the number of blocks
    ``n_B`` (``n / n_B`` steps per block, so no step crosses a block boundary).  Churn applies as in the rolling layout
    (every token of the block shares one level, so a churned block keeps one shared, raised level; the block's last
    step, which finalises it, is never churned).  ``prefix=``, ``event_stride > 1``, a sparse workspace mask and a
    non-full flow-map attention mask are rolling-only.

    ``seed``: one torch.Generator for the whole batch (historical behaviour).  ``noise``:
    per-sample counter-based randomness (``len(noise) == count``); ``seed`` is then unused.
    ``grid_warp``: substep placement inside each event interval (``schedule.aligned_grid``;
    1 = uniform, the default and the only historical setting).
    """
    if method not in SOLVERS or substeps < 1:
        raise ValueError(f"bad sampler spec {method!r}/{substeps}")
    if clean_append not in ("batched", "sequential"):
        raise ValueError(f"clean_append must be 'batched' or 'sequential', got {clean_append!r}")
    if commit not in ("hard", "soft"):
        raise ValueError(f"commit must be 'hard' or 'soft', got {commit!r}")
    if commit == "soft" and stop_code is not None:
        raise ValueError("soft commitment has no hard stop token: pass stop_code=None")
    if map_steps and (prefix is not None or substeps != 1 or event_stride != 1):
        raise ValueError("map_steps needs substeps = event_stride = 1 and no prefix=")
    event_stride = int(event_stride)
    if workspace_mask not in ("full", "sparse"):
        raise ValueError(f"workspace_mask must be 'full' or 'sparse', got {workspace_mask!r}")
    if event_stride < 1:
        raise ValueError("event_stride must be >= 1")
    if event_stride > 1 and (substeps != 1 or prefix is not None or local_prior is not None
                             or (churn is not None and churn.enabled)):
        raise ValueError("event_stride > 1 needs substeps = 1 and no prefix=, local_prior or churn")
    if (workspace_mask == "sparse" or getattr(model.cfg, "flow_map", False)) and SOLVERS[method]["stages"] != 1:
        raise ValueError("a sparse workspace mask or a flow-map model needs a one-stage solver")
    if getattr(model.cfg, "flow_map", False) and str(self_condition).lower() in ("two_pass", "refine", "refine2"):
        raise ValueError("a flow-map model supports carried or no self-conditioning")
    if getattr(model.cfg, "flow_map", False) and np.ndim(score_temp) == 0 and float(score_temp) != 1.0 \
            and score_temp_form != "exponent":
        raise ValueError("a flow-map model distils the tempered ODE: use score_temp_form='exponent'")
    if noise is None and seed is None:
        raise ValueError("pass seed= (single generator) or noise= (per-sample streams)")
    if noise is not None and len(noise) != count:
        raise ValueError(f"noise covers {len(noise)} samples, count = {count}")
    if prompt is not None and prefix is not None:
        raise ValueError("pass prefix= (approximate) or prompt= (prompt-trained model), not both")
    if (stop_code is None) != (fill_code is None):
        raise ValueError("stop_code and fill_code go together")
    if stop_code is not None and prefix is not None:
        raise ValueError("stop_code is not supported with the approximate prefix= conditioning")
    cfg = model.cfg
    schedule = model.schedule
    if getattr(schedule, "is_block", False):
        if prefix is not None or event_stride != 1 or workspace_mask != "full" \
                or getattr(cfg, "attention_mode", "full") != "full":
            raise ValueError("block layout: no prefix=, event_stride, sparse workspace or non-full flow-map mask")
        schedule = schedule.for_response(cfg.N - (int(prompt.shape[1]) if prompt is not None else 0))
    device = next(model.parameters()).device
    # lanes: eta / score_temp may be given per row (one value per batch row; uniform rows collapse to the scalar)
    eta = per_row(eta, "eta", True, count, device)
    score_temp = per_row(score_temp, "score_temp", False, count, device)
    if isinstance(eta, PerRow) or isinstance(score_temp, PerRow):
        if noise is None:
            raise ValueError("per-row eta / score_temp need noise= (per-sample streams), so a row's random inputs "
                             "do not depend on the other rows")
        if local_prior is not None:
            raise ValueError("per-row eta / score_temp do not support local_prior")
    was_training = model.training
    model.eval()
    kv_dtype = kv_dtype or next(model.parameters()).dtype
    amp = torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None and device.type == "cuda")
    N, D, W = cfg.N, cfg.D, cfg.W
    stats = SampleStats()
    if track_memory and device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t_start = time.perf_counter()

    full_grid = (schedule.aligned_grid(substeps, warp=grid_warp) if event_stride == 1
                 else schedule.stride_grid(schedule.T, event_stride))
    if noise is None:
        gen = torch.Generator(device=device).manual_seed(int(seed))
        src = LegacyNoise(gen)
        x = torch.randn((count, N, D), device=device, generator=gen) * cfg.sigma_max
    else:
        src = noise.subset(slice(None))
        src.grid_id = grid_id(substeps, grid_warp, event_stride)
        unit = src.init(N, D).to(device)
        x = unit * cfg.sigma_max
    cache = model.new_cache(count, device, kv_dtype)
    finalized = 0
    grid = full_grid
    if prefix is not None:
        c = prefix.shape[1]
        if c > 0:
            with amp:
                model.append_clean(prefix.to(device), list(range(N - 1, N - 1 - c, -1)), cache)
            stats.prefill_forwards, stats.prefill_tokens = 1, c
            x[:, N - c:] = prefix.flip(1).to(x.dtype)
            finalized = c
            t0 = float(N - c)
            grid = grid[grid <= t0 + 1e-9]
            if abs(grid[0] - t0) > 1e-9:
                grid = np.concatenate(([t0], grid))
            q0 = torch.as_tensor(schedule.q(t0), device=device, dtype=torch.float32)
            if noise is None:
                x[:, : N - c] = torch.randn((count, N - c, D), device=device, generator=gen) * q0[: N - c].sqrt()[None, :, None]
            else:
                x[:, : N - c] = unit[:, : N - c] * q0[: N - c].sqrt()[None, :, None]
    n_free = N                                         # canonical ids < n_free are generated
    if prompt is None and map_steps:                   # unconditional maps: an empty prompt, the response is all N
        prompt = x.new_empty((count, 0, D))
    if prompt is not None:
        c = int(prompt.shape[1])
        if not (0 <= c <= N - 1) or prompt.shape[0] != count or prompt.shape[2] != D:
            raise ValueError(f"prompt must be [count, c, D] with 0 <= c <= N-1, got {tuple(prompt.shape)}")
        if c > 0:
            with amp:
                model.append_clean(prompt.to(device), list(range(N - 1, N - 1 - c, -1)), cache)
            stats.prefill_forwards, stats.prefill_tokens = 1, c
            x[:, N - c:] = prompt.flip(1).to(device, x.dtype)
            finalized = c
        if c > 0 or map_steps:
            t0 = prompted_horizon(schedule, c)         # an integer event, hence on every aligned grid (c = 0: T)
            if event_stride > 1:                       # the strided grid starts at the prompted horizon
                full_grid = grid = schedule.stride_grid(t0, event_stride)
            if map_steps and getattr(schedule, "is_block", False):   # n equal steps, n / n_B per block
                nb = int(t0) // W
                if int(map_steps) % nb:
                    raise ValueError(f"block layout: map_steps = {map_steps} is not a multiple of the {nb} blocks")
                full_grid = grid = np.linspace(t0, 0.0, int(map_steps) + 1, dtype=np.float64)
            elif map_steps:                              # Floor's uniform_tau boundaries on the response clock
                from .fmlm import clock, map_boundaries
                bnd = map_boundaries(clock(N - c, W), steps=int(map_steps), spacing="uniform_tau")
                full_grid = grid = np.asarray([t0 - float(b) for b in bnd], dtype=np.float64)
                grid[-1] = 0.0
            grid = grid[grid <= t0 + 1e-9]
            if abs(grid[0] - t0) > 1e-9:
                raise RuntimeError(f"prompted start {t0} is not on the grid")
            # x[:, :N-c] keeps its sigma_max draw: at t0 every answer token is exactly fully noised
        n_free = N - c
    stop = None
    if stop_code is not None:
        stop_code = torch.as_tensor(stop_code, device=device, dtype=x.dtype).reshape(D)
        fill_code = torch.as_tensor(fill_code, device=device, dtype=x.dtype).reshape(D)
        stop = torch.full((count,), -1, device=device, dtype=torch.long)   # canonical id of each row's stop token
    # position of every grid time in the full grid, so a step keeps its noise key under a prefix
    step_index = {float(v): i for i, v in enumerate(full_grid)}
    lt = float(logit_temp)
    if not (math.isfinite(lt) and lt > 0):
        raise ValueError("logit_temp must be finite and > 0")
    pp = float(prior_power)
    if not (math.isfinite(pp) and pp >= 0):
        raise ValueError("prior_power must be finite and >= 0")
    if greedy and (lt != 1.0 or pp != 1.0 or local_prior is not None):
        raise ValueError("greedy rounding does not compose with logit temperature or prior tempering")
    lp_bank = None
    lp_fused = False
    if local_prior is not None:
        from rolling.local_prior import LocalPriorStats, local_prior_tempered_mean, probe_bank
        if logit_temp_codebook is None or lt != 1.0 or score_temp != 1.0:
            raise ValueError("local_prior needs logit_temp_codebook and no logit / score temperature")
        lp_bank = probe_bank(local_prior, N, D, device)                 # [L, N, D]
        stats.local_prior = LocalPriorStats()
        # the L probes and the call itself share one forward pass when the model supports copies of the window
        lp_fused = pp != 1.0 and "copies" in inspect.signature(model.decode_active).parameters
    if logit_temp_codebook is not None:
        logit_temp_codebook = torch.as_tensor(logit_temp_codebook, device=device, dtype=torch.float32)
        if logit_temp_codebook.dim() != 2 or logit_temp_codebook.shape[1] != D:
            raise ValueError(f"logit_temp_codebook must be [V, {D}], got {tuple(logit_temp_codebook.shape)}")
    sc_mode = self_condition_mode(self_condition, cfg.self_condition)
    if local_prior is not None and sc_mode not in ("carried", "off"):
        raise ValueError("local_prior supports carried or no self-conditioning")
    sc = torch.zeros_like(x) if sc_mode in ("carried", "refine", "refine2") else None
    commit_buf = torch.zeros_like(x) if commit_sigma > 0 else None
    visited = np.zeros(N, dtype=bool)                  # host-side: the schedule is host-side, so no device sync
    clip = cfg.self_condition_clip

    stopped = False
    for t, s in zip(grid[:-1], grid[1:]):
        qt, qs = schedule.q(t), schedule.q(s)
        active = np.flatnonzero(qt > qs)
        if n_free < N:
            active = active[active < n_free]
        if len(active):
            ids = torch.as_tensor(active, device=device, dtype=torch.long)
            if sc is not None:
                newcomer = active[~visited[active]]
                if len(newcomer):
                    sc[:, torch.as_tensor(newcomer, device=device, dtype=torch.long)] = 0.0
                sc_step = sc[:, ids].clone()
            else:
                sc_step = None
            last = {}
            fm_kw = {}
            fm_mode = getattr(cfg, "attention_mode", "full")
            if len(active) and (getattr(cfg, "flow_map", False) or workspace_mask == "sparse"):
                if getattr(cfg, "flow_map", False):
                    # destination local time on the Rolling-Flow-Maps clock, t_j = 1 - frac_i (rolling/fmlm.py);
                    # diagonal: the student as an instantaneous posterior (destination = source)
                    when_dest = float(t) if diagonal else float(s)
                    fm_kw["dest"] = torch.as_tensor(
                        1.0 - schedule.frac(when_dest)[active], device=device, dtype=torch.float32)
                    if fm_mode != "full":
                        from .fmlm import attention_rule, live_allowed
                        L_resp = n_free
                        jq = torch.as_tensor(L_resp - 1 - active, device=device)
                        sae = min(L_resp, int(math.floor((L_resp - 1 + W) - float(t))) + 1)
                        rule = attention_rule(fm_mode, cfg.attention_radius, cfg.attention_global_tokens)
                        fm_kw["active_mask"] = live_allowed(rule, jq[:, None], jq[None, :], sae)
                if workspace_mask == "sparse" and event_stride > 1:
                    in_window = active + W >= float(t) - 1e-9           # the window at t (incl. the token entering at t)
                    vis = torch.as_tensor(in_window, device=device)[None, :] | torch.eye(len(active), dtype=torch.bool,
                                                                                          device=device)
                    fm_kw["active_mask"] = vis

            def denoise(x_active, when, requested, sig):
                if fm_kw and requested.shape[0] != len(active):
                    raise RuntimeError("flow-map / mask inputs assume the step's active set")
                sig_b = sig[None].expand(count, -1)
                if sc_mode == "two_pass":
                    with amp:
                        raw0 = model.decode_active(x_active, requested, sig, float(when), cache, self_cond=None,
                                                   **fm_kw)
                    first = posterior_mean(raw0, x_active, sig_b, cfg.prior_logit_clip).clamp(-clip, clip)
                    with amp:
                        raw = model.decode_active(x_active, requested, sig, float(when), cache,
                                                  self_cond=first.to(x_active.dtype), **fm_kw)
                    passes = 2
                elif lp_fused:                                   # x and its L probes in one pass (local prior)
                    prof = os.environ.get("LP_PROFILE") == "1"
                    if prof and device.type == "cuda":
                        torch.cuda.synchronize(device)
                    t_p = time.perf_counter()
                    s2 = sig_b.float().square()[..., None]                          # [B, A, 1]
                    vb = lp_bank[:, requested]                                      # [L, A, D]
                    z_all = torch.cat([x_active] + [x_active + (s2 * v[None]).to(x_active.dtype) for v in vb], 1)
                    with amp:
                        raw_all = model.decode_active(z_all, requested, sig, float(when), cache, self_cond=sc_step,
                                                      copies=1 + vb.shape[0])
                    raw_all = raw_all.view(count, 1 + vb.shape[0], len(requested), -1)
                    raw = raw_all[:, 0]
                    last["probes"] = [(v, z_all.view(count, 1 + vb.shape[0], len(requested), -1)[:, 1 + n],
                                       raw_all[:, 1 + n]) for n, v in enumerate(vb)]
                    if prof:
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        stats.local_prior.probe_s += time.perf_counter() - t_p
                    passes = 1
                else:
                    with amp:
                        raw = model.decode_active(x_active, requested, sig, float(when), cache, self_cond=sc_step,
                                                  **fm_kw)
                    passes = 1
                    for _ in range(REFINE_PASSES.get(sc_mode, 0)):      # refine: feed the prediction back
                        cur = posterior_mean(raw, x_active, sig_b, cfg.prior_logit_clip).clamp(-clip, clip)
                        with amp:
                            raw = model.decode_active(x_active, requested, sig, float(when), cache,
                                                      self_cond=cur.to(x_active.dtype), **fm_kw)
                        passes += 1
                mean = posterior_mean(raw, x_active, sig_b, cfg.prior_logit_clip)
                last["mean"] = mean                          # the self-conditioning carry stays unsharpened
                stats.active_token_evals += int(len(requested)) * passes
                stats.model_forwards += passes
                if greedy:
                    return quantise_bits(mean)
                if lp_bank is not None and pp != 1.0:
                    prof = os.environ.get("LP_PROFILE") == "1"
                    if prof and device.type == "cuda":
                        torch.cuda.synchronize(device)
                    t_p = time.perf_counter()
                    A_ = int(len(requested))
                    s2 = sig_b.float().square()[..., None]                          # [B, A, 1]
                    vs, mus = [], []
                    if lp_fused:
                        probes = last.pop("probes")
                    else:
                        probes = []
                        for v in lp_bank[:, requested]:                             # [A, D] per probe
                            z = x_active + (s2 * v[None]).to(x_active.dtype)
                            with amp:
                                raw_n = model.decode_active(z, requested, sig, float(when), cache, self_cond=sc_step)
                            probes.append((v, z, raw_n))
                    for v, z, raw_n in probes:
                        vs.append(v[None].expand(count, -1, -1).reshape(-1, D))
                        mus.append(posterior_mean(raw_n, z, sig_b, cfg.prior_logit_clip).reshape(-1, D))
                    stats.active_token_evals += A_ * len(vs)
                    stats.model_forwards += len(vs)
                    if prof:
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        t_s = time.perf_counter()
                        stats.local_prior.probe_s += t_s - t_p
                    out = local_prior_tempered_mean(x_active.float().reshape(-1, D), sig_b.reshape(-1),
                                                    mean.reshape(-1, D), vs, mus, logit_temp_codebook, pp,
                                                    local_prior, stats.local_prior)
                    if prof:
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        stats.local_prior.solve_s += time.perf_counter() - t_s
                    return out.reshape(count, A_, D)
                if lt != 1.0 or pp != 1.0:
                    logits = bit_prior_logit(x_active, sig_b, cfg.prior_logit_clip) + pp * raw.float()
                    return logit_temperature_mean(logits, lt, logit_temp_codebook)
                return mean

            src.step = step_index.get(float(t), len(full_grid) + stats.steps)
            x, k, _, n_ch = rolling_step(x, float(t), float(s), schedule, denoise, method, src,
                                         eta=eta, churn=churn, commit_sigma=commit_sigma, commit_buf=commit_buf,
                                         diagnostics=stats.queries, n_free=None if n_free == N else n_free,
                                         score_temp=score_temp, score_temp_readout=score_temp_readout,
                                         score_temp_form=score_temp_form)
            stats.nfe += k
            stats.churn_token_evals += n_ch
            stats.steps += 1
            if sc is not None:
                sc[:, ids] = last["mean"].clamp(-clip, clip)
            visited[active] = True
        just_clean = np.flatnonzero((qt > 0) & (qs == 0))
        if n_free < N:
            just_clean = just_clean[just_clean < n_free]
        order = sorted(just_clean.tolist(), reverse=True)
        if order and clean_append == "sequential":   # historical path: one clean forward per finalised token
            for i in order:
                if i != N - 1 - finalized:
                    raise RuntimeError(f"finalisation order broken: token {i}, finalized={finalized}")
                if commit == "hard":
                    x[:, i] = quantise_bits(x[:, i])
                if stop is not None:
                    hit = (stop < 0) & (x[:, i] == stop_code[None]).all(-1)
                    stop = torch.where(hit, torch.full_like(stop, i), stop)
                    if bool((stop >= 0).all()):
                        finalized += 1
                        stopped = True
                        break
                with amp:
                    model.append_clean(x[:, i:i + 1], [i], cache)
                finalized += 1
                stats.clean_token_evals += 1
                stats.clean_forwards += 1
        elif order:
            # the step's finalised tokens are one contiguous run hi, hi-1, ..., lo: one causal clean forward for the
            # run (rolling/model.py clean_step), cut before the token at which every row has finalised its stop token
            hi, lo, n = order[0], order[-1], len(order)
            if hi != N - 1 - finalized or hi - lo + 1 != n:
                raise RuntimeError(f"finalisation order broken: tokens {hi}..{lo}, finalized={finalized}")
            if commit == "hard":
                x[:, lo:hi + 1] = quantise_bits(x[:, lo:hi + 1])
            n_append = n
            if stop is not None:
                eq = (x[:, lo:hi + 1].flip(1) == stop_code).all(-1)                        # [B, n], column k = hi - k
                first = torch.where(eq.any(1), eq.int().argmax(1), torch.full_like(stop, n))
                k_row = torch.where(stop >= 0, torch.full_like(stop, -1), first)            # -1: stopped earlier
                stop = torch.where((stop < 0) & (first < n), hi - first, stop)
                k_all = int(k_row.max())                                                    # one host sync per step
                if k_all < n:                                    # every row has finalised its stop token at hi - k_all
                    n_append, stopped = k_all, True
            if lo == 0 or stopped:                               # no prediction follows: nothing reads the cache
                stats.skipped_clean_tokens += n_append
            elif n_append:
                with amp:
                    model.append_clean(x[:, hi - n_append + 1:hi + 1].flip(1), list(range(hi, hi - n_append, -1)), cache)
                stats.clean_token_evals += n_append
                stats.clean_forwards += 1
            finalized += n_append + int(stopped)
        if trace_every and stats.steps % trace_every == 0:
            stats.trajectory.append((float(s), x[:min(count, 4)].clone().cpu()))
        if stopped:
            break

    if commit == "soft":                               # final-only decode (Floor's soft commitment)
        x = quantise_bits(x)
    if stop is not None:
        # every token physically after a row's stop token (canonical id below it) becomes fill_code
        after = torch.arange(N, device=device)[None, :] < stop[:, None]
        x = torch.where(after[..., None], fill_code[None, None], x)
        stats.stopped_early = stopped
        stats.finalised_tokens = finalized
    if not stopped and (finalized != N or cache.length != N - stats.skipped_clean_tokens):
        raise RuntimeError("sampling finished without finalising every token")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        if track_memory:
            stats.peak_mem_gib = torch.cuda.max_memory_allocated(device) / 2**30
    stats.wall_time_s = time.perf_counter() - t_start
    if was_training:
        model.train()
    return x, stats


def expected_nfe(schedule: RollingSchedule, method: str, substeps: int) -> int:
    return schedule.total_nfe(substeps, SOLVERS[method]["stages"])


def expected_prompted_nfe(schedule: RollingSchedule, method: str, substeps: int, prompt_len: int) -> int:
    """NFE of a ``prompt=`` run without early stopping: every step from ``t_c`` to 0 has an active answer token."""
    return int(prompted_horizon(schedule, int(prompt_len))) * int(substeps) * SOLVERS[method]["stages"]
