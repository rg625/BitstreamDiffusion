#diffusion/continuous/samplers.py
from __future__ import annotations

import math
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Optional, Tuple

import torch
from tqdm import tqdm

from utils.ecc_secded import ecc_from_cfg, ecc_chunk_len
from diffusion.continuous.logit_postprocess import _model_logits_continuous
from diffusion.continuous.guidance import (
    GOOD_C,
    GOOD_U,
    GuidanceConfig,
    GuidedDenoiser,
    GuidedPrediction,
)


def _normalize_sc_refresh_mode(mode: Optional[str]) -> str:
    mode = "refined" if mode is None else str(mode).lower()
    aliases = {
        "refined": "refined",
        "refresh": "refined",
        "full": "refined",
        "carry": "carry",
        "unrefined": "carry",
        "no_refresh": "carry",
        "no-refine": "carry",
        "null": "null",   # never update: every call sees the zero/null self-condition (memoryless closure)
    }
    if mode not in aliases:
        raise ValueError(f"Unknown sc_refresh_mode='{mode}'")
    return aliases[mode]


def _infer_model_device(model, cfg_device: str) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        pass
    try:
        return next(model.buffers()).device
    except StopIteration:
        pass
    return torch.device(cfg_device)


def logits_to_x0_hat(
    logits: torch.Tensor,
    dtype: torch.dtype,
    *,
    is_cont_tokens: bool = False,
) -> torch.Tensor:
    """
    Convert canonical logits -> probability-like x0_hat.

    Expects:
      - binary mode: logits [B,S]
      - token mode:  logits [B,S,V]
    """
    if is_cont_tokens:
        if logits.dim() != 3:
            raise ValueError(
                f"Continuous token mode expects logits [B,S,V], got {tuple(logits.shape)}"
            )
        return torch.softmax(logits.float(), dim=-1).to(dtype=dtype)

    if logits.dim() != 2:
        raise ValueError(
            f"Continuous binary mode expects logits [B,S], got {tuple(logits.shape)}"
        )
    return torch.sigmoid(logits.float()).to(dtype=dtype)


def get_score_from_logits(logits, x_t, sigma):
    """
    Binary helper kept for backward compatibility.

    Expects canonical binary logits:
      logits: [B,S]
      x_t:    [B,S]

    Interprets:
      D(x, σ) = sigmoid(logits)
      score   = (D(x, σ) - x) / σ²
    """
    if logits.dim() != 2:
        raise ValueError(f"Expected binary logits [B,S], got {tuple(logits.shape)}")
    if x_t.dim() != 2:
        raise ValueError(f"Expected binary state x_t [B,S], got {tuple(x_t.shape)}")

    if isinstance(sigma, float):
        sigma = torch.tensor(sigma, device=x_t.device, dtype=x_t.dtype)
    elif isinstance(sigma, torch.Tensor) and sigma.device != x_t.device:
        sigma = sigma.to(device=x_t.device)

    if sigma.dim() == 0:
        sigma = sigma.expand(x_t.size(0))

    sigma2 = (sigma**2).view(-1, 1).to(torch.float32)
    probs = torch.sigmoid(logits.to(torch.float32))
    return (probs - x_t.to(torch.float32)) / sigma2


# -----------------------------------------------------------------------------
# Helpers for ATI (Asymmetric Time Intervals)
# -----------------------------------------------------------------------------

def _resolve_ati_eta(cfg, ati_eta: Optional[float]) -> float:
    if ati_eta is not None:
        return max(0.0, float(ati_eta))
    ev = getattr(cfg, "evaluation", None)
    if ev is not None:
        ati_cfg = getattr(ev, "ati", None)
        if ati_cfg is not None:
            if not bool(getattr(ati_cfg, "enabled", True)):
                return 0.0
            return max(0.0, float(getattr(ati_cfg, "eta", 0.0)))
        legacy = getattr(ev, "ati_eta", None)
        if legacy is not None:
            return max(0.0, float(legacy))
    return 0.0


def _ati_shift_sigma_label(
    sigma_state: torch.Tensor,
    sigma_noisier: Optional[torch.Tensor],
    eta: float,
) -> torch.Tensor:
    """
    Local ATI label shift in log-sigma space.
    """
    if eta <= 0.0 or sigma_noisier is None:
        return sigma_state

    s = sigma_state.to(torch.float32)
    n = sigma_noisier.to(device=s.device, dtype=torch.float32)

    if torch.all(n <= s):
        return sigma_state

    log_s = torch.log(s.clamp_min(1e-20))
    log_n = torch.log(n.clamp_min(1e-20))
    sigma_eval = torch.exp(log_s + float(eta) * (log_n - log_s))
    sigma_eval = torch.maximum(sigma_eval, s)
    sigma_eval = torch.minimum(sigma_eval, n)
    return sigma_eval.to(dtype=sigma_state.dtype)


# -----------------------------------------------------------------------------
# Helpers for stochastic EDM-style churn
# -----------------------------------------------------------------------------

@dataclass
class _StochasticSamplerCfg:
    enabled: bool
    s_churn: float = 0.0
    s_noise: float = 1.0
    s_tmin: float = 0.0
    s_tmax: float = float("inf")
    window_mode: str = "deterministic"


def _clamp_prob01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def _resolve_sigma_bounds(
    cfg,
    *,
    sigma_min_override: Optional[float],
    sigma_max_override: Optional[float],
) -> tuple[float, float]:
    sigma_min = (
        float(sigma_min_override)
        if sigma_min_override is not None
        else float(cfg.diffusion.continuous.sigma_min)
    )
    sigma_max = (
        float(sigma_max_override)
        if sigma_max_override is not None
        else float(cfg.diffusion.continuous.sigma_max)
    )
    if sigma_max < sigma_min:
        sigma_max, sigma_min = sigma_min, sigma_max
    return sigma_min, sigma_max


def _compute_edm_gamma(
    sigma_cur: torch.Tensor | float,
    *,
    num_intervals: int,
    s_churn: float,
    s_tmin: float,
    s_tmax: float,
) -> float:
    """
    EDM-style gamma:
      gamma_i = min(S_churn / N, sqrt(2)-1) if sigma_i in [S_tmin, S_tmax]
                0 otherwise
    """
    s = float(sigma_cur.item()) if isinstance(sigma_cur, torch.Tensor) else float(sigma_cur)
    if s < float(s_tmin) or s > float(s_tmax):
        return 0.0
    if num_intervals <= 0:
        return 0.0
    return max(
        0.0,
        min(float(s_churn) / float(num_intervals), math.sqrt(2.0) - 1.0),
    )


def _churn_density_weights(sigmas: torch.Tensor, grid_dir, target_dir) -> list:
    """Per-step churn multipliers w_i = p_target(u_i) / p_grid(u_i), u = log sigma.

    With gamma_i = gamma * w_i (re-capped at sqrt(2)-1) the steps stay on the grid table's sigmas while
    the churn per unit log-sigma, ~ gamma * N * p(u), follows the target table instead. Both tables must
    share their sigma bins (true for the DGC tables, which copy them). Used to separate where the steps
    are from where the churn acts (env COBIT_CHURN_TABLE, read by DDIMSampler.sample).
    """
    import numpy as np

    def density(d):
        pdf = torch.load(Path(d) / "entropy_pdf.pt", map_location="cpu", weights_only=True).double().numpy()
        sig = torch.load(Path(d) / "entropy_sigmas.pt", map_location="cpu", weights_only=True).double().numpy()
        return np.log(sig), pdf / pdf.sum()

    (ug, pg), (ut, pt) = density(grid_dir), density(target_dir)
    if ug.shape != ut.shape or not np.allclose(ug, ut):
        raise ValueError(f"COBIT_CHURN_TABLE {target_dir} does not share sigma bins with {grid_dir}")
    floor = 1e-6 * pg.max()
    out = []
    for i in range(len(sigmas) - 1):
        u = math.log(max(float(sigmas[i]), 1e-12))
        a, b = np.interp(u, ug, pt), np.interp(u, ug, pg)
        out.append(float(a / max(b, floor)))
    return out


def _apply_edm_churn(
    x: torch.Tensor,
    sigma_cur: torch.Tensor,
    *,
    gamma: float,
    s_noise: float,
    generator: Optional[torch.Generator] = None,
    eps_out: Optional[list] = None,
    eps_in: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    EDM Algorithm 2:
      sigma_hat = sigma_cur * (1 + gamma)
      x_hat = x + sqrt(sigma_hat^2 - sigma_cur^2) * eps,
      eps ~ N(0, S_noise^2 I)

    `generator=None` draws from the global RNG stream (default behaviour).
    If `eps_out` is a list, the drawn (scaled) noise is appended to it.
    `eps_in` (already scaled by S_noise) replaces the draw: the JVP churn draws step i+1's noise at step i.
    """
    if gamma <= 0.0:
        return x, sigma_cur

    sigma_hat = sigma_cur * (1.0 + float(gamma))
    sigma_delta = (sigma_hat.square() - sigma_cur.square()).clamp_min(0.0).sqrt()

    if eps_in is not None:
        eps = eps_in
    elif generator is None:
        eps = torch.randn_like(x) * float(s_noise)
    else:
        eps = torch.randn(
            x.shape, generator=generator, device=x.device, dtype=x.dtype
        ) * float(s_noise)
    if eps_out is not None:
        eps_out.append(eps)
    x_hat = x + sigma_delta.to(device=x.device, dtype=x.dtype) * eps
    return x_hat, sigma_hat


def _churn_step_seed(base_seed: int, step_index: int) -> int:
    """
    Seed for the churn noise of original step `step_index`, derived only from
    (base_seed, step_index), so extra sub-steps never shift later draws.
    """
    import numpy as np

    state = np.random.SeedSequence(
        [int(base_seed) % (2**63), int(step_index), 0xC0B17]
    ).generate_state(2, dtype=np.uint32)
    return (int(state[0]) << 31 | int(state[1]) >> 1) % (2**63 - 1)


def _churn_generator(device: torch.device, base_seed: int, step_index: int) -> torch.Generator:
    g = torch.Generator(device=device)
    g.manual_seed(_churn_step_seed(base_seed, step_index))
    return g


# -----------------------------------------------------------------------------
# Covariance-shaped churn ("Can one JVP improve CoBit sampling?", Dec 2026)
# -----------------------------------------------------------------------------
# At step i, draw the NEXT step's churn noise xi now and reshape it with the posterior covariance at the current
# churned state y (sigma_hat):   y_{i+1} = mu + sqrt(h) xi + alpha * b / (2 sqrt h) * C xi,
# with mu the Euler mean, r = sigma_{i+1}/sigma_hat, b = (1-r)^2, h = S_noise^2 (sigma_hat_{i+1}^2 - sigma_{i+1}^2)
# the next churn variance, and C xi = sigma_hat^2 J_D(y) xi (one forward-mode JVP; Tweedie: Cov(Z|y) = sigma^2 J_D)
# or, for the "diag" control, p(1-p) * xi. The sqrt(h) xi term is the next step's ordinary churn (same draw), so
# alpha = 0 is the current sampler bit for bit.

@dataclass
class _JVPChurnCfg:
    kind: str = "jvp"            # jvp | diag
    alpha: float = 0.0
    sigma_lo: float = 0.0        # apply only where sigma_i in [sigma_lo, sigma_hi]
    sigma_hi: float = float("inf")
    ratio_max: float = float("inf")   # skip steps whose overshoot factor b/(4h) exceeds this


def _resolve_jvp_churn(cfg) -> Optional[_JVPChurnCfg]:
    blk = getattr(getattr(cfg, "evaluation", None), "jvp_churn", None)
    if blk is None:
        return None
    def _f(name, default):
        v = getattr(blk, name, None)
        return float(default if v is None else v)

    jc = _JVPChurnCfg(
        kind=str(getattr(blk, "kind", "jvp")).lower(),
        alpha=_f("alpha", 0.0),
        sigma_lo=_f("sigma_lo", 0.0),
        sigma_hi=_f("sigma_hi", float("inf")),
        ratio_max=_f("ratio_max", float("inf")),
    )
    if jc.kind not in ("jvp", "diag"):
        raise ValueError(f"jvp_churn.kind must be jvp | diag, got {jc.kind!r}")
    return jc if jc.alpha != 0.0 else None


def _jvp_denoise(gdn, x_state, sigma_eval, tangent, **denoise_kw):
    """(D(x), J_D(x) @ tangent) in one forward-mode pass through the guided denoiser, self-conditioning input and
    sigma held fixed. Uses the un-compiled module and the math SDPA kernel (the fused kernels have no forward-AD
    formula). Single-branch (unguided) only."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    net = gdn.model
    gdn.model = getattr(net, "_orig_mod", net)
    try:
        def f(xs):
            return gdn.denoise(xs, sigma_eval, update_sg_cache=False, **denoise_kw).D

        with sdpa_kernel(SDPBackend.MATH):
            D, JD = torch.func.jvp(f, (x_state,), (tangent.to(x_state.dtype),))
    finally:
        gdn.model = net
    return D, JD


# -----------------------------------------------------------------------------
# Helpers for posterior-temperature decoding (continuous analogue of MDLM/Duo
# low-T / S-FLM top-k=1). T<1 sharpens the per-bit Bernoulli posterior toward
# 0/1. Applied as a sigma-dependent schedule so the high-sigma exploration band
# (where churn supplies diversity) and the saturated low-sigma tail (where the
# matched filter dominates and T is inert) are left at T=1.
# -----------------------------------------------------------------------------

def _posterior_temp_at(
    sigma: float,
    *,
    temp: float,
    schedule: str,
    sigma_lo: float,
    sigma_hi: float,
) -> float:
    """
    Resolve the temperature at a given noise level.

    temp is the target/strength (the floor T<1).
      - schedule == "const":      T = temp at every sigma.
      - schedule == "sigma_ramp": T = 1.0 for sigma >= sigma_hi, T = temp for
        sigma <= sigma_lo, log-linear interpolation in between. Keeps high-sigma
        steps untempered (protects diversity) and sharpens the crystallization
        band.
    temp == 1.0 (or within 1e-8) returns 1.0 everywhere (no-op).
    """
    T = float(temp)
    if abs(T - 1.0) <= 1e-8:
        return 1.0

    schedule = str(schedule).lower()
    if schedule == "const":
        return T

    if schedule == "sigma_ramp":
        s = float(sigma)
        hi = float(sigma_hi)
        lo = float(sigma_lo)
        if hi <= lo:
            return T
        if s >= hi:
            return 1.0
        if s <= lo:
            return T
        log_s = math.log(max(s, 1e-20))
        log_hi = math.log(max(hi, 1e-20))
        log_lo = math.log(max(lo, 1e-20))
        frac = (log_hi - log_s) / (log_hi - log_lo)  # 0 at hi -> 1 at lo
        return 1.0 + frac * (T - 1.0)

    raise ValueError(f"Unknown posterior_temp_schedule='{schedule}'")


def _sigma_scalar(sigma: torch.Tensor | float) -> float:
    if isinstance(sigma, torch.Tensor):
        return float(sigma.reshape(-1)[0].item())
    return float(sigma)


# -----------------------------------------------------------------------------
# Helpers for conditional prompting + CFG
# -----------------------------------------------------------------------------

def _bits_per_unit(cfg) -> int:
    ecc = ecc_from_cfg(cfg)
    if ecc.enabled:
        return int(ecc_chunk_len(ecc))

    data = getattr(cfg, "data", object())
    bpt = getattr(data, "bits_per_token", None)
    if bpt is not None:
        return int(bpt)
    return int(getattr(data, "bits_per_char", 1))


def _get_cond_len_bits(cfg, seq_len: int, cond_len_bits_override: Optional[int] = None) -> int:
    """
    Backward-compatible prompt length in current model-space positions.

    For binary runs:
      returns bit positions.

    For token runs:
      returns token positions, because seq_len is already token length.
    """
    if cond_len_bits_override is not None:
        return max(0, min(int(cond_len_bits_override), int(seq_len)))

    cond_cfg = getattr(cfg, "cond", None)
    if cond_cfg is None or not bool(getattr(cond_cfg, "enabled", False)):
        return 0

    n_units = getattr(cond_cfg, "cond_len_tokens", None)
    if n_units is None:
        n_units = int(getattr(cond_cfg, "cond_len_chars", 0))
    else:
        n_units = int(n_units)

    repr_mode = str(getattr(getattr(cfg, "data", object()), "representation", "binary")).lower()
    if repr_mode == "tokens":
        cL = int(n_units)
    else:
        bits_per = _bits_per_unit(cfg)
        cL = int(n_units * bits_per)

    return max(0, min(cL, int(seq_len)))


def _make_null_value(
    cfg,
    device,
    dtype,
    *,
    is_cont_tokens: bool = False,
    vocab_size: int | None = None,
) -> torch.Tensor:
    cond_cfg = getattr(cfg, "cond", None)
    strategy = str(getattr(cond_cfg, "null_strategy", "half")) if cond_cfg is not None else "half"

    if is_cont_tokens:
        if strategy in {"half", "data_center"}:
            if vocab_size is None:
                raise ValueError("vocab_size required for token null value")
            dc = float(getattr(cfg.diffusion.continuous, "data_center", 1.0 / vocab_size))
            return torch.tensor(dc, device=device, dtype=dtype)
        if strategy == "zeros":
            return torch.tensor(0.0, device=device, dtype=dtype)
        if strategy == "random":
            return torch.tensor(float("nan"), device=device, dtype=dtype)
        raise ValueError(f"Unknown cfg.cond.null_strategy={strategy}")

    if strategy == "half":
        return torch.tensor(0.5, device=device, dtype=dtype)
    if strategy == "data_center":
        return torch.tensor(
            float(getattr(cfg.diffusion.continuous, "data_center", 0.5)),
            device=device,
            dtype=dtype,
        )
    if strategy == "zeros":
        return torch.tensor(0.0, device=device, dtype=dtype)
    if strategy == "random":
        return torch.tensor(float("nan"), device=device, dtype=dtype)
    raise ValueError(f"Unknown cfg.cond.null_strategy={strategy}")


def _make_null_full(
    prefix_full: torch.Tensor,
    prefix_mask: torch.Tensor,
    cfg,
    *,
    is_cont_tokens: bool = False,
    vocab_size: int = 2,
) -> torch.Tensor:
    """
    Build the unconditional/dropped-prompt prefix_full for CFG.

    Binary:
      prefix_full [B,S], prefix_mask [B,S]

    Token:
      prefix_full [B,S,V], prefix_mask [B,S]
    """
    out = prefix_full.clone()
    if not prefix_mask.any():
        return out

    cond_cfg = getattr(cfg, "cond", None)
    strategy = str(getattr(cond_cfg, "null_strategy", "half")) if cond_cfg is not None else "half"

    if is_cont_tokens:
        pm = prefix_mask.unsqueeze(-1).expand_as(prefix_full)

        if strategy == "random":
            rnd = torch.full_like(prefix_full, 1.0 / float(vocab_size))
            out[pm] = rnd[pm]
            return out

        null_val = _make_null_value(
            cfg,
            prefix_full.device,
            prefix_full.dtype,
            is_cont_tokens=True,
            vocab_size=vocab_size,
        )
        out[pm] = null_val
        return out

    if strategy == "random":
        rnd = torch.bernoulli(
            torch.full(
                prefix_full.shape,
                0.5,
                device=prefix_full.device,
                dtype=prefix_full.dtype,
            )
        )
        out[prefix_mask] = rnd[prefix_mask]
        return out

    null_val = _make_null_value(
        cfg,
        prefix_full.device,
        prefix_full.dtype,
        is_cont_tokens=False,
    )
    out[prefix_mask] = null_val
    return out


def _resolve_guidance_config(cfg, guidance_scale, guidance) -> GuidanceConfig:
    """Resolve the effective guidance policy for one `sample()` call.

    Precedence: an explicit `guidance=GuidanceConfig(...)` wins; otherwise the
    legacy scalar `guidance_scale` is promoted to a CFG-only policy; otherwise
    `cfg.evaluation.guidance_scale`. This keeps every existing caller -- which
    only ever passed `guidance_scale` -- on exactly the behaviour it had before
    guidance became pluggable.
    """
    if guidance is not None:
        if not isinstance(guidance, GuidanceConfig):
            raise TypeError(f"guidance must be a GuidanceConfig, got {type(guidance)!r}")
        if guidance_scale is not None and float(guidance_scale) != float(guidance.cfg_scale):
            raise ValueError(
                "Pass either guidance_scale or guidance=GuidanceConfig(...), not both "
                f"with different CFG weights (got guidance_scale={guidance_scale}, "
                f"guidance.cfg_scale={guidance.cfg_scale})."
            )
        return guidance
    if guidance_scale is None:
        guidance_scale = getattr(getattr(cfg, "evaluation", object()), "guidance_scale", 0.0)
    return GuidanceConfig(cfg_scale=float(guidance_scale or 0.0))


def _guard_legacy_guidance(who, cfg, guidance_scale, guidance, bad_model,
                           collect_diagnostics) -> float:
    """Accept only CFG for samplers not yet migrated to `GuidedDenoiser`.

    These paths keep their original inline CFG block, so AutoGuidance,
    Self-Guidance and the diagnostics trace are unavailable there. Failing
    loudly beats returning unguided samples that look plausible but silently
    ignored the requested policy.
    """
    if bad_model is not None:
        raise NotImplementedError(
            f"{who} does not support AutoGuidance (no bad_model path). "
            "Use DDIMSampler (sampler_kind='ddim'), the headline CoBit sampler."
        )
    if collect_diagnostics:
        raise NotImplementedError(
            f"{who} does not emit a guidance diagnostics trace; use DDIMSampler."
        )
    if guidance is not None:
        if guidance.ag_enabled or guidance.sg_enabled:
            raise NotImplementedError(
                f"{who} supports classifier-free guidance only; got "
                f"ag_scale={guidance.ag_scale}, sg_scale={guidance.sg_scale}. "
                "Use DDIMSampler (sampler_kind='ddim') for AutoGuidance / Self-Guidance."
            )
        return float(guidance.cfg_scale)
    if guidance_scale is None:
        guidance_scale = getattr(getattr(cfg, "evaluation", object()), "guidance_scale", 0.0)
    return float(guidance_scale or 0.0)


def _expand_prefix_to_batch(prefix: torch.Tensor, B: int, device, dtype) -> torch.Tensor:
    prefix = prefix.to(device=device, dtype=dtype)
    if prefix.dim() == 1:
        prefix = prefix.unsqueeze(0).expand(B, -1).contiguous()
    elif prefix.dim() == 2:
        if prefix.size(0) != B:
            raise ValueError(f"conditioning_prefix batch mismatch: got {prefix.size(0)} vs B={B}")
    else:
        raise ValueError("conditioning_prefix must have shape [cL] or [B,cL]")
    return prefix


def _clamp_prefix_(x: torch.Tensor, prefix: torch.Tensor, cL: int) -> None:
    if cL > 0:
        x[:, :cL] = prefix


def _clamp_mask_(x: torch.Tensor, full: torch.Tensor, mask: torch.Tensor) -> None:
    """
    In-place clamp:
      binary: x/full [B,S], mask [B,S]
      token:  x/full [B,S,V], mask [B,S]
    """
    if mask is None or (not bool(mask.any().item())):
        return

    if x.dim() == 3 and mask.dim() == 2:
        mask = mask.unsqueeze(-1).expand_as(x)

    x[mask] = full[mask]


def _zero_mask_(d: torch.Tensor, mask: torch.Tensor) -> None:
    if mask is None or (not bool(mask.any().item())):
        return

    if d.dim() == 3 and mask.dim() == 2:
        mask = mask.unsqueeze(-1).expand_as(d)

    d[mask] = 0.0


def _score_from_probs(
    probs: torch.Tensor,
    x_t: torch.Tensor,
    sigma: torch.Tensor,
    *,
    is_cont_tokens: bool = False,
) -> torch.Tensor:
    """
    probs:
      - binary: [B,S]
      - token:  [B,S,V]
    """
    if isinstance(sigma, float):
        sigma = torch.tensor(sigma, device=x_t.device, dtype=x_t.dtype)
    if isinstance(sigma, torch.Tensor) and sigma.device != x_t.device:
        sigma = sigma.to(device=x_t.device)
    if sigma.dim() == 0:
        sigma = sigma.expand(x_t.size(0))

    if is_cont_tokens:
        sigma2 = (sigma**2).view(-1, 1, 1).to(torch.float32)
    else:
        sigma2 = (sigma**2).view(-1, 1).to(torch.float32)

    probs_f = probs.to(torch.float32)
    x_f = x_t.to(torch.float32)
    return (probs_f - x_f) / sigma2


def _score_temp_kappa(
    sigma: torch.Tensor,
    tau: float,
    clean_var: float,
    *,
    ndim: int,
) -> torch.Tensor:
    """Track A1 local score-temperature multiplier.

        kappa(sigma) = (v + sigma^2) / (tau * v + sigma^2),   v = clean_var

    Under a locally-Gaussian clean model N(mu, v I) the marginal at noise sigma is
    N(mu, (v+sigma^2) I); sharpening the clean component to variance tau*v (tau<1)
    rescales the *available* score exactly by kappa. kappa -> 1 at high sigma (mode
    allocation untouched) and kappa -> 1/tau as sigma -> 0 (late sharpening only),
    unlike a constant logit scaling. tau == 1 => kappa == 1 (bit-identical no-op).

    Returns a float32 tensor broadcastable against a drift/score tensor of rank
    `ndim` ([B,S] binary or [B,S,V] token); sigma may be 0-dim (shared) or [B].
    """
    s2 = sigma.to(torch.float32) ** 2
    v = float(clean_var)
    kappa = (v + s2) / (float(tau) * v + s2)
    if kappa.dim() == 0:
        return kappa
    return kappa.view(*([kappa.shape[0]] + [1] * (ndim - 1)))


def _build_mask_conditioning(
    *,
    cfg,
    B: int,
    S: int,
    device: torch.device,
    conditioning_prefix_full: Optional[torch.Tensor],
    cond_prefix_mask: Optional[torch.Tensor],
    conditioning_prefix: Optional[torch.Tensor],
    cond_len_bits: Optional[int],
    is_cont_tokens: bool = False,
    vocab_size: int = 2,
) -> Tuple[bool, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Unifies legacy and new conditioning APIs.

    Returns:
      cond_enabled: bool
      prefix_full:
        - binary: [B,S]
        - token:  [B,S,V]
      prefix_mask: [B,S] bool
      null_full: same shape as prefix_full
    """

    def _to_onehot_prefix(t: torch.Tensor) -> torch.Tensor:
        if t.dim() == 3:
            if t.size(0) != B or t.size(1) != S or t.size(2) != vocab_size:
                raise ValueError(
                    f"conditioning_prefix_full must be [B,S,V]; got {tuple(t.shape)} vs {(B, S, vocab_size)}"
                )
            return t.to(device=device, dtype=torch.float32)

        if t.dim() == 1:
            if t.numel() != S:
                raise ValueError(f"conditioning_prefix_full has length {t.numel()} but expected S={S}")
            t = t.view(1, S).expand(B, S)

        elif t.dim() == 2:
            if t.size(0) != B or t.size(1) != S:
                raise ValueError(f"conditioning_prefix_full must be [B,S]; got {tuple(t.shape)}")
        else:
            raise ValueError("conditioning_prefix_full must have shape [S], [B,S], or [B,S,V]")

        return torch.nn.functional.one_hot(
            t.to(device=device, dtype=torch.long),
            num_classes=vocab_size,
        ).float()

    # ------------------------------------------------------------------
    # New API: full prefix + mask
    # ------------------------------------------------------------------
    if conditioning_prefix_full is not None or cond_prefix_mask is not None:
        if conditioning_prefix_full is None or cond_prefix_mask is None:
            raise ValueError(
                "Must provide BOTH conditioning_prefix_full and cond_prefix_mask (or neither)."
            )

        if is_cont_tokens:
            pf = _to_onehot_prefix(conditioning_prefix_full)
        else:
            pf = conditioning_prefix_full.to(device=device, dtype=torch.float32)
            if pf.dim() == 1:
                if pf.numel() != S:
                    raise ValueError(
                        f"conditioning_prefix_full has length {pf.numel()} but expected S={S}"
                    )
                pf = pf.view(1, S).expand(B, S).contiguous()
            elif pf.dim() == 2:
                if pf.size(0) != B or pf.size(1) != S:
                    raise ValueError(
                        f"conditioning_prefix_full must be [B,S]; got {tuple(pf.shape)}"
                    )
            else:
                raise ValueError(
                    "conditioning_prefix_full must have shape [S] or [B,S] in binary mode"
                )

        pm = cond_prefix_mask.to(device=device)
        if pm.dtype != torch.bool:
            pm = pm.to(torch.bool)
        if pm.dim() == 1:
            if pm.numel() != S:
                raise ValueError(f"cond_prefix_mask has length {pm.numel()} but expected S={S}")
            pm = pm.view(1, S).expand(B, S).contiguous()
        elif pm.dim() == 2:
            if pm.size(0) != B or pm.size(1) != S:
                raise ValueError(f"cond_prefix_mask must be [B,S]; got {tuple(pm.shape)}")
        else:
            raise ValueError("cond_prefix_mask must have shape [S] or [B,S]")

        cond_enabled = bool(pm.any().item())
        if not cond_enabled:
            return False, None, None, None

        null_full = _make_null_full(
            pf,
            pm,
            cfg,
            is_cont_tokens=is_cont_tokens,
            vocab_size=vocab_size,
        )
        return True, pf, pm, null_full

    # ------------------------------------------------------------------
    # Legacy API: fixed prefix length
    # ------------------------------------------------------------------
    cL = _get_cond_len_bits(cfg, S, cond_len_bits_override=cond_len_bits)
    cond_enabled = (conditioning_prefix is not None) and (cL > 0)
    if not cond_enabled:
        return False, None, None, None

    if is_cont_tokens:
        cp = conditioning_prefix.to(device=device)
        if cp.dim() == 1:
            cp = cp.view(1, cL).expand(B, cL)
        elif cp.dim() == 2:
            if cp.size(0) != B or cp.size(1) != cL:
                raise ValueError(
                    f"conditioning_prefix must be [B,cL] or [cL], got {tuple(cp.shape)}"
                )
        else:
            raise ValueError(
                "conditioning_prefix must have shape [cL] or [B,cL] in token mode"
            )

        cp_oh = torch.nn.functional.one_hot(cp.long(), num_classes=vocab_size).float()
        prefix_full = torch.full((B, S, vocab_size), 0.0, device=device, dtype=torch.float32)
        prefix_mask = torch.zeros((B, S), device=device, dtype=torch.bool)
        prefix_full[:, :cL, :] = cp_oh
        prefix_mask[:, :cL] = True
    else:
        cond_prefix = _expand_prefix_to_batch(conditioning_prefix, B, device, torch.float32)
        if cond_prefix.size(1) != cL:
            raise ValueError(
                f"conditioning_prefix has {cond_prefix.size(1)} bits but expected cL={cL}"
            )

        prefix_full = torch.zeros((B, S), device=device, dtype=torch.float32)
        prefix_mask = torch.zeros((B, S), device=device, dtype=torch.bool)
        prefix_full[:, :cL] = cond_prefix
        prefix_mask[:, :cL] = True

    null_full = _make_null_full(
        prefix_full,
        prefix_mask,
        cfg,
        is_cont_tokens=is_cont_tokens,
        vocab_size=vocab_size,
    )
    return True, prefix_full, prefix_mask, null_full

# -----------------------------------------------------------------------------
# Shared sigma-schedule provider
# -----------------------------------------------------------------------------


class SigmaSchedule:
    """
    Provides sampling sigma schedules (karras/entropic) and entropy table IO.
    """

    def __init__(self, process, cfg, device: torch.device):
        self.process = process
        self.cfg = cfg
        self.device = device
        self._dp_dgc_cache = {}   # (table, N, K, lo, hi, weight) -> (sigmas, block allocation)

    @staticmethod
    def _entropy_run_dir_from_ckpt(ckpt_path: Path) -> Path:
        return ckpt_path.parent.parent

    def _default_entropy_run_dir(self) -> Path:
        ckpt_path = Path(self.cfg.evaluation.checkpoint_path).expanduser().resolve()
        return self._entropy_run_dir_from_ckpt(ckpt_path)

    def _load_entropy_tables(
        self,
        *,
        entropy_run_dir: Optional[Path] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        if entropy_run_dir is None:
            entropy_run_dir = self._default_entropy_run_dir()
        else:
            if isinstance(entropy_run_dir, str):
                entropy_run_dir = Path(entropy_run_dir)
            else:
                try:
                    entropy_run_dir = Path(entropy_run_dir)
                except TypeError:
                    pass

        pdf_p = entropy_run_dir / "entropy_pdf.pt"
        cdf_p = entropy_run_dir / "entropy_cdf.pt"
        sig_p = entropy_run_dir / "entropy_sigmas.pt"

        if not (pdf_p.exists() and cdf_p.exists() and sig_p.exists()):
            return None, None, None

        pdf = torch.load(pdf_p, map_location=self.device, weights_only=True).to(self.device)
        cdf = torch.load(cdf_p, map_location=self.device, weights_only=True).to(self.device)
        sigs = torch.load(sig_p, map_location=self.device, weights_only=True).to(self.device)
        return pdf, cdf, sigs

    def entropy_quantile(
        self,
        q: float,
        *,
        entropy_run_dir: Optional[Path] = None,
    ) -> Optional[float]:
        """
        Return sigma at quantile q of the saved entropy CDF.
        Assumes the saved sigma table is ascending in sigma.
        """
        _, cdf, sigmas_base = self._load_entropy_tables(entropy_run_dir=entropy_run_dir)
        if cdf is None or sigmas_base is None:
            return None

        cdf = cdf.to(self.device).float().clone()
        sig = sigmas_base.to(self.device).float()

        if cdf.numel() == 0 or sig.numel() == 0:
            return None

        cdf[-1] = 1.0
        q = _clamp_prob01(q)
        q_t = torch.tensor(q, device=self.device, dtype=torch.float32)

        idx = torch.searchsorted(cdf, q_t, right=False)
        idx = idx.clamp(min=0, max=cdf.numel() - 1)

        i = int(idx.item())
        if i == 0:
            return float(sig[0].item())

        cdf_lo = cdf[i - 1]
        cdf_hi = cdf[i]
        sig_lo = sig[i - 1]
        sig_hi = sig[i]
        denom = (cdf_hi - cdf_lo).clamp_min(1e-20)
        w = (q_t - cdf_lo) / denom
        sig_q = sig_lo + w * (sig_hi - sig_lo)
        return float(sig_q.item())

    def resolve_stochastic_cfg(
        self,
        *,
        entropy_run_dir: Optional[Path] = None,
        sigma_min_override: Optional[float] = None,
        sigma_max_override: Optional[float] = None,
    ) -> _StochasticSamplerCfg:
        """
        Resolve evaluation-time stochastic sampler config.

        window_mode:
          - deterministic/off/none
          - full
          - fixed
          - entropy_cdf
        """
        ev = getattr(self.cfg, "evaluation", None)
        st = getattr(ev, "stochastic", None)

        if st is None or not bool(getattr(st, "enabled", False)):
            return _StochasticSamplerCfg(enabled=False)

        sigma_min, sigma_max = _resolve_sigma_bounds(
            self.cfg,
            sigma_min_override=sigma_min_override,
            sigma_max_override=sigma_max_override,
        )

        window_mode = str(getattr(st, "window_mode", "entropy_cdf")).lower().strip()
        fallback = str(getattr(st, "entropy_fallback", "deterministic")).lower().strip()

        s_churn = max(0.0, float(getattr(st, "s_churn", 0.0)))
        s_noise = max(0.0, float(getattr(st, "s_noise", 1.0)))

        def _finalize(lo: float, hi: float) -> _StochasticSamplerCfg:
            lo = max(sigma_min, min(float(lo), sigma_max))
            hi = max(sigma_min, min(float(hi), sigma_max))
            if hi < lo:
                lo, hi = hi, lo
            return _StochasticSamplerCfg(
                enabled=(s_churn > 0.0 and hi >= lo),
                s_churn=s_churn,
                s_noise=s_noise,
                s_tmin=lo,
                s_tmax=hi,
                window_mode=window_mode,
            )

        if window_mode in {"deterministic", "off", "none"}:
            return _StochasticSamplerCfg(enabled=False)

        if window_mode == "full":
            return _finalize(sigma_min, sigma_max)

        if window_mode == "fixed":
            lo = sigma_min if getattr(st, "s_tmin", None) is None else float(st.s_tmin)
            hi = sigma_max if getattr(st, "s_tmax", None) is None else float(st.s_tmax)
            return _finalize(lo, hi)

        if window_mode == "entropy_cdf":
            q_lo = _clamp_prob01(getattr(st, "entropy_quantile_lo", 0.10))
            q_hi = _clamp_prob01(getattr(st, "entropy_quantile_hi", 0.90))
            if q_hi < q_lo:
                q_lo, q_hi = q_hi, q_lo

            lo = self.entropy_quantile(q_lo, entropy_run_dir=entropy_run_dir)
            hi = self.entropy_quantile(q_hi, entropy_run_dir=entropy_run_dir)

            if lo is not None and hi is not None:
                return _finalize(lo, hi)

            if fallback == "full":
                return _finalize(sigma_min, sigma_max)

            if fallback == "fixed":
                lo = sigma_min if getattr(st, "s_tmin", None) is None else float(st.s_tmin)
                hi = sigma_max if getattr(st, "s_tmax", None) is None else float(st.s_tmax)
                return _finalize(lo, hi)

            return _StochasticSamplerCfg(enabled=False)

        raise ValueError(f"Unknown evaluation.stochastic.window_mode='{window_mode}'")

    def _karras_schedule(self, N: int, sigma_min: float, sigma_max: float) -> torch.Tensor:
        rho = float(getattr(self.cfg.diffusion.continuous, "rho", 7.0))
        if N < 2:
            return torch.tensor([sigma_max], device=self.device, dtype=torch.float32)
        t = torch.linspace(0.0, 1.0, N, device=self.device, dtype=torch.float32)
        inv_rho = 1.0 / rho
        smax = float(sigma_max) ** inv_rho
        smin = float(sigma_min) ** inv_rho
        sigmas = (smax + t * (smin - smax)) ** rho
        sigmas[0] = float(sigma_max)
        sigmas[-1] = float(sigma_min)
        return sigmas

    @staticmethod
    def _interp1d_monotone(x: torch.Tensor, y: torch.Tensor, xq: torch.Tensor) -> torch.Tensor:
        x0 = x[0]
        x1 = x[-1]
        xq_clamped = xq.clamp(min=x0, max=x1)
        idx = torch.searchsorted(x, xq_clamped, right=False)
        idx = idx.clamp(min=1, max=x.numel() - 1)
        x_lo = x[idx - 1]
        x_hi = x[idx]
        y_lo = y[idx - 1]
        y_hi = y[idx]
        denom = (x_hi - x_lo).clamp_min(1e-20)
        w = (xq_clamped - x_lo) / denom
        return y_lo + w * (y_hi - y_lo)

    def _inverse_cdf_sample_truncated(
        self,
        sigmas_base: torch.Tensor,
        cdf: torch.Tensor,
        *,
        N: int,
        sigma_min: float,
        sigma_max: float,
    ) -> torch.Tensor:
        sig = sigmas_base.to(self.device).float()
        F = cdf.to(self.device).float()

        if sig.numel() < 2:
            out = torch.full((N,), float(sigma_max), device=self.device, dtype=torch.float32)
            out[-1] = float(sigma_min)
            return out

        table_min = float(sig[0].item())
        table_max = float(sig[-1].item())
        sigma_min_eff = float(max(sigma_min, table_min))
        sigma_max_eff = float(min(sigma_max, table_max))

        if sigma_min_eff > sigma_max_eff:
            val = float(max(min(sigma_max, table_max), table_min))
            out = torch.full((N,), val, device=self.device, dtype=torch.float32)
            out[-1] = val
            return out

        s_min_t = torch.tensor(sigma_min_eff, device=self.device, dtype=torch.float32)
        s_max_t = torch.tensor(sigma_max_eff, device=self.device, dtype=torch.float32)
        F_min = self._interp1d_monotone(sig, F, s_min_t)
        F_max = self._interp1d_monotone(sig, F, s_max_t)

        if float((F_max - F_min).abs().item()) < 1e-12:
            lo = torch.log(torch.tensor(sigma_min_eff, device=self.device))
            hi = torch.log(torch.tensor(sigma_max_eff, device=self.device))
            s_fwd = torch.exp(torch.linspace(lo, hi, N, device=self.device, dtype=torch.float32))
            s = torch.flip(s_fwd, dims=[0])
            s[0] = sigma_max_eff
            s[-1] = sigma_min_eff
            return s

        u = torch.linspace(0.0, 1.0, N, device=self.device, dtype=torch.float32)
        u = F_min + u * (F_max - F_min)
        u = u.clamp(min=F[0].item(), max=1.0 - 1e-7)

        idx = torch.searchsorted(F, u, right=False).clamp(min=1, max=F.numel() - 1)
        F_lo = F[idx - 1]
        F_hi = F[idx]
        s_lo = sig[idx - 1]
        s_hi = sig[idx]
        denom = (F_hi - F_lo).clamp_min(1e-20)
        w = (u - F_lo) / denom
        sig_forward = s_lo + w * (s_hi - s_lo)
        sig_forward[0] = sigma_min_eff
        sig_forward[-1] = sigma_max_eff
        sigmas = torch.flip(sig_forward, dims=[0])
        sigmas[0] = sigma_max_eff
        sigmas[-1] = sigma_min_eff
        return sigmas

    def prepare(
        self,
        *,
        schedule: Optional[str] = None,
        num_steps: Optional[int] = None,
        entropic_blend_alpha: Optional[float] = None,
        entropy_run_dir: Optional[Path] = None,
        sigma_min_override: Optional[float] = None,
        sigma_max_override: Optional[float] = None,
    ) -> torch.Tensor:
        schedule_name = schedule if schedule is not None else getattr(
            self.cfg.evaluation, "schedule", "karras"
        )
        schedule_name = str(schedule_name).lower()
        N = int(
            num_steps
            if num_steps is not None
            else getattr(self.cfg.evaluation, "num_sampling_steps", 400)
        )

        sigma_max = (
            float(sigma_max_override)
            if sigma_max_override is not None
            else float(self.cfg.diffusion.continuous.sigma_max)
        )
        sigma_min = (
            float(sigma_min_override)
            if sigma_min_override is not None
            else float(self.cfg.diffusion.continuous.sigma_min)
        )

        if sigma_max < sigma_min:
            sigma_max, sigma_min = sigma_min, sigma_max

        if schedule_name == "karras":
            return self._karras_schedule(N, sigma_min=sigma_min, sigma_max=sigma_max)

        if schedule_name == "grid_file":
            # A precomputed grid (scripts/dgc/build_gamma_grid.py): npz with one array per interval count, "N<k>",
            # descending, N + 1 points. num_steps points here = num_steps - 1 intervals (the sampler convention).
            import numpy as np

            path = getattr(getattr(self.cfg, "evaluation", None), "grid_file", None)
            if not path:
                raise ValueError("schedule 'grid_file' needs cfg.evaluation.grid_file")
            key = f"N{N - 1}"
            with np.load(path) as z:
                if key not in z.files:
                    raise KeyError(f"{path} has no grid for {N - 1} intervals (has {sorted(z.files)})")
                s = np.asarray(z[key], dtype=np.float64)
            if len(s) != N or not np.all(np.diff(s) < 0):
                raise ValueError(f"{path}:{key} must hold {N} strictly descending sigmas")
            return torch.tensor(s, device=self.device, dtype=torch.float32)

        if schedule_name == "dp_dgc":
            # Finite-NFE DGC: same table (a DGC table), same endpoints as "entropic", but the block allocation
            # solves the discrete problem (diffusion/continuous/dp_dgc.py) instead of inverse-CDF sampling.
            from diffusion.continuous.dp_dgc import dp_dgc_sigmas

            pdf, cdf, sigmas_base = self._load_entropy_tables(entropy_run_dir=entropy_run_dir)
            if pdf is None or cdf is None or sigmas_base is None:
                raise FileNotFoundError(f"dp_dgc schedule needs entropy tables in {entropy_run_dir}")
            sig = sigmas_base.double().cpu().numpy()
            F = cdf.double().cpu().numpy().copy()
            F[-1] = 1.0
            lo, hi = max(sigma_min, float(sig[0])), min(sigma_max, float(sig[-1]))
            ev = getattr(self.cfg, "evaluation", None)
            K = int(getattr(ev, "dp_dgc_blocks", 8))
            weight = str(getattr(ev, "dp_dgc_weight", "increment"))
            key = (str(entropy_run_dir), N, K, lo, hi, weight)
            if key not in self._dp_dgc_cache:
                self._dp_dgc_cache[key] = dp_dgc_sigmas(sig, F, N, lo, hi, K, pdf=pdf.double().cpu().numpy(),
                                                        weight=weight)
                print(f"[dp_dgc] N={N} K={K} G={weight} sigma {hi:.4g}->{lo:.4g} allocation (high sigma first) "
                      f"{self._dp_dgc_cache[key][1]}", flush=True)
            return torch.tensor(self._dp_dgc_cache[key][0], device=self.device, dtype=torch.float32)

        if schedule_name == "entropic":
            _, cdf, sigmas_base = self._load_entropy_tables(entropy_run_dir=entropy_run_dir)
            if cdf is None or sigmas_base is None:
                resolved_dir = entropy_run_dir if entropy_run_dir is not None else self._default_entropy_run_dir()
                raise FileNotFoundError(
                    "Entropic schedule was requested but the entropy tables "
                    "(entropy_pdf.pt, entropy_cdf.pt, entropy_sigmas.pt) are missing.\n"
                    f"Looked in: {resolved_dir}\n"
                    "The released LM1B and OWT eval configs point at "
                    "assets/entropy_tables/<dataset>/, which ships with the repo. "
                    "If you moved or deleted those files, see the README section "
                    "'Entropic schedule artefacts' for download/restore instructions."
                )

            cdf = cdf.to(self.device).clone().float()
            cdf[-1] = 1.0
            sigmas_base = sigmas_base.to(self.device).float()

            sigmas = self._inverse_cdf_sample_truncated(
                sigmas_base,
                cdf,
                N=N,
                sigma_min=sigma_min,
                sigma_max=sigma_max,
            )

            blend = float(
                entropic_blend_alpha
                if entropic_blend_alpha is not None
                else getattr(self.cfg.evaluation, "entropic_blend_alpha", 0.0)
            )
            if blend > 0:
                karras = self._karras_schedule(
                    N,
                    sigma_min=sigma_min,
                    sigma_max=sigma_max,
                ).to(dtype=sigmas.dtype)
                sigmas = (1.0 - blend) * sigmas + blend * karras
            return sigmas

        return self._karras_schedule(N, sigma_min=sigma_min, sigma_max=sigma_max)

    def entropic_substep_sigmas(
        self,
        sigmas: torch.Tensor,
        step_index: int,
        num_substeps: int,
        *,
        entropy_run_dir: Optional[Path] = None,
        sigma_min_override: Optional[float] = None,
        sigma_max_override: Optional[float] = None,
    ) -> torch.Tensor:
        """
        Split original step `step_index` (sigmas[i] -> sigmas[i+1]) of an
        entropic grid into `num_substeps` sub-steps spaced evenly in
        entropy-CDF quantile. Returns K+1 sigmas whose endpoints are exactly
        sigmas[i] and sigmas[i+1].

        The quantile grid is rebuilt with the same formulas as
        `_inverse_cdf_sample_truncated`; interior points are inverted with
        the same piecewise-linear interpolation.
        """
        K = int(num_substeps)
        i = int(step_index)
        if K <= 1:
            return sigmas[i : i + 2]

        _, cdf, sigmas_base = self._load_entropy_tables(entropy_run_dir=entropy_run_dir)
        if cdf is None or sigmas_base is None:
            raise FileNotFoundError("entropic_substep_sigmas requires the entropy tables.")

        F = cdf.to(self.device).clone().float()
        F[-1] = 1.0
        sig = sigmas_base.to(self.device).float()

        sigma_min, sigma_max = _resolve_sigma_bounds(
            self.cfg,
            sigma_min_override=sigma_min_override,
            sigma_max_override=sigma_max_override,
        )
        sigma_min_eff = float(max(sigma_min, float(sig[0].item())))
        sigma_max_eff = float(min(sigma_max, float(sig[-1].item())))
        s_min_t = torch.tensor(sigma_min_eff, device=self.device, dtype=torch.float32)
        s_max_t = torch.tensor(sigma_max_eff, device=self.device, dtype=torch.float32)
        F_min = self._interp1d_monotone(sig, F, s_min_t)
        F_max = self._interp1d_monotone(sig, F, s_max_t)
        if float((F_max - F_min).abs().item()) < 1e-12:
            raise ValueError("Degenerate entropy CDF range; sub-steps undefined.")

        N = int(sigmas.numel())
        u = torch.linspace(0.0, 1.0, N, device=self.device, dtype=torch.float32)
        u = F_min + u * (F_max - F_min)
        u = u.clamp(min=F[0].item(), max=1.0 - 1e-7)
        u_desc = torch.flip(u, dims=[0])  # aligned with the descending sigma grid

        frac = torch.arange(1, K, device=self.device, dtype=torch.float32) / float(K)
        u_sub = u_desc[i] + frac * (u_desc[i + 1] - u_desc[i])

        idx = torch.searchsorted(F, u_sub, right=False).clamp(min=1, max=F.numel() - 1)
        F_lo, F_hi = F[idx - 1], F[idx]
        s_lo, s_hi = sig[idx - 1], sig[idx]
        w = (u_sub - F_lo) / (F_hi - F_lo).clamp_min(1e-20)
        interior = s_lo + w * (s_hi - s_lo)

        out = torch.empty(K + 1, device=sigmas.device, dtype=sigmas.dtype)
        out[0] = sigmas[i]
        out[1:K] = interior.to(device=sigmas.device, dtype=sigmas.dtype)
        out[K] = sigmas[i + 1]
        return out


# -----------------------------------------------------------------------------
# Heun sampler
# -----------------------------------------------------------------------------

class HeunSampler:
    """
    Second-order ODE solver with:
      - centering fix
      - prompt conditioning
      - CFG via fused 2B batching
      - configurable self-conditioning refresh mode
      - ATI support
      - EDM stochastic churn support
      - continuous binary and continuous one-hot token support
    """

    def __init__(self, model, forward_process, cfg):
        self.model = model
        self.process = forward_process
        self.cfg = cfg
        self.device = _infer_model_device(model, cfg.device)
        self.sigmas = SigmaSchedule(self.process, self.cfg, self.device)
        self.sc_enabled = bool(getattr(self.cfg.model, "self_condition", False))
        self.data_center = float(getattr(self.cfg.diffusion.continuous, "data_center", 0.5))

        self.repr_mode = str(getattr(cfg.data, "representation", "binary")).lower()
        self.is_cont_tokens = (self.repr_mode == "tokens")
        self.vocab_size = int(getattr(cfg.data, "vocab_size", 1)) if self.is_cont_tokens else 1

    @torch.no_grad()
    def sample(
        self,
        num_samples: int,
        seq_len: int,
        *,
        conditioning_prefix_full: Optional[torch.Tensor] = None,
        cond_prefix_mask: Optional[torch.Tensor] = None,
        conditioning_prefix: Optional[torch.Tensor] = None,
        cond_len_bits: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        guidance: Optional[GuidanceConfig] = None,
        bad_model=None,
        collect_diagnostics: bool = False,
        schedule: Optional[str] = None,
        num_steps: Optional[int] = None,
        entropic_blend_alpha: Optional[float] = None,
        entropy_run_dir: Optional[Path] = None,
        sigma_min_override: Optional[float] = None,
        sigma_max_override: Optional[float] = None,
        sc_refresh_mode: str = "refined",
        ati_eta: Optional[float] = None,
        return_probs: bool = False,
        progress: bool = True,
    ):
        sc_refresh_mode = _normalize_sc_refresh_mode(sc_refresh_mode)
        ati_eta = _resolve_ati_eta(self.cfg, ati_eta)

        B = int(num_samples)
        S = int(seq_len)

        sigmas = self.sigmas.prepare(
            schedule=schedule,
            num_steps=num_steps,
            entropic_blend_alpha=entropic_blend_alpha,
            entropy_run_dir=entropy_run_dir,
            sigma_min_override=sigma_min_override,
            sigma_max_override=sigma_max_override,
        )
        stoch_cfg = self.sigmas.resolve_stochastic_cfg(
            entropy_run_dir=entropy_run_dir,
            sigma_min_override=sigma_min_override,
            sigma_max_override=sigma_max_override,
        )
        sigma0 = sigmas[0]

        cond_enabled, prefix_full, prefix_mask, null_full = _build_mask_conditioning(
            cfg=self.cfg,
            B=B,
            S=S,
            device=self.device,
            conditioning_prefix_full=conditioning_prefix_full,
            cond_prefix_mask=cond_prefix_mask,
            conditioning_prefix=conditioning_prefix,
            cond_len_bits=cond_len_bits,
            is_cont_tokens=self.is_cont_tokens,
            vocab_size=self.vocab_size,
        )

        # HeunSampler still runs the legacy inline CFG block. It is a 2nd-order
        # ablation path, not the headline `ddim_entropic` sampler, so it has not
        # been migrated to GuidedDenoiser. Refuse anything it cannot honour
        # rather than silently ignoring the policy.
        guidance_scale = _guard_legacy_guidance(
            "HeunSampler", self.cfg, guidance_scale, guidance, bad_model, collect_diagnostics,
        )
        use_cfg = bool(cond_enabled and (guidance_scale > 0.0))

        if self.is_cont_tokens:
            x = torch.randn(B, S, self.vocab_size, device=self.device, dtype=torch.float32) * sigma0
        else:
            x = torch.randn(B, S, device=self.device, dtype=torch.float32) * sigma0
        x = x + self.data_center

        if cond_enabled:
            _clamp_mask_(x, prefix_full, prefix_mask)

        if self.sc_enabled:
            if use_cfg:
                x0_hat_c = torch.zeros_like(x)
                x0_hat_u = torch.zeros_like(x)
                _clamp_mask_(x0_hat_c, prefix_full, prefix_mask)
                _clamp_mask_(x0_hat_u, null_full, prefix_mask)
            else:
                x0_hat = torch.zeros_like(x)
                if cond_enabled:
                    _clamp_mask_(x0_hat, prefix_full, prefix_mask)
        else:
            x0_hat_c = x0_hat_u = None
            x0_hat = None

        indices = range(len(sigmas) - 1)
        if progress:
            indices = tqdm(indices, desc="Heun Sampler", leave=False)

        for i in indices:
            sigma_cur, sigma_next = sigmas[i], sigmas[i + 1]
            sigma_prev = sigmas[i - 1] if i > 0 else None

            if cond_enabled:
                _clamp_mask_(x, prefix_full, prefix_mask)

            # ------------------------------------------------------------
            # Optional EDM-style stochastic churn:
            # move from (x, sigma_cur) to (x_state, sigma_state=sigma_hat),
            # then evaluate the denoiser at that perturbed state.
            # ------------------------------------------------------------
            gamma_i = _compute_edm_gamma(
                sigma_cur,
                num_intervals=max(1, len(sigmas) - 1),
                s_churn=stoch_cfg.s_churn,
                s_tmin=stoch_cfg.s_tmin,
                s_tmax=stoch_cfg.s_tmax,
            ) if stoch_cfg.enabled else 0.0

            x_state, sigma_state = _apply_edm_churn(
                x,
                sigma_cur,
                gamma=gamma_i,
                s_noise=stoch_cfg.s_noise,
            )

            if cond_enabled:
                _clamp_mask_(x_state, prefix_full, prefix_mask)

            sigma_eval_cur = _ati_shift_sigma_label(sigma_state, sigma_prev, ati_eta)
            sigma_eval_next = _ati_shift_sigma_label(sigma_next, sigma_state, ati_eta)
            h = sigma_next - sigma_state

            # ------------------------------------------------------------
            # 1) Evaluate at (x_state, sigma_state)
            # ------------------------------------------------------------
            if use_cfg:
                x_cat = torch.cat([x_state, x_state], dim=0)
                sig_cat = sigma_eval_cur.expand(2 * B)

                _clamp_mask_(x_cat[:B], prefix_full, prefix_mask)
                _clamp_mask_(x_cat[B:], null_full, prefix_mask)

                if self.sc_enabled:
                    cond_cat = torch.cat([x0_hat_c, x0_hat_u], dim=0)
                    _clamp_mask_(cond_cat[:B], prefix_full, prefix_mask)
                    _clamp_mask_(cond_cat[B:], null_full, prefix_mask)
                else:
                    cond_cat = torch.zeros_like(x_cat)

                logits_cat = _model_logits_continuous(self.model, self.cfg, x_cat, sig_cat, cond_cat)
                probs_c = logits_to_x0_hat(
                    logits_cat[:B],
                    dtype=x.dtype,
                    is_cont_tokens=self.is_cont_tokens,
                )
                probs_u = logits_to_x0_hat(
                    logits_cat[B:],
                    dtype=x.dtype,
                    is_cont_tokens=self.is_cont_tokens,
                )

                _clamp_mask_(probs_c, prefix_full, prefix_mask)
                _clamp_mask_(probs_u, null_full, prefix_mask)

                probs_g = probs_u + guidance_scale * (probs_c - probs_u)
                _clamp_mask_(probs_g, prefix_full, prefix_mask)

                score_cur = _score_from_probs(
                    probs_g,
                    x_state,
                    sigma_state,
                    is_cont_tokens=self.is_cont_tokens,
                )
                d_cur = -sigma_state * score_cur
                _zero_mask_(d_cur, prefix_mask)

                if self.sc_enabled:
                    x0_hat_cur_c = probs_c
                    x0_hat_cur_u = probs_u

            else:
                sig_B = sigma_eval_cur.expand(B)
                cond_in = x0_hat if self.sc_enabled else torch.zeros_like(x_state)

                if cond_enabled:
                    _clamp_mask_(x_state, prefix_full, prefix_mask)
                    if self.sc_enabled:
                        _clamp_mask_(cond_in, prefix_full, prefix_mask)

                logits = _model_logits_continuous(self.model, self.cfg, x_state, sig_B, cond_in)
                probs = logits_to_x0_hat(
                    logits,
                    dtype=x.dtype,
                    is_cont_tokens=self.is_cont_tokens,
                )

                if cond_enabled:
                    _clamp_mask_(probs, prefix_full, prefix_mask)

                score_cur = _score_from_probs(
                    probs,
                    x_state,
                    sigma_state,
                    is_cont_tokens=self.is_cont_tokens,
                )
                d_cur = -sigma_state * score_cur
                _zero_mask_(d_cur, prefix_mask)

                if self.sc_enabled:
                    x0_hat_cur = probs

            x_pred = x_state + h * d_cur
            if cond_enabled:
                _clamp_mask_(x_pred, prefix_full, prefix_mask)

            # ------------------------------------------------------------
            # 2) Evaluate at (x_pred, sigma_next)
            # ------------------------------------------------------------
            if use_cfg:
                x_pred_cat = torch.cat([x_pred, x_pred], dim=0)
                sig_next_cat = sigma_eval_next.expand(2 * B)

                _clamp_mask_(x_pred_cat[:B], prefix_full, prefix_mask)
                _clamp_mask_(x_pred_cat[B:], null_full, prefix_mask)

                if self.sc_enabled:
                    cond2_cat = torch.cat([x0_hat_cur_c, x0_hat_cur_u], dim=0)
                    _clamp_mask_(cond2_cat[:B], prefix_full, prefix_mask)
                    _clamp_mask_(cond2_cat[B:], null_full, prefix_mask)
                else:
                    cond2_cat = torch.zeros_like(x_pred_cat)

                logits2_cat = _model_logits_continuous(
                    self.model,
                    self.cfg,
                    x_pred_cat,
                    sig_next_cat,
                    cond2_cat,
                )
                probs2_c = logits_to_x0_hat(
                    logits2_cat[:B],
                    dtype=x.dtype,
                    is_cont_tokens=self.is_cont_tokens,
                )
                probs2_u = logits_to_x0_hat(
                    logits2_cat[B:],
                    dtype=x.dtype,
                    is_cont_tokens=self.is_cont_tokens,
                )

                _clamp_mask_(probs2_c, prefix_full, prefix_mask)
                _clamp_mask_(probs2_u, null_full, prefix_mask)

                probs2_g = probs2_u + guidance_scale * (probs2_c - probs2_u)
                _clamp_mask_(probs2_g, prefix_full, prefix_mask)

                score_next = _score_from_probs(
                    probs2_g,
                    x_pred,
                    sigma_next,
                    is_cont_tokens=self.is_cont_tokens,
                )
                d_next = -sigma_next * score_next
                _zero_mask_(d_next, prefix_mask)

            else:
                sig_next_B = sigma_eval_next.expand(B)
                cond2 = x0_hat_cur if self.sc_enabled else torch.zeros_like(x_pred)

                if cond_enabled:
                    _clamp_mask_(x_pred, prefix_full, prefix_mask)
                    if self.sc_enabled:
                        _clamp_mask_(cond2, prefix_full, prefix_mask)

                logits2 = _model_logits_continuous(self.model, self.cfg, x_pred, sig_next_B, cond2)
                probs2 = logits_to_x0_hat(
                    logits2,
                    dtype=x.dtype,
                    is_cont_tokens=self.is_cont_tokens,
                )

                if cond_enabled:
                    _clamp_mask_(probs2, prefix_full, prefix_mask)

                score_next = _score_from_probs(
                    probs2,
                    x_pred,
                    sigma_next,
                    is_cont_tokens=self.is_cont_tokens,
                )
                d_next = -sigma_next * score_next
                _zero_mask_(d_next, prefix_mask)

            x = x_state + 0.5 * h * (d_cur + d_next)
            if cond_enabled:
                _clamp_mask_(x, prefix_full, prefix_mask)

            # ------------------------------------------------------------
            # 3) SC refresh
            # ------------------------------------------------------------
            if self.sc_enabled:
                if use_cfg:
                    if sc_refresh_mode == "refined":
                        x_ref_cat = torch.cat([x, x], dim=0)
                        sig_ref_cat = sigma_eval_next.expand(2 * B)

                        _clamp_mask_(x_ref_cat[:B], prefix_full, prefix_mask)
                        _clamp_mask_(x_ref_cat[B:], null_full, prefix_mask)

                        cond_ref_cat = torch.cat([x0_hat_cur_c, x0_hat_cur_u], dim=0)
                        _clamp_mask_(cond_ref_cat[:B], prefix_full, prefix_mask)
                        _clamp_mask_(cond_ref_cat[B:], null_full, prefix_mask)

                        logits_ref_cat = _model_logits_continuous(
                            self.model,
                            self.cfg,
                            x_ref_cat,
                            sig_ref_cat,
                            cond_ref_cat,
                        )
                        x0_hat_c = logits_to_x0_hat(
                            logits_ref_cat[:B],
                            dtype=x.dtype,
                            is_cont_tokens=self.is_cont_tokens,
                        )
                        x0_hat_u = logits_to_x0_hat(
                            logits_ref_cat[B:],
                            dtype=x.dtype,
                            is_cont_tokens=self.is_cont_tokens,
                        )
                        _clamp_mask_(x0_hat_c, prefix_full, prefix_mask)
                        _clamp_mask_(x0_hat_u, null_full, prefix_mask)
                    else:
                        x0_hat_c = x0_hat_cur_c
                        x0_hat_u = x0_hat_cur_u
                else:
                    if sc_refresh_mode == "refined":
                        sig_ref_B = sigma_eval_next.expand(B)
                        logits_ref = _model_logits_continuous(
                            self.model,
                            self.cfg,
                            x,
                            sig_ref_B,
                            x0_hat_cur,
                        )
                        x0_hat = logits_to_x0_hat(
                            logits_ref,
                            dtype=x.dtype,
                            is_cont_tokens=self.is_cont_tokens,
                        )
                        if cond_enabled:
                            _clamp_mask_(x0_hat, prefix_full, prefix_mask)
                    else:
                        x0_hat = x0_hat_cur

        # ------------------------------------------------------------
        # Final denoised probabilities
        # ------------------------------------------------------------
        # Keep the existing public return_probs contract unchanged:
        #   - binary: returns (x, probs [B,S])
        #   - tokens: returns (x, probs [B,S,V])
        if return_probs:
            sigma_final = _ati_shift_sigma_label(
                sigmas[-1],
                sigmas[-2] if len(sigmas) > 1 else None,
                ati_eta,
            )

            if use_cfg:
                x_cat = torch.cat([x, x], dim=0)
                sig_cat = sigma_final.expand(2 * B)

                _clamp_mask_(x_cat[:B], prefix_full, prefix_mask)
                _clamp_mask_(x_cat[B:], null_full, prefix_mask)

                if self.sc_enabled:
                    cond_cat = torch.cat([x0_hat_c, x0_hat_u], dim=0)
                else:
                    cond_cat = torch.zeros_like(x_cat)

                _clamp_mask_(cond_cat[:B], prefix_full, prefix_mask)
                _clamp_mask_(cond_cat[B:], null_full, prefix_mask)

                logits_cat = _model_logits_continuous(
                    self.model,
                    self.cfg,
                    x_cat,
                    sig_cat,
                    cond_cat,
                )

                probs_c = logits_to_x0_hat(
                    logits_cat[:B],
                    dtype=x.dtype,
                    is_cont_tokens=self.is_cont_tokens,
                )
                probs_u = logits_to_x0_hat(
                    logits_cat[B:],
                    dtype=x.dtype,
                    is_cont_tokens=self.is_cont_tokens,
                )

                _clamp_mask_(probs_c, prefix_full, prefix_mask)
                _clamp_mask_(probs_u, null_full, prefix_mask)

                probs_g = probs_u + guidance_scale * (probs_c - probs_u)
                _clamp_mask_(probs_g, prefix_full, prefix_mask)

                return x, probs_g

            sig_B = sigma_final.expand(B)
            cond_in = x0_hat if self.sc_enabled else torch.zeros_like(x)

            logits = _model_logits_continuous(
                self.model,
                self.cfg,
                x,
                sig_B,
                cond_in,
            )

            probs = logits_to_x0_hat(
                logits,
                dtype=x.dtype,
                is_cont_tokens=self.is_cont_tokens,
            )

            if cond_enabled:
                _clamp_mask_(probs, prefix_full, prefix_mask)

            return x, probs

        # ------------------------------------------------------------
        # Token-only generation fix:
        # decode tokens from the final denoised categorical distribution,
        # not from the noisy continuous state x.
        # ------------------------------------------------------------
        if self.is_cont_tokens:
            sigma_final = _ati_shift_sigma_label(
                sigmas[-1],
                sigmas[-2] if len(sigmas) > 1 else None,
                ati_eta,
            )

            if use_cfg:
                x_cat = torch.cat([x, x], dim=0)
                sig_cat = sigma_final.expand(2 * B)

                _clamp_mask_(x_cat[:B], prefix_full, prefix_mask)
                _clamp_mask_(x_cat[B:], null_full, prefix_mask)

                if self.sc_enabled:
                    cond_cat = torch.cat([x0_hat_c, x0_hat_u], dim=0)
                else:
                    cond_cat = torch.zeros_like(x_cat)

                _clamp_mask_(cond_cat[:B], prefix_full, prefix_mask)
                _clamp_mask_(cond_cat[B:], null_full, prefix_mask)

                logits_cat = _model_logits_continuous(
                    self.model,
                    self.cfg,
                    x_cat,
                    sig_cat,
                    cond_cat,
                )

                probs_c = logits_to_x0_hat(
                    logits_cat[:B],
                    dtype=x.dtype,
                    is_cont_tokens=True,
                )
                probs_u = logits_to_x0_hat(
                    logits_cat[B:],
                    dtype=x.dtype,
                    is_cont_tokens=True,
                )

                _clamp_mask_(probs_c, prefix_full, prefix_mask)
                _clamp_mask_(probs_u, null_full, prefix_mask)

                probs_out = probs_u + guidance_scale * (probs_c - probs_u)
                _clamp_mask_(probs_out, prefix_full, prefix_mask)

            else:
                sig_B = sigma_final.expand(B)
                cond_in = x0_hat if self.sc_enabled else torch.zeros_like(x)

                if cond_enabled and self.sc_enabled:
                    _clamp_mask_(cond_in, prefix_full, prefix_mask)

                logits = _model_logits_continuous(
                    self.model,
                    self.cfg,
                    x,
                    sig_B,
                    cond_in,
                )

                probs_out = logits_to_x0_hat(
                    logits,
                    dtype=x.dtype,
                    is_cont_tokens=True,
                )

                if cond_enabled:
                    _clamp_mask_(probs_out, prefix_full, prefix_mask)

            if probs_out.dim() != 3:
                raise RuntimeError(
                    f"Expected final continuous-token probabilities [B,S,V], "
                    f"got {tuple(probs_out.shape)}"
                )

            return probs_out.argmax(dim=-1)

        # Binary branch unchanged: return the final continuous state.
        return x


# -----------------------------------------------------------------------------
# DDIM sampler
# -----------------------------------------------------------------------------

class DDIMSampler:
    """
    First-order ODE sampler (Euler/DDIM-style) with:
      - centering fix
      - prompt conditioning
      - CFG via fused 2B batching
      - configurable self-conditioning refresh mode
      - ATI support
      - EDM stochastic churn support
      - continuous binary and continuous one-hot token support
    """

    def _integrate_step(
        self,
        x_state: torch.Tensor,
        h: torch.Tensor,
        d_cur: torch.Tensor,
        *,
        sigma_cur: torch.Tensor,
        sigma_next: torch.Tensor,
        prefix_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """First-order probability-flow (DDIM/Euler) update: x_{i+1} = x_i + h·d_i.

        Factored out so reverse-SDE subclasses (EulerMaruyamaSampler) can inject
        a LambdaProfile-gated Langevin term WITHOUT touching the shared
        denoise/SC/CFG machinery in `sample`. Base implementation is
        behavior-preserving (guarded by the DDIM regression / Gate 0).
        """
        return x_state + h * d_cur

    def __init__(self, model, forward_process, cfg):
        self.model = model
        self.process = forward_process
        self.cfg = cfg
        self.device = _infer_model_device(model, cfg.device)
        self.sigmas = SigmaSchedule(self.process, self.cfg, self.device)
        self.sc_enabled = bool(getattr(self.cfg.model, "self_condition", False))

        data_center = 0.5
        try:
            data_center = float(
                getattr(getattr(self.cfg.diffusion, "continuous", object()), "data_center", 0.5)
            )
        except Exception:
            data_center = 0.5
        self.data_center = float(data_center)

        self.repr_mode = str(getattr(cfg.data, "representation", "binary")).lower()
        self.is_cont_tokens = (self.repr_mode == "tokens")
        self.vocab_size = int(getattr(cfg.data, "vocab_size", 1)) if self.is_cont_tokens else 1
        self.bits_per_token = int(getattr(cfg.data, "bits_per_token", 16))
        self._codebook_cache = {}

    def _get_codebook(self, vocab_size):
        """Valid-codeword matrix C [V, bits_per_token] (MSB-first), cached on device."""
        key = int(vocab_size)
        C = self._codebook_cache.get(key)
        if C is None:
            from data.task_codec import token_ids_to_bits
            # [V,1] -> [V, bits_per_token]: each id maps to its own codeword row.
            ids = torch.arange(key, device=self.device).unsqueeze(-1)
            C = token_ids_to_bits(ids, self.bits_per_token).to(device=self.device, dtype=torch.float32)
            self._codebook_cache[key] = C
        return C

    @staticmethod
    def _snapshot_state(i, sigmas, x, sc_state, branches) -> Dict[str, Any]:
        """Loop state at the start of original step i (before churn).

        `x0_hat` (and `x0_hat_c` / `x0_hat_u` under CFG) are the self-conditioning
        estimates of the good-model branches; `sc` keeps every branch by key.
        """

        def _c(t):
            return None if t is None else t.detach().clone()

        sc = {b: _c(sc_state.get(b)) for b in branches}
        state: Dict[str, Any] = dict(
            i=int(i),
            x=_c(x),
            x0_hat=sc.get(GOOD_C),
            x0_hat_c=sc.get(GOOD_C) if GOOD_U in sc else None,
            x0_hat_u=sc.get(GOOD_U),
            sc=sc,
            sigmas=_c(sigmas),
            cpu_rng=torch.get_rng_state(),
        )
        if x.device.type == "cuda":
            state["cuda_rng"] = torch.cuda.get_rng_state(x.device)
        return state

    @torch.no_grad()
    def sample(
        self,
        num_samples: int,
        seq_len: int,
        *,
        conditioning_prefix_full: Optional[torch.Tensor] = None,
        cond_prefix_mask: Optional[torch.Tensor] = None,
        conditioning_prefix: Optional[torch.Tensor] = None,
        cond_len_bits: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        guidance: Optional[GuidanceConfig] = None,
        bad_model=None,
        collect_diagnostics: bool = False,
        per_problem_diagnostics: bool = False,
        schedule: Optional[str] = None,
        num_steps: Optional[int] = None,
        entropic_blend_alpha: Optional[float] = None,
        entropy_run_dir: Optional[Path] = None,
        sigma_min_override: Optional[float] = None,
        sigma_max_override: Optional[float] = None,
        sc_refresh_mode: str = "refined",
        ati_eta: Optional[float] = None,
        return_probs: bool = False,
        progress: bool = True,
        posterior_temp: float = 1.0,
        posterior_temp_target: str = "learned",
        posterior_temp_schedule: str = "const",
        posterior_temp_sigma_lo: float = 0.1,
        posterior_temp_sigma_hi: float = 4.0,
        posterior_temp_space: str = "bit",
        codeword_vocab_size: Optional[int] = None,
        codeword_topk: Optional[int] = None,
        score_temp_tau: float = 1.0,
        score_temp_clean_var: float = 0.25,
        score_temp_mode: str = "local",
        score_temp_final: str = "sharpened",
        churn_noise_seed: Optional[int] = None,
        save_states_at: Optional[Iterable[int]] = None,
        state_hook: Optional[Callable[[Dict[str, Any]], None]] = None,
        init_state: Optional[Dict[str, Any]] = None,
        segment_overrides: Optional[Dict[int, Dict[str, Any]]] = None,
        segment_len: int = 32,
        step_callback: Optional[Callable[..., None]] = None,
    ):
        sc_refresh_mode = _normalize_sc_refresh_mode(sc_refresh_mode)
        ati_eta = _resolve_ati_eta(self.cfg, ati_eta)

        # Score-level temperature, applied to the drift only; the base posterior
        # probs/x0_hat is left untouched for self-conditioning, decoding, and
        # entropy diagnostics. tau == 1.0 is a bit-identical no-op in both modes.
        #   "local"  (Track A1): kappa(sigma) sharpens the locally-Gaussian clean
        #            posterior to variance tau*v -- ~1 at high sigma, 1/tau as
        #            sigma -> 0.
        #   "global" (Sigma / CDCD score temperature): constant 1/tau at every
        #            sigma, i.e. D_tau = x + (D - x)/tau. With CFG the mix comes
        #            first, so the drift is -sigma [s_u + w (s_c - s_u)] / tau.
        score_temp_tau = float(score_temp_tau)
        if score_temp_tau <= 0.0:
            raise ValueError(f"score_temp_tau must be > 0, got {score_temp_tau}")
        score_temp_mode = str(score_temp_mode).lower()
        if score_temp_mode not in ("local", "global"):
            raise ValueError(f"Unknown score_temp_mode='{score_temp_mode}'")
        apply_score_temp = abs(score_temp_tau - 1.0) > 1e-8
        # "unsharpened": the last integration step (onto sigma_min, the readout) uses the
        # untempered drift. On the entropic grid that step covers ~99% of the remaining
        # sigma, so a sharpened drift overshoots the denoiser output by ~1/tau and, after
        # churn has re-noised the state, flips decided bits (docs: sampler maths note).
        score_temp_final = str(score_temp_final).lower()
        if score_temp_final not in ("sharpened", "unsharpened"):
            raise ValueError(f"Unknown score_temp_final='{score_temp_final}'")

        def _temp_at(sigma_val) -> float:
            return _posterior_temp_at(
                _sigma_scalar(sigma_val),
                temp=float(posterior_temp),
                schedule=posterior_temp_schedule,
                sigma_lo=float(posterior_temp_sigma_lo),
                sigma_hi=float(posterior_temp_sigma_hi),
            )

        # Joint valid-codeword (token-space) sharpening context, built once.
        pt_ctx = None
        if str(posterior_temp_space).lower() == "token" and not self.is_cont_tokens:
            if codeword_vocab_size is None:
                raise ValueError(
                    "posterior_temp_space='token' requires codeword_vocab_size "
                    "(the number of valid token codes)."
                )
            pt_ctx = {
                "space": "token",
                "codebook": self._get_codebook(int(codeword_vocab_size)),
                "topk": codeword_topk,
            }

        B = int(num_samples)
        S = int(seq_len)

        sigmas = self.sigmas.prepare(
            schedule=schedule,
            num_steps=num_steps,
            entropic_blend_alpha=entropic_blend_alpha,
            entropy_run_dir=entropy_run_dir,
            sigma_min_override=sigma_min_override,
            sigma_max_override=sigma_max_override,
        )
        stoch_cfg = self.sigmas.resolve_stochastic_cfg(
            entropy_run_dir=entropy_run_dir,
            sigma_min_override=sigma_min_override,
            sigma_max_override=sigma_max_override,
        )
        sigma0 = sigmas[0]

        cond_enabled, prefix_full, prefix_mask, null_full = _build_mask_conditioning(
            cfg=self.cfg,
            B=B,
            S=S,
            device=self.device,
            conditioning_prefix_full=conditioning_prefix_full,
            cond_prefix_mask=cond_prefix_mask,
            conditioning_prefix=conditioning_prefix,
            cond_len_bits=cond_len_bits,
            is_cont_tokens=self.is_cont_tokens,
            vocab_size=self.vocab_size,
        )

        gcfg = _resolve_guidance_config(self.cfg, guidance_scale, guidance)
        gdn = GuidedDenoiser(
            self.model, self.cfg, gcfg,
            bad_model=bad_model,
            is_cont_tokens=self.is_cont_tokens,
            collect_diagnostics=bool(collect_diagnostics),
            # Self-guidance evaluates at a HIGHER noise level; cap it at this
            # trajectory's own top sigma so the shifted call stays inside the
            # range the model was trained on.
            sigma_hi_cap=float(sigma0),
        )
        gdn.per_problem_diagnostics = bool(per_problem_diagnostics)
        gdn.reset()
        sc_state = gdn.make_self_cond_state(cond_enabled)
        branches = gdn.branches(cond_enabled)
        guidance_trace = [] if collect_diagnostics else None

        if init_state is None:
            if self.is_cont_tokens:
                x = torch.randn(B, S, self.vocab_size, device=self.device, dtype=torch.float32) * sigma0
            else:
                x = torch.randn(B, S, device=self.device, dtype=torch.float32) * sigma0
            x = x + self.data_center
        else:
            x = init_state["x"].to(device=self.device, dtype=torch.float32).clone()

        if cond_enabled:
            _clamp_mask_(x, prefix_full, prefix_mask)

        # Self-conditioning starts from zeros, prompt-clamped per branch (the
        # unconditional branch clamps to the null prefix, never the true one).
        if self.sc_enabled:
            for _b in branches:
                _z = torch.zeros_like(x)
                if cond_enabled:
                    _clamp_mask_(_z, null_full if _b[1] == "u" else prefix_full, prefix_mask)
                sc_state.set(_b, _z)

        if init_state is not None:
            saved_sigmas = init_state.get("sigmas", None)
            if saved_sigmas is not None and not torch.equal(
                saved_sigmas.to(device=sigmas.device, dtype=sigmas.dtype), sigmas
            ):
                raise ValueError("init_state was saved with a different sigma grid.")
            start_index = int(init_state["i"])

            # Restore per-branch self-conditioning: the full `sc` dict when the
            # snapshot has one, else the legacy x0_hat / x0_hat_c / x0_hat_u keys.
            saved_sc = init_state.get("sc", None)
            if saved_sc is None:
                use_cfg_keys = GOOD_U in branches
                saved_sc = {
                    GOOD_C: init_state.get("x0_hat_c" if use_cfg_keys else "x0_hat", None),
                    GOOD_U: init_state.get("x0_hat_u", None),
                }
            for _b in branches:
                t = saved_sc.get(_b, None)
                if t is not None:
                    sc_state.set(_b, t.to(device=self.device, dtype=x.dtype).clone())

            if churn_noise_seed is None:
                # Legacy global-stream churn: resume the RNG where it was.
                if init_state.get("cpu_rng", None) is not None:
                    torch.set_rng_state(init_state["cpu_rng"])
                if self.device.type == "cuda" and init_state.get("cuda_rng", None) is not None:
                    torch.cuda.set_rng_state(init_state["cuda_rng"], self.device)
        else:
            start_index = 0

        churn_w = None
        churn_table = os.environ.get("COBIT_CHURN_TABLE")
        if churn_table and stoch_cfg.enabled:
            grid_dir = entropy_run_dir if entropy_run_dir is not None else self.sigmas._default_entropy_run_dir()
            churn_w = _churn_density_weights(sigmas, grid_dir, churn_table)
            g0 = min(stoch_cfg.s_churn / max(1, len(sigmas) - 1), math.sqrt(2.0) - 1.0)
            cap = math.sqrt(2.0) - 1.0
            print(f"[churn] steps from {grid_dir}, churn density from {churn_table}: sum(gamma_i) "
                  f"{g0 * len(churn_w):.2f} -> {sum(min(g0 * w, cap) for w in churn_w):.2f}, "
                  f"{sum(g0 * w > cap for w in churn_w)}/{len(churn_w)} steps capped", flush=True)

        n_intervals = max(1, len(sigmas) - 1)
        seg_len = max(1, int(segment_len))
        overrides = {int(s): dict(v) for s, v in (segment_overrides or {}).items()}
        save_at = set(int(s) for s in (save_states_at or []))

        # Covariance-shaped churn (see _JVPChurnCfg). jc_pending carries step i+1's churn draw and correction.
        jc = _resolve_jvp_churn(self.cfg)
        jc_pending = None
        self.jvp_churn_stats = None
        if jc is not None:
            if self.is_cont_tokens or len(branches) > 1 or overrides or apply_score_temp:
                raise NotImplementedError(
                    "jvp_churn supports binary bits, unguided sampling, no segment overrides, no score temperature")
            if not stoch_cfg.enabled:
                raise ValueError("jvp_churn reshapes the next churn draw, so it needs EDM churn enabled")
            self.jvp_churn_stats = dict(kind=jc.kind, alpha=jc.alpha, applied=0, skipped=0)

        def _gamma_at(j: int) -> float:   # step j's churn, as the k == 0 branch below computes it
            g = _compute_edm_gamma(
                sigmas[j], num_intervals=n_intervals, s_churn=stoch_cfg.s_churn,
                s_tmin=stoch_cfg.s_tmin, s_tmax=stoch_cfg.s_tmax,
            ) if stoch_cfg.enabled else 0.0
            if churn_w is not None and g > 0.0:
                g = min(g * churn_w[j], math.sqrt(2.0) - 1.0)
            return g

        indices = range(start_index, len(sigmas) - 1)
        if progress:
            indices = tqdm(indices, desc="DDIM Sampler", leave=False)

        for i in indices:
            if state_hook is not None and i in save_at:
                state_hook(self._snapshot_state(i, sigmas, x, sc_state, branches))

            ov = overrides.get(i // seg_len) if overrides else None
            n_sub = max(1, int(ov.get("substeps", 1) or 1)) if ov else 1
            gamma_override = ov.get("gamma", None) if ov else None
            # extra self-conditioning refreshes per (sub-)step: x0_hat <- D(x, sigma_next, x0_hat),
            # same sigma path, x unchanged by the refresh itself (+n_sc_extra NFE per step)
            n_sc_extra = max(0, int(ov.get("sc_refresh", 0) or 0)) if ov else 0
            if n_sc_extra and len(branches) > 1:
                raise NotImplementedError("sc_refresh override is not implemented for guided sampling")
            if n_sc_extra and not self.sc_enabled:
                raise ValueError("sc_refresh override requires a self-conditioned model")

            # Sub-steps (refine) are spaced evenly in entropy-CDF quantile
            # inside the original step; n_sub == 1 is the original step.
            sub_sigmas = None
            if n_sub > 1:
                sub_sigmas = self.sigmas.entropic_substep_sigmas(
                    sigmas,
                    i,
                    n_sub,
                    entropy_run_dir=entropy_run_dir,
                    sigma_min_override=sigma_min_override,
                    sigma_max_override=sigma_max_override,
                )

            for k in range(n_sub):
                if sub_sigmas is None:
                    sigma_cur, sigma_next = sigmas[i], sigmas[i + 1]
                    sigma_prev = sigmas[i - 1] if i > 0 else None
                else:
                    sigma_cur, sigma_next = sub_sigmas[k], sub_sigmas[k + 1]
                    if k == 0:
                        sigma_prev = sigmas[i - 1] if i > 0 else None
                    else:
                        sigma_prev = sub_sigmas[k - 1]

                if cond_enabled:
                    _clamp_mask_(x, prefix_full, prefix_mask)

                # ------------------------------------------------------------
                # Optional EDM-style stochastic churn before the denoiser call.
                # Applied once per original step, at its first sub-step.
                # ------------------------------------------------------------
                if k == 0:
                    gamma_i = _compute_edm_gamma(
                        sigma_cur,
                        num_intervals=n_intervals,
                        s_churn=stoch_cfg.s_churn,
                        s_tmin=stoch_cfg.s_tmin,
                        s_tmax=stoch_cfg.s_tmax,
                    ) if stoch_cfg.enabled else 0.0
                    if churn_w is not None and gamma_i > 0.0:
                        gamma_i = min(gamma_i * churn_w[i], math.sqrt(2.0) - 1.0)
                    if gamma_override is not None:
                        gamma_i = max(0.0, min(float(gamma_override), math.sqrt(2.0) - 1.0))
                else:
                    gamma_i = 0.0

                churn_gen = (
                    _churn_generator(x.device, churn_noise_seed, i)
                    if (churn_noise_seed is not None and gamma_i > 0.0)
                    else None
                )
                eps_list = [] if step_callback is not None else None

                # JVP churn: this step's churn reuses the draw made at step i-1 and adds its correction.
                jc_eps, jc_corr = None, None
                if jc_pending is not None and jc_pending[0] == i and k == 0:
                    _, jc_eps, jc_corr = jc_pending
                    jc_pending = None

                x_state, sigma_state = _apply_edm_churn(
                    x,
                    sigma_cur,
                    gamma=gamma_i,
                    s_noise=stoch_cfg.s_noise,
                    generator=churn_gen,
                    eps_out=eps_list,
                    eps_in=jc_eps,
                )
                if jc_corr is not None:
                    x_state = x_state + jc_corr

                if cond_enabled:
                    _clamp_mask_(x_state, prefix_full, prefix_mask)

                sigma_eval_cur = _ati_shift_sigma_label(sigma_state, sigma_prev, ati_eta)
                sigma_eval_next = _ati_shift_sigma_label(sigma_next, sigma_state, ati_eta)
                h = sigma_next - sigma_state

                # JVP churn: draw step i+1's churn noise now (the same RNG position as drawing it at step i+1, since
                # nothing in between consumes randomness) and decide whether to correct it.
                jc_draw = None
                if jc is not None and i + 1 < len(sigmas) - 1:
                    g_n = _gamma_at(i + 1)
                    if g_n > 0.0:
                        s_n = sigmas[i + 1]
                        sqrt_hn = float(stoch_cfg.s_noise) * float(
                            ((s_n * (1.0 + g_n)).square() - s_n.square()).clamp_min(0.0).sqrt())
                        b_n = (1.0 - float(sigma_next / sigma_state)) ** 2
                        if (sqrt_hn > 0.0 and jc.sigma_lo <= float(sigma_cur) <= jc.sigma_hi
                                and b_n / (4.0 * sqrt_hn ** 2) <= jc.ratio_max):
                            gen_n = (_churn_generator(x.device, churn_noise_seed, i + 1)
                                     if churn_noise_seed is not None else None)
                            eps_n = (torch.randn_like(x) if gen_n is None else torch.randn(
                                x.shape, generator=gen_n, device=x.device, dtype=x.dtype)) * float(stoch_cfg.s_noise)
                            jc_draw = (eps_n, jc.alpha * b_n / (2.0 * sqrt_hn))
                            self.jvp_churn_stats["applied"] += 1
                        else:
                            self.jvp_churn_stats["skipped"] += 1

                # ------------------------------------------------------------
                # Evaluate at (x_state, sigma_state) under the guidance policy.
                # All CFG / AutoGuidance / Self-Guidance algebra lives in
                # diffusion.continuous.guidance; this loop only consumes the
                # guided posterior mean.
                # ------------------------------------------------------------
                den_kw = dict(
                    sc=sc_state,
                    prefix_full=prefix_full, prefix_mask=prefix_mask, null_full=null_full,
                    cond_enabled=cond_enabled,
                    posterior_temp=_temp_at(sigma_eval_cur),
                    posterior_temp_target=posterior_temp_target,
                    pt_ctx=pt_ctx,
                )
                if jc_draw is not None and jc.kind == "jvp":
                    xi = jc_draw[0] / float(stoch_cfg.s_noise)
                    D_j, JD = _jvp_denoise(gdn, x_state, sigma_eval_cur, xi, **den_kw)
                    pred = GuidedPrediction(D=D_j, D_branches={branches[0]: D_j})
                    cxi = sigma_state.to(JD.dtype).square() * JD            # C xi = sigma_hat^2 J_D xi
                else:
                    pred = gdn.denoise(x_state, sigma_eval_cur, **den_kw)
                    if jc_draw is not None:                                   # diag control: C ~ diag p(1-p)
                        p_ = pred.D.to(torch.float32)
                        cxi = p_ * (1.0 - p_) * (jc_draw[0] / float(stoch_cfg.s_noise))
                if jc_draw is not None:
                    corr = (jc_draw[1] * cxi).to(x.dtype)
                    _zero_mask_(corr, prefix_mask)
                    jc_pending = (i + 1, jc_draw[0], corr)
                if guidance_trace is not None:
                    guidance_trace.append({"step": int(i), **pred.diagnostics})

                score_cur = _score_from_probs(
                    pred.D, x_state, sigma_state, is_cont_tokens=self.is_cont_tokens,
                )
                d_cur = -sigma_state * score_cur
                _zero_mask_(d_cur, prefix_mask)
                is_last = (i == len(sigmas) - 2) and (k == n_sub - 1)
                if apply_score_temp and not (is_last and score_temp_final == "unsharpened"):
                    if score_temp_mode == "global":
                        d_cur = d_cur / score_temp_tau
                    else:
                        d_cur = d_cur * _score_temp_kappa(
                            sigma_state, score_temp_tau, score_temp_clean_var, ndim=d_cur.dim()
                        )

                x = self._integrate_step(
                    x_state, h, d_cur,
                    sigma_cur=sigma_state, sigma_next=sigma_next, prefix_mask=prefix_mask,
                )
                if cond_enabled:
                    _clamp_mask_(x, prefix_full, prefix_mask)

                # Self-conditioning carry. Each branch keeps its OWN estimate; the
                # "refined" mode re-evaluates at sigma_next using this step's
                # per-branch predictions as the model input (never the guided
                # mixture, which is not any single model's belief).
                if self.sc_enabled and sc_refresh_mode != "null":
                    if sc_refresh_mode == "refined":
                        sc_in = gdn.make_self_cond_state(cond_enabled)
                        for _b in branches:
                            sc_in.set(_b, pred.D_branches[_b])
                        pred_ref = gdn.denoise(
                            x, sigma_eval_next,
                            sc=sc_in,
                            prefix_full=prefix_full, prefix_mask=prefix_mask, null_full=null_full,
                            cond_enabled=cond_enabled,
                            posterior_temp=_temp_at(sigma_eval_next),
                            posterior_temp_target=posterior_temp_target,
                            pt_ctx=pt_ctx,
                            update_sg_cache=False,
                        )
                        for _b in branches:
                            sc_state.set(_b, pred_ref.D_branches[_b])
                    else:
                        for _b in branches:
                            sc_state.set(_b, pred.D_branches[_b])

                for _ in range(n_sc_extra):
                    pred_ref = gdn.denoise(
                        x, sigma_eval_next,
                        sc=sc_state,
                        prefix_full=prefix_full, prefix_mask=prefix_mask, null_full=null_full,
                        cond_enabled=cond_enabled,
                        posterior_temp=_temp_at(sigma_eval_next),
                        posterior_temp_target=posterior_temp_target,
                        pt_ctx=pt_ctx,
                        update_sg_cache=False,
                    )
                    for _b in branches:
                        sc_state.set(_b, pred_ref.D_branches[_b])

                if step_callback is not None:
                    step_callback(
                        i=i, sub=k, n_sub=n_sub, final=False,
                        sigma=sigma_state, sigma_next=sigma_next, gamma=gamma_i,
                        D=pred.D, x=x,
                        eps=(eps_list[0] if eps_list else None),
                    )

        if state_hook is not None and (len(sigmas) - 1) in save_at:
            state_hook(self._snapshot_state(len(sigmas) - 1, sigmas, x, sc_state, branches))
        if progress and self.jvp_churn_stats is not None:
            print(f"[jvp_churn] {self.jvp_churn_stats}", flush=True)

        # ------------------------------------------------------------
        # Final denoised probabilities
        # ------------------------------------------------------------
        # Public return contract is unchanged:
        #   - return_probs: (x, probs)  binary [B,S] / tokens [B,S,V]
        #   - tokens:       argmax of the final categorical posterior
        #   - binary:       the final continuous state x
        if return_probs or self.is_cont_tokens:
            sigma_final = _ati_shift_sigma_label(
                sigmas[-1],
                sigmas[-2] if len(sigmas) > 1 else None,
                ati_eta,
            )
            pred_final = gdn.denoise(
                x, sigma_final,
                sc=sc_state,
                prefix_full=prefix_full, prefix_mask=prefix_mask, null_full=null_full,
                cond_enabled=cond_enabled,
                posterior_temp=_temp_at(sigma_final),
                posterior_temp_target=posterior_temp_target,
                pt_ctx=pt_ctx,
                update_sg_cache=False,
            )
            probs_out = pred_final.D
            if guidance_trace is not None:
                guidance_trace.append({"step": "final", **pred_final.diagnostics})

            if step_callback is not None:
                step_callback(
                    i=len(sigmas) - 1, sub=0, n_sub=1, final=True,
                    sigma=sigma_final, sigma_next=None, gamma=0.0,
                    D=probs_out, x=x, eps=None,
                )

            if return_probs:
                if collect_diagnostics:
                    return x, probs_out, guidance_trace
                return x, probs_out

            if probs_out.dim() != 3:
                raise RuntimeError(
                    f"Expected final continuous-token probabilities [B,S,V], "
                    f"got {tuple(probs_out.shape)}"
                )
            return probs_out.argmax(dim=-1)

        # Binary branch unchanged: return the final continuous state.
        if collect_diagnostics:
            return x, guidance_trace
        return x

class AncestralSampler(DDIMSampler):
    """Variance-exploding ancestral (DDPM-style) sampler.

    Each step draws x_next from the exact Gaussian bridge q(x_next | x, x0 = D) of the
    VE process with the denoiser's prediction D plugged in:

        x_next = D + rho^2 (x - D) + sigma_next * sqrt(1 - rho^2) * z,   rho = sigma_next / sigma

    It is the exact one-step solution of the reverse SDE with lambda = 1 (the standard
    reverse-time SDE) for a constant D, the VE analogue of DDPM. Compared with EDM churn
    it injects noise in proportion to the step instead of inflating sigma by (1 + gamma)
    on every step, so its per-step gain towards D is 1 - rho^2 (~2 Delta sigma / sigma)
    rather than ~gamma / (1 + gamma), which keeps score temperature stable down to much
    smaller tau (docs/pdf_reports/sampler_math.pdf). D is recovered from the drift the shared loop
    hands over, D = x - sigma * d, so guidance and score temperature apply unchanged.
    EDM churn is refused: the bridge already supplies the stochasticity.
    """

    def _integrate_step(self, x_state, h, d_cur, *, sigma_cur, sigma_next, prefix_mask):
        def _b(s):
            s = torch.as_tensor(s, device=x_state.device, dtype=torch.float32)
            return s.view(*([s.shape[0]] + [1] * (x_state.dim() - 1))) if s.dim() == 1 else s
        sc, sn = _b(sigma_cur), _b(sigma_next)
        D = x_state.float() - sc * d_cur.float()
        rho2 = (sn / sc).clamp(0.0, 1.0) ** 2
        z = torch.randn_like(x_state, dtype=torch.float32)
        if prefix_mask is not None:
            _zero_mask_(z, prefix_mask)
        out = D + rho2 * (x_state.float() - D) + sn * (1.0 - rho2).clamp_min(0.0).sqrt() * z
        return out.to(x_state.dtype)

    @torch.no_grad()
    def sample(self, *args, **kwargs):
        st = getattr(getattr(self.cfg, "evaluation", object()), "stochastic", None)
        if st is not None and bool(getattr(st, "enabled", False)) and float(getattr(st, "s_churn", 0.0)) > 0.0:
            raise RuntimeError("AncestralSampler does not support EDM churn; run it with --sampler deterministic.")
        return super().sample(*args, **kwargs)


class EulerLambdaSampler(DDIMSampler):
    """Literal Euler update of the generalised reverse VE SDE with lambda_i = gamma * sigma_i / Delta_i.

        x_next = x + (1 + lambda_i) sigma_i Delta_i (D - x) / sigma_i^2 + sqrt(2 lambda_i sigma_i Delta_i) z

    (euler_dgc_derivation.pdf Eq. 2.2-2.4): the score is evaluated BEFORE any noise is added, so this is a different
    finite-step kernel from EDM churn followed by denoising; gamma is the per-interval churn it stands in for
    (cfg.evaluation.euler_gamma), or, with cfg.evaluation.euler_S, gamma = S / N for the N intervals of each call (the
    fixed-S theory sweep). The noise std reduces to sigma_i * sqrt(2 gamma). EDM churn is refused.
    """

    def __init__(self, model, forward_process, cfg, *, gamma: Optional[float] = None):
        super().__init__(model, forward_process, cfg)
        ev = getattr(cfg, "evaluation", object())
        g = gamma if gamma is not None else getattr(ev, "euler_gamma", None)
        S = None if gamma is not None else getattr(ev, "euler_S", None)
        if (g is None) == (S is None):
            raise ValueError("EulerLambdaSampler needs exactly one of euler_gamma or euler_S")
        if float(g if S is None else S) < 0:
            raise ValueError(f"EulerLambdaSampler needs euler_gamma / euler_S >= 0, got {g if S is None else S}")
        self.S = None if S is None else float(S)
        self.gamma = 0.0 if g is None else float(g)

    def _integrate_step(self, x_state, h, d_cur, *, sigma_cur, sigma_next, prefix_mask):
        delta = (sigma_cur - sigma_next).clamp_min(1e-12)
        lam = self.gamma * sigma_cur / delta
        x_det = x_state + h * (1.0 + lam) * d_cur
        if self.gamma == 0.0:
            return x_det
        z = torch.randn_like(x_state)
        if prefix_mask is not None:
            _zero_mask_(z, prefix_mask)
        return x_det + (2.0 * lam * sigma_cur * delta).clamp_min(0.0).sqrt() * z

    @torch.no_grad()
    def sample(self, *args, **kwargs):
        st = getattr(getattr(self.cfg, "evaluation", object()), "stochastic", None)
        if st is not None and bool(getattr(st, "enabled", False)) and float(getattr(st, "s_churn", 0.0)) > 0.0:
            raise RuntimeError("EulerLambdaSampler owns its stochasticity (euler_gamma); disable EDM churn.")
        if self.S is not None:
            n = kwargs.get("num_steps")
            if n is None or int(n) < 2:
                raise ValueError("euler_S needs an explicit num_steps >= 2 to set gamma = S / intervals")
            self.gamma = self.S / (int(n) - 1)
        return super().sample(*args, **kwargs)


class EulerMaruyamaSampler(DDIMSampler):
    """Explicit entropy-gated reverse-SDE sampler (Euler-Maruyama).

    Reverse SDE (see docs/EM_PC_SAMPLER_PLAN.md and the entropy-gated-SDE note):
        dx = (1 + lambda(sigma)) * sigma * s_theta dr + sqrt(2 lambda sigma) dW_r
    Discretized (codebase h/d convention, h = sigma_next - sigma_cur < 0,
    d = -sigma * score, Delta = sigma_cur - sigma_next > 0):
        x_det = x + h * (1 + lambda) * d
        x_new = x_det + sqrt(2 * lambda * sigma_cur * Delta) * z,  z ~ N(0, I)

    Reuses DDIMSampler's denoise / self-conditioning / CFG / prefix-clamp
    machinery verbatim and overrides ONLY the per-step integrator. Stochasticity
    is owned entirely by the LambdaProfile; EDM-style churn is refused. With
    lambda_zero == 0 the integrator returns x + h*d and makes NO randn call, so
    the sampler is bit-identical to deterministic DDIM (Gate 1).
    """

    def __init__(
        self,
        model,
        forward_process,
        cfg,
        *,
        lambda_profile_name: str = "entropy_rate",
        lambda_zero: float = 0.0,
        lambda_profile_normalize: str = "peak",
        em_step_gamma_cap: Optional[float] = 1.0,
    ):
        super().__init__(model, forward_process, cfg)
        if float(lambda_zero) < 0.0:
            raise ValueError(f"lambda_zero must be >= 0, got {lambda_zero}")
        self.lambda_profile_name = str(lambda_profile_name)
        self.lambda_zero = float(lambda_zero)
        self.lambda_profile_normalize = str(lambda_profile_normalize)
        # Per-step stability clamp on the effective churn gamma_step = lam*Delta/sigma.
        # None disables it (raw, unstable). Default 1.0 bounds the per-step injected
        # noise to <= sqrt(2)*sigma, which fixes the low-sigma-tail blow-up (where the
        # entropic inverse-CDF grid is sparse, Delta-sigma >> sigma/(N*p_log), so the
        # raw sqrt(2*lam*sigma*Delta) injects multiple-sigma kicks on the final
        # bit-resolving steps) while leaving the bulk (gamma_step=lambda_0/N) untouched
        # and still allowing above-EDM-cap bulk churn.
        self.em_step_gamma_cap = None if em_step_gamma_cap is None else float(em_step_gamma_cap)
        self._current_profile = None

    def _build_profile(self, entropy_run_dir):
        from diffusion.continuous.lambda_profiles import (
            FlatLambdaProfile,
            make_lambda_profile,
        )
        name = self.lambda_profile_name.lower().strip()
        if self.lambda_zero <= 0.0 or name in {"flat", "constant"}:
            return FlatLambdaProfile(lambda_zero=self.lambda_zero)
        if entropy_run_dir is None:
            entropy_run_dir = self.sigmas._default_entropy_run_dir()
        return make_lambda_profile(
            self.lambda_profile_name,
            lambda_zero=self.lambda_zero,
            entropy_run_dir=entropy_run_dir,
            device=self.device,
            normalize=self.lambda_profile_normalize,
        )

    def _integrate_step(
        self,
        x_state,
        h,
        d_cur,
        *,
        sigma_cur,
        sigma_next,
        prefix_mask,
    ):
        # Determinism gate: no profile eval, no randn -> identical to DDIM PF step.
        if self.lambda_zero == 0.0:
            return x_state + h * d_cur
        lam = self._current_profile.evaluate(sigma_cur, state=x_state)
        delta_i = (sigma_cur - sigma_next).clamp_min(0.0)
        # Per-step stability clamp: bound effective churn gamma_step = lam*Delta/sigma
        # <= em_step_gamma_cap. Applied to BOTH the Langevin drift and the noise so the
        # step stays a consistent Langevin update. Fixes the low-sigma-tail over-noising
        # (sparse entropic grid -> huge Delta-sigma -> multi-sigma kicks) without
        # touching the bulk (gamma_step=lambda_0/N) or capping above-cap bulk churn.
        if self.em_step_gamma_cap is not None:
            lam_cap = self.em_step_gamma_cap * sigma_cur / delta_i.clamp_min(1e-12)
            lam = torch.minimum(lam, lam_cap)
        x_det = x_state + h * (1.0 + lam) * d_cur
        z = torch.randn_like(x_state)
        if prefix_mask is not None:
            _zero_mask_(z, prefix_mask)
        sigma_noise = (2.0 * lam * sigma_cur * delta_i).clamp_min(0.0).sqrt()
        return x_det + sigma_noise * z

    @torch.no_grad()
    def sample(self, *args, entropy_run_dir=None, **kwargs):
        st = getattr(getattr(self.cfg, "evaluation", object()), "stochastic", None)
        if st is not None and bool(getattr(st, "enabled", False)) and float(getattr(st, "s_churn", 0.0)) > 0.0:
            raise RuntimeError(
                "EulerMaruyamaSampler does not support EDM-style churn. "
                "Set cfg.evaluation.stochastic.enabled=False / s_churn=0; "
                "stochasticity is controlled by lambda_zero / the LambdaProfile."
            )
        self._current_profile = self._build_profile(entropy_run_dir)
        try:
            return super().sample(*args, entropy_run_dir=entropy_run_dir, **kwargs)
        finally:
            self._current_profile = None


class PredictorCorrectorSampler(DDIMSampler):
    """PF-ODE predictor + LambdaProfile-gated Langevin corrector (entropy-gated SDE).

    Per step sigma_i -> sigma_{i+1} (h = sigma_next - sigma_cur < 0,
    Delta = sigma_cur - sigma_next > 0):

      Predictor (PF-ODE Euler at sigma_i, guided score with weight w):
        score_p = (D_pred - x)/sigma_i^2 ; x_tilde = x + h*(-sigma_i*score_p)
      Corrector (Langevin at sigma_{i+1}, gated by lambda):
        eta = lambda * sigma_{i+1} * Delta
        x_new = x_tilde + eta*score_c + sqrt(2*eta)*z

    Guidance modes (constructor `guidance_mode`):
      - 'predictor_only' (default, the entropy-gated-SDE-correct CFG): the
        PREDICTOR uses the guided score s_u + w(s_c - s_u); the CORRECTOR uses
        the plain CONDITIONAL score (w_corr = 1.0). This removes the (1+lambda)
        amplification of the guidance term that naive guide-everywhere CFG
        suffers under stochastic sampling, while keeping guidance on transport.
      - 'all': both predictor and corrector use the guided score (naive CFG).

    Asymmetry only engages when w > 1 (actual guidance); for w in {0,1} both
    calls coincide. Stochasticity is owned by the LambdaProfile; EDM churn is
    refused. lambda_zero=0 => corrector adds nothing (no randn) => deterministic
    PF predictor (NOT bit-identical to DDIM when self-conditioning is on, since
    PC carries the corrector's sigma_next estimate as SC).
    """

    def __init__(
        self,
        model,
        forward_process,
        cfg,
        *,
        lambda_profile_name: str = "entropy_rate",
        lambda_zero: float = 0.0,
        lambda_profile_normalize: str = "peak",
        corrector_step_rule: str = "em_match",
        guidance_mode: str = "predictor_only",
    ):
        super().__init__(model, forward_process, cfg)
        if float(lambda_zero) < 0.0:
            raise ValueError(f"lambda_zero must be >= 0, got {lambda_zero}")
        if corrector_step_rule not in ("em_match", "sigma_cur"):
            raise ValueError(f"corrector_step_rule must be em_match|sigma_cur, got {corrector_step_rule!r}")
        if guidance_mode not in ("predictor_only", "all"):
            raise ValueError(f"guidance_mode must be predictor_only|all, got {guidance_mode!r}")
        self.lambda_profile_name = str(lambda_profile_name)
        self.lambda_zero = float(lambda_zero)
        self.lambda_profile_normalize = str(lambda_profile_normalize)
        self.corrector_step_rule = str(corrector_step_rule)
        self.guidance_mode = str(guidance_mode)
        self._current_profile = None

    def _build_profile(self, entropy_run_dir):
        from diffusion.continuous.lambda_profiles import FlatLambdaProfile, make_lambda_profile
        name = self.lambda_profile_name.lower().strip()
        if self.lambda_zero <= 0.0 or name in {"flat", "constant"}:
            return FlatLambdaProfile(lambda_zero=self.lambda_zero)
        if entropy_run_dir is None:
            entropy_run_dir = self.sigmas._default_entropy_run_dir()
        return make_lambda_profile(
            self.lambda_profile_name, lambda_zero=self.lambda_zero,
            entropy_run_dir=entropy_run_dir, device=self.device,
            normalize=self.lambda_profile_normalize,
        )

    def _denoise_probs(self, x_state, sigma_eval, sc_cond, *, prefix_full, prefix_mask,
                       null_full, cond_enabled, guidance_scale, B):
        """Faithful copy of DDIMSampler's per-step denoise. Returns (probs_used, sc_carry).
        cfg path (cond & w>0): sc_cond is a (c,u) tuple, returns (probs_g, (probs_c,probs_u)).
        non-cfg path:          sc_cond is a single tensor,  returns (probs, probs).
        """
        use_cfg = bool(cond_enabled and (guidance_scale > 0.0))
        if use_cfg:
            x_cat = torch.cat([x_state, x_state], dim=0)
            sig_cat = sigma_eval.expand(2 * B)
            _clamp_mask_(x_cat[:B], prefix_full, prefix_mask)
            _clamp_mask_(x_cat[B:], null_full, prefix_mask)
            if self.sc_enabled:
                cond_cat = torch.cat([sc_cond[0], sc_cond[1]], dim=0)
                _clamp_mask_(cond_cat[:B], prefix_full, prefix_mask)
                _clamp_mask_(cond_cat[B:], null_full, prefix_mask)
            else:
                cond_cat = torch.zeros_like(x_cat)
            logits_cat = _model_logits_continuous(self.model, self.cfg, x_cat, sig_cat, cond_cat)
            probs_c = logits_to_x0_hat(logits_cat[:B], dtype=x_state.dtype, is_cont_tokens=self.is_cont_tokens)
            probs_u = logits_to_x0_hat(logits_cat[B:], dtype=x_state.dtype, is_cont_tokens=self.is_cont_tokens)
            _clamp_mask_(probs_c, prefix_full, prefix_mask)
            _clamp_mask_(probs_u, null_full, prefix_mask)
            probs_g = probs_u + guidance_scale * (probs_c - probs_u)
            _clamp_mask_(probs_g, prefix_full, prefix_mask)
            return probs_g, (probs_c, probs_u)
        else:
            sig_B = sigma_eval.expand(B)
            cond_in = sc_cond if self.sc_enabled else torch.zeros_like(x_state)
            if cond_enabled:
                _clamp_mask_(x_state, prefix_full, prefix_mask)
                if self.sc_enabled:
                    _clamp_mask_(cond_in, prefix_full, prefix_mask)
            logits = _model_logits_continuous(self.model, self.cfg, x_state, sig_B, cond_in)
            probs = logits_to_x0_hat(logits, dtype=x_state.dtype, is_cont_tokens=self.is_cont_tokens)
            if cond_enabled:
                _clamp_mask_(probs, prefix_full, prefix_mask)
            return probs, probs

    @torch.no_grad()
    def sample(self, num_samples, seq_len, *, conditioning_prefix_full=None,
               cond_prefix_mask=None, conditioning_prefix=None, cond_len_bits=None,
               guidance_scale=None, guidance=None, bad_model=None, collect_diagnostics=False,
               schedule=None, num_steps=None, entropic_blend_alpha=None,
               entropy_run_dir=None, sigma_min_override=None, sigma_max_override=None,
               sc_refresh_mode="refined", ati_eta=None, return_probs=False, progress=True):
        st = getattr(getattr(self.cfg, "evaluation", object()), "stochastic", None)
        if st is not None and bool(getattr(st, "enabled", False)) and float(getattr(st, "s_churn", 0.0)) > 0.0:
            raise RuntimeError("PredictorCorrectorSampler refuses EDM churn; set stochastic.enabled=False / s_churn=0. Use lambda_zero.")
        sc_refresh_mode = _normalize_sc_refresh_mode(sc_refresh_mode)
        ati_eta = _resolve_ati_eta(self.cfg, ati_eta)
        B, S = int(num_samples), int(seq_len)
        self._current_profile = self._build_profile(entropy_run_dir)
        try:
            sigmas = self.sigmas.prepare(schedule=schedule, num_steps=num_steps,
                entropic_blend_alpha=entropic_blend_alpha, entropy_run_dir=entropy_run_dir,
                sigma_min_override=sigma_min_override, sigma_max_override=sigma_max_override)
            sigma0 = sigmas[0]
            cond_enabled, prefix_full, prefix_mask, null_full = _build_mask_conditioning(
                cfg=self.cfg, B=B, S=S, device=self.device,
                conditioning_prefix_full=conditioning_prefix_full, cond_prefix_mask=cond_prefix_mask,
                conditioning_prefix=conditioning_prefix, cond_len_bits=cond_len_bits,
                is_cont_tokens=self.is_cont_tokens, vocab_size=self.vocab_size)
            # PC keeps its own predictor/corrector-asymmetric CFG block, which
            # has no analogue in the shared combinator; refuse AG/SG here.
            w = _guard_legacy_guidance(
                "PredictorCorrectorSampler", self.cfg, guidance_scale, guidance,
                bad_model, collect_diagnostics,
            )
            w_pred = w
            # corrector uses conditional (w=1) under predictor_only when guidance is active (w>1)
            w_corr = 1.0 if (self.guidance_mode == "predictor_only" and w > 1.0) else w
            use_cfg = bool(cond_enabled and (w_pred > 0.0))

            if self.is_cont_tokens:
                x = torch.randn(B, S, self.vocab_size, device=self.device, dtype=torch.float32) * sigma0
            else:
                x = torch.randn(B, S, device=self.device, dtype=torch.float32) * sigma0
            x = x + self.data_center
            if cond_enabled:
                _clamp_mask_(x, prefix_full, prefix_mask)

            # init SC state matching the predictor's cfg mode
            if self.sc_enabled:
                if use_cfg:
                    sc_state = (torch.zeros_like(x), torch.zeros_like(x))
                    _clamp_mask_(sc_state[0], prefix_full, prefix_mask)
                    _clamp_mask_(sc_state[1], null_full, prefix_mask)
                else:
                    sc_state = torch.zeros_like(x)
                    if cond_enabled:
                        _clamp_mask_(sc_state, prefix_full, prefix_mask)
            else:
                sc_state = None

            indices = range(len(sigmas) - 1)
            if progress:
                indices = tqdm(indices, desc="PC Sampler", leave=False)

            for i in indices:
                sigma_cur, sigma_next = sigmas[i], sigmas[i + 1]
                sigma_prev = sigmas[i - 1] if i > 0 else None
                if cond_enabled:
                    _clamp_mask_(x, prefix_full, prefix_mask)
                sigma_eval_cur = _ati_shift_sigma_label(sigma_cur, sigma_prev, ati_eta)
                sigma_eval_next = _ati_shift_sigma_label(sigma_next, sigma_cur, ati_eta)
                h = sigma_next - sigma_cur
                delta_i = (sigma_cur - sigma_next).clamp_min(0.0)

                # ---- Predictor (guided) ----
                probs_p, sc_carry_p = self._denoise_probs(
                    x, sigma_eval_cur, sc_state, prefix_full=prefix_full, prefix_mask=prefix_mask,
                    null_full=null_full, cond_enabled=cond_enabled, guidance_scale=w_pred, B=B)
                score_p = _score_from_probs(probs_p, x, sigma_cur, is_cont_tokens=self.is_cont_tokens)
                d_pred = -sigma_cur * score_p
                _zero_mask_(d_pred, prefix_mask)
                x_tilde = x + h * d_pred
                if cond_enabled:
                    _clamp_mask_(x_tilde, prefix_full, prefix_mask)

                # ---- Corrector (conditional under predictor_only) ----
                probs_cc, sc_carry_c = self._denoise_probs(
                    x_tilde, sigma_eval_next, sc_carry_p, prefix_full=prefix_full, prefix_mask=prefix_mask,
                    null_full=null_full, cond_enabled=cond_enabled, guidance_scale=w_corr, B=B)

                if self.lambda_zero == 0.0:
                    x = x_tilde
                else:
                    score_c = _score_from_probs(probs_cc, x_tilde, sigma_next, is_cont_tokens=self.is_cont_tokens)
                    _zero_mask_(score_c, prefix_mask)
                    lam = self._current_profile.evaluate(sigma_next, state=x_tilde)
                    if self.corrector_step_rule == "em_match":
                        eta = (lam * sigma_next * delta_i).clamp_min(0.0)
                    else:
                        eta = (lam * sigma_cur * delta_i).clamp_min(0.0)
                    z = torch.randn_like(x_tilde)
                    _zero_mask_(z, prefix_mask)
                    x = x_tilde + eta * score_c + (2.0 * eta).clamp_min(0.0).sqrt() * z
                if cond_enabled:
                    _clamp_mask_(x, prefix_full, prefix_mask)

                # ---- SC carry across steps ----
                if self.sc_enabled:
                    if sc_refresh_mode == "refined":
                        _, sc_state = self._denoise_probs(
                            x, sigma_eval_next, sc_carry_c, prefix_full=prefix_full, prefix_mask=prefix_mask,
                            null_full=null_full, cond_enabled=cond_enabled, guidance_scale=w_corr, B=B)
                    else:
                        sc_state = sc_carry_c

            # ---- final denoised probs (binary return_probs contract) ----
            if return_probs:
                sigma_final = _ati_shift_sigma_label(sigmas[-1], sigmas[-2] if len(sigmas) > 1 else None, ati_eta)
                probs_final, _ = self._denoise_probs(
                    x, sigma_final, sc_state, prefix_full=prefix_full, prefix_mask=prefix_mask,
                    null_full=null_full, cond_enabled=cond_enabled, guidance_scale=w_pred, B=B)
                return x, probs_final
            return x
        finally:
            self._current_profile = None


_CHURN_FKC_INEXACT_WARNED = False


def _warn_churn_fkc_inexact():
    """Warn once that edm_churn + (beta>1 or CFG w>1) is only leading-order FKC.

    EDM churn does not commute with tempering and the per-step gamma is a fixed
    constant (not S_churn/N), so this proposal does not refine to the tempered
    reverse SDE as NFE grows. Use proposal='em' for a target-accurate FKC sampler
    of p^beta, or run an NFE / gamma_i=S_churn/N refinement study before drawing
    conclusions about the tempered distribution.
    """
    global _CHURN_FKC_INEXACT_WARNED
    if _CHURN_FKC_INEXACT_WARNED:
        return
    _CHURN_FKC_INEXACT_WARNED = True
    warnings.warn(
        "FKC proposal='edm_churn' with beta>1 (or CFG guidance_scale>1) is only a "
        "leading-order approximation of the tempered target p^beta: EDM churn does "
        "not commute with tempering (p_sigma^beta * N != p_sigma_hat^beta) and the "
        "per-step gamma is a fixed constant, not S_churn/N, so it does not refine to "
        "the reverse SDE as NFE grows. Use proposal='em' for target-accurate FKC, or "
        "validate with an NFE / gamma_i=S_churn/N refinement study before concluding "
        "anything about p^beta.",
        RuntimeWarning,
        stacklevel=2,
    )


class FeynmanKacEulerMaruyamaSampler(DDIMSampler):
    """Feynman-Kac corrector sampler for the tempered target pi_beta ~ p_theta^beta.

    Realises global tempering exactly (in the continuous-time, exact-score,
    Markov-score limit) by running K weighted particles per prompt on the
    entropy-gated reverse-SDE proposal and resampling toward the FKC potential.
    In reverse variance time u = sigma^2 the base CoBit family is

        dX = (1+lambda)/2 s du + sqrt(lambda) dW,

    and the FKC proposal for rho_u ~ q_u^beta scales the ENTIRE drift by beta,
    leaves the diffusion noise unchanged, and weights with the UNSCALED score
    restricted to free (non-prompt) coordinates:

        dX      = beta (1+lambda) sigma s dr + sqrt(2 lambda sigma) dW_r
        dlog w  = 1/2 beta(beta-1) ||s||^2_free du.

    Discrete step (codebase convention, h = sigma_next - sigma_cur < 0,
    d = -sigma s, Delta = sigma_cur - sigma_next > 0):

        X_{k+1}    = X_k + h beta (1+lambda_k) d_k + sqrt(2 lambda_k sigma_k Delta_k) z
        dlog w_k   = 1/2 beta(beta-1) (sigma_k^2 - sigma_{k+1}^2) ||s_k||^2_free.

    The weight is lambda-independent (the lambda terms cancel in the weighted
    Fokker-Planck equation, requiring lambda = lambda(sigma) only -> flat /
    entropy_rate profiles). At beta=1, K=1 the proposal is bit-identical to
    EulerMaruyamaSampler (Gate 1); the Langevin noise uses the GLOBAL RNG exactly
    as EM does, while resampling draws come from a dedicated generator so they
    never perturb the noise stream.

    Self-conditioning is treated as particle state (carry-mode `inherit`): the
    ordinary base posterior D_k is the next SC input and is resampled together
    with X. `zero` / `stateless_two_pass` policies exist for theory validation.

    v1 is intentionally restricted (binary repr, no CFG, posterior_temp=1,
    ati_eta=0, EDM churn disabled, lambda in {flat, entropy_rate}); unsupported
    combinations raise loudly rather than silently doing something ambiguous.
    """

    def __init__(
        self,
        model,
        forward_process,
        cfg,
        *,
        beta: float = 1.0,
        num_particles: int = 8,
        lambda_profile_name: str = "entropy_rate",
        lambda_zero: float = 0.0,
        lambda_profile_normalize: str = "as_saved",
        em_step_gamma_cap: Optional[float] = 1.0,
        resampling_policy: str = "ess",
        ess_threshold_fraction: float = 0.5,
        final_resample: bool = True,
        sc_policy: str = "inherit",
        prior_mode: str = "sampler_gaussian",
        clean_bit_variance: float = 0.25,
        proposal: str = "em",
        churn_gamma: float = 0.0,
        resample_entropy_frac: Optional[float] = None,
    ):
        super().__init__(model, forward_process, cfg)
        if float(beta) < 1.0:
            raise ValueError(f"beta must be >= 1, got {beta}")
        if resample_entropy_frac is not None and not (0.0 < float(resample_entropy_frac) <= 1.0):
            raise ValueError(f"resample_entropy_frac must be in (0,1], got {resample_entropy_frac}")
        if int(num_particles) < 1:
            raise ValueError(f"num_particles must be >= 1, got {num_particles}")
        if float(lambda_zero) < 0.0:
            raise ValueError(f"lambda_zero must be >= 0, got {lambda_zero}")
        if str(proposal) not in {"em", "edm_churn"}:
            raise ValueError(f"proposal must be 'em' or 'edm_churn', got {proposal!r}")
        if float(churn_gamma) < 0.0:
            raise ValueError(f"churn_gamma must be >= 0, got {churn_gamma}")
        if str(resampling_policy) not in {"ess", "every_step_active", "never"}:
            raise ValueError(f"unknown resampling_policy={resampling_policy!r}")
        if str(sc_policy) not in {"inherit", "zero", "stateless_two_pass"}:
            raise ValueError(f"unknown sc_policy={sc_policy!r}")
        if str(prior_mode) not in {"sampler_gaussian", "forward_marginal_diag"}:
            raise ValueError(f"unknown prior_mode={prior_mode!r}")
        self.beta = float(beta)
        self.num_particles = int(num_particles)
        self.lambda_profile_name = str(lambda_profile_name)
        self.lambda_zero = float(lambda_zero)
        self.lambda_profile_normalize = str(lambda_profile_normalize)
        self.em_step_gamma_cap = None if em_step_gamma_cap is None else float(em_step_gamma_cap)
        self.resampling_policy = str(resampling_policy)
        self.ess_threshold_fraction = float(ess_threshold_fraction)
        self.final_resample = bool(final_resample)
        self.sc_policy = str(sc_policy)
        self.prior_mode = str(prior_mode)
        self.clean_bit_variance = float(clean_bit_variance)
        self.proposal = str(proposal)
        self.churn_gamma = float(churn_gamma)
        # Restrict RESAMPLING to the central entropy-rate band holding this fraction
        # of the log-sigma pdf mass (e.g. 0.8 -> [q_0.1, q_0.9]). Weights are still
        # accumulated at EVERY step, so the tempered/geometric target is unchanged
        # (only the estimator's resampling schedule changes); resampling outside the
        # informative band mostly burns particle diversity on low-signal steps.
        self.resample_entropy_frac = (None if resample_entropy_frac is None
                                      else float(resample_entropy_frac))
        self._current_profile = None

    # Reuse EM's profile construction verbatim.
    _build_profile = EulerMaruyamaSampler._build_profile

    def _validate_fkc_settings(self, *, guidance_scale, posterior_temp, ati_eta):
        if self.is_cont_tokens:
            raise ValueError("FKC v1 supports binary representation only.")
        # guidance_scale>0 selects the CFG+FKC (Prop 3.1) two-model geometric-average
        # target q_u^{1-w} q_c^w with w=guidance_scale. It uses guidance_scale as the
        # geometric exponent, so it must NOT be combined with annealing beta>1 (Prop D.4).
        w = 0.0 if guidance_scale is None else float(guidance_scale)
        if w > 0.0 and abs(self.beta - 1.0) > 1e-8:
            raise ValueError(
                "CFG+FKC uses guidance_scale as the geometric-average exponent; "
                "combining it with annealing beta>1 is unsupported in v1. Set beta=1."
            )
        if abs(float(posterior_temp) - 1.0) > 1e-8:
            raise ValueError("FKC v1 requires posterior_temp == 1.0.")
        if ati_eta is not None and float(ati_eta) != 0.0:
            raise ValueError("FKC v1 requires ati_eta == 0.0.")
        st = getattr(getattr(self.cfg, "evaluation", object()), "stochastic", None)
        if st is not None and bool(getattr(st, "enabled", False)) and float(getattr(st, "s_churn", 0.0)) > 0.0:
            raise ValueError(
                "FKC does not support EDM-style churn; set cfg.evaluation.stochastic.enabled=False. "
                "Stochasticity is owned by lambda_zero / the LambdaProfile."
            )
        name = self.lambda_profile_name.lower().strip()
        if name not in {"flat", "constant", "entropy_rate", "entropy-rate", "er", "entropy"}:
            raise ValueError(f"FKC v1 lambda_profile must be flat or entropy_rate, got {name!r}.")

    def _denoise_binary(self, x_flat, sigma_scalar, sc_flat):
        """Base per-bit posterior D = sigmoid(postprocessed logit), [N, S] -> [N, S]."""
        N = x_flat.shape[0]
        sig = sigma_scalar.to(x_flat.device).reshape(()).expand(N)
        logits = _model_logits_continuous(
            self.model, self.cfg, x_flat, sig, sc_flat,
            posterior_temp=1.0, posterior_temp_target="learned", pt_ctx=None,
        )
        return logits_to_x0_hat(logits, dtype=x_flat.dtype, is_cont_tokens=False)

    def _sc_posterior(self, x_flat, sigma_scalar, sc_flat_carry):
        """Return the base posterior used for the score, honouring sc_policy.

        inherit             : model(x, sigma, sc_carry)                 (1 NFE)
        zero                : model(x, sigma, 0)                        (1 NFE)
        stateless_two_pass  : model(x, sigma, detach(model(x,sigma,0))) (2 NFE)
        """
        if not self.sc_enabled or self.sc_policy == "zero":
            return self._denoise_binary(x_flat, sigma_scalar, torch.zeros_like(x_flat))
        if self.sc_policy == "stateless_two_pass":
            d1 = self._denoise_binary(x_flat, sigma_scalar, torch.zeros_like(x_flat))
            return self._denoise_binary(x_flat, sigma_scalar, d1.detach())
        # inherit
        return self._denoise_binary(x_flat, sigma_scalar, sc_flat_carry)

    def _guided_posterior_and_score(
        self, x, sigma_state, sc, sc_u, *, pf, pm, nf, cond_enabled, cfg_mode, w_cfg,
    ):
        """Denoise the particle batch and return the quantities the FKC step needs.

        Returns (D_used, s_drift, sc_carry_c, sc_carry_u, s_weight, beta_w) where:
          * D_used     : posterior mean used for decoding / carry-into-SC of the
                         *primary* path (conditional D_c in CFG mode, D_geo otherwise);
          * s_drift    : score that drives the proposal drift (d = -sigma * s_drift);
          * sc_carry_* : base posteriors to carry as next-step SC (D_c, D_u);
          * s_weight   : score whose free-coord L2 enters the FKC log-weight;
          * beta_w     : coefficient in 1/2 beta_w(beta_w-1) for the weight.

        Annealed (cfg_mode=False): single model. D_used=D_c, s_drift=s_weight=score,
        beta_w=self.beta.  CFG (Prop 3.1): geometric average q_u^{1-w} q_c^w with
        w=w_cfg. drift score = (1-w)s_u + w s_c (== standard CFG at weight w); weight
        score = s_c - s_u; beta_w=w_cfg. D_used = D_geo = (1-w)D_u + w D_c (posterior
        mean of the geometric target, used for decode); SC is carried per-model.
        """
        B, K, S = x.shape
        sc2 = float(sigma_state) ** 2
        Dc = self._sc_posterior(
            x.reshape(B * K, S), sigma_state, sc.reshape(B * K, S)
        ).reshape(B, K, S)
        if cond_enabled:
            _clamp_mask_(Dc, pf, pm)
        if not cfg_mode:
            s = (Dc - x) / sc2
            _zero_mask_(s, pm)
            return Dc, s, Dc, None, s, self.beta
        # Unconditional pass: prompt region replaced by the null prefix.
        xu = x.clone()
        if cond_enabled:
            _clamp_mask_(xu, nf, pm)
        Du = self._sc_posterior(
            xu.reshape(B * K, S), sigma_state, sc_u.reshape(B * K, S)
        ).reshape(B, K, S)
        if cond_enabled:
            _clamp_mask_(Du, nf, pm)
        s_c = (Dc - x) / sc2
        s_u = (Du - xu) / sc2
        _zero_mask_(s_c, pm)
        _zero_mask_(s_u, pm)
        s_drift = (1.0 - w_cfg) * s_u + w_cfg * s_c
        _zero_mask_(s_drift, pm)
        D_geo = (1.0 - w_cfg) * Du + w_cfg * Dc
        if cond_enabled:
            _clamp_mask_(D_geo, pf, pm)
        s_weight = s_c - s_u
        _zero_mask_(s_weight, pm)
        return D_geo, s_drift, Dc, Du, s_weight, w_cfg

    @torch.no_grad()
    def sample_particles(
        self,
        *,
        num_prompts: int,
        seq_len: int,
        conditioning_prefix_full: torch.Tensor,
        cond_prefix_mask: torch.Tensor,
        num_steps: Optional[int] = None,
        schedule: Optional[str] = None,
        entropy_run_dir: Optional[Path] = None,
        sigma_min_override: Optional[float] = None,
        sigma_max_override: Optional[float] = None,
        seed: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        posterior_temp: float = 1.0,
        ati_eta: float = 0.0,
        return_diagnostics: bool = True,
        progress: bool = False,
    ):
        from diffusion.continuous.smc import (
            FKCOutput, SMCDiagnostics, effective_sample_size,
            systematic_resample_indices, gather_particles, unique_ancestor_count,
        )

        self._validate_fkc_settings(
            guidance_scale=guidance_scale, posterior_temp=posterior_temp, ati_eta=ati_eta,
        )

        B = int(num_prompts)
        K = int(self.num_particles)
        S = int(seq_len)
        beta = self.beta
        dev = self.device

        # Dedicated generator for resampling draws (isolated from the global RNG
        # used for Langevin noise, so resampling never perturbs the noise stream).
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(seed) if seed is not None else 0)

        sigmas = self.sigmas.prepare(
            schedule=schedule, num_steps=num_steps, entropy_run_dir=entropy_run_dir,
            sigma_min_override=sigma_min_override, sigma_max_override=sigma_max_override,
        )

        # Optional resampling band: the central entropy-rate mass fraction, mapped to
        # [sigma_lo, sigma_hi] via the saved entropy CDF. Resampling is confined here;
        # weights still accumulate everywhere (target unchanged).
        resample_lo, resample_hi = 0.0, float("inf")
        if self.resample_entropy_frac is not None:
            f = self.resample_entropy_frac
            lo = self.sigmas.entropy_quantile((1.0 - f) / 2.0, entropy_run_dir=entropy_run_dir)
            hi = self.sigmas.entropy_quantile((1.0 + f) / 2.0, entropy_run_dir=entropy_run_dir)
            if lo is None or hi is None:
                raise ValueError(
                    "resample_entropy_frac requires the entropy CDF tables "
                    "(entropy_cdf.pt / entropy_sigmas.pt) under entropy_run_dir."
                )
            resample_lo, resample_hi = float(lo), float(hi)
        # Only the EM proposal needs a lambda profile; the churn proposal owns its
        # own stochasticity via churn_gamma (and needs no entropy tables).
        self._current_profile = self._build_profile(entropy_run_dir) if self.proposal == "em" else None
        try:
            sigma0 = sigmas[0]

            # CFG+FKC (Prop 3.1) is selected by guidance_scale>0: the target becomes
            # the two-model geometric average q_u^{1-w} q_c^w with w=guidance_scale.
            w_cfg = 0.0 if guidance_scale is None else float(guidance_scale)
            cfg_mode = w_cfg > 0.0

            # edm_churn is only leading-order-correct for a tempered target; warn once
            # when the corrector is actually active (beta>1 or CFG w>1).
            if self.proposal == "edm_churn" and (
                self.beta > 1.0 + 1e-8 or w_cfg > 1.0 + 1e-8
            ):
                _warn_churn_fkc_inexact()

            # Conditioning: prefix_full/mask come back [B, S]; broadcast to [B, K, S].
            cond_enabled, prefix_full, prefix_mask, null_prefix = _build_mask_conditioning(
                cfg=self.cfg, B=B, S=S, device=dev,
                conditioning_prefix_full=conditioning_prefix_full,
                cond_prefix_mask=cond_prefix_mask,
                conditioning_prefix=None, cond_len_bits=None,
                is_cont_tokens=False, vocab_size=self.vocab_size,
            )
            if cfg_mode and not cond_enabled:
                raise ValueError("CFG+FKC (guidance_scale>0) requires a conditioning prompt.")
            pf = prefix_full.unsqueeze(1).expand(B, K, S).contiguous()
            pm = prefix_mask.unsqueeze(1).expand(B, K, S).contiguous()
            nf = (null_prefix.unsqueeze(1).expand(B, K, S).contiguous()
                  if (cfg_mode and null_prefix is not None) else None)
            pm_flat = pm.reshape(B * K, S)
            num_free = (~prefix_mask).sum(dim=-1).to(torch.float64).clamp_min(1.0)  # [B]

            # Tempered prior on free coords: var = sigma_max^2 / beta (sampler_gaussian)
            # or (sigma_max^2 + v)/beta (forward_marginal_diag). GLOBAL RNG (matches
            # DDIM/EM prior draw order so beta=1,K=1 is bit-identical).
            eps = torch.randn(B, K, S, device=dev, dtype=torch.float32)
            if self.prior_mode == "forward_marginal_diag":
                prior_var = (float(sigma0) ** 2 + self.clean_bit_variance) / beta
            else:
                prior_var = (float(sigma0) ** 2) / beta
            x = self.data_center + math.sqrt(prior_var) * eps
            if cond_enabled:
                _clamp_mask_(x, pf, pm)

            # Self-conditioning particle state (zeros, prompt clamped to clean prefix).
            sc = torch.zeros_like(x)
            if cond_enabled:
                _clamp_mask_(sc, pf, pm)
            # Unconditional SC particle state (CFG mode only; prompt clamped to null).
            sc_u = None
            if cfg_mode:
                sc_u = torch.zeros_like(x)
                _clamp_mask_(sc_u, nf, pm)

            logw = torch.zeros(B, K, dtype=torch.float64, device=dev)
            ancestors = torch.arange(K, device=dev).unsqueeze(0).expand(B, K).contiguous()
            diag = SMCDiagnostics()

            steps = range(len(sigmas) - 1)
            if progress:
                steps = tqdm(steps, desc="FKC-EM", leave=False)

            for i in steps:
                sigma_cur, sigma_next = sigmas[i], sigmas[i + 1]

                if cond_enabled:
                    _clamp_mask_(x, pf, pm)
                    _clamp_mask_(sc, pf, pm)

                # ---- proposal stochasticity relative to the denoiser call ----
                # em        : sigma_state = sigma_cur; Langevin noise added AFTER the
                #             drift (explicit reverse-SDE Euler-Maruyama step).
                # edm_churn : churn up to sigma_hat = sigma_cur*(1+gamma) BEFORE the
                #             denoiser (EDM Alg.2), then a beta-scaled PF-ODE step down.
                #             This is the APPROXIMATE churn analogue of the reverse-SDE
                #             proposal, empirically more stable at low NFE. It is exact
                #             only in the small-step limit AND only at beta==1: for
                #             beta>1, tempering does not commute with the Gaussian churn
                #             kernel (p_sigma^beta * N != p_sigma_hat^beta), and the
                #             per-step gamma here is a fixed constant (not S_churn/N), so
                #             it does not refine to the reverse SDE as NFE grows. The FKC
                #             weight is therefore taken over the consecutive-target
                #             interval sigma_cur -> sigma_next (below), which is exact for
                #             'em' and leading-order for edm_churn (see _warn_churn_fkc_inexact).
                if self.proposal == "edm_churn" and self.churn_gamma > 0.0:
                    gamma = min(self.churn_gamma, math.sqrt(2.0) - 1.0)
                    sigma_state = sigma_cur * (1.0 + gamma)
                    eps = torch.randn_like(x)                                  # GLOBAL RNG
                    _zero_mask_(eps, pm)
                    x = x + (sigma_state.square() - sigma_cur.square()).clamp_min(0.0).sqrt() * eps
                    if cond_enabled:
                        _clamp_mask_(x, pf, pm)
                else:
                    sigma_state = sigma_cur

                # Denoise (single model, or conditional+unconditional under CFG) and
                # form the drift score s_drift, the decode/carry posterior D_used, and
                # the weight score s_weight (the score DIFFERENCE s_c - s_u in CFG mode).
                probs, s_drift, sc_carry_c, sc_carry_u, s_weight, beta_w = \
                    self._guided_posterior_and_score(
                        x, sigma_state, sc, sc_u, pf=pf, pm=pm, nf=nf,
                        cond_enabled=cond_enabled, cfg_mode=cfg_mode, w_cfg=w_cfg,
                    )
                d = -sigma_state * s_drift
                _zero_mask_(d, pm)

                # ---- FKC log-weight increment (free coords) ----
                # The FKC potential is integrated over the interval between CONSECUTIVE
                # tempered targets (sigma_cur -> sigma_next) -- a property of the target
                # sequence alone. For edm_churn the up-churn to sigma_state=sigma_hat is
                # an internal proposal detail and must NOT enter the target-ratio weight:
                # using sigma_hat here double-counts the excursion sigma_hat^2 - sigma_cur^2
                # = [(1+gamma)^2 - 1] sigma_cur^2 (~0.96 sigma_cur^2 at gamma=0.4, which on
                # a log-spaced schedule dwarfs the genuine sigma_cur^2 - sigma_next^2 term
                # and blows up the weight variance). For the 'em' proposal sigma_state ==
                # sigma_cur, so this is bit-identical there. (The score in snorm2 is still
                # evaluated at sigma_hat -- an O(gamma) approximation of the score at
                # sigma_cur; correcting it would need a second denoiser call. See the
                # edm_churn proposal note above: this path is leading-order for beta>1.)
                dsig2 = float(sigma_cur) ** 2 - float(sigma_next) ** 2
                snorm2 = s_weight.to(torch.float64).square().sum(dim=-1)        # [B,K]
                dlogw = 0.5 * beta_w * (beta_w - 1.0) * dsig2 * snorm2
                if not torch.isfinite(dlogw).all():
                    raise FloatingPointError(
                        f"FKC weight increment non-finite at step {i}, sigma={float(sigma_state):.4g}"
                    )
                logw = logw + dlogw

                # ---- per-step lambda (em) + resampling activity flag ----
                delta = (sigma_state - sigma_next).clamp_min(0.0)
                if self.proposal == "em":
                    lam = self._current_profile.evaluate(sigma_state, state=x)
                    if self.em_step_gamma_cap is not None and float(self.lambda_zero) > 0.0:
                        lam_cap = self.em_step_gamma_cap * sigma_state / delta.clamp_min(1e-12)
                        lam = torch.minimum(lam, lam_cap)
                    lam_active = bool(float(self.lambda_zero) > 0.0 and float(lam) > 0.0)
                else:  # edm_churn: churn supplies stochasticity -> particles can branch
                    lam = None
                    lam_active = bool(self.churn_gamma > 0.0)

                # ---- ESS + resampling BEFORE propagation (only where stochastic) ----
                ess = effective_sample_size(logw)                              # [B]
                do_group = torch.zeros(B, dtype=torch.bool, device=dev)
                in_band = (resample_lo <= float(sigma_cur) <= resample_hi)
                if lam_active and in_band and self.resampling_policy != "never":
                    if self.resampling_policy == "every_step_active":
                        do_group[:] = True
                    else:  # ess
                        do_group = ess < (self.ess_threshold_fraction * K)
                resampled_now = bool(do_group.any().item())
                if resampled_now:
                    idx = systematic_resample_indices(logw, generator=gen)      # [B,K]
                    keep = torch.arange(K, device=dev).unsqueeze(0).expand(B, K)
                    idx = torch.where(do_group.unsqueeze(1), idx, keep)
                    # Resample BEFORE propagation: gather the current position x, the
                    # drift d (so the ancestor's step applies to the ancestor's x), the
                    # per-model SC carries, and ancestry -- all with identical indices.
                    x = gather_particles(x, idx)
                    d = gather_particles(d, idx)
                    sc_carry_c = gather_particles(sc_carry_c, idx)
                    sc_carry_u = gather_particles(sc_carry_u, idx)
                    ancestors = gather_particles(ancestors, idx)
                    logw = torch.where(do_group.unsqueeze(1), torch.zeros_like(logw), logw)

                # ---- propagation: beta-scaled drift ----
                h = sigma_next - sigma_state
                if self.proposal == "edm_churn":
                    x = x + h * beta * d          # stochasticity already injected by churn
                elif float(self.lambda_zero) == 0.0:
                    x = x + h * beta * d
                else:
                    x_det = x + h * beta * (1.0 + lam) * d
                    z = torch.randn_like(x)                                     # GLOBAL RNG
                    _zero_mask_(z, pm)
                    noise = (2.0 * lam * sigma_state * delta).clamp_min(0.0).sqrt()
                    x = x_det + noise * z

                if cond_enabled:
                    _clamp_mask_(x, pf, pm)
                # Carry the base posteriors as next-step SC (inherit); gathered above.
                sc = sc_carry_c
                sc_u = sc_carry_u

                if return_diagnostics:
                    diag.sigmas.append(float(sigma_cur))
                    diag.ess.append(ess.detach().cpu())
                    diag.resampled.append(resampled_now)
                    nw = torch.softmax(logw, dim=1)
                    diag.max_weight.append(nw.max(dim=1).values.detach().cpu())
                    diag.potential_per_free_bit.append((snorm2 / num_free.unsqueeze(1)).detach().cpu())
                    if resampled_now:
                        diag.unique_ancestors.append(unique_ancestor_count(idx).detach().cpu())

            sigma_final = sigmas[-1]

            def _final_decode():
                if cond_enabled:
                    _clamp_mask_(x, pf, pm)
                    _clamp_mask_(sc, pf, pm)
                    if sc_u is not None:
                        _clamp_mask_(sc_u, nf, pm)
                D_used, *_rest = self._guided_posterior_and_score(
                    x, sigma_final, sc, sc_u, pf=pf, pm=pm, nf=nf,
                    cond_enabled=cond_enabled, cfg_mode=cfg_mode, w_cfg=w_cfg,
                )
                return D_used

            # ---- pre-final-resample population (proposal coverage) ----
            pre_probs = _final_decode()
            pre_bits = (pre_probs.float() >= 0.5).long()
            logw_final = logw.clone()

            # ---- mandatory final resample -> unweighted target population ----
            if self.final_resample:
                idx = systematic_resample_indices(logw, generator=gen)
                x = gather_particles(x, idx)
                sc = gather_particles(sc, idx)
                sc_u = gather_particles(sc_u, idx)
                ancestors = gather_particles(ancestors, idx)
                logw = torch.zeros_like(logw)

            probs_final = _final_decode()
            bits = (probs_final.float() >= 0.5).long()

            return FKCOutput(
                bits=bits, probs=probs_final, x=x,
                pre_resample_bits=pre_bits, log_weights_final=logw_final,
                ancestors=ancestors, diagnostics=diag,
            )
        finally:
            self._current_profile = None
