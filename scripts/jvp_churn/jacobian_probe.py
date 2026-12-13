"""Does the CoBit denoiser's Jacobian predict which bits it gets wrong together? (held-out, Section 5 of the JVP note)

    python scripts/jvp_churn/jacobian_probe.py --config configs/lm1b/continuous/eval/jvp_churn_sweep.py \
        --data results/dgc/gamma_euler/data/lm1b_test_bits.pt --out results/jvp_churn/probe_lm1b \
        [--n_seq 512] [--batch 64] [--nfe 64] [--gamma 0.2] [--every 4] [--carry null|noisier] [--check_fd]

For grid step i of the sampler (entropy-rate table, NFE, gamma as in the generation sweep) take a clean held-out
sequence z, y = z + sigma_hat eps, p = D(y), e = z - p, V = p(1-p), w = e / (h + b V) with the step's
b = (1 - sigma_{i+1}/sigma_hat)^2 and next-churn variance h. Split the coordinates at random into A and B (bits, or
whole 15-bit tokens) and score
    s = 2 b^2 w_A . (sigma_hat^2 J_D(y) w_B)                                  (one JVP per split)
s > 0 on average means adding a little of the model's predicted cross-covariance to the diagonal Gaussian
transition raises the likelihood of the true transition (E[s] = d/d eps log N at eps = 0). Null: the same M w_B
dotted with w_A of a different sequence (same batch, rolled by one), mean 0 if M carries no sequence-specific signal.

carry: null    self-conditioning input zeros (the sampler's first step);
       noisier sc = D(y', sigma_prev | 0), y' = y + sqrt(sigma_prev^2 - sigma_hat^2) eps' with fresh eps' and
               sigma_prev the previous grid step's sigma_hat (fresh noise, so the carry never sees z directly).
The JVP holds sigma and the carry fixed and goes through the matched filter and sigmoid (_model_logits_continuous).

Writes PREFIX.json: per step sigma_hat, b, h, ratio b/(4h), and for bit and token splits the mean s per sequence,
its standard error, t, the null mean and SE, plus (with --check_fd) the JVP vs central-difference relative error.
"""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from diffusion.continuous.logit_postprocess import _model_logits_continuous  # noqa: E402
from diffusion.continuous.samplers import SigmaSchedule, _compute_edm_gamma  # noqa: E402
from evaluation.tasks._task_common import configure_stochastic  # noqa: E402
from evaluation.utils import load_checkpoint, load_config  # noqa: E402
from models import create_model  # noqa: E402
from utils.ema import EMA  # noqa: E402


def grid(cfg, nfe, gamma, device):
    """The generation sweep's grid: sigma_i, sigma_hat_i, and the next-churn variance h_i for each step."""
    ext = cfg.evaluation.external_ppl
    term = float(list(ext.terminal_sigmas)[0])
    configure_stochastic(cfg, mode="stochastic", gamma=gamma, num_steps=nfe)
    ss = SigmaSchedule(None, cfg, device)
    sig = ss.prepare(schedule="entropic", num_steps=nfe - 1, entropy_run_dir=cfg.evaluation.entropy_run_dir,
                     sigma_min_override=term, sigma_max_override=None).cpu().double()
    st = ss.resolve_stochastic_cfg(entropy_run_dir=cfg.evaluation.entropy_run_dir, sigma_min_override=term,
                                   sigma_max_override=None)
    n = len(sig) - 1
    g = [_compute_edm_gamma(sig[i], num_intervals=n, s_churn=st.s_churn, s_tmin=st.s_tmin, s_tmax=st.s_tmax)
         if st.enabled else 0.0 for i in range(n)]
    rows = []
    for i in range(n - 1):
        sh = float(sig[i]) * (1 + g[i])
        r = float(sig[i + 1]) / sh
        sh_n = float(sig[i + 1]) * (1 + g[i + 1])
        h = st.s_noise ** 2 * (sh_n ** 2 - float(sig[i + 1]) ** 2)
        if h > 0:
            rows.append(dict(i=i, sigma=float(sig[i]), sigma_hat=sh, b=(1 - r) ** 2, h=h, ratio=(1 - r) ** 2 / (4 * h)))
    return rows, st


def make_D(model, cfg):
    def D(x, sigma, sc):
        sig = torch.full((x.shape[0],), float(sigma), device=x.device, dtype=torch.float32)
        return torch.sigmoid(_model_logits_continuous(model, cfg, x, sig, sc).float())
    return D


def jvp(D, y, sigma, sc, t):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    with sdpa_kernel(SDPBackend.MATH):
        return torch.func.jvp(lambda x: D(x, sigma, sc), (y,), (t,))[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_seq", type=int, default=512)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--nfe", type=int, default=64)
    ap.add_argument("--gamma", type=float, default=0.2)
    ap.add_argument("--every", type=int, default=4, help="probe every k-th grid step (the last step is always kept)")
    ap.add_argument("--carry", default="null", choices=["null", "noisier"])
    ap.add_argument("--check_fd", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    cfg = load_config(a.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg.device = device.type
    model = create_model(cfg).to(device)
    load_checkpoint(model, EMA(model, decay=0.0), Path(cfg.evaluation.checkpoint_path), device, apply_ema=True)
    model.eval()
    D = make_D(model, cfg)
    bpt = int(cfg.data.bits_per_token)

    rows, st = grid(cfg, a.nfe, a.gamma, device)
    keep = [r for k, r in enumerate(rows) if k % a.every == 0 or k == len(rows) - 1]
    data = torch.load(a.data, map_location="cpu", weights_only=False)
    z_all = (data["x0"] if isinstance(data, dict) else data)[: a.n_seq].float()
    assert torch.all((z_all == 0) | (z_all == 1))
    print(f"[probe] {len(keep)} steps, {z_all.shape[0]} seqs x {z_all.shape[1]} bits, carry={a.carry}, "
          f"s_noise={st.s_noise}, device={device}", flush=True)

    sh_all = [r["sigma_hat"] for r in rows]
    out = []
    t0 = time.time()
    gen = torch.Generator(device=device)
    with torch.no_grad():
        for r in keep:
            gen.manual_seed(a.seed * 100_003 + r["i"])
            sh, b, h = r["sigma_hat"], r["b"], r["h"]
            acc = {k: [] for k in ("bit", "tok", "bit_null", "tok_null")}
            fd_err = None
            for j in range(0, z_all.shape[0], a.batch):
                z = z_all[j:j + a.batch].to(device)
                n, d = z.shape
                y = z + sh * torch.randn(z.shape, generator=gen, device=device)
                sc = torch.zeros_like(y)
                if a.carry == "noisier" and r["i"] > 0:
                    sp = sh_all[r["i"] - 1] if r["i"] - 1 < len(sh_all) else sh
                    yp = y + math.sqrt(max(sp ** 2 - sh ** 2, 0.0)) * torch.randn(z.shape, generator=gen, device=device)
                    sc = D(yp, sp, torch.zeros_like(y))
                p = D(y, sh, sc)
                e = z - p
                w = e / (h + b * p * (1 - p))
                for name, mask in (
                    ("bit", torch.rand(z.shape, generator=gen, device=device) < 0.5),
                    ("tok", (torch.rand(n, d // bpt, generator=gen, device=device) < 0.5)
                     .repeat_interleave(bpt, dim=1)),
                ):
                    wA, wB = w * mask, w * ~mask
                    Mw = sh ** 2 * jvp(D, y, sh, sc, wB)
                    acc[name].append((2 * b ** 2 * (wA * Mw).sum(1)).double().cpu())
                    acc[name + "_null"].append((2 * b ** 2 * (wA.roll(1, 0) * Mw).sum(1)).double().cpu())
                    if a.check_fd and fd_err is None and name == "bit":
                        dl = 1e-2 * sh / max(float(wB.abs().max()), 1e-12)
                        fd = sh ** 2 * (D(y + dl * wB, sh, sc) - D(y - dl * wB, sh, sc)) / (2 * dl)
                        fd_err = float((Mw - fd).norm() / Mw.norm().clamp_min(1e-30))
            res = dict(r)
            for k, v in acc.items():
                v = torch.cat(v)
                res[k] = dict(mean=float(v.mean()), se=float(v.std() / math.sqrt(len(v))),
                              t=float(v.mean() / (v.std() / math.sqrt(len(v)) + 1e-300)))
            res["fd_rel_err"] = fd_err
            out.append(res)
            print(f"[probe] i={r['i']:3d} sigma_hat={sh:8.3f} b/4h={r['ratio']:.4f}  "
                  f"bit s={res['bit']['mean']:+.3e} t={res['bit']['t']:+6.1f} (null t={res['bit_null']['t']:+5.1f})  "
                  f"tok s={res['tok']['mean']:+.3e} t={res['tok']['t']:+6.1f} (null t={res['tok_null']['t']:+5.1f})"
                  + (f"  fd={fd_err:.1e}" if fd_err is not None else "") + f"  [{time.time() - t0:.0f}s]", flush=True)

    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    meta = dict(config=a.config, checkpoint=cfg.evaluation.checkpoint_path, data=a.data, n_seq=int(z_all.shape[0]),
                nfe=a.nfe, gamma=a.gamma, carry=a.carry, seed=a.seed, git=git, device=str(device),
                seconds=time.time() - t0,
                peak_mem_gb=(torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else None))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out + ".json").write_text(json.dumps(dict(meta=meta, steps=out), indent=1))
    print(f"[probe] wrote {a.out}.json", flush=True)


if __name__ == "__main__":
    main()
