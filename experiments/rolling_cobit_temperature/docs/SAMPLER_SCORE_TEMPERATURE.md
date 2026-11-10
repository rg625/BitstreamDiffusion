# Score temperature in the rolling sampler (TinyGSM → GSM8K)

Status, 12 October 2026: **implemented and tested on CPU; no GSM8K result exists yet** — not the baseline, not a
temperature point. GPU use was not authorised; every experiment below is specified with its command and an estimated
cost. Nothing in this note is a measured accuracy.

## 1. The sampler as implemented (`rolling/sampler.py`)

Variance-exploding diffusion on ±1 bits. Canonical token *i* (bit *b*) has its own variance on the rolling ramp,
q<sub>i</sub>(t) = Σ(clip((t − i)/W, 0, 1))², with Σ the learned ramp stored in the checkpoint. A step t → s, on the
grid `aligned_grid(S)` (S substeps per event interval), updates the active coordinates (q<sub>i</sub>(t) > q<sub>i</sub>(s)):

| quantity | equation | code |
|---|---|---|
| denoiser (posterior mean) | D = tanh(½(clip(2x/q, ±30) + r<sub>θ</sub>)) | `losses.posterior_mean`, called in `sample_rolling.denoise` |
| score | ∇<sub>x</sub> log p<sub>t</sub> = (D − x)/q | Tweedie, VE (α = 1) |
| update (exponential integrator) | x<sub>s</sub> = D + (q<sub>s</sub>/q<sub>t</sub>)<sup>a</sup>(x<sub>t</sub> − D) + √(q<sub>s</sub>(1 − (q<sub>s</sub>/q<sub>t</sub>)<sup>η²</sup>)) ξ, a = (1 + η²)/2 | `_exp_update` |
| η | 0: probability-flow ODE (DDIM); 1: reverse SDE (ancestral bridge, DDPM analogue); > 1: more noise | `eta` |
| S | substeps per event interval; NFE = (N − c − 1 + W)·S·stages for a prompt of c tokens (fewer with EOS stop) | `substeps`, `expected_prompted_nfe` |
| readout | the step onto q = 0 returns D; the token is rounded to sign(D) and appended to the KV cache | `rolling_step`, `quantise_bits` |
| self-conditioning (carried) | the next call of a token receives the clipped D of its previous call | `sc`, `last["mean"]` |

## 2. Score temperature (Yang et al. 2026, arXiv:2610.02665)

The paper (Sigma, §"Trajectory steering", eq. ST, Prop. "Guidance and temperature commute", Alg. "Blockwise reverse
sampling") rescales the score by 1/τ, τ ∈ (0, 1]. By Tweedie this is an affine map of the mean prediction on its
variance-preserving latent z<sub>t</sub> = α<sub>t</sub>e + σ<sub>t</sub>ε:

  e<sup>τ</sup> = z<sub>t</sub>/α<sub>t</sub> + (e − z<sub>t</sub>/α<sub>t</sub>)/τ    (paper, eq. ST)

The sharpened mean replaces e inside the unchanged DDPM/DDIM update. Self-conditioning reuses the *unsharpened*
mean, and tokens are read out as the argmax of the *unsharpened* conditional prediction. τ = 1 leaves the sampler
unchanged, and the score is that of p<sub>t</sub>(z)<sup>1/τ</sup> at every t.

**On our process** (α = 1, score (D − x)/q), the same operation is, for every active coordinate:

  **D<sup>τ</sup> = x + (D − x)/τ**  ⇔  (D<sup>τ</sup> − x)/q = score/τ    (`sampler.score_temperature`)

τ is a constant: no dependence on diffusion time or on the coordinate's noise level. η = 0 then *is* DDIM with the
sharpened mean, and η = 1 the ancestral bridge with the sharpened mean, the paper's two samplers. Implementation:
`rolling_step(score_temp=τ)`, `sample_rolling(score_temp=τ)`, spec key `score_temps` in `scripts/evaluate.py` /
`scripts/eval_gsm8k.py`. Default 1.0 bypasses the computation entirely, so the outputs are bit-identical to the
original sampler (tested for all four solvers, with churn, commitment, a prompt and refine-mode self-conditioning).

**Difference from CoBit's earlier attempt.** CoBit's `score_temp_tau` (BitstreamDiffusion
`diffusion/continuous/samplers.py::_score_temp_kappa`) multiplies the score by κ(σ) = (v + σ²)/(τv + σ²), v = 0.25.
That is diffusion-time dependent: κ → 1 at high noise (no sharpening) and κ → 1/τ only as σ → 0. Its
`posterior_temp` tempers the bit posterior logits instead, the paper's "logit temperature", a different object. The
paper's ST sharpens by the full 1/τ at *every* noise level, including where the window's late tokens sit.

### Implementation choices and ambiguities (documented, not guessed)

1. **Readout.** The paper reads tokens out with an extra, unsharpened model call at t = 0. Our sampler has no extra
   call: the step onto q = 0 returns the model's prediction at σ<sub>last</sub> and rounds it. Default
   (`score_temp_readout="unsharpened"`): finalising coordinates are rounded from the unsharpened D, the closest
   analogue. `"sharpened"` rounds D<sup>τ</sup> (an ablation). The two can disagree in sign when the observation is
   more extreme than the posterior mean (tested).
2. **Per-token noise levels.** The paper's block shares one t. Ours has one q<sub>i</sub> per token. The score of
   p<sub>t</sub><sup>1/τ</sup> is score/τ in every coordinate, so the map above is exact per coordinate.
3. **Not in the paper.** These are specified so that τ = 1 is untouched:
   * Churn: ST is applied at the churned state, which is where the denoiser was evaluated.
   * Commitment (`commit_sigma`): decided coordinates are never sharpened.
   * Midpoint solvers: both calls are sharpened, the second at x<sub>m</sub>.
   * Refine-mode self-conditioning: only the final prediction is sharpened.
   * η ∉ {0, 1}: no paper counterpart; the mean prediction is sharpened in the same way.
4. **Finite-step accuracy.** Plugging D<sup>τ</sup> into the update is first-order accurate for τ < 1. On Gaussian
   data with an exact denoiser, at S = 32 the final standard deviation is 0.84× (τ = 0.7) and 0.59× (τ = 0.5) of the
   exact tempered flow. It converges as S grows (0.96× and 0.89× at S = 128; 0.996× and 0.976× at S = 512;
   `tests/test_score_temperature.py`). So **the effective sharpening at a given τ depends on S**. That is a concrete
   mechanism for an S × τ interaction, and it means τ is not portable across S.
5. **Representation.** The paper sharpens a mean token embedding (16 dimensions, a convex combination of vocabulary
   embeddings). We sharpen per-bit means of a 16-bit code. Both are the score of the tempered marginal, but the
   tempered *objects* differ (a token embedding vs a bitstream). The paper's best τ (0.1 for DDPM with 256 steps per
   block, 0.3 for DDIM with 32, both with CFG w = 2–3) need not transfer. Our runs are unguided (w = 1), which the
   paper found weaker than CFG and ST combined.
6. **D<sup>τ</sup> leaves [−1, 1].** At high noise, D<sup>τ</sup> ≈ D/τ − (1/τ − 1)x has magnitude ~σ(1/τ − 1), as
   the paper's leaves the unit ball. The state stays finite and is computed in float32.

## 3. Luca's de-convolved, token-wise temperature

**Not recovered; not implemented.** The notebook named in `docs/DESIGN.md` (`rolling_dit_MNIST_LM1B_final.ipynb`)
is not in the repository, its git history (one branch), the CoBit checkout, or the user's home, project or scratch
directories. No document describes a "de-convolved" or token-wise temperature. Needed from Luca:

* the notebook, or the equations;
* which distribution is tempered: the token posterior p(token | x, context), the network's contextual likelihood
  (our residual logit r<sub>θ</sub>, with the analytic channel term 2x/q kept), or something else;
* what is de-convolved, and how — for example, removing the Gaussian channel's contribution before tempering;
* whether τ is constant or noise-dependent;
* how the result enters the update (as the mean prediction, a score, or a sampled token).

## 4. Experiments (none run yet)

All points use: checkpoint `runs/tinygsm/rolling_w24_p3_adaptive_12x768_b512_250k/checkpoints/step=000250000.pt`
(EMA weights, its learned ramp); all 1319 GSM8K test problems; one answer per problem; seed 42 with `per_sample_v1`
noise (identical initial noise per problem for every point, identical update noise at equal S); EOS stop; carried
self-conditioning; the S-FLM sandbox (5 s, 1e-3). Config: `configs/tinygsm/eval_score_temp.py`. Uncertainty: at
n = 1319 and accuracy around 25%, a single point's 95% CI is about ±2.3 points. Comparisons are paired (same
problems, same noise): paired-bootstrap CI and exact McNemar on discordant problems (`scripts/gsm8k_frontier.py`).

| run | points | est. wall time on 1 node (4 × GH200) | GPU-hours |
|---|---|---|---|
| baseline: τ = 1, S ∈ {2, 4, 8}, η ∈ {0, 1} | 6 | ~2.2 h | ~9 |
| A: S = 4, η ∈ {0, 1}, τ ∈ {1, 0.7, 0.5, 0.3} | 8 | ~2.7 h | ~11 |
| B: η = 1, S ∈ {2, 8, 16}, τ ∈ {1, best 1–2 from A} | 6–9 | ~3–4.5 h | ~12–18 |
| C: S = 4, η ∈ {0.5, 2}, τ ∈ {1, best 1–2 from A} | 4–6 | ~1.3–2 h | ~5–8 |

Estimates: the trainer's sampling probe (64 prompts on 4 GPUs at S = 2 in ~115 s); 116 distinct GSM8K prompt
lengths, so ~88 micro-batches per GPU; sampling cost dominated by per-call latency (~18 ms per denoiser call per
micro-batch). They have not been measured on GSM8K and should be checked on the first run. Refine τ around A's best
value only if A shows an effect larger than its noise. Experiment D, the joint sweep, should only be planned from
A–C.

```bash
# on Isambard, from the repository root (scripts/slurm/isambard_eval_gsm8k.sh sets the environment, 4 GPUs)
export CONFIG=configs/tinygsm/eval_score_temp.py
ST_SWEEP=baseline    sbatch --account=<project> scripts/slurm/isambard_eval_gsm8k.sh --tag st_baseline
ST_SWEEP=A           sbatch --account=<project> scripts/slurm/isambard_eval_gsm8k.sh --tag st_A
ST_SWEEP=B TAU_B=0.5 sbatch --account=<project> scripts/slurm/isambard_eval_gsm8k.sh --tag st_B   # TAU_B from A
ST_SWEEP=C TAU_C=0.5 sbatch --account=<project> scripts/slurm/isambard_eval_gsm8k.sh --tag st_C   # TAU_C from A
# analysis: table, paired comparisons vs tau = 1, Pareto front, accuracy-vs-NFE plot
python scripts/gsm8k_frontier.py runs/tinygsm/rolling_w24_p3_adaptive_12x768_b512_250k/gsm8k_step000250000/st_* \
    --out runs/tinygsm/rolling_w24_p3_adaptive_12x768_b512_250k/gsm8k_step000250000/frontier
```

Each point writes `<tag>.json` with the full configuration, provenance (commit, checkpoint, ramp hash, hardware),
NFE, active-token evaluations, wall time and per-problem verdicts, and appends a row to `results.{csv,jsonl}`.
Nothing existing is overwritten: each sweep has its own tag directory.

## 5. Unresolved

* Luca's method (§3).
* Whether τ should be retuned per S, given that the discretised ST's strength depends on S (§2.4).
* Whether ST needs CFG to pay off. The paper found the pair stronger than either alone, and our model has no
  unconditional branch (unguided training, no prompt dropout).
