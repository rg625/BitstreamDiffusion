"""Prompted generation and task scoring (TinyGSM -> GSM8K) for prompt-trained rolling models.

Generation
----------
:func:`generate_prompted` answers a list of prompts with :func:`rolling.sampler.sample_rolling`
(``prompt=``): the prompt is the clean physical prefix, the answer starts fully noised at
``t_c = N - c - 1 + W``.  The sampler's active set is shared by a batch, so prompts are grouped by
length ``c`` (buckets), and each bucket is cut into micro-batches.  Randomness is per sample
(:class:`rolling.rng.SampleNoise`, keyed by the caller's ``sample_ids``), so a sample does not
depend on which bucket, micro-batch or rank it was generated in.

``stop_at_eos``: sampling stops once every row of a micro-batch has finalised EOS, and every token
after a row's EOS is PAD -- the model is trained on ``[BOS] q \\n code [EOS] PAD...`` (S-FLM's
``train_on_pad``), so this only replaces model-generated tokens that the scorer discards anyway
(it decodes with ``skip_special_tokens``; see :func:`decode_answer`).

Scoring (vendored S-FLM / CoBit protocol, rolling/cobit/sandbox_gsm8k.py)
-------------------------------------------------------------------------
* GSM8K: decode the generated suffix (ids >= vocabulary -> EOS, ``skip_special_tokens``), execute
  ``simple_math_problem()`` in the restricted sandbox, compare with the gold answer (1e-3 tol.).
* TinyGSM validation (*exec-match*): the same execution for the generated program and for the
  row's reference program; a hit when both return the same number.  Rows whose reference does not
  execute are skipped.  An in-distribution probe; it is not the GSM8K number.
"""
from __future__ import annotations

import functools
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from ..rng import SampleNoise
from ..sampler import sample_rolling


# --------------------------------------------------------------------------- codecs
def ids_to_pm1(ids: torch.Tensor, D: int) -> torch.Tensor:
    """Token ids [..., n] -> MSB-first +-1 bits [..., n, D] (float32)."""
    shifts = torch.arange(D - 1, -1, -1, device=ids.device)
    return (((ids.long()[..., None] >> shifts) & 1).float() * 2.0 - 1.0)


def pm1_to_ids(x: torch.Tensor) -> torch.Tensor:
    """+-1 (or real-valued, thresholded at 0) bits [..., n, D] -> token ids [..., n]."""
    D = x.shape[-1]
    powers = 2 ** torch.arange(D - 1, -1, -1, device=x.device)
    return ((x >= 0).long() * powers).sum(-1)


def special_ids(cfg) -> tuple[int, int]:
    """``(eos, pad)`` from ``cfg.data`` (set in the TinyGSM configs; checked against the tokenizer by
    scripts/eval_gsm8k.py)."""
    d = cfg.data
    if getattr(d, "eos_token_id", None) is None or getattr(d, "pad_token_id", None) is None:
        raise ValueError("prompted generation with stop_at_eos needs data.eos_token_id and data.pad_token_id")
    return int(d.eos_token_id), int(d.pad_token_id)


# --------------------------------------------------------------------------- prompts
def prompted_rows(ds, n: int, N: int, D: int) -> List[dict]:
    """The first ``n`` rows of a prompted dataset as ``{"idx", "ids" [N] (physical), "plen"}``."""
    from ..data import prompt_lengths
    rows = []
    for i in range(min(int(n), len(ds))):
        s = ds[i]
        bits = torch.as_tensor(s["x0"] if "x0" in s else s["bits"]).reshape(N, D)
        ids = pm1_to_ids(bits.float() * 2.0 - 1.0)
        if "input_ids" in s:
            assert torch.equal(ids, torch.as_tensor(s["input_ids"]).long()), "bits and input_ids disagree"
        batched = {k: (v[None] if torch.is_tensor(v) else [v]) for k, v in s.items() if k in ("prefix_mask", "prompt_len")}
        rows.append({"idx": i, "ids": ids, "plen": int(prompt_lengths(batched, N, D)[0])})
    return rows


def docstring_prefill(question: str, quote: str = "'''") -> str:
    """The deterministic head of a TinyGSM answer: the signature and the question as a docstring, one sentence per
    line, ending at the closing quotes.  On 5000 TinyGSM training rows the answer's own tokens start with exactly
    these tokens in 97.2% of rows (86.0% ``'''``, 11.2% ``\"\"\"``); a trailing newline would never match, because
    the tokenizer merges it with the next line's indentation."""
    body = "\n    ".join(re.split(r"(?<=[.?!])\s+", question.strip()))
    return f"def simple_math_problem() -> int:\n    {quote}\n    {body}\n    {quote}"


def gsm8k_rows(cfg, limit: Optional[int] = None, prefill_quote: Optional[str] = None,
               min_answer_tokens: int = 64) -> List[dict]:
    """GSM8K test prompts through the vendored ``GSM8KTestDataset`` (``[BOS] question \\n``, PAD after).

    ``prefill_quote`` (e.g. ``"'''"``): the clean prompt also holds :func:`docstring_prefill` (tokenised on its own,
    as the training answers were), so the model generates the program body only; ``answer_start`` is where the
    answer (prefill + generated tokens) starts, ``plen`` where generation starts.  A row that would keep fewer than
    ``min_answer_tokens`` positions to generate is left without the prefill (``prefilled`` False)."""
    from ..cobit.tinygsm import GSM8KTestDataset
    ds = GSM8KTestDataset(cfg)
    n = len(ds) if limit is None else min(int(limit), len(ds))
    rows = []
    for i in range(n):
        r = ds[i]
        ids = r["input_ids"] if "input_ids" in r else pm1_to_ids(
            torch.as_tensor(r["x0"]).reshape(-1, ds.bits_per_token).float() * 2 - 1)
        plen = int(r["prompt_len_tokens"])
        row = {"idx": i, "ids": ids, "plen": plen, "answer_start": plen, "prefilled": False,
               "prompt": r["prompt"], "gold": r["response_ground_truth"]}
        if prefill_quote:
            head = ds.tok(docstring_prefill(r["prompt"], prefill_quote), add_special_tokens=False).input_ids
            if plen + len(head) <= len(ids) - int(min_answer_tokens):
                ids = torch.as_tensor(ids).clone()
                ids[plen:plen + len(head)] = torch.as_tensor(head, dtype=ids.dtype)
                row.update(ids=ids, plen=plen + len(head), prefilled=True)
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- generation
def generate_prompted(model, rows: Sequence[dict], *, method: str, substeps: int, eta: float, seed: int,
                      sample_ids: Sequence[int], micro_batch_size: int, device, amp_dtype=None, kv_dtype=None,
                      stop_at_eos: bool = False, eos_id: Optional[int] = None, pad_id: Optional[int] = None,
                      churn=None, commit_sigma: float = 0.0, self_condition=True, grid_warp: float = 1.0,
                      score_temp: float = 1.0, score_temp_readout: str = "unsharpened",
                      logit_temp: float = 1.0, logit_temp_codebook: Optional[torch.Tensor] = None,
                      prior_power: float = 1.0, local_prior=None, greedy: bool = False, event_stride: int = 1,
                      workspace_mask: str = "full", score_temp_form: str = "sharpened", map_steps: int = 0,
                      commit: str = "hard", diagonal: bool = False, nfe_per_window: int = 0,
                      clean_append: str = "batched"):
    """Answer every row (``ids`` [N] physical, prompt ``ids[:plen]``) -> (list of generated ids [N], stats).

    ``sample_ids[j]`` keys row ``j``'s randomness (distinct per sample; e.g. ``problem * k + draw``).
    ``eta`` / ``score_temp``: a float, or one value per row (lanes: several settings in every micro-batch; rows of
    one problem in different lanes share its sample id, hence its noise, and each row is exactly its own run's).
    ``stop_at_eos`` needs ``eos_id``/``pad_id`` (from :func:`special_ids` when ``model`` was trained by
    the trainer, which passes them).  Stats: per-row NFE / active-token evaluations (mean), the share
    of micro-batches that stopped early, wall time, and ``per_row`` (lists in the order of ``rows``): the prompt
    length, answer horizon ``L = N - c``, planned calls, the executed calls / clean-cache forwards / prefill forwards
    of the row's micro-batch, the micro-batch size and the sample id.

    ``nfe_per_window = rho`` (1 .. 10): a budget of ``rho`` prediction calls per window over the whole response, the
    whole-horizon ``uniform_tau`` schedule with ``map_steps = ceil(rho L / W)`` calls, computed per prompt length from
    ``L = N - c`` (never from the answer's EOS length); the realised ``map_steps W / L`` is at least ``rho``.
    A block-layout model (rolling/schedule.py) gets ``rho`` equal steps per block, ``map_steps = rho ceil(L / W)``.
    """
    if len(rows) != len(sample_ids):
        raise ValueError("one sample id per row")
    # lanes: eta / score_temp may be one value per row (several sampler settings sharing every micro-batch)
    for name, v in (("eta", eta), ("score_temp", score_temp)):
        if np.ndim(v) > 0 and len(v) != len(rows):
            raise ValueError(f"per-row {name} needs one value per row ({len(v)} for {len(rows)} rows)")
    row_value = lambda v, part: [float(v[j]) for j in part] if np.ndim(v) > 0 else v
    N, D, W = model.cfg.N, model.cfg.D, model.cfg.W
    rho = int(nfe_per_window)
    if rho:
        if not 1 <= rho <= 10:
            raise ValueError(f"nfe_per_window must be an integer in 1..10, got {nfe_per_window}")
        if int(map_steps) > 0 or diagonal:
            raise ValueError("nfe_per_window sets map_steps per prompt length: pass map_steps=0 and diagonal=False")
    stop = fill = None
    if commit == "soft":
        stop_at_eos = False                  # no hard stop token under soft commitment: generate the whole horizon
    if stop_at_eos:
        if eos_id is None or pad_id is None:
            raise ValueError("stop_at_eos needs eos_id and pad_id")
        stop, fill = ids_to_pm1(torch.tensor(int(eos_id)), D), ids_to_pm1(torch.tensor(int(pad_id)), D)
    buckets: Dict[int, List[int]] = defaultdict(list)
    for j, r in enumerate(rows):
        buckets[int(r["plen"])].append(j)
    out: List[Optional[torch.Tensor]] = [None] * len(rows)
    nfe, active, early, chunks = [], [], 0, 0
    keys = ("prompt_len", "horizon", "planned_calls", "executed_calls", "clean_forwards", "prefill_forwards",
            "clean_tokens", "batch_size", "sample_id")
    per_row = {key: [None] * len(rows) for key in keys}
    lp = {"solves": 0, "cand": 0, "support": 0, "probe_s": 0.0, "solve_s": 0.0}
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for c in sorted(buckets):
        js = buckets[c]
        L = N - c
        steps = int(map_steps)
        if rho:
            if L <= 0:
                raise ValueError(f"prompt length {c} leaves no response positions (N = {N})")
            steps = (rho * -(-L // W) if getattr(model.schedule, "is_block", False)          # rho per block
                     else -(-rho * L // W))                                                # ceil(rho L / W)
        for a in range(0, len(js), int(micro_batch_size)):
            part = js[a:a + int(micro_batch_size)]
            ids = torch.stack([torch.as_tensor(rows[j]["ids"]).long() for j in part])        # [b, N] physical
            prompt = ids_to_pm1(ids[:, :c], D)                                               # physical order = canonical N-1, N-2, ...
            noise = SampleNoise(seed, torch.as_tensor([int(sample_ids[j]) for j in part]), device)
            x, st = sample_rolling(model, method=method, substeps=substeps, count=len(part),
                                   eta=row_value(eta, part), noise=noise,
                                   churn=churn, commit_sigma=commit_sigma, self_condition=self_condition,
                                   grid_warp=grid_warp, amp_dtype=amp_dtype, kv_dtype=kv_dtype, prompt=prompt,
                                   stop_code=stop, fill_code=fill, score_temp=row_value(score_temp, part),
                                   score_temp_readout=score_temp_readout, logit_temp=logit_temp,
                                   logit_temp_codebook=logit_temp_codebook, prior_power=prior_power,
                                   local_prior=local_prior, greedy=greedy, event_stride=event_stride,
                                   workspace_mask=workspace_mask, score_temp_form=score_temp_form,
                                   map_steps=steps, commit=commit, diagonal=diagonal, clean_append=clean_append)
            gen = pm1_to_ids(x.flip(1)).cpu()                                                # canonical -> physical
            if c and not torch.equal(gen[:, :c], ids[:, :c]):
                raise RuntimeError("the prompt changed during sampling")
            for k, j in enumerate(part):
                out[j] = gen[k]
                for key, v in (("prompt_len", c), ("horizon", L), ("planned_calls", steps), ("executed_calls", st.nfe),
                               ("clean_forwards", st.clean_forwards), ("prefill_forwards", st.prefill_forwards),
                               ("clean_tokens", st.clean_token_evals), ("batch_size", len(part)),
                               ("sample_id", int(sample_ids[j]))):
                    per_row[key][j] = v
            nfe += [st.nfe] * len(part)
            active += [st.active_token_evals] * len(part)
            early += int(st.stopped_early)
            if os.environ.get("ROLLING_PROGRESS") == "1":
                print(f"[progress] prompt length {c}: {a + len(part)}/{len(js)} rows of this length, "
                      f"{sum(len(v) for k, v in buckets.items() if k < c) + a + len(part)}/{len(rows)} rows, "
                      f"{time.perf_counter() - t0:.0f} s"
                      + (f", probes {st.local_prior.probe_s:.1f} s, solve {st.local_prior.solve_s:.1f} s, "
                         f"{st.local_prior.calls} calls, "
                         f"{st.local_prior.to_dict().get('lp_max_sweeps_per_call', st.local_prior.lh_solves / max(st.local_prior.calls, 1)):.0f} "
                         f"solver steps per call, {st.local_prior.candidates / max(st.local_prior.token_solves, 1):.1f} "
                         f"candidates per token this batch"
                         if st.local_prior is not None else ""), flush=True)
            if st.local_prior is not None:
                lp["solves"] += st.local_prior.token_solves
                lp["cand"] += st.local_prior.candidates
                lp["support"] += st.local_prior.support
                lp["probe_s"] += st.local_prior.probe_s
                lp["solve_s"] += st.local_prior.solve_s
            chunks += 1
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall = time.perf_counter() - t0
    return out, {"nfe_mean": float(np.mean(nfe)) if nfe else 0.0,
                 "active_token_evals_mean": float(np.mean(active)) if active else 0.0,
                 "micro_batches": chunks, "stopped_early_share": early / max(chunks, 1),
                 "prompt_length_buckets": len(buckets), "wall_time_s": wall, "nfe_per_window": rho,
                 "per_row": per_row,
                 **({"local_prior": {"lp_token_solves": lp["solves"],
                                     "lp_candidates_mean": lp["cand"] / lp["solves"],
                                     "lp_support_mean": lp["support"] / lp["solves"],
                                     "lp_probe_s": lp["probe_s"], "lp_solve_s": lp["solve_s"]}} if lp["solves"] else {})}


# --------------------------------------------------------------------------- decoding / scoring
@functools.lru_cache(maxsize=4)
def tokenizer(name: str):
    """The vendored TinyGSM tokenizer (SmolLM-135M + ``[PAD]``); needs the HF cache (``HF_HOME``)."""
    from ..cobit.tinygsm import get_tokenizer
    return get_tokenizer(name)


def decode_answer(tok, ids, plen: int) -> tuple[str, int, int]:
    """CoBit's GSM8K decode of the generated suffix: ``(text, n_tokens, n_invalid)``."""
    suffix = [int(t) for t in torch.as_tensor(ids)[int(plen):].tolist()]
    n = len(tok)
    bad = sum(1 for t in suffix if t >= n)
    safe = [t if 0 <= t < n else tok.eos_token_id for t in suffix]
    return tok.decode(safe, skip_special_tokens=True), len(suffix), bad


def decode_prompt(tok, ids, plen: int) -> str:
    return tok.decode([int(t) for t in torch.as_tensor(ids)[: int(plen)].tolist()], skip_special_tokens=True)


def write_prompted_samples(cfg, rows, gen, path: Path, max_rows: int = 16) -> List[str]:
    tok = tokenizer(str(cfg.data.tokenizer_name))
    texts = [f"{decode_prompt(tok, r['ids'], r['plen']).strip()}\n=>\n{decode_answer(tok, g, r['plen'])[0]}"
             for r, g in zip(rows[:max_rows], gen[:max_rows])]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(("\n\n" + "=" * 80 + "\n\n").join(texts))
    return texts


def predict(text: str, timeout_s: float):
    from ..cobit.sandbox_gsm8k import predict_answer
    return predict_answer(text, timeout_s)


def numbers_equal(a, b) -> bool:
    from ..cobit.sandbox_gsm8k import _numbers_equal
    return bool(_numbers_equal(a, b))


def gold_answer(answer: str):
    from ..cobit.sandbox_gsm8k import _extract_gold_answer
    return _extract_gold_answer(answer)


def exec_match_rate(cfg, rows, gen, timeout_s: float = 2.0) -> float:
    """TinyGSM validation: share of rows whose generated program returns the reference program's value."""
    tok = tokenizer(str(cfg.data.tokenizer_name))
    hits = total = 0
    for r, g in zip(rows, gen):
        ref = predict(decode_answer(tok, r["ids"], r["plen"])[0], timeout_s)
        if ref is None:
            continue
        total += 1
        hits += numbers_equal(predict(decode_answer(tok, g, r["plen"])[0], timeout_s), ref)
    return hits / max(total, 1)


def bootstrap_ci(correct: np.ndarray, n_boot: int, seed: int = 0):
    """Percentile bootstrap of the accuracy (CoBit's gsm8k_eval.bootstrap_ci): (mean, lo, hi)."""
    n = len(correct)
    if n == 0:
        return 0.0, 0.0, 0.0
    if n_boot <= 1:
        acc = float(correct.mean())
        return acc, acc, acc
    rng = np.random.default_rng(seed)
    means = correct[rng.integers(0, n, size=(n_boot, n))].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(means.mean()), float(lo), float(hi)


def first_executable(answers: Sequence) -> tuple[Optional[object], int]:
    """Resample-until-it-runs over draws in order: ``(the first non-None answer, draws used)``; all None ->
    ``(None, len(answers))``.  Needs no gold answer."""
    for j, a in enumerate(answers):
        if a is not None:
            return a, j + 1
    return None, len(answers)


def majority(answers: Sequence) -> Optional[object]:
    """Most frequent non-None answer (ties: first seen), CoBit's maj@k vote over executed answers."""
    vals = [a for a in answers if a is not None]
    if not vals:
        return None
    keyed = [(round(float(v), 6) if isinstance(v, float) else v) for v in vals]
    best = Counter(keyed).most_common(1)[0][0]
    return vals[keyed.index(best)]
