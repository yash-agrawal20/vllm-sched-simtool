# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Calibrated ``TimingFn`` for the Step 2 ``Simulator``.

``CalibratedTimingFn`` loads per-config coefficients produced by
``fit_timing_model.py`` (``timing_calibration.json``) and returns a per-request
run duration matching Step 2's exact ``TimingFn`` signature
(``Callable[[Request], float]``), so it drops into
``Simulator(..., timing_fn=CalibratedTimingFn(...))`` with no other change.

Duration model, v2 (TWO-COMPONENT: prefill + decode):

    duration = prefill_component(num_prompt_tokens)
             + decode_component(max_tokens)

    prefill_component = prefill_slope * num_prompt_tokens + prefill_intercept
    decode_component  = decode_slope  * max_tokens        + decode_intercept

This SUPERSEDES the earlier v1 "prefill treated as zero" decision. v1 dropped
the prefill term because the only prefill data then available came from
contended runs, where ``ttft_s ~ prompt_len`` fit with R^2 ~= 0 (ttft was
dominated by queueing, not prefill compute) -- adding it back caused a ~1474x
overestimate from double-counting queueing. The fix was to profile prefill
under zero queueing (``max_inflight=1``, wide inter-arrival spacing) so TTFT is
attributable to prefill compute alone. That clean data now fits with a real,
small, monotonic signal (R^2 ~= 0.79 at tok256, ~0.24 at tok1024), so the
prefill term is restored. Full rationale: Thesis/Claude MD Files/tool_log.md,
2026-10-11 entries ("Clean prefill data collected ...").

Tensor-parallel keying (``tp_size``):

  * ``tp_size`` defaults to ``1`` (single GPU, every calibration point collected
    this semester). When ``tp_size == 1`` the decode and prefill keys stay in
    today's EXACT unprefixed format (``"seqs{N}_tok{M}"`` and ``"{M}"``), so all
    existing single-GPU results are byte-identical -- adding this dimension is
    zero-regression for ``tp_size=1``.
  * When ``tp_size != 1`` the keys gain a ``_tp{tp_size}`` suffix:
    ``"seqs{N}_tok{M}_tp{T}"`` (decode, both the default table and
    ``decode_by_policy``) and ``"{M}_tp{T}"`` (prefill).
  * NO SILENT FALLBACK from a missing TP-specific key to the ``tp_size=1`` data.
    If ``tp_size != 1`` and the TP-aware decode OR prefill key is absent, a
    ``ValueError`` is raised naming the requested ``tp_size`` and listing the
    TP-aware keys (if any) that DO exist. This is DELIBERATELY DIFFERENT from the
    ``decode_by_policy`` -> default-policy fallback below: reusing single-GPU
    coefficients to model a 2-GPU run would be a confident wrong number (TP
    changes per-step compute and communication cost), whereas a missing
    policy-specific fit safely degrades to the FCFS default. A future editor must
    NOT "unify" these two behaviours -- the tp mismatch must keep raising. No
    real TP != 1 coefficients exist yet (pending hardware calibration, task
    dispatched 2026-11-12); this scaffolding raises until they land.

Keying:

  * The DECODE component uses a TWO-TIER lookup, both by EXACT MATCH on the
    ``(max_num_seqs, max_num_tokens)`` pair -> ``"seqs{N}_tok{M}"`` key (plus the
    ``_tp{T}`` suffix when ``tp_size != 1``; no interpolation or
    nearest-neighbour fallback):
      1. POLICY-SPECIFIC first: if ``policy`` has an entry for this
         ``"seqs{N}_tok{M}"`` under the top-level ``"decode_by_policy"`` dict,
         that fit is used. These are fit from real runs of that specific policy
         (different schedulers batch decode steps differently, so their
         per-token decode service time differs). Currently ONLY
         ``autellix`` at ``seqs8_tok256`` has such a fit (pooled real-PLAS
         LATS+ShareGPT runs).
      2. GENERAL fall-back: otherwise the default per-``(seqs,tok)``
         ``decode_slope``/``decode_intercept`` fields are used. These were fit
         from FCFS data and are what ``policy="fcfs"`` (the default) always
         uses. A missing policy-specific fit is NORMAL and never raises; only a
         ``(seqs,tok)`` pair with NO decode fit at all (default or otherwise)
         raises ``ValueError`` naming the available keys.
  * The PREFILL component is POLICY-INDEPENDENT and is looked up by
    ``max_num_tokens`` ONLY (under the
    top-level ``"prefill_by_max_num_tokens"`` dict). Prefill profiling was
    concurrency-independent by construction (one request at a time), so it
    depends only on the chunked-prefill budget, not on ``max_num_seqs``. A
    ``max_num_tokens`` with no prefill fit raises ``ValueError`` (no silent
    fall-back to zero).

The old per-``(seqs,tok)`` ``prefill_slope``/``prefill_intercept`` fields in
``timing_calibration.json`` are superseded and unused; see the comment there.
"""

from __future__ import annotations

import json
import os

from vllm.v1.request import Request

DEFAULT_CALIBRATION_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "calibration",
    "llama3_1b_a100_40gb.json",
)

# Regression fits can yield a small negative intercept, so short prompts /
# outputs can produce a nonpositive raw duration. A discrete-event run needs a
# strictly positive service time (a zero/negative duration would schedule a
# completion at or before the admission time and break event ordering), so the
# returned value is floored to this epsilon.
_MIN_DURATION = 1e-3


class CalibratedTimingFn:
    """A ``TimingFn`` calibrated to one real ``(max_num_seqs, max_num_tokens)``
    config, optionally to a specific scheduling ``policy`` and ``tp_size``.

    DECODE component: TWO-TIER exact-match lookup of
    ``f"seqs{max_num_seqs}_tok{max_num_tokens}"`` (``tp_size=1``) or
    ``f"seqs{max_num_seqs}_tok{max_num_tokens}_tp{tp_size}"`` (``tp_size!=1``). A
    policy-specific fit under ``"decode_by_policy"[policy]`` is used when present;
    otherwise the default per-``(seqs,tok)`` fit (FCFS-derived) is used.
    ``policy="fcfs"`` (the default) always uses the default fit. A missing
    policy-specific fit falls back silently; only a ``(seqs,tok[,tp])`` with NO
    decode fit at all raises ``ValueError``. Currently only ``autellix`` at
    ``seqs8_tok256`` has a policy-specific decode fit (pooled real-PLAS runs).
    PREFILL component (policy-independent): lookup by ``max_num_tokens`` only
    (``tp_size=1``) or ``f"{max_num_tokens}_tp{tp_size}"`` (``tp_size!=1``), under
    ``"prefill_by_max_num_tokens"`` (``ValueError`` if that budget has no prefill
    fit -- no silent fall-back to zero).

    ``tp_size`` (default ``1``, single GPU): when ``!= 1`` every lookup key gains
    a ``_tp{tp_size}`` suffix and a missing TP-aware key raises ``ValueError``
    naming the requested ``tp_size`` -- it NEVER silently falls back to the
    ``tp_size=1`` coefficients (unlike the policy fallback above, which is a
    deliberate, safe degradation). No real ``tp_size != 1`` data exists yet. See
    the module docstring.
    """

    def __init__(
        self,
        max_num_seqs: int,
        max_num_tokens: int,
        calibration_path: str = DEFAULT_CALIBRATION_PATH,
        policy: str = "fcfs",
        tp_size: int = 1,
    ) -> None:
        self.max_num_seqs = max_num_seqs
        self.max_num_tokens = max_num_tokens
        self.calibration_path = calibration_path
        self.policy = policy
        self.tp_size = tp_size
        # tp_size=1 keeps today's unprefixed key format (zero regression); any
        # other tp_size gets a "_tp{N}" suffix on BOTH the decode and prefill
        # keys. There is intentionally NO fallback from a missing "_tp{N}" key to
        # the tp_size=1 entry -- see below and the module docstring.
        tp_suffix = "" if tp_size == 1 else f"_tp{tp_size}"
        self.key = f"seqs{max_num_seqs}_tok{max_num_tokens}{tp_suffix}"

        with open(calibration_path) as f:
            calibration = json.load(f)
        if self.key not in calibration:
            if tp_size != 1:
                # NO SILENT FALLBACK TO tp_size=1. This is DELIBERATELY unlike
                # the decode_by_policy -> default-policy fallback further down:
                # modelling a multi-GPU run with single-GPU coefficients would be
                # a confident wrong number. Do NOT "fix" this into a fallback.
                tp_keys = ", ".join(
                    k
                    for k in sorted(calibration.keys())
                    if k.startswith("seqs") and f"_tp{tp_size}" in k
                ) or "(none)"
                raise ValueError(
                    f"no TP-aware calibration for {self.key!r} "
                    f"(max_num_seqs={max_num_seqs}, "
                    f"max_num_tokens={max_num_tokens}, tp_size={tp_size}); "
                    f"no fallback to the tp_size=1 fit is allowed. Available "
                    f"tp_size={tp_size} decode keys: {tp_keys}"
                )
            available = ", ".join(
                k
                for k in sorted(calibration.keys())
                if k.startswith("seqs")
            )
            raise ValueError(
                f"no calibration for {self.key!r} "
                f"(max_num_seqs={max_num_seqs}, "
                f"max_num_tokens={max_num_tokens}, tp_size={tp_size}); exact "
                f"match required, no interpolation. Available decode keys: "
                f"{available}"
            )
        c = calibration[self.key]
        # DECODE: prefer a policy-specific fit for this (seqs,tok) if one
        # exists; otherwise fall back to the default FCFS-derived fit. A missing
        # policy-specific fit is normal and never raises -- only a (seqs,tok)
        # with no default decode fit at all would (handled above).
        policy_decode = (
            calibration.get("decode_by_policy", {})
            .get(policy, {})
            .get(self.key)
        )
        if policy_decode is not None:
            self.decode_source = f"decode_by_policy[{policy!r}]"
            self.decode_slope = policy_decode["decode_slope"]
            self.decode_intercept = policy_decode["decode_intercept"]
        else:
            self.decode_source = "default"
            self.decode_slope = c["decode_slope"]
            self.decode_intercept = c["decode_intercept"]

        # Prefill fit is keyed by max_num_tokens ONLY (concurrency-independent
        # by construction -- profiled one request at a time). No silent
        # fall-back to zero if the budget is uncalibrated.
        prefill_table = calibration.get("prefill_by_max_num_tokens", {})
        # Same TP-aware keying as decode: tp_size=1 -> "{max_num_tokens}"
        # (unchanged), else "{max_num_tokens}_tp{tp_size}". No fallback from a
        # missing "_tp{N}" prefill key to the tp_size=1 budget entry.
        tok_key = f"{max_num_tokens}{tp_suffix}"
        if tok_key not in prefill_table:
            if tp_size != 1:
                tp_prefill_keys = ", ".join(
                    k
                    for k in sorted(prefill_table.keys())
                    if k.endswith(f"_tp{tp_size}")
                ) or "(none)"
                raise ValueError(
                    f"no TP-aware prefill fit for {tok_key!r} "
                    f"(max_num_tokens={max_num_tokens}, tp_size={tp_size}); no "
                    f"fallback to the tp_size=1 prefill fit is allowed. "
                    f"Available tp_size={tp_size} prefill budgets: "
                    f"{tp_prefill_keys}"
                )
            available_tok = ", ".join(sorted(prefill_table.keys()))
            raise ValueError(
                f"no prefill fit for max_num_tokens={max_num_tokens} "
                f"(tp_size={tp_size}); prefill is keyed by token budget only. "
                f"Available budgets: {available_tok}"
            )
        p = prefill_table[tok_key]
        self.prefill_slope = p["prefill_slope"]
        self.prefill_intercept = p["prefill_intercept"]

    def prefill_component(self, num_prompt_tokens: int) -> float:
        return self.prefill_slope * num_prompt_tokens + self.prefill_intercept

    def decode_component(self, max_tokens: int) -> float:
        return self.decode_slope * max_tokens + self.decode_intercept

    def __call__(self, request: Request) -> float:
        # v2: prefill + decode atomic service time (see module docstring).
        duration = self.prefill_component(
            request.num_prompt_tokens
        ) + self.decode_component(request.max_tokens)
        return max(duration, _MIN_DURATION)
