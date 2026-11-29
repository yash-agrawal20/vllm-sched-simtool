# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the Qwen2.5-7B-Instruct decode-only timing calibration.

These exercise the SEPARATE ``timing_calibration_qwen7b.json`` file (TP=1 and
TP=2 decode fits, zero prefill placeholder) via ``CalibratedTimingFn``'s
existing ``calibration_path`` parameter -- a pure data addition, no code change.
They deliberately assert nothing about the default (Llama-3.2-1B-Instruct)
``timing_calibration.json``; that file's own test_timing_model.py suite proves
it is untouched. One guard here confirms the two files are genuinely distinct
(no silent model-identity collision).
"""

from __future__ import annotations

import json
import math
import os

import pytest

from simtool.timing_model import DEFAULT_CALIBRATION_PATH, CalibratedTimingFn

# Calibration files ship inside the package under simtool/calibration/.
CALIB_DIR = os.path.join(
    os.path.dirname(DEFAULT_CALIBRATION_PATH)
)
CALIB_QWEN = os.path.join(CALIB_DIR, "qwen2_5_7b_a100_40gb_tp.json")
CALIB_DEFAULT = DEFAULT_CALIBRATION_PATH


def _make_request_for(prompt_tokens: int, output_tokens: int):
    from simtool.policy_adapter import make_request

    return make_request(
        "r-0",
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        arrival_time=0.0,
    )


def test_qwen_tp1_loads_and_matches_json():
    with open(CALIB_QWEN) as f:
        calib = json.load(f)
    entry = calib["seqs8_tok256"]

    fn = CalibratedTimingFn(8, 256, calibration_path=CALIB_QWEN, tp_size=1)
    assert fn.key == "seqs8_tok256"
    assert fn.tp_size == 1
    assert fn.decode_source == "default"
    assert fn.decode_slope == entry["decode_slope"]
    assert fn.decode_intercept == entry["decode_intercept"]
    # Prefill is the deliberate zero placeholder.
    assert fn.prefill_slope == 0
    assert fn.prefill_intercept == 0
    assert fn.prefill_component(900) == 0.0


def test_qwen_tp2_loads_and_matches_json():
    with open(CALIB_QWEN) as f:
        calib = json.load(f)
    entry = calib["seqs8_tok256_tp2"]

    fn = CalibratedTimingFn(8, 256, calibration_path=CALIB_QWEN, tp_size=2)
    assert fn.key == "seqs8_tok256_tp2"
    assert fn.tp_size == 2
    assert fn.decode_source == "default"
    assert fn.decode_slope == entry["decode_slope"]
    assert fn.decode_intercept == entry["decode_intercept"]
    assert fn.prefill_slope == 0
    assert fn.prefill_intercept == 0


def test_qwen_durations_positive_and_finite():
    """Both TP configs must return strictly positive, finite service times for
    realistic (prompt, output) sizes."""
    for tp in (1, 2):
        fn = CalibratedTimingFn(8, 256, calibration_path=CALIB_QWEN, tp_size=tp)
        for prompt, out in ((485, 86), (64, 16), (900, 256), (32, 1)):
            d = fn(_make_request_for(prompt, out))
            assert d > 0.0
            assert math.isfinite(d)


def test_qwen_tp1_and_tp2_differ():
    """The TP=1 and TP=2 decode fits are genuinely different coefficients
    (TP changes per-token decode service time), not a copied placeholder."""
    fn1 = CalibratedTimingFn(8, 256, calibration_path=CALIB_QWEN, tp_size=1)
    fn2 = CalibratedTimingFn(8, 256, calibration_path=CALIB_QWEN, tp_size=2)
    assert fn1.decode_slope != fn2.decode_slope
    assert fn1.decode_intercept != fn2.decode_intercept
    # TP=2 (2 GPUs) decodes faster per token than TP=1.
    assert fn2.decode_slope < fn1.decode_slope


def test_qwen_file_is_separate_from_default():
    """No model-identity collision: the Qwen file and the default Llama-1B file
    are distinct, and the Qwen file's seqs8_tok256 decode fit differs from the
    default file's same-key entry."""
    with open(CALIB_QWEN) as f:
        qwen = json.load(f)
    with open(CALIB_DEFAULT) as f:
        default = json.load(f)
    # The default file carries no Qwen TP=2 key; the Qwen file does.
    assert "seqs8_tok256_tp2" in qwen
    assert "seqs8_tok256_tp2" not in default
    # Same key, different numbers -> they would have collided if merged.
    assert (
        qwen["seqs8_tok256"]["decode_slope"]
        != default["seqs8_tok256"]["decode_slope"]
    )


def test_qwen_tp3_raises_no_silent_fallback():
    """An uncalibrated TP (tp_size=3) must raise, never fall back to the TP=1 or
    TP=2 Qwen coefficients."""
    with pytest.raises(ValueError) as excinfo:
        CalibratedTimingFn(8, 256, calibration_path=CALIB_QWEN, tp_size=3)
    assert "tp_size=3" in str(excinfo.value)
