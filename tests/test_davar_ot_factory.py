"""Unit tests for the Davar Old Testament Audio Factory modules."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

FACTORY_DIR = Path(__file__).resolve().parents[1] / "experiments" / "davar-ot-factory"
if str(FACTORY_DIR) not in sys.path:
    sys.path.insert(0, str(FACTORY_DIR))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, FACTORY_DIR / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_OT_TEXT = _load("ot_text")
_DASH = _load("render_dashboard")


def test_parse_vpl_lines_and_script_transliteration() -> None:
    lines = [
        "GEN 1:1 आदि में परमेश्वर ने आकाश और पृथ्वी की सृष्टि की।",
        "GEN 1:2 और पृथ्वी बेडौल और सुनसान पड़ी थी।",
        "MAT 1:1 पुस्तक की वंशावली",
    ]
    parsed = _OT_TEXT.parse_vpl_lines(lines)
    assert "GEN" in parsed and 1 in parsed["GEN"]
    assert parsed["GEN"][1][2].startswith("और")
    assert parsed["MAT"][1][1] == "पुस्तक की वंशावली"

    deva_toks = _OT_TEXT.text_to_mms_fa_tokens("हे प्रभु यीशु मसीह!", "Deva")
    assert deva_toks == ["he", "prabhu", "yiishu", "masiih"]

    cyrl_toks = _OT_TEXT.text_to_mms_fa_tokens("На початку створив Бог небо та землю.", "Cyrl")
    assert "pochatku" in cyrl_toks and "boh" in cyrl_toks

    lat_toks = _OT_TEXT.text_to_mms_fa_tokens("Vàno vòhe — Kútu!", "Latn")
    assert lat_toks == ["vano", "vohe", "kutu"]


def test_detect_timestamp_offset_catches_plus_one_shift() -> None:
    # Construct 20 verses with varying lengths where duration_i matches text_{i+1}
    texts = [
        "short",
        "this is a very much longer verse with many words to create strong signal",
        "tiny",
        "another extraordinarily long verse spanning over eighty characters in length here",
        "ok",
        "medium length sentence here now",
    ] * 4
    # Audio duration i reflects text[i+1] length
    records = [(i + 1, float(len(texts[i + 1])) * 0.12, texts[i]) for i in range(len(texts) - 1)]
    res = _OT_TEXT.detect_timestamp_offset(records)
    assert res["is_shifted"] is True
    assert res["best_offset"] == 1
    assert res["r_plus1"] > 0.9


def test_evaluate_holdout_gate_pass_and_fail() -> None:
    passing = {
        "min_rms": 0.04,
        "mean_dur_ratio": 1.02,
        "mean_speaker_sim": 0.78,
        "gt_speaker_sim": 0.80,
        "mean_gates_passed": 6.6,
        "mean_mms_chrf": 68.0,
        "gt_mms_chrf": 72.0,
    }
    assert _OT_TEXT.evaluate_holdout_gate(passing)["passed"] is True

    failing = {
        "min_rms": 0.001,
        "mean_dur_ratio": 1.9,
        "mean_speaker_sim": 0.45,
        "gt_speaker_sim": 0.80,
        "mean_gates_passed": 4.2,
        "mean_mms_chrf": 30.0,
        "gt_mms_chrf": 72.0,
    }
    verdict = _OT_TEXT.evaluate_holdout_gate(failing)
    assert verdict["passed"] is False
    assert len(verdict["reasons"]) == 5


def test_dashboard_html_renders_cleanly() -> None:
    html_out = _DASH.build_dashboard_html(
        [
            {
                "vm": "ot-factory-1",
                "languages": {
                    "ahr": {
                        "iso": "ahr",
                        "state": "DONE_OT",
                        "ot_done_chapters": 100,
                        "ot_total_chapters": 100,
                        "ot_done_verses": 5308,
                        "ot_total_verses": 5308,
                        "ot_audio_hours": 12.4,
                        "attempts": [{"passed": True, "mean_speaker_sim": 0.82, "mean_gates_passed": 6.5}],
                    }
                },
            }
        ]
    )
    assert "Davar Old Testament Audio Factory" in html_out
    assert "AI-Voiced First-Draft Preview" in html_out
    assert "DONE_OT" in html_out
    assert "vid" in html_out  # Batch C table present
