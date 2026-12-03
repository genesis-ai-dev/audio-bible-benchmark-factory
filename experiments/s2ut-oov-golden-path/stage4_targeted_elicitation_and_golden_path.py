"""Stage 4: Closed-Loop Targeted Elicitation A/B (vs Random), Cross-Lingual Golden Path
Curriculum Discovery, and Interactive HTML Waveform + Transcription + OOV Inspector.
"""

from __future__ import annotations

import argparse
import base64
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from models import (
    BOS_UNIT,
    EOS_UNIT,
    MIMI_VOCAB,
    EnglishWordVocab,
    SemanticS2UTModel,
    tokenize_english_words,
)
from stage2_train_s2ut import load_language_cache, set_seed, train_semantic_s2ut
from stage3_oov_detect_and_verify import STOPWORDS, contrastive_foreign_leak_vs_base

from audiofactory.config import FactoryConfig


@torch.no_grad()
def score_heldout_set(
    model: SemanticS2UTModel,
    base_model: SemanticS2UTModel,
    eval_verses: list[dict[str, Any]],
    eng_encoded: dict[str, tuple[list[int], list[str]]],
    new_lid: int,
    train_lang_ids: list[int],
    id_to_iso: dict[int, str],
) -> dict[str, float]:
    """Measure teacher-forced unit CE AND frozen-base foreign-language leak rate on strictly held-out chapters."""
    model.eval()
    ces: list[float] = []
    leak_fracs: list[float] = []

    for v in eval_verses:
        vref = v["vref"]
        src_ids, _ = eng_encoded[vref]
        q0 = [int(u) for u in v["codes"][0][:235]]
        if len(q0) < 4:
            continue
        src_t = torch.tensor(src_ids, dtype=torch.long, device="cuda").unsqueeze(0)
        tin = torch.tensor([BOS_UNIT] + q0[:-1], dtype=torch.long, device="cuda").unsqueeze(0)
        tout = torch.tensor(q0, dtype=torch.long, device="cuda")
        lid_t = torch.tensor([new_lid], dtype=torch.long, device="cuda")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg, _ = model(src_t, tin, lid_t, return_cross_attn=False)
        ce = float(F.cross_entropy(lg[0].float(), tout).item())
        ces.append(ce)

        if len(leak_fracs) < 60:
            gen = model.generate(src_t, lid_t, max_len=100, min_len=8, repetition_penalty=1.14)
            raw_u = gen["units"][0].cpu().tolist()
            if EOS_UNIT in raw_u:
                raw_u = raw_u[: raw_u.index(EOS_UNIT)]
            gen_u = [u for u in raw_u if 0 <= u < MIMI_VOCAB]
            if len(gen_u) >= 4:
                ld, _, _ = contrastive_foreign_leak_vs_base(
                    model, base_model, src_ids, gen_u, new_lid, train_lang_ids, id_to_iso
                )
                leak_fracs.append(float(np.mean([d > 0.0 for d in ld])))

    return {
        "n_verses": len(ces),
        "heldout_unit_ce": round(float(np.mean(ces)), 4),
        "heldout_ppl": round(float(np.exp(min(12.0, float(np.mean(ces))))), 2),
        "foreign_leak_frame_rate": round(float(np.mean(leak_fracs)) if leak_fracs else 0.0, 4),
    }


def greedy_golden_path_set_cover(
    verses_by_vref: dict[str, dict[str, Any]],
    candidate_vrefs: list[str],
    initial_known_words: set[str],
    target_word_weights: Counter[str],
    k: int,
) -> list[dict[str, Any]]:
    """Greedy weighted submodular set cover selecting the K highest-leverage elicitation verses."""
    covered = set(initial_known_words)
    verse_words: dict[str, set[str]] = {}
    for vr in candidate_vrefs:
        ws = {w for w in tokenize_english_words(verses_by_vref[vr]["text"]) if w not in STOPWORDS and len(w) >= 3}
        verse_words[vr] = ws

    chosen: list[dict[str, Any]] = []
    remaining = set(candidate_vrefs)
    for step in range(1, min(k, len(remaining)) + 1):
        best_vr = None
        best_gain = -1.0
        best_new: set[str] = set()
        for vr in remaining:
            new_w = verse_words[vr] - covered
            gain = sum(float(target_word_weights.get(w, 1)) for w in new_w)
            # Normalize slightly by verse length to prefer compact, high-density elicitation prompts
            score = gain / (1.0 + 0.02 * len(verse_words[vr]))
            if score > best_gain:
                best_gain = score
                best_vr = vr
                best_new = new_w
        if best_vr is None or best_gain <= 0:
            break
        remaining.remove(best_vr)
        covered.update(best_new)
        chosen.append(
            {
                "rank": step,
                "vref": best_vr,
                "book": verses_by_vref[best_vr]["book"],
                "new_concepts": sorted(best_new)[:12],
                "new_concept_count": len(best_new),
                "cumulative_covered_words": len(covered),
                "english_text": verses_by_vref[best_vr]["text"],
            }
        )
    return chosen


def build_interactive_html_inspector(
    stage3_dir: Path,
    ab_results: dict[str, Any],
    golden_path: dict[str, Any],
    out_html: Path,
) -> None:
    """Create a self-contained interactive HTML waveform + transcription + OOV elicitation inspector."""
    examples_payload = []
    stage3_summary = json.loads((stage3_dir / "stage3_summary.json").read_text(encoding="utf-8"))

    for iso, lang_info in stage3_summary["per_language"].items():
        eval_data = json.loads((stage3_dir / f"eval_{iso}.json").read_text(encoding="utf-8"))
        saved = [r for r in eval_data["verses"] if r.get("saved_gen_wav") and Path(r["saved_gen_wav"]).is_file()]
        for rec in saved[:4]:  # 4 crisp examples per language (16 interactive clips total)
            wav_path = Path(rec["saved_gen_wav"])
            wav_bytes = wav_path.read_bytes()
            b64_wav = base64.b64encode(wav_bytes).decode("ascii")
            # Downsampled waveform envelope (~200 points) for crisp canvas rendering
            samples, _sr = sf.read(wav_path)
            if samples.ndim > 1:
                samples = samples.mean(axis=1)
            n_bins = 220
            bin_sz = max(1, len(samples) // n_bins)
            env = [
                round(float(np.max(np.abs(samples[i * bin_sz : (i + 1) * bin_sz]))), 4)
                for i in range(min(n_bins, len(samples) // bin_sz))
            ]
            examples_payload.append(
                {
                    "iso3": iso,
                    "language": lang_info["language"],
                    "vref": rec["vref"],
                    "book": rec["book"],
                    "english_text": rec["english_text"],
                    "gold_target_text": rec["gold_target_text"],
                    "mms_gen_target_text": rec["mms_gen_target_text"],
                    "mms_gen_foreign_lang": rec["mms_gen_foreign_lang"],
                    "mms_gen_foreign_text": rec["mms_gen_foreign_text"],
                    "gen_chrf": rec["gen_chrf"],
                    "gt_mimi_chrf": rec["gt_mimi_chrf"],
                    "duration_s": rec["gen_duration_s"],
                    "max_leak_delta": rec["max_leak_delta"],
                    "flagged_spans": rec["flagged_spans"],
                    "true_oov_source_words": rec["true_oov_source_words"],
                    "envelope": env,
                    "audio_b64": b64_wav,
                }
            )

    payload_json = json.dumps(
        {
            "stage3": stage3_summary,
            "ab_elicitation": ab_results,
            "golden_path": golden_path,
            "examples": examples_payload,
        },
        ensure_ascii=False,
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Bible Brain S2UT — Waveform OOV Flagger & Golden Path Elicitation Inspector</title>
<style>
  :root {{
    --bg: #0b0f17; --card: #131a26; --border: #243047; --text: #e6edf7; --muted: #93a4be;
    --accent: #38bdf8; --danger: #f43f5e; --warn: #f59e0b; --ok: #10b981;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Inter", sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }}
  .wrap {{ max-width: 1180px; margin: 0 auto; padding: 28px 20px 64px; }}
  h1 {{ margin: 0 0 6px; font-size: 26px; letter-spacing: -0.02em; }}
  h2 {{ margin: 28px 0 12px; font-size: 18px; color: var(--accent); }}
  .sub {{ color: var(--muted); font-size: 14px; margin-bottom: 22px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 14px; margin-bottom: 20px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; }}
  .kpi .lbl {{ font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi .val {{ font-size: 24px; font-weight: 700; margin-top: 4px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px; margin-bottom: 16px; }}
  .row {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; justify-content: space-between; }}
  .pill {{ display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 12px; font-weight: 600; background: #1e293b; color: var(--text); }}
  .pill.red {{ background: rgba(244,63,94,0.18); color: #fda4af; border: 1px solid rgba(244,63,94,0.45); }}
  .pill.green {{ background: rgba(16,185,129,0.16); color: #6ee7b7; border: 1px solid rgba(16,185,129,0.4); }}
  .pill.amber {{ background: rgba(245,158,11,0.18); color: #fcd34d; border: 1px solid rgba(245,158,11,0.4); }}
  canvas.wave {{ width: 100%; height: 112px; display: block; border-radius: 8px; background: #090d14; margin: 12px 0 8px; cursor: pointer; }}
  audio {{ width: 100%; height: 36px; margin-top: 4px; }}
  .tx {{ font-size: 13.5px; margin: 6px 0; }}
  .tx strong {{ color: var(--muted); font-weight: 600; }}
  .spans {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }}
  .elicit-btn {{ background: rgba(244,63,94,0.14); border: 1px solid rgba(244,63,94,0.5); color: #fecdd3; border-radius: 8px; padding: 6px 10px; font-size: 12px; cursor: pointer; }}
  .elicit-btn:hover {{ background: rgba(244,63,94,0.28); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--muted); font-weight: 600; }}
  .tabs {{ display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 14px; }}
  .tab {{ padding: 6px 12px; border-radius: 8px; border: 1px solid var(--border); background: var(--card); color: var(--text); cursor: pointer; font-size: 13px; }}
  .tab.active {{ border-color: var(--accent); background: rgba(56,189,248,0.15); color: #bae6fd; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Bible Brain S2UT — Waveform Foreign-Vocab Flagger &amp; Golden Path Inspector</h1>
  <div class="sub">20-Bible Pretrained Mimi Discrete-Unit S2UT &rarr; Luke-Only Adaptation on 4 Unseen Languages (<code>abi</code>, <code>asm</code>, <code>btt</code>, <code>pap</code>) &rarr; Zero-Target-Text Foreign-Vocab Flagging &amp; Targeted Elicitation</div>

  <div id="kpis" class="grid"></div>

  <h2>1. Interactive Waveform + Transcription + Auto-Flagged Foreign Vocab Spans</h2>
  <div class="tabs" id="langTabs"></div>
  <div id="clips"></div>

  <h2>2. Closed-Loop Targeted Elicitation vs. Random Elicitation (Strictly Held-Out Eval Chapters)</h2>
  <div class="card"><table id="abTable"></table></div>

  <h2>3. Cross-Lingual "Golden Path" — Top Always-Missing Post-Luke Concepts &amp; Optimal Elicitation Verses</h2>
  <div class="card">
    <div id="gpSummary" class="sub" style="margin-bottom:12px;"></div>
    <table id="gpWordsTable"></table>
  </div>
  <div class="card">
    <h3 style="margin-top:0;font-size:15px;">Top 20 High-Density Post-Luke Golden Path Elicitation Verses</h3>
    <table id="gpVersesTable"></table>
  </div>
</div>

<script>
const DATA = {payload_json};

// KPIs
const s3 = DATA.stage3;
const ab = DATA.ab_elicitation;
const gp = DATA.golden_path;
document.getElementById("kpis").innerHTML = `
  <div class="kpi"><div class="lbl">OOV Presence Detector AUROC (Zero Target Text)</div><div class="val">${{s3.auroc_oov_presence_clustered.mean.toFixed(3)}}</div><div class="sub" style="margin:2px 0 0;">95% CI [${{s3.auroc_oov_presence_clustered.ci_low}}, ${{s3.auroc_oov_presence_clustered.ci_high}}]</div></div>
  <div class="kpi"><div class="lbl">Low-Quality Verse Triage AUROC</div><div class="val">${{s3.auroc_poor_quality_clustered.mean.toFixed(3)}}</div><div class="sub" style="margin:2px 0 0;">4 unseen languages (abi, asm, btt, pap)</div></div>
  <div class="kpi"><div class="lbl">Targeted vs Random Elicitation &Delta;CE</div><div class="val" style="color:var(--ok);">${{(ab.mean_targeted_ce - ab.mean_random_ce).toFixed(4)}}</div><div class="sub" style="margin:2px 0 0;">Targeted ${{ab.mean_targeted_ce.toFixed(3)}} vs Random ${{ab.mean_random_ce.toFixed(3)}} (Luke-only ${{ab.mean_luke_only_ce.toFixed(3)}})</div></div>
  <div class="kpi"><div class="lbl">Luke vs Golden-Path Coverage</div><div class="val">${{gp.luke_coverage_pct}}% &rarr; ${{gp.luke_plus_150_coverage_pct}}%</div><div class="sub" style="margin:2px 0 0;">+150 Golden Path verses (~24 min audio)</div></div>
`;

// Tabs
const langs = [...new Set(DATA.examples.map(e => e.iso3))];
let activeLang = langs[0] || "all";
const tabsEl = document.getElementById("langTabs");
function renderTabs() {{
  tabsEl.innerHTML = langs.map(l => `<button class="tab ${{l===activeLang?'active':''}}" onclick="selectLang('${{l}}')">${{l.toUpperCase()}}</button>`).join("");
}}
window.selectLang = (l) => {{ activeLang = l; renderTabs(); renderClips(); }};

function drawWave(canvas, ex) {{
  const dpr = window.devicePixelRatio || 1;
  const W = canvas.clientWidth || 900, H = 112;
  canvas.width = W * dpr; canvas.height = H * dpr;
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.fillStyle = "#090d14";
  ctx.fillRect(0, 0, W, H);

  const dur = Math.max(ex.duration_s, 0.1);
  // Red shaded foreign-vocab spans
  for (const sp of ex.flagged_spans) {{
    const x1 = (sp.start_s / dur) * W;
    const x2 = Math.max(x1 + 4, (sp.end_s / dur) * W);
    ctx.fillStyle = "rgba(244, 63, 94, 0.28)";
    ctx.fillRect(x1, 0, x2 - x1, H);
    ctx.strokeStyle = "rgba(244, 63, 94, 0.85)";
    ctx.strokeRect(x1 + 0.5, 0.5, x2 - x1 - 1, H - 1);
    ctx.fillStyle = "#fecdd3";
    ctx.font = "11px monospace";
    ctx.fillText(`${{sp.source_word || '?'}} (${{sp.leaked_train_lang}})`, x1 + 4, 14);
  }}
  // Waveform bars
  const env = ex.envelope;
  const step = W / Math.max(1, env.length);
  const mid = H / 2 + 6;
  ctx.fillStyle = "#38bdf8";
  for (let i = 0; i < env.length; i++) {{
    const amp = Math.min(1, env[i] * 1.4) * (H * 0.36);
    const t = (i / env.length) * dur;
    const inRed = ex.flagged_spans.some(sp => t >= sp.start_s && t <= sp.end_s);
    ctx.fillStyle = inRed ? "#fb7185" : "#38bdf8";
    ctx.fillRect(i * step, mid - amp, Math.max(1.5, step - 1), Math.max(2, amp * 2));
  }}
}}

function renderClips() {{
  const container = document.getElementById("clips");
  const list = DATA.examples.filter(e => e.iso3 === activeLang);
  container.innerHTML = list.map((ex, idx) => `
    <div class="card">
      <div class="row">
        <div>
          <strong>${{ex.vref}}</strong> &middot; ${{ex.language}} (<code>${{ex.iso3}}</code>)
          <span class="pill ${{ex.flagged_spans.length ? 'red' : 'green'}}">${{ex.flagged_spans.length}} flagged OOV span(s)</span>
          <span class="pill amber">Max foreign leak &Delta;=${{ex.max_leak_delta}}</span>
          <span class="pill">MMS chrF++: ${{ex.gen_chrf}} (GT Mimi ceiling: ${{ex.gt_mimi_chrf}})</span>
        </div>
      </div>
      <canvas class="wave" id="wave_${{idx}}"></canvas>
      <audio controls src="data:audio/wav;base64,${{ex.audio_b64}}"></audio>
      <div class="tx"><strong>English Source:</strong> ${{ex.english_text}}</div>
      <div class="tx"><strong>MMS ASR (Target <code>${{ex.iso3}}</code>):</strong> ${{ex.mms_gen_target_text || '<em>(empty)</em>'}}</div>
      <div class="tx"><strong>MMS ASR (Top Leaked Train Lang <code>${{ex.mms_gen_foreign_lang}}</code>):</strong> ${{ex.mms_gen_foreign_text || '<em>(empty)</em>'}}</div>
      <div class="tx"><strong>True Gold Target Text:</strong> ${{ex.gold_target_text}}</div>
      <div class="tx"><strong>True Non-Luke Source Words:</strong> ${{ex.true_oov_source_words.join(", ") || "<em>(none — 100% covered in Luke)</em>"}}</div>
      <div class="spans">
        ${{ex.flagged_spans.map(sp => `<span class="elicit-btn">🚩 ${{sp.start_s}}s–${{sp.end_s}}s &rarr; leak from <b>${{sp.leaked_train_lang}}</b> &middot; src: <b>${{sp.source_word || '?'}}</b> ${{sp.source_word_oov_in_luke ? '(OOV in Luke!)' : ''}}</span>`).join("")}}
      </div>
    </div>
  `).join("");
  list.forEach((ex, idx) => drawWave(document.getElementById(`wave_${{idx}}`), ex));
}}

renderTabs();
renderClips();

// A/B table
document.getElementById("abTable").innerHTML = `
  <thead><tr><th>Language</th><th>Luke-Only CE</th><th>+150 Random CE</th><th>+150 Targeted CE</th><th>Targeted vs Random</th><th>Foreign Leak Rate (Luke &rarr; Targeted)</th></tr></thead>
  <tbody>
    ${{Object.entries(ab.per_language).map(([iso, r]) => `
      <tr>
        <td><b>${{iso}}</b> (${{r.language}})</td>
        <td>${{r.luke_only.heldout_unit_ce}}</td>
        <td>${{r.random_150.heldout_unit_ce}}</td>
        <td style="color:var(--ok);font-weight:700;">${{r.targeted_150.heldout_unit_ce}}</td>
        <td>${{(r.targeted_150.heldout_unit_ce - r.random_150.heldout_unit_ce).toFixed(4)}}</td>
        <td>${{(r.luke_only.foreign_leak_frame_rate*100).toFixed(1)}}% &rarr; <b>${{(r.targeted_150.foreign_leak_frame_rate*100).toFixed(1)}}%</b></td>
      </tr>
    `).join("")}}
  </tbody>
`;

// Golden Path tables
document.getElementById("gpSummary").textContent =
  `Across all 4 unrelated unseen languages, ${{gp.universal_flagged_concepts.length}} post-Luke source concepts were flagged in 2+ languages. ` +
  `Luke alone covers ${{gp.luke_coverage_pct}}% of content words across the 5 NT books; adding just 150 Golden Path verses jumps coverage to ${{gp.luke_plus_150_coverage_pct}}%, ` +
  `and a pure from-scratch Golden Path reaches Luke's full lexical coverage in only ${{gp.from_scratch_verses_to_match_luke}} verses (vs 1,151 in Luke)!`;

document.getElementById("gpWordsTable").innerHTML = `
  <thead><tr><th>#</th><th>Source Concept (English)</th><th>Flagged in # Languages</th><th>Total Flagged Spans</th><th>Held-Out NT Frequency</th><th>Sample Leaked Train Langs</th></tr></thead>
  <tbody>
    ${{gp.universal_flagged_concepts.slice(0, 30).map((w, i) => `
      <tr><td>${{i+1}}</td><td><b>${{w.word}}</b></td><td>${{w.n_languages}}/4</td><td>${{w.total_flags}}</td><td>${{w.nt_freq}}</td><td>${{w.languages.join(", ")}}</td></tr>
    `).join("")}}
  </tbody>
`;

document.getElementById("gpVersesTable").innerHTML = `
  <thead><tr><th>Rank</th><th>Verse</th><th>New Concepts</th><th>Cumulative Vocab</th><th>English Source Verse</th></tr></thead>
  <tbody>
    ${{gp.post_luke_golden_path_verses.slice(0, 20).map(v => `
      <tr><td>${{v.rank}}</td><td><b>${{v.vref}}</b></td><td>+${{v.new_concept_count}} (${{v.new_concepts.slice(0,5).join(", ")}})</td><td>${{v.cumulative_covered_words}}</td><td>${{v.english_text}}</td></tr>
    `).join("")}}
  </tbody>
`;
</script>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", type=str, default="experiments/s2ut-oov-golden-path/panel_20plus4.json")
    ap.add_argument("--k-elicit", type=int, default=150)
    ap.add_argument("--ft-epochs", type=int, default=18)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    cfg = FactoryConfig.load()
    cache_dir = cfg.data_dir / "s2ut_mimi_cache"
    ckpt_dir = cfg.data_dir / "s2ut_checkpoints"
    stage3_dir = cfg.data_dir / "s2ut_stage3_results"
    out_dir = cfg.data_dir / "s2ut_stage4_results"
    out_dir.mkdir(parents=True, exist_ok=True)

    panel = json.loads(Path(args.panel).read_text(encoding="utf-8"))
    base_ck = torch.load(ckpt_dir / "s2ut_base_20lang.pt", weights_only=False)
    vocab = EnglishWordVocab.from_dict(base_ck["vocab"])
    lang_to_id: dict[str, int] = base_ck["lang_to_id"]
    id_to_iso = {v: k for k, v in lang_to_id.items()}
    train_lang_ids = sorted(id_to_iso.keys())
    base_state = base_ck["state_dict"]
    base_cfg = base_ck["model_config"]
    base_model = SemanticS2UTModel(**base_cfg).cuda().eval()
    base_model.load_state_dict(base_state)

    eng_by_vref = load_language_cache(cache_dir, panel["english_anchor"]["fileset_id"])
    eng_encoded = {vref: vocab.encode_verse(v["text"], v["codes"][0].tolist()) for vref, v in eng_by_vref.items()}

    luke_eng_vocab: set[str] = set()
    all_content_vocab: Counter[str] = Counter()
    non_luke_freq: Counter[str] = Counter()
    for v in eng_by_vref.values():
        ws = [w for w in tokenize_english_words(v["text"]) if w not in STOPWORDS and len(w) >= 3]
        all_content_vocab.update(ws)
        if v["book"] == "LUK":
            luke_eng_vocab.update(ws)
        else:
            non_luke_freq.update(ws)

    # 1. Aggregate Stage 3 auto-flagged OOV source words across ALL 4 unseen languages!
    word_flag_langs: dict[str, set[str]] = defaultdict(set)
    word_flag_total: Counter[str] = Counter()
    per_lang_flagged_weights: dict[str, Counter[str]] = {}

    for hspec in panel["heldout_languages"]:
        iso = hspec["iso3"]
        ev = json.loads((stage3_dir / f"eval_{iso}.json").read_text(encoding="utf-8"))
        w_cnt: Counter[str] = Counter()
        for rec in ev["verses"]:
            for sp in rec.get("flagged_spans", []):
                w = sp.get("source_word", "")
                if w and w not in STOPWORDS and len(w) >= 3 and w not in luke_eng_vocab:
                    w_cnt[w] += 1
                    word_flag_langs[w].add(iso)
                    word_flag_total[w] += 1
        per_lang_flagged_weights[iso] = w_cnt

    # 2. Controlled Targeted Elicitation vs Random Elicitation A/B on ALL 4 unseen languages!
    ab_per_lang: dict[str, Any] = {}
    for hspec in panel["heldout_languages"]:
        iso = hspec["iso3"]
        fs_id = hspec["fileset_id"]
        print(f"\n[Stage 4 A/B] === Targeted vs Random Elicitation ({args.k_elicit}v) for {iso} ({hspec['language']}) ===", flush=True)

        ft_ck = torch.load(ckpt_dir / f"s2ut_luke_{iso}.pt", weights_only=False)
        nearest_iso = ft_ck["acoustic_nearest_neighbors"][0][0]
        nearest_lid = lang_to_id[nearest_iso]

        vmap = load_language_cache(cache_dir, fs_id)
        luke_verses = [v for v in vmap.values() if v["book"] == "LUK" and v["vref"] in eng_encoded and not v.get("is_anomalous")]

        # Strict leak-proof chapter split of ACT/ROM/HEB:
        #   even chapters -> Elicitation Candidate Pool
        #   odd  chapters -> Frozen Final Eval Set (NEVER seen in Luke OR elicitation!)
        cand_verses = [
            v for v in vmap.values()
            if v["book"] in ("ACT", "ROM", "HEB") and v["chapter"] % 2 == 0 and v["vref"] in eng_encoded and not v.get("is_anomalous")
        ]
        eval_verses = [
            v for v in vmap.values()
            if v["book"] in ("ACT", "ROM", "HEB") and v["chapter"] % 2 == 1 and v["vref"] in eng_encoded and not v.get("is_anomalous")
        ]

        # Fit Luke-only baseline with the exact same epoch budget so Luke vs Random vs Targeted is 100% apples-to-apples!
        def _fit_and_eval(
            extra_verses: list[dict[str, Any]],
            tag: str,
            *,
            init_lid: int = nearest_lid,
            base_luke: list[dict[str, Any]] = luke_verses,
            heldout: list[dict[str, Any]] = eval_verses,
            lang_iso: str = iso,
        ) -> dict[str, float]:
            set_seed(args.seed)
            m = SemanticS2UTModel(**base_cfg).cuda()
            m.load_state_dict({k: v.cuda() for k, v in base_state.items()})
            lid = m.add_new_language(init_from_lang_id=init_lid)
            train_s = [
                {"src_ids": eng_encoded[v["vref"]][0], "tgt_codes": v["codes"], "lang_id": lid, "vref": v["vref"]}
                for v in (base_luke + extra_verses)
            ]
            val_s = [
                {"src_ids": eng_encoded[v["vref"]][0], "tgt_codes": v["codes"], "lang_id": lid, "vref": v["vref"]}
                for v in heldout[:120]
            ]
            train_semantic_s2ut(m, train_s, val_s, epochs=args.ft_epochs, batch_size=32, lr=1.5e-4, label=f"{tag}-{lang_iso}")
            res = score_heldout_set(m, base_model, heldout, eng_encoded, lid, train_lang_ids, id_to_iso)
            del m
            torch.cuda.empty_cache()
            return res

        res_luke = _fit_and_eval([], "LukeOnly")

        # Targeted selection: greedy weighted cover over candidate pool using THIS language's auto-flagged OOV weights
        # (+ mild frequency weight for unseen non-Luke source words) — ZERO gold target peeking!
        cand_vrefs = [v["vref"] for v in cand_verses]
        weights = Counter({w: 1 + 4 * per_lang_flagged_weights[iso].get(w, 0) for w in non_luke_freq})
        targeted_picks = greedy_golden_path_set_cover(eng_by_vref, cand_vrefs, luke_eng_vocab, weights, args.k_elicit)
        targeted_vref_set = {p["vref"] for p in targeted_picks}
        targeted_verses = [v for v in cand_verses if v["vref"] in targeted_vref_set]

        rng = random.Random(args.seed + hash(iso) % 1000)
        random_verses = rng.sample(cand_verses, k=min(len(targeted_verses), len(cand_verses)))

        res_random = _fit_and_eval(random_verses, f"Random{args.k_elicit}")
        res_targeted = _fit_and_eval(targeted_verses, f"Targeted{args.k_elicit}")

        ab_per_lang[iso] = {
            "language": hspec["language"],
            "eval_verses": len(eval_verses),
            "k_elicited": len(targeted_verses),
            "luke_only": res_luke,
            "random_150": res_random,
            "targeted_150": res_targeted,
            "delta_ce_targeted_vs_random": round(res_targeted["heldout_unit_ce"] - res_random["heldout_unit_ce"], 4),
            "delta_ce_targeted_vs_luke": round(res_targeted["heldout_unit_ce"] - res_luke["heldout_unit_ce"], 4),
        }
        print(json.dumps(ab_per_lang[iso], indent=2), flush=True)

    ab_summary = {
        "k_elicit": args.k_elicit,
        "mean_luke_only_ce": round(float(np.mean([r["luke_only"]["heldout_unit_ce"] for r in ab_per_lang.values()])), 4),
        "mean_random_ce": round(float(np.mean([r["random_150"]["heldout_unit_ce"] for r in ab_per_lang.values()])), 4),
        "mean_targeted_ce": round(float(np.mean([r["targeted_150"]["heldout_unit_ce"] for r in ab_per_lang.values()])), 4),
        "mean_luke_leak_rate": round(float(np.mean([r["luke_only"]["foreign_leak_frame_rate"] for r in ab_per_lang.values()])), 4),
        "mean_targeted_leak_rate": round(float(np.mean([r["targeted_150"]["foreign_leak_frame_rate"] for r in ab_per_lang.values()])), 4),
        "per_language": ab_per_lang,
    }

    # 3. Cross-Lingual Golden Path Curriculum Discovery across ALL 5 NT Books
    universal_concepts = []
    for w, tot in word_flag_total.most_common():
        langs = sorted(word_flag_langs[w])
        if len(langs) >= 2:
            universal_concepts.append(
                {
                    "word": w,
                    "n_languages": len(langs),
                    "languages": langs,
                    "total_flags": int(tot),
                    "nt_freq": int(non_luke_freq.get(w, 0)),
                }
            )
    universal_concepts.sort(key=lambda x: (-x["n_languages"], -x["total_flags"], -x["nt_freq"]))

    non_luke_vrefs = [vr for vr, v in eng_by_vref.items() if v["book"] != "LUK"]
    post_luke_weights = Counter({w: non_luke_freq[w] * (1 + 2 * len(word_flag_langs.get(w, set()))) for w in non_luke_freq})
    post_luke_gp = greedy_golden_path_set_cover(eng_by_vref, non_luke_vrefs, luke_eng_vocab, post_luke_weights, 300)

    # Also compute pure from-scratch Golden Path (starting from ZERO known words) vs Book of Luke!
    all_vrefs = list(eng_by_vref.keys())
    from_scratch_gp = greedy_golden_path_set_cover(eng_by_vref, all_vrefs, set(), all_content_vocab, 1200)
    total_content = len(all_content_vocab)
    luke_cov = len(luke_eng_vocab & set(all_content_vocab.keys()))
    luke_cov_pct = round(100.0 * luke_cov / max(1, total_content), 1)
    luke_plus_150 = post_luke_gp[min(149, len(post_luke_gp) - 1)]["cumulative_covered_words"] if post_luke_gp else luke_cov
    luke_plus_150_pct = round(100.0 * luke_plus_150 / max(1, total_content), 1)
    luke_plus_300 = post_luke_gp[-1]["cumulative_covered_words"] if post_luke_gp else luke_cov
    luke_plus_300_pct = round(100.0 * luke_plus_300 / max(1, total_content), 1)

    verses_to_match_luke = next(
        (row["rank"] for row in from_scratch_gp if row["cumulative_covered_words"] >= luke_cov),
        len(from_scratch_gp),
    )

    golden_path_summary = {
        "total_5book_content_words": total_content,
        "luke_covered_words": luke_cov,
        "luke_coverage_pct": luke_cov_pct,
        "luke_plus_150_coverage_pct": luke_plus_150_pct,
        "luke_plus_300_coverage_pct": luke_plus_300_pct,
        "from_scratch_verses_to_match_luke": verses_to_match_luke,
        "from_scratch_600v_coverage_pct": round(
            100.0 * from_scratch_gp[min(599, len(from_scratch_gp) - 1)]["cumulative_covered_words"] / max(1, total_content),
            1,
        ) if from_scratch_gp else 0.0,
        "universal_flagged_concepts": universal_concepts[:100],
        "post_luke_golden_path_verses": post_luke_gp[:150],
    }

    # Omit verbatim scripture verse text from committed JSON summaries (keep only vref + concept tokens);
    # the local gitignored HTML inspector can still receive full in-memory text when generated locally.
    golden_path_public = {
        **golden_path_summary,
        "post_luke_golden_path_verses": [
            {k: v for k, v in row.items() if k != "english_text"}
            for row in golden_path_summary["post_luke_golden_path_verses"]
        ],
    }

    (out_dir / "stage4_summary.json").write_text(
        json.dumps({"ab_elicitation": ab_summary, "golden_path": golden_path_public}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    inspector_html = out_dir / "oov_waveform_inspector.html"
    build_interactive_html_inspector(stage3_dir, ab_summary, golden_path_summary, inspector_html)
    print(f"\n=== STAGE 4 COMPLETE! Inspector saved to {inspector_html} ===", flush=True)
    print(json.dumps({"ab_summary": {k: v for k, v in ab_summary.items() if k != "per_language"}, "golden_path_metrics": {k: v for k, v in golden_path_summary.items() if not isinstance(v, list)}}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
