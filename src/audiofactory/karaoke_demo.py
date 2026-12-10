"""CTC Word-Level Karaoke Aligner, Phonetic Diff Engine, and Blind A/B Demo Builder.

Produces a self-contained, zero-dependency interactive HTML demo for holdout
Audio Bible evaluation:
  - Blind A/B Listening Mode ("Guess Human Studio vs. 1-Book Luke AI Clone" + Reveal)
  - Synchronized word-by-word karaoke highlighting driven by MMS-1B CTC timestamps
  - Color-coded word-level diff (Green=match, Amber=minor shift, Red=mismatch/omission)
    comparing against BOTH the Gold Written Bible AND the Real Human Studio Narrator
  - Click any highlighted word to seek the audio player straight to that millisecond
  - Full 8-Gate Blind Audio Bible QA breakdown (A01-A08) per verse.
"""

from __future__ import annotations

import html
import json
import re
import unicodedata
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class TimedWord:
    word: str
    t0: float
    t1: float
    conf: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "word": self.word,
            "t0": round(float(self.t0), 3),
            "t1": round(float(self.t1), 3),
            "conf": round(float(self.conf), 3),
        }


def normalize_word(w: str) -> str:
    """Casefold and strip punctuation/combining noise for fair phonetic diffing."""
    s = unicodedata.normalize("NFC", w).lower().strip()
    s = re.sub(r"[^\w\u0980-\u09FF\u0900-\u097F']+", "", s)
    return s.strip("'")


def split_words(text: str) -> list[str]:
    return [tok for tok in re.split(r"\s+", text.strip()) if normalize_word(tok)]


def char_similarity(a: str, b: str) -> float:
    """Normalized Levenshtein similarity in [0, 1] between two words."""
    sa, sb = normalize_word(a), normalize_word(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    if sa == sb:
        return 1.0
    m, n = len(sa), len(sb)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        ca = sa[i - 1]
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if ca == sb[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return 1.0 - dp[n] / max(m, n)


def extract_ctc_word_timestamps(
    token_ids: list[int],
    frame_probs: list[float] | None,
    id_to_token: dict[int, str],
    duration_s: float,
    blank_id: int = 0,
    word_delim: str = "|",
) -> list[TimedWord]:
    """Decode greedy CTC frame sequence into word-level [t0, t1] karaoke timestamps."""
    n_frames = len(token_ids)
    if n_frames == 0 or duration_s <= 0:
        return []
    dt = duration_s / n_frames

    # Collapse consecutive identical tokens while keeping exact start/end frame bounds
    chars: list[tuple[str, int, int, float]] = []
    i = 0
    while i < n_frames:
        tid = int(token_ids[i])
        j = i + 1
        while j < n_frames and int(token_ids[j]) == tid:
            j += 1
        if tid != blank_id:
            tok = id_to_token.get(tid, "")
            if tok and tok not in ("<pad>", "<s>", "</s>", "<unk>"):
                p = float(np.mean(frame_probs[i:j])) if frame_probs is not None else 1.0
                chars.append((tok, i, j, p))
        i = j

    # Group characters into words split on word_delim ("|" or " ")
    words: list[TimedWord] = []
    cur_chars: list[str] = []
    cur_probs: list[float] = []
    w_start: int | None = None
    w_end: int = 0

    for tok, s_f, e_f, p in chars:
        if tok in (word_delim, " "):
            if cur_chars and w_start is not None:
                words.append(
                    TimedWord(
                        word="".join(cur_chars),
                        t0=w_start * dt,
                        t1=max((w_start + 1) * dt, w_end * dt),
                        conf=float(np.mean(cur_probs)) if cur_probs else 1.0,
                    )
                )
                cur_chars, cur_probs, w_start = [], [], None
        else:
            if w_start is None:
                w_start = s_f
            w_end = e_f
            cur_chars.append(tok)
            cur_probs.append(p)

    if cur_chars and w_start is not None:
        words.append(
            TimedWord(
                word="".join(cur_chars),
                t0=w_start * dt,
                t1=max((w_start + 1) * dt, w_end * dt),
                conf=float(np.mean(cur_probs)) if cur_probs else 1.0,
            )
        )
    return words


def diff_timed_words_against_reference(
    ref_text: str,
    hyp_words: list[TimedWord],
) -> dict[str, Any]:
    """Align spoken timed words against a reference text and annotate every word.

    Returns:
      - ``karaoke_tokens``: list of timed word dicts with ``status`` in
        ``{"exact", "close", "diff"}``, ``ref_word``, ``sim``, ``t0``, ``t1``
      - ``missed_words``: list of reference words omitted by the audio
      - ``summary``: exact/close/diff/missed counts and word-level accuracy
    """
    ref_toks = split_words(ref_text)
    hyp_toks = [w.word for w in hyp_words]
    m, n = len(ref_toks), len(hyp_toks)

    # DP alignment maximizing character similarity
    dp = np.full((m + 1, n + 1), -1e9, dtype=np.float64)
    bt = np.zeros((m + 1, n + 1), dtype=np.int8)  # 1=diag, 2=up(del ref), 3=left(ins hyp)
    dp[0, 0] = 0.0
    gap_pen = -0.35
    for i in range(1, m + 1):
        dp[i, 0] = i * gap_pen
        bt[i, 0] = 2
    for j in range(1, n + 1):
        dp[0, j] = j * gap_pen
        bt[0, j] = 3

    sims = np.zeros((m, n), dtype=np.float64)
    for i in range(m):
        for j in range(n):
            sims[i, j] = char_similarity(ref_toks[i], hyp_toks[j])

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            s = sims[i - 1, j - 1]
            # Match/sub score: +1.0 for exact, scaled smoothly down to -0.5 for total mismatch
            sub_score = dp[i - 1, j - 1] + (1.5 * s - 0.5)
            del_score = dp[i - 1, j] + gap_pen
            ins_score = dp[i, j - 1] + gap_pen
            if sub_score >= del_score and sub_score >= ins_score:
                dp[i, j] = sub_score
                bt[i, j] = 1
            elif del_score >= ins_score:
                dp[i, j] = del_score
                bt[i, j] = 2
            else:
                dp[i, j] = ins_score
                bt[i, j] = 3

    # Backtrack
    i, j = m, n
    aligned_hyp: list[dict[str, Any]] = []
    missed: list[str] = []
    while i > 0 or j > 0:
        move = int(bt[i, j])
        if move == 1 and i > 0 and j > 0:
            tw = hyp_words[j - 1]
            rw = ref_toks[i - 1]
            s = float(sims[i - 1, j - 1])
            status = "exact" if s >= 0.92 else ("close" if s >= 0.55 else "diff")
            aligned_hyp.append(
                {
                    **tw.to_dict(),
                    "status": status,
                    "ref_word": rw,
                    "sim": round(s, 3),
                }
            )
            i -= 1
            j -= 1
        elif move == 2 and i > 0:
            missed.append(ref_toks[i - 1])
            i -= 1
        else:
            tw = hyp_words[j - 1]
            aligned_hyp.append(
                {
                    **tw.to_dict(),
                    "status": "diff",
                    "ref_word": "∅ (extra)",
                    "sim": 0.0,
                }
            )
            j -= 1

    aligned_hyp.reverse()
    missed.reverse()

    n_exact = sum(1 for x in aligned_hyp if x["status"] == "exact")
    n_close = sum(1 for x in aligned_hyp if x["status"] == "close")
    n_diff = sum(1 for x in aligned_hyp if x["status"] == "diff")
    denom = max(1, m)
    return {
        "karaoke_tokens": aligned_hyp,
        "missed_words": missed,
        "summary": {
            "n_ref_words": m,
            "n_hyp_words": n,
            "n_exact": n_exact,
            "n_close": n_close,
            "n_diff": n_diff,
            "n_missed": len(missed),
            "exact_or_close_rate": round((n_exact + n_close) / denom, 4),
            "mean_word_sim": round(float(np.mean([x["sim"] for x in aligned_hyp])) if aligned_hyp else 0.0, 4),
        },
    }


def build_karaoke_ab_demo_html(
    title: str,
    subtitle: str,
    language_summaries: list[dict[str, Any]],
    verses: list[dict[str, Any]],
) -> str:
    """Render the interactive Brad/Davar Blind A/B Karaoke Diff Demo HTML."""
    payload = {
        "title": title,
        "subtitle": subtitle,
        "languages": language_summaries,
        "verses": verses,
    }
    payload_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{html.escape(title)}</title>
<style>
  :root {{
    --bg: #0a0f18; --panel: #111827; --panel2: #172133; --border: #25334a;
    --text: #edf2fa; --muted: #93a4bd; --accent: #38bdf8;
    --exact-bg: #0f2f24; --exact-fg: #34d399; --exact-bd: #1c6b4d;
    --close-bg: #36280c; --close-fg: #fbbf24; --close-bd: #805b14;
    --diff-bg: #3b151e; --diff-fg: #f87171; --diff-bd: #8d293c;
    --active-ring: #38bdf8;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 24px; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    line-height: 1.5;
  }}
  .wrap {{ max-width: 1260px; margin: 0 auto; }}
  .hero {{
    background: linear-gradient(135deg, #111b2e 0%, #0f172a 60%, #132238 100%);
    border: 1px solid var(--border); border-radius: 14px; padding: 20px 24px; margin-bottom: 18px;
  }}
  .hero h1 {{ margin: 0 0 6px; font-size: 24px; letter-spacing: -0.02em; }}
  .sub {{ color: var(--muted); font-size: 14px; }}
  .card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 16px 18px; margin-bottom: 16px;
  }}
  .card h2 {{ margin: 0 0 12px; font-size: 16px; }}
  .toolbar {{
    display: flex; flex-wrap: wrap; gap: 10px; align-items: center;
    justify-content: space-between; margin-bottom: 16px;
  }}
  .btn {{
    background: #1d2b44; color: #e2e8f0; border: 1px solid #354c72; border-radius: 8px;
    padding: 8px 14px; font-size: 13px; font-weight: 600; cursor: pointer;
  }}
  .btn:hover {{ background: #26395a; }}
  .btn.primary {{ background: #0284c7; border-color: #38bdf8; color: #fff; }}
  .btn.active {{ background: #0f766e; border-color: #2dd4bf; color: #fff; }}
  select {{
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 12px; font-size: 13px;
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }}
  th {{ color: var(--muted); font-size: 11px; text-transform: uppercase; background: var(--panel2); }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: 12px; }}
  .ab-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 14px; margin-top: 12px; }}
  .track-box {{
    background: var(--panel2); border: 1px solid var(--border); border-radius: 10px; padding: 14px;
  }}
  .track-head {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 8px; }}
  .track-label {{ font-weight: 700; font-size: 14px; }}
  .badge {{
    display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700;
    border: 1px solid transparent;
  }}
  .PASS, .exact {{ background: var(--exact-bg); color: var(--exact-fg); border-color: var(--exact-bd); }}
  .WARN, .close {{ background: var(--close-bg); color: var(--close-fg); border-color: var(--close-bd); }}
  .FAIL, .diff {{ background: var(--diff-bg); color: var(--diff-fg); border-color: var(--diff-bd); }}
  .SKIP {{ background: #1e2636; color: #94a3b8; border-color: #334155; }}
  audio {{ width: 100%; height: 34px; margin: 6px 0 10px; }}
  .karaoke-box {{
    background: #0c1220; border: 1px solid #1e2b42; border-radius: 8px;
    padding: 10px 12px; min-height: 58px; line-height: 2.05;
  }}
  .kw {{
    display: inline-block; padding: 1px 6px; margin: 2px 3px 2px 0; border-radius: 6px;
    font-size: 14px; cursor: pointer; border: 1px solid transparent; transition: transform 0.08s ease;
    position: relative;
  }}
  .kw.exact {{ background: var(--exact-bg); color: #d1fae5; border-color: var(--exact-bd); }}
  .kw.close {{ background: var(--close-bg); color: #fef3c7; border-color: var(--close-bd); }}
  .kw.diff {{ background: var(--diff-bg); color: #fee2e2; border-color: var(--diff-bd); }}
  .kw.speaking {{
    outline: 2px solid var(--active-ring); background: #0369a1 !important; color: #ffffff !important;
    transform: scale(1.07); z-index: 2;
  }}
  .kw .exp {{
    display: block; font-size: 10px; color: #cbd5e1; line-height: 1.1; opacity: 0.85;
  }}
  .missed-row {{ margin-top: 6px; font-size: 12px; color: #fca5a5; }}
  .missed-chip {{
    display: inline-block; text-decoration: line-through; background: var(--diff-bg);
    color: var(--diff-fg); border: 1px solid var(--diff-bd); border-radius: 5px;
    padding: 1px 6px; margin: 2px 4px 0 0; font-size: 11.5px;
  }}
  .gold-strip {{
    background: #0d1526; border-left: 3px solid var(--accent); padding: 9px 12px;
    border-radius: 6px; margin-bottom: 10px; font-size: 14px;
  }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 10px; font-size: 12px; color: var(--muted); margin-top: 8px; }}
  details {{ margin-top: 10px; }}
  summary {{ cursor: pointer; color: var(--accent); font-size: 12.5px; font-weight: 600; }}
  .guess-bar {{ display: flex; gap: 8px; align-items: center; margin-top: 10px; flex-wrap: wrap; }}
  .scoreboard {{
    background: #0f2537; border: 1px solid #1e496b; border-radius: 8px; padding: 6px 12px;
    font-size: 13px; color: #bae6fd; font-weight: 600;
  }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hero">
    <h1 id="pageTitle"></h1>
    <div class="sub" id="pageSub"></div>
    <div class="legend">
      <span><span class="badge exact">Green</span> Exact word match</span>
      <span><span class="badge close">Amber</span> Minor vowel/accent shift (shows expected word)</span>
      <span><span class="badge diff">Red</span> Pronunciation mismatch / insertion — <strong>click any word to jump audio to that millisecond</strong></span>
    </div>
  </div>

  <div class="card">
    <h2>Holdout Benchmark Summary (Zero Held-Out Book Leakage)</h2>
    <div id="langSummary"></div>
  </div>

  <div class="toolbar">
    <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;">
      <select id="selLang"><option value="">All languages</option></select>
      <select id="selDiffRef">
        <option value="gold">Highlight diff vs. Written Bible (Gold)</option>
        <option value="human">Highlight diff vs. Human Studio Transcript</option>
      </select>
      <button id="btnBlind" class="btn primary">Blind A/B Test: ON (Click to Reveal All)</button>
      <button id="btnShowZS" class="btn">Show Zero-Shot Baseline: OFF</button>
    </div>
    <div id="scoreBox" class="scoreboard">Blind Guess Score: 0 / 0</div>
  </div>

  <div id="versesContainer"></div>
</div>

<script>
const DATA = {payload_json};
document.getElementById("pageTitle").textContent = DATA.title;
document.getElementById("pageSub").textContent = DATA.subtitle;

let blindMode = true;
let showZeroShot = false;
let diffMode = "gold";
const revealedMap = {{}};
const guessMap = {{}};
const swapMap = {{}};
DATA.verses.forEach((v, idx) => {{
  // Deterministic pseudo-random A/B shuffle per verse for blind listening
  swapMap[v.id] = ((idx * 7 + v.vref.length) % 2) === 1;
}});

function esc(s) {{
  return String(s ?? "").replace(/[&<>"']/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}}[c]));
}}

// Render language summary table
const lrows = DATA.languages.map(l => `
  <tr>
    <td><strong>${{esc(l.name)}}</strong> <span class="mono">(${{esc(l.iso)}})</span></td>
    <td class="mono">${{esc(l.train_book)}} (${{l.n_train_verses}}v / ${{l.train_hours}}h) &rarr; <strong>${{esc(l.holdout_book)}}</strong> (${{l.n_holdout}}v)</td>
    <td><strong>${{l.human_chrf != null ? l.human_chrf.toFixed(1) : "—"}}</strong></td>
    <td>${{l.zs_chrf != null ? l.zs_chrf.toFixed(1) : "—"}}</td>
    <td><strong style="color:#34d399;">${{l.ft_chrf != null ? l.ft_chrf.toFixed(1) : "—"}}</strong></td>
    <td><strong style="color:#38bdf8;">${{l.ft_vs_human_chrf != null ? l.ft_vs_human_chrf.toFixed(1) : "—"}}</strong></td>
    <td>${{l.human_ecapa != null ? l.human_ecapa.toFixed(3) : "—"}} vs <strong>${{l.ft_ecapa != null ? l.ft_ecapa.toFixed(3) : "—"}}</strong></td>
    <td>${{l.ft_exact_close_pct != null ? (l.ft_exact_close_pct * 100).toFixed(1) + "%" : "—"}}</td>
  </tr>`).join("");
document.getElementById("langSummary").innerHTML = `
  <table>
    <thead><tr>
      <th>Language</th><th>Zero-Leakage Split</th><th>Human Studio chrF++</th>
      <th>Zero-Shot chrF++</th><th>1-Book Luke AI chrF++</th><th>AI vs Human Audio chrF++</th>
      <th>ECAPA Voice Lock (Hum vs AI)</th><th>AI Exact/Close Words</th>
    </tr></thead>
    <tbody>${{lrows}}</tbody>
  </table>`;

const selLang = document.getElementById("selLang");
DATA.languages.forEach(l => {{
  const o = document.createElement("option");
  o.value = l.iso;
  o.textContent = `${{l.name}} (${{l.iso}})`;
  selLang.appendChild(o);
}});

function updateScoreboard() {{
  const keys = Object.keys(guessMap);
  const right = keys.filter(k => guessMap[k].correct).length;
  document.getElementById("scoreBox").textContent = `Blind Guess Score: ${{right}} / ${{keys.length}}`;
}}

function renderKaraoke(audioId, diffObj, hideDiff) {{
  if (!diffObj || !diffObj.karaoke_tokens) return '<div class="sub">No transcript available.</div>';
  const toks = diffObj.karaoke_tokens.map((tk, i) => {{
    const cls = hideDiff ? "exact" : tk.status;
    const showExp = !hideDiff && tk.status !== "exact" && tk.ref_word;
    const title = hideDiff
      ? `${{tk.t0.toFixed(2)}}s - ${{tk.t1.toFixed(2)}}s`
      : `Heard: "${{tk.word}}" | Expected: "${{tk.ref_word}}" (sim=${{tk.sim}}) @ ${{tk.t0.toFixed(2)}}s`;
    return `<span class="kw ${{cls}}" data-aud="${{audioId}}" data-t0="${{tk.t0}}" data-t1="${{tk.t1}}" title="${{esc(title)}}" onclick="seekWord('${{audioId}}', ${{tk.t0}})">${{esc(tk.word)}}${{showExp ? `<span class="exp">&rarr; ${{esc(tk.ref_word)}}</span>` : ""}}</span>`;
  }}).join(" ");
  const missed = (!hideDiff && diffObj.missed_words && diffObj.missed_words.length)
    ? `<div class="missed-row">Omitted from gold: ${{diffObj.missed_words.map(w => `<span class="missed-chip">${{esc(w)}}</span>`).join("")}}</div>`
    : "";
  return `<div class="karaoke-box">${{toks}}</div>${{missed}}`;
}}

window.seekWord = function(audioId, t0) {{
  const el = document.getElementById(audioId);
  if (el) {{
    el.currentTime = Math.max(0, Number(t0) - 0.06);
    el.play();
  }}
}};

window.makeGuess = function(vid, pickedTrack) {{
  const isSwapped = swapMap[vid];
  const humanSide = isSwapped ? "B" : "A";
  guessMap[vid] = {{ picked: pickedTrack, correct: pickedTrack === humanSide }};
  revealedMap[vid] = true;
  updateScoreboard();
  renderVerses();
}};

window.revealVerse = function(vid) {{
  revealedMap[vid] = !revealedMap[vid];
  renderVerses();
}};

function attachKaraokeSync() {{
  document.querySelectorAll("audio[data-sync]").forEach(aud => {{
    const aid = aud.id;
    aud.addEventListener("timeupdate", () => {{
      const ct = aud.currentTime;
      document.querySelectorAll(`.kw[data-aud="${{aid}}"]`).forEach(sp => {{
        const t0 = Number(sp.dataset.t0);
        const t1 = Number(sp.dataset.t1);
        if (ct >= t0 - 0.03 && ct <= t1 + 0.08) sp.classList.add("speaking");
        else sp.classList.remove("speaking");
      }});
    }});
  }});
}}

function renderTrackBox(v, trackKey, displayTitle, isHidden, aid) {{
  const tr = v.tracks[trackKey];
  if (!tr) return "";
  const dObj = (diffMode === "human" && tr.diff_vs_human) ? tr.diff_vs_human : tr.diff_vs_gold;
  const qa = tr.qa || {{}};
  const badgeHtml = isHidden
    ? '<span class="badge SKIP">BLIND</span>'
    : `${{qa.overall_verdict ? `<span class="badge ${{esc(qa.overall_verdict)}}">${{esc(qa.overall_verdict)}} (${{qa.pass_count}}/${{qa.total_gates}})</span>` : ""}}`;
  const statLine = isHidden
    ? `<div class="sub mono">Duration: ${{Number(tr.duration_s || 0).toFixed(2)}}s · Click words below to seek</div>`
    : `<div class="sub mono">chrF++ vs Gold: <strong>${{tr.chrf_vs_gold != null ? tr.chrf_vs_gold.toFixed(1) : "—"}}</strong> · vs Human Audio: <strong>${{tr.chrf_vs_human != null ? tr.chrf_vs_human.toFixed(1) : "—"}}</strong> · ECAPA Voice: <strong>${{tr.ecapa_sim != null ? tr.ecapa_sim.toFixed(3) : "—"}}</strong> · Words Exact/Close: <strong>${{dObj && dObj.summary ? (dObj.summary.exact_or_close_rate * 100).toFixed(0) + "%" : "—"}}</strong></div>`;

  const qaRows = (!isHidden && qa.gates) ? qa.gates.map(g => `
    <tr>
      <td><span class="badge ${{esc(g.verdict)}}">${{esc(g.verdict)}}</span></td>
      <td class="mono">${{esc(g.gate)}}</td>
      <td class="mono">${{esc((g.findings || []).join(" · ") || JSON.stringify(g.metrics))}}</td>
    </tr>`).join("") : "";

  const qaDetails = (!isHidden && qaRows) ? `
    <details>
      <summary>8-Gate Blind Audio QA Breakdown (${{qa.pass_count}}/${{qa.total_gates}} PASS)</summary>
      <table style="margin-top:6px;"><tbody>${{qaRows}}</tbody></table>
    </details>` : "";

  return `
    <div class="track-box">
      <div class="track-head">
        <span class="track-label">${{esc(displayTitle)}}</span>
        <span>${{badgeHtml}}</span>
      </div>
      ${{statLine}}
      <audio id="${{aid}}" data-sync="1" controls preload="none" src="${{tr.audio_uri}}"></audio>
      ${{renderKaraoke(aid, dObj, isHidden)}}
      ${{qaDetails}}
    </div>`;
}}

function renderVerses() {{
  const fl = selLang.value;
  const list = DATA.verses.filter(v => !fl || v.iso === fl);
  const htmlBlocks = list.map((v, idx) => {{
    const isRev = !blindMode || !!revealedMap[v.id];
    const sw = swapMap[v.id];
    const leftKey = sw ? "ft" : "human";
    const rightKey = sw ? "human" : "ft";
    const leftTitle = isRev ? (leftKey === "human" ? "Real Human Studio Narrator (Holdout)" : "1-Book Luke AI Narrator Clone (45 ep)") : "Track A (Blind)";
    const rightTitle = isRev ? (rightKey === "human" ? "Real Human Studio Narrator (Holdout)" : "1-Book Luke AI Narrator Clone (45 ep)") : "Track B (Blind)";
    const g = guessMap[v.id];
    const guessFeedback = g
      ? `<span class="badge ${{g.correct ? "PASS" : "FAIL"}}">${{g.correct ? "Guessed Human Correctly" : "Fooled! You picked the AI Clone"}}</span>`
      : "";

    const zsHtml = (showZeroShot && isRev && v.tracks.zs)
      ? renderTrackBox(v, "zs", "Zero-Shot F5-TTS Baseline (0 Luke Training)", false, `aud_${{idx}}_zs`)
      : "";

    return `
      <div class="card">
        <div class="track-head">
          <div>
            <strong style="font-size:16px;">${{esc(v.vref)}}</strong>
            <span class="mono" style="color:var(--accent);margin-left:8px;">${{esc(v.lang_name)}}</span>
          </div>
          <div class="guess-bar" style="margin:0;">
            ${{!isRev ? `
              <button class="btn" onclick="makeGuess('${{v.id}}','A')">Track A is Human</button>
              <button class="btn" onclick="makeGuess('${{v.id}}','B')">Track B is Human</button>
            ` : guessFeedback}}
            <button class="btn" onclick="revealVerse('${{v.id}}')">${{isRev ? "Hide (Re-Blind)" : "Reveal"}}</button>
          </div>
        </div>
        <div class="gold-strip">
          <div><strong>Written Target Bible (Holdout):</strong> ${{esc(v.target_text)}}</div>
          <div class="sub" style="margin-top:3px;"><strong>English Reference:</strong> ${{esc(v.source_text)}}</div>
        </div>
        <div class="ab-grid">
          ${{renderTrackBox(v, leftKey, leftTitle, !isRev, `aud_${{idx}}_L`)}}
          ${{renderTrackBox(v, rightKey, rightTitle, !isRev, `aud_${{idx}}_R`)}}
          ${{zsHtml}}
        </div>
      </div>`;
  }}).join("");
  document.getElementById("versesContainer").innerHTML = htmlBlocks;
  attachKaraokeSync();
}}

document.getElementById("btnBlind").addEventListener("click", (e) => {{
  blindMode = !blindMode;
  e.target.textContent = blindMode ? "Blind A/B Test: ON (Click to Reveal All)" : "Blind A/B Test: OFF (All Revealed)";
  e.target.classList.toggle("primary", blindMode);
  e.target.classList.toggle("active", !blindMode);
  renderVerses();
}});
document.getElementById("btnShowZS").addEventListener("click", (e) => {{
  showZeroShot = !showZeroShot;
  e.target.textContent = showZeroShot ? "Show Zero-Shot Baseline: ON" : "Show Zero-Shot Baseline: OFF";
  e.target.classList.toggle("active", showZeroShot);
  renderVerses();
}});
selLang.addEventListener("change", renderVerses);
document.getElementById("selDiffRef").addEventListener("change", (e) => {{
  diffMode = e.target.value;
  renderVerses();
}});
renderVerses();
</script>
</body>
</html>
"""


__all__ = [
    "TimedWord",
    "build_karaoke_ab_demo_html",
    "char_similarity",
    "diff_timed_words_against_reference",
    "extract_ctc_word_timestamps",
    "normalize_word",
]
