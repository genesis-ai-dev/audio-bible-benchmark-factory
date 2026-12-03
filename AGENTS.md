# AGENTS.md

## Purpose

`audio-bible-benchmark-factory` is a reproducible **audio AI model-training and benchmarking factory** built strictly on the **downloadable** Bible Brain v4 API catalog (`/api/download/list`), its verse-level timestamps (`/api/timestamps`), paired scripture texts, and the **Data Commons Developer API** (`https://datacommons.bible/api/v1`).

It mirrors the scientific discipline of [`ebible-benchmark-factory`](https://github.com/genesis-ai-dev/ebible-benchmark-factory) — frozen language panels, zero-leakage chapter/book splits, immutable run artifacts, and language-clustered bootstrap CIs — for **ASR, TTS, S2ST, Audio Relational-Geometry Anomaly QE, Model Carving, and Synthetic-vs-Real Audio Evaluation**.

## Non-negotiable rules

### 1. Downloadable-only contract & credential hygiene
- **Only download filesets present in `/api/download/list` (or authorized Data Commons datasets).** Never scrape or bypass non-downloadable streaming-only filesets. `BibleBrainClient` enforces this allowlist by default.
- **Never commit secrets, signed CloudFront/Storage URLs, or copyrighted audio/text blobs to git.**
  - `BIBLE_BRAIN_ACCESS_KEY` and `DATA_COMMONS_API_KEY` are loaded at runtime from `.env` or environment variables only.
  - Signed URLs (`Signature=...`, `Key-Pair-Id=...`, `key=...`) and `dc_live_...` tokens must be stripped before writing any manifest, log, or SQLite row.
  - Downloaded files and verse texts live under `AUDIO_FACTORY_DATA_DIR` (gitignored). Never commit verbatim copyrighted scripture verses into JSON summaries or experiment logs.
- Always preserve `licensor` / Data Commons `license.code`, `fileset_id` / dataset identifier, `is_drama`, and `codec` metadata on every manifest row so downstream model releases can filter strictly by license/openness (e.g. `Public Domain` / `cc0-1.0` / `cc-by-sa-4.0` vs partner-licensed internal R&D).

### 2. Zero-leakage audio experimental hygiene
- **Split by book or chapter, never by random verse within the same chapter.** Same-chapter verses share acoustics, room tone, narrator cadence, and narrative continuity.
- **Keep speaker/bible-level splits explicit** when making cross-speaker or unseen-language claims.
- **Language is the top-level inferential unit** for multilingual claims: use language-clustered hierarchical bootstrap CIs, never pool verses across languages as if they were i.i.d.
- **Separate clean non-drama (`audio`, `*1DA`) from dramatized (`audio_drama`, `*2DA`)** in every panel and report. Drama recordings include music beds, SFX, and multiple voice actors; mixing them silently invalidates TTS, voice-cloning, and clean ASR conclusions.
- **Keep `verse_start == 0` chapter/book intros tagged as `is_header=true`** and excluded from verse-aligned ASR/TTS/S2ST training manifests by default.
- **Record failures (intent-to-treat):** failed transcriptions, unsliceable chapters, or dropped segments stay counted in `summary.json`.

### 3. Code structure
- Reusable library & CLI: `src/audiofactory/` (must have unit tests under `tests/`).
- Frozen, outcome-independent panels: `panels/<panel-name>/`.
- Question-specific experiments & training playgrounds: `experiments/<name>/` (`plan.yaml`, `experiment.py`, `research.md`).
- Immutable run artifacts & SQLite index: `runs/` (gitignored by default; promote curated summaries/reports to `docs/` or `experiments/<name>/results/`).
- Agent skill for designing/running audio experiments: `skills/audio-bible-factory/SKILL.md`.

### 4. Compute & storage etiquette
- Check `nvidia-smi` before launching GPU training on shared workstations so active jobs are not starved.
- Store large audio downloads (>1 GB) and Hugging Face caches on a dedicated high-capacity disk via `AUDIO_FACTORY_DATA_DIR` and `HF_HOME`.

## Verification

Run offline tests (zero paid or network calls required):

```bash
pytest -v
audiofactory --version
audiofactory validate experiments/audio-anomaly-qe
```
