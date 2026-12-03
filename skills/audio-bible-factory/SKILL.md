---
name: audio-bible-factory
description: Design, materialize, train, and benchmark audio AI models (ASR, TTS, S2ST, Audio Anomaly QE, Carving, Synthetic-vs-Real eval) using the downloadable Bible Brain v4 API catalog with leak-proof chapter splits and immutable run artifacts.
---

# Audio Bible Factory Skill

Use this skill when building or running audio model experiments inside `audio-bible-benchmark-factory`.

## Core Workflow

1. **Refresh or query the verified downloadable catalog** (strictly `/api/download/list` + `/api/timestamps`):
   ```bash
   audiofactory sync-catalog
   audiofactory stats
   audiofactory search --non-drama --has-timestamps --same-bible-text --testament NT --limit 30
   ```
2. **Freeze an outcome-independent multilingual panel** before training or tuning:
   ```bash
   audiofactory select-panel --name my-panel-v1 --n-languages 12 --seed 20261130
   ```
3. **Materialize leak-proof chapter-split verse datasets** (with optional English parallel audio anchor):
   ```bash
   audiofactory materialize ABIWBTN1DA --books MRK,JHN --max-chapters 4 --english-anchor ENGESVN1DA
   ```
4. **Scaffold and validate a new experiment**:
   ```bash
   audiofactory new my-asr-adapter --track asr --question "Does rank-16 MMS adapter beat zero-shot?"
   audiofactory validate experiments/my-asr-adapter
   ```
5. **Run a smoke test first, then full run**:
   ```bash
   audiofactory run experiments/my-asr-adapter --smoke 10
   audiofactory run experiments/my-asr-adapter
   audiofactory runs
   ```
6. **Pull complementary open datasets from Data Commons (`datacommons.bible/api/v1`)**:
   ```bash
   audiofactory dc-list --org xri
   audiofactory dc-list --data-type audio
   audiofactory dc-info xri/biafada-kriol-speech --card
   audiofactory dc-files xri/biafada-kriol-speech --prefix pairs/
   audiofactory dc-download xri/biafada-kriol-speech --prefix pairs/
   ```

## Guardrails

- **Downloadable-only:** Never pull non-downloadable streaming-only filesets.
- **Zero leakage:** Splits must be by `chapter`, `book`, `speaker`, or `language` — never random verse within a chapter.
- **Drama hygiene:** Keep non-drama (`*1DA`) and drama (`*2DA`) separated unless explicitly benchmarking drama contrast.
- **Credential & copyright hygiene:** Never commit `.env`, API keys, signed CloudFront URLs, or downloaded audio/text blobs.
- **Statistical unit:** Use `language_clustered_bootstrap` with language as the top-level unit.
