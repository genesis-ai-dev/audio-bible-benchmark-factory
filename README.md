# Audio Bible Benchmark Factory

A reproducible **benchmark and model-training factory** for **audio AI research** built strictly on the **downloadable** Bible Brain v4 API catalog (`/api/download/list`), its verse-level timestamps (`/api/timestamps`), paired scripture texts, and the **Data Commons Developer API** (`https://datacommons.bible/api/v1`).

Designed as the speech & multimodal sibling to [`genesis-ai-dev/ebible-benchmark-factory`](https://github.com/genesis-ai-dev/ebible-benchmark-factory) — bringing the same zero-leakage scientific bookkeeping, frozen multilingual panels, immutable run artifacts, and rapid experimentation loop to **ASR, TTS, Speech-to-Speech Translation (S2ST), Audio Relational-Geometry Anomaly QE, Functional-MRI / Ternary Model Carving, and Synthetic-vs-Real Audio Indistinguishability**.

---

## Live Downloadable Bible Brain Catalog Census

Synced directly from `/api/download/list` + `/api/timestamps` (exact numbers recorded in [`panels/catalog-summary.json`](panels/catalog-summary.json)):

| Slice | Unique Downloadable Filesets | Unique ISO-639-3 Languages |
|---|---:|---:|
| Total deduplicated `/api/download/list` entries | **9,111** | — |
| MP3 audio & drama (`audio` / `audio_drama`) | **2,722** *(+ 2,676 `opus16`)* | **1,645** *(1,870 Bibles)* |
| Downloadable MP3 audio **with verse timestamps** | **861** | **730** |
| **Audio + Timestamps + Same-Bible Text ("Triple")** | **619** (`359` clean `*1DA` / `260` drama `*2DA`) | **517** (`328` clean / `246` drama) |
| **Audio + Timestamps + Same-ISO Text** | **633** | **525** |
| Strictly `Public Domain` downloadable MP3 audio | **22** | — |
| English downloadable audio with timestamps (`ENGESVN1DA`, `ENGKJVN1DA`, …) | **14** | `eng` *(S2ST anchor)* |

---

## What the Factory Standardizes

- **Strict Downloadable-Only Contract:** `BibleBrainClient` validates every download against the verified `/api/download/list` allowlist and strips API keys / CloudFront signing tokens before writing anything to disk.
- **Local SQLite Catalog (`audiofactory sync-catalog` / `search` / `stats`):** Instant offline querying across all 9,983 downloadable filesets, decoded by `iso3`, `bible_id`, `testament` (`NT`/`OT`/`Portion`/`Story`), `is_drama` (`*1DA` clean vs `*2DA` dramatized), `codec` (`mp3` vs `opus16`), `has_timestamps`, `paired_text_fileset_id`, and `licensor`.
- **Frozen, Outcome-Independent Audio Panels (`panels/`):**
  - [`panels/audio-triple-v1/panel.json`](panels/audio-triple-v1/panel.json) — 12 clean non-drama (`*1DA`) NT languages with verse timestamps + same-Bible text + `ENGESVN1DA` parallel audio anchor.
  - [`panels/audio-drama-contrast-v1/panel.json`](panels/audio-drama-contrast-v1/panel.json) — 8 languages having **both** clean non-drama (`*1DA`) and dramatized (`*2DA`) recordings of the exact same Bible for controlled acoustic/diarization experiments.
  - [`panels/audio-public-domain-v1/panel.json`](panels/audio-public-domain-v1/panel.json) — strictly `Public Domain`-licensed downloadable audio Bibles for open-weights releases.
- **Verse-Slicing & Hygiene Pipeline (`audiofactory materialize`):**
  - Downloads chapters atomically with SHA-256 verification and local caching
  - Probes exact chapter duration via `ffprobe`
  - Computes verse `(start_s, end_s)` spans, excludes `verse 0` headers cleanly, flags speaking-rate/duration anomalies
  - Slices clean 16 kHz mono WAV/FLAC clips via `ffmpeg`
  - Optionally pairs every verse with its parallel **English spoken verse** (`--english-anchor ENGESVN1DA`) by canonical `vref` (`MRK 1:1`)
  - Emits **zero-leakage chapter-split** `train.jsonl`, `dev.jsonl`, `test.jsonl`, and `dataset_manifest.json`
- **Immutable Run Store + SQLite Registry (`runs/index.sqlite3`):** Every experiment records `manifest.json`, `trials.jsonl`, `summary.json`, and `report.md` with language-clustered hierarchical bootstrap CIs.

---

## Data Commons Developer API (`datacommons.bible/api/v1`)

Alongside Bible Brain, this repo integrates the growing **Data Commons Developer API** (`DATA_COMMONS_API_KEY` in `.env`) — giving direct access to openly licensed speech and parallel-text datasets including:

- **XRI Global (`xri/*`, 12 datasets):**
  - [`xri/biafada-kriol-speech`](https://datacommons.bible/datasets/xri/biafada-kriol-speech) (`cc0-1.0`, **7.75 GB** Parquet): **557 spoken Biafada ↔ Upper Guinea Crioulo (Kriol) phrase pairs** (`524` current + `33` retakes, `Zxxx` unwritten pure S2ST), **26.8 h** of Biafada conversation turns, and **54.0 h** of multi-mic field sessions (`186.3 h` summed across microphones).
  - **11 XRI parallel-text NMT datasets** (~8,000 sentences each, `cc-by-sa-4.0` / `cc-by-nc-sa-4.0`): Omani Arabic, Dhofari Arabic, Shihhi Arabic, Alas, Batak Toba, Gayo, Tsudakhar (Dargwa), Puma, Konongo, Ngoreme, and Rwila — **5 of which (`btz`, `bbc`, `dar`, `kcz`, `rwl`) pair directly with downloadable Bible Brain audio filesets that have no Bible Brain text!**
- **Masakhane BibleTTS (`masakhane/*-bibletts`, 6 datasets, ~93 GB `cc-by-sa-4.0`):** Studio-quality clean Bible TTS audio in Akuapem Twi, Asante Twi, Ewe, Hausa, Lingala, and Yoruba.
- **Bible Aquifer FIA Audio (`bible-aquifer/fia*-audio-*`, 13 datasets, `cc-by-sa-4.0`):** Oral translation guide and key-terms audio across 10 languages.

```bash
# Explore Data Commons datasets
audiofactory dc-list --org xri
audiofactory dc-list --data-type audio

# Inspect dataset card & file tree
audiofactory dc-info xri/biafada-kriol-speech --card
audiofactory dc-files xri/biafada-kriol-speech --prefix pairs/

# Download just the 42.6 MB Biafada-Kriol S2ST pairs Parquet (SHA-256 verified)
audiofactory dc-download xri/biafada-kriol-speech --prefix pairs/
```

---

## LangQuest CC0 Oral Bible Translation Corpus (`lq-*`)

The factory also integrates **LangQuest's CC0 oral Bible translation catalog** (read-only metadata via `POST /ops/api/read`, content-addressed 44.1 kHz studio WAV clips from Cloudflare R2 with SHA-256 verification — zero PII ever accessed):

```bash
# List CC0 oral Bible languages ranked by verse-marked clips & target recordings
audiofactory lq-summary --limit 30

# Export a verse-aligned CC0 audio manifest JSONL for a language (e.g. Santhali, Bhujel, Kuturmi)
audiofactory lq-export --iso sat --books LUK,MRK,ACT,ROM,HEB

# Download SHA-256 verified CC0 audio clips into AUDIO_FACTORY_DATA_DIR/langquest/raw/<iso>/
audiofactory lq-download --iso sat --books LUK --limit 100
```

---

## Open-License Studio Corpora (Zero API Key Required)

### Snow Mountain (`bridgeconn/snow-mountain`, `CC BY-SA 4.0`, 15 Indian Languages / 157.9 GB)
Studio-recorded, single-speaker Indian Audio Bibles pre-sliced to verse-level WAVs with Devanagari/Indic transcripts — including **10 North-Indian Himachal Pahari / Indo-Aryan NTs** (`bhadrawahi`, `bilaspuri`, `dogri`, `gaddi`, `haryanvi`, `kangri`, `kulvi`, `kulvi_outer_seraji`, `mandeali`, `pahari_mahasui` — 5 directly overlapping Davar's TLF list), Hindi OT (39 books), and **4 full 66-book Dravidian Bibles** (`kannada`, `malayalam`, `tamil`, `telugu`):

```bash
audiofactory sm-list
audiofactory sm-list --davar-overlap-only
audiofactory sm-download dogri --books LUK,ACT
```

### BibleTTS (`OpenSLR 129`, `CC BY-SA 4.0`, 6 African 48 kHz Studio Bibles)
High-fidelity 48 kHz 24-bit single-speaker studio Bibles in Akuapem Twi, Asante Twi, Ewe, Hausa, Lingala, and Yoruba with book-level `train` / `dev` (`EZR`) / `test` (`COL`) splits:

```bash
audiofactory bibletts-list
audiofactory bibletts-download hausa --splits dev,test
```

### Jesus Film Project (`jesusfilm.org` Public GraphQL — 2,313 Frame-Aligned Languages)
Queries the public `api-gateway.central.jesusfilm.org` GraphQL API for the **2,313-language *JESUS* film** (`1_jf-0-0` + its 61 Bible-cited scene clips), the four **LUMO word-for-word Gospels** (`GOMattCollection`, `GOMarkCollection`, `GOLukeCollection`, `GOJohnCollection`), *Magdalena* (249 langs), and *Story of Jesus for Children* (193 langs) — downloading WebVTT scripts, extracting 16 kHz mono WAVs from `distroLow` MP4s via `ffmpeg`, and optionally slicing cue-aligned parallel speech utterances:

```bash
audiofactory jf-catalog --featured
audiofactory jf-clips 1_jf-0-0
audiofactory jf-languages 1_jf-0-0 --with-subtitles --limit 30
audiofactory jf-download 1_jf6102-0-0 --iso eng,fra --slice-vtt
```

### Open 8-Gate Blind Audio Bible QA (`qa-audit`) & Colab Narrator-Clone Demo
Audit any generated or studio Audio Bible blindly against a narrator reference set (`A01`–`A08`: SpeechBrain `ECAPA-TDNN` speaker lock, `Praat` prosody/pitch/HNR, `BS.1770` LUFS & studio SNR, 50 Hz speech-only stutter-loop detection, and `Audio-FastIso`/`Audio-FastNat` strictly-indirect OOV & duration triangulation), or launch the 1-book Luke `F5-TTS` (`use_ema=False`) narrator-clone training notebook directly on a Google Colab GPU:

- **Blind QA CLI:** `audiofactory qa-audit --ref-dir <luke_wavs> --cand-dir <acts_wavs> --language dgo --out-html qa_report.html --embed-audio`
- **Google Colab GPU Notebook:** [`experiments/davar-narrator-demo/colab_snow_mountain_f5tts.ipynb`](experiments/davar-narrator-demo/colab_snow_mountain_f5tts.ipynb)
- **Davar Local Archive Ingest:** `audiofactory davar-catalog` / `audiofactory davar-ingest <local.zip>`

---

## Seven Ready-to-Run Experiment Tracks (`experiments/`)

| Track | Directory | Focus |
|---|---|---|
| **S2UT OOV & Golden Path** | [`experiments/s2ut-oov-golden-path`](experiments/s2ut-oov-golden-path) | 20+4 Audio Bible Mimi S2UT pilot: Luke-only adaptation on 4 unseen languages, waveform foreign-vocab flagging, targeted vs random elicitation A/B (4/4 wins), and 397-verse Golden Path curriculum |
| **Audio Anomaly QE** | [`experiments/audio-anomaly-qe`](experiments/audio-anomaly-qe) | Zero-reference cross-verse duration & speaking-rate relational geometry (audio counterpart to `FastIso v1.2`) |
| **Low-Resource ASR** | [`experiments/asr-low-resource-lora`](experiments/asr-low-resource-lora) | Few-shot MMS-1B-all / Whisper LoRA fine-tuning & chapter-split CER/WER benchmarking |
| **Clean Non-Drama TTS** | [`experiments/tts-non-drama-voice`](experiments/tts-non-drama-voice) | Single-speaker `*1DA` voice curation, Toucan/F5/Qwen-TTS fine-tuning & roundtrip intelligibility |
| **Parallel Bible S2ST** | [`experiments/s2st-parallel-bible`](experiments/s2st-parallel-bible) | Verse-aligned English ↔ 730-language Speech-to-Speech & Speech-to-Text translation |
| **Audio ICL Carving** | [`experiments/audio-icl-carving`](experiments/audio-icl-carving) | Functional-MRI (`Chantless`) & ternary compression for speech encoders and audio-LLMs |
| **Synthetic vs Real Audio** | [`experiments/synthetic-vs-real-audio`](experiments/synthetic-vs-real-audio) | Narrator prosody, naturalness, and uniqueness benchmarks for AI-narrated audio Bibles |

---

## Quick Start

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev]"

cp .env.example .env
# Add BIBLE_BRAIN_ACCESS_KEY=... (and optional DATA_COMMONS_API_KEY=...) to .env (gitignored)

# 1. Sync downloadable catalog + timestamps (~5s)
audiofactory sync-catalog

# 2. Explore clean non-drama NT Bibles with timestamps & paired text
audiofactory search --non-drama --has-timestamps --same-bible-text --testament NT --limit 20

# 3. Materialize a 1-chapter smoke dataset with parallel English audio anchor
audiofactory materialize ABIWBTN1DA --books MRK --max-chapters 1 --english-anchor ENGESVN1DA

# 4. Run the reference-free Audio Anomaly QE benchmark on the materialized data
audiofactory run experiments/audio-anomaly-qe

# 5. Scaffold a new experiment on any track
audiofactory new my-mms-adapter --track asr --question "Does 100-verse MMS adapter beat zero-shot?"
```

### Running on a GPU Workstation

Point `AUDIO_FACTORY_DATA_DIR` (and `HF_HOME`) at a high-capacity local NVMe/SSD volume before downloading multi-language panels:

```bash
export AUDIO_FACTORY_DATA_DIR=/path/to/large-disk/audio-bible-data
export HF_HOME="$AUDIO_FACTORY_DATA_DIR/hf-cache"
uv pip install -e ".[dev,metrics,ml]"
```

## License

MIT — see [`LICENSE`](LICENSE). Note that downloaded audio and scripture texts remain governed by each Bible Brain licensor's terms or each Data Commons dataset's license (preserved in every manifest row; never committed to git).
