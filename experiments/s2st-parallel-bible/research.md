# Parallel Bible Speech-to-Speech & Speech-to-Text Translation (`S2ST`)

## Why this track is special
Bible Brain's downloadable endpoint has **14 English audio Bibles with timestamps** (e.g. `ENGESVN1DA`, `ENGKJVN1DA`) and **730+ languages with verse-level timestamps** — all keyed to the exact same canonical `vref` (`MRK 1:1`, etc.). That gives instant, parallel **spoken-verse ↔ spoken-verse** pairs across hundreds of low-resource languages for:
- Direct Speech-to-Text Translation (Audio EN → Target Text, or Target Audio → EN Text)
- Direct Speech-to-Speech Translation (discrete speech units / Audio-LLM ICL)
- Oral Bible Translation (OBT) drafting + back-translation quality estimation

## Complementary Data Commons S2ST corpus (`xri/biafada-kriol-speech`)
- **`xri/biafada-kriol-speech`** (`cc0-1.0`, Public Domain): `524` spoken Biafada (`bif`, unwritten `Zxxx`) ↔ Upper Guinea Crioulo (`pov`, Kriol) phrase pairs (`+33` retakes, `42.6 MB` Parquet in `pairs/`), plus `26.8 h` Biafada conversation turns and `54.0 h` field sessions for self-supervised oral-language speech pretraining.
- **Important scientific caveat (from XRI card):** in `pairs/`, speaker and language are confounded (one reader for Biafada, one translator for Kriol) — never train language-ID on `pairs/`, and evaluate S2ST generalization with speaker awareness.
