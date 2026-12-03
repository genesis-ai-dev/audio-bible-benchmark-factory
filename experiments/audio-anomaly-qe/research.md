# Audio Anomaly Detection & Reference-Free Audio QE

## Research Question
Can **zero-reference relational geometry** (cross-verse duration ratio + speaking-rate isomorphism, extendable with WavLM/MMS acoustic embeddings) detect corrupted, truncated, shifted, or mis-aligned Bible audio verses on completely unseen low-resource languages?

## Why this matters
Just as `FastIso v1.2` caught text translation omissions/hallucinations in `< 1.6 ms` on CPU without a pretrained multilingual model, **Audio Relational Geometry** checks whether every target audio verse preserves the proportional length and acoustic-relational neighborhood of its English/source Bible anchor.

## Extension roadmap
1. **Baseline (implemented):** Log-duration ratio + chars/sec speaking-rate MAD z-score (`duration_isomorphism_scores`).
2. **Acoustic Embedding Echolocation (GPU):** Extract frozen `WavLM` / `MMS-300M` mean-pooled verse embeddings, compute within-language pairwise cosine similarity matrix, and compare against source-text/source-audio anchor similarity profiles (Bidirectional Audio RSA).
3. **Real Timestamp Audit:** Run across all 517 timestamped triple languages to flag chapter-level timestamp drift before ASR/TTS training!
