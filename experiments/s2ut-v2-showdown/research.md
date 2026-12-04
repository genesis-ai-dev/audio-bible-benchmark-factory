# S2ST v2 Showdown — Universal IPA + Qwen3-4B + Toucan vs SeamlessM4T-v2 + CodeHiFiGAN

## Why Run 1 sounded mushy
Run 1 (`experiments/s2ut-oov-golden-path`) trained a 51M-parameter Transformer from scratch on
non-deduplicated 12.5 Hz `kyutai/mimi` `RVQ[0]` frames and reconstructed `RVQ[1..7]` independently
in parallel. That caused two bottlenecks:
1. Parallel independent residual quantization produces metallic vocoder artifacts.
2. Speaker timbre was entangled in `RVQ[0]`, causing acoustic neighbor mismatches and noisy rollouts.

## Head-to-Head Upgrades Tested Here (Same Exact `btt` & `abi` Held-Out Splits)
- **Direction 1 (Universal IPA-Pivot S2ST):**
  - Speaker-free target IPA extracted zero-shot from raw audio (`facebook/wav2vec2-xlsr-53-espeak-cv-ft`, zero target orthography).
  - Pretrained `Qwen/Qwen3-4B` (4-bit NF4 QLoRA) trained on 20 audio Bibles, frozen as a contrastive foreign-leak reference, then adapted strictly on Luke-only IPA (`btt`, `abi`).
  - Synthesized to 24 kHz voice-cloned audio via `IMS-Toucan` (`input_is_phones=True`, Luke speaker reference clip), using predicted per-phone `durations` for millisecond-exact waveform OOV bands.
- **Direction 2 (SeamlessM4T-v2 Speech Units + Studio `CodeHiFiGAN`):**
  - Speaker-rate-invariant deduplicated 10,000-unit codes extracted via Meta's `xlsr2_1b_v2` (layer 35) + `kmeans_10k.npy` (zero IPA recognizer dependency, zero target orthography).
  - Frozen Meta `SeamlessM4T-v2-Large` NLLB `text_encoder` (24-layer semantic anchor) + 20-language speech-unit decoder + frozen-base Luke-only adaptation.
  - Synthesized via Meta's pretrained studio `CodeHiFiGAN` vocoder (16 kHz).
