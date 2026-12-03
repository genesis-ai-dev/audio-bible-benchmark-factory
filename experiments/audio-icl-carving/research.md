# Audio Functional-MRI Carving & Ternary Compression

## Lineage from our text experiments
In `Daniel's eBible Factory Model Training` and `Ternary Model ICL Experiment`, we proved:
1. **Functional-MRI carving (`Chantless`)** on disjoint unseen-language + cipher trajectories carved `Qwen3-4B` to `2.10 GB` (`26.1%` BF16) and `Qwen3.8-27B` to `14.84 GB` (`27.1%` BF16) — *beating* full BF16 and Uniform `Q4_K_M` on every held-out translation benchmark with zero weight training.
2. **Ternary induction-head bottleneck:** attention/copy heads need higher precision (`Q4/Q6`), while 70% of MLP weights tolerate extreme compression (`Q2/ternary`).

## Audio hypothesis to test on GPU
Apply the exact same disjoint-language MRI calibration to:
- **Audio encoder blocks** (phonetic/acoustic front-end vs semantic cross-attention layers)
- **Multimodal audio-LLM adapters** (speech-to-text & speech-to-speech ICL with retrieved audio examples!)
- Measure the Pareto frontier (`size` vs `speed` vs `unseen-language CER / S2ST chrF++`).
