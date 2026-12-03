# Low-Resource Bible ASR LoRA / Adapter Playground

## Research Question
How much does few-shot adapter/LoRA training (`facebook/mms-1b-all` CTC adapters or `openai/whisper-large-v3-turbo` LoRA) on clean non-drama (`*1DA`) verse-sliced Bible Brain recordings improve CER/WER on completely unseen held-out chapters?

## Why Bible Brain Downloadable Audio is ideal here
- **517+ ISO-639-3 languages** have downloadable MP3 audio + verse-level timestamps + same-Bible text!
- Zero-leakage chapter splits guarantee held-out evaluation chapters are acoustically and textually unseen.
- Pairs directly with `experiments/audio-anomaly-qe` to filter noisy timestamp spans before training.
