# Clean Non-Drama (*1DA) Bible TTS Playground

## Research Question
Can single-speaker, non-drama (`*1DA`) verse-sliced Bible Brain recordings train natural, intelligible low-resource scripture TTS voices (e.g. `IMS-Toucan`, `F5-TTS`, Kokoro, Qwen-TTS)?

## Hygiene rules
- Strictly filter `is_drama == false` (`*1DA`) — never mix dramatized music/SFX tracks (`*2DA`) into single-speaker TTS training!
- Filter verse clips to `[1.0s, 18.0s]` with clean speaking-rate (`chars_per_sec`) hygiene.
- Hold out whole chapters for prosody + roundtrip ASR intelligibility evaluation.
