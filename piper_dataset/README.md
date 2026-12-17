# Piper voice dataset

Training data for [Piper](https://github.com/rhasspy/piper) TTS voices, generated
from the text corpora in this repo:

| Corpus file | Lines | Domain |
|---|---|---|
| `0000000001_0300000050_General.txt` | 550 | general narration |
| `3000000001_3000000300_Chat.txt` | 300 | everyday chat |
| `4000000001_4000000300_CustomerService.txt` | 300 | customer service |

**Target: 10 clips per voice, 10 voices.** The clip count per turn is capped by
the speech generator (10 `generate_speech` calls per turn), so a full 100-clip
batch is assembled over 10 turns — one voice per turn.

## Layout

```
piper_dataset/
├── manifest.json                 # index of every built voice
├── specs/<voice>.json            # exact clip ids + transcripts + corpus line refs
├── tools/build_dataset.py        # mp3 -> 22050 Hz mono PCM_16 wav + timestamps
├── tools/validate_dataset.py     # format gate for piper_train
└── <voice>/
    ├── wavs/<clip_id>.wav        # 22050 Hz, mono, 16-bit  <- what Piper eats
    ├── metadata.csv              # LJSpeech style: <clip_id>|<transcript>
    ├── metadata_paths.csv        # same, first column is wavs/<clip_id>.wav
    └── timestamps.json           # per-clip duration, phrase segments, word timings
```

## Format contract

Piper's preprocessor (`piper_train.preprocess --dataset-format ljspeech`) expects
a directory with `metadata.csv` (`|`-separated, one `id|text` row per clip) and a
`wavs/` folder, with **22050 Hz mono 16-bit PCM** audio. Both metadata variants
are shipped because Piper versions disagree on whether the first column is a bare
id or a path relative to the dataset root.

Clip naming is `<voicecode>_<corpus><line>` — e.g. `v03_g0002` is voice-03,
General corpus, source line 2. The voice code is a short tag, not the internal
voice id.

## Timestamps and the Whisper question

`timestamps.json` carries, per clip: trimmed duration, measured speech segments
(from an energy VAD), and per-word start/end times.

Whisper is **not** used. Its weights live on `openaipublic.azureedge.net` and
`huggingface.co`, neither of which is reachable from the build environment, so
`openai-whisper`/`faster-whisper` cannot be installed and could not load a model
even if they were. Because every clip here is synthesized from text we already
know exactly, alignment instead maps the known word sequence onto the measured
speech segments weighted by syllable count:

* **segment boundaries are measured** — they come from real silence gaps;
* **word boundaries are estimated** — accurate to roughly ±1 syllable.

If you need ASR-grade per-word timings, run Whisper inside the Colab notebook on
`<voice>/wavs/*.wav`; the transcripts in `metadata.csv` are exact, so you can
also force-align against them directly.

## Building

```sh
python -m venv .venv
. .venv/bin/activate
pip install numpy soundfile scipy

# raw clips first (one mp3 per spec item, named <clip_id>.mp3), then:
python piper_dataset/tools/build_dataset.py --voice voice-03 --raw-dir /tmp/piper_raw
python piper_dataset/tools/validate_dataset.py
```

`build_dataset.py` trims edge silence (30 ms pad), normalizes to -1 dBFS, writes
PCM_16 at 22050 Hz, and refuses to run if a raw clip is missing.

## Voices built so far

| Voice | Style | Clips | Total audio |
|---|---|---|---|
| `voice-03` | male, narration, deep steady read (selected) | 10 | 36.19 s |

`voice-03` is the voice whose reference sample measured 22.28 s. Remaining voices
(`voice-00`, `voice-01`, `voice-02`, `voice-04`, `voice-05`, plus additional
auditions) follow one per batch.

## Size note

Ten clips is ~1.6 MB of WAV. A full 10-voice batch is ~16 MB, which is fine for
git, but if batches keep accumulating consider one zip per voice or git-lfs
before the repo passes a few hundred MB.
