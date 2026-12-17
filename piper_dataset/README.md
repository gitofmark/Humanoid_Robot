# Piper voice dataset

Two layouts live here. `dataset/` is the batch pipeline specified in
[`RULES.md`](RULES.md) and is what the Colab notebook should consume;
`<voice>/` directories (`voice-03/`) are the original per-voice build and are
kept as-is.

## dataset/ -- batch pipeline

```
dataset/
├── wav/<id>.wav                 22050 Hz, 16-bit mono
├── metadata.csv                 <id>|<voice_name>|<text>
├── metadata_ljspeech.csv        <id>|<text>
├── metadata_piper.csv           <id>|<speaker_id>|<text>
├── speakers.json                voice_name -> speaker_id, style, engine voice
├── timestamps/batch-<N>.json    durations, segments, word timings, confidence
└── state.json                   next_offset + processed-ID ledger
```

One batch is 100 lines, 10 clips each for 10 voices. Batch 1 covers
`0000000001`-`0000000115`; `state.json` holds the offset, so the next run picks
up automatically and no ID can repeat.

Pipeline per batch:

```sh
python piper_dataset/tools/batch_plan.py --batch 2     # pick lines, build prompts
# one generate_speech call per voice using the printed prompt_text (10 calls)
python piper_dataset/tools/split_batch.py --batch 2    # split, trim, align, write
python piper_dataset/tools/validate_batch.py --expect 200
```

### How the split works, and its confidence

Each voice is synthesized as a single take containing its 10 lines separated by
blank lines. `split_batch.py` finds every voiced run with an energy VAD, then a
dynamic program partitions those runs into exactly 10 groups, scoring each
candidate by:

* **rate fit** -- a group's speech time should equal `syllables / rate`, where
  `rate` is the voice's fitted articulation rate (re-fitted over 5 iterations);
  deviation beyond 12% is penalized linearly;
* **pause reward** -- cuts are rewarded by `log(pause length)`, and cuts in
  pauses under 150 ms are effectively forbidden, so a clip never ends mid-phrase.

Each clip records `boundary_confidence` (`high`/`medium`/`low`) from how far the
chosen cuts stand out among the take's pauses, plus `cut_pause_percentile`.
Batch 1: 10 high, 90 medium, 0 low. Voices whose generator emits uniformly long
pauses (every pause 250-500 ms) cannot be split with certainty without ASR --
for those, re-check with Whisper in Colab before trusting the transcript pair
beyond training.

**Size:** 100 clips of WAV is ~25 MB. Committing ten such batches would add
~250 MB to git; switch to one zip per batch or git-lfs by batch 2-3.

---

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
