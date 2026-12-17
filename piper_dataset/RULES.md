# Batch generation contract

Standing rules for every "generate the next batch" prompt. This file is the
source of truth; the tooling in `tools/` implements it.

## 1. Batch size and voice allocation

* Exactly **100 dataset lines per run**, read from the uploaded `id<TAB>text`
  corpora in `corpora/`.
* **10 clips per voice across 10 distinct voices** (10 x 10 = 100).
* **No ID is ever repeated.** The offset and the processed-ID ledger live in
  `dataset/state.json`; each run advances `next_offset` by 100 automatically.
* Allocation is deterministic: with the batch's 100 lines in corpus order,
  lines 1-10 go to `v00`, 11-20 to `v01`, ... 91-100 to `v09`.

## 2. TTS generation and alignment

* One `generate_speech` call per voice, carrying that voice's 10 lines, so a
  full batch costs 10 calls. Each call returns one long take (~30-50 s).
* That long take is split back into 10 clips, silence-trimmed, and aligned.
* All audio is **22050 Hz, 16-bit mono WAV** at `dataset/wav/<id>.wav`.

### Whisper status

Whisper is specified for segmentation (`word_timestamps=True`) but **cannot run
in the build environment**: `openaipublic.azureedge.net` and
`huggingface.co` are unreachable, so neither `openai-whisper` nor
`faster-whisper` can obtain weights.

Replacement, in `tools/split_batch.py`:

* **split boundaries** come from a real energy VAD (measured silence) resolved
  by dynamic programming against syllable-weighted expected durations, which
  forces exactly 10 clips per take;
* **silence trimming** is measured the same way;
* **word timestamps** map the known transcript onto measured speech runs, so
  they are approximate to about one syllable.

For ASR-grade word timings, run Whisper in Colab over `dataset/wav/*.wav`
(`word_timestamps=True`); `metadata.csv` already holds exact transcripts and
`dataset/timestamps/` holds the current approximations.

## 3. Piper metadata

`dataset/metadata.csv`, UTF-8, no header, appended in strict LJSpeech layout:

```
<id>|<voice_name>|<text>
```

`<id>` is the corpus id verbatim, so `dataset/wav/<id>.wav` is the audio for
that row. Two companion files are emitted for preprocessors that want them:

* `dataset/metadata_ljspeech.csv` -- `<id>|<text>` single-speaker form
* `dataset/metadata_piper.csv` -- `<id>|<speaker_id>|<text>` with integer
  speaker ids, as `piper_train` multi-speaker training expects

`dataset/speakers.json` maps `voice_name` -> integer `speaker_id`, engine voice
id, and style.

## 4. Git

Commit message: `feat(dataset): add batch <N> (100 samples across 10 voices)`.

Work lands on the session branch and merges to `main` through a pull request;
the merge commit is the reported hash. Merging directly to `main` from this
agent is not permitted.

## 5. Execution

Runs end to end without confirmation and reports the completed ID range and the
merge commit hash.
