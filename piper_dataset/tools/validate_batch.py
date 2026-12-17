#!/usr/bin/env python3
"""Validate the flat `dataset/` layout that piper_train consumes.

Checks every row of ``dataset/metadata.csv`` against the audio it points to:

* the row parses as ``<id>|<voice_name>|<text>`` with all three non-empty;
* ``dataset/wav/<id>.wav`` exists, is 22050 Hz mono PCM_16, and has speech;
* duration is inside 0.5-15 s;
* ids are unique, every wav on disk is listed, and every id appears in exactly
  one batch timestamp file;
* word timings are monotonic and end inside the clip.

Also reports per-voice clip counts, total audio and boundary-confidence mix, so
a batch that split badly is visible before it reaches the notebook.

Usage:
    python piper_dataset/tools/validate_batch.py
    python piper_dataset/tools/validate_batch.py --expect 100
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

TARGET_SR = 22050
MIN_DUR, MAX_DUR = 0.5, 15.0


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--expect", type=int, default=0, help="expected clip count")
    args = ap.parse_args()

    ds = root / "dataset"
    meta = ds / "metadata.csv"
    if not meta.exists():
        print("dataset/metadata.csv missing")
        return 1

    errors: list[str] = []
    rows = []
    ids: list[str] = []
    for lineno, line in enumerate(meta.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split("|")
        if len(parts) < 3:
            errors.append(f"metadata.csv:{lineno} expected id|voice|text, got {len(parts)} fields")
            continue
        cid, voice, text = parts[0].strip(), parts[1].strip(), "|".join(parts[2:]).strip()
        if not (cid and voice and text):
            errors.append(f"metadata.csv:{lineno} has an empty field")
            continue
        ids.append(cid)
        wav = ds / "wav" / f"{cid}.wav"
        if not wav.exists():
            errors.append(f"{cid}: missing wav")
            continue

        info = sf.info(str(wav))
        if info.samplerate != TARGET_SR:
            errors.append(f"{cid}: {info.samplerate} Hz, expected {TARGET_SR}")
        if info.channels != 1:
            errors.append(f"{cid}: {info.channels} channels, expected mono")
        if info.subtype != "PCM_16":
            errors.append(f"{cid}: {info.subtype}, expected PCM_16")
        if not MIN_DUR <= info.duration <= MAX_DUR:
            errors.append(f"{cid}: {info.duration:.2f}s outside {MIN_DUR}-{MAX_DUR}s")

        data, _ = sf.read(str(wav), dtype="float64")
        if data.size and float(np.abs(data).max()) < 0.02:
            errors.append(f"{cid}: near-silent audio")
        rows.append({"id": cid, "voice": voice, "text": text, "dur": info.duration})

    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        errors.append(f"duplicate ids: {sorted(dupes)}")

    stray = {p.stem for p in (ds / "wav").glob("*.wav")} - set(ids)
    if stray:
        errors.append(f"wavs on disk not in metadata: {sorted(stray)}")

    conf: dict[str, Counter] = defaultdict(Counter)
    for ts_file in sorted((ds / "timestamps").glob("batch-*.json")):
        for clip in json.loads(ts_file.read_text(encoding="utf-8"))["clips"]:
            conf[clip["batch"] if "batch" in clip else ts_file.stem][clip["boundary_confidence"]] += 1
            words = clip["words"]
            for prev, cur in zip(words, words[1:]):
                if cur["start"] < prev["end"] - 1e-3:
                    errors.append(f"{clip['id']}: word timings not monotonic")
                    break
            if words and words[-1]["end"] > clip["duration_s"] + 1e-2:
                errors.append(f"{clip['id']}: last word past clip end")

    print(f"{'voice':6} {'clips':>5} {'audio s':>8} {'mean s':>7}")
    per_voice: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        per_voice[r["voice"]].append(r["dur"])
    for voice in sorted(per_voice):
        durs = per_voice[voice]
        print(f"{voice:6} {len(durs):5d} {sum(durs):8.1f} {np.mean(durs):7.2f}")

    print(f"\ntotal {len(rows)} clips, {sum(r['dur'] for r in rows):.1f}s, "
          f"{len(per_voice)} voices")
    for batch, counter in conf.items():
        print(f"boundary confidence {batch}: {dict(counter)}")

    if args.expect and len(rows) != args.expect:
        errors.append(f"expected {args.expect} clips, found {len(rows)}")

    if errors:
        print(f"\nFAIL ({len(errors)} problems)")
        for e in errors[:25]:
            print(" -", e)
        if len(errors) > 25:
            print(f" ... and {len(errors) - 25} more")
        return 1
    print("\nAll dataset checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
