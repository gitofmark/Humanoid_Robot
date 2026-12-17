#!/usr/bin/env python3
"""Validate a built Piper dataset directory against what piper_train expects.

Checks, for every voice directory that contains ``metadata.csv``:

* each metadata row is ``id|text`` with a non-empty transcript;
* the matching ``wavs/<id>.wav`` exists and is mono 16-bit PCM at 22050 Hz;
* clip duration is inside Piper's comfortable training window (0.5-15 s);
* ids are unique and every wav on disk is listed in the metadata;
* ``timestamps.json`` covers exactly the same ids as ``metadata.csv``.

Usage:
    python piper_dataset/tools/validate_dataset.py            # all voices
    python piper_dataset/tools/validate_dataset.py voice-03   # one voice
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import soundfile as sf

TARGET_SR = 22050
MIN_DUR, MAX_DUR = 0.5, 15.0


def validate_voice(voice_dir: Path) -> list[str]:
    errs: list[str] = []
    meta = voice_dir / "metadata.csv"
    if not meta.exists():
        return [f"{voice_dir.name}: metadata.csv missing"]

    ids: list[str] = []
    for lineno, line in enumerate(meta.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        if "|" not in line:
            errs.append(f"{voice_dir.name}: metadata.csv line {lineno} has no '|'")
            continue
        cid, text = line.split("|", 1)
        cid, text = cid.strip(), text.strip()
        if not cid or not text:
            errs.append(f"{voice_dir.name}: metadata.csv line {lineno} is incomplete")
            continue
        ids.append(cid)

        wav = voice_dir / "wavs" / f"{cid}.wav"
        if not wav.exists():
            errs.append(f"{voice_dir.name}: missing wav for {cid}")
            continue
        info = sf.info(str(wav))
        if info.samplerate != TARGET_SR:
            errs.append(f"{voice_dir.name}/{cid}: sample rate {info.samplerate} != {TARGET_SR}")
        if info.channels != 1:
            errs.append(f"{voice_dir.name}/{cid}: {info.channels} channels, expected mono")
        if info.subtype != "PCM_16":
            errs.append(f"{voice_dir.name}/{cid}: subtype {info.subtype}, expected PCM_16")
        if not MIN_DUR <= info.duration <= MAX_DUR:
            errs.append(f"{voice_dir.name}/{cid}: duration {info.duration:.2f}s outside "
                        f"{MIN_DUR}-{MAX_DUR}s")

    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        errs.append(f"{voice_dir.name}: duplicate ids {sorted(dupes)}")

    on_disk = {p.stem for p in (voice_dir / "wavs").glob("*.wav")}
    stray = on_disk - set(ids)
    if stray:
        errs.append(f"{voice_dir.name}: wavs not in metadata: {sorted(stray)}")

    ts_path = voice_dir / "timestamps.json"
    if ts_path.exists():
        ts = json.loads(ts_path.read_text(encoding="utf-8"))
        ts_ids = [c["id"] for c in ts.get("clips", [])]
        if set(ts_ids) != set(ids):
            errs.append(f"{voice_dir.name}: timestamps.json ids != metadata ids")
        for clip in ts.get("clips", []):
            words = clip.get("words", [])
            for prev, cur in zip(words, words[1:]):
                if cur["start"] < prev["end"] - 1e-3:
                    errs.append(f"{voice_dir.name}/{clip['id']}: word timings not monotonic "
                                f"at '{cur['word']}'")
                    break
            if words and words[-1]["end"] > clip["duration_s"] + 1e-2:
                errs.append(f"{voice_dir.name}/{clip['id']}: last word ends past clip end")
    else:
        errs.append(f"{voice_dir.name}: timestamps.json missing")
    return errs


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    wanted = sys.argv[1:]
    dirs = [root / w for w in wanted] if wanted else sorted(
        p for p in root.iterdir() if p.is_dir() and (p / "metadata.csv").exists()
    )
    if not dirs:
        print("no voice directories found")
        return 1

    errors: list[str] = []
    for d in dirs:
        errs = validate_voice(d)
        clips = len((d / "metadata.csv").read_text(encoding="utf-8").splitlines())
        status = "OK" if not errs else f"{len(errs)} problem(s)"
        print(f"{d.name}: {clips} clips - {status}")
        errors.extend(errs)

    if errors:
        print("\nFAIL")
        for e in errors:
            print(" -", e)
        return 1
    print("\nAll voice datasets valid.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
