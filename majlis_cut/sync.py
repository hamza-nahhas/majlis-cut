"""Place camera clips on the master audio by comparing their sound.

For each clip a few one-minute probes of its own audio are searched in the
master recording with normalised cross-correlation. The probes must agree, and
the difference between the first and the last one measures clock drift.
"""
from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy import fft

SR = 4000
PROBE_S = 60.0


def read_audio(path: Path, sr: int = SR) -> np.ndarray:
    pcm = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr),
         "-f", "f32le", "-"], capture_output=True, check=True).stdout
    x = np.frombuffer(pcm, dtype=np.float32)
    return np.append(x[:1], x[1:] - 0.95 * x[:-1]).astype(np.float32)   # flatten the spectrum


def probe_video(path: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=r_frame_rate,width,height:format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, check=True).stdout
    info = json.loads(out)
    num, den = info["streams"][0]["r_frame_rate"].split("/")
    return {"fps": float(num) / float(den), "duration": float(info["format"]["duration"]),
            "width": info["streams"][0]["width"], "height": info["streams"][0]["height"]}


@dataclass
class Placement:
    path: str
    offset: float          # master time at which the clip's first frame falls
    duration: float
    fps: float
    confidence: float      # correlation of the best probe, 0..1
    drift_ms: float        # how far the clip's end slips against the master
    ok: bool


class Master:
    def __init__(self, path: Path):
        self.x = read_audio(path)
        self.n = fft.next_fast_len(len(self.x) + int(PROBE_S * SR), real=True)
        self.spectrum = fft.rfft(self.x, self.n)
        self.energy = np.concatenate(([0.0], np.cumsum(self.x.astype(np.float64) ** 2)))

    def locate(self, probe: np.ndarray) -> tuple[float, float]:
        """Best position (seconds) of the probe inside the master and its correlation."""
        m = len(probe)
        last = len(self.x) - m
        if last <= 0 or not probe.any():
            return 0.0, 0.0
        corr = fft.irfft(self.spectrum * np.conj(fft.rfft(probe, self.n)), self.n)[:last + 1]
        local = np.sqrt(np.maximum(self.energy[m:m + last + 1] - self.energy[:last + 1], 1e-9))
        ncc = corr / (local * float(np.linalg.norm(probe)) + 1e-9)
        # Ignore places where the master is almost silent: the ratio is meaningless there.
        ncc[local < 0.05 * np.median(local)] = 0.0
        k = int(np.argmax(ncc))
        return k / SR, float(ncc[k])


def place_clip(master: Master, path: Path, min_confidence: float = 0.12) -> Placement:
    info = probe_video(path)
    x = read_audio(path)
    m = int(min(PROBE_S, len(x) / SR * 0.8) * SR)
    starts = sorted({int(0.03 * len(x)), (len(x) - m) // 2, max(0, int(0.97 * len(x)) - m)})
    found = []
    for s in starts:
        at, score = master.locate(x[s:s + m])
        found.append((s / SR, at - s / SR, score))          # (position in clip, offset, score)
    best = max(found, key=lambda f: f[2])
    agree = [f for f in found if abs(f[1] - best[1]) < 0.25 and f[2] >= min_confidence]
    drift = (agree[-1][1] - agree[0][1]) * 1000 if len(agree) >= 2 else 0.0
    offset = float(np.median([f[1] for f in agree])) if agree else best[1]
    # One probe may fall outside the master (the clip starts before the recorder): two suffice.
    ok = best[2] >= min_confidence and (len(agree) >= 2 or len(found) == 1)
    return Placement(str(path), offset, info["duration"], info["fps"], best[2], drift, ok)


def place_all(master_audio: Path, clips: list[Path]) -> list[Placement]:
    master = Master(master_audio)
    return sorted((place_clip(master, c) for c in clips), key=lambda p: p.offset)


def camera_tracks(main: list[Placement], second: list[Placement], duration: float, fps: float,
                  trim: float = 0.5) -> list[dict]:
    """Clips for the two camera tracks: the first camera on track 1, the second on track 2.

    The second camera lies over the first and would hide it, so it is whole on its track but
    switched on only where the first one is missing. Everything sits on whole timeline frames,
    so the pieces of one clip follow each other without a slip.
    """
    def frame(seconds: float) -> int:
        return int(round(seconds * fps))

    def lay(placed: list[Placement]) -> list[tuple[Placement, int, int, int]]:
        """(clip, first frame, end frame, frame its own start falls on), none overlapping."""
        out: list[tuple[Placement, int, int, int]] = []
        for p in (q for q in placed if q.ok):
            zero = frame(p.offset)
            a = max(0, zero + frame(trim), out[-1][2] if out else 0)
            b = min(frame(duration), zero + frame(p.duration - trim))
            if b - a > 0.2 * fps:
                out.append((p, a, b, zero))
        return out

    def clip(p: Placement, a: int, b: int, zero: int, track: int, enabled: bool) -> dict:
        return {"path": p.path, "t0": a / fps, "t1": b / fps, "in": (a - zero) / fps,
                "duration": p.duration, "camera": "main" if track == 1 else "backup",
                "track": track, "enabled": enabled}

    first = lay(main)
    clips = [clip(p, a, b, zero, 1, True) for p, a, b, zero in first]
    # Where the first camera is on screen; a hole of a few frames is not worth a cut to the other.
    covered: list[list[int]] = []
    for _, a, b, _ in first:
        if covered and a - covered[-1][1] <= 0.2 * fps:
            covered[-1][1] = b
        else:
            covered.append([a, b])
    for p, a, b, zero in lay(second):
        edges = sorted({a, b} | {x for c in covered for x in c if a < x < b})
        for x, y in zip(edges, edges[1:]):
            hidden = any(c0 <= x and y <= c1 for c0, c1 in covered)
            clips.append(clip(p, x, y, zero, 2, not hidden))
    return sorted(clips, key=lambda c: (c["t0"], c["track"]))


def save(placements: list[Placement], out: Path) -> None:
    out.write_text(json.dumps([asdict(p) for p in placements], ensure_ascii=False, indent=1),
                   encoding="utf-8")
