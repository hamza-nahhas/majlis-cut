"""Who speaks when, to the hundredth of a second, straight from the sound.

NVIDIA's Nemotron 3 Diarization (open weights, commercial use allowed), in its
quantized ONNX form, so nothing beyond onnxruntime is needed. It knows voices only
as "first heard", "second heard"; the text match tells which one is the reader.

The model hears 27 s at a time. What keeps a voice under the same number for the
whole lesson is a small memory of each speaker's clearest moments, passed along from
chunk to chunk. That bookkeeping is part of the published model but not of the ONNX
file, so it is written out here (`_Memory`), after the Transformers implementation
(Apache-2.0).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

SR = 16000
REPO = "onnx-community/Nemotron-3-Diarization-ONNX"
REVISION = "353b6f8ad2cac3580e982d7fbdf0a010786b0406"     # pinned: a new upload cannot change results
FILES = ("onnx/model_quantized.onnx", "onnx/model_quantized.onnx_data")
FRAME = 0.01                                 # seconds per output frame

N_FFT, WIN, HOP, N_MELS = 512, 400, 160, 128
FACTOR, HIDDEN, SPEAKERS = 8, 512, 8          # spectrogram frames per encoder frame
CHUNK, AHEAD, FIFO, PERIOD, CACHE = 340, 40, 40, 300, 264     # encoder frames (80 ms each)


def _mel_bank() -> np.ndarray:
    """Slaney mel filters, area-normalised (librosa's default bank)."""
    def to_mel(f):
        f = np.asarray(f, dtype=float)
        return np.where(f < 1000, f * 3 / 200, 15 + np.log(np.maximum(f, 1e-9) / 1000) * 27 / np.log(6.4))

    def to_hz(m):
        return np.where(m < 15, m * 200 / 3, 1000 * np.exp((m - 15) * np.log(6.4) / 27))
    edges = to_hz(np.linspace(0, to_mel(SR / 2), N_MELS + 2))
    bins = np.linspace(0, SR / 2, N_FFT // 2 + 1)
    up = (bins - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    down = (edges[2:, None] - bins) / (edges[2:] - edges[1:-1])[:, None]
    return (np.maximum(0, np.minimum(up, down)) * (2 / (edges[2:] - edges[:-2]))[:, None]).astype(np.float32)


_BANK = _mel_bank()
_WINDOW = np.pad(np.hanning(WIN), (N_FFT - WIN) // 2).astype(np.float32)


def _log_mel(x: np.ndarray, first: int, count: int) -> np.ndarray:
    """Log-mel frames first..first+count of the whole recording x (already pre-emphasised)."""
    a = first * HOP - N_FFT // 2
    b = a + (count - 1) * HOP + N_FFT
    part = np.pad(x[max(0, a):min(len(x), b)], (max(0, -a), max(0, b - len(x))))
    frames = np.lib.stride_tricks.sliding_window_view(part, N_FFT)[::HOP] * _WINDOW
    power = (np.abs(np.fft.rfft(frames, axis=1)) ** 2).astype(np.float32)
    return np.log(power @ _BANK.T + 2.0 ** -24)


class _Memory:
    """The speakers' clearest moments so far, and the last frames heard."""

    def __init__(self):
        self.embeds = np.zeros((0, HIDDEN), np.float32)
        self.probs = np.zeros((0, SPEAKERS), np.float32)
        self.fifo = np.zeros((0, HIDDEN), np.float32)
        self.packed = False

    def recall(self) -> np.ndarray:
        return np.concatenate([self.embeds, self.fifo])

    def update(self, chunk: np.ndarray, probs: np.ndarray, silence: np.ndarray) -> None:
        """chunk: the new frames. probs: this step's probabilities for the recalled frames, then the chunk."""
        kept, waiting = len(self.embeds), len(self.fifo)
        fifo = np.concatenate([self.fifo, chunk])
        if len(fifo) > FIFO:
            out = min(max(PERIOD, len(fifo) - FIFO), len(fifo))
            old = self.probs if self.packed else probs[:kept]
            embeds = np.concatenate([self.embeds, fifo[:out]])
            both = np.concatenate([old, probs[kept:kept + waiting + len(chunk)][:out]])
            fifo = fifo[out:]
            if len(embeds) > CACHE:
                embeds, both = self._pack(embeds, both, silence)
                self.packed = True
            self.embeds, self.probs = embeds, both
        self.fifo = fifo

    @staticmethod
    def _pack(embeds: np.ndarray, probs: np.ndarray, silence: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Keep the CACHE most telling frames, grouped by speaker, one silent frame after each group."""
        n = len(probs)
        budget = CACHE // SPEAKERS - 1
        yes, no = np.log(np.maximum(probs, 0.25)), np.log(np.maximum(1 - probs, 0.25))
        score = yes - no + no.sum(axis=1, keepdims=True) - math.log(0.5)
        speech = probs > 0.5
        score[~speech] = -np.inf
        good = score > 0
        score[~good & speech & (good.sum(axis=0, keepdims=True) >= budget // 2)] = -np.inf
        score[CACHE:] += 0.05                                        # lean towards the newest
        for count, boost in ((int(budget * 0.75), -2 * math.log(0.5)), (int(budget * 1.5), -math.log(0.5))):
            top = np.argsort(-score, axis=0, kind="stable")[:count]
            np.put_along_axis(score, top, np.take_along_axis(score, top, axis=0) + boost, axis=0)
        score = np.concatenate([score, np.full((1, SPEAKERS), np.inf, score.dtype)])
        flat = score.T.ravel()
        top = np.argsort(-flat, kind="stable")[:CACHE]
        top = np.sort(np.where(np.isneginf(flat[top]), flat.size, top))
        where = np.where(top == flat.size, n, np.minimum(top % (n + 1), n))
        return (np.concatenate([embeds, silence[None]])[where],
                np.concatenate([probs, np.zeros((1, SPEAKERS), probs.dtype)])[where])


def model_path() -> Path:
    """The model's files, downloaded once (120 MB) next to the transcription model.

    They go in a plain folder, not the shared store: there the weights may be a link to
    another folder, which onnxruntime can refuse to follow."""
    from huggingface_hub import constants, hf_hub_download

    folder = Path(constants.HF_HOME) / "majlis-cut" / REPO.split("/")[1]
    return [Path(hf_hub_download(REPO, f, revision=REVISION, local_dir=folder)) for f in FILES][0]


def listen(samples: np.ndarray, model: Path, progress=None, threads: int = 0) -> np.ndarray:
    """Chance that each voice is speaking, one row per 10 ms. samples: mono, 16 kHz."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    x = np.append(samples[:1], samples[1:] - 0.97 * samples[:-1]).astype(np.float32)
    frames = len(x) // HOP
    steps = -(-frames // FACTOR)
    memory = _Memory()
    out = []
    for a in range(0, steps, CHUNK):
        b = min(a + CHUNK, steps)
        end = min(b + AHEAD, steps)
        count = min(end * FACTOR, frames) - a * FACTOR
        mel = _log_mel(x, a * FACTOR, count)
        mel = np.pad(mel, ((0, (end - a) * FACTOR - count), (0, 0)))
        recalled = memory.recall()
        logits, embeds, silence = session.run(["logits", "chunk_embeds", "silence_embeds"], {
            "input_features": mel[None], "cached_embeds": recalled[None],
            "attention_mask": np.ones((1, len(recalled) + end - a), np.int64)})
        p = 1 / (1 + np.exp(-logits[0]))
        k = len(recalled)
        out.append(p[k * FACTOR:(k + b - a) * FACTOR])
        memory.update(embeds[0, :b - a], p.reshape(-1, FACTOR, SPEAKERS).mean(axis=1), silence)
        if progress:
            progress(b / steps)
    return np.concatenate(out)[:frames] if out else np.zeros((0, SPEAKERS), np.float32)


def load(audio: Path) -> np.ndarray:
    import subprocess

    pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", str(audio), "-vn", "-ac", "1", "-ar", str(SR),
                          "-f", "s16le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(pcm, np.int16).astype(np.float32) / 32768


def sides(audio: Path) -> tuple[bool, bool]:
    """(the talk is stereo, something in the recording is). See `_sides`."""
    import subprocess

    pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", str(audio), "-vn", "-ac", "2", "-ar", "8000",
                          "-f", "s16le", "-"], capture_output=True, check=True).stdout
    return _sides(np.frombuffer(pcm, np.int16).reshape(-1, 2))


def _sides(x: np.ndarray, rate: int = 8000) -> tuple[bool, bool]:
    """Do left and right differ? Judged over ten-second pieces: most of them differing means
    the talk itself is stereo, a few of them means music at the start or the like."""
    differ = []
    for n in range(0, len(x), 10 * rate):
        piece = x[n:n + 10 * rate].astype(np.float32)
        whole = float((piece ** 2).mean()) if len(piece) else 0.0
        if whole > 100:                           # not silence
            # 20 dB down is what lossy coding alone leaves
            differ.append(float(((piece[:, 0] - piece[:, 1]) ** 2).mean()) > 0.01 * whole)
    return bool(differ) and sum(differ) > len(differ) / 2, any(differ)


def hear(audio: Path, note: Path, source: dict, progress=None) -> tuple[np.ndarray, np.ndarray]:
    """(samples, chances) of a recording. The model's answer is kept in `note` for the next run."""
    import json

    samples = load(audio)
    key = json.dumps([source, REVISION], sort_keys=True)
    try:
        with np.load(note) as kept:
            if str(kept["key"]) == key:
                return samples, kept["chances"].astype(np.float32) / 255
    except (OSError, ValueError, KeyError):
        pass
    # Rounded before use too, so the next run, which reads the note, decides the very same.
    kept = np.round(listen(samples, model_path(), progress) * 255).astype(np.uint8)
    np.savez_compressed(note, key=key, chances=kept)
    return samples, kept.astype(np.float32) / 255


Turn = tuple[float, float, bool]                   # start, end, is it the reader


def settle(turns: list[list], shortest: float) -> list[list]:
    """Turns are [start, end, reader, seconds of speech]. Drop those with less speech than
    `shortest`, the briefest first, and join what they stood between."""
    turns = [list(t) for t in turns]
    while True:
        brief = [n for n, t in enumerate(turns) if t[3] < shortest]
        if not brief:
            return turns
        n = min(brief, key=lambda n: turns[n][3])
        del turns[n]
        if 0 < n < len(turns) and turns[n - 1][2] == turns[n][2]:
            turns[n - 1][1] = turns[n][1]
            turns[n - 1][3] += turns[n][3]
            del turns[n]


class Voices:
    """The reader's voice against everyone else's. Answers like `voice.VoiceModel`, and
    also gives the turns themselves, down to a single word."""

    def __init__(self, chances: np.ndarray):
        self.chances = chances
        self.accuracy = float("nan")
        self.reader: np.ndarray | None = None      # per frame: 1 reader, 0 someone else, -1 nobody
        self._stops: list[tuple[float, float]] | None = None

    def _during(self, ranges: list[tuple[float, float]]) -> np.ndarray:
        inside = np.zeros(len(self.chances), bool)
        for a, b in ranges:
            inside[max(0, int(a / FRAME)):max(0, int(b / FRAME))] = True
        return inside

    @staticmethod
    def _decide(lead: np.ndarray, clear: float = 0.2) -> np.ndarray:
        """Reader (1) or not (0) for each frame of speech, from the reader's lead over the others.

        The first time a voice is heard the model may hold both about equally likely for many
        seconds. Taken frame by frame that flickers, so such a stretch is decided as one."""
        out = (lead > 0).astype(int)
        unsure = np.abs(lead) < clear
        edges = np.flatnonzero(np.diff(np.r_[0, unsure, 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            out[a:b] = lead[a:b].sum() > 0
        return out

    def fit(self, reader: list[tuple[float, float]], other: list[tuple[float, float]]) -> bool:
        """reader / other: time ranges the text match is sure about. They only name the voices."""
        active = self.chances > 0.5
        speech = active.any(axis=1)
        r, o = self._during(reader) & speech, self._during(other) & speech
        if r.sum() * FRAME < 20 or o.sum() * FRAME < 20:
            return False
        reads = active[r].mean(axis=0) > active[o].mean(axis=0)
        if reads.all() or not reads.any():
            return False
        who = np.full(len(speech), -1)
        who[speech] = self._decide(self.chances[speech][:, reads].max(axis=1)
                                   - self.chances[speech][:, ~reads].max(axis=1))
        self.accuracy = float(((who[r] == 1).mean() + (who[o] == 0).mean()) / 2)
        if self.accuracy < 0.75:                   # one person reads and comments, or the voices blur
            return False
        self.reader, self._stops = who, None
        return True

    def reader_score(self, t0: float, t1: float) -> float | None:
        """1: only the reader speaks there, -1: only someone else."""
        if self.reader is None:
            return None
        who = self.reader[max(0, int(t0 / FRAME)):max(0, int(t1 / FRAME))]
        who = who[who >= 0]
        return float(2 * who.mean() - 1) if len(who) >= 20 else None

    def said_by_reader(self, t0: float, t1: float) -> bool:
        """Whether a word heard there is the reader's. Unclear counts as yes.

        The transcript gives hurried words almost no length: at least 0.2 s is listened to."""
        short = max(0.0, 0.2 - (t1 - t0)) / 2
        t0, t1 = t0 - short, t1 + short
        who = self.reader[max(0, int(t0 / FRAME)):max(0, int(t1 / FRAME)) + 1]
        who = who[who >= 0]
        return len(who) < 5 or who.mean() >= 0.5

    def stops(self) -> list[tuple[float, float]]:
        """Where the reader stops: half a second of silence, or less when someone else
        speaks in it. (start, end) in order."""
        if self.reader is None:
            return []
        if self._stops is None:
            edges = np.flatnonzero(np.diff(np.r_[0, self.reader != 1, 0]))
            self._stops = [(float(a * FRAME), float(b * FRAME)) for a, b in zip(edges[::2], edges[1::2])
                           if b - a >= 50 or (b - a >= 20 and (self.reader[a:b] == 0).sum() >= 15)]
        return self._stops

    def reading_time(self, t0: float, t1: float) -> np.ndarray:
        """Seconds the reader has spoken since t0, for each frame up to t1."""
        return np.cumsum(self.reader[max(0, int(t0 / FRAME)):max(0, int(t1 / FRAME))] == 1) * FRAME

    def turns(self, shortest: float = 0.2) -> list[Turn]:
        """Who speaks in order; a pause inside one person's speech does not end the turn."""
        if self.reader is None:
            return []
        edges = np.flatnonzero(np.diff(self.reader)) + 1
        raw: list[list] = []
        for a, b in zip(np.r_[0, edges], np.r_[edges, len(self.reader)]):
            who = self.reader[a]
            if who < 0:
                continue
            if raw and raw[-1][2] == bool(who):
                raw[-1][1] = b * FRAME
                raw[-1][3] += (b - a) * FRAME
            else:
                raw.append([a * FRAME, b * FRAME, bool(who), (b - a) * FRAME])
        return [(float(a), float(b), who) for a, b, who, _ in settle(raw, shortest)]


def cut_points(turns: list[Turn], samples: np.ndarray, fps: float, frames: int,
               reach: float = 0.3) -> list[tuple[int, int, bool]]:
    """Share the timeline out between the voices: (first frame, end frame, reader), with no hole
    and no overlap, so the two tracks together are the recording untouched.

    Each cut falls on the quietest frame edge between the two voices. When one starts
    right on the other's heels, the pause may be up to `reach` seconds to either side."""
    if not turns or frames <= 0:
        return []
    size = int(SR * 0.04)
    power = np.concatenate([[0.0], np.cumsum(samples.astype(np.float64) ** 2)])

    def loud(f: int) -> float:
        """Loudness just before and just after a frame edge."""
        at = int(f / fps * SR)
        a, m, b = (min(max(0, x), len(samples)) for x in (at - size, at, at + size))
        return sum(10 * math.log10((power[q] - power[p]) / max(1, q - p) + 1e-10) for p, q in ((a, m), (m, b)))

    cuts = [0]
    owners = [turns[0][2]]
    for p, q in zip(turns, turns[1:]):
        lo, hi = min(p[1], q[0]) * fps - 1, max(p[1], q[0]) * fps + 1
        first = max(cuts[-1] + 1, math.floor(p[0] * fps) + 1, math.floor(lo - reach * fps))
        last = min(frames - 1, math.ceil(q[1] * fps) - 1, math.ceil(hi + reach * fps))
        if first > last:
            first = last = max(cuts[-1] + 1, round((lo + hi) / 2))
        if first >= frames:
            break
        cuts.append(min(range(first, last + 1),
                        key=lambda f: loud(f) + 80 * max(0.0, lo - f, f - hi) / fps))
        owners.append(q[2])
    return list(zip(cuts, cuts[1:] + [frames], owners))
