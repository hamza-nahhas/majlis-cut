"""Check of the voices: naming them, sharing out the sound, and the page following the reader.

    python tests/test_speakers.py

Runs without the voice model: its answers are made up here.
"""
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from majlis_cut.align import follow_turns  # noqa: E402
from majlis_cut.export import Timeline  # noqa: E402
from majlis_cut.speakers import SR, Voices, _Memory, _sides, cut_points, settle  # noqa: E402

READER, SHEIKH, GUEST = 1, 0, 2               # the commentator is heard first


def lesson(*parts):
    """(chances, samples) for parts of (seconds, voice or None)."""
    rng = np.random.default_rng(0)
    chances, sound = [], []
    for seconds, who in parts:
        p = np.full((round(seconds * 100), 8), 0.02, np.float32)
        if who is not None:
            p[:, who] = 0.95
        chances.append(p)
        sound.append(rng.normal(0, 0.1 if who is not None else 1e-4, round(seconds * SR)).astype(np.float32))
    return np.concatenate(chances), np.concatenate(sound)


# 0-30 commentary, 31-61 reading with one word (0.4 s) put right at 45, 62-92 commentary,
# a guest's question of 3 s at the end.
chances, samples = lesson((30, SHEIKH), (1, None), (14, READER), (.4, SHEIKH), (15.6, READER), (1, None),
                          (30, SHEIKH), (1, None), (3, GUEST))
v = Voices(chances)
assert v.fit([(32, 60)], [(3, 27), (65, 89)]) and v.accuracy > 0.95
turns = v.turns()
assert [t[2] for t in turns] == [False, True, False, True, False], turns
assert abs(turns[2][0] - 45) < .02 and abs(turns[2][1] - 45.4) < .02, "a single word is a turn"
assert turns[-1][1] > 95.9, "whoever is not the reader goes with the commentator"
assert v.reader_score(32, 40) == 1 and v.reader_score(5, 9) == -1 and v.reader_score(30.1, 30.9) is None

# A voice heard for the first time, both about as likely: one turn, not a flicker.
torn = chances.copy()
rng = np.random.default_rng(3)
torn[3100:3900, READER] = .54 + .05 * rng.random(800)
torn[3100:3900, SHEIKH] = .53 + .05 * rng.random(800)
shy = Voices(torn)
assert shy.fit([(32, 60)], [(3, 27), (65, 89)]) and [t[2] for t in shy.turns()] == [False, True, False, True, False]

# One voice for everything, or too little to go by: no separation.
alone = Voices(lesson((100, SHEIKH))[0])
assert not alone.fit([(30, 60)], [(0, 30)]) and alone.turns() == [] and alone.reader_score(0, 9) is None
assert not Voices(chances).fit([(32, 40)], [(3, 27)])

# Blips go, briefest first, and what they stood between becomes one turn again.
assert settle([[0, 5, True, 5], [5, 5.1, False, .1], [5.1, 9, True, 3.9]], .2) == [[0, 9, True, 8.9]]
assert settle([], .2) == []

# The two tracks together are the recording: no hole, no overlap, at any frame rate.
for fps in (25.0, 23.976, 29.97, 60.0):
    tl = Timeline("t", fps)
    total = tl.frames(len(samples) / SR)
    shares = cut_points(turns, samples, fps, total)
    assert shares[0][0] == 0 and shares[-1][1] == total and len(shares) == 5
    assert all(a[1] == b[0] and a[0] < a[1] for a, b in zip(shares, shares[1:]))
    assert 30 < shares[1][0] / fps < 31, "cut in the pause, not on speech"
    assert abs(shares[2][0] / fps - 45) < .4
    for a, b, reader in shares:                 # seconds and back must land on the same frames
        assert (tl.frames(a / fps), tl.frames(b / fps)) == (a, b)
assert cut_points([], samples, 25, 100) == [] and cut_points(turns, samples, 25, 0) == []
# A timeline shorter than the talk (a finished video ends two frames early) still closes neatly.
assert cut_points(turns, samples, 25, 1000)[-1][1] == 1000

# In the timeline file: reader, commentator, and the whole recording switched off.
with tempfile.TemporaryDirectory() as tmp:
    def tracks(channels, split):
        tl = Timeline("t", 25)
        wav = Path(tmp) / "a.wav"
        if split:
            for a, b, reader in cut_points(turns, samples, 25, 2400):
                tl.add_audio(wav, a / 25, b / 25, a / 25, 96, channels, track=1 if reader else 2)
            tl.add_audio(wav, 0, 96, 0, 96, channels, track=3, enabled=False)
        else:
            tl.add_audio(wav, 0, 96, 0, 96)
        root = ET.parse(tl.write_fcp7_xml(Path(tmp) / "t.xml")).getroot()
        return [([(int(c.find("start").text), int(c.find("end").text), int(c.find("in").text),
                   c.find("enabled").text, c.find("sourcetrack/trackindex").text) for c in t.findall("clipitem")],
                 t.findtext("enabled")) for t in root.findall("sequence/media/audio/track")]
    mono = tracks(1, True)
    assert [len(c) for c, _ in mono] == [2, 3, 1] and [e for _, e in mono] == [None, None, "FALSE"]
    assert mono[2][0] == [(0, 2400, 0, "FALSE", "1")]
    both = sorted(mono[0][0] + mono[1][0])
    assert both[0][0] == 0 and both[-1][1] == 2400 and all(a[1] == b[0] for a, b in zip(both, both[1:]))
    assert all(c[0] == c[2] for c in both), "every piece stays at its own time"
    stereo = tracks(2, True)
    assert [len(c) for c, _ in stereo] == [2, 2, 3, 3, 1, 1] and stereo[1][0][0][4] == "2"
    assert tracks(2, False) == [([(0, 2400, 0, "TRUE", "1")], None), ([(0, 2400, 0, "TRUE", "2")], None)]


# Is it stereo: the talk, only the music before it, or nothing.
rng = np.random.default_rng(2)
talk = np.repeat(rng.normal(0, 3000, (8000 * 60, 1)), 2, axis=1)
music = rng.normal(0, 3000, (8000 * 10, 2))
hush = np.zeros((8000 * 60, 2))
for x, answer in ((talk, (False, False)), (np.concatenate([music, talk]), (False, True)),
                  (rng.normal(0, 3000, (8000 * 60, 2)), (True, True)), (hush, (False, False)),
                  (np.concatenate([music, hush, hush]), (True, True))):
    assert _sides(x.astype(np.int16)) == answer


# The page follows the reader, not the quick remark.
# --- a remark in the middle of a reading ---------------------------------------------

# The reader for 40 s, a remark of 1.5 s, the reader again; 0.7 s of silence at 60 s.
spoken = np.full(8000, 1)
spoken[4000:4150], spoken[4150:4180], spoken[6000:6070] = 0, -1, -1
spoken[7000:7030] = -1                                   # a breath is not a stop
heard = Voices(np.zeros((8000, 8), np.float32))
heard.reader = spoken
assert np.allclose(heard.stops(), [(40.0, 41.8), (60.0, 60.7)]), heard.stops()
assert heard.said_by_reader(39.0, 39.5) and not heard.said_by_reader(40.2, 40.6)
assert not heard.said_by_reader(40.7, 40.7), "a word without length goes by what is around it"
assert abs(heard.reading_time(39.0, 43.0)[-1] - 2.2) < 0.02, "the remark is no reading time"

# The remark's words, said between two words of the book, get no place in it.
book_words = [f"كلمه{a}{b}" for a in "ابتثجحخدذر" for b in "سشصضطظعغفق"]
said = [{"w": w, "t0": 30.0 + 0.5 * n, "t1": 30.4 + 0.5 * n} for n, w in enumerate(book_words[:20])]
said += [{"w": w, "t0": 40.1 + 0.4 * n, "t1": 40.4 + 0.4 * n} for n, w in enumerate(["يعني", "هكذا", "نعم"])]
said += [{"w": w, "t0": 41.9 + 0.5 * n, "t1": 42.3 + 0.5 * n} for n, w in enumerate(book_words[20:40])]


class Told(Voices):
    def fit(self, reader, other):
        return True


from types import SimpleNamespace  # noqa: E402

from majlis_cut.align import align  # noqa: E402
told = Told(heard.chances)
told.reader = spoken
got = align(said, SimpleNamespace(words=book_words), voice=told)["pos"]
assert list(got[20:23]) == [-1, -1, -1], f"the remark moved the reading on: {got[18:25]}"
assert got[19] == 19 and got[23] == 20, got[18:25]


def follow(spans, turns, matched=()):
    words = [{"t0": t + .1, "t1": t + .4, "w": "x"} for t in np.arange(0, 100, .5)]
    anchors = [(n, n) for n, w in enumerate(words) if any(a <= w["t0"] < b for a, b in matched)]
    result = {"src": np.arange(len(words)), "runs": [SimpleNamespace(anchors=anchors)]}
    out = follow_turns([dict(t0=a, t1=b, j0=0, j1=1) for a, b in spans], turns, result, words)
    return [(round(s["t0"], 1), round(s["t1"], 1)) for s in out]


R, S = True, False
assert follow([(10, 40)], [(0, 9.9, S), (10, 20, R), (20, 21, S), (21, 40, R), (40.5, 60, S)]) == [(10, 40)], \
    "a word put right stays on the page"
assert follow([(10, 40)], [(10, 20, R), (20, 25, S), (25, 40, R)]) == [(10, 20), (25, 40)], \
    "five seconds of comment go to the camera"
assert follow([(10, 40)], [(0, 7, S), (7.5, 40, R)]) == [(7.3, 40)], "the page comes when the reader starts"
assert follow([(10, 40)], [(0, 12, S), (12, 38, R), (38, 50, S)]) == [(12, 38)], "and leaves when he stops"
assert follow([(10, 40)], [(10, 20, R), (20, 40, S)], matched=[(10, 40)]) == [(10, 40)], \
    "the commentator reading the book himself is reading"
assert follow([(10, 20), (20.1, 40)], [(5, 45, R)]) == [(4.8, 20.1), (20.1, 45.2)], "spans never overlap"

# The model's memory never outgrows its size, and keeps every voice heard.
memory, silence = _Memory(), np.zeros(512, np.float32)
rng = np.random.default_rng(1)
for step in range(6):
    who = step % 3
    chunk = np.full((340, 512), who + 1, np.float32)
    p = np.full((340, 8), .01, np.float32)
    p[:, who] = .9 + .05 * rng.random(340)
    known = np.full((len(memory.recall()), 8), .01, np.float32)
    known[np.arange(len(known)), np.maximum(0, memory.recall()[:, 0].astype(int) - 1)] = .9
    memory.update(chunk, np.concatenate([known, p]), silence)
    assert len(memory.embeds) <= 264 and len(memory.fifo) <= 40
assert {1, 2, 3} <= set(memory.embeds[:, 0].astype(int)), "an early voice is not forgotten"
print("speakers: all checks passed")
