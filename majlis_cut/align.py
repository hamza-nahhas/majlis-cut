"""Find where the transcript follows the book.

The reader reads the book word for word, the commentator speaks freely. So every
stretch of the transcript that matches the book, in order, is reading, and the
book position of the match tells which page is being read. Everything else is
commentary.

Method: exact word n-grams shared by transcript and book are anchors (i, j);
a chaining pass keeps the anchors that advance together through both texts,
allowing the transcript to wander off (commentary) and come back.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from rapidfuzz import fuzz

from .arabic import tokens
from .book import Book

K = 3              # words per anchor
MAX_OCC = 4        # an n-gram found more often than this in the book is too common to anchor on
LOOKBACK = 300
DIAG_SLACK = 8     # words the two texts may drift apart inside one reading run
DIAG_GAP = 30      # transcript words without any anchor that a reading run survives
JUMP = 3.0         # cost of leaving the book and coming back


@dataclass
class Run:
    i0: int        # transcript token range [i0, i1]
    i1: int
    j0: int        # book word range [j0, j1]
    j1: int
    anchors: list[tuple[int, int]]


def transcript_tokens(words: list[dict]) -> tuple[list[str], np.ndarray]:
    """Normalised tokens of the transcript and, for each, the index of its word."""
    toks: list[str] = []
    src: list[int] = []
    for n, w in enumerate(words):
        for t in tokens(w["w"]):
            toks.append(t)
            src.append(n)
    return toks, np.array(src, dtype=int)


def find_anchors(t: list[str], b: list[str]) -> np.ndarray:
    index: dict[tuple, list[int]] = defaultdict(list)
    for j in range(len(b) - K + 1):
        index[tuple(b[j:j + K])].append(j)
    out = []
    for i in range(len(t) - K + 1):
        js = index.get(tuple(t[i:i + K]))
        if js and len(js) <= MAX_OCC:
            out.extend((i, j) for j in js)
    return np.array(out, dtype=int).reshape(-1, 2)


def chain(anchors: np.ndarray) -> list[tuple[int, int]]:
    n = len(anchors)
    if n == 0:
        return []
    ti, bj = anchors[:, 0], anchors[:, 1]
    score = np.ones(n)
    prev = np.full(n, -1)
    far_best, far_idx = -np.inf, -1          # best chain end older than the lookback window
    for a in range(n):
        lo = max(0, a - LOOKBACK)
        if lo > 0 and score[lo - 1] > far_best:
            far_best, far_idx = score[lo - 1], lo - 1
        if a > lo:
            di = ti[a] - ti[lo:a]
            dj = bj[a] - bj[lo:a]
            off = np.abs(dj - di)
            diag = (dj > 0) & (off <= DIAG_SLACK) & (di <= DIAG_GAP)
            cost = np.where(diag, 0.3 * off,
                            JUMP + np.minimum(0.004 * np.abs(dj), 6.0) + np.where(dj <= 0, 2.0, 0.0))
            cand = score[lo:a] + 1.0 - cost
            cand[di <= 0] = -np.inf
            m = int(cand.argmax())
            if cand[m] > score[a]:
                score[a], prev[a] = cand[m], lo + m
        if far_idx >= 0 and far_best + 1.0 - (JUMP + 8.0) > score[a]:
            score[a], prev[a] = far_best + 1.0 - (JUMP + 8.0), far_idx
    a = int(score.argmax())
    path = []
    while a >= 0:
        path.append((int(ti[a]), int(bj[a])))
        a = int(prev[a])
    return path[::-1]


def split_runs(path: list[tuple[int, int]]) -> list[Run]:
    runs: list[Run] = []
    for i, j in path:
        if runs:
            r = runs[-1]
            pi, pj = r.anchors[-1]
            di, dj = i - pi, j - pj
            if dj > 0 and abs(dj - di) <= DIAG_SLACK and di <= DIAG_GAP:
                r.anchors.append((i, j))
                r.i1, r.j1 = i + K - 1, j + K - 1
                continue
        runs.append(Run(i, i + K - 1, j, j + K - 1, [(i, j)]))
    return runs


def _similar(a: str, b: str) -> bool:
    """A match strong enough to prove the reader is still on the book: short
    words such as «أن» or «في» turn up everywhere and prove nothing."""
    if len(a) < 3:
        return False
    return a == b or (len(a) >= 4 and fuzz.ratio(a, b) >= 75)


def extend_edges(runs: list[Run], t: list[str], b: list[str], reach: int = 20) -> None:
    """Grow each run over neighbouring words that still follow the book but had no exact anchor."""
    for n, r in enumerate(runs):
        floor = runs[n - 1].i1 + 1 if n else 0
        ceil = runs[n + 1].i0 - 1 if n + 1 < len(runs) else len(t) - 1
        for step in (-1, 1):
            i_edge, j_edge = (r.i0, r.j0) if step < 0 else (r.i1, r.j1)
            miss, best = 0, 0
            for m in range(1, reach + 1):
                i, j = i_edge + step * m, j_edge + step * m
                if not floor <= i <= ceil or not 1 <= j < len(b) - 1 or miss >= 2:
                    break
                if any(_similar(t[i], b[jj]) for jj in (j - 1, j, j + 1)):
                    best, miss = m, 0
                elif len(t[i]) >= 3:
                    miss += 1
            if step < 0:
                r.i0, r.j0 = r.i0 - best, r.j0 - best
            else:
                r.i1, r.j1 = r.i1 + best, r.j1 + best


# What the reader says before he starts a passage. It is his voice, so the page
# is put on screen from there.
LEAD_IN = set(tokens("أحسن الله إليكم إليك قال رحمه تعالى المصنف المؤلف بسم الرحمن الرحيم"))
LEAD_IN_KEY = set(tokens("أحسن قال بسم"))


def include_lead_in(runs: list[Run], t: list[str], reach: int = 9) -> None:
    for n, r in enumerate(runs):
        floor = runs[n - 1].i1 + 1 if n else 0
        i = r.i0
        while i - 1 >= floor and r.i0 - (i - 1) <= reach and t[i - 1] in LEAD_IN:
            i -= 1
        while i < r.i0 and t[i] not in LEAD_IN_KEY:     # «…بإذن الله» belongs to the commentator
            i += 1
        r.i0 = i


def align(words: list[dict], book: Book, min_read_s: float = 3.0,
          min_talk_s: float = 4.0, lead_in: bool = True, voice=None) -> dict:
    """Return the reading runs and, per transcript word, its book position (-1 = commentary)."""
    t, src = transcript_tokens(words)
    anchors = find_anchors(t, book.words)
    path = chain(anchors)
    runs = split_runs(path)
    t0 = np.array([w["t0"] for w in words])
    t1 = np.array([w["t1"] for w in words])

    def span(r: Run) -> float:
        return t1[src[r.i1]] - t0[src[r.i0]]

    def when(r: Run) -> tuple[float, float]:
        return float(t0[src[r.i0]]), float(t1[src[r.i1]])

    # A couple of matching words in the middle of free speech is a quotation, not reading.
    runs = [r for r in runs if len(r.anchors) >= 3]
    extend_edges(runs, t, book.words)

    # Learn the two voices from the parts the text match is sure about.
    heard = False
    if voice is not None and runs:
        sure_read = [(a + 1, b - 1) for a, b in map(when, runs) if b - a >= 8]
        edges = [0.0] + [x for r in runs for x in when(r)] + [float(t1[-1])]
        sure_talk = [(a + 3, b - 3) for a, b in zip(edges[::2], edges[1::2]) if b - a >= 15]
        heard = voice.fit(sure_read, sure_talk)

    def reader_voice(a: float, b: float) -> float:
        score = voice.reader_score(a, b) if heard else None
        return 0.0 if score is None else score

    # The commentator repeating a sentence of the book is still commentary.
    runs = [r for r in runs if not (span(r) < 12 and reader_voice(*when(r)) < -0.4)]
    # Join runs split by a stumble or a short interjection while the book goes on.
    merged: list[Run] = []
    for r in runs:
        if merged:
            p = merged[-1]
            if when(r)[0] - when(p)[1] < min_talk_s and -5 <= r.j0 - p.j1 <= 80:
                p.i1, p.j1 = r.i1, max(p.j1, r.j1)
                p.anchors.extend(r.anchors)
                continue
        merged.append(r)
    runs = [r for r in merged if span(r) >= min_read_s]

    # Book position of every transcript word inside a run, interpolated between anchors.
    # A remark thrown in by someone else has no place in the book: it must not move it on.
    remark = remarks(words, runs, src, voice) if heard and hasattr(voice, "turns") else np.zeros(len(words), bool)
    pos = np.full(len(words), -1, dtype=int)
    for r in runs:
        ii = np.arange(r.i0, r.i1 + 1)
        ii = ii[~remark[src[ii]]]
        if not len(ii):
            continue
        known = {r.i0: r.j0, r.i1: r.j1, **dict(r.anchors)}
        xs = [n for n, i in enumerate(ii) if int(i) in known]        # counted in the reader's words
        if not xs:
            continue
        ys = [known[int(ii[n])] for n in xs]
        jj = np.maximum.accumulate(np.interp(np.arange(len(ii)), xs, ys)).round().astype(int)
        pos[src[ii]] = np.clip(jj, 0, len(book.words) - 1)
    if lead_in:
        include_lead_in(runs, t)
    return {"runs": runs, "pos": pos, "tokens": t, "src": src,
            "n_anchors": len(anchors), "n_path": len(path),
            "voice": voice if heard else None,
            "voice_accuracy": voice.accuracy if heard and voice.accuracy == voice.accuracy else None}


def remarks(words: list[dict], runs: list[Run], src: np.ndarray, voice, own_reading_s: float = 12.0) -> np.ndarray:
    """Which transcript words were said by someone other than the reader.

    The commentator reading a long passage of the book himself is reading all the same."""
    out = np.array([not voice.said_by_reader(w["t0"], w["t1"]) for w in words], bool)
    starts = np.array([w["t0"] for w in words])
    in_book = np.zeros(len(words), bool)
    for r in runs:
        in_book[[int(src[i]) for i, _ in r.anchors]] = True
    for t0, t1, reader in voice.turns(shortest=1.0):
        if not reader and t1 - t0 >= own_reading_s:
            w0, w1 = np.searchsorted(starts, [t0, t1])
            if w1 > w0 and in_book[w0:w1].mean() >= 0.5:
                out[w0:w1] = False
    return out


def _boundary(end_prev: float, start_next: float) -> float:
    """Cut point in the pause between two words: close to the start of the next one."""
    gap = start_next - end_prev
    return start_next - 0.2 if gap > 0.5 else end_prev + gap / 2


def reading_spans(words: list[dict], result: dict, duration: float,
                  min_camera_s: float = 3.0) -> list[dict]:
    """Time ranges during which the book is on screen.

    They start as the matched runs. Then the reader's voice decides what the text
    cannot: reading that goes on past the matched words, and stretches the reader
    read that the transcript lost or the book text lacks (a verse cited in short).
    """
    src, pos, voice = result["src"], result["pos"], result["voice"]
    spans: list[dict] = []
    for r in result["runs"]:
        w0, w1 = int(src[r.i0]), int(src[r.i1])
        start = _boundary(words[w0 - 1]["t1"], words[w0]["t0"]) if w0 > 0 else 0.0
        end = _boundary(words[w1]["t1"], words[w1 + 1]["t0"]) if w1 + 1 < len(words) \
            else min(duration, words[w1]["t1"] + 0.3)
        if spans and start < spans[-1]["t1"]:
            start = spans[-1]["t1"]
        spans.append({"t0": start, "t1": end, "j0": r.j0, "j1": r.j1})
    if voice is None or not spans:
        return spans

    starts = np.array([w["t0"] for w in words])
    ends = np.array([w["t1"] for w in words])

    def snap(t: float) -> float:
        """Move a cut found by ear to the widest pause between words nearby."""
        n0, n1 = np.searchsorted(ends, t - 1.2), np.searchsorted(starts, t + 1.2)
        best, at = 0.25, t
        for n in range(max(1, n0 + 1), min(len(words), n1)):
            pause = starts[n] - ends[n - 1]
            if pause > best:
                best, at = pause, _boundary(ends[n - 1], starts[n])
        return float(at)

    def reader(a: float, b: float) -> float:
        score = voice.reader_score(a, b)
        return -9.0 if score is None else score

    out: list[dict] = []
    bounds = [None] + spans + [None]
    for prev, nxt in zip(bounds, bounds[1:]):
        a = prev["t1"] if prev else 0.0
        b = nxt["t0"] if nxt else duration
        if b - a >= 4:
            grid = np.arange(a, b - 3 + 1e-6, 1.0)             # 3 s windows, 1 s apart
            good = [reader(k, k + 3) > 0.45 for k in grid]
            lead = next((n for n, g in enumerate(good) if not g), len(good)) if prev else 0
            trail = next((n for n, g in enumerate(reversed(good)) if not g), len(good)) if nxt else 0
            whole = prev and nxt and b - a <= 30 and -5 <= nxt["j0"] - prev["j1"] <= 80 \
                and reader(a, b) > 0.2
            if (prev and nxt and lead == len(good)) or whole:    # the reader never stopped
                out[-1]["t1"], out[-1]["j1"] = nxt["t1"], nxt["j1"]
                continue
            if prev and lead >= 2:
                out[-1]["t1"] = min(b, snap(a + lead + 1))
            new_start = max(out[-1]["t1"] if out else 0.0, snap(b - trail - 1)) \
                if nxt and trail >= 2 else b
            # Islands: the reader alone for six seconds or more, away from any matched run.
            n = lead + 1 if prev else 0
            stop_at = len(good) - trail - (1 if nxt else 0)
            while n < stop_at:
                if good[n]:
                    m = n
                    while m + 1 < stop_at and good[m + 1]:
                        m += 1
                    if m - n + 1 >= 4:
                        out.append({"t0": snap(grid[n] + 0.5), "t1": snap(grid[m] + 2.5),
                                    "j0": None, "j1": None})
                    n = m + 1
                n += 1
            if nxt:
                nxt = dict(nxt, t0=new_start)
        if nxt:
            out.append(nxt)
    out.sort(key=lambda s: s["t0"])
    if hasattr(voice, "turns"):
        out = follow_turns(out, voice.turns(shortest=1.0), result, words, min_camera_s)
    out = [s for s in out if s["t1"] - s["t0"] > 0.5]
    # A camera shot of a second or two between two readings is only a flicker: stay on the book.
    joined: list[dict] = []
    for s in out:
        if joined and s["t0"] - joined[-1]["t1"] < min_camera_s:
            joined[-1]["t1"] = max(joined[-1]["t1"], s["t1"])
            if joined[-1]["j0"] is None:
                joined[-1]["j0"] = s["j0"]
            joined[-1]["j1"] = s["j1"] if s["j1"] is not None else joined[-1]["j1"]
        else:
            joined.append(s)
    return joined


def follow_turns(spans: list[dict], turns: list[tuple[float, float, bool]], result: dict, words: list[dict],
                 min_camera_s: float = 3.0, own_reading_s: float = 12.0) -> list[dict]:
    """Fit the reading spans to who is really speaking, when that is known to the word.

    A span starts and ends where the reader does, and gives way to the camera where the
    commentator breaks in for `min_camera_s` or more. A shorter remark (a word put right)
    stays on the page. The commentator reading a long passage of the book himself is
    reading all the same."""
    src = result["src"]
    starts = np.array([w["t0"] for w in words])
    in_book = np.zeros(len(words), bool)
    for r in result["runs"]:
        in_book[[int(src[i]) for i, _ in r.anchors]] = True

    def breaks_in(a: float, b: float) -> bool:
        if b - a < own_reading_s:
            return True
        w0, w1 = np.searchsorted(starts, [a, b])
        return w1 <= w0 or in_book[w0:w1].mean() < 0.5

    def speaker(t: float):
        return next((x for x in turns if x[0] <= t < x[1]), None)

    out: list[dict] = []
    for n, s in enumerate(spans):
        a, b = s["t0"], s["t1"]
        before = out[-1]["t1"] if out else 0.0
        after = spans[n + 1]["t0"] if n + 1 < len(spans) else float("inf")
        first, last = speaker(a), speaker(b)
        if first and first[2]:                # a hair early, never cutting into the voice before
            a = max(before, first[0] - 0.2) if first[0] < a else a
        elif first and first[1] < b and breaks_in(a, first[1]):
            a = first[1]
        if last and last[2]:
            b = max(b, min(after, last[1] + 0.2))
        elif last and last[0] > a and breaks_in(last[0], b):
            b = last[0]
        for t0, t1, reader in turns:
            t0, t1 = max(t0, a), min(t1, b)
            if reader or t1 - t0 < min_camera_s or not breaks_in(t0, t1):
                continue
            if t0 > a:
                out.append(dict(s, t0=a, t1=t0))
            a = t1
        if b > a:
            out.append(dict(s, t0=a, t1=b))
    return out


def build_plan(words: list[dict], book: Book, result: dict, duration: float,
               min_view_s: float = 2.0) -> dict:
    """Turn the alignment into what the editor needs: reading ranges and page views over time."""
    pos = result["pos"]
    starts = np.array([w["t0"] for w in words])
    segments: list[dict] = []
    views: list[dict] = []
    last_pos = None
    spans = reading_spans(words, result, duration)
    for n_span, span in enumerate(spans):
        start, end = span["t0"], span["t1"]
        w0, w1 = int(np.searchsorted(starts, start)), int(np.searchsorted(starts, end - 0.1)) - 1
        matched = [w for w in range(w0, w1 + 1) if pos[w] >= 0]
        if matched:
            track = [(words[w]["t0"], int(pos[w])) for w in matched]
        else:
            # Nothing matched here (heard, not read from the transcript): stay where the book is.
            later = next((int(pos[w]) for w in range(w1 + 1, len(words)) if pos[w] >= 0), None)
            where = last_pos if last_pos is not None else later
            if where is None:
                continue
            track = [(start, where)]
        last_pos = track[-1][1]
        seg_views: list[dict] = []
        page, stop = None, None
        for at_word, j in track:
            p, y = int(book.word_page[j]), float(book.word_y[j])
            s = book.pick_stop(p, y, stop if p == page else None)
            if p != page or s != stop:
                at = start if not seg_views else max(seg_views[-1]["t0"], at_word - 0.3)
                if seg_views and at - seg_views[-1]["t0"] < min_view_s:
                    seg_views[-1].update(page=p, stop=s)      # too brief to show: replace it
                else:
                    seg_views.append({"t0": at, "page": p, "stop": s})
                page, stop = p, s
        for n, v in enumerate(seg_views):
            v["t1"] = seg_views[n + 1]["t0"] if n + 1 < len(seg_views) else end
            v["printed"] = book.printed[v["page"]]
        views.extend(seg_views)
        segments.append({
            "t0": start, "t1": end, "kind": "read",
            "by": "text" if matched else "voice",
            "pages": sorted({v["printed"] for v in seg_views}),
            "first_words": " ".join(w["w"] for w in words[w0:w0 + 6]) if w1 >= w0 else "",
            "last_words": " ".join(w["w"] for w in words[max(w0, w1 - 5):w1 + 1]) if w1 >= w0 else "",
        })
    # Fill the rest with commentary.
    full: list[dict] = []
    cursor = 0.0
    def talk(a: float, b: float) -> dict:
        w0, w1 = int(np.searchsorted(starts, a)), int(np.searchsorted(starts, b - 0.1))
        said = [w["w"] for w in words[w0:w1]]
        return {"t0": a, "t1": b, "kind": "talk", "first_words": " ".join(said[:8]),
                "last_words": " ".join(said[-6:]) if len(said) > 8 else ""}

    for s in segments:
        if s["t0"] - cursor > 0.05:
            full.append(talk(cursor, s["t0"]))
        full.append(s)
        cursor = s["t1"]
    if duration - cursor > 0.05:
        full.append(talk(cursor, duration))
    return {"duration": duration, "segments": full, "views": views}


def apply_edits(plan: dict, edits: list[dict], words: list[dict]) -> None:
    """Apply the reviewer's corrections: time ranges forced to the camera or to the book.

    Each edit is {"t0", "t1", "to": "talk" | "read"}. A range forced to the book shows
    the page that was on screen just before it (or just after, at the very start).
    """
    plan["edits"] = edits
    if not edits:
        return
    views = plan["views"]
    for e in edits:
        a, b = e["t0"], e["t1"]
        near = [v for v in views if v["t1"] <= a + 0.01][-1:] or [v for v in views if v["t0"] >= b - 0.01][:1]
        kept: list[dict] = []
        for v in views:
            if v["t1"] <= a or v["t0"] >= b:
                kept.append(v)
                continue
            if v["t0"] < a:
                kept.append(dict(v, t1=a))
            if v["t1"] > b:
                kept.append(dict(v, t0=b))
        if e["to"] == "read" and near:
            kept.append({"t0": a, "t1": b, "page": near[0]["page"], "stop": near[0]["stop"],
                         "printed": near[0]["printed"], "manual": True})
        views = sorted(kept, key=lambda v: v["t0"])
    plan["views"] = views

    starts = np.array([w["t0"] for w in words])
    old_read = [s for s in plan["segments"] if s["kind"] == "read"]

    def said(a: float, b: float) -> tuple[str, str]:
        w0, w1 = int(np.searchsorted(starts, a)), int(np.searchsorted(starts, b - 0.1))
        text = [w["w"] for w in words[w0:w1]]
        return " ".join(text[:8]), " ".join(text[-6:]) if len(text) > 8 else ""

    def touched(a: float, b: float) -> bool:
        return any(e["t0"] < b and e["t1"] > a for e in edits)

    segments: list[dict] = []
    cursor = 0.0

    def close(a: float, b: float, kind: str, group: list[dict]) -> None:
        if b - a <= 0.05:
            return
        if kind == "talk":
            # A range the reviewer sent to the camera stays a row of its own, so it can be undone.
            for e in edits:
                if e["to"] == "talk" and a < e["t0"] + 0.01 and e["t1"] - 0.01 < b and (e["t0"] - a > 0.05 or b - e["t1"] > 0.05):
                    close(a, e["t0"], "talk", [])
                    close(e["t0"], e["t1"], "talk", [])
                    close(e["t1"], b, "talk", [])
                    return
        first, last = said(a, b)
        seg = {"t0": a, "t1": b, "kind": kind, "first_words": first, "last_words": last,
               "manual": touched(a, b)}
        if kind == "read":
            mid = (a + b) / 2
            was = next((s for s in old_read if s["t0"] <= mid < s["t1"]), None)
            seg["by"] = was["by"] if was else "manual"
            seg["pages"] = sorted({v["printed"] for v in group})
        segments.append(seg)

    group: list[dict] = []
    for v in views:
        if group and (v["t0"] - group[-1]["t1"] > 0.05 or v.get("manual") != group[-1].get("manual")):
            close(group[0]["t0"], group[-1]["t1"], "read", group)
            cursor, group = group[-1]["t1"], []
        if not group:
            close(cursor, v["t0"], "talk", [])
        group.append(v)
    if group:
        close(group[0]["t0"], group[-1]["t1"], "read", group)
        cursor = group[-1]["t1"]
    close(cursor, plan["duration"], "talk", [])
    plan["segments"] = segments


def fill_gaps(views: list[dict], cameras: list[dict], duration: float, keep_empty: list[dict] = (),
              min_alone_s: float = 2.0) -> list[dict]:
    """Page views that also cover the places where nothing else would be on screen.

    Wherever neither a camera clip nor a page is shown, the page shown last stays on
    screen until something else takes over; before the first reading, the first page
    read is shown. Ranges in `keep_empty` (those the reviewer sent to the camera) stay
    empty. A gap that touches a page lengthens that page's clip. A gap with cameras on
    both sides gets a clip of its own, but only when it lasts at least `min_alone_s`,
    so the page does not flash up between two camera clips.
    """
    if not views:
        return views
    out = [dict(v) for v in sorted(views, key=lambda v: v["t0"])]
    taken = sorted([(c["t0"], c["t1"]) for c in cameras] + [(v["t0"], v["t1"]) for v in out]
                   + [(e["t0"], e["t1"]) for e in keep_empty])
    gaps: list[tuple[float, float]] = []
    cursor = 0.0
    for a, b in taken:
        if a - cursor > 0.01:
            gaps.append((cursor, a))
        cursor = max(cursor, b)
    if duration - cursor > 0.01:
        gaps.append((cursor, duration))

    added: list[dict] = []
    for a, b in gaps:
        before = [v for v in out if v["t1"] <= a + 0.01]
        if before:
            last = max(before, key=lambda v: v["t1"])
            if abs(last["t1"] - a) <= 0.01:
                last["t1"] = b                               # the page simply stays longer
                continue
            if b - a < min_alone_s:
                # Too short for the old page: the next page, if it follows, comes in early.
                nxt = next((v for v in out if abs(v["t0"] - b) <= 0.01), None)
                if nxt is not None:
                    nxt["t0"] = a
                continue
            added.append(dict(last, t0=a, t1=b, fill=True))
        else:
            first = out[0]                                   # before the first reading
            if abs(first["t0"] - b) <= 0.01:
                first["t0"] = a
            elif b - a >= min_alone_s:
                added.append(dict(first, t0=a, t1=b, fill=True))
    return sorted(out + added, key=lambda v: v["t0"])
