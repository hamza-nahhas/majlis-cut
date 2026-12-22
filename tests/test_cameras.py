"""Check of the two camera tracks and of what the timeline file says about them.

    python tests/test_cameras.py
"""
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from majlis_cut.export import Timeline  # noqa: E402
from majlis_cut.sync import Placement, camera_tracks  # noqa: E402


def cam(name, offset, length, ok=True):
    return Placement(f"{name}.mp4", offset, length, 25.0, 0.5, 0.0, ok)


def rows(clips, track, fps=25.0):
    return [(round(c["t0"] * fps), round(c["t1"] * fps), c["enabled"]) for c in clips if c["track"] == track]


# The first camera is missing between its two clips: the second is whole, and on only there.
one = [cam("a1", 0, 101), cam("a2", 200, 101)]
two = [cam("b1", 10.013, 250)]
clips = camera_tracks(one, two, 400, 25.0)
assert rows(clips, 1) == [(12, 2512, True), (5012, 7512, True)], rows(clips, 1)
assert rows(clips, 2) == [(262, 2512, False), (2512, 5012, True), (5012, 6488, False)], rows(clips, 2)

# One camera only, whichever it is, is always on.
assert all(c["enabled"] and c["track"] == 1 for c in camera_tracks(one, [], 400, 25.0))
assert rows(camera_tracks([], two, 400, 25.0), 2) == [(262, 6488, True)]
# A clip that was not synced is not placed, and nothing runs past the recording.
assert camera_tracks([cam("x", 0, 100, ok=False)], [], 400, 25.0) == []
assert rows(camera_tracks([cam("a", 0, 100)], [], 50, 25.0), 1) == [(12, 1250, True)]

# In the file: the pieces of a clip follow each other in the timeline and in the source,
# at whole and at broadcast frame rates, wherever the clip happens to start.
for fps in (25.0, 24000 / 1001, 30000 / 1001, 50.0):
    for k in range(40):
        clips = camera_tracks(one, [cam("b1", 10 + k * 0.0137, 250)], 400, fps)
        tl = Timeline("t", fps)
        for c in clips:
            tl.add_video(c["track"], Path(c["path"]), c["t0"], c["t1"], src_in=c["in"],
                         src_duration=c["duration"], enabled=c["enabled"])
        tl.add_video(3, Path("page.png"), 0, 5, still=True)
        with tempfile.TemporaryDirectory() as d:
            root = ET.parse(tl.write_fcp7_xml(Path(d) / "t.xml")).getroot()
        tracks = root.findall("sequence/media/video/track")
        assert len(tracks) == 3
        second = [{t: int(c.findtext(t)) for t in ("start", "end", "in", "out", "duration")}
                  | {"on": c.findtext("enabled")} for c in tracks[1].findall("clipitem")]
        assert [c["on"] for c in second] == ["FALSE", "TRUE", "FALSE"]
        for p, q in zip(second, second[1:]):
            assert p["end"] == q["start"] and p["out"] == q["in"], (fps, k, p, q)
        assert all(0 <= c["in"] < c["out"] <= c["duration"] for c in second)
        assert [c.findtext("name") for c in tracks[2].findall("clipitem")] == ["page.png"]
print("cameras: all checks passed")
