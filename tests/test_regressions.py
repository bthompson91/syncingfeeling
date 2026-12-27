import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import syncingfeeling as sf

# visible_dur / trims
c = sf.Clip(path="/tmp/x.mp4", name="x.mp4", duration=100, trim_in=10, trim_out=60)
assert sf.visible_dur(c) == 50
c.trim_out = 0
assert sf.visible_dur(c) == 90

# drop-frame labels: 29.97 DF, 23.976 NDF, 59.94 DF
assert sf._tc_label(3600, 30000/1001).startswith("01:00:00;")
assert ";" not in sf._tc_label(3600, 24000/1001)
assert ";" in sf._tc_label(3600, 60000/1001)
assert sf._tc_label(0, 25) == "00:00:00:00"

# series FFT best + margin
import numpy as np
rng = np.random.default_rng(1)
a = rng.standard_normal((2, 1000)).astype(np.float32)
b = np.zeros((2, 1000), dtype=np.float32); b[:, 200:] = a[:, :-200]
hit = sf._series_best(a, b, 10.0)
assert hit and abs(hit[1] + 20.0) < 0.2, hit

# shaping cannot empty / over-trim
clips = [sf.Clip(path="/tmp/a.mp4", name="a.mp4", duration=4, label="uncertain"),
         sf.Clip(path="/tmp/b.mp4", name="b.mp4", duration=4, label="uncertain")]
out = sf.shape_timeline(clips, delete_short=10, trim_heads_tails=5)
assert len(out) == 2 and all(sf.visible_dur(x) > 0 for x in out)

# EDL per row + source comment
with tempfile.TemporaryDirectory() as td:
    cs = []
    for row, off in (("Cam1", 0), ("Cam2", 5)):
        x = sf.Clip(path=f"/tmp/{row}.mp4", name=f"{row}.mp4", duration=60,
                    has_video=True, offset=off, trim_in=2, trim_out=32)
        x.row = x.group = row; cs.append(x)
    sf.export_edl(cs, Path(td) / "x.edl", fps=25)
    files = sorted(p.name for p in Path(td).glob("*.edl"))
    assert len(files) == 2, files
    assert "SOURCE FILE" in (Path(td) / files[0]).read_text()

# hashed dest differs by path/settings
d1 = sf.hashed_dest("/tmp", sf.Clip(path="/a/C0001.mp4", name="C0001.mp4"), ".mov", "x")
d2 = sf.hashed_dest("/tmp", sf.Clip(path="/b/C0001.mp4", name="C0001.mp4"), ".mov", "x")
assert d1 != d2
print("PASS")
