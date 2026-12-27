#!/usr/bin/env python3
"""Synthetic end-to-end test: known offsets, wrong camera clock, silent clip."""
import subprocess, sys, wave
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
import syncingfeeling

ROOT = Path("/tmp/syncingfeeling-test")
SR = 48000


def master_audio(seconds=95):
    rng = np.random.default_rng(7)
    t = np.arange(seconds * SR) / SR
    sig = np.zeros_like(t)
    # speech-like bursts: filtered noise + wandering tone, random gaps
    pos = 0.5
    while pos < seconds - 2:
        dur = rng.uniform(0.3, 1.8)
        i0, i1 = int(pos * SR), int((pos + dur) * SR)
        seg_t = t[i0:i1]
        f0 = rng.uniform(90, 220)
        tone = np.sin(2 * np.pi * (f0 + 40 * np.sin(2 * np.pi * 3 * seg_t)) * seg_t)
        noise = np.convolve(rng.normal(0, 1, i1 - i0), np.ones(40) / 40, "same")
        env = np.sin(np.pi * np.arange(i1 - i0) / (i1 - i0)) ** 2
        sig[i0:i1] += (0.5 * tone + 1.2 * noise) * env
        pos += dur + rng.uniform(0.15, 1.2)
    return np.clip(sig, -1, 1)


def write_wav(path, sig, channels=1):
    pcm = (sig * 30000).astype(np.int16)
    if channels == 2:
        pcm = np.repeat(pcm[:, None], 2, axis=1).ravel()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def make_clip(path, wav, created, audio_filter="anull", video=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    if video:
        dur = subprocess.run(["ffprobe", "-v", "quiet", "-show_entries",
                              "format=duration", "-of", "csv=p=0", str(wav)],
                             capture_output=True, text=True).stdout.strip()
        cmd = ["ffmpeg", "-y", "-v", "quiet", "-f", "lavfi",
               "-i", f"testsrc2=size=320x180:rate=25:duration={dur}",
               "-i", str(wav), "-af", audio_filter,
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
               "-metadata", f"creation_time={created}", "-shortest", str(path)]
    else:
        cmd = ["ffmpeg", "-y", "-v", "quiet", "-i", str(wav),
               "-metadata", f"creation_time={created}", str(path)]
    subprocess.run(cmd, check=True)


def main():
    subprocess.run(["rm", "-rf", str(ROOT)])
    master = master_audio()
    seg = lambda a, b: master[int(a * SR):int(b * SR)]
    tmp = Path("/tmp/syncingfeeling-test-tmp"); tmp.mkdir(parents=True, exist_ok=True)
    # Recorder: master 5..90 (reference, longest). CamA: 10..70. CamB: 22.7..82.7
    write_wav(tmp / "rec.wav", seg(5, 90), channels=2)
    write_wav(tmp / "a.wav", seg(10, 70))
    rng = np.random.default_rng(3)
    write_wav(tmp / "b.wav", seg(22.7, 82.7) * 0.25 + rng.normal(0, 0.01, 60 * SR))
    write_wav(tmp / "c.wav", np.zeros(30 * SR))          # silent scratch audio
    make_clip(ROOT / "Recorder" / "rec.wav", tmp / "rec.wav",
              "2026-12-25T10:00:05Z", video=False)
    make_clip(ROOT / "CamA" / "a.mp4", tmp / "a.wav", "2026-12-25T10:00:10Z")
    # CamB clock is an hour fast - audio must override the file-time prior
    make_clip(ROOT / "CamB" / "b.mp4", tmp / "b.wav", "2026-12-25T11:00:22Z",
              audio_filter="highpass=f=400,lowpass=f=3000")
    make_clip(ROOT / "CamC" / "c.mp4", tmp / "c.wav", "2026-12-25T10:00:30Z")

    clips, xml = syncingfeeling.run(ROOT, ROOT / "out", fps=25, faces=False)
    by = {c.name: c for c in clips}
    expect = {"rec.wav": 0.0, "a.mp4": 5.0, "b.mp4": 17.7, "c.mp4": 25.0}
    ok = True
    for name, want in expect.items():
        got = by[name].offset
        err = abs(got - want)
        print(f"{name}: offset {got:.3f}s want {want:.3f}s err {err*1000:.0f}ms "
              f"method={by[name].method} conf={by[name].confidence:.2f}")
        tol = 0.04 if name != "c.mp4" else 0.5     # silent clip: file time only
        if err > tol:
            ok = False
    assert by["b.mp4"].method == "audio", "wrong-clock camera must sync by audio"
    assert by["c.mp4"].method == "filetime", "silent clip must fall back to file time"

    import xml.etree.ElementTree as ET
    root = ET.parse(xml).getroot()
    vtracks = root.findall("./sequence/media/video/track")
    atracks = root.findall("./sequence/media/audio/track")
    print(f"XML: {len(vtracks)} video tracks, {len(atracks)} audio tracks, "
          f"{len(root.findall('./sequence/marker'))} markers")
    assert len(vtracks) == 3 and len(atracks) == 4
    starts = {}
    for ci in root.findall("./sequence/media/video/track/clipitem"):
        starts[ci.findtext("name")] = int(ci.findtext("start"))
    print("video clip starts (frames @25):", starts)
    assert abs(starts["b.mp4"] - round(17.7 * 25)) <= 1
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
