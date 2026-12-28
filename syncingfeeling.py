#!/usr/bin/env python3
"""SyncingFeeling - PluralEyes-style multicam sync for DaVinci Resolve.

Signals, in order of trust:
  1. Audio fingerprint cross-correlation (log-mel onset features, MFCC-like).
     Robust to different mics, EQ, gain and room echo.
  2. File time prior (creation_time tag, filename datetime, then mtime).
     Only breaks ties - e.g. periodic music where audio alone has several
     equally good peaks. A wrong camera clock cannot override strong audio.
  3. Duration / overlap: a candidate must actually overlap, longer is better.
  4. Face assist (optional, OpenCV): face count/area series correlation.
     Only consulted when audio is ambiguous, or to rescue a silent clip.
     Faces cannot sync two angles frame-accurately on their own; head
     movement correlates at roughly half-second resolution, so it is a
     tie-breaker, never the primary signal.

Clips are aligned as a graph (maximum-confidence spanning tree), not just
pairwise against one reference, so a clip that only overlaps its neighbour
still lands correctly. Cycle residuals and clock drift are measured and
reported. Output is FCP7 XML (xmeml v5), which Resolve and Premiere import
as a timeline with one track per camera/recorder group, plus JSON + CSV
reports. Low-confidence clips get timeline markers instead of failing quietly.
"""
import argparse, csv, hashlib, json, math, os, re, shutil, subprocess, sys, threading, time, uuid

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote, unquote

# bundled ffmpeg/ffprobe in ./bin win over a missing system install
_bin = Path(__file__).resolve().parent / "bin"
HWACCEL = ["-hwaccel", "videotoolbox"] if sys.platform == "darwin" else []
for _extra in (str(_bin), "/opt/homebrew/bin", "/usr/local/bin"):
    if Path(_extra).exists():
        os.environ["PATH"] = _extra + os.pathsep + os.environ.get("PATH", "")

import numpy as np

MEDIA_EXTS = {".mp4", ".mov", ".m4v", ".mts", ".m2ts", ".ts", ".m2t",
              ".tod", ".mod", ".mxf", ".avi", ".mkv",
              ".wav", ".wave", ".mp3", ".m4a", ".aac", ".flac", ".aif", ".aiff"}
AUDIO_ONLY_EXTS = {".wav", ".wave", ".mp3", ".m4a", ".aac", ".flac", ".aif", ".aiff"}
SR = 8000            # audio analysis sample rate
HOP = 80             # 10 ms feature hop -> 100 fps features
FEAT_FPS = SR / HOP
BANDS = 16


def log(msg):
    print(msg, flush=True)


def visible_dur(c):
    """Seconds of c actually shown: duration minus trims, never negative."""
    end = c.trim_out if c.trim_out and c.trim_out > c.trim_in else c.duration
    return max(0.0, min(end, c.duration) - max(0.0, c.trim_in))


def xml_clean(text):
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]", "", str(text))


def run_ffmpeg(cmd, timeout=3600):
    """subprocess.run wrapper: timeout, stderr tail on failure."""
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        log(f"ffmpeg timed out: {' '.join(map(str, cmd[:6]))}...")
        return None
    if r.returncode != 0:
        tail = r.stderr.decode("utf-8", "replace").strip().splitlines()[-3:]
        log("ffmpeg failed: " + " | ".join(tail))
    return r


def hashed_dest(out_dir, c, suffix, settings=""):
    """Collision/stale-proof output path for derived media."""
    try:
        st = os.stat(c.path)
        sig = f"{c.path}|{st.st_mtime}|{st.st_size}|{settings}"
    except OSError:
        sig = f"{c.path}|{settings}"
    h = hashlib.sha1(sig.encode()).hexdigest()[:10]
    return Path(out_dir) / f"{Path(c.name).stem}-{h}{suffix}"


def atomic_ffmpeg(cmd, dest, timeout=3600):
    """Run ffmpeg writing to temp beside dest, rename on success+nonempty."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_name(dest.stem + f".tmp{uuid.uuid4().hex[:8]}" + dest.suffix)
    cmd = [str(tmp) if x == "{OUT}" else x for x in cmd]
    r = run_ffmpeg(cmd, timeout=timeout)
    if r is not None and r.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
        os.replace(tmp, dest)
        return dest
    tmp.unlink(missing_ok=True)
    return None


# ---------------------------------------------------------------- probing
@dataclass
class Clip:
    path: str
    name: str
    group: str = ""
    row: str = ""            # timeline row / multicam angle
    camera: str = ""         # make/model/serial from metadata, if present
    codec: str = ""
    acodec: str = ""
    pix_fmt: str = ""
    vfr: bool = False
    interlaced: bool = False
    original_path: str = ""
    duration: float = 0.0
    has_video: bool = False
    has_audio: bool = False
    width: int = 0
    height: int = 0
    fps: float = 0.0
    channels: int = 0
    samplerate: int = 0
    created: float = 0.0          # epoch seconds, best estimate of record start
    created_source: str = ""      # tag | filename | mtime | none
    timecode: str = ""
    offset: float = 0.0           # timeline position of clip start, seconds
    method: str = "unplaced"      # reference | audio | face | filetime | appended
    confidence: float = 0.0
    margin: float = 0.0
    drift_ppm: float = 0.0
    notes: list = field(default_factory=list)
    _feat: object = field(default=None, repr=False)
    _face: object = field(default=None, repr=False)
    _words: object = field(default=None, repr=False)
    _visual: object = field(default=None, repr=False)
    _mouth: object = field(default=None, repr=False)
    tc_seconds: float = -1.0
    locked: bool = False          # timeline import: fixed reference, never moves
    trim_in: float = 0.0          # preserved edit trim (seconds into file)
    trim_out: float = 0.0         # 0 = to end
    take: int = 0
    label: str = ""               # synced | uncertain | unsynced
    disabled: bool = False
    proxy_path: str = ""
    spanned: list = field(default_factory=list)  # joined chapter files
    tags: dict = field(default_factory=dict)
    wave_source: str = "all"      # all | first-stream | first-channel
    order_key: float = 0.0
    _peaks: object = field(default=None, repr=False)
    _rms: float = field(default=0.0, repr=False)
    start_time: float = 0.0   # container stream start offset

    def __post_init__(self):
        self._lock = threading.Lock()

    def public(self):
        d = asdict(self)
        for k in list(d):
            if k.startswith("_"):
                del d[k]
        d.pop("_lock", None)
        return d


def _parse_time(s):
    if not s:
        return 0.0
    s = s.strip()
    for fmt in ("%Y-%m-%dT%H:%M:%S.%fZ", "%Y-%m-%dT%H:%M:%SZ",
                "%Y-%m-%d %H:%M:%S", "%Y:%m:%d %H:%M:%S"):
        try:
            return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc).timestamp()
        except ValueError:
            pass
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0.0


def _filename_time(name):
    m = re.search(r"(20\d{2})[-_]?(\d{2})[-_]?(\d{2})[ _T-]?(\d{2})[:._-]?(\d{2})[:._-]?(\d{2})", name)
    if not m:
        return 0.0
    try:
        dt = datetime(*[int(x) for x in m.groups()])
        return dt.astimezone().timestamp()  # camera clock is local
    except ValueError:
        return 0.0


def probe(path):
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json",
             "-show_format", "-show_streams", str(path)],
            capture_output=True, text=True, timeout=60)
    except (subprocess.TimeoutExpired, OSError):
        return None
    if out.returncode != 0:
        return None
    try:
        info = json.loads(out.stdout or "{}")
    except ValueError:
        return None
    fmt = info.get("format", {})
    tags = {k.lower(): v for k, v in fmt.get("tags", {}).items()}
    c = Clip(path=str(path), name=Path(path).name)
    try:
        c.duration = float(fmt.get("duration") or 0)
    except ValueError:
        c.duration = 0.0
    if not math.isfinite(c.duration):
        c.duration = 0.0
    seen_v = seen_a = False
    for st in info.get("streams", []):
        stags = {k.lower(): v for k, v in st.get("tags", {}).items()}
        tags = {**stags, **tags}
        if st.get("codec_type") == "video" and st.get("width"):
            # skip attached pics (album art in mp3/m4a)
            if st.get("disposition", {}).get("attached_pic") or seen_v:
                continue
            seen_v = True
            c.has_video = True
            try:
                c.start_time = float(st.get("start_time") or 0)
            except ValueError:
                c.start_time = 0.0
            if not math.isfinite(c.start_time):
                c.start_time = 0.0
            c.codec = st.get("codec_name", "")
            c.pix_fmt = st.get("pix_fmt", "")
            c.interlaced = st.get("field_order", "progressive") not in ("progressive", "unknown")
            c.width, c.height = int(st["width"]), int(st["height"])
            def _rate(r):
                try:
                    n, d = (r or "0/1").split("/")
                    return float(n) / float(d) if float(d) else 0.0
                except ValueError:
                    return 0.0
            c.fps = _rate(st.get("avg_frame_rate"))
            r_fps = _rate(st.get("r_frame_rate"))
            if c.fps and r_fps and abs(c.fps - r_fps) / r_fps > 0.02:
                c.vfr = True
            if not c.duration:
                try:
                    c.duration = float(st.get("duration") or 0)
                except ValueError:
                    pass
        elif st.get("codec_type") == "audio" and not seen_a:
            seen_a = True
            c.has_audio = True
            c.acodec = st.get("codec_name", "")
            try:
                c.channels = int(st.get("channels") or 0)
                c.samplerate = int(st.get("sample_rate") or 0)
            except ValueError:
                pass
            if not c.duration:
                try:
                    c.duration = float(st.get("duration") or 0)
                except ValueError:
                    pass
    c.tags = {k: str(v)[:200] for k, v in tags.items()}
    c.timecode = tags.get("timecode", "") or tags.get("ixml_timecode", "")
    c.camera = (tags.get("camera_angle") or tags.get("camera_name")
                or tags.get("camera_id") or tags.get("com.apple.quicktime.camera")
                or " ".join(str(tags.get(k, "")) for k in
                        ("com.apple.quicktime.make", "make",
                         "com.apple.quicktime.model", "model",
                         "com.apple.quicktime.software")).strip())
    m = re.match(r"(\d+):(\d+):(\d+)[:;](\d+)", c.timecode or "")
    if m:
        hh, mm, ss, ff = (int(x) for x in m.groups())
        c.tc_seconds = hh * 3600 + mm * 60 + ss + ff / max(c.fps or 25, 1)
    gps_time = _parse_time(tags.get("com.apple.quicktime.creationdate", "")
                           or tags.get("gps_timestamp", "")
                           or tags.get("datetimeoriginal", ""))
    created = _parse_time(tags.get("creation_time", ""))
    if gps_time and ("gps_timestamp" in tags or "com.apple.quicktime.creationdate" in tags):
        sub = tags.get("subsectimeoriginal", "0")
        try:
            gps_time += float("0." + str(sub).strip())
        except ValueError:
            pass
        c.created, c.created_source = gps_time, "gps"
    elif created:
        c.created, c.created_source = created, "tag"
    elif _filename_time(c.name):
        c.created, c.created_source = _filename_time(c.name), "filename"
    else:
        # mtime is roughly record END for camera files; copied files lie.
        c.created = os.path.getmtime(path) - c.duration
        c.created_source = "mtime"
    if abs(c.start_time) > 0.001:
        c.notes.append(f"container start_time {c.start_time:.3f}s")
        c.created -= c.start_time
    if Path(path).suffix.lower() in AUDIO_ONLY_EXTS:
        c.has_video = False
    if not math.isfinite(c.duration) or not math.isfinite(c.fps):
        return None
    if c.fps < 0 or c.fps > 1000:
        c.fps = 0.0
    return c if c.duration > 0.2 else None


def parse_clock_offset(spec):
    """'Cam2=+1h' / 'Cam2=-3600' / 'Cam2=30m' -> (group, seconds)."""
    if "=" not in str(spec):
        return None
    group, val = str(spec).rsplit("=", 1)
    val = val.strip().lower()
    mult = 1.0
    if val.endswith("h"):
        mult, val = 3600.0, val[:-1]
    elif val.endswith("m"):
        mult, val = 60.0, val[:-1]
    elif val.endswith("s"):
        val = val[:-1]
    try:
        return group.strip(), float(val) * mult
    except ValueError:
        return None


def apply_clock_offsets(clips, specs, progress=None):
    """Shift a camera group's clock, e.g. one camera still on DST: Cam2=+1h
    means its timestamps read 1h ahead, so subtract 1h. Sign: value is how
    far ahead the camera clock is."""
    for spec in specs or ():
        parsed = parse_clock_offset(spec) if isinstance(spec, str) else spec
        if not parsed:
            continue
        group, ahead = parsed
        hit = [c for c in clips
               if c.group == group or c.group.endswith("/" + group)
               or group.lower() in c.group.lower()]
        for c in hit:
            c.created -= ahead
            c.order_key = c.created
            c.notes.append(f"clock offset {ahead:+.0f}s applied to {group}")
        if progress:
            progress(f"Clock offset {group}: {ahead:+.0f}s on {len(hit)} clips")


def apply_time_source(clips, mode="auto"):
    """REC START/STOP semantics, timecode-primary, iXML. Mutates created."""
    if mode in ("auto", "start"):
        return
    for c in clips:
        if mode == "stop":
            c.created -= c.duration
            c.created_source += "+stop"
        elif mode in ("timecode", "ixml") and c.tc_seconds >= 0:
            c.created = c.tc_seconds
            c.created_source = mode


def detect_spanned(clips):
    """GoPro chapters GX01xxxx/GX02xxxx... and _001 parts. Returns groups."""
    groups = {}
    for c in clips:
        m = re.match(r"G[HXP](\d{2})(\d{4})", Path(c.name).stem, re.I)
        if m:
            groups.setdefault(("gopro", m.group(2), c.group), []).append(
                (int(m.group(1)), c))
            continue
        m = re.match(r"(.+?)[_-](\d{3})$", Path(c.name).stem)
        if m and int(m.group(2)) > 0:
            groups.setdefault(("part", m.group(1), c.group), []).append(
                (int(m.group(2)), c))
    return {k: [c for _, c in sorted(v, key=lambda t: (t[0], t[1].path))] for k, v in groups.items() if len(v) > 1}


def scan(root, group_mode="auto", omit_exts=(), prefer_proxies=False,
         time_source="auto"):
    root = Path(root).expanduser()
    omit = {e.lower() if e.startswith(".") else "." + e.lower() for e in omit_exts}
    # SELECTS/OTHERS are real footage (Video Selects sort), keep them.
    # Proxies and hidden/tool folders are duplicates, skip those.
    skip_dirs = {"proxies", "proxy", ".videoselects",
                 "syncingfeeling-output", "transcoded",
                 "baked", "joined", "drift-corrected"}
    files = [p for p in sorted(root.rglob("*"))
             if p.is_file() and p.suffix.lower() in MEDIA_EXTS - omit
             and not p.name.startswith(".")
             and not any(part.lower() in skip_dirs
                         or part.startswith(".")
                         for part in p.relative_to(root).parts[:-1])]
    from concurrent.futures import ThreadPoolExecutor as _TPE
    def _safe(p):
        try:
            return probe(p)
        except Exception:
            return None
    with _TPE(max_workers=8) as pool:
        clips = [c for c in pool.map(_safe, files) if c]
    if not clips:
        return clips
    subdirs = {Path(c.path).parent for c in clips}
    use_folder = group_mode == "folder" or (group_mode == "auto" and len(subdirs) > 1)
    if use_folder:
        for c in clips:
            parts = Path(c.path).parent.relative_to(root).parts
            if "BDMV" in parts:      # AVCHD card structure
                parts = parts[:parts.index("BDMV")]
            # Video Selects sort: SELECTS/OTHERS/REJECTS belong to the
            # camera folder above them, one group/row per camera.
            if parts and parts[-1].lower() in ("selects", "others", "rejects"):
                parts = parts[:-1]
            c.group = "/".join(parts) if parts else ("Recorder" if not c.has_video else root.name)
    elif group_mode == "each":
        for c in clips:
            c.group = "Audio" if not c.has_video else Path(c.name).stem
    else:
        # identify cameras: device metadata, filename pattern, format.
        # Identical cameras sharing a signature split into rows later by
        # time overlap (assign_rows), since one camera cannot overlap itself.
        sig_names, cam_n = {}, 0
        for c in sorted(clips, key=lambda c: (c.created, _natural_key(c.name))):
            sig = camera_signature(c)
            if sig not in sig_names:
                if c.has_video:
                    cam_n += 1
                    label = c.camera or f"Cam{cam_n}"
                    if label in sig_names.values():
                        label = f"{label} ({cam_n})"
                    sig_names[sig] = label
                else:
                    sig_names[sig] = "Recorder"
            c.group = sig_names[sig]
    for c in clips:
        c.row = c.group
        c.order_key = c.created
        if prefer_proxies:
            for cand in (Path(c.path).parent / "Proxy" / c.name,
                         Path(c.path).parent / "Proxies" / c.name,
                         Path(c.path).with_name(Path(c.name).stem + "_proxy" +
                                                Path(c.name).suffix)):
                if cand.exists():
                    c.proxy_path = str(cand)
                    break
    apply_time_source(clips, time_source)
    return clips


def scan_many(folders, group_mode="auto", omit_exts=(),
              prefer_proxies=False, time_source="auto"):
    """Combine several folders into one shoot.

    Each folder you point at becomes a group named after that folder
    (CamA folder, Recorder folder, ...), subfolders inside it append.
    Duplicate paths are ingested once.
    """
    clips, seen = [], set()
    for folder in folders:
        root = Path(folder).expanduser()
        # auto: subfolders group, flat folders identify cameras, so a
        # mixed wedding folder still splits into camera lanes
        found = scan(root, group_mode, omit_exts=omit_exts,
                     prefer_proxies=prefer_proxies, time_source=time_source)
        groups = {c.group for c in found}
        flat = all(Path(c.path).parent == root for c in found)
        for c in found:
            if c.path in seen:
                continue
            seen.add(c.path)
            if len(groups) == 1 or flat:
                # a flat folder you pointed at is one camera, even if
                # a transcoded .mov has a different signature
                c.group = root.name
            elif not c.group.startswith(root.name + "/"):
                c.group = f"{root.name}/{c.group}"
            c.row = c.group
            clips.append(c)
    return clips


# ---------------------------------------------------------------- audio
def _mel_filterbank(nfft=256, sr=SR, bands=BANDS, lo=100.0, hi=3800.0):
    def hz2mel(h): return 2595 * math.log10(1 + h / 700)
    def mel2hz(m): return 700 * (10 ** (m / 2595) - 1)
    pts = [mel2hz(hz2mel(lo) + i * (hz2mel(hi) - hz2mel(lo)) / (bands + 1))
           for i in range(bands + 2)]
    bins = [int(math.floor((nfft + 1) * p / sr)) for p in pts]
    fb = np.zeros((bands, nfft // 2 + 1), dtype=np.float32)
    for i in range(bands):
        a, b, cc = bins[i], bins[i + 1], bins[i + 2]
        for j in range(a, b):
            if b > a: fb[i, j] = (j - a) / (b - a)
        for j in range(b, cc):
            if cc > b: fb[i, j] = (cc - j) / (cc - b)
    return fb


_FB = _mel_filterbank()
_WIN = np.hanning(200).astype(np.float32)


CACHE_DIR = None   # set by run(): analysis cache for fast re-sync


def _cache_file(clip, kind):
    if not CACHE_DIR:
        return None
    try:
        src = clip.proxy_path or clip.path
        st = os.stat(src)
        key = hashlib.sha1(f"v2|{src}|{st.st_mtime}|{st.st_size}|"
                           f"{clip.wave_source}|{kind}".encode()).hexdigest()
    except OSError:
        return None
    Path(CACHE_DIR).mkdir(parents=True, exist_ok=True)
    return Path(CACHE_DIR) / f"{key}.npz"


def audio_features(clip):
    """Log-mel onset features, shape (BANDS, frames@100fps), band-normalised.

    Wave source: all (mixed), first-stream, first-channel (antiphase fix).
    Cached on disk when CACHE_DIR set, so re-sync after a tweak is fast.
    """
    if clip._feat is not None:
        return clip._feat
    with clip._lock:
        return _audio_features_locked(clip)


def _audio_features_locked(clip):
    if clip._feat is not None:
        return clip._feat
    if not clip.has_audio:
        clip._feat = np.zeros((BANDS, 0), dtype=np.float32)
        return clip._feat
    cache = _cache_file(clip, "feat")
    if cache and cache.exists():
        try:
            with np.load(cache) as z:
                feat = np.nan_to_num(z["feat"])
                rms = float(z["rms"])
            if feat.ndim == 2 and feat.shape[0] == BANDS:
                clip._feat, clip._rms = feat, rms
                return clip._feat
        except Exception:
            pass
    src = clip.proxy_path or clip.path
    cmd = ["ffmpeg", "-v", "quiet", "-i", src, "-vn"]
    if clip.wave_source == "first-stream":
        cmd += ["-map", "0:a:0", "-ac", "1"]
    elif clip.wave_source == "first-channel":
        cmd += ["-map", "0:a:0", "-af", "pan=mono|c0=c0"]
    elif clip.wave_source == "auto":
        ch = best_channel(clip)
        cmd += ["-map", "0:a:0", "-af", f"pan=mono|c0=c{ch}"]
    elif clip.wave_source.startswith("channel:"):
        ch = int(clip.wave_source.split(":", 1)[1])
        cmd += ["-map", "0:a:0", "-af", f"pan=mono|c0=c{ch}"]
    else:                                   # all / mix
        cmd += ["-ac", "1"]
    cmd += ["-ar", str(SR), "-f", "s16le", "-"]
    chunks, sumsq, total = [], 0.0, 0
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        while True:
            buf = proc.stdout.read(1 << 20)
            if not buf:
                break
            a = np.frombuffer(buf[:len(buf) // 2 * 2], dtype=np.int16)
            chunks.append(a)
            sumsq += float(np.sum(a.astype(np.float64) ** 2))
            total += len(a)
        proc.wait(timeout=3600)
    except Exception:
        proc.kill()
    raw = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int16)
    del chunks
    clip._rms = float(math.sqrt(sumsq / total)) if total else 0.0
    if len(raw) < SR // 2 or clip._rms < 8:      # silence / no usable scratch audio
        clip._feat = np.zeros((BANDS, 0), dtype=np.float32)
        if cache:
            try:
                tmp = cache.with_suffix(f".tmp{uuid.uuid4().hex[:8]}.npz")
                np.savez_compressed(tmp, feat=clip._feat, rms=clip._rms)
                os.replace(tmp, cache)
            except Exception:
                pass
        return clip._feat
    n_frames = 1 + (len(raw) - 200) // HOP
    feat = np.empty((BANDS, n_frames), dtype=np.float32)
    chunk = 20000
    for s in range(0, n_frames, chunk):
        e = min(n_frames, s + chunk)
        idx = s * HOP + np.arange(e - s)[:, None] * HOP + np.arange(200)[None, :]
        frames = raw[idx].astype(np.float32) / 32768.0 * _WIN
        power = (np.abs(np.fft.rfft(frames, n=256, axis=1)) ** 2).astype(np.float32)
        feat[:, s:e] = np.log(power @ _FB.T + 1e-6).T
    # onset emphasis: delta over ~30 ms, clip extremes (door slams, claps)
    delta = np.zeros_like(feat)
    delta[:, 3:] = feat[:, 3:] - feat[:, :-3]
    delta = np.clip(delta, -2.0, 2.0)
    mu, sd = delta.mean(axis=1, keepdims=True), np.maximum(delta.std(axis=1, keepdims=True), 0.05)
    clip._feat = np.nan_to_num((delta - mu) / sd).astype(np.float32)
    if cache:
        try:
            tmp = cache.with_suffix(f".tmp{uuid.uuid4().hex[:8]}.npz")
            np.savez_compressed(tmp, feat=clip._feat, rms=clip._rms)
            os.replace(tmp, cache)
        except Exception:
            pass
    return clip._feat


def _xcorr(a, b):
    """R[k] = sum_t a[t+k]*b[t] for k in [-(len(b)-1), len(a)-1]. Returns (R, k0)."""
    la, lb = a.shape[1], b.shape[1]
    n = 1 << int(math.ceil(math.log2(la + lb)))
    A = np.fft.rfft(a, n, axis=1)
    B = np.fft.rfft(b, n, axis=1)
    full = np.fft.irfft(np.sum(np.conj(B) * A, axis=0), n)
    R = np.zeros(la + lb - 1, dtype=np.float64)
    R[lb - 1:] += full[:la]
    if lb > 1:
        R[:lb - 1] += full[n - (lb - 1):]
    return R, -(lb - 1)   # R[i] corresponds to lag k = i + k0 (frames)


def _peaks(R, k0, la, lb, min_overlap, top=8, suppress_s=1.0, fps=FEAT_FPS):
    """Candidate lags with normalised score. Lag k frames = b starts k after a."""
    idx = np.arange(len(R))
    k = idx + k0
    overlap = np.minimum(la, k + lb) - np.maximum(0, k)
    valid = overlap >= min_overlap
    if not valid.any():
        return []
    score = np.where(valid, np.nan_to_num(R, nan=-np.inf) / (np.maximum(overlap, 1) * BANDS), -np.inf)
    out, work = [], score.copy()
    for _ in range(top):
        i = int(np.argmax(work))
        if not np.isfinite(work[i]):
            break
        # parabolic refine for sub-10ms accuracy
        frac = 0.0
        if 0 < i < len(work) - 1:
            y0, y1, y2 = score[i - 1], score[i], score[i + 1]
            den = y0 - 2 * y1 + y2
            if den != 0:
                frac = float(np.clip(0.5 * (y0 - y2) / den, -1, 1))
            if not math.isfinite(frac):
                frac = 0.0
        out.append({"lag_s": (k[i] + frac) / fps,
                    "audio": float(score[i]),
                    "overlap_s": float(overlap[i]) / fps})
        sup = max(1, int(suppress_s * fps))
        lo, hi = max(0, i - sup), min(len(work), i + sup + 1)
        work[lo:hi] = -np.inf
    return out


# ---------------------------------------------------------------- faces
def face_series(clip, fps=2.0):
    """(count, area) per sample, or None if OpenCV unavailable / no video.

    YuNet detector (bundled model) first - it handles profile faces, which
    wedding angles are full of. Haar cascade fallback on old OpenCV.
    """
    if clip._face is not None:
        return clip._face if clip._face is not False else None
    with clip._lock:
        if clip._face is not None:
            return clip._face if clip._face is not False else None
        try:
            return _face_series_locked(clip, fps)
        except Exception:
            clip._face = False
            return None


def _face_series_locked(clip, fps=2.0):
    clip._face = False
    if not clip.has_video:
        return None
    try:
        import cv2
    except ImportError:
        return None
    w = 320
    h = max(2, int(round(w * clip.height / max(clip.width, 1))) // 2 * 2)
    model = Path(__file__).parent / "models" / "face_detection_yunet_2023mar.onnx"
    detector = cascade = None
    if model.exists() and hasattr(cv2, "FaceDetectorYN"):
        detector = cv2.FaceDetectorYN.create(str(model), "", (w, h), 0.6, 0.3, 5000)
    elif hasattr(cv2, "CascadeClassifier"):
        cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if cascade.empty():
            return None
    else:
        return None
    pix = "bgr24" if detector is not None else "gray"
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "quiet", *HWACCEL, "-i", clip.path, "-an",
         "-vf", f"fps={fps},scale={w}:{h}", "-f", "rawvideo",
         "-pix_fmt", pix, "-"],
        stdout=subprocess.PIPE)
    rows = []
    size = w * h * (3 if detector is not None else 1)
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        if detector is not None:
            img = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3)
            _, faces = detector.detect(img)
            if faces is not None and len(faces):
                area = float(sum(f[2] * f[3] for f in faces)) / (w * h)
                rows.append([len(faces), area])
            else:
                rows.append([0, 0.0])
        else:
            img = np.frombuffer(buf, dtype=np.uint8).reshape(h, w)
            faces = cascade.detectMultiScale(img, 1.1, 4, minSize=(24, 24))
            if len(faces):
                area = float(sum(fw * fh for _, _, fw, fh in faces)) / (w * h)
                rows.append([len(faces), area])
            else:
                rows.append([0, 0.0])
    proc.wait()
    if len(rows) < 4:
        return None
    s = np.array(rows, dtype=np.float32).T          # (2, samples)
    if (s[0] > 0).mean() < 0.05:                    # basically no faces seen
        return None
    mu, sd = s.mean(axis=1, keepdims=True), np.maximum(s.std(axis=1, keepdims=True), 0.05)
    clip._face = ((s - mu) / sd).astype(np.float32)
    return clip._face


def _series_score(a, b, lag_s, fps):
    """Correlation of two (rows, samples) series at a given lag, 0..~1."""
    if not math.isfinite(lag_s):
        return 0.0
    k = int(round(lag_s * fps))
    la, lb = a.shape[1], b.shape[1]
    s0, s1 = max(0, k), min(la, k + lb)
    if s1 - s0 < fps * 3:
        return 0.0
    x, y = a[:, s0:s1], b[:, s0 - k:s1 - k]
    v = float(np.mean(np.sum(x * y, axis=0)) / a.shape[0])
    return max(-1.0, min(1.0, v)) if math.isfinite(v) else 0.0


def _series_best(a, b, fps, min_overlap_s=3.0):
    """Best (score, lag_s, margin) via FFT correlation, O(n log n)."""
    if a is None or b is None or a.shape[1] < fps * min_overlap_s \
            or b.shape[1] < fps * min_overlap_s:
        return None
    R, k0 = _xcorr(a.astype(np.float64), b.astype(np.float64))
    # _peaks normalises by BANDS; series rows differ, rescale after
    cands = _peaks(R * (BANDS / a.shape[0]), k0, a.shape[1], b.shape[1],
                   int(min_overlap_s * fps), top=8, fps=fps)
    if not cands:
        return None
    best = cands[0]
    second = next((c["audio"] for c in cands[1:]
                   if abs(c["lag_s"] - best["lag_s"]) > 2.0), 0.0)
    score = max(-1.0, min(1.0, best["audio"]))
    return score, best["lag_s"], score - second


# ---------------------------------------------------------------- scoring
def _down(feat, step=10):
    n = feat.shape[1] // step
    return feat[:, :n * step].reshape(feat.shape[0], n, step).mean(axis=2)


def pair_candidates(a, b, faces=False, accuracy=3, order="auto"):
    """Scored candidate offsets for b relative to a. Best first."""
    fa, fb = audio_features(a), audio_features(b)
    if fa.shape[1] == 0 or fb.shape[1] == 0:
        return []
    frac = {1: 0.5, 2: 0.42, 3: 0.35, 4: 0.25, 5: 0.15}.get(accuracy, 0.35)
    feat_dur = min(fa.shape[1], fb.shape[1]) / FEAT_FPS
    min_ov = int(max(3.0, min(15.0, frac * feat_dur)) * FEAT_FPS)
    if min(fa.shape[1], fb.shape[1]) > 60000:      # >10 min: coarse search first
        ca, cb = _down(fa), _down(fb)
        R, k0 = _xcorr(ca, cb)
        coarse = _peaks(R, k0, ca.shape[1], cb.shape[1],
                        max(min_ov // 10, 50), top=4 + accuracy * 2,
                        fps=FEAT_FPS / 10)
        cands = []
        for c in coarse:                            # refine each at full rate
            lag = int(round(c["lag_s"] * FEAT_FPS))
            best = None
            for d in range(-15, 16):
                k = lag + d
                lo, hi = max(0, k), min(fa.shape[1], k + fb.shape[1])
                if hi - lo < max(min_ov, 100):
                    continue
                wlo, whi = lo, min(hi, lo + 12000)   # score on <=120 s window
                score = float((fa[:, wlo:whi] * fb[:, wlo - k:whi - k]).sum()
                              / ((whi - wlo) * BANDS))
                if best is None or score > best[0]:
                    best = (score, k, hi - lo)
            if best:
                cands.append({"lag_s": best[1] / FEAT_FPS, "audio": best[0],
                              "overlap_s": best[2] / FEAT_FPS})
        cands.sort(key=lambda c: -c["audio"])
        ded = []
        for c in cands:
            if not any(abs(c["lag_s"] - d["lag_s"]) < 0.5 for d in ded):
                ded.append(c)
        cands = ded
    else:
        R, k0 = _xcorr(fa, fb)
        cands = _peaks(R, k0, fa.shape[1], fb.shape[1], max(min_ov, 100),
                       top=4 + accuracy * 2)
    if not cands:
        return []
    # file-time prior: strong for tag/filename, weak for mtime
    pred = (b.created - a.created) if a.created and b.created else None
    sigma = 180.0 if "mtime" not in (a.created_source, b.created_source) else 3600.0
    w_time = 0.12 if sigma == 180.0 else 0.03
    if order == "ignore":
        w_time = 0.0
    elif order in ("date", "filename", "alternate"):
        w_time, sigma = 0.25, 60.0
    elif order == "as-is":
        w_time = 0.2
    shorter = min(a.duration, b.duration)
    for c in cands:
        c["time_bonus"] = (w_time * math.exp(-0.5 * ((c["lag_s"] - pred) / sigma) ** 2)
                           if pred is not None else 0.0)
        c["overlap_bonus"] = 0.05 * min(1.0, c["overlap_s"] / max(shorter, 1))
        if a.tc_seconds >= 0 and b.tc_seconds >= 0:
            pred_tc = b.tc_seconds - a.tc_seconds
            if abs(pred_tc) < 43200:
                c["time_bonus"] += 0.12 * math.exp(
                    -0.5 * ((c["lag_s"] - pred_tc) / 120.0) ** 2)
        c["face_bonus"] = 0.0
        # HARD priority: audio first. Timestamps/overlap only break
        # near-ties (bonus capped at 0.02 of audio score), never
        # override a clearly better audio match.
        bonus = c["time_bonus"] + c["overlap_bonus"]
        c["total"] = c["audio"] + 0.02 * math.tanh(bonus / 0.02)
    cands.sort(key=lambda c: -c["total"])
    # face assist only when audio leaves it genuinely ambiguous
    if faces and len(cands) > 1 and cands[0]["total"] - cands[1]["total"] < 0.04:
        sa, sb = face_series(a), face_series(b)
        if sa is not None and sb is not None:
            for c in cands:
                c["face_bonus"] = 0.10 * max(0.0, _series_score(sa, sb, c["lag_s"], 2.0))
                c["total"] = c["audio"] + 0.02 * math.tanh(
                    (c["time_bonus"] + c["overlap_bonus"] + c["face_bonus"]) / 0.02)
            cands.sort(key=lambda c: -c["total"])
    return cands


def measure_drift(a, b, lag_s):
    """Clock drift of b vs a in ppm, from windowed correlations. 0 if unsure."""
    fa, fb = audio_features(a), audio_features(b)
    if fa.shape[1] == 0 or fb.shape[1] == 0:
        return 0.0
    ov0, ov1 = max(0.0, lag_s), min(a.duration, lag_s + b.duration)
    if ov1 - ov0 < 180:
        return 0.0
    win = min(60.0, (ov1 - ov0) / 4)
    pts = []
    for centre in (ov0 + win / 2, (ov0 + ov1) / 2, ov1 - win / 2):
        a0 = int((centre - win / 2) * FEAT_FPS)
        b0 = int((centre - win / 2 - lag_s) * FEAT_FPS)
        wa = fa[:, a0:a0 + int(win * FEAT_FPS)]
        wb = fb[:, max(0, b0 - 200):b0 + int(win * FEAT_FPS) + 200]
        if wa.shape[1] < 1000 or wb.shape[1] < 1000:
            continue
        R, k0 = _xcorr(wa, wb)
        cands = _peaks(R, k0, wa.shape[1], wb.shape[1], 500, top=1)
        if not cands or cands[0]["audio"] < 0.15:
            continue
        # lag of wb slice vs wa slice -> absolute lag
        abs_lag = lag_s + (cands[0]["lag_s"] - (max(0, b0 - 200) - b0) / FEAT_FPS)
        pts.append((centre, abs_lag - lag_s))
    if len(pts) < 2:
        return 0.0
    x = np.array([p[0] for p in pts]); y = np.array([p[1] for p in pts])
    if x.max() - x.min() < 120:
        return 0.0
    slope = float(np.polyfit(x, y, 1)[0])
    resid = float(np.max(np.abs(y - np.polyval(np.polyfit(x, y, 1), x))))
    if resid > 0.05 or abs(slope) > 0.005:     # inconsistent or absurd
        return 0.0
    return slope * 1e6




# ---------------------------------------------------------------- visual
def visual_series(clip, fps=5.0):
    clip = clip
    if clip._visual is not None:
        return clip._visual if clip._visual is not False else None
    with clip._lock:
        if clip._visual is not None:
            return clip._visual if clip._visual is not False else None
        try:
            return _visual_series_locked(clip, fps)
        except Exception:
            clip._visual = False
            return None if False is False else False


def _visual_series_locked(clip, fps=5.0):
    """Motion-energy + brightness-change series (no flash needed).

    Rows: frame-diff energy, brightness delta. Correlates across angles for
    walking, dancing, applause, light changes, camera bumps.
    """
    if clip._visual is not None:
        return clip._visual if clip._visual is not False else None
    clip._visual = False
    if not clip.has_video:
        return None
    w, h = 160, 90
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "quiet", *HWACCEL, "-i", clip.path, "-an",
         "-vf", f"fps={fps},scale={w}:{h}", "-f", "rawvideo",
         "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE)
    rows, prev, prev_mean = [], None, None
    size = w * h
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        img = np.frombuffer(buf, dtype=np.uint8).astype(np.float32)
        mean = float(img.mean())
        motion = float(np.abs(img - prev).mean()) if prev is not None else 0.0
        rows.append([motion, mean - prev_mean if prev_mean is not None else 0.0])
        prev, prev_mean = img, mean
    proc.wait()
    if len(rows) < 10:
        return None
    s = np.array(rows, dtype=np.float32).T
    if s[0].std() < 0.05:            # locked-off, nothing moving: no signal
        return None
    mu, sd = s.mean(axis=1, keepdims=True), np.maximum(s.std(axis=1, keepdims=True), 0.05)
    clip._visual = ((s - mu) / sd).astype(np.float32)
    return clip._visual


def mouth_series(clip, fps=10.0):
    clip = clip
    if clip._mouth is not None:
        return clip._mouth if clip._mouth is not False else None
    with clip._lock:
        if clip._mouth is not None:
            return clip._mouth if clip._mouth is not False else None
        try:
            return _mouth_series_locked(clip, fps)
        except Exception:
            clip._mouth = False
            return None if False is False else False


def _mouth_series_locked(clip, fps=10.0):
    """Mouth-region motion of the largest face, for lip-motion sync.

    YuNet landmarks give mouth corners; the crop between/around them is
    measured for darkness change (mouth opening) and pixel motion.
    Returns (2, samples) normalised, or None.
    """
    if clip._mouth is not None:
        return clip._mouth if clip._mouth is not False else None
    clip._mouth = False
    if not clip.has_video:
        return None
    try:
        import cv2
    except ImportError:
        return None
    model = Path(__file__).parent / "models" / "face_detection_yunet_2023mar.onnx"
    if not model.exists() or not hasattr(cv2, "FaceDetectorYN"):
        return None
    w = 320
    h = max(2, int(round(w * clip.height / max(clip.width, 1))) // 2 * 2)
    detector = cv2.FaceDetectorYN.create(str(model), "", (w, h), 0.6, 0.3, 5000)
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "quiet", *HWACCEL, "-i", clip.path, "-an",
         "-vf", f"fps={fps},scale={w}:{h}", "-f", "rawvideo",
         "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    rows, prev_crop = [], None
    size = w * h * 3
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        img = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3)
        _, faces = detector.detect(img)
        if faces is None or not len(faces):
            rows.append([0.0, 0.0]); prev_crop = None
            continue
        f = max(faces, key=lambda x: x[2] * x[3])
        # landmarks: 4,5 right eye; 6,7 left; 8,9 nose; 10,11 / 12,13 mouth corners
        mx0, mx1 = int(min(f[10], f[12])), int(max(f[10], f[12]))
        my = int((f[11] + f[13]) / 2)
        pad_x, pad_y = max(4, (mx1 - mx0) // 3), max(3, int(f[3] * 0.08))
        crop = img[max(0, my - pad_y):my + pad_y,
                   max(0, mx0 - pad_x):mx1 + pad_x].astype(np.float32)
        if crop.size == 0:
            rows.append([0.0, 0.0]); prev_crop = None
            continue
        gray = crop.mean(axis=2)
        dark = float((gray < gray.mean() - 15).mean())   # open-mouth fraction
        motion = 0.0
        if prev_crop is not None and prev_crop.shape == gray.shape:
            motion = float(np.abs(gray - prev_crop).mean())
        rows.append([dark, motion])
        prev_crop = gray
    proc.wait()
    if len(rows) < 20:
        return None
    s = np.array(rows, dtype=np.float32).T
    if (s[0] > 0).mean() < 0.3 or s.std(axis=1).max() < 1e-3:
        return None
    mu, sd = s.mean(axis=1, keepdims=True), np.maximum(s.std(axis=1, keepdims=True), 0.05)
    clip._mouth = ((s - mu) / sd).astype(np.float32)
    return clip._mouth


def audio_envelope_series(clip, fps=10.0):
    """Onset envelope at fps, shaped (1, samples), for lip-motion matching."""
    feat = audio_features(clip)
    if feat.shape[1] == 0:
        return None
    env = np.maximum(feat, 0).mean(axis=0)
    step = int(FEAT_FPS / fps)
    n = len(env) // step
    env = env[:n * step].reshape(n, step).mean(axis=1).astype(np.float32)
    return ((env - env.mean()) / max(env.std(), 0.05))[None, :]


# ---------------------------------------------------------------- fingerprint
def _landmarks(feat):
    """Spectral-peak landmark hashes from onset features: {(b1,b2,dt): [t]}."""
    energy = np.maximum(feat, 0).sum(axis=0)
    thresh = np.percentile(energy, 92)
    peaks = []
    for t in range(2, len(energy) - 2):
        if energy[t] > thresh and energy[t] == energy[t - 2:t + 3].max():
            peaks.append((t, int(np.argmax(feat[:, t]))))
    out = {}
    for i, (t1, b1) in enumerate(peaks):
        for t2, b2 in peaks[i + 1:i + 6]:
            dt = t2 - t1
            if 5 <= dt <= 100:
                out.setdefault((b1, b2, dt // 3), []).append(t1)
    return out


def fingerprint_lag(a, b):
    """Shazam-style landmark matching. Robust where correlation smears."""
    fa, fb = audio_features(a), audio_features(b)
    if fa.shape[1] == 0 or fb.shape[1] == 0:
        return None
    la, lb = _landmarks(fa), _landmarks(fb)
    votes = {}
    for key, times_b in lb.items():
        for tb in times_b:
            for ta in la.get(key, []):
                lag = round((ta - tb) / 10) * 10      # 0.1 s bins, in frames
                votes[lag] = votes.get(lag, 0) + 1
    if not votes:
        return None
    ranked = sorted(votes.items(), key=lambda kv: -kv[1])
    lag_frames, count = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else 0
    if count < 8:
        return None
    return {"lag_s": lag_frames / FEAT_FPS, "matched": count,
            "margin": (count - second) / count}

# ---------------------------------------------------------------- transcript
# Speech word-timing as a sync signal. Word timestamps are only accurate to
# roughly 100-300 ms, so transcript gives coarse placement and tie-breaking;
# audio correlation then refines to the frame where scratch audio exists.
# It earns its keep where waveform sync fails: PA feed vs distant camera mic,
# heavy reverb, music bed under speech - same words, very different waveform.
TRANSCRIPT_CACHE = None     # set by run() to <out>/transcripts when enabled
TRANSCRIPT_MODEL = "small"


def _norm_word(w):
    return re.sub(r"[^a-z0-9']", "", w.lower())


_FW_MODEL = [None]


def transcribe_words(clip, progress=log):
    """[(start_s, word), ...] via mlx-whisper (Mac) or faster-whisper."""
    if clip._words is not None:
        return clip._words
    with clip._lock:
        if clip._words is not None:
            return clip._words
        try:
            return _transcribe_locked(clip, progress)
        except Exception:
            clip._words = []
            return clip._words


def _transcribe_locked(clip, progress=log):
    clip._words = []
    if not clip.has_audio:
        return clip._words
    cache = None
    if TRANSCRIPT_CACHE:
        cache = Path(TRANSCRIPT_CACHE) / (hashlib.sha1(clip.path.encode()).hexdigest()[:12] + "-" + Path(clip.name).stem + ".words.json")
        if cache.exists():
            try:
                clip._words = [tuple(x) for x in json.loads(cache.read_text())]
                return clip._words
            except (ValueError, TypeError):
                pass
    words = None
    try:
        import mlx_whisper
        repo = {"small": "mlx-community/whisper-small.en-mlx",
                "turbo": "mlx-community/whisper-large-v3-turbo"}[TRANSCRIPT_MODEL]
        progress(f"  transcribing {clip.name} (mlx-whisper {TRANSCRIPT_MODEL})")
        r = mlx_whisper.transcribe(clip.path, path_or_hf_repo=repo,
                                   word_timestamps=True, verbose=False)
        words = [(w["start"], w["word"]) for seg in r["segments"]
                 for w in seg.get("words", [])]
    except Exception:
        pass
    if words is None:
        try:
            from faster_whisper import WhisperModel
            progress(f"  transcribing {clip.name} (faster-whisper {TRANSCRIPT_MODEL})")
            if _FW_MODEL[0] is None:
                _FW_MODEL[0] = WhisperModel(TRANSCRIPT_MODEL, device="auto",
                                            compute_type="int8")
            model = _FW_MODEL[0]
            segments, _ = model.transcribe(clip.path, word_timestamps=True,
                                           language="en")
            words = [(w.start, w.word) for seg in segments for w in (seg.words or [])]
        except Exception:
            progress("  transcript assist unavailable: install mlx-whisper "
                     "(Mac) or faster-whisper")
            return clip._words
    clip._words = [(float(t), _norm_word(w)) for t, w in words if _norm_word(w)]
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(clip._words))
    return clip._words


def transcript_lag(a_words, b_words, shingle=4):
    """Best lag (b starts lag after a) from matching word sequences.

    Returns dict(lag_s, matched, score, margin) or None. Repeated phrases
    (vows, choruses) form rival clusters; margin says how clear the win is.
    """
    if len(a_words) < shingle or len(b_words) < shingle:
        return None
    index = {}
    for i in range(len(a_words) - shingle + 1):
        key = tuple(w for _, w in a_words[i:i + shingle])
        index.setdefault(key, []).append(a_words[i][0])
    lags = []
    for j in range(len(b_words) - shingle + 1):
        key = tuple(w for _, w in b_words[j:j + shingle])
        for ta in index.get(key, []):
            lags.append(ta - b_words[j][0])       # lag = ta - tb
    if len(lags) < 3:
        return None
    lags.sort()
    clusters, cur = [], [lags[0]]
    for lag in lags[1:]:
        if lag - cur[-1] <= 0.4:
            cur.append(lag)
        else:
            clusters.append(cur); cur = [lag]
    clusters.append(cur)
    clusters.sort(key=len, reverse=True)
    best = clusters[0]
    second = len(clusters[1]) if len(clusters) > 1 else 0
    return {"lag_s": float(np.median(best)), "matched": len(best),
            "score": min(1.0, len(best) / 25.0),
            "margin": (len(best) - second) / max(len(best), 1)}


def _refine_near(a, b, approx_lag, window=2.0):
    """Audio-correlation peak constrained near approx_lag, or None."""
    fa, fb = audio_features(a), audio_features(b)
    if fa.shape[1] == 0 or fb.shape[1] == 0:
        return None
    min_ov = int(max(3.0, min(15.0, 0.35 * min(a.duration, b.duration))) * FEAT_FPS)
    # slice both around the expected overlap instead of full xcorr
    lag_f = int(approx_lag * FEAT_FPS)
    a0 = max(0, lag_f - int(window * FEAT_FPS) - 100)
    b0 = max(0, -lag_f - int(window * FEAT_FPS) - 100)
    span = int((min(a.duration, b.duration) + 2 * window + 2) * FEAT_FPS)
    sa, sb = fa[:, a0:a0 + span], fb[:, b0:b0 + span]
    if sa.shape[1] < 100 or sb.shape[1] < 100:
        return None
    R, k0 = _xcorr(sa, sb)
    for c in _peaks(R, k0, sa.shape[1], sb.shape[1], max(min_ov, 100), top=12):
        lag = c["lag_s"] + (a0 - b0) / FEAT_FPS
        if abs(lag - approx_lag) <= window and c["audio"] >= 0.08:
            return {**c, "lag_s": lag}
    return None


# ---------------------------------------------------------------- align
def align_camera(clips, progress=log, threshold=0.08):
    """Camera-folder mode: one folder = one camera = one clock.
    Files from a camera can never overlap, so place the whole camera
    by file time, sync ONE anchor clip to the reference by sound,
    shift the whole camera by that delta, then verify every other
    clip's sound at its predicted position."""
    for c in clips:
        if not c.locked:
            c.offset, c.confidence, c.margin, c.drift_ppm = 0.0, 0.0, 0.0, 0.0
            c.method, c.label, c.notes = "unplaced", "", []
    ref = max(clips, key=lambda c: (c.duration, not c.has_video))
    ref.method, ref.confidence, ref.offset = "reference", 1.0, 0.0
    progress(f"Reference: {ref.name} ({ref.duration:.0f}s)")
    groups = {}
    for c in clips:
        groups.setdefault(c.group, []).append(c)
    deltas = []
    for group, members in groups.items():
        members.sort(key=lambda c: (c.created, _natural_key(c.name)))
        if ref in members:
            for c in members:
                c.offset = c.created - ref.created
                c.method = "reference" if c is ref else "camera-clock"
                c.confidence = 1.0 if c is ref else 0.9
            continue
        # anchor: longest clip with audio, best sound match to reference
        anchor, best = None, None
        for c in sorted((m for m in members if m.has_audio),
                        key=lambda m: -m.duration)[:8]:
            cands = pair_candidates(ref, c, order="ignore")
            if cands and (best is None or cands[0]["audio"] > best["audio"]):
                anchor, best = c, cands[0]
        if anchor is None or best["audio"] < 0.03:
            progress(f"{group}: no sound anchor, file time only")
            # file time vs reference if that clock looks sane, else
            # the median camera delta
            # delta that puts this camera nearest timeline zero
            base = (min(deltas, key=lambda d: abs(d + members[0].created))
                    if deltas else -ref.created)
            for c in members:
                c.offset = c.created + base
                c.method, c.confidence = "filetime", 0.25
                c.notes.append("no sound anchor for this camera - check")
            continue
        # place relative to the anchor itself: immune to clock epoch
        delta = best["lag_s"] - anchor.created
        deltas.append(delta)
        progress(f"{group}: anchor {anchor.name} "
                 f"score {best['audio']:.2f}, clock delta {delta:+.1f}s")
        for c in members:
            c.offset = c.created + delta
            c.method = "audio" if c is anchor else "camera-clock"
            c.confidence = best["audio"] if c is anchor else 0.85
        # verify: every other clip's sound at its predicted position
        fr = audio_features(ref)
        for c in members:
            if c is anchor or not c.has_audio:
                continue
            fc = audio_features(c)
            if fc.shape[1] == 0:
                continue
            k = int(round(c.offset * FEAT_FPS))
            lo, hi = max(0, k), min(fr.shape[1], k + fc.shape[1])
            if hi - lo < 300:
                continue
            score = _score_at(fr, fc, k, lo, hi)
            c.notes.append(f"sound check at predicted position: {score:.2f}")
            if score < 0.15:
                c.confidence = min(c.confidence, 0.4)
                c.notes.append("sound check weak - verify this clip")
    assign_rows(clips)
    return clips


def _score_at(fa, fb, k, lo, hi):
    a = fa[:, lo:hi]
    b = fb[:, lo - k:hi - k]
    if a.shape[1] == 0 or b.shape[1] == 0:
        return 0.0
    return float(np.mean(np.sum(a * b, axis=0) /
                         (np.linalg.norm(a, axis=0) *
                          np.linalg.norm(b, axis=0) + 1e-9)))


def align(clips, faces=True, drift=True, transcript=False, progress=log, markers=None, ignore_hours=False,
          threshold=0.08, accuracy=3, order="auto", last_try=False,
          track_settings=None, forbidden_pairs=(), forbidden_shifts=None,
          stages_out=None, methods=(), pair_faces=True):
    track_settings = track_settings or {}
    for c in clips:      # per-track overrides: wave_source etc.
        ts = {**track_settings.get("*", {}), **track_settings.get(c.group, {})}
        if ts.get("wave_source"):
            c.wave_source = ts["wave_source"]
            c._feat = None
    for c in clips:      # re-entry: no stale placement state
        if not c.locked:
            c.offset, c.confidence, c.margin, c.drift_ppm = 0.0, 0.0, 0.0, 0.0
            c.method, c.label = "unplaced", ""
            c.notes = [nt for nt in c.notes if "silent" in nt]
    forb = {frozenset(p) for p in forbidden_pairs}
    forb_shifts = forbidden_shifts or {}
    n = len(clips)
    if n == 0:
        return clips
    ref = max(range(n), key=lambda i: (clips[i].duration, not clips[i].has_video))
    clips[ref].method, clips[ref].confidence = "reference", 1.0
    progress(f"Reference: {clips[ref].name} ({clips[ref].duration:.0f}s)")

    # analyse every clip's audio in parallel (ffmpeg + FFT release the GIL)
    from concurrent.futures import ThreadPoolExecutor
    progress(f"Analysing audio: {n} clips")
    def _feat_safe(c):
        try:
            return audio_features(c)
        except Exception:
            c._feat = np.zeros((BANDS, 0), dtype=np.float32)
            return c._feat
    workers = 4 if sum(c.duration for c in clips) > 4 * 3600 else 8
    with ThreadPoolExecutor(max_workers=min(workers, n)) as pool:
        list(pool.map(_feat_safe, clips))
    edges = {}   # (i,j) -> candidate dict for j relative to i
    pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
    if n > 12:
        # anchor graph, not all-pairs: each clip correlates against the
        # longest clip of every other group (anchors), the reference, and
        # its same-group neighbours. 94 clips -> ~600 pairs, not 3646.
        anchors = {}
        for i, c in enumerate(clips):
            if c.group not in anchors or c.duration > clips[anchors[c.group]].duration:
                anchors[c.group] = i
        keep = set()
        for i, c in enumerate(clips):
            for g, ai in anchors.items():
                if ai != i:
                    keep.add((ai, i))
            keep.add((ref, i)) if i != ref else None
        by_group = {}
        for i, c in enumerate(clips):
            by_group.setdefault(c.group, []).append(i)
        for idxs in by_group.values():
            idxs.sort(key=lambda i: clips[i].created or 0)
            for a, b in zip(idxs, idxs[1:]):
                keep.add((a, b))
        pairs = sorted(keep)
        progress(f"{n} clips: anchor graph, {len(pairs)} pairs "
                 f"({len(anchors)} anchors)")
    uniq, seen = [], set()
    for i, j in pairs:
        if (j, i) in seen or i == j:
            continue
        seen.add((i, j))
        if frozenset((clips[i].path, clips[j].path)) not in forb and frozenset((clips[i].name, clips[j].name)) not in forb:
            uniq.append((i, j))

    def _pair(ij):
        i, j = ij
        try:
            return _pair_inner(i, j)
        except Exception:
            return i, j, []

    def _pair_inner(i, j):
        ts = {**track_settings.get(clips[i].group, {}),
              **track_settings.get(clips[j].group, {})}
        cands = pair_candidates(clips[i], clips[j], faces=pair_faces,
                                accuracy=int(ts.get("accuracy", accuracy)),
                                order=ts.get("order", order))
        bad_shifts = forb_shifts.get(clips[j].path, forb_shifts.get(clips[j].name, []))
        cands = [c for c in cands
                 if not any(abs((clips[i].offset + c["lag_s"]) - bad) < 1.0
                            for bad in bad_shifts)]
        return i, j, cands

    done = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, j, cands in pool.map(_pair, uniq):
            done += 1
            if done % 10 == 0:
                progress(f"PROGRESS {done}/{len(uniq)}")
            cands = [c for c in cands if math.isfinite(c["audio"])
                     and math.isfinite(c["lag_s"]) and c["audio"] >= threshold]
            if not cands:
                continue
            best = cands[0]
            best["margin"] = best["total"] - (cands[1]["total"] if len(cands) > 1 else 0)
            edges[(i, j)] = best
            edges[(j, i)] = {**best, "lag_s": -best["lag_s"]}

    # maximum-confidence spanning tree from the reference (Prim)
    placed = {ref}
    clips[ref].offset = 0.0
    for i, c in enumerate(clips):
        if c.locked:
            placed.add(i)
            c.method, c.confidence = "locked", 1.0
    parent = {}
    while len(placed) < n:
        best = None
        for (i, j), e in edges.items():
            if i in placed and j not in placed:
                w = e["audio"] + min(e["margin"], 0.2)
                if best is None or w > best[0]:
                    best = (w, i, j, e)
        if best is None:
            break
        _, i, j, e = best
        if order == "as-is":
            want = clips[i].offset + e["lag_s"]
            bad = any(clips[k].group == clips[j].group and k in placed and
                      (clips[k].created - clips[j].created) *
                      (clips[k].offset - want) < 0
                      for k in range(n))
            if bad:
                del edges[(i, j)], edges[(j, i)]
                continue
        clips[j].offset = clips[i].offset + e["lag_s"]
        clips[j].method = "audio"
        clips[j].confidence = float(min(1.0, e["audio"] * 2.2))
        clips[j].margin = float(e["margin"])
        if e.get("face_bonus"):
            clips[j].notes.append("face assist used (audio was ambiguous)")
        if e.get("time_bonus", 0) > 0.05:
            clips[j].notes.append("file-time prior supported this offset")
        parent[j] = i
        placed.add(j)

    # anchor-graph coverage: unplaced clips vs every placed clip
    if len(placed) < n and n > 12:
        todo = [(i, j) for j in range(n) if j not in placed
                for i in sorted(placed)]
        if todo:
            progress(f"Second pass: {len(todo)} pairs for "
                     f"{n - len(placed)} unplaced clip(s)")
            with ThreadPoolExecutor(max_workers=8) as pool:
                for i, j, cands in pool.map(_pair, todo):
                    cands = [c for c in cands if math.isfinite(c["audio"])
                             and c["audio"] >= threshold]
                    if not cands or j in placed:
                        continue
                    best = cands[0]
                    best["margin"] = best["total"] - (cands[1]["total"]
                                                      if len(cands) > 1 else 0)
                    edges[(i, j)] = best
                    edges[(j, i)] = {**best, "lag_s": -best["lag_s"]}
                    clips[j].offset = clips[i].offset + best["lag_s"]
                    clips[j].method = "audio"
                    clips[j].confidence = float(min(1.0, best["audio"] * 2.2))
                    clips[j].margin = float(best["margin"])
                    parent[j] = i
                    placed.add(j)

    # global optimisation: solve all strong pairwise offsets together
    # (weighted least squares, outlier edges rejected) instead of trusting
    # the spanning-tree path alone. Reference stays fixed at 0.
    strong = [(i, j, e) for (i, j), e in edges.items()
              if i < j and e["audio"] > 0.15 and i in placed and j in placed]
    tree_offsets = {i: clips[i].offset for i in placed}
    if len(strong) >= len(placed):
        idx = {c: k for k, c in enumerate(sorted(placed))}
        for _ in range(len(strong)):
            A, y, w = [], [], []
            for i, j, e in strong:
                row = np.zeros(len(idx))
                if j != ref: row[idx[j]] = 1
                if i != ref: row[idx[i]] -= 1
                A.append(row); y.append(e["lag_s"])
                w.append(e["audio"] + min(e["margin"], 0.2))
            A, y, w = np.array(A), np.array(y), np.array(w)
            # heavy priors: reference at 0, locked clips at their offset
            priors, prior_y = [], []
            for c in placed:
                if c == ref or clips[c].locked:
                    row = np.zeros(len(idx)); row[idx[c]] = 100.0
                    priors.append(row)
                    prior_y.append(100.0 * (0.0 if c == ref else tree_offsets[c]))
            Aw = np.vstack([A * w[:, None]] + priors)
            yw = np.concatenate([y * w, prior_y])
            sol, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
            resid = np.abs(A @ sol - y)
            if resid.max() <= 0.25 or len(strong) <= len(placed) - 1:
                break
            order = np.argsort(-resid)
            dropped = False
            for oi in order:      # never drop a clip's only bridge edge
                i2, j2, _ = strong[int(oi)]
                deg = {x: sum(1 for a2, b2, _ in strong if x in (a2, b2))
                       for x in (i2, j2)}
                if min(deg.values()) > 1:
                    strong.pop(int(oi))
                    dropped = True
                    break
            if not dropped:
                break
        if np.all(np.isfinite(sol)):
            connected = {x for i2, j2, _ in strong for x in (i2, j2)}
            for c in placed:
                if clips[c].locked or c == ref:
                    clips[c].offset = tree_offsets[c]
                elif c in connected:
                    clips[c].offset = float(sol[idx[c]])
                else:
                    clips[c].offset = tree_offsets[c]

    # sequence repair: one camera records clips in filename order, so
    # offsets must increase with filename. Short low-confidence clips
    # false-peak all over the timeline; re-place those from the camera
    # clock learned off its confident clips.
    by_group = {}
    for i in placed:
        by_group.setdefault(clips[i].group, []).append(i)
    for group, idxs in by_group.items():
        if len(idxs) < 2:
            continue
        idxs.sort(key=lambda i: _natural_key(clips[i].name))
        anchors = [i for i in idxs if clips[i].confidence >= 0.4]
        if not anchors:
            continue
        deltas = [clips[i].offset - clips[i].created for i in anchors
                  if clips[i].created]
        for pos, i in enumerate(idxs):
            c = clips[i]
            prev = next((clips[j] for j in reversed(idxs[:pos])
                         if clips[j].confidence >= 0.4), None)
            nxt = next((clips[j] for j in idxs[pos + 1:]
                        if clips[j].confidence >= 0.4), None)
            out_of_seq = ((prev and c.offset < prev.offset + prev.duration - 1.0)
                          or (nxt and c.offset + c.duration > nxt.offset + 1.0))
            if out_of_seq and deltas and c.created and c not in [clips[a] for a in anchors]:
                c.offset = c.created + float(np.median(deltas))
                c.method, c.confidence = "sequence-clock", 0.45
                c.notes.append("audio peak broke filename sequence - "
                               "re-placed by camera clock, verify")

    # cycle check: any strong edge disagreeing with placed offsets
    for (i, j), e in edges.items():
        if i in placed and j in placed and e["audio"] > 0.5:
            resid = abs((clips[j].offset - clips[i].offset) - e["lag_s"])
            if resid > 0.1 and "cycle check disagrees" not in " ".join(clips[j].notes):
                clips[j].notes.append(f"cycle check disagrees by {resid:.2f}s - check this clip")

    if stages_out is not None:
        stages_out.append({"name": "strict audio",
                           "offsets": {c.path: c.offset for c in clips},
                           "placed": len(placed)})
    if last_try and len(placed) < n:
        # second pass at half threshold for whatever is still unplaced
        for (i, j) in list(pairs):
            if j in placed or i not in placed:
                continue
            if (frozenset((clips[i].path, clips[j].path)) in forb or frozenset((clips[i].name, clips[j].name)) in forb):
                continue
            cands = pair_candidates(clips[i], clips[j], faces=False,
                                    accuracy=5, order=order)
            if cands and cands[0]["audio"] >= threshold / 2:
                clips[j].offset = clips[i].offset + cands[0]["lag_s"]
                clips[j].method, clips[j].confidence = "audio-last-try", 0.35
                clips[j].notes.append("placed by last-try low-threshold match - verify")
                placed.add(j)
        if stages_out is not None:
            stages_out.append({"name": "last-try",
                               "offsets": {c.path: c.offset for c in clips},
                               "placed": len(placed)})

    # rescue the rest: face correlation vs reference, then file time, then append
    end = max((clips[i].offset + clips[i].duration for i in placed), default=0)
    for j in range(n):
        if j in placed:
            continue
        c, r = clips[j], clips[ref]
        # per-camera clock learning: same group = same device, same clock
        # error. One confident clip teaches the offset for the rest.
        if c.created_source in ("tag", "filename", "gps"):
            deltas = [clips[i].offset - clips[i].created for i in placed
                      if clips[i].group == c.group
                      and clips[i].created_source == c.created_source
                      and clips[i].method in ("audio", "reference")]
            if deltas:
                spread = max(deltas) - min(deltas)
                if spread < 2.0:
                    c.offset = c.created + float(np.median(deltas))
                    c.method = "clock-learned"
                    c.confidence = 0.75 if len(deltas) >= 2 else 0.6
                    c.notes.append(f"placed by {c.group} clock error learned from "
                                   f"{len(deltas)} synced clip(s)")
                    placed.add(j)
                    continue
        # extra sync methods, when enabled: timecode / LTC / QR / clap
        placed_extra = False
        anchors = sorted((clips[i] for i in placed
                          if clips[i].confidence >= 0.35 or clips[i].locked
                          or i == ref),
                         key=lambda a: -a.confidence)
        mk = markers or {}
        c_mark = mk.get(c.path, mk.get(c.name))
        if c_mark is not None:
            for a in anchors:
                a_mark = mk.get(a.path, mk.get(a.name))
                if a_mark is not None:
                    c.offset = a.offset + a_mark - c_mark
                    c.method, c.confidence = "marker", 0.95
                    c.notes.append("placed by manual sync marker (in/out/marker)")
                    placed_extra = True
                    break
        if not placed_extra and "slate" in methods:
            mine = find_slate(c)
            if mine:
                for a in anchors:
                    theirs = find_slate(a)
                    if theirs:
                        c.offset = a.offset + theirs[0] - mine[0]
                        c.method, c.confidence = "slate", 0.8
                        if mine[1]:
                            c.notes.append(f"slate text: {mine[1]}")
                        placed_extra = True
                        break
        if not placed_extra and methods:
            if "timecode" in methods and c.tc_seconds >= 0:
                for a in anchors:
                    if a.tc_seconds >= 0:
                        ct, at = c.tc_seconds, a.tc_seconds
                        if ignore_hours:
                            ct, at = ct % 3600, at % 3600
                        c.offset = a.offset + (ct - at)
                        c.method, c.confidence = "timecode", 0.9
                        c.notes.append("placed by embedded timecode")
                        placed_extra = True
                        break
            if not placed_extra and "ltc" in methods:
                mine = ltc_timecode(c)
                if mine:
                    for a in anchors:
                        theirs = ltc_timecode(a)
                        if theirs:
                            c.offset = a.offset + (mine[0] - theirs[0])
                            c.method, c.confidence = "ltc", 0.95
                            c.notes.append(f"placed by LTC timecode ({mine[1]} fps)")
                            placed_extra = True
                            break
            if not placed_extra and "qr" in methods:
                mine = qr_timecode(c)
                if mine is not None:
                    for a in anchors:
                        theirs = qr_timecode(a)
                        if theirs is not None:
                            c.offset = a.offset + (mine - theirs)
                            c.method, c.confidence = "qr-slate", 0.85
                            c.notes.append("placed by QR slate timecode")
                            placed_extra = True
                            break
            if not placed_extra and "clap" in methods:
                mine = clap_time(c) or flash_time(c)
                if mine:
                    for a in anchors:
                        theirs = clap_time(a) or flash_time(a)
                        if theirs:
                            c.offset = a.offset + (theirs[0] - mine[0])
                            c.method, c.confidence = "clap", 0.7
                            c.notes.append("placed by clap/flash transient - "
                                           "verify, accuracy about a frame")
                            placed_extra = True
                            break
        if not placed_extra and methods:
            def series_rescue(fn, fps, thresh, method, note, conf=0.65):
                try:
                    mine = fn(c)
                except Exception:
                    return False
                if mine is None:
                    return False
                best = None
                for a in anchors:
                    try:
                        theirs = fn(a)
                    except Exception:
                        continue
                    hit = _series_best(theirs, mine, fps)
                    if hit and hit[0] > thresh and hit[2] > 0.15:
                        if best is None or hit[2] > best[0][2]:
                            best = (hit, a)
                if best:
                    (score, lag, margin), a = best
                    c.offset = a.offset + lag
                    c.method, c.confidence = method, conf
                    c.notes.append(note)
                    return True
                return False
            if "identity" in methods:
                placed_extra = series_rescue(
                    face_identity_series, 2.0, 0.35, "face-identity",
                    "placed by face identity (same person across angles) - "
                    "verify, accuracy about 0.5s")
            if not placed_extra and "gyro" in methods:
                placed_extra = series_rescue(
                    gyro_series, 10.0, 0.3, "gyro",
                    "placed by camera motion (gyro/IMU) - verify by eye")
            if not placed_extra and "speaker" in methods:
                placed_extra = series_rescue(
                    pitch_vad_series, 10.0, 0.25, "speaker-turns",
                    "placed by pitch/speaker-turn pattern - verify by ear")
            if not placed_extra and "separation" in methods and c.has_audio:
                mine = separated_features(c)
                if mine.shape[1]:
                    for a in anchors:
                        theirs = separated_features(a)
                        if not theirs.shape[1]:
                            continue
                        min_ov = int(max(3.0, min(15.0, 0.35 *
                                     min(a.duration, c.duration))) * FEAT_FPS)
                        R, k0 = _xcorr(theirs, mine)
                        cands = _peaks(R, k0, theirs.shape[1],
                                       mine.shape[1], max(min_ov, 100), top=1)
                        if cands and cands[0]["audio"] > 0.12:
                            c.offset = a.offset + cands[0]["lag_s"]
                            c.method, c.confidence = "separation+audio", 0.7
                            c.notes.append("placed by source-separated audio "
                                           "(harmonic component)")
                            placed_extra = True
                            break
            series_methods = [
                ("slides", slide_change_series, 5.0, 0.55,
                 "placed by slide/projector changes - verify"),
                ("applause", applause_series, 20.0, 0.45,
                 "placed by applause/laughter envelope - verify"),
                ("chroma", chroma_series, 20.0, 0.45,
                 "placed by chord-progression fingerprint - verify"),
                ("headpose", head_pose_series, 2.0, 0.5,
                 "placed by head-pose sequence - verify"),
                ("afblur", blur_series, 5.0, 0.55,
                 "placed by autofocus blur curve - verify"),
                ("exposure", exposure_series, 5.0, 0.55,
                 "placed by exposure/white-balance curve - verify"),
                ("flow", flow_shadow_series, 5.0, 0.55,
                 "placed by motion/shadow centroid - verify"),
                ("phoneme", phoneme_series, 20.0, 0.45,
                 "placed by phoneme-ish cepstral sequence - verify"),
                ("stereo", stereo_series, 20.0, 0.45,
                 "placed by stereo image movement - verify"),
                ("defects", defect_series, 20.0, 0.45,
                 "placed by shared PA squeal/dropout pattern - verify"),
                ("pose", mediapipe_pose_series, 5.0, 0.45,
                 "placed by body-pose/gesture sequence - verify"),
                ("clipemb", clip_embedding_series, 1.0, 0.45,
                 "placed by CLIP scene-content embeddings - verify"),
                ("shots", shot_boundary_series, 5.0, 0.55,
                 "placed by shot-boundary pattern - verify"),
                ("breath", breath_series, 20.0, 0.45,
                 "placed by breath/low-band envelope - verify"),
            ]
            for mname, fn, mfp, thresh, note in series_methods:
                if placed_extra:
                    break
                if mname in methods:
                    placed_extra = series_rescue(fn, mfp, thresh, mname, note)
            if not placed_extra and "transients" in methods:
                mine = transient_sequence(c)
                if len(mine) >= 2:
                    for a in anchors:
                        theirs = transient_sequence(a)
                        if len(theirs) < 2:
                            continue
                        best = None
                        for t0 in theirs:
                            for t1 in mine:
                                lag = t0 - t1
                                hits = sum(1 for t in mine
                                           if any(abs(t + lag - u) < 0.05
                                                  for u in theirs))
                                if best is None or hits > best[0]:
                                    best = (hits, lag)
                        if best and best[0] >= max(2, len(mine) // 2):
                            c.offset = a.offset + best[1]
                            c.method, c.confidence = "transients", 0.75
                            c.notes.append(f"placed by {best[0]} matching "
                                           f"event transients (clap/bell/glass)")
                            placed_extra = True
                            break
            if not placed_extra and "ocr" in methods:
                mine = ocr_clock_time(c)
                if mine is not None:
                    for a in anchors:
                        theirs = ocr_clock_time(a)
                        if theirs is not None:
                            c.offset = a.offset + (mine - theirs)
                            c.method, c.confidence = "ocr-clock", 0.85
                            c.notes.append("placed by OCR on-screen clock")
                            placed_extra = True
                            break
            if not placed_extra and "beat" in methods:
                mine = beat_phase(c)
                if mine:
                    for a in anchors:
                        theirs = beat_phase(a)
                        if not theirs or abs(mine[0] - theirs[0]) > 0.02:
                            continue
                        # candidate lags near file-time prediction, beat-aligned
                        if c.created and a.created:
                            pred = c.created - a.created
                            lag = pred + ((theirs[1] - mine[1] - pred)
                                          % mine[0])
                            if lag - pred > mine[0] / 2:
                                lag -= mine[0]
                            c.offset = a.offset + lag
                            c.method, c.confidence = "beat", 0.45
                            c.notes.append(f"placed by beat phase "
                                           f"({60 / mine[0]:.0f} bpm) + file time")
                            placed_extra = True
                            break
        if placed_extra:
            placed.add(j)
            continue
        # audio fingerprint landmarks, refined by correlation
        if c.has_audio:
            anchors = sorted((clips[i] for i in placed), key=lambda a: -a.duration)
            done_fp = False
            for anchor in anchors[:3]:
                hit = fingerprint_lag(anchor, c)
                if not hit or hit["margin"] < 0.3:
                    continue
                refined = _refine_near(anchor, c, hit["lag_s"])
                if refined:
                    c.offset = anchor.offset + refined["lag_s"]
                    c.method, c.confidence = "fingerprint+audio", 0.8
                    c.notes.append(f"placed by audio fingerprint "
                                   f"({hit['matched']} landmarks), refined by correlation")
                else:
                    c.offset = anchor.offset + hit["lag_s"]
                    c.method, c.confidence = "fingerprint", 0.55
                    c.notes.append(f"placed by audio fingerprint only "
                                   f"({hit['matched']} landmarks) - accurate to about 0.1s")
                done_fp = True
                break
            if done_fp:
                placed.add(j)
                continue
        # visual motion/brightness correlation vs reference
        if c.has_video:
            sr, sc = visual_series(r), visual_series(c)
            hit = _series_best(sr, sc, 5.0, min_overlap_s=5.0)
            if hit and hit[0] > 0.25 and hit[2] > 0.15:
                best_score, best_lag = hit[0], hit[1]
                if True:
                    c.offset, c.method = r.offset + best_lag, "visual"
                    c.confidence = float(min(0.65, best_score))
                    c.notes.append("placed by motion/brightness correlation - "
                                   "verify by eye, accuracy about 0.2s")
                    placed.add(j)
                    continue
            # lip motion vs reference audio envelope
            mouth, env = mouth_series(c), audio_envelope_series(r)
            hit = _series_best(env, mouth, 10.0, min_overlap_s=5.0)
            if hit and hit[0] > 0.2 and hit[2] > 0.15:
                best_score, best_lag = hit[0], hit[1]
                if True:
                    c.offset, c.method = r.offset + best_lag, "lip-motion"
                    c.confidence = float(min(0.6, best_score))
                    c.notes.append("placed by lip motion against reference audio - "
                                   "verify by eye, accuracy about 0.3s")
                    placed.add(j)
                    continue
        if transcript:
            anchors = [clips[i] for i in placed]
            anchors.sort(key=lambda a: -a.duration)
            placed_by_words = False
            for anchor in anchors[:3]:
                hit = transcript_lag(transcribe_words(anchor, progress),
                                     transcribe_words(c, progress))
                if not hit or hit["matched"] < 3 or hit["margin"] < 0.3:
                    continue
                lag = hit["lag_s"]
                refined = _refine_near(anchor, c, lag)
                if refined:
                    c.offset = anchor.offset + refined["lag_s"]
                    c.method = "transcript+audio"
                    c.confidence = float(min(0.95, 0.5 + refined["audio"]))
                    c.notes.append(f"placed by transcript ({hit['matched']} matching "
                                   f"phrases), refined by audio")
                else:
                    c.offset = anchor.offset + lag
                    c.method = "transcript"
                    c.confidence = float(0.35 + 0.4 * hit["score"])
                    c.notes.append(f"placed by transcript only ({hit['matched']} matching "
                                   f"phrases) - accurate to about 0.2s, nudge by eye")
                placed_by_words = True
                break
            if placed_by_words:
                placed.add(j)
                continue
        done_face = False
        if faces and c.has_video:
            sr, sc = face_series(r), face_series(c)
            hit = _series_best(sr, sc, 2.0, min_overlap_s=5.0)
            if hit and hit[0] > 0.15 and hit[2] > 0.15:
                best_score, best_lag = hit[0], hit[1]
                if True:
                    c.offset, c.method = r.offset + best_lag, "face"
                    c.confidence = float(min(0.6, best_score))
                    c.notes.append("placed by face movement only - verify by eye, "
                                   "accuracy is about half a second")
                    done_face = True
        if done_face:
            placed.add(j)
            continue
        # anchor to the placed clip with the closest trustworthy file time
        anchors = [clips[i] for i in placed
                   if clips[i].created_source in ("tag", "filename", "gps")]
        anchor = min(anchors, key=lambda a: abs(c.created - a.created), default=None)
        placed_by_time = False
        if c.created_source in ("tag", "filename", "gps") and anchor is not None:
            cand = anchor.offset + (c.created - anchor.created)
            if -3600 < cand < end + 3600:      # must land near the event
                c.offset, c.method, c.confidence = cand, "filetime", 0.25
                c.notes.append("no usable audio match - placed by file time, verify")
                placed_by_time = True
        if placed_by_time:
            placed.add(j)
            continue
        else:
            c.offset = end
            end += c.duration
            c.method, c.confidence = "appended", 0.0
            c.notes.append("could not sync - appended at end, place manually")
        placed.add(j)

    if transcript:
        for j, i in parent.items():
            if clips[j].margin >= 0.02 and clips[j].confidence >= 0.45:
                continue
            hit = transcript_lag(transcribe_words(clips[i], progress),
                                 transcribe_words(clips[j], progress))
            if hit and hit["matched"] >= 3 and hit["margin"] >= 0.3:
                want = clips[i].offset + hit["lag_s"]
                if abs(want - clips[j].offset) > 0.5:
                    clips[j].notes.append(
                        f"transcript disagrees: speech puts this {want - clips[j].offset:+.1f}s "
                        f"from the audio placement - check which is right")
                else:
                    clips[j].notes.append("transcript confirms this placement")
                    clips[j].confidence = min(0.95, clips[j].confidence + 0.2)

    if drift:
        for j, i in parent.items():
            ppm = measure_drift(clips[i], clips[j], clips[j].offset - clips[i].offset)
            clips[j].drift_ppm = round(ppm, 1)
            if abs(ppm) > 20:
                total = ppm * 1e-6 * clips[j].duration
                clips[j].notes.append(
                    f"clock drift {ppm:+.0f} ppm ({total:+.2f}s over the clip) - "
                    f"speed change of {100 + ppm / 10000:.4f}% in Resolve fixes it")

    for c in clips:      # aux TC: fixed per-camera correction (Avid Aux TC)
        ts = (track_settings or {}).get(c.group, {})
        if ts.get("aux_tc_s"):
            c.offset += float(ts["aux_tc_s"])
            c.notes.append(f"aux TC correction {float(ts['aux_tc_s']):+.3f}s")
    if "flicker" in methods:
        ref_phase = flicker_phase(clips[ref])
        if ref_phase is not None:
            for c in clips:
                if c is clips[ref] or not c.has_video:
                    continue
                ph = flicker_phase(c)
                if ph is not None:
                    delta = (ref_phase - ph + 0.005) % 0.01 - 0.005
                    c.offset += delta
                    c.notes.append(f"mains-flicker refinement {delta * 1000:+.1f} ms")
    if "gccphat" in methods:
        for c in clips:
            if c is clips[ref] or c.label == "unsynced":
                continue
            refined = gcc_phat_refine(c, clips[ref])
            if refined and abs(refined[0]) > 0.001:
                c.offset += refined[0]
                c.notes.append(f"GCC-PHAT refinement {refined[0] * 1000:+.1f} ms")
    if "dtw" in methods:
        for c in clips:
            if c is clips[ref]:
                continue
            points = dtw_drift(c, clips[ref])
            if len(points) >= 3:
                spread = max(p[1] for p in points) - min(p[1] for p in points)
                c.notes.append(f"DTW drift curve {points} "
                               f"(spread {spread * 1000:.0f} ms)")
    if "tdoa" in methods:
        for note in tdoa_notes(clips):
            clips[ref].notes.append(note)
    for c in clips:
        c.label = ("unsynced" if c.method in ("appended", "unplaced") else
                   "uncertain" if c.confidence < 0.45 or
                   c.method not in ("audio", "reference", "locked",
                                    "fingerprint+audio", "transcript+audio")
                   else "synced")
    shift = -min(c.offset for c in clips)
    for c in clips:
        c.offset += shift
        if c.method == "audio" and (c.confidence < 0.45 or c.margin < 0.02):
            c.notes.append("low confidence - spot-check this sync")
    return clips


def waveform_peaks(clip, per_sec=20):
    """Max-abs peaks at per_sec, for the verify UI. Cached."""
    if clip._peaks is not None:
        return clip._peaks
    clip._peaks = []
    if not clip.has_audio:
        return clip._peaks
    proc = subprocess.run(
        ["ffmpeg", "-v", "quiet", "-i", clip.path, "-vn", "-ac", "1",
         "-ar", str(SR), "-f", "s16le", "-"], capture_output=True, timeout=3600)
    raw = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768
    step = SR // per_sec
    n = len(raw) // step
    if n:
        clip._peaks = np.abs(raw[:n * step].reshape(n, step)).max(axis=1).round(3).tolist()
    return clip._peaks



def _natural_key(name):
    return [int(t) if t.isdigit() else t.lower()
            for t in re.split(r"(\d+)", name)]


def camera_signature(c):
    """Same-camera identity: device metadata, else filename pattern + format."""
    if not c.has_video:
        return ("audio", c.camera or "recorder")
    prefix = re.sub(r"[\d_-]+$", "", Path(c.name).stem)
    # GoPro chapters GX010123/GX020123 are one recording: normalise chapter
    prefix = re.sub(r"^(G[HX])\d\d$", r"\1", prefix)
    return (c.camera or prefix, c.width, c.height, round(c.fps, 2), c.codec)


def assign_rows(clips):
    """One row per camera; overlapping same-camera clips split to extra rows.

    Clips sorted by timestamp, then filename. A clip joins the first row of
    its camera that is free at its start time (interval packing), so
    sequential clips from one camera share a row and simultaneous clips
    from two identical cameras never collide on one row.
    """
    groups = {}
    for c in clips:
        groups.setdefault(c.group, []).append(c)
    for group, gclips in groups.items():
        gclips.sort(key=lambda c: (c.created, _natural_key(c.name)))
        rows = []          # list of (row_name, last_end_offset)
        for c in sorted(gclips, key=lambda c: (c.offset, c.created,
                                               _natural_key(c.name))):
            tol = 1.0 / (c.fps or 25.0)
            for i, (row_name, last_end) in enumerate(rows):
                if c.offset >= last_end - tol:
                    c.row = row_name
                    rows[i] = (row_name, max(last_end, c.offset + visible_dur(c)))
                    break
            else:
                row_name = group if not rows else f"{group}-{len(rows) + 1}"
                while row_name in {r for r, _ in rows} or \
                        (rows and row_name in groups):
                    row_name += "-2"
                c.row = row_name
                rows.append((row_name, c.offset + visible_dur(c)))
    return clips


def _fps_fraction(fps):
    from fractions import Fraction
    for exact, frac in [(23.976, Fraction(24000, 1001)),
                        (29.97, Fraction(30000, 1001)),
                        (47.952, Fraction(48000, 1001)),
                        (59.94, Fraction(60000, 1001))]:
        if abs(fps - exact) < 0.02:
            return frac
    return Fraction(fps).limit_denominator(1001)


def _rational_time(seconds, fps):
    from fractions import Fraction
    frames = int(round((seconds if math.isfinite(seconds) else 0) * fps))
    f = Fraction(frames, 1) / _fps_fraction(fps)
    return f"{f.numerator}/{f.denominator}s" if f.denominator != 1 else f"{f.numerator}s"


def export_fcpxml_multicam(clips, out_path, fps=None, name="SyncingFeeling Multicam",
                           storyline=False, replaced_compounds=False,
                           label_mode="colour"):
    """True multicam clip for Resolve: one mc-clip, one angle per camera row.

    Video angles live inside the multicam; recorder audio rides as a
    connected clip under it, which keeps Resolve from slicing the audio
    track at every angle switch. Import via File > Import > Timeline.
    """
    if fps is None:
        vids = [c.fps for c in clips if c.has_video and c.fps]
        fps = sorted(vids)[len(vids) // 2] if vids else 25.0
    fps, tb, ntsc = _rate(fps)
    T = lambda s: _rational_time(s, fps)
    total = max(c.offset + visible_dur(c) for c in clips)
    width = max((c.width for c in clips if c.has_video), default=1920)
    height = max((c.height for c in clips if c.has_video), default=1080)
    rows = []
    for c in clips:
        if c.row not in rows:
            rows.append(c.row)
    rows.sort(key=lambda r: (not any(c.has_video for c in clips if c.row == r),
                             -sum(c.duration for c in clips if c.row == r)))
    video_rows = [r for r in rows if any(c.has_video for c in clips if c.row == r)]
    audio_rows = [r for r in rows if r not in video_rows]

    root = ET.Element("fcpxml", {"version": "1.9"})
    resources = _sub(root, "resources")
    from fractions import Fraction
    fd = Fraction(1, 1) / _fps_fraction(fps)
    _sub(resources, "format", id="r1", name=f"SyncingFeeling {fps:g}p",
         frameDuration=f"{fd.numerator}/{fd.denominator}s",
         width=str(width), height=str(height))
    asset_ids, fmt_ids = {}, {"r1": (width, height)}
    for i, c in enumerate(clips):
        aid = f"a{i + 1}"
        asset_ids[c.path] = aid
        fid = "r1"
        if c.has_video and (c.width, c.height) != (width, height):
            fid = f"r{len(fmt_ids) + 1}"
            if (c.width, c.height) not in fmt_ids.values():
                fmt_ids[fid] = (c.width, c.height)
                _sub(resources, "format", id=fid, name=f"{c.width}x{c.height}",
                     frameDuration=f"{fd.numerator}/{fd.denominator}s",
                     width=str(c.width), height=str(c.height))
            else:
                fid = next(k for k, v in fmt_ids.items()
                           if v == (c.width, c.height))
        asset = _sub(resources, "asset", id=aid, name=c.name,
             start=T(c.tc_seconds if c.tc_seconds >= 0 else 0),
             duration=T(c.duration), hasVideo="1" if c.has_video else "0",
             hasAudio="1" if c.has_audio else "0", format=fid,
             audioSources="1" if c.has_audio else "0",
             audioChannels=str(c.channels or 0),
             audioRate=str(c.samplerate or 48000))
        # FCPXML 1.10: Resolve reads media-rep, ignores asset src
        _sub(asset, "media-rep", kind="original-media",
             src=Path(c.path).resolve().as_uri())
    media = _sub(resources, "media", id="mc1", name=name)
    multicam = _sub(media, "multicam", format="r1")
    angle_ids = {}
    for ai, row in enumerate(video_rows):
        angle_ids[row] = f"angle{ai + 1}"
        angle = _sub(multicam, "mc-angle", name=row, angleID=angle_ids[row])
        cursor = 0.0
        for c in sorted([c for c in clips if c.row == row and c.has_video],
                        key=lambda c: (c.offset, c.created, _natural_key(c.name))):
            if c.offset > cursor + 0.001:
                _sub(angle, "gap", name="Gap", offset=T(cursor),
                     duration=T(c.offset - cursor))
            _sub(angle, "asset-clip", name=c.name, ref=asset_ids[c.path],
                 offset=T(c.offset), start=T((c.tc_seconds if c.tc_seconds >= 0 else 0) + c.trim_in),
                 duration=T(visible_dur(c)),
                 enabled="0" if c.disabled else "1",
                 srcEnable="all" if not audio_rows else "video")
            cursor = max(cursor, c.offset + visible_dur(c))
        if cursor < total - 0.001:
            _sub(angle, "gap", name="Gap", offset=T(cursor),
                 duration=T(total - cursor))

    if replaced_compounds:
        recorders = [c for c in clips if not c.has_video and c.has_audio]
        comp_of = {}
        for ci, c in enumerate([c for c in clips if c.has_video]):
            comp_of[c.path] = f"cmp{ci + 1}"
            comp_media = _sub(resources, "media", id=f"cmp{ci + 1}",
                              name=Path(c.name).stem + " good-audio")
            comp_seq = _sub(comp_media, "sequence", format="r1",
                            duration=T(visible_dur(c)), tcStart="0s",
                            tcFormat="NDF", audioLayout="stereo",
                            audioRate="48k")
            comp_spine = _sub(comp_seq, "spine")
            ac = _sub(comp_spine, "asset-clip", name=c.name,
                      ref=asset_ids[c.path], offset="0s", start=T(c.trim_in),
                      duration=T(visible_dur(c)), srcEnable="video")
            if recorders:
                def _ov(r):
                    return max(0.0, min(r.offset + visible_dur(r),
                                        c.offset + visible_dur(c)) -
                               max(r.offset, c.offset))
                rec = max(recorders, key=_ov)
                if _ov(rec) > 0:
                    start_in = max(0.0, c.offset - rec.offset) + rec.trim_in
                    _sub(ac, "asset-clip", name=rec.name,
                         ref=asset_ids[rec.path], lane="-1",
                         offset="0s", start=T(start_in),
                         duration=T(min(visible_dur(c), _ov(rec))),
                         srcEnable="audio", role="dialogue")
        # point angle clips at their compounds so they are actually used
        for angle in multicam.iter("mc-angle"):
            for ac_el in angle.iter("asset-clip"):
                for c in clips:
                    if asset_ids.get(c.path) == ac_el.get("ref") \
                            and c.path in comp_of:
                        ac_el.set("ref", comp_of[c.path])
                        ac_el.set("start", "0s")
                        ac_el.set("srcEnable", "all")
    library = _sub(root, "library")
    event = _sub(library, "event", name=name)
    project = _sub(event, "project", name=name)
    sequence = _sub(project, "sequence", format="r1", duration=T(total),
                    tcStart="0s", tcFormat="NDF", audioLayout="stereo",
                    audioRate="48k")
    spine = _sub(sequence, "spine")
    if storyline:
        spine = _sub(spine, "storyline", lane="1")
    mc = _sub(spine, "mc-clip", ref="mc1", name=name, offset="0s",
              start="0s", duration=T(total),
              srcEnable="video" if audio_rows else "all")
    for ai, row in enumerate(video_rows):
        _sub(mc, "mc-source", angleID=angle_ids[row],
             srcEnable="video" if ai == 0 else "none")
    # recorder audio as connected clips, one lane per audio row
    for lane, row in enumerate(audio_rows, start=1):
        for c in sorted([c for c in clips if c.row == row],
                        key=lambda c: c.offset):
            _sub(mc, "asset-clip", name=c.name, ref=asset_ids[c.path],
                 lane=str(-lane), offset=T(c.offset), start=T((c.tc_seconds if c.tc_seconds >= 0 else 0) + c.trim_in),
                 duration=T(visible_dur(c)), srcEnable="audio",
                 enabled="0" if c.disabled else "1",
                 role="dialogue")
    ET.indent(root, space="  ")
    Path(out_path).write_bytes(
        b'<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n' +
        ET.tostring(root, encoding="utf-8"))
    return fps


# ---------------------------------------------------------------- transcode
SILLY_CODECS = {"vp9", "vp8", "av1", "mpeg2video", "wmv3", "msmpeg4v3",
                "mjpeg", "flv1", "theora", "rv40"}
SILLY_CONTAINERS = {".mkv", ".avi", ".wmv", ".flv", ".webm",
                    ".mts", ".m2ts", ".ts", ".m2t", ".tod", ".mod"}  # AVCHD MPEG-TS
SILLY_AUDIO = {"opus", "vorbis", "wmav2", "mp2"}


def format_issues(c, timeline_fps=None):
    """Resolve-hostile format problems, in plain words."""
    issues = []
    if c.has_video:
        if c.codec in SILLY_CODECS:
            issues.append(f"{c.codec} video (Resolve-unfriendly codec)")
        if Path(c.path).suffix.lower() in SILLY_CONTAINERS:
            issues.append(f"{Path(c.path).suffix} container")
        if c.codec == "hevc" and "422" in c.pix_fmt and "10" in c.pix_fmt:
            issues.append("10-bit 4:2:2 HEVC (not in free Resolve)")
        if c.vfr:
            issues.append("variable frame rate")
        if c.interlaced:
            issues.append("interlaced (AVCHD 1080i)")
        if timeline_fps and c.fps and abs(c.fps - timeline_fps) > 0.01:
            issues.append(f"{c.fps:g} fps in a {timeline_fps:g} fps timeline")
    if c.acodec in SILLY_AUDIO:
        issues.append(f"{c.acodec} audio")
    if c.channels > 2:
        issues.append(f"{c.channels}-channel audio (check wave source)")
    return issues


def transcode_clip(c, out_dir, target_fps=None, progress=log):
    """Copy in output/transcoded/<row>/; original untouched.

    Rewrap preferred: if the video codec itself is Resolve-friendly
    (AVCHD H.264 in MTS is the classic case) and no fps fix is needed,
    stream-copy video into MOV, audio to PCM. Seconds, lossless.
    Full ProRes 422 LT transcode only for silly codecs or fps fixes
    (fps conversion keeps duration, so sync offsets stay valid).
    Returns (path, mode) or None.
    """
    dest_dir = Path(out_dir) / "transcoded" / re.sub(r"[^\w.-]+", "_", c.row or c.group)
    dest_dir.mkdir(parents=True, exist_ok=True)
    needs_transcode = (c.vfr or c.interlaced or
                       (c.codec == "hevc" and "422" in c.pix_fmt
                        and "10" in c.pix_fmt))
    rewrap = (c.codec in ("h264", "hevc", "prores", "dnxhd", "mpeg4")
              and not target_fps and not needs_transcode)
    mode = "rewrap" if rewrap else "transcode"
    dest = hashed_dest(dest_dir, c, ".mov", f"{mode}|{target_fps}")
    if dest.exists() and dest.stat().st_size > 0 and probe(dest):
        progress(f"  {mode} exists, reusing {dest.name}")
    else:
        dest.unlink(missing_ok=True)
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", c.path,
               "-map", "0:v:0", "-map", "0:a?"]
        if rewrap:
            cmd += ["-c:v", "copy", "-c:a", "pcm_s16le"]
            if c.codec == "hevc":
                cmd += ["-tag:v", "hvc1"]
        else:
            vf = []
            if c.interlaced:
                vf.append("yadif=1")      # 1080i -> 50p, keeps motion
            if target_fps:
                vf.append(f"fps={target_fps:g}")
            if vf:
                cmd += ["-vf", ",".join(vf)]
            cmd += ["-c:v", "prores_ks", "-profile:v", "1",
                    "-pix_fmt", "yuv422p10le", "-c:a", "pcm_s16le"]
        if c.created:
            cmd += ["-metadata", "creation_time=" +
                    datetime.fromtimestamp(c.created, timezone.utc).strftime(
                        "%Y-%m-%dT%H:%M:%SZ")]
        cmd += ["{OUT}"]
        progress(f"  {mode} {c.name} -> {dest}"
                 + (f" at {target_fps:g} fps" if target_fps and not rewrap else ""))
        if atomic_ffmpeg(cmd, dest) is None or not probe(dest):
            progress(f"  {mode} FAILED for {c.name}")
            return None
    c.original_path = c.path
    c.path = str(dest)
    c.name = dest.name
    if not rewrap:
        c.codec = "prores"
        if c.interlaced:
            c.fps = (c.fps or 25) * 2   # yadif=1 doubles field rate
        c.interlaced = False
        if target_fps:
            c.fps = target_fps
        c.vfr = False
    return dest, mode


# ---------------------------------------------------------------- export
def _rate(fps):
    if not fps or not math.isfinite(fps) or fps <= 0:
        fps = 25.0
    for exact, tb, ntsc in [(24000/1001, 24, True), (30000/1001, 30, True),
                            (48000/1001, 48, True), (60000/1001, 60, True)]:
        if abs(fps - exact) < 0.02:
            return exact, tb, ntsc
    tb = int(round(fps))
    return float(tb), tb, False


def _sub(parent, tag, text=None, **attrib):
    el = ET.SubElement(parent, tag,
                       {k: xml_clean(v) for k, v in attrib.items()})
    if text is not None:
        el.text = xml_clean(text)
    return el


def _rate_el(parent, tb, ntsc):
    r = _sub(parent, "rate")
    _sub(r, "timebase", tb)
    _sub(r, "ntsc", "TRUE" if ntsc else "FALSE")


def export_xml(clips, out_path, fps=None, name="SyncingFeeling", correct_drift=False,
               label_mode="colour", name_prefix="", replace_audio=False,
               metadata=False):
    if fps is None:
        vids = [c.fps for c in clips if c.has_video and c.fps]
        fps = sorted(vids)[len(vids) // 2] if vids else 25.0
    fps, tb, ntsc = _rate(fps)
    F = lambda s: int(round((s if math.isfinite(s) else 0) * fps))           # seconds -> frames
    groups = []
    for c in clips:
        if c.row not in groups:
            groups.append(c.row)
    # video groups first (longest total first), audio-only groups last
    groups.sort(key=lambda g: (not any(c.has_video for c in clips if c.row == g),
                               -sum(c.duration for c in clips if c.row == g)))
    total = F(max(c.offset + visible_dur(c) for c in clips))
    width = max((c.width for c in clips if c.has_video), default=1920)
    height = max((c.height for c in clips if c.has_video), default=1080)

    xmeml = ET.Element("xmeml", {"version": "5"})
    seq = _sub(xmeml, "sequence", id="sequence-1")
    _sub(seq, "name", name)
    _sub(seq, "duration", total)
    _rate_el(seq, tb, ntsc)
    _sub(seq, "in", -1); _sub(seq, "out", -1)
    tc = _sub(seq, "timecode")
    _rate_el(tc, tb, ntsc)
    _sub(tc, "string", "00:00:00:00"); _sub(tc, "frame", 0)
    _sub(tc, "displayformat", "DF" if ntsc and tb == 30 else "NDF")
    media = _sub(seq, "media")

    file_ids = {c.path: f"file-{i + 1}" for i, c in enumerate(clips)}
    clip_ids = {}
    clip_els = {}
    defined_files = set()
    counter = [0]

    def clipitem(track, c, mediatype, channel=1):
        counter[0] += 1
        cid = f"clipitem-{counter[0]}"
        ci = _sub(track, "clipitem", id=cid)
        _sub(ci, "masterclipid", f"masterclip-{file_ids[c.path].split('-')[1]}")
        disp = c.name
        if label_mode == "name" and c.label:
            disp = f"{c.label.upper()}-{disp}"
        if name_prefix:
            disp = name_prefix + disp
        _sub(ci, "name", disp)
        _sub(ci, "enabled", "FALSE" if (c.disabled or
             (label_mode == "disable" and c.label == "unsynced")) else "TRUE")
        if label_mode == "colour" and c.label:
            lab = _sub(ci, "labels")
            _sub(lab, "label2", {"synced": "Iris", "uncertain": "Yellow",
                                 "unsynced": "Red"}.get(c.label, ""))
        if metadata and c.tags:
            for k, v in list(c.tags.items())[:12]:
                _sub(ci, "comments", f"{k}={v}")
        _sub(ci, "duration", F(c.duration))
        _rate_el(ci, tb, ntsc)
        dur_tl = visible_dur(c)
        if correct_drift and abs(c.drift_ppm) > 20:
            dur_tl = visible_dur(c) / (1 + c.drift_ppm / 1e6)
        _sub(ci, "start", F(c.offset))
        _sub(ci, "end", F(c.offset) + F(dur_tl))
        _sub(ci, "in", F(c.trim_in))
        _sub(ci, "out", F(c.trim_in) + F(visible_dur(c)))
        if c.path not in defined_files:
            defined_files.add(c.path)
            f = _sub(ci, "file", id=file_ids[c.path])
            _sub(f, "name", c.name)
            _sub(f, "pathurl", Path(c.path).resolve().as_uri())
            _rate_el(f, tb, ntsc)
            _sub(f, "duration", F(c.duration))
            fm = _sub(f, "media")
            if c.has_video:
                fv = _sub(fm, "video")
                sc = _sub(fv, "samplecharacteristics")
                _rate_el(sc, tb, ntsc)
                _sub(sc, "width", c.width); _sub(sc, "height", c.height)
                _sub(sc, "anamorphic", "FALSE")
                _sub(sc, "pixelaspectratio", "square")
                _sub(sc, "fielddominance", "none")
            if c.has_audio:
                fa = _sub(fm, "audio")
                sc = _sub(fa, "samplecharacteristics")
                _sub(sc, "depth", 16)
                _sub(sc, "samplerate", c.samplerate or 48000)
                _sub(fa, "channelcount", c.channels or 2)
        else:
            _sub(ci, "file", id=file_ids[c.path])
        st = _sub(ci, "sourcetrack")
        _sub(st, "mediatype", mediatype)
        _sub(st, "trackindex", channel)
        _sub(ci, "compositemode", "normal")
        if correct_drift and abs(c.drift_ppm) > 20:
            filt = _sub(ci, "filter")
            eff = _sub(filt, "effect")
            _sub(eff, "name", "Time Remap")
            _sub(eff, "effectid", "timeremap")
            _sub(eff, "effecttype", "motion")
            _sub(eff, "mediatype", mediatype)
            par = _sub(eff, "parameter")
            _sub(par, "parameterid", "speed")
            _sub(par, "name", "speed")
            _sub(par, "valuemin", 0)
            _sub(par, "valuemax", 1000)
            _sub(par, "value", f"{100 * (1 + c.drift_ppm / 1e6):.4f}")
        clip_els[cid] = ci
        return cid

    # video tracks
    video = _sub(media, "video")
    fmt = _sub(video, "format")
    sc = _sub(fmt, "samplecharacteristics")
    _rate_el(sc, tb, ntsc)
    _sub(sc, "width", width); _sub(sc, "height", height)
    _sub(sc, "anamorphic", "FALSE"); _sub(sc, "pixelaspectratio", "square")
    _sub(sc, "fielddominance", "none")
    vtrack_of = {}
    for g in groups:
        gclips = sorted([c for c in clips if c.row == g and c.has_video],
                        key=lambda c: c.offset)
        if not gclips:
            continue
        track = _sub(video, "track")
        vtrack_of[g] = len(vtrack_of) + 1
        for c in gclips:
            clip_ids[(c.path, "video")] = clipitem(track, c, "video")
        _sub(track, "enabled", "TRUE"); _sub(track, "locked", "FALSE")

    # audio tracks: one per group, stereo as paired channel clipitems
    audio = _sub(media, "audio")
    _sub(audio, "numOutputChannels", 2)
    fmt = _sub(audio, "format")
    sc = _sub(fmt, "samplecharacteristics")
    _sub(sc, "depth", 16); _sub(sc, "samplerate", 48000)
    atrack_of = {}
    recorders = [c for c in clips if not c.has_video and c.has_audio]
    for g in groups:
        gclips = sorted([c for c in clips if c.row == g and c.has_audio],
                        key=lambda c: c.offset)
        if not gclips:
            continue
        track = _sub(audio, "track")
        atrack_of[g] = len(atrack_of) + 1
        for c in gclips:
            src = c
            if replace_audio and c.has_video and recorders:
                def _ov(r):
                    return max(0.0, min(r.offset + visible_dur(r),
                                        c.offset + visible_dur(c)) -
                               max(r.offset, c.offset))
                rec = max(recorders, key=_ov)
                if _ov(rec) > 0:
                    import copy as _copy
                    src = _copy.copy(rec)
                    src.offset = c.offset
                    src.trim_in = rec.trim_in + max(0.0, c.offset - rec.offset)
                    src.trim_out = src.trim_in + min(visible_dur(c), _ov(rec))
                    src.name = rec.name
                    src.label, src.disabled = c.label, c.disabled
            for ch in range(1, (src.channels or 1) + 1):
                clip_ids[(c.path, f"audio{ch}")] = clipitem(track, src, "audio", ch)
        _sub(track, "enabled", "TRUE"); _sub(track, "locked", "FALSE")

    by_path = {}
    for (path, kind), cid in clip_ids.items():
        by_path.setdefault(path, []).append((kind, cid))
    for path, items in by_path.items():
        if len(items) < 2:
            continue
        for kind, cid in items:
            el = clip_els.get(cid)
            if el is None:
                continue
            for kind2, cid2 in items:
                link = _sub(el, "link")
                _sub(link, "linkclipref", cid2)
                _sub(link, "mediatype",
                     "video" if kind2 == "video" else "audio")
                _sub(link, "trackindex", 1)
                _sub(link, "clipindex", 1)
    # markers for anything a human should look at
    for c in clips:
        if c.notes:
            mk = _sub(seq, "marker")
            _sub(mk, "name", f"CHECK: {c.name}")
            _sub(mk, "comment", "; ".join(c.notes))
            _sub(mk, "in", F(c.offset)); _sub(mk, "out", F(c.offset) + 1)

    ET.indent(xmeml, space="  ")
    Path(out_path).write_bytes(
        b'<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE xmeml>\n' +
        ET.tostring(xmeml, encoding="utf-8"))
    return fps


def write_reports(clips, out_dir, stem="syncingfeeling"):
    out_dir = Path(out_dir)
    rows = [c.public() for c in sorted(clips, key=lambda c: (c.group, c.offset))]
    (out_dir / f"{stem}-report.json").write_text(json.dumps(rows, indent=2, allow_nan=False, default=str))
    with open(out_dir / f"{stem}-report.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "row", "camera", "file", "offset_s", "duration_s", "method",
                    "confidence", "margin", "drift_ppm", "created_source", "notes"])
        def _csv(v):
            v = str(v)
            return "'" + v if v[:1] in ("=", "+", "-", "@", "\t", "\r") else v
        for c in sorted(clips, key=lambda c: (c.group, c.offset)):
            w.writerow([_csv(c.group), _csv(c.row), _csv(c.camera), _csv(c.name), f"{c.offset:.3f}", f"{c.duration:.3f}",
                        c.method, f"{c.confidence:.2f}", f"{c.margin:.3f}",
                        c.drift_ppm, c.created_source, "; ".join(c.notes)])



# ---------------------------------------------------------------- shaping
def shape_timeline(clips, remove_common_gaps=False, trim_recorder=False,
                   trim_heads_tails=0.0, delete_short=0.0, progress=log):
    """Post-sync shaping. Mutates offsets/trims, drops very short clips.

    Returns (clips, segments) where segments maps old time -> new time for
    gap removal. Exporters use clip.offset/trim_in/trim_out directly.
    """
    kept = [c for c in clips if not (delete_short and c.duration < delete_short
                                      and c.label != "synced")]
    clips = kept or clips
    if trim_heads_tails:
        for c in clips:
            t = min(trim_heads_tails, max(0.0, visible_dur(c) / 2 - 0.01))
            if t <= 0:
                continue
            c.trim_in += t
            c.offset += t
            c.trim_out = (c.trim_out or c.duration) - t
    if trim_recorder:
        vids = [c for c in clips if c.has_video]
        if vids:
            lo = min(c.offset for c in vids)
            hi = max(c.offset + visible_dur(c) for c in vids)
            for c in clips:
                if not c.has_video:
                    head = max(0.0, lo - c.offset)
                    tail = max(0.0, c.offset + visible_dur(c) - hi)
                    if head:
                        c.trim_in += head
                        c.offset += head
                    if tail:
                        c.trim_out = (c.trim_out or c.duration) - tail
    if remove_common_gaps:
        # intervals where at least one clip exists; collapse the rest
        ivs = sorted((c.offset, c.offset + visible_dur(c)) for c in clips)
        merged = []
        for a, b in ivs:
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        shift, cuts = 0.0, []
        for (a0, b0), (a1, b1) in zip(merged, merged[1:]):
            if a1 - b0 > 1.0:
                cuts.append((b0, a1, shift + (a1 - b0)))
                shift += a1 - b0
        for c in clips:
            c.offset -= sum(g for _, end, g in
                            [(0, e, e - s) for s, e, _ in cuts] if c.offset >= end)
        if cuts:
            progress(f"Removed {len(cuts)} common gap(s), "
                     f"{sum(e - s for s, e, _ in cuts):.0f}s total")
    return clips


def apply_unsynced_placement(clips, mode="keep"):
    """keep | end | remove | order-only. Returns clips to export."""
    if mode == "remove":
        return [c for c in clips if c.label != "unsynced"]
    if mode == "end":
        end = max((c.offset + c.duration for c in clips
                   if c.label != "unsynced"), default=0)
        for c in sorted([c for c in clips if c.label == "unsynced"],
                        key=lambda c: (c.created, c.name)):
            c.offset = end
            end += c.duration
    elif mode == "order-only":
        # place unsynced in chronology between synced neighbours of same row
        for c in [c for c in clips if c.label == "unsynced"]:
            before = [x for x in clips if x.row == c.row and x is not c
                      and x.created < c.created and x.label != "unsynced"]
            if before:
                b = max(before, key=lambda x: x.created)
                c.offset = b.offset + b.duration
    return clips


def mark_takes(clips):
    """Takes mode: overlapping same-group clips are takes of one performance."""
    by_group = {}
    for c in clips:
        by_group.setdefault(c.group, []).append(c)
    for g, cs in by_group.items():
        cs.sort(key=lambda c: c.offset)
        take = 0
        end = -1e18
        for c in cs:
            if c.offset < end - 0.5:
                take += 1
            c.take = take + 1
            end = max(end, c.offset + c.duration)
    return clips


def join_spanned(clips, out_dir, progress=log):
    """Join GoPro/part chapters into one file (stream copy) before sync."""
    groups = detect_spanned(clips)
    if not groups:
        return clips
    dest_dir = Path(out_dir) / "joined"
    dest_dir.mkdir(parents=True, exist_ok=True)
    drop = set()
    for key, parts in groups.items():
        first = parts[0]
        sig = "|".join(p.path for p in parts)
        dest = hashed_dest(dest_dir, first, "-joined" + Path(first.name).suffix, sig)
        expect = sum(p.duration for p in parts)
        ok = dest.exists() and probe(dest) and \
            abs(probe(dest).duration - expect) < max(2.0, expect * 0.05)
        if not ok:
            dest.unlink(missing_ok=True)
            listing = dest_dir / (dest.stem + ".txt")
            listing.write_text("".join(
                "file '" + p.path.replace("'", "'\\''") + "'\n" for p in parts))
            made = atomic_ffmpeg(
                ["ffmpeg", "-y", "-v", "quiet", "-f", "concat", "-safe", "0",
                 "-i", str(listing), "-c", "copy", "{OUT}"], dest)
            listing.unlink(missing_ok=True)
            if made is None or not probe(dest) or \
                    abs(probe(dest).duration - expect) > max(2.0, expect * 0.05):
                progress(f"Spanned join failed for {first.name}, keeping parts")
                dest.unlink(missing_ok=True)
                continue
        joined = probe(dest)
        if not joined:
            continue
        joined.group, joined.row = first.group, first.row
        joined.created, joined.created_source = first.created, first.created_source
        joined.camera = first.camera
        joined.spanned = [p.name for p in parts]
        joined.notes.append(f"joined {len(parts)} spanned chapters: "
                            + ", ".join(joined.spanned))
        progress(f"Joined {len(parts)} spanned parts -> {dest.name}")
        clips[clips.index(first)] = joined
        drop.update(id(p) for p in parts[1:])
    return [c for c in clips if id(c) not in drop]


# ---------------------------------------------------------------- baked media
def render_drift_audio(c, out_dir, progress=log):
    """Pitch-preserving drift-corrected WAV (PluralEyes-style A/B-able)."""
    if abs(c.drift_ppm) <= 20:
        return None
    dest_dir = Path(out_dir) / "drift-corrected"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = hashed_dest(dest_dir, c, "-drift.wav", f"{c.drift_ppm:.1f}")
    if not (dest.exists() and probe(dest)):
        dest.unlink(missing_ok=True)
        tempo = 1 + c.drift_ppm / 1e6
        if atomic_ffmpeg(["ffmpeg", "-y", "-v", "quiet", "-i", c.path, "-vn",
                          "-af", f"atempo={tempo:.6f}", "-c:a", "pcm_s16le",
                          "{OUT}"], dest) is None:
            progress(f"Drift render failed for {c.name}")
            return None
    return dest


def bake_media(clips, out_dir, progress=log):
    """Video copies with recorder audio married in + trimmed audio files.

    PluralEyes Media Files export. Video stream-copied, audio from the
    longest overlapping recorder clip, trimmed to each video clip.
    """
    dest_dir = Path(out_dir) / "baked"
    dest_dir.mkdir(parents=True, exist_ok=True)
    recorders = [c for c in clips if not c.has_video and c.has_audio]
    made = []
    for c in clips:
        if not c.has_video:
            continue
        def _ov(r):
            return max(0.0, min(r.offset + visible_dur(r),
                                c.offset + visible_dur(c)) -
                       max(r.offset, c.offset))
        rec = max(recorders, key=_ov, default=None)
        if rec is None or _ov(rec) <= 0:
            continue
        start_in_rec = c.offset - rec.offset + rec.trim_in
        dest = hashed_dest(dest_dir, c, "-good-audio.mov",
                           f"{rec.path}|{start_in_rec:.3f}")
        if not (dest.exists() and probe(dest)):
            cmd = ["ffmpeg", "-y", "-v", "quiet", "-i", c.path]
            if start_in_rec >= 0:
                cmd += ["-ss", f"{start_in_rec:.3f}", "-i", rec.path]
            else:
                cmd += ["-i", rec.path, "-af",
                        f"adelay={int(-start_in_rec * 1000)}:all=1"]
            cmd += ["-map", "0:v", "-map", "1:a", "-c:v", "copy",
                    "-c:a", "pcm_s16le", "-t", f"{visible_dur(c):.3f}",
                    "-shortest", "{OUT}"]
            if atomic_ffmpeg(cmd, dest) is None:
                progress(f"Bake failed for {c.name}")
                continue
        made.append(dest)
        wav = hashed_dest(dest_dir, c, "-audio.wav",
                          f"{rec.path}|{start_in_rec:.3f}")
        if start_in_rec >= 0:
            if atomic_ffmpeg(
                    ["ffmpeg", "-y", "-v", "quiet", "-ss", f"{start_in_rec:.3f}",
                     "-i", rec.path, "-t", f"{visible_dur(c):.3f}",
                     "-c:a", "pcm_s16le", "{OUT}"], wav) is not None:
                made.append(wav)
    progress(f"Baked {len(made)} media file(s) -> {dest_dir}")
    return made


# ---------------------------------------------------------------- AAF
def export_aaf(clips, out_path, fps=None, name="SyncingFeeling", progress=log):
    """AAF composition, one timeline slot per row, linked source media.

    Uses pyaaf2. Resolve rates AAF best for round-trip. Best-effort:
    verify on import; XML exports remain the fallback.
    """
    try:
        import aaf2
        from aaf2 import mobid
    except ImportError:
        progress("AAF export needs pyaaf2 (pip install pyaaf2) - skipped")
        return None
    if fps is None:
        vids = [c.fps for c in clips if c.has_video and c.fps]
        fps = sorted(vids)[len(vids) // 2] if vids else 25.0
    fps, tb, ntsc = _rate(fps)
    fr = _fps_fraction(fps)
    edit_rate = f"{fr.numerator}/{fr.denominator}"
    F = lambda s: int(round((s if math.isfinite(s) else 0) * fps))
    rows = []
    for c in clips:
        if c.row not in rows:
            rows.append(c.row)
    with aaf2.open(str(out_path), "w") as f:
        comp = f.create.CompositionMob(name)
        comp.usage = "Usage_TopLevel"
        f.content.mobs.append(comp)
        src_mobs = {}
        def source_mob(c):
            if c.path in src_mobs:
                return src_mobs[c.path]
            src = f.create.SourceMob(c.name)
            desc = f.create.ImportDescriptor()
            desc.locator.append(f.create.NetworkLocator(
                Path(c.path).resolve().as_uri()))
            src.descriptor = desc
            f.content.mobs.append(src)
            slots = {}
            for kind in ("picture", "sound"):
                if (kind == "picture") == bool(c.has_video) or c.has_audio:
                    sl = src.create_timeline_slot(edit_rate)
                    sl.segment = f.create.Sequence(kind)
                    slots[kind] = sl.slot_id
            src_mobs[c.path] = (src, slots)
            return src_mobs[c.path]
        for ri, row in enumerate(rows):
            row_clips = sorted([c for c in clips if c.row == row],
                               key=lambda c: c.offset)
            for kind in ("picture", "sound"):
                kind_clips = [c for c in row_clips
                              if (kind == "picture" and c.has_video)
                              or (kind == "sound" and c.has_audio)]
                if not kind_clips:
                    continue
                # split overlaps onto extra slots so nothing shifts
                lanes = []
                for c in kind_clips:
                    for lane in lanes:
                        if c.offset >= lane[-1].offset + visible_dur(lane[-1]) - 1e-6:
                            lane.append(c)
                            break
                    else:
                        lanes.append([c])
                for li, lane in enumerate(lanes):
                    slot = comp.create_timeline_slot(edit_rate)
                    slot.name = row + (f" {kind}" if li == 0 else f" {kind}{li+1}")
                    seq = f.create.Sequence(kind)
                    slot.segment = seq
                    pos = 0
                    for c in lane:
                        start, dur = F(c.offset), max(1, F(visible_dur(c)))
                        if start > pos:
                            seq.components.append(f.create.Filler(kind, start - pos))
                        src, slots = source_mob(c)
                        seq.components.append(f.create.SourceClip(
                            start=F(c.trim_in), length=dur, mob_id=src.mob_id,
                            slot_id=slots.get(kind, 1), media_kind=kind))
                        pos = start + dur
    progress(f"AAF -> {out_path}")
    return out_path


def import_aaf(path, progress=log):
    """Read an AAF composition into Clips (tracks, trims, locked flags)."""
    import aaf2
    clips = []
    with aaf2.open(str(path), "r") as f:
        for mob in f.content.compositionmobs():
            for slot in mob.slots:
                seg = slot.segment
                comps = getattr(seg, "components", [seg])
                pos = 0
                rate = float(slot.edit_rate) if slot.edit_rate else 25.0
                for comp in comps:
                    dur = comp.length / rate
                    if type(comp).__name__ == "SourceClip" and comp.mob:
                        name = comp.mob.name or "clip"
                        loc = ""
                        desc = getattr(comp.mob, "descriptor", None)
                        if desc is not None:
                            for l in getattr(desc, "locator", []) or []:
                                loc = l["URLString"].value
                                break
                        c = probe(_resolve_path(loc, Path(path).parent)) \
                            if loc else None
                        if c is None:
                            c = Clip(path=loc or name, name=name,
                                     duration=dur, has_video=True,
                                     has_audio=True)
                        c.group = c.row = slot.name or f"Track{slot.slot_id}"
                        c.offset = pos
                        c.trim_in = comp.start / rate
                        c.trim_out = c.trim_in + dur
                        clips.append(c)
                    pos += dur
    progress(f"Imported {len(clips)} clips from AAF {Path(path).name}")
    return clips


# ---------------------------------------------------------------- timeline import
def _resolve_path(p, base, path_map=None):
    p = p.replace("file://localhost", "").replace("file://", "")
    from urllib.parse import unquote
    p = unquote(p)
    if Path(p).exists():
        return p
    for old, new in (path_map or {}).items():
        if p.startswith(old):
            cand = new + p[len(old):]
            if Path(cand).exists():
                return cand
    cand = Path(base) / Path(p).name
    return str(cand) if cand.exists() else p


def import_timeline(path, path_map=None, locked_tracks=(), progress=log):
    """Import FCP7 XML / FCPXML / AAF timeline. Preserves trims and tracks.

    Locked tracks stay fixed; everything else syncs relative to them.
    Returns (clips, fps, nle_guess).
    """
    path = Path(path)
    if path.suffix.lower() == ".aaf":
        clips = import_aaf(path, progress)
        for c in clips:
            c.locked = c.group in locked_tracks
        return clips, None, "AAF"
    root = ET.parse(path).getroot()
    clips, fps, nle = [], None, "FCP7 XML"
    if root.tag == "fcpxml":
        nle = "FCPXML"
        assets = {}
        for a in root.iter("asset"):
            src = ""
            for mr in a.iter("media-rep"):
                src = mr.get("src", "")
            assets[a.get("id")] = (a.get("name"), src or a.get("src", ""))
        fmt = root.find(".//format")
        if fmt is not None and fmt.get("frameDuration"):
            fd = fmt.get("frameDuration").rstrip("s")
            if "/" in fd:
                n, d = fd.split("/")
                fps = float(d) / float(n)
        def secs(t):
            t = (t or "0s").rstrip("s")
            if "/" in t:
                n, d = t.split("/")
                return float(n) / float(d)
            return float(t or 0)
        compounds = {}
        for media in root.iter("media"):
            first = media.find(".//asset-clip")
            if first is not None and media.get("id", "").startswith("cmp"):
                compounds[media.get("id")] = first
        # multicam angles first (our own export round-trip)
        mc_done = False
        for mc in root.iter("multicam"):
            for angle in mc.iter("mc-angle"):
                cursor = 0.0
                for el in list(angle):
                    dur = secs(el.get("duration"))
                    off = secs(el.get("offset")) if el.get("offset") else cursor
                    if el.tag == "asset-clip":
                        ref = el.get("ref")
                        start_s = secs(el.get("start"))
                        if ref in compounds:
                            inner = compounds[ref]
                            ref = inner.get("ref")
                            start_s = secs(inner.get("start"))
                        name, src = assets.get(ref, (el.get("name"), ""))
                        p = _resolve_path(src or "", path.parent, path_map)
                        c = probe(p) if p and Path(p).exists() else None
                        if c is None:
                            c = Clip(path=p, name=name or el.get("name", "clip"),
                                     duration=dur, has_video=True,
                                     has_audio=True)
                        c.group = c.row = angle.get("name") or "Angle"
                        c.offset = off
                        c.trim_in = start_s
                        c.trim_out = c.trim_in + dur
                        c.locked = c.group in locked_tracks
                        clips.append(c)
                        mc_done = True
                    cursor = max(cursor, off + dur)
        lane = 0
        spines = root.findall(".//project/sequence/spine") or \
            list(root.iter("spine"))
        for spine in spines:
            for el in list(spine):
                if el.tag not in ("asset-clip", "clip", "mc-clip"):
                    continue
                if mc_done and el.tag == "mc-clip":
                    # angles already imported; still grab connected audio
                    for sub in el.iter("asset-clip"):
                        n2, s2 = assets.get(sub.get("ref"), (sub.get("name"), ""))
                        p2 = _resolve_path(s2 or "", path.parent, path_map)
                        c2 = probe(p2) if p2 and Path(p2).exists() else None
                        if c2 is None or c2.has_video:
                            continue
                        c2.group = c2.row = f"Lane{sub.get('lane', 'audio')}"
                        c2.offset = secs(sub.get("offset"))
                        c2.trim_in = secs(sub.get("start"))
                        c2.trim_out = c2.trim_in + secs(sub.get("duration"))
                        clips.append(c2)
                    continue
                lane += 1
                name, src = assets.get(el.get("ref"), (el.get("name"), ""))
                p = _resolve_path(src or "", path.parent, path_map)
                c = probe(p) if p and Path(p).exists() else None
                if c is None:
                    c = Clip(path=p, name=name or el.get("name", "clip"),
                             duration=secs(el.get("duration")),
                             has_video=True, has_audio=True)
                c.group = c.row = el.get("name") or f"Lane{lane}"
                c.offset = secs(el.get("offset"))
                c.trim_in = secs(el.get("start"))
                c.trim_out = c.trim_in + secs(el.get("duration"))
                c.locked = c.group in locked_tracks
                clips.append(c)
                for sub in el.iter("asset-clip"):
                    if sub is el:
                        continue
                    n2, s2 = assets.get(sub.get("ref"), (sub.get("name"), ""))
                    p2 = _resolve_path(s2 or "", path.parent, path_map)
                    c2 = probe(p2) if p2 and Path(p2).exists() else None
                    if c2 is None:
                        continue
                    c2.group = c2.row = f"Lane{sub.get('lane', 'audio')}"
                    c2.offset = c.offset + secs(sub.get("offset"))
                    c2.trim_in = secs(sub.get("start"))
                    c2.trim_out = c2.trim_in + secs(sub.get("duration"))
                    clips.append(c2)
        progress(f"Imported {len(clips)} clips from FCPXML {path.name}")
        return clips, fps, nle
    # FCP7 XML
    seq = root.find(".//sequence")
    if seq is not None:
        tb = seq.findtext("./rate/timebase")
        ntsc = seq.findtext("./rate/ntsc") == "TRUE"
        if tb:
            fps = int(tb) * (1000 / 1001 if ntsc else 1)
    files = {}
    for fe in root.iter("file"):
        if fe.findtext("pathurl"):
            files[fe.get("id")] = (fe.findtext("name"),
                                   fe.findtext("pathurl"))
    seen = set()
    for kind in ("video", "audio"):
        for ti, track in enumerate(root.findall(f".//media/{kind}/track")):
            for ci in track.findall("clipitem"):
                fe = ci.find("file")
                fid = fe.get("id") if fe is not None else None
                name, url = files.get(fid, (ci.findtext("name"), ""))
                if fe is not None and fe.findtext("pathurl"):
                    url = fe.findtext("pathurl")
                    name = fe.findtext("name") or name
                key = (kind, ti, fid, ci.findtext("start"), ci.findtext("in"), ci.findtext("out"))
                if key in seen:
                    continue
                seen.add(key)
                p = _resolve_path(url or "", path.parent, path_map)
                c = probe(p) if p and Path(p).exists() else None
                if c is None:
                    c = Clip(path=p, name=name or "clip",
                             duration=(int(ci.findtext("out") or 0) -
                                       int(ci.findtext("in") or 0)) / (fps or 25),
                             has_video=(kind == "video"), has_audio=True)
                c.group = c.row = f"{kind.title()}{ti + 1}"
                c.offset = int(ci.findtext("start") or 0) / (fps or 25)
                c.trim_in = int(ci.findtext("in") or 0) / (fps or 25)
                c.trim_out = int(ci.findtext("out") or 0) / (fps or 25)
                c.locked = c.group in locked_tracks
                clips.append(c)
    # drop scratch/replaced audio items: keep video clips plus the longest
    # item per audio-only file (the recorder), not per-angle audio copies
    vid_paths = {c.path for c in clips if c.has_video}
    best_audio = {}
    for c in clips:
        if not c.has_video and c.path not in vid_paths:
            key = Path(c.path).name or c.name
            span = (c.trim_out or c.duration) - c.trim_in
            if key not in best_audio or span > best_audio[key][0]:
                best_audio[key] = (span, c)
    keep = {id(v[1]) for v in best_audio.values()}
    clips = [c for c in clips if c.has_video or id(c) in keep]
    progress(f"Imported {len(clips)} clips from FCP7 XML {path.name}")
    return clips, fps, nle


# ---------------------------------------------------------------- project / paths
SETTINGS_FILE = Path.home() / ".syncingfeeling.json"


def load_settings():
    try:
        return json.loads(SETTINGS_FILE.read_text())
    except Exception:
        return {}


def save_settings(data):
    merged = {**load_settings(), **data}
    SETTINGS_FILE.write_text(json.dumps(merged, indent=2, allow_nan=False, default=str))
    return merged


def save_project(clips, options, out_path):
    data = {"version": 1, "options": options,
            "clips": [{k: v for k, v in c.public().items()
                       if k not in ("tags",)} for c in clips]}
    Path(out_path).write_text(json.dumps(data, indent=2, allow_nan=False, default=str))
    return out_path


def load_project(path):
    data = json.loads(Path(path).read_text())
    clips = []
    for d in data.get("clips", []):
        d = {k: v for k, v in d.items()
             if k in Clip.__dataclass_fields__ and not k.startswith("_")}
        clips.append(Clip(**d))
    return clips, data.get("options", {})


def watch_folder(folder, out_dir=None, interval=10, progress=log, **run_kw):
    """Watch-folder automation: sync each new subfolder as it appears."""
    folder = Path(folder)
    done = set(load_settings().get("watch_done", []))
    progress(f"Watching {folder} every {interval}s - Ctrl-C to stop")
    while True:
        for sub in sorted(p for p in folder.iterdir() if p.is_dir()):
            key = str(sub)
            if key in done:
                continue
            media = [p for p in sub.rglob("*")
                     if p.suffix.lower() in MEDIA_EXTS]
            if len(media) < 2:
                continue
            sig1 = [(str(p), p.stat().st_size) for p in media]
            time.sleep(3)
            sig2 = [(str(p), p.stat().st_size) for p in media if p.exists()]
            if sig1 != sig2:
                progress(f"{sub.name} still copying, waiting")
                continue
            progress(f"New shoot: {sub.name} ({len(media)} files)")
            try:
                run(sub, Path(out_dir) / sub.name if out_dir else None,
                    progress=progress, **run_kw)
                done.add(key)
                save_settings({"watch_done": sorted(done)})
            except Exception as e:
                progress(f"Watch run failed for {sub.name}: {e} (will retry)")
        time.sleep(interval)



# ---------------------------------------------------------------- more sync methods
def _raw_audio(clip, sr=48000, channel=None):
    cmd = ["ffmpeg", "-v", "quiet", "-i", clip.path, "-vn"]
    if channel is not None:
        cmd += ["-af", f"pan=mono|c0=c{channel}"]
    else:
        cmd += ["-ac", "1"]
    cmd += ["-ar", str(sr), "-f", "s16le", "-"]
    proc = subprocess.run(cmd, capture_output=True)
    return np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float64), sr


def clap_time(clip):
    """Sharpest audio transient (clap, slate, door) in seconds, or None.

    Ratio of short-window energy to preceding background; a real clap
    stands out by an order of magnitude. Returns (time, strength).
    """
    if not clip.has_audio:
        return None
    raw, sr = _raw_audio(clip, sr=16000)
    if len(raw) < sr:
        return None
    win = sr // 100                      # 10 ms
    n = len(raw) // win
    energy = np.sqrt(np.mean(raw[:n * win].reshape(n, win) ** 2, axis=1))
    bg = np.convolve(energy, np.ones(50) / 50, mode="same") + 1.0
    ratio = energy / bg
    k = int(np.argmax(ratio))
    if ratio[k] < 4.0:
        return None
    return k * win / sr, float(ratio[k])


def flash_time(clip):
    """Brightest brightness spike (strobe/slate flash), or None.

    Note: Brendan's church banned flash; this is for other shoots.
    """
    s = visual_series(clip)
    if s is None:
        return None
    bright = s[1]
    k = int(np.argmax(bright))
    if bright[k] < 2.5:
        return None
    return k / 5.0, float(bright[k])


def ltc_timecode(clip):
    """Decode LTC (linear timecode) from an audio channel.

    Biphase-mark, 80 bits/frame. Tries 24/25/30 fps and both channels.
    Returns (seconds_at_clip_start, fps) or None. Frame-accurate when a
    recorder/camera was fed LTC on a spare audio channel.
    """
    if not clip.has_audio:
        return None
    for channel in (0, 1):
        raw, sr = _raw_audio(clip, sr=48000, channel=channel)
        if len(raw) < sr // 2 or np.max(np.abs(raw)) < 500:
            continue
        # zero crossings -> transition intervals
        sign = np.signbit(raw)
        cross = np.flatnonzero(sign[1:] != sign[:-1])
        if len(cross) < 200:
            continue
        intervals = np.diff(cross)
        for fps in (25, 30, 24):
            bit_len = sr / (fps * 80)          # samples per bit cell
            # classify intervals: ~half cell = mid-cell transition (a 1),
            # ~full cell = cell boundary only (a 0)
            bits, pending_half = [], False
            for iv in intervals:
                if iv < bit_len * 0.75:        # half-cell
                    if pending_half:
                        bits.append(1)
                        pending_half = False
                    else:
                        pending_half = True
                elif iv < bit_len * 1.5:       # full cell
                    if pending_half:
                        bits.append(1)
                        pending_half = False
                    else:
                        bits.append(0)
                else:
                    bits, pending_half = [], False
                if len(bits) >= 80:
                    frame = bits[-80:]
                    # sync word 0011111111111101 at bits 64..79
                    if frame[64:] == [0, 0] + [1] * 12 + [0, 1]:
                        def bcd(idxs):
                            return sum(frame[i] << n for n, i in enumerate(idxs))
                        ff = bcd(range(0, 4)) + 10 * bcd(range(8, 10))
                        ss = bcd(range(16, 20)) + 10 * bcd(range(24, 27))
                        mm = bcd(range(32, 36)) + 10 * bcd(range(40, 43))
                        hh = bcd(range(48, 52)) + 10 * bcd(range(56, 58))
                        if ff < fps and ss < 60 and mm < 60 and hh < 24:
                            # frame ends at this crossing; walk back 80 bits
                            end_t = cross[len(bits)] / sr if len(bits) < len(cross) else 0
                            start_t = max(0.0, end_t - 1.0 / fps)
                            tc = hh * 3600 + mm * 60 + ss + ff / fps
                            return tc - start_t, fps
    return None


def qr_timecode(clip, sample_fps=2.0):
    """QR slate: decode a timecode/epoch QR shown to camera. Optional cv2."""
    if not clip.has_video:
        return None
    try:
        import cv2
    except ImportError:
        return None
    if not hasattr(cv2, "QRCodeDetector"):
        return None
    w = 640
    h = max(2, int(round(w * clip.height / max(clip.width, 1))) // 2 * 2)
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "quiet", *HWACCEL, "-i", clip.path, "-an",
         "-vf", f"fps={sample_fps},scale={w}:{h}", "-f", "rawvideo",
         "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE)
    detector = cv2.QRCodeDetector()
    size, frame_no = w * h, 0
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        img = np.frombuffer(buf, dtype=np.uint8).reshape(h, w)
        try:
            text, _, _ = detector.detectAndDecode(img)
        except Exception:
            text = ""
        if text:
            m = re.search(r"(\d{1,2}):(\d{2}):(\d{2})[:;.](\d{1,2})", text)
            if m:
                hh, mm, ss, ff = (int(x) for x in m.groups())
                proc.kill()
                return (hh * 3600 + mm * 60 + ss + ff / 25.0
                        - frame_no / sample_fps)
            m = re.search(r"\b(1[6-9]\d{8}(?:\.\d+)?)\b", text)
            if m:
                proc.kill()
                return float(m.group(1)) - frame_no / sample_fps
        frame_no += 1
    proc.wait()
    return None


def _tc_label(seconds, fps):
    """Timecode label; drop-frame only for 29.97/59.94."""
    fps_r, tb, ntsc = _rate(fps)
    f = int(round(max(0.0, seconds) * fps_r))
    drop = ntsc and tb in (30, 60)
    if drop:
        d = 2 if tb == 30 else 4
        frames_per_10min = tb * 600 - d * 9
        frames_per_min = tb * 60 - d
        ten = f // frames_per_10min
        rem = f % frames_per_10min
        if rem >= tb * 60:
            mins = 1 + (rem - tb * 60) // frames_per_min
            f += d * (9 * ten + mins)
        else:
            f += d * 9 * ten
    sep = ";" if drop else ":"
    return (f"{f // (3600 * tb):02d}:{(f // (60 * tb)) % 60:02d}:"
            f"{(f // tb) % 60:02d}{sep}{f % tb:02d}")


def export_edl(clips, out_path, fps=None, name="SyncingFeeling"):
    """CMX3600 EDL per row (multicam angles overlap, one sequence each)."""
    if fps is None:
        vids = [c.fps for c in clips if c.has_video and c.fps]
        fps = sorted(vids)[len(vids) // 2] if vids else 25.0
    fps_r, tb, ntsc = _rate(fps)
    drop = ntsc and tb in (30, 60)
    out_path = Path(out_path)
    rows = []
    for c in clips:
        if c.row not in rows:
            rows.append(c.row)
    written = []
    for ri, row in enumerate(rows):
        lines = [f"TITLE: {name} - {row}",
                 f"FCM: {'DROP FRAME' if drop else 'NON-DROP FRAME'}", ""]
        row_clips = sorted([c for c in clips if c.row == row],
                           key=lambda c: c.offset)
        for i, c in enumerate(row_clips, 1):
            kind = "V" if c.has_video else "A"
            reel = re.sub(r"[^A-Za-z0-9]", "", Path(c.name).stem)[:8].upper() or "AX"
            lines.append(f"{i:03d}  {reel:<8s} {kind}     C        "
                         f"{_tc_label(c.trim_in, fps_r)} "
                         f"{_tc_label(c.trim_in + visible_dur(c), fps_r)} "
                         f"{_tc_label(c.offset, fps_r)} "
                         f"{_tc_label(c.offset + visible_dur(c), fps_r)}")
            lines.append(f"* FROM CLIP NAME: {c.name}")
            lines.append(f"* SOURCE FILE: {c.path}")
            lines.append(f"* TRACK: {c.row}  METHOD: {c.method}  LABEL: {c.label}")
        dest = out_path if len(rows) == 1 else out_path.with_name(
            out_path.stem + "-" + re.sub(r"[^A-Za-z0-9]+", "-", row).strip("-")
            + out_path.suffix)
        dest.write_text("\n".join(lines) + "\n")
        written.append(dest)
    return written[0] if written else out_path


# ---------------------------------------------------------------- even more sync methods
def face_identity_series(clip, fps=2.0):
    """SFace embedding of the largest face per sample, or None.

    Same person across angles gives high cosine similarity at the true
    lag even when face count/area series are flat. Needs OpenCV + models.
    """
    if getattr(clip, "_identity", None) is not None:
        return clip._identity if clip._identity is not False else None
    clip._identity = False
    if not clip.has_video:
        return None
    try:
        import cv2
    except ImportError:
        return None
    base = Path(__file__).parent / "models"
    det_model = base / "face_detection_yunet_2023mar.onnx"
    rec_model = base / "face_recognition_sface_2021dec.onnx"
    if not (det_model.exists() and rec_model.exists()
            and hasattr(cv2, "FaceDetectorYN")
            and hasattr(cv2, "FaceRecognizerSF")):
        return None
    w = 640
    h = max(2, int(round(w * clip.height / max(clip.width, 1))) // 2 * 2)
    detector = cv2.FaceDetectorYN.create(str(det_model), "", (w, h),
                                         0.6, 0.3, 5000)
    recognizer = cv2.FaceRecognizerSF.create(str(rec_model), "")
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "quiet", *HWACCEL, "-i", clip.path, "-an",
         "-vf", f"fps={fps},scale={w}:{h}", "-f", "rawvideo",
         "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    rows, size = [], w * h * 3
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        img = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3)
        _, faces = detector.detect(img)
        if faces is None or len(faces) == 0:
            rows.append(None)
            continue
        face = max(faces, key=lambda f: f[2] * f[3])
        try:
            aligned = recognizer.alignCrop(img, face)
            feat = recognizer.feature(aligned).flatten().astype(np.float32)
            feat /= (np.linalg.norm(feat) + 1e-9)
            rows.append(feat)
        except Exception:
            rows.append(None)
    proc.wait()
    if sum(r is not None for r in rows) < 4:
        return None
    dim = next(r.shape[0] for r in rows if r is not None)
    series = np.zeros((dim, len(rows)), dtype=np.float32)
    for i, r in enumerate(rows):
        if r is not None:
            series[:, i] = r
    clip._identity = series
    return series


def separated_features(clip):
    """Harmonic/percussive separation, then log-mel onset features.

    Median-filter HPSS: harmonic (sustained voice/instruments) survives,
    percussive room noise is suppressed. Correlation on this sometimes
    succeeds where raw scratch audio fails in reverberant rooms.
    """
    if getattr(clip, "_sepfeat", None) is not None:
        return clip._sepfeat
    clip._sepfeat = np.zeros((BANDS, 0), dtype=np.float32)
    if not clip.has_audio:
        return clip._sepfeat
    raw, sr = _raw_audio(clip, sr=SR)
    if len(raw) < SR:
        return clip._sepfeat
    x = raw / 32768.0
    nfft, hop = 512, HOP
    frames = 1 + (len(x) - nfft) // hop
    idx = np.arange(frames)[:, None] * hop + np.arange(nfft)[None, :]
    spec = np.abs(np.fft.rfft(x[idx] * np.hanning(nfft), axis=1)).T  # freq x t
    def medfilt(a, k, axis):
        pad = k // 2
        padded = np.pad(a, [(pad, pad) if axis == 0 else (0, 0),
                            (pad, pad) if axis == 1 else (0, 0)],
                        mode="edge")
        windows = np.lib.stride_tricks.sliding_window_view(padded, k, axis=axis)
        return np.median(windows, axis=-1)
    harmonic = medfilt(spec, 17, axis=1)     # sustained across time
    percussive = medfilt(spec, 17, axis=0)   # broadband in frequency
    mask = harmonic ** 2 / (harmonic ** 2 + percussive ** 2 + 1e-9)
    harm = spec * mask
    power = harm ** 2
    # map 257 bins to mel bands approximately via the 256-point filterbank
    feat = np.log(power[:129].T @ _FB.T + 1e-6).T if power.shape[0] >= 129 \
        else np.log(power.T @ _FB[:, :power.shape[0]].T + 1e-6).T
    delta = np.zeros_like(feat)
    delta[:, 3:] = feat[:, 3:] - feat[:, :-3]
    delta = np.clip(delta, -2.0, 2.0)
    mu, sd = delta.mean(axis=1, keepdims=True), np.maximum(delta.std(axis=1, keepdims=True), 0.05)
    clip._sepfeat = ((delta - mu) / sd).astype(np.float32)
    return clip._sepfeat


def gyro_series(clip, fps=10.0):
    """GoPro GPMF gyro/accel motion magnitude series, or None.

    Parses the gpmd metadata stream KLV: GYRO/ACCL int16 triplets scaled
    by SCAL. Camera bumps and pans correlate across angles.
    """
    if getattr(clip, "_gyro", None) is not None:
        return clip._gyro if clip._gyro is not False else None
    clip._gyro = False
    proc = subprocess.run(
        ["ffmpeg", "-v", "quiet", "-i", clip.path, "-map", "0:m:0",
         "-c", "copy", "-f", "data", "-"], capture_output=True)
    data = proc.stdout
    if len(data) < 64:
        return None
    import struct as _struct
    samples, scale, i = [], 1.0, 0
    while i + 8 <= len(data):
        key = data[i:i + 4].decode("latin1")
        typ, size = data[i + 4], data[i + 5]
        count = _struct.unpack(">H", data[i + 6:i + 8])[0]
        total = size * count
        payload = data[i + 8:i + 8 + total]
        if key == "SCAL" and total >= 2:
            scale = _struct.unpack(">h", payload[:2])[0] or 1
        elif key in ("GYRO", "ACCL") and size >= 6:
            for k in range(count):
                vals = _struct.unpack(">hhh", payload[k * size:k * size + 6])
                samples.append(math.sqrt(sum((v / scale) ** 2 for v in vals)))
        i += 8 + ((total + 3) // 4) * 4
    if len(samples) < 50:
        return None
    arr = np.array(samples, dtype=np.float32)
    # resample to fps by block averaging over clip duration
    n_out = max(10, int(clip.duration * fps))
    blocks = np.array_split(arr, n_out)
    series = np.array([b.mean() if len(b) else 0 for b in blocks],
                      dtype=np.float32)[None, :]
    mu, sd = series.mean(), max(series.std(), 0.05)
    clip._gyro = ((series - mu) / sd).astype(np.float32)
    return clip._gyro


def beat_phase(clip):
    """Tempo + beat phase from onset envelope autocorrelation.

    Returns (period_s, phase_s) or None. Disambiguates periodic music:
    the true lag keeps beats in phase, alias lags often do not.
    """
    feat = audio_features(clip)
    if feat.shape[1] < 1000:
        return None
    onset = np.maximum(feat, 0).mean(axis=0)
    onset = onset - onset.mean()
    corr = np.correlate(onset, onset, "full")[len(onset) - 1:]
    lo, hi = int(0.3 * FEAT_FPS), int(1.5 * FEAT_FPS)   # 40-200 bpm
    if hi >= len(corr):
        return None
    period = lo + int(np.argmax(corr[lo:hi]))
    if corr[period] < 0.2 * corr[0]:
        return None
    phase = int(np.argmax(onset[:period])) / FEAT_FPS
    return period / FEAT_FPS, phase


def pitch_vad_series(clip, fps=10.0):
    """Pitch (F0) + voice-activity series: who talks when, at what pitch.

    Speaker turns correlate across mics even when words are unintelligible.
    """
    if getattr(clip, "_pitch", None) is not None:
        return clip._pitch if clip._pitch is not False else None
    clip._pitch = False
    if not clip.has_audio:
        return None
    raw, sr = _raw_audio(clip, sr=16000)
    if len(raw) < sr:
        return None
    hop = sr // int(fps)
    win = sr // 20
    rows = []
    for start in range(0, len(raw) - win, hop):
        frame = raw[start:start + win]
        energy = float(np.sqrt(np.mean(frame ** 2)))
        if energy < 300:
            rows.append([0.0, 0.0])
            continue
        corr = np.correlate(frame, frame, "full")[win - 1:]
        lo, hi = sr // 400, sr // 70
        lag = lo + int(np.argmax(corr[lo:hi]))
        strength = corr[lag] / (corr[0] + 1e-9)
        f0 = sr / lag if strength > 0.35 else 0.0
        rows.append([math.log2(f0 / 110.0) if f0 else 0.0, 1.0])
    if len(rows) < 20 or np.mean([r[1] for r in rows]) < 0.05:
        return None
    s = np.array(rows, dtype=np.float32).T
    mu, sd = s.mean(axis=1, keepdims=True), np.maximum(s.std(axis=1, keepdims=True), 0.05)
    clip._pitch = ((s - mu) / sd).astype(np.float32)
    return clip._pitch


def flicker_phase(clip):
    """Mains-flicker phase (100 Hz ripple in AU) from per-frame luma.

    Only a sub-frame refinement: returns phase offset in seconds modulo
    10 ms, or None. Fragile with LED lighting - reported, never forced.
    """
    if not clip.has_video or not clip.fps:
        return None
    w, h = 64, 36
    proc = subprocess.run(
        ["ffmpeg", "-v", "quiet", *HWACCEL, "-i", clip.path, "-an",
         "-vf", f"scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        capture_output=True)
    size = w * h
    n = len(proc.stdout) // size
    if n < 100:
        return None
    frames = np.frombuffer(proc.stdout[:n * size], dtype=np.uint8)
    luma = frames.reshape(n, size).mean(axis=1)
    luma = luma - luma.mean()
    alias = abs(100.0 - round(100.0 / clip.fps) * clip.fps)
    if alias < 0.5 or alias > clip.fps / 2:
        return None
    t = np.arange(n) / clip.fps
    z = np.sum(luma * np.exp(-2j * np.pi * alias * t))
    if abs(z) < 0.5 * np.std(luma) * math.sqrt(n):
        return None
    return float((np.angle(z) / (2 * np.pi * 100.0)) % 0.01)


def tdoa_notes(clips):
    """Multi-mic time-difference diagnostics: implied distance differences.

    Pairwise audio delays vs placed offsets; residual delay x speed of
    sound = how much closer one mic was to the source. Diagnostic only.
    """
    notes = []
    placed = [c for c in clips if c.label == "synced"]
    for i, a in enumerate(placed):
        for b in placed[i + 1:]:
            if a.group == b.group:
                continue
            cands = pair_candidates(a, b)
            if not cands or cands[0]["audio"] < 0.3:
                continue
            resid = (b.offset - a.offset) - cands[0]["lag_s"]
            if abs(resid) > 0.002:
                notes.append(
                    f"TDOA {a.name} vs {b.name}: {resid * 1000:+.1f} ms "
                    f"({resid * 343:+.1f} m path difference)")
    return notes



# ---------------------------------------------------------------- cooked-up sync methods
def _frames_gray(clip, fps=5.0, w=160, h=90):
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "quiet", *HWACCEL, "-i", clip.path, "-an",
         "-vf", f"fps={fps},scale={w}:{h}", "-f", "rawvideo",
         "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE)
    size, frames = w * h, []
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            frames.append(np.frombuffer(buf, dtype=np.uint8).reshape(h, w)
                          .astype(np.float32))
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
    return frames


def _norm_series(rows):
    s = np.array(rows, dtype=np.float32)
    if s.ndim == 1:
        s = s[None, :]
    else:
        s = s.T
    mu, sd = s.mean(axis=1, keepdims=True), np.maximum(s.std(axis=1, keepdims=True), 0.05)
    return ((s - mu) / sd).astype(np.float32)


def slide_change_series(clip, fps=5.0):
    """Projector/slide changes: big frame diffs in the upper screen area."""
    if not clip.has_video:
        return None
    frames = _frames_gray(clip, fps)
    if len(frames) < 20:
        return None
    rows = []
    for a, b in zip(frames, frames[1:]):
        upper = np.abs(b[:45] - a[:45]).mean()
        whole = np.abs(b - a).mean()
        rows.append([upper, upper / (whole + 1.0)])
    return _norm_series(rows)


def exposure_series(clip, fps=5.0):
    """Auto-exposure / white-balance hunting: luma + colour ratio curves."""
    if not clip.has_video:
        return None
    w, h = 80, 45
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "quiet", *HWACCEL, "-i", clip.path, "-an",
         "-vf", f"fps={fps},scale={w}:{h}", "-f", "rawvideo",
         "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    size, rows = w * h * 3, []
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        img = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3)
        r, g, b = (img[:, :, i].mean() for i in range(3))
        rows.append([img.mean(), r / (b + 1.0), g / (b + 1.0)])
    proc.wait()
    return _norm_series(rows) if len(rows) >= 20 else None


def blur_series(clip, fps=5.0):
    """Autofocus hunting: Laplacian-variance sharpness over time."""
    if not clip.has_video:
        return None
    frames = _frames_gray(clip, fps)
    if len(frames) < 20:
        return None
    rows = []
    for f in frames:
        lap = (-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1]
               + f[1:-1, :-2] + f[1:-1, 2:])
        rows.append([lap.var()])
    return _norm_series(rows)


def flow_shadow_series(clip, fps=5.0):
    """Dominant motion centroid + dark-region (shadow) centroid."""
    if not clip.has_video:
        return None
    frames = _frames_gray(clip, fps)
    if len(frames) < 20:
        return None
    ys, xs = np.mgrid[0:90, 0:160]
    rows = []
    for a, b in zip(frames, frames[1:]):
        diff = np.abs(b - a)
        total = diff.sum() + 1e-6
        dark = np.maximum(80.0 - b, 0)
        dtotal = dark.sum() + 1e-6
        rows.append([(diff * xs).sum() / total, (diff * ys).sum() / total,
                     (dark * xs).sum() / dtotal, (dark * ys).sum() / dtotal])
    return _norm_series(rows)


def head_pose_series(clip, fps=2.0):
    """Head yaw/pitch proxy from YuNet landmarks (nose vs eye midpoint)."""
    if not clip.has_video:
        return None
    try:
        import cv2
    except ImportError:
        return None
    model = Path(__file__).parent / "models" / "face_detection_yunet_2023mar.onnx"
    if not model.exists() or not hasattr(cv2, "FaceDetectorYN"):
        return None
    w = 320
    h = max(2, int(round(w * clip.height / max(clip.width, 1))) // 2 * 2)
    detector = cv2.FaceDetectorYN.create(str(model), "", (w, h), 0.6, 0.3, 5000)
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "quiet", *HWACCEL, "-i", clip.path, "-an",
         "-vf", f"fps={fps},scale={w}:{h}", "-f", "rawvideo",
         "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    rows, size = [], w * h * 3
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        img = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3)
        _, faces = detector.detect(img)
        if faces is None or len(faces) == 0:
            rows.append([0.0, 0.0])
            continue
        f = max(faces, key=lambda x: x[2] * x[3])
        # landmarks: right eye, left eye, nose, mouth corners (x,y pairs)
        rex, rey, lex, ley, nx, ny = f[4], f[5], f[6], f[7], f[8], f[9]
        eye_mid_x, eye_mid_y = (rex + lex) / 2, (rey + ley) / 2
        eye_dist = max(abs(lex - rex), 1.0)
        rows.append([(nx - eye_mid_x) / eye_dist,
                     (ny - eye_mid_y) / eye_dist])
    proc.wait()
    if len(rows) < 10 or np.mean([abs(r[0]) > 0 for r in rows]) < 0.1:
        return None
    return _norm_series(rows)


def ocr_clock_time(clip, sample_fps=1.0):
    """OCR an on-screen clock/scoreboard time, if tesseract is installed."""
    if not clip.has_video:
        return None
    import shutil
    if not shutil.which("tesseract"):
        return None
    frames = _frames_gray(clip, sample_fps, w=640, h=360)
    for i, f in enumerate(frames[:120]):
        pgm = b"P5\n640 360\n255\n" + f.astype(np.uint8).tobytes()
        r = subprocess.run(["tesseract", "stdin", "stdout", "--psm", "11"],
                           input=pgm, capture_output=True)
        m = re.search(r"(\d{1,2}):(\d{2}):(\d{2})", r.stdout.decode("utf8", "ignore"))
        if m:
            hh, mm, ss = (int(x) for x in m.groups())
            return hh * 3600 + mm * 60 + ss - i / sample_fps
    return None


def _stft_mag(clip, sr=16000):
    raw, _ = _raw_audio(clip, sr=sr)
    if len(raw) < sr:
        return None, sr
    x = raw / 32768.0
    nfft, hop = 1024, sr // 20          # 20 fps
    frames = 1 + (len(x) - nfft) // hop
    idx = np.arange(frames)[:, None] * hop + np.arange(nfft)[None, :]
    spec = np.abs(np.fft.rfft(x[idx] * np.hanning(nfft), axis=1)).T
    return spec, sr


def chroma_series(clip):
    """12 pitch-class chroma: chord progression fingerprint for music."""
    if not clip.has_audio:
        return None
    spec, sr = _stft_mag(clip)
    if spec is None:
        return None
    freqs = np.fft.rfftfreq(1024, 1 / sr)
    chroma = np.zeros((12, spec.shape[1]), dtype=np.float32)
    for i, f in enumerate(freqs):
        if 50 < f < 4000:
            pc = int(round(12 * math.log2(f / 440.0))) % 12
            chroma[pc] += spec[i]
    chroma = np.log1p(chroma * 10)
    return _norm_series(chroma.T)


def applause_series(clip):
    """Crowd reaction envelope: broadband noise bursts (applause/laughter)."""
    if not clip.has_audio:
        return None
    spec, sr = _stft_mag(clip)
    if spec is None:
        return None
    freqs = np.fft.rfftfreq(1024, 1 / sr)
    band = spec[(freqs > 1000) & (freqs < 6000)]
    flatness = np.exp(np.mean(np.log(band + 1e-9), axis=0)) / \
        (np.mean(band, axis=0) + 1e-9)
    energy = np.log1p(band.mean(axis=0) * 100)
    return _norm_series(np.stack([energy, flatness], axis=1))


def phoneme_series(clip):
    """MFCC-lite cepstral series: phoneme-ish sequence, finer than words."""
    if not clip.has_audio:
        return None
    spec, sr = _stft_mag(clip)
    if spec is None:
        return None
    mel = np.log(spec[:129].T @ _FB.T + 1e-6)          # t x bands
    cep = np.fft.rfft(mel, axis=1).real[:, 1:9]        # drop energy term
    return _norm_series(cep)


def stereo_series(clip):
    """Stereo image movement: L/R energy ratio over time."""
    if not clip.has_audio or clip.channels < 2:
        return None
    proc = subprocess.run(
        ["ffmpeg", "-v", "quiet", "-i", clip.path, "-vn", "-ac", "2",
         "-ar", "16000", "-f", "s16le", "-"], capture_output=True, timeout=3600)
    raw = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float64)
    if len(raw) < 32000:
        return None
    stereo = raw[:len(raw) // 2 * 2].reshape(-1, 2)
    hop = 800
    n = len(stereo) // hop
    blocks = stereo[:n * hop].reshape(n, hop, 2)
    rms = np.sqrt(np.mean(blocks ** 2, axis=1))
    ratio = np.log((rms[:, 0] + 1) / (rms[:, 1] + 1))
    return _norm_series(ratio)


def defect_series(clip):
    """Shared defects: PA feedback squeal energy + wireless dropout gaps."""
    if not clip.has_audio:
        return None
    spec, sr = _stft_mag(clip)
    if spec is None:
        return None
    freqs = np.fft.rfftfreq(1024, 1 / sr)
    squeal = spec[(freqs > 2500) & (freqs < 5000)].max(axis=0)
    total = spec.mean(axis=0)
    dropout = (total < np.percentile(total, 5)).astype(np.float32)
    return _norm_series(np.stack([np.log1p(squeal * 100), dropout], axis=1))


def breath_series(clip):
    """Breath/low-band envelope: close-mic breathing vs camera audio."""
    if not clip.has_audio:
        return None
    spec, sr = _stft_mag(clip)
    if spec is None:
        return None
    freqs = np.fft.rfftfreq(1024, 1 / sr)
    band = spec[(freqs > 80) & (freqs < 500)].mean(axis=0)
    return _norm_series(np.log1p(band * 100))


def transient_sequence(clip):
    """All strong transients (claps, bells, glass, cannon) as times."""
    if not clip.has_audio:
        return []
    raw, sr = _raw_audio(clip, sr=16000)
    if len(raw) < sr:
        return []
    win = sr // 100
    n = len(raw) // win
    energy = np.sqrt(np.mean(raw[:n * win].reshape(n, win) ** 2, axis=1))
    bg = np.convolve(energy, np.ones(50) / 50, mode="same") + 1.0
    ratio = energy / bg
    times, last = [], -100
    for k in np.flatnonzero(ratio > 5.0):
        if k - last > 30:
            times.append(k * win / sr)
            last = k
    return times



# ---------------------------------------------------------------- besting the NLEs
def best_channel(clip):
    """Resolve-style Auto channel: pick the channel with best level/SNR."""
    if clip.channels <= 1:
        return 0
    proc = subprocess.run(
        ["ffmpeg", "-v", "quiet", "-i", clip.path, "-vn",
         "-ac", str(min(clip.channels, 8)), "-ar", "8000",
         "-f", "s16le", "-"], capture_output=True, timeout=3600)
    raw = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float64)
    ch = min(clip.channels, 8)
    if len(raw) < ch * 8000:
        return 0
    raw = raw[:len(raw) // ch * ch].reshape(-1, ch)
    scores = []
    for i in range(ch):
        rms = np.sqrt(np.mean(raw[:, i] ** 2))
        noise = np.percentile(np.abs(raw[:, i]), 10) + 1.0
        scores.append(rms / noise)
    return int(np.argmax(scores))


def find_slate(clip):
    """Slate Finder lite: sharp clap transient + OCR text near that frame.

    Returns (time_s, text) or None. Studio Slate ID reads scene/take;
    this reads whatever text tesseract can see at the clap frame.
    """
    times = transient_sequence(clip)
    if not times or not clip.has_video:
        return None
    t = times[0]
    text = ""
    import shutil
    if shutil.which("tesseract"):
        proc = subprocess.run(
            ["ffmpeg", "-v", "quiet", "-ss", str(max(0, t - 0.5)),
             "-i", clip.path, "-frames:v", "1", "-vf", "scale=960:-2",
             "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True)
        if proc.stdout:
            r = subprocess.run(["tesseract", "stdin", "stdout", "--psm", "11"],
                               input=proc.stdout, capture_output=True)
            text = " ".join(r.stdout.decode("utf8", "ignore").split())[:120]
    return t, text


def smartswitch_cuts(clips, segment=2.0):
    """SmartSwitch lite: first-pass angle cuts by face size + motion.

    Per segment, score each video row by face area series (or motion
    energy), pick the winner, merge repeats. Returns [(start, end, row)].
    """
    rows = {}
    for c in clips:
        if c.has_video and c.label != "unsynced":
            rows.setdefault(c.row, []).append(c)
    if len(rows) < 2:
        return []
    end = max(c.offset + visible_dur(c) for c in clips)
    series = {}
    for row, rclips in rows.items():
        for c in rclips:
            s = face_series(c)
            if s is not None:
                series.setdefault(row, []).append((c, s[1]))
    cuts, current = [], None
    t = min((c.offset for c in clips if c.has_video), default=0.0)
    start = t
    while t < end:
        best_row, best_score = None, -1
        for row, rclips in rows.items():
            rolling = [c for c in rclips
                       if c.offset <= t < c.offset + visible_dur(c)]
            if not rolling:
                continue
            score = 0.1
            for c, area in series.get(row, []):
                if c.offset <= t < c.offset + visible_dur(c):
                    idx = int((t - c.offset + c.trim_in) * 2)
                    if 0 <= idx < len(area):
                        score += float(area[idx])
            if score > best_score:
                best_row, best_score = row, score
        if best_row != current:
            if current is not None:
                cuts.append((start, t, current))
            current, start = best_row, t
        t += segment
    if current is not None:
        cuts.append((start, end, current))
    return [(a, b, r) for a, b, r in cuts if b - a >= segment]


def export_smartswitch(clips, out_path, fps=25.0):
    """Write SmartSwitch first pass as CSV + a cut FCP7 XML timeline."""
    cuts = smartswitch_cuts(clips)
    if not cuts:
        return None
    csv_path = Path(str(out_path).replace(".xml", ".csv"))
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["start_s", "end_s", "angle_row"])
        w.writerows([[f"{a:.2f}", f"{b:.2f}", r] for a, b, r in cuts])
    # cut timeline: one video track, segment from the chosen angle
    by_row = {}
    for c in clips:
        if c.has_video:
            by_row.setdefault(c.row, []).append(c)
    items = []
    for a, b, row in cuts:
        for c in by_row.get(row, []):
            if c.offset <= a < c.offset + visible_dur(c):
                items.append((a, b, c))
                break
    if not items:
        return csv_path
    # reuse stacked exporter on trimmed copies
    import copy as _copy
    trimmed = []
    for a, b, c in items:
        d = _copy.copy(c)
        d.offset = a
        d.trim_in = c.trim_in + (a - c.offset)
        d.trim_out = min(c.trim_in + (b - c.offset),
                         c.trim_in + visible_dur(c))
        d.row = d.group = "SmartSwitch"
        trimmed.append(d)
    export_xml(trimmed, out_path, fps=fps, name="SyncingFeeling SmartSwitch")
    return csv_path



# ---------------------------------------------------------------- super syncer extras
def gcc_phat_lag(a, b, sr=16000, max_lag_s=2.0):
    """GCC-PHAT delay between two raw signals, seconds (b relative to a)."""
    n = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    A, B = np.fft.rfft(a, n), np.fft.rfft(b, n)
    R = A * np.conj(B)
    R /= (np.abs(R) + 1e-9)
    corr = np.fft.irfft(R, n)
    max_lag = int(max_lag_s * sr)
    corr = np.concatenate([corr[-max_lag:], corr[:max_lag + 1]])
    k = int(np.argmax(corr)) - max_lag
    return -k / sr, float(corr[k + max_lag])


def gcc_phat_refine(clip, anchor):
    """Refine a placed clip's offset by GCC-PHAT on overlapping audio."""
    if not (clip.has_audio and anchor.has_audio):
        return None
    start = max(clip.offset, anchor.offset)
    end = min(clip.offset + clip.duration, anchor.offset + anchor.duration)
    if end - start < 5:
        return None
    mid = (start + end) / 2
    def segment(c):
        raw, sr = _raw_audio(c, sr=16000)
        s = int((mid - 10 - c.offset) * sr)
        return raw[max(0, s):max(0, s) + 20 * sr].astype(np.float64)
    lag, strength = gcc_phat_lag(segment(anchor), segment(clip))
    if abs(lag) > 0.5:
        return None
    return lag, strength


def dtw_drift(clip, anchor, window=30.0):
    """Piecewise drift: windowed correlation offsets across the overlap.

    Returns [(timeline_t, offset_error_s)] - wandering clocks show as a
    curve, not one ppm number.
    """
    points = []
    start = max(clip.offset, anchor.offset)
    end = min(clip.offset + clip.duration, anchor.offset + anchor.duration)
    t = start
    fa, fb = audio_features(anchor), audio_features(clip)
    while t + window <= end:
        a0 = int((t - anchor.offset) * FEAT_FPS)
        b0 = int((t - clip.offset) * FEAT_FPS)
        w = int(window * FEAT_FPS)
        if a0 + w <= fa.shape[1] and b0 + w <= fb.shape[1]:
            R, k0 = _xcorr(fa[:, a0:a0 + w], fb[:, b0:b0 + w])
            cands = _peaks(R, k0, w, w, int(5 * FEAT_FPS), top=1)
            if cands and cands[0]["audio"] > 0.15:
                points.append((round(t, 1), round(cands[0]["lag_s"], 4)))
        t += window
    return points


def shot_boundary_series(clip, fps=5.0):
    """PySceneDetect-style content detector: HSV-ish frame diff spikes."""
    if not clip.has_video:
        return None
    frames = _frames_gray(clip, fps)
    if len(frames) < 20:
        return None
    rows = []
    for a, b in zip(frames, frames[1:]):
        diff = np.abs(b - a)
        rows.append([diff.mean(), (diff > 40).mean()])
    return _norm_series(rows)


def qc_clip(clip):
    """ffmpeg QC: black, freeze, silence spans + loudness, per clip."""
    qc = {}
    if clip.has_video:
        r = subprocess.run(
            ["ffmpeg", "-v", "info", "-i", clip.path, "-an",
             "-vf", "blackdetect=d=0.5:pix_th=0.10,freezedetect=n=0.003:d=2",
             "-f", "null", "-"], capture_output=True, text=True, timeout=3600)
        qc["black_spans"] = len(re.findall(r"black_start", r.stderr))
        qc["freeze_spans"] = len(re.findall(r"freeze_start", r.stderr))
    if clip.has_audio:
        r = subprocess.run(
            ["ffmpeg", "-v", "info", "-i", clip.path, "-vn",
             "-af", "silencedetect=n=-45dB:d=2,loudnorm=print_format=json",
             "-f", "null", "-"], capture_output=True, text=True, timeout=3600)
        qc["silence_spans"] = len(re.findall(r"silence_start", r.stderr))
        m = re.search(r'"input_i"\s*:\s*"(-?[\d.]+)"', r.stderr)
        qc["lufs"] = float(m.group(1)) if m else None
        m = re.search(r'"input_tp"\s*:\s*"(-?[\d.]+)"', r.stderr)
        qc["true_peak"] = float(m.group(1)) if m else None
    return qc


def colour_stats(clip):
    """Per-angle colour/exposure stats for shot matching."""
    if not clip.has_video:
        return {}
    frames = _frames_gray(clip, fps=1.0, w=80, h=45)
    if not frames:
        return {}
    arr = np.stack(frames)
    return {"mean_luma": round(float(arr.mean()), 1),
            "luma_std": round(float(arr.std()), 1)}


def export_otio(clips, out_path, fps=25.0, name="SyncingFeeling"):
    """OpenTimelineIO JSON: one track per row, clips at synced offsets."""
    def rt(seconds):
        return {"OTIO_SCHEMA": "RationalTime.1",
                "rate": fps, "value": round(seconds * fps, 3)}
    def tr(start, dur):
        return {"OTIO_SCHEMA": "TimeRange.1",
                "start_time": rt(start), "duration": rt(dur)}
    rows = {}
    for c in clips:
        rows.setdefault(c.row, []).append(c)
    tracks = []
    for row in sorted(rows):
        children, cursor = [], 0.0
        for c in sorted(rows[row], key=lambda x: x.offset):
            if c.offset > cursor + 0.001:
                children.append({"OTIO_SCHEMA": "Gap.1", "name": "gap",
                                 "source_range": tr(0, c.offset - cursor)})
            dur = visible_dur(c)
            children.append({
                "OTIO_SCHEMA": "Clip.2", "name": c.name,
                "source_range": tr(c.trim_in, max(dur, 0.04)),
                "media_references": {"DEFAULT_MEDIA": {
                    "OTIO_SCHEMA": "ExternalReference.1",
                    "target_url": Path(c.path).resolve().as_uri(),
                    "available_range": tr(0, c.duration)}},
                "active_media_reference_key": "DEFAULT_MEDIA",
                "metadata": {"syncingfeeling": {"method": c.method,
                                          "confidence": c.confidence,
                                          "label": c.label}}})
            cursor = max(cursor, c.offset + max(dur, 0.04))
        tracks.append({"OTIO_SCHEMA": "Track.1", "name": row,
                       "kind": "Video" if any(c.has_video for c in rows[row])
                       else "Audio", "children": children})
    doc = {"OTIO_SCHEMA": "Timeline.1", "name": name,
           "global_start_time": rt(0),
           "tracks": {"OTIO_SCHEMA": "Stack.1", "name": "tracks",
                      "children": tracks}}
    Path(out_path).write_text(json.dumps(doc, indent=2, allow_nan=False))
    return out_path


def export_ale(clips, out_path, fps=25.0):
    """Avid Log Exchange: clip list with synced start timecode."""
    lines = ["Heading", "FIELD_DELIM\tTABS", "VIDEO_FORMAT\t1080",
             f"FPS\t{fps:g}", "", "Column",
             "Name\tStart\tEnd\tDuration\tCamera\tMethod\tConfidence",
             "", "Data"]
    for c in sorted(clips, key=lambda x: (x.row, x.offset)):
        lines.append("\t".join([c.name, _tc_label(c.offset, fps),
                                _tc_label(c.offset + visible_dur(c), fps),
                                _tc_label(visible_dur(c), fps), c.row,
                                c.method, f"{c.confidence:.2f}"]))
    Path(out_path).write_text("\n".join(lines) + "\n")
    return out_path


def silence_cuts(clips, out_path, threshold_db=-45, min_silence=1.0):
    """auto-editor style: silence spans on the reference, as a cut list."""
    ref = next((c for c in clips if c.method == "reference"), None) \
        or max(clips, key=lambda c: c.duration)
    if not ref.has_audio:
        return None
    r = subprocess.run(
        ["ffmpeg", "-v", "info", "-i", ref.path, "-vn",
         "-af", f"silencedetect=n={threshold_db}dB:d={min_silence}",
         "-f", "null", "-"], capture_output=True, text=True, timeout=3600)
    starts = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", r.stderr)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", r.stderr)]
    with open(out_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["silence_start_s", "silence_end_s", "duration_s",
                    "timeline_start_s"])
        for s, e in zip(starts, ends):
            w.writerow([f"{s:.2f}", f"{e:.2f}", f"{e - s:.2f}",
                        f"{s + ref.offset:.2f}"])
    return out_path


def synced_srt(clips, out_dir, stem):
    """SRT subtitles from transcript cache, placed on the synced timeline."""
    entries = []
    for c in clips:
        cache = Path(out_dir) / "transcripts" / f"{Path(c.name).stem}.words.json"
        if not cache.exists():
            continue
        words = json.loads(cache.read_text())
        line, start = [], None
        for w in words:
            if start is None:
                start = w["start"]
            line.append(w["word"])
            if len(line) >= 8 or w["end"] - start > 4:
                entries.append((start + c.offset, w["end"] + c.offset,
                                " ".join(line)))
                line, start = [], None
        if line:
            entries.append((start + c.offset, words[-1]["end"] + c.offset,
                            " ".join(line)))
    if not entries:
        return None
    def ts(s):
        ms = int(round(s * 1000))
        return (f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:"
                f"{ms // 1000 % 60:02d},{ms % 1000:03d}")
    out = Path(out_dir) / f"{stem}.srt"
    with open(out, "w") as fh:
        for i, (a, b, text) in enumerate(sorted(entries), 1):
            fh.write(f"{i}\n{ts(a)} --> {ts(b)}\n{text}\n\n")
    return out


def contact_sheet(clips, out_path):
    """Thumbnail grid: every video angle at a common synced moment."""
    vids = [c for c in clips if c.has_video]
    if not vids:
        return None
    start = max(c.offset for c in vids)
    end = min(c.offset + visible_dur(c) for c in vids)
    t = (start + end) / 2 if end > start else vids[0].offset + 1
    thumbs = []
    tmp = Path(out_path).parent / ".syncingfeeling-thumbs"
    tmp.mkdir(exist_ok=True)
    for i, c in enumerate(vids[:12]):
        thumb = hashed_dest(tmp, c, ".jpg", f"{t - c.offset:.2f}")
        if atomic_ffmpeg(["ffmpeg", "-y", "-v", "quiet",
                          "-ss", str(max(0, t - c.offset + c.trim_in)),
                          "-i", c.path, "-frames:v", "1", "-vf",
                          "scale=320:180:force_original_aspect_ratio=decrease,"
                          "pad=320:180:(ow-iw)/2:(oh-ih)/2", "{OUT}"],
                         thumb) is not None:
            thumbs.append(thumb)
    if not thumbs:
        return None
    cols = min(4, len(thumbs))
    rows_n = math.ceil(len(thumbs) / cols)
    inputs = []
    for th in thumbs:
        inputs += ["-i", str(th)]
    layout = "|".join(f"{(i % cols) * 320}_{(i // cols) * 180}"
                       for i in range(len(thumbs)))
    Path(out_path).unlink(missing_ok=True)
    made = atomic_ffmpeg(["ffmpeg", "-y", "-v", "quiet", *inputs,
                          "-filter_complex",
                          f"xstack=inputs={len(thumbs)}:layout={layout}",
                          "{OUT}"], out_path)
    return out_path if made else None


def duplicate_takes(clips):
    """Near-duplicate clips in one group by fingerprint similarity."""
    notes = []
    by_group = {}
    for c in clips:
        by_group.setdefault(c.group, []).append(c)
    checked = 0
    for group, gclips in by_group.items():
        if len(gclips) > 60:
            continue
        for i, a in enumerate(gclips):
            for b in gclips[i + 1:]:
                if abs(a.duration - b.duration) > 2 or a.duration > 1800:
                    continue
                checked += 1
                if checked > 400:
                    return notes
                fa, fb = audio_features(a), audio_features(b)
                if not (fa.shape[1] and fb.shape[1]):
                    continue
                R, k0 = _xcorr(fa, fb)
                cands = _peaks(R, k0, fa.shape[1], fb.shape[1], 500, top=1)
                if cands and cands[0]["audio"] > 0.6 \
                        and abs(cands[0]["lag_s"]) < 2:
                    notes.append(f"{a.name} and {b.name} look like duplicate "
                                 f"takes (audio {cands[0]['audio']:.2f})")
    return notes


def optional_heavy_status():
    """Which heavy optional models are available if the user installs them."""
    import importlib.util
    def _has(mod):
        try:
            return bool(importlib.util.find_spec(mod))
        except (ImportError, ModuleNotFoundError, ValueError):
            return False
    return {name: _has(mod) for name, mod in
            [("syncnet", "syncnet_python"), ("demucs", "demucs"),
             ("pyannote", "pyannote.audio"),
             ("mediapipe", "mediapipe"), ("clip", "open_clip"),
             ("deepfilternet", "df")]}



# ---------------------------------------------------------------- heavy models (forced install)
def demucs_vocals(clip, out_dir):
    """Demucs vocal stem for a clip, cached. Needs the heavy install."""
    import shutil
    if not shutil.which("demucs") or not clip.has_audio:
        return None
    cache = Path(out_dir) / "demucs" / hashed_dest(Path(out_dir), clip, "", "demucs").name
    vocals = cache / "vocals.wav"
    if vocals.exists():
        return str(vocals)
    cache.mkdir(parents=True, exist_ok=True)
    wav = cache / "input.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "quiet", "-i", clip.path,
                    "-vn", "-ar", "44100", str(wav)], capture_output=True)
    r = subprocess.run(["demucs", "--two-stems", "vocals", "-o",
                        str(cache / "out"), str(wav)], capture_output=True)
    found = list((cache / "out").rglob("vocals.wav"))
    if r.returncode == 0 and found:
        found[0].replace(vocals)
        return str(vocals)
    return None


def pyannote_turns(clip):
    """pyannote diarisation turns [(start, end, speaker)], needs HF token."""
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    if not token or not clip.has_audio:
        return None
    try:
        from pyannote.audio import Pipeline
    except ImportError:
        return None
    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1", use_auth_token=token)
    diarization = pipeline(clip.path)
    return [(seg.start, seg.end, label)
            for seg, _, label in diarization.itertracks(yield_label=True)]


def mediapipe_pose_series(clip, fps=5.0):
    """MediaPipe pose landmark series (shoulders/wrists) for gesture sync."""
    if not clip.has_video:
        return None
    try:
        import mediapipe as mp
    except ImportError:
        return None
    frames = _frames_gray(clip, fps, w=320, h=180)
    if len(frames) < 20:
        return None
    rows = []
    with mp.solutions.pose.Pose(static_image_mode=True) as pose:
        for f in frames:
            rgb = np.stack([f, f, f], axis=-1).astype(np.uint8)
            result = pose.process(rgb)
            if result.pose_landmarks:
                lm = result.pose_landmarks.landmark
                rows.append([lm[11].x, lm[11].y, lm[12].x, lm[12].y,
                             lm[15].x, lm[15].y, lm[16].x, lm[16].y])
            else:
                rows.append([0.0] * 8)
    if np.mean([any(r) for r in rows]) < 0.1:
        return None
    return _norm_series(rows)


def clip_embedding_series(clip, fps=1.0):
    """OpenCLIP frame embeddings: scene-content matching across angles."""
    if not clip.has_video:
        return None
    try:
        import open_clip
        import torch
        from PIL import Image
    except ImportError:
        return None
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k")
    model.eval()
    frames = _frames_gray(clip, fps, w=224, h=224)
    if len(frames) < 10:
        return None
    rows = []
    with torch.no_grad():
        for f in frames:
            img = Image.fromarray(f.astype(np.uint8)).convert("RGB")
            feat = model.encode_image(preprocess(img).unsqueeze(0))
            feat = feat / feat.norm(dim=-1, keepdim=True)
            rows.append(feat.numpy().flatten())
    return _norm_series(np.array(rows))


def syncnet_offset(clip):
    """SyncNet lip-sync offset in frames for a clip, if installed."""
    try:
        from syncnet_python import SyncNetPipeline
    except ImportError:
        return None
    try:
        pipe = SyncNetPipeline()
        offsets, confs, dists, *_ = pipe.inference(clip.path)
        if offsets:
            return offsets[0] / max(clip.fps or 25, 1), confs[0]
    except Exception:
        return None
    return None


def deepfilter_denoise(clip, out_dir):
    """DeepFilterNet denoised copy of clip audio, cached."""
    import shutil
    if not shutil.which("deepFilter") or not clip.has_audio:
        return None
    cache = Path(out_dir) / "deepfilter"
    cache.mkdir(parents=True, exist_ok=True)
    wav = hashed_dest(cache, clip, ".wav", "deepfilter")
    if not wav.exists():
        subprocess.run(["ffmpeg", "-y", "-v", "quiet", "-i", clip.path,
                        "-vn", "-ar", "48000", str(wav)], capture_output=True)
    r = subprocess.run(["deepFilter", str(wav), "-o", str(cache)],
                       capture_output=True)
    enhanced = cache / (Path(clip.name).stem + "_DeepFilterNet3.wav")
    return str(enhanced) if enhanced.exists() else None


def run(folder, out_dir=None, fps=None, faces=True, drift=True,
        group_mode="auto", transcript=False, transcript_model="small",
        correct_drift=False, transcode_silly=False, fix_fps=False,
        progress=log, threshold=0.08, accuracy=3, order="auto",
        last_try=False, track_settings=None, time_source="auto",
        omit_exts=(), prefer_proxies=False, join_spanned_clips=False,
        takes=False, remove_common_gaps=False, trim_recorder=False,
        trim_heads_tails=0.0, delete_short=0.0, unsynced_mode="keep",
        label_mode="colour", name_prefix="", replace_audio=False,
        storyline=False, replaced_compounds=False, bake=False,
        drift_render=False, export_aaf_file=False, metadata=False,
        locked_tracks=(), path_map=None, template="", stages_out=None,
        forbidden_pairs=(), forbidden_shifts=None, cache=True,
        methods=(), export_edl_file=False, reference_file=None,
        markers=None, ignore_hours=False, audio_offset_frames=0,
        preset="sound", smartswitch=False, export_otio_file=False,
        export_ale_file=False, qc=False, silence_cut_list=False,
        contact=False, clock_offsets=()):
    if fps is not None and (not math.isfinite(fps) or fps <= 0 or fps > 240):
        raise ValueError(f"Invalid fps: {fps}")
    if preset == "sound":
        # Daedal-style: sound only. No timestamp/timecode priors in pair
        # scoring, no transcript. Clips with no usable sound fall through
        # to camera-clock learning, then content matching (face/visual/
        # lip/series), then file time, in that order.
        order = "ignore"
        transcript = False
    elif preset == "speech":
        threshold = min(threshold, 0.06)
    elif preset == "music":
        threshold = max(threshold, 0.12)
        accuracy = max(accuracy, 4)
    folders = folder if isinstance(folder, (list, tuple)) else [folder]
    folder = Path(folders[0]).expanduser()
    is_timeline = len(folders) == 1 and \
        folder.suffix.lower() in (".xml", ".fcpxml", ".aaf")
    out_dir = Path(out_dir).expanduser() if out_dir else (
        folder.parent / "SyncingFeeling-output" if is_timeline or len(folders) > 1
        else folder / "SyncingFeeling-output")
    if not is_timeline and out_dir.resolve() == folder.resolve():
        out_dir = folder / "SyncingFeeling-output"
        progress(f"Output folder cannot be the shoot folder; using {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    global CACHE_DIR
    CACHE_DIR = str(out_dir / ".syncingfeeling-cache") if cache else None
    if is_timeline:
        settings = load_settings()
        merged_map = {**settings.get("path_map", {}), **(path_map or {})}
        clips, tl_fps, nle = import_timeline(folder, merged_map,
                                             locked_tracks, progress)
        fps = fps or tl_fps
        progress(f"Timeline import ({nle}), locked: {locked_tracks or 'none'}")
        missing = [c for c in clips if not Path(c.path).exists()]
        for c in missing:
            c.notes.append(f"missing media: {c.path} - relink via path_map")
            progress(f"  MISSING {c.name}: {c.path}")
    elif len(folders) > 1:
        clips = scan_many(folders, group_mode, omit_exts=omit_exts,
                          prefer_proxies=prefer_proxies,
                          time_source=time_source)
        progress("Combined folders: " + ", ".join(str(f) for f in folders))
    else:
        clips = scan(folder, group_mode, omit_exts=omit_exts,
                     prefer_proxies=prefer_proxies, time_source=time_source)
    # never ingest our own output folder
    clips = [c for c in clips if out_dir not in Path(c.path).parents]
    if len(clips) < 2:
        raise ValueError(f"Found {len(clips)} media file(s) in {folder} - need at least 2.")
    apply_clock_offsets(clips, clock_offsets, progress)
    progress(f"Found {len(clips)} clips in "
             f"{len({c.group for c in clips})} group(s): "
             + ", ".join(sorted({c.group for c in clips})))
    # audio analysis happens in parallel inside align()
    global TRANSCRIPT_CACHE, TRANSCRIPT_MODEL
    TRANSCRIPT_MODEL = transcript_model
    TRANSCRIPT_CACHE = str(out_dir / "transcripts") if transcript else None
    if reference_file:
        ref_clip = probe(reference_file)
        if ref_clip:
            ref_clip.group = ref_clip.row = "Reference"
            ref_clip.locked = True
            ref_clip.notes.append("supplied reference (e.g. live-stream recording)")
            clips.append(ref_clip)
            progress(f"Reference file: {ref_clip.name}")
    if join_spanned_clips:
        clips = join_spanned(clips, out_dir, progress)
    if preset == "filetime":
        ref = max(clips, key=lambda c: (c.duration, not c.has_video))
        for c in clips:
            c.offset = c.created - ref.created
            c.method = "reference" if c is ref else "filetime"
            c.confidence = 1.0 if c is ref else 0.5
        assign_rows(clips)
    elif preset == "camera" and len({c.group for c in clips}) > 1:
        align_camera(clips, progress=progress, threshold=threshold)
    else:
        align(clips, faces=faces, drift=drift, transcript=transcript,
              progress=progress, threshold=threshold, accuracy=accuracy,
              order=order, last_try=last_try, track_settings=track_settings,
              forbidden_pairs=forbidden_pairs,
              forbidden_shifts=forbidden_shifts, stages_out=stages_out,
              methods=methods, markers=markers, ignore_hours=ignore_hours,
              pair_faces=(preset != "sound"))
    if audio_offset_frames:
        off_fps = fps
        if not off_fps:
            vids = [c.fps for c in clips if c.has_video and c.fps]
            off_fps = sorted(vids)[len(vids) // 2] if vids else 25.0
        for c in clips:
            if not c.has_video:
                c.offset += audio_offset_frames / off_fps
                c.notes.append(f"audio offset {audio_offset_frames:+d} frames")
    if clips and min(c.offset for c in clips) < 0:
        shift = -min(c.offset for c in clips)
        for c in clips:
            c.offset += shift
    assign_rows(clips)
    if takes:
        mark_takes(clips)
        for c in clips:
            if c.take > 1:
                c.disabled = True
                c.notes.append(f"take {c.take} (muted, master is take 1)")
    clips = shape_timeline(clips, remove_common_gaps, trim_recorder,
                           trim_heads_tails, delete_short, progress)
    clips = apply_unsynced_placement(clips, unsynced_mode)
    # format problems: report always, transcode only if asked
    tl_fps = fps
    if tl_fps is None:
        vids = [c.fps for c in clips if c.has_video and c.fps]
        tl_fps = sorted(vids)[len(vids) // 2] if vids else 25.0
    tl_fps, _, _ = _rate(tl_fps)
    for c in clips:
        issues = format_issues(c, tl_fps)
        if not issues:
            continue
        fps_issue = any("fps in a" in i or "variable" in i for i in issues)
        silly = [i for i in issues if "fps in a" not in i]
        want = (transcode_silly and silly) or (fix_fps and fps_issue)
        if want and c.has_video:
            done = transcode_clip(c, out_dir,
                                  target_fps=tl_fps if fix_fps and fps_issue else None,
                                  progress=progress)
            if done:
                _, mode = done
                c.notes.append((f"rewrapped lossless to MOV ({'; '.join(issues)})"
                                if mode == "rewrap" else
                                "transcoded to ProRes LT" +
                                (f" at {tl_fps:g} fps" if fix_fps and fps_issue else "") +
                                f" ({'; '.join(issues)})"))
            else:
                c.notes.append(f"rewrap/transcode failed ({'; '.join(issues)})")
        else:
            c.notes.append(f"format: {'; '.join(issues)} - tick transcode/fix-fps "
                           f"to write a ProRes copy in the output folder")
            progress(f"  {c.name}: {'; '.join(issues)}")
    if drift_render:
        for c in clips:
            dest = render_drift_audio(c, out_dir, progress)
            if dest:
                c.notes.append(f"drift-corrected audio rendered: {dest.name} "
                               f"(A/B against original)")
    if bake:
        bake_media(clips, out_dir, progress)
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", template).strip("-.") if template else ""
    stem = stem or ("syncingfeeling-" +
                        re.sub(r"[^A-Za-z0-9]+", "-", folder.stem).strip("-"))
    xml_path = out_dir / f"{stem}.xml"
    used_fps = export_xml(clips, xml_path, fps=fps, name=f"SyncingFeeling {folder.name}",
                          correct_drift=correct_drift, label_mode=label_mode,
                          name_prefix=name_prefix, replace_audio=replace_audio,
                          metadata=metadata)
    mc_path = out_dir / f"{stem}-multicam.fcpxml"
    export_fcpxml_multicam(clips, mc_path, fps=fps,
                           name=f"SyncingFeeling Multicam {folder.name}",
                           storyline=storyline,
                           replaced_compounds=replaced_compounds,
                           label_mode=label_mode)
    if export_aaf_file:
        try:
            export_aaf(clips, out_dir / f"{stem}.aaf", fps=fps,
                       name=f"SyncingFeeling {folder.name}", progress=progress)
        except Exception as e:
            progress(f"AAF export failed ({e}) - XML exports still written")
    def _optional(label, fn):
        try:
            return fn()
        except Exception as e:
            progress(f"{label} failed ({e}) - other exports still written")
            return None
    if export_edl_file:
        _optional("EDL", lambda: export_edl(
            clips, out_dir / f"{stem}.edl", fps=used_fps,
            name=f"SyncingFeeling {folder.name}"))
        progress(f"EDL (Vegas/EDIUS) -> {out_dir / (stem + '.edl')}")
    if smartswitch:
        ss = _optional("SmartSwitch", lambda: export_smartswitch(
            clips, out_dir / f"{stem}-smartswitch.xml", fps=used_fps))
        progress(f"SmartSwitch first pass -> {ss}" if ss
                 else "SmartSwitch: fewer than 2 video angles, skipped")
    if export_otio_file:
        _optional("OTIO", lambda: export_otio(
            clips, out_dir / f"{stem}.otio", fps=used_fps,
            name=f"SyncingFeeling {folder.name}"))
        progress(f"OTIO -> {out_dir / (stem + '.otio')}")
    if export_ale_file:
        _optional("ALE", lambda: export_ale(
            clips, out_dir / f"{stem}.ale", fps=used_fps))
        progress(f"ALE -> {out_dir / (stem + '.ale')}")
    if qc:
        report = {c.path: {**qc_clip(c), **colour_stats(c)} for c in clips}
        (out_dir / f"{stem}-qc.json").write_text(
            json.dumps(report, indent=2, allow_nan=False))
        progress(f"QC report -> {out_dir / (stem + '-qc.json')}")
    if silence_cut_list:
        sc = _optional("Silence cuts", lambda: silence_cuts(
            clips, out_dir / f"{stem}-silence-cuts.csv"))
        progress(f"Silence cuts -> {sc}" if sc else "Silence cuts: no audio")
    if contact:
        cs = _optional("Contact sheet", lambda: contact_sheet(
            clips, out_dir / f"{stem}-contact.jpg"))
        progress(f"Contact sheet -> {cs}" if cs else "Contact sheet failed")
    srt = _optional("SRT", lambda: synced_srt(clips, out_dir, stem))
    if srt:
        progress(f"Synced subtitles -> {srt}")
    for note in _optional("Duplicate check", lambda: duplicate_takes(clips)) or []:
        progress(f"Duplicate check: {note}")
    write_reports(clips, out_dir, stem)
    save_project(clips, {"folder": str(folder), "fps": fps},
                 out_dir / f"{stem}.syncingfeeling.json")
    hist = load_settings().get("export_history", [])
    hist.append({"when": time.strftime("%Y-%m-%d %H:%M"),
                 "folder": str(folder), "xml": str(xml_path)})
    save_settings({"export_history": hist[-20:]})
    progress(f"Stacked timeline {used_fps:g} fps -> {xml_path}")
    progress(f"Multicam clip (Speed Editor angles) -> {mc_path}")
    return clips, xml_path


def main(argv=None):
    ap = argparse.ArgumentParser(description="SyncingFeeling: sync multicam clips, export Resolve XML")
    ap.add_argument("folder", nargs="+",
                    help="shoot folder(s), or timeline .xml/.fcpxml/.aaf to round-trip")
    ap.add_argument("--out", default=None)
    ap.add_argument("--fps", type=float, default=None,
                    help="timeline fps (default: most common camera fps; 25, 29.97, ...)")
    ap.add_argument("--no-faces", action="store_true")
    ap.add_argument("--transcript", action="store_true",
                    help="speech word-timing assist (needs mlx-whisper or faster-whisper)")
    ap.add_argument("--transcript-model", choices=["small", "turbo"], default="small")
    ap.add_argument("--transcode-silly", action="store_true",
                    help="rewrap (preferred) or transcode Resolve-unfriendly formats into output folder")
    ap.add_argument("--fix-fps", action="store_true",
                    help="convert clips at a different fps to timeline fps, per track, in output folder")
    ap.add_argument("--correct-drift", action="store_true",
                    help="write drift speed changes into the XML (verify end sync)")
    ap.add_argument("--no-drift", action="store_true")
    ap.add_argument("--group", choices=["auto", "folder", "camera", "each"], default="auto")
    ap.add_argument("--threshold", type=float, default=0.08, help="match threshold")
    ap.add_argument("--clock-offset", action="append", default=[],
                    help="camera clock correction, repeatable: Cam2=+1h means "
                         "that camera's clock reads 1h ahead (e.g. still on DST)")
    ap.add_argument("--accuracy", type=int, choices=[1,2,3,4,5], default=3)
    ap.add_argument("--order", choices=["auto","alternate","as-is","date","filename","ignore"], default="auto")
    ap.add_argument("--last-try", action="store_true")
    ap.add_argument("--time-source", choices=["auto","start","stop","timecode","ixml"], default="auto")
    ap.add_argument("--wave-source", default="all",
                    help="all|mix|auto|first-stream|first-channel|channel:N")
    ap.add_argument("--track-settings", default=None, help="JSON file: {group: {wave_source, order, accuracy}}")
    ap.add_argument("--omit-ext", action="append", default=[])
    ap.add_argument("--prefer-proxies", action="store_true")
    ap.add_argument("--join-spanned", action="store_true")
    ap.add_argument("--takes", action="store_true")
    ap.add_argument("--remove-common-gaps", action="store_true")
    ap.add_argument("--trim-recorder", action="store_true")
    ap.add_argument("--trim-heads-tails", type=float, default=0.0)
    ap.add_argument("--delete-short", type=float, default=0.0)
    ap.add_argument("--unsynced", choices=["keep","end","remove","order-only"], default="keep")
    ap.add_argument("--label", choices=["colour","name","role","disable","none"], default="colour")
    ap.add_argument("--name-prefix", default="")
    ap.add_argument("--replace-audio", action="store_true")
    ap.add_argument("--storyline", action="store_true")
    ap.add_argument("--replaced-compounds", action="store_true")
    ap.add_argument("--bake", action="store_true", help="baked good-audio media files")
    ap.add_argument("--drift-render", action="store_true")
    ap.add_argument("--aaf", action="store_true", help="also export AAF (needs pyaaf2)")
    ap.add_argument("--metadata", action="store_true")
    ap.add_argument("--locked-track", action="append", default=[])
    ap.add_argument("--template", default="", help="output filename stem")
    ap.add_argument("--watch", action="store_true", help="watch folder for new shoots")
    ap.add_argument("--separate", action="store_true",
                    help="multiple folders = separate exports (default: combine into one shoot)")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--methods", default="",
                    help="extra sync methods, comma list: timecode,ltc,qr,clap")
    ap.add_argument("--edl", action="store_true", help="also export CMX3600 EDL")
    ap.add_argument("--markers", default=None,
                    help="JSON file {filename: sync-point seconds}")
    ap.add_argument("--ignore-hours", action="store_true",
                    help="timecode sync ignoring the hour (Premiere-style)")
    ap.add_argument("--audio-offset-frames", type=int, default=0,
                    help="shift audio-only clips by N frames (-100..100)")
    ap.add_argument("--preset", choices=["filetime", "camera", "sound", "speech", "music", "mixed"],
                    default="sound", help="sound = per-clip audio; camera = one folder one clock, anchor by sound")
    ap.add_argument("--otio", action="store_true", help="export OpenTimelineIO")
    ap.add_argument("--ale", action="store_true", help="export Avid ALE")
    ap.add_argument("--qc", action="store_true", help="QC + colour/loudness report")
    ap.add_argument("--silence-cuts", action="store_true")
    ap.add_argument("--contact-sheet", action="store_true")
    ap.add_argument("--smartswitch", action="store_true",
                    help="export SmartSwitch first-pass angle cuts")
    ap.add_argument("--reference-file", default=None,
                    help="extra reference recording (e.g. live stream) to sync against")
    ap.add_argument("--clear-cache", action="store_true",
                    help="delete analysis caches older than 30 days and exit")
    a = ap.parse_args(argv)
    track_settings = {}
    if a.track_settings:
        track_settings = json.loads(Path(a.track_settings).read_text())
    if a.wave_source != "all":
        track_settings.setdefault("*", {})["wave_source"] = a.wave_source
    kw = dict(faces=not a.no_faces, drift=not a.no_drift, group_mode=a.group,
              transcript=a.transcript, transcript_model=a.transcript_model,
              correct_drift=a.correct_drift,
              transcode_silly=a.transcode_silly, fix_fps=a.fix_fps,
              threshold=a.threshold, accuracy=a.accuracy, order=a.order,
              last_try=a.last_try, track_settings=track_settings,
              time_source=a.time_source, omit_exts=a.omit_ext,
              clock_offsets=a.clock_offset,
              prefer_proxies=a.prefer_proxies,
              join_spanned_clips=a.join_spanned, takes=a.takes,
              remove_common_gaps=a.remove_common_gaps,
              trim_recorder=a.trim_recorder,
              trim_heads_tails=a.trim_heads_tails,
              delete_short=a.delete_short, unsynced_mode=a.unsynced,
              label_mode=a.label, name_prefix=a.name_prefix,
              replace_audio=a.replace_audio, storyline=a.storyline,
              replaced_compounds=a.replaced_compounds, bake=a.bake,
              drift_render=a.drift_render, export_aaf_file=a.aaf,
              metadata=a.metadata, locked_tracks=a.locked_track,
              template=a.template, cache=not a.no_cache,
              methods=tuple(m for m in a.methods.split(",") if m),
              export_edl_file=a.edl, reference_file=a.reference_file,
              markers=json.loads(Path(a.markers).read_text()) if a.markers else None,
              ignore_hours=a.ignore_hours,
              audio_offset_frames=a.audio_offset_frames,
              preset=a.preset, smartswitch=a.smartswitch,
              export_otio_file=a.otio, export_ale_file=a.ale, qc=a.qc,
              silence_cut_list=a.silence_cuts, contact=a.contact_sheet)
    if a.clear_cache:
        n = 0
        roots = [Path(f).expanduser() for f in a.folder] or [Path.cwd()]
        for root in roots:
            for cache_dir in root.rglob(".syncingfeeling-cache"):
                for f in cache_dir.glob("*.npz"):
                    if time.time() - f.stat().st_mtime > 30 * 86400:
                        f.unlink(); n += 1
        print(f"Cleared {n} old cache file(s)")
        return 0
    if a.watch:
        watch_folder(a.folder[0], a.out, **kw)
        return 0
    if len(a.folder) > 1 and not a.separate:
        # default: several folders = one combined shoot (camera folders,
        # recorder folder), one synced timeline
        clips, xml_path = run(a.folder, a.out, a.fps, **kw)
    else:
        xml_path = None
        for folder in a.folder:  # --separate: one export per input
            out = a.out
            if out and len(a.folder) > 1:
                out = str(Path(out) / Path(folder).stem)
            clips, xml_path = run(folder, out, a.fps, **kw)
    for c in sorted(clips, key=lambda c: (c.group, c.offset)):
        print(f"{c.group:20s} {c.name:35s} @{c.offset:9.3f}s  {c.method:9s} "
              f"conf {c.confidence:.2f}  {'; '.join(c.notes)}")
    print(f"\nResolve: File > Import > Timeline > {xml_path}")
    print("Keep 'Automatically import source clips into media pool' ticked.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
