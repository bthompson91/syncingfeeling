#!/bin/bash
# SyncingFeeling Linux launcher
set -e
cd "$(dirname "$0")"
command -v ffmpeg >/dev/null || { echo "Install ffmpeg first (apt/dnf/pacman install ffmpeg)"; exit 1; }
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv
  .venv/bin/pip install --quiet --upgrade pip
  .venv/bin/pip install --quiet numpy opencv-python-headless pyaaf2 faster-whisper || true
  echo "Installing heavy models (several GB)..."
  .venv/bin/pip install -r requirements-heavy.txt || \
    echo "Some heavy models failed - SyncingFeeling still runs without them."
fi

# fetch face models if missing (YuNet MIT, SFace Apache 2.0, OpenCV Zoo)
for m in face_detection_yunet_2023mar face_recognition_sface_2021dec; do
  d="models/$m.onnx"
  case $m in *yunet*) u="https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/$m.onnx";;
             *) u="https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/$m.onnx";; esac
  [ -s "$d" ] || curl -L --fail -o "$d" "$u" || echo "Model download failed: $m (face assist off)"
done
.venv/bin/python - <<'PYEOF'
# fetch static ffmpeg/ffprobe into ./bin if the system has none
import shutil, subprocess, sys
from pathlib import Path
if not shutil.which("ffprobe") and not Path("bin/ffprobe").exists():
    print("Downloading static ffmpeg/ffprobe (one time)...")
    subprocess.run([sys.executable,"-m","pip","install","--quiet","portable-ffmpeg"])
    subprocess.run([str(Path(sys.executable).parent/"static_ffmpeg"),"-version"],
                   capture_output=True)
    src = next(Path(".venv").rglob("portable_ffmpeg/binaries/*/ffmpeg"), None)
    if src:
        Path("bin").mkdir(exist_ok=True)
        for name in ("ffmpeg","ffprobe"):
            shutil.copy(src.parent/name, Path("bin")/name)
            (Path("bin")/name).chmod(0o755)
PYEOF
exec .venv/bin/python app.py
