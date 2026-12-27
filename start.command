#!/bin/bash
# SyncingFeeling launcher (Mac). Double-click me.
# First run creates a local .venv and installs numpy + OpenCV (face assist).
# Needs ffmpeg:  brew install ffmpeg
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  echo "First run: setting up (one minute)..."
  python3 -m venv .venv
  .venv/bin/pip install --quiet --upgrade pip
  .venv/bin/pip install --quiet numpy
  .venv/bin/pip install --quiet opencv-python-headless || \
    echo "OpenCV failed to install - face assist will be off, audio sync still works."
  .venv/bin/pip install --quiet mlx-whisper pyaaf2 || \
    echo "mlx-whisper pyaaf2 failed to install - transcript assist will be off."
fi
if [ ! -f .venv/.heavy-done ]; then
  echo "Installing heavy models (PyTorch, Demucs, pyannote, WhisperX,"
  echo "MediaPipe, CLIP, DeepFilterNet, SyncNet) - several GB, go make tea..."
  # one by one: a single incompatible package must not kill the rest
  for pkg in torch torchaudio demucs pyannote.audio mediapipe \
             open-clip-torch DeepFilterNet syncnet-python Pillow; do
    .venv/bin/pip install --quiet "$pkg" || echo "  $pkg failed - that method stays off"
  done
  touch .venv/.heavy-done
fi
if [ -z "$HF_TOKEN" ]; then
  echo "Note: pyannote diarisation needs a free HuggingFace token in HF_TOKEN"
  echo "and accepting the pyannote/speaker-diarization-3.1 model terms."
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
