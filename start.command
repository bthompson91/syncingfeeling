#!/bin/bash
# SyncingFeeling launcher (Mac - double-click me).
# First run creates a local .venv, installs deps + heavy models (several GB),
# downloads the face models, and fetches a static ffmpeg if none is installed.
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  echo "First run: setting up (one minute)..."
  python3 -m venv .venv
fi
# Partial-venv retry: install deps whenever the import check fails,
# not only on first creation (an interrupted first run must heal).
if ! .venv/bin/python -c "import numpy, cv2, pyaaf2, mlx_whisper" >/dev/null 2>&1; then
  echo "Installing dependencies..."
  .venv/bin/pip install --quiet --upgrade pip || true
  .venv/bin/pip install --quiet numpy
  .venv/bin/pip install --quiet opencv-python-headless || \
    echo "OpenCV failed to install - face assist will be off, audio sync still works."
  .venv/bin/pip install --quiet mlx-whisper pyaaf2 || \
    echo "mlx-whisper pyaaf2 failed to install - transcript assist will be off."
fi
if [ ! -f .venv/.heavy-done ]; then
  echo "Installing heavy models (PyTorch, Demucs, pyannote,"
  echo "MediaPipe, CLIP, DeepFilterNet, SyncNet) - several GB, go make tea..."
  # one by one: a single incompatible package must not kill the rest.
  # Marker is written only if every package succeeded, so a failed
  # install is retried on the next launch instead of being forgotten.
  heavy_ok=1
  for pkg in torch torchaudio demucs pyannote.audio mediapipe \
             open-clip-torch DeepFilterNet syncnet-python Pillow; do
    .venv/bin/pip install --quiet "$pkg" || { echo "  $pkg failed - that method stays off"; heavy_ok=0; }
  done
  if [ "$heavy_ok" = 1 ]; then
    touch .venv/.heavy-done
  else
    echo "Some heavy models failed - will retry on next launch."
  fi
fi
if [ -z "$HF_TOKEN" ]; then
  echo "Note: pyannote diarisation needs a free HuggingFace token in HF_TOKEN"
  echo "and accepting the pyannote/speaker-diarization-3.1 model terms."
fi

# Fetch face models if missing or the wrong size (YuNet MIT, SFace
# Apache 2.0, OpenCV Zoo). Downloaded on first run, not bundled in git.
mkdir -p models
for spec in "face_detection_yunet_2023mar 232589 face_detection_yunet" \
            "face_recognition_sface_2021dec 38696353 face_recognition_sface"; do
  set -- $spec
  m=$1; want=$2; d="models/$m.onnx"
  u="https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/$3/$m.onnx"
  have=0
  [ -f "$d" ] && have=$(wc -c < "$d" | tr -d ' ')
  if [ "$have" != "$want" ]; then
    echo "Downloading face model $m..."
    if curl -L --fail -o "$d.tmp" "$u"; then
      mv "$d.tmp" "$d"
      have=$(wc -c < "$d" | tr -d ' ')
      [ "$have" = "$want" ] || echo "Model $m has unexpected size ($have, want $want) - will retry next launch"
    else
      rm -f "$d.tmp"
      echo "Model download failed: $m (face assist off)"
    fi
  fi
done
.venv/bin/python - <<'PY'
# Fetch static ffmpeg/ffprobe into ./bin if the system has none
# (portable-ffmpeg pip fallback; no system ffmpeg required).
import shutil, subprocess, sys
from pathlib import Path
have = (shutil.which("ffmpeg") and shutil.which("ffprobe")) or \
    (Path("bin/ffmpeg").exists() and Path("bin/ffprobe").exists())
if not have:
    print("Downloading static ffmpeg/ffprobe (one time)...")
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet",
                    "portable-ffmpeg"])
    subprocess.run([str(Path(sys.executable).parent / "static_ffmpeg"),
                    "-version"], capture_output=True)
    src = next(Path(".venv").rglob("portable_ffmpeg/binaries/*/ffmpeg*"), None)
    if src:
        Path("bin").mkdir(exist_ok=True)
        for name in ("ffmpeg", "ffprobe"):
            f = src.parent / name
            if f.exists():
                shutil.copy(f, Path("bin") / name)
                (Path("bin") / name).chmod(0o755)
    else:
        print("Could not fetch ffmpeg - install it with your package manager.")
PY
exec .venv/bin/python app.py
