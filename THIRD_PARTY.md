# Third-party components

SyncingFeeling's own code is MIT (see LICENSE). Nothing below is
copied into this repo; everything is installed from PyPI / a package
manager, downloaded by the launchers on first run, or downloaded by
those packages on first use.

## Downloaded on first run (not bundled in git)
- models/face_detection_yunet_2023mar.onnx - YuNet, OpenCV Zoo, MIT
- models/face_recognition_sface_2021dec.onnx - SFace, OpenCV Zoo,
  Apache License 2.0 (attribution: OpenCV Zoo face_recognition_sface)
  Both fetched by the launchers from the OpenCV Zoo GitHub repo and
  size-checked on every launch.

## Installed by launchers (not redistributed here)
- numpy (BSD), OpenCV (Apache 2.0), pyaaf2 (MIT)
- mlx-whisper (MIT, Mac) / faster-whisper (MIT, Win/Linux)
- ffmpeg/ffprobe - system tool if present (LGPL/GPL depending on
  build), otherwise a static build fetched into bin/ on first run via
  the portable-ffmpeg pip package (MIT wrapper; the ffmpeg binaries
  themselves are LGPL/GPL builds). SyncingFeeling only invokes them
  as subprocesses.
- Pillow (HPND licence) - installed with the heavy models, image work
  for contact sheets / QC stills
- tesseract (Apache 2.0) - optional system tool, only used by the OCR
  clock / slate methods if already installed; never auto-installed

## Heavy models (requirements-heavy.txt, user-installed)
- PyTorch/torchaudio (BSD), Demucs (MIT), pyannote.audio (MIT code;
  diarization weights MIT but gated on HuggingFace - each user
  accepts terms and supplies their own HF_TOKEN),
  MediaPipe (Apache 2.0), OpenCLIP (MIT; LAION weights), DeepFilterNet
  (MIT/Apache 2.0), syncnet-python (check upstream weights terms
  before commercial redistribution)
