# Third-party components

SyncingFeeling's own code is MIT (see LICENSE). Nothing below is
copied into this repo except the two ONNX models; everything else is
installed by the user from PyPI / their package manager, or
downloaded by those packages on first use.

## Bundled in this repo
- models/face_detection_yunet_2023mar.onnx - YuNet, OpenCV Zoo, MIT
- models/face_recognition_sface_2021dec.onnx - SFace, OpenCV Zoo,
  Apache License 2.0 (attribution: OpenCV Zoo face_recognition_sface)

## Installed by launchers (not redistributed here)
- numpy (BSD), OpenCV (Apache 2.0), pyaaf2 (MIT)
- mlx-whisper (MIT, Mac) / faster-whisper (MIT, Win/Linux)
- ffmpeg - user-installed system tool, LGPL/GPL depending on build;
  SyncingFeeling only invokes it as a subprocess

## Heavy models (requirements-heavy.txt, user-installed)
- PyTorch/torchaudio (BSD), Demucs (MIT), pyannote.audio (MIT code;
  diarization weights MIT but gated on HuggingFace - each user
  accepts terms and supplies their own HF_TOKEN), WhisperX (BSD-2),
  MediaPipe (Apache 2.0), OpenCLIP (MIT; LAION weights), DeepFilterNet
  (MIT/Apache 2.0), syncnet-python (check upstream weights terms
  before commercial redistribution)
