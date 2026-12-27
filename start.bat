@echo off
rem SyncingFeeling Windows launcher
cd /d %~dp0
where ffmpeg >nul 2>nul || echo Install ffmpeg first: winget install Gyan.FFmpeg
if not exist .venv (
  python -m venv .venv
  .venv\Scripts\pip install numpy opencv-python-headless pyaaf2 faster-whisper
  echo Installing heavy models ^(several GB^)...
  for %%p in (torch torchaudio demucs pyannote.audio whisperx mediapipe open-clip-torch DeepFilterNet syncnet-python Pillow) do .venv\Scripts\pip install --quiet %%p
)
.venv\Scripts\python app.py
