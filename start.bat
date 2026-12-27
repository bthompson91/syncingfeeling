@echo off
rem SyncingFeeling Windows launcher. Mirrors start.command (Mac):
rem first run creates .venv, installs deps + heavy models (several GB),
rem downloads the face models, fetches static ffmpeg if none is installed.
setlocal EnableDelayedExpansion
cd /d "%~dp0"
where python >nul 2>nul
if errorlevel 1 (
  echo Python not found. Install it from https://www.python.org/downloads/
  echo and tick "Add python.exe to PATH", then run this again.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  echo First run: setting up ^(one minute^)...
  python -m venv .venv
  if errorlevel 1 goto fail
)
rem Partial-venv retry: install deps whenever the import check fails,
rem not only on first creation (an interrupted first run must heal).
.venv\Scripts\python -c "import numpy, cv2, pyaaf2, faster_whisper" >nul 2>nul
if errorlevel 1 (
  echo Installing dependencies...
  .venv\Scripts\pip install --quiet --upgrade pip
  .venv\Scripts\pip install --quiet numpy
  if errorlevel 1 echo numpy failed to install - SyncingFeeling will not run.
  .venv\Scripts\pip install --quiet opencv-python-headless
  if errorlevel 1 echo OpenCV failed to install - face assist will be off, audio sync still works.
  .venv\Scripts\pip install --quiet faster-whisper pyaaf2
  if errorlevel 1 echo faster-whisper pyaaf2 failed to install - transcript assist will be off.
)
if not exist ".venv\.heavy-done" (
  echo Installing heavy models ^(PyTorch, Demucs, pyannote, MediaPipe,
  echo CLIP, DeepFilterNet, SyncNet^) - several GB, go make tea...
  rem One by one: a single incompatible package must not kill the rest.
  rem Marker written only if every package succeeded, so failures
  rem are retried on the next launch instead of being forgotten.
  set HEAVY_OK=1
  for %%p in (torch torchaudio demucs pyannote.audio mediapipe open-clip-torch DeepFilterNet syncnet-python Pillow) do (
    .venv\Scripts\pip install --quiet %%p
    if errorlevel 1 (
      echo   %%p failed - that method stays off
      set HEAVY_OK=0
    )
  )
  if "!HEAVY_OK!"=="1" (
    type nul > ".venv\.heavy-done"
  ) else (
    echo Some heavy models failed - will retry on next launch.
  )
)
if not defined HF_TOKEN (
  echo Note: pyannote diarisation needs a free HuggingFace token in HF_TOKEN
  echo and accepting the pyannote/speaker-diarization-3.1 model terms.
)
rem Fetch face models if missing or the wrong size (YuNet MIT, SFace
rem Apache 2.0, OpenCV Zoo). Downloaded on first run, not bundled in git.
if not exist models mkdir models
call :model face_detection_yunet_2023mar 232589 face_detection_yunet
call :model face_recognition_sface_2021dec 38696353 face_recognition_sface
rem Fetch static ffmpeg/ffprobe into bin\ if the system has none
rem (portable-ffmpeg pip fallback; no system ffmpeg required).
where ffmpeg >nul 2>nul && where ffprobe >nul 2>nul && goto have_ffmpeg
if exist "bin\ffmpeg.exe" if exist "bin\ffprobe.exe" goto have_ffmpeg
echo Downloading static ffmpeg/ffprobe ^(one time^)...
.venv\Scripts\pip install --quiet portable-ffmpeg
.venv\Scripts\static_ffmpeg -version >nul 2>nul
if not exist bin mkdir bin
for /r .venv %%F in (ffmpeg.exe) do (
  copy /y "%%F" "bin\ffmpeg.exe" >nul
  copy /y "%%~dpFffprobe.exe" "bin\ffprobe.exe" >nul
)
if not exist "bin\ffmpeg.exe" echo Could not fetch ffmpeg - install it with: winget install Gyan.FFmpeg
:have_ffmpeg
.venv\Scripts\python app.py
set RC=!ERRORLEVEL!
if not "!RC!"=="0" (
  echo.
  echo SyncingFeeling exited with error !RC!.
  pause
)
exit /b !RC!

:model
set M=%~1
set WANT=%~2
set MDIR=%~3
set HAVE=0
for %%F in ("models\%M%.onnx") do set HAVE=%%~zF
if "%HAVE%"=="%WANT%" goto :eof
echo Downloading face model %M%...
curl -L --fail -o "models\%M%.onnx.tmp" "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/%MDIR%/%M%.onnx"
if errorlevel 1 (
  powershell -NoProfile -Command "Invoke-WebRequest -Uri 'https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/%MDIR%/%M%.onnx' -OutFile 'models\%M%.onnx.tmp'"
)
if errorlevel 1 (
  del "models\%M%.onnx.tmp" >nul 2>nul
  echo Model download failed: %M% ^(face assist off^)
  goto :eof
)
move /y "models\%M%.onnx.tmp" "models\%M%.onnx" >nul
set HAVE=0
for %%F in ("models\%M%.onnx") do set HAVE=%%~zF
if not "%HAVE%"=="%WANT%" echo Model %M% has unexpected size ^(%HAVE%, want %WANT%^) - will retry next launch
goto :eof

:fail
echo.
echo Setup failed. See the messages above.
pause
exit /b 1
