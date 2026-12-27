# SyncingFeeling

Syncs everything: every camera, every recorder, every editor.
27 sync methods, true multicam for Resolve, exports for Premiere,
Final Cut, Avid, Vegas, EDIUS and OTIO.

PluralEyes replacement for DaVinci Resolve. Syncs multicam + recorder clips
with no timecode and no clap, exports a Resolve timeline (FCP7 XML).

## Run it (Mac)

Double-click `start.command` (Mac), `start.bat` (Windows) or run
`start.sh` (Linux). First run is the big one: it creates a local `.venv`,
installs numpy + OpenCV + the heavy models (PyTorch, Demucs, pyannote,
MediaPipe, CLIP, DeepFilterNet, SyncNet - several GB, installed one by one
so a single incompatible package just leaves that method off, and retried
on the next launch), downloads the YuNet/SFace face models into `models/`
(not bundled in git), and fetches a static ffmpeg/ffprobe into `bin/` via
the portable-ffmpeg pip package if the system has none - no separate
ffmpeg install needed. Model weights for the heavy methods download on
first use. Later launches skip all of that. Browser opens at
127.0.0.1:8791. Nothing leaves the machine.

There is also a native desktop shell in `native/` (Tauri; macOS built and
launch-verified, Windows/Linux not yet built) - see `native/README.md`.
The web UI above remains the full-featured one.

If macOS says Apple could not verify `start.command` is free of malware,
that is Gatekeeper on an unsigned download, not a detection. Right-click
(or Control-click) `start.command`, choose **Open**, then **Open** again.
That whitelists it permanently. Or System Settings > Privacy & Security >
**Open Anyway**. Cloning with git instead of downloading a zip avoids the
quarantine flag entirely.

CLI instead: `.venv/bin/python syncingfeeling.py /path/to/shoot --fps 25`

## Folder layout that works best

One subfolder per camera / recorder, or one flat folder: cameras are
identified by device metadata, filename pattern and format, clips sorted by
timestamp then filename, sequential clips from one camera share a row, and
simultaneous clips from identical cameras split onto extra rows (one camera
cannot overlap itself).

```
Shoot/
  CamA/  C0001.MP4 C0002.MP4 ...
  CamB/  ...
  Recorder/  ZOOM0001.WAV
```

Two exports: stacked timeline XML, and a true multicam FCPXML (one
multicam clip, one angle per camera row, recorder audio underneath) for
Resolve's multicam viewer and the Speed Editor CAM buttons. Import either
via File > Import > Timeline.

Optional rewrap/transcode: tick "Rewrap/transcode silly formats" and/or
"Fix fps per track". Rewrap is preferred: AVCHD MTS/M2TS/TS and other
Resolve-hostile containers with a friendly codec (H.264/HEVC) are
stream-copied to MOV in seconds, lossless, audio to PCM. Full ProRes 422 LT
transcode only for silly codecs (VP9/AV1, 10-bit 4:2:2 HEVC, VFR, opus) or
fps fixes, at timeline fps with duration preserved so sync holds. Copies
land under `transcoded/<camera>/` in the output folder; XML points at the
copies. AVCHD BDMV/STREAM card structure groups by the camera folder above
BDMV. Interlaced clips rewrap as-is; deinterlace happens only on a full
transcode. Originals untouched either way.

Output goes to `Shoot/SyncingFeeling-output/` (XML + FCPXML + JSON/CSV report), or pick a
separate output folder in the UI and the shoot folder is not written to at
all. Originals are never moved, renamed, modified or copied - read only.

## How it decides

1. **Audio fingerprint** - log-mel onset features cross-correlated between
   every pair of clips. Robust to different mics, EQ, gain, room echo.
   This does the real work, same as PluralEyes did.
2. **File time prior** - creation_time tag, then filename datetime, then
   mtime. Only breaks ties (periodic music, repeated choruses). A camera
   clock an hour wrong cannot override a strong audio match - tested.
3. **Overlap / duration** - candidates must actually overlap; longer wins.
4. **Transcript assist** (optional checkbox) - Whisper word timestamps
   (mlx-whisper on Mac, faster-whisper elsewhere; model downloads on first
   use, small or turbo). Matching 4-word phrases between clips give a lag.
   Word timing is only good to about 0.2s, so transcript places or verifies
   a clip, then audio correlation refines it to the frame. It earns its
   keep where waveform sync fails: PA feed vs distant camera mic, reverb,
   music under speech. Only clips audio could not place confidently get
   transcribed, plus the reference. Transcripts cache as
   `transcripts/<clip>.words.json` in the output folder, so re-runs are fast.
5. **Per-camera clock learning** - one confidently synced clip teaches its
   camera's clock error; the rest of that camera's clips place by corrected
   file time. Embedded timecode tags also feed the prior.
6. **Audio fingerprint** - Shazam-style spectral landmark matching, refined
   by correlation. Robust where correlation smears in reverb.
7. **Visual motion** - motion-energy and brightness-change correlation
   across angles (walking, applause, light changes; no flash needed).
8. **Lip motion** - mouth-region motion vs the reference audio envelope,
   for silent close-up cameras. Flagged, about 0.3s accuracy.
9. **Face assist** - YuNet face detection, face count/area over time.
   Consulted only when audio is ambiguous, or to rescue a clip with silent
   scratch audio. Honest limit: face movement correlates at about
   half-second resolution across angles, so it is a tie-breaker and a
   rescue, never frame-accurate sync on its own. Those clips are flagged.

Clips align as a graph (strongest links first), then all strong pairwise
offsets are solved together with outlier rejection, so one bad match cannot
drag a branch of clips with it. Click any result row for a waveform verify
view with frame nudge buttons; nudging re-exports the XML immediately.
Drift correction can be written into the XML as speed changes (opt-in
checkbox, verify end-of-clip sync in Resolve). Cycle disagreements, low confidence and
clock drift (ppm, with the Resolve speed-change fix) are reported and put
on the timeline as CHECK markers instead of failing quietly.

## Into Resolve

File > Import > Timeline, pick the XML, keep "Automatically import source
clips into media pool" ticked. Set the project timeline frame rate first if
Resolve asks. One video + one audio track per camera group; mute the camera
tracks you do not want, keep the recorder.

## Limits / next steps

- Silent clip + no faces + wrong clock = appended at end, flagged. Nothing
  can sync that; record scratch audio on everything.
- Drift correction in XML is opt-in and unverified in Resolve yet.
- Possible v2 signals: face identity embeddings (same person across
  angles), lip-motion correlation.
  These help only where audio is already ambiguous.

## Test

`python3 tests/test_synthetic.py`, `python3 tests/test_transcript.py`
and `python3 tests/test_page_js.py` (syntax-checks the web UI script) - known offsets, wrong camera clock,
silent clip, XML track check. All offsets recovered to 0 ms on synthetic
audio; real wedding audio is the real test.

## v0.5 - PluralEyes/Syncaila parity pass

Sync controls: match threshold, search accuracy 1-5, clip-order modes
(auto/alternate/as-is/date/filename/ignore), time source
(start/stop/timecode/iXML), wave source (all/first-stream/first-channel,
antiphase fix), per-track settings JSON, last-try low-threshold pass,
sync stages, analysis cache for fast re-sync, takes mode, spanned-clip
joining (GoPro chapters).

Corrections: wrong-pair and wrong-shift guided resync, delete clip/track,
undo/redo, QC player with thumbnails, next-unsynced, confidence colours,
manual nudge with waveform verify.

Round-trip: import an existing Resolve/Premiere/FCP timeline
(FCP7 XML, FCPXML, AAF), locked tracks stay fixed and trims are
preserved, path-map relinking with remembered redirections in
~/.syncingfeeling.json, prefer proxies, omit extensions, multi-sequence
(multiple inputs in one command).

Exports: stacked XML, true multicam FCPXML, AAF (needs pyaaf2),
replaced-audio angles, replaced-audio compound clips, storyline,
synced/uncertain/unsynced labelling (colour/name/role/disable),
metadata pass-through, template filename, baked good-audio media files,
rendered drift-corrected audio for A/B, project file (.syncingfeeling.json),
export history.

Shaping: remove common gaps, trim recorder to camera coverage, trim
heads/tails, delete very short clips, unsynced placement
(keep/end/remove/order-only).

Batch: --watch folder automation, Windows start.bat, MIT licence.
Not included, deliberately: licensing/trial machinery (it is free),
Premiere panel / Vegas extension, BRAW decoding (ffmpeg cannot).

## v0.6 - Premiere, Vegas, more sync methods

Premiere: FCP7 XML with replaced audio + colour labels imports directly;
optional CEP panel in `premiere-panel/` runs SyncingFeeling from inside
Premiere and imports the result. Vegas: CMX3600 EDL export (`--edl`)
plus a Vegas scripting file in `vegas/` that builds tracks from the
report JSON. EDIUS/Avid via AAF/EDL.

Extra sync methods (`--methods timecode,ltc,qr,clap`, or UI checkboxes),
used to rescue clips audio cannot place:
- timecode: embedded timecode as primary placement.
- ltc: decode linear timecode from a spare audio channel (24/25/30 fps,
  both channels tried). Tested against a synthetic LTC encoder.
- qr: QR slate timecode/epoch shown to camera (needs OpenCV).
- clap: sharpest audio transient, or brightness flash spike. Tested
  exact on synthetic claps. (Church flash ban noted - clap only there.)

## v0.7 - every sync method

`--methods` now also: identity (SFace face-identity embeddings; model downloaded
into models/ on first run, ~39MB, not bundled in git), separation (harmonic/percussive source
separation before correlation - exact lag on synthetic test), gyro
(GoPro GPMF gyro/accel motion series; parser unverified on a real GoPro
file), beat (tempo/beat-phase placement with file time), speaker
(pitch + voice-activity speaker-turn series), flicker (100 Hz mains
ripple sub-frame refinement, reported in notes), tdoa (multi-mic
path-difference diagnostics in report notes). GPS/EXIF subsecond
timestamps are read in probing and used as record-start when present.
All are rescue/refinement signals behind audio correlation, never
overriding a strong audio match.

## v0.8 - cooked-up methods (no extra devices)

More rescue signals, all from the files themselves: slide/projector
changes, applause/laughter envelope, chroma chord fingerprint, head
pose sequence, autofocus blur curve, exposure/white-balance curve,
motion/shadow centroid, phoneme-ish cepstral sequence, stereo image
movement, PA squeal/wireless dropout pattern, breath envelope,
multi-transient event sequence (clap/bell/glass/cannon), OCR on-screen
clock (needs tesseract). Plus --reference-file to sync against a
supplied reference recording such as the live-stream capture.
Excluded deliberately: ultrasonic beacon and phone-sensor methods,
which need an extra device during the shoot.

## v0.9 - besting the NLEs

Analysed Resolve (free + Studio), Premiere, FCP, Avid and Vegas native
sync. They all do waveform/timecode/in-out/marker and stop there;
Studio adds Slate Finder/ID and Multicam SmartSwitch. SyncingFeeling now
also covers: wave source auto (best channel) / mix / channel:N
(Resolve), manual sync markers file (in/out/marker), subframe 1/10
nudge (Resolve slip audio), sync-bin endpoint (rolling angles at time
T, no timecode needed unlike Resolve's), slate finder + OCR slate text
(Studio Slate Finder/ID), SmartSwitch first-pass angle cuts by face
size (Studio), ignore-hours timecode + audio offset frames (Premiere),
camera angle/name/id metadata grouping (FCP/Premiere), aux TC per
camera (Avid), speech/music/mixed content presets (Vegas). On top of
the 24 rescue methods none of them have.

## v1.0 - super syncer

From the open-source ecosystem: GCC-PHAT refinement, DTW piecewise
drift curve, shot-boundary series (PySceneDetect-style), OpenTimelineIO
and ALE export, ffmpeg QC report (black/freeze/silence/LUFS/true-peak
+ colour stats), auto-editor-style silence cut list, synced SRT from
transcripts, contact sheet at a common synced moment, duplicate-take
detection. Heavy models (SyncNet, Demucs, pyannote,
MediaPipe, CLIP, DeepFilterNet) are detected if installed
(optional_heavy_status) but never forced - no PyTorch drag-in.
Series-rescue margin raised to 0.15 after periodic synthetic footage
false-placed a silent clip twice.

## v1.1 - heavy models forced

The launchers now install the heavy models on first run:
PyTorch, Demucs (vocal stem separation), pyannote.audio (diarisation,
needs free HF_TOKEN + model terms accepted), MediaPipe
(pose/gesture series), OpenCLIP (scene-content embedding series),
DeepFilterNet (denoise), SyncNet (lip-sync offset). Several GB and a
long first run; model weights download on first use. If a package
fails on your platform SyncingFeeling still runs without it. Pose and CLIP
are tickable sync methods; Demucs/DeepFilterNet/pyannote/SyncNet
functions are wired for separation, denoise, diarisation and lip
offset respectively.

## v1.2 - multiple folders, one shoot

Point SyncingFeeling at several folders at once: one per camera, recorder
separate, wherever they live. Each folder becomes a group/row named
after that folder, subfolders inside append, duplicates ingested once,
one combined synced timeline out. UI: one folder per line, Add folder
button appends. CLI: syncingfeeling.py CamA CamB Recorder (combine is the
default now; --separate restores one export per folder). Output goes
beside the first folder unless you pick an output folder.

## v1.4 - cross-platform + open-source ready

Mac (start.command), Windows (start.bat), Linux (start.sh). Folder
picker works on all three (osascript / tkinter). THIRD_PARTY.md lists
every component and licence. Own code MIT.
