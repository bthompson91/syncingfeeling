# SyncingFeeling native app (Tauri v2)

Native shell for macOS, Windows and Linux. The sync engine stays Python
(`../syncingfeeling.py`); this app owns the window, native folder pickers,
drag-and-drop, live log/progress, and opening results.

## Build

Needs Rust (`cargo`). No Node: the frontend is static files in `ui/`.

    cargo build --release

Binary: `target/release/syncingfeeling-native`.

Engine location at runtime: `SYNCINGFEELING_HOME`, else
`~/source/syncingfeeling`, else beside the executable. Python:
`<engine>/.venv/bin/python` if present, else system python3.

## Status

- macOS: built and launch-verified (ad-hoc signed .app assembled manually).
- Windows/Linux: code is cross-platform (cfg'd open commands, path
  handling) but not yet built or tested there.
- Not yet: Developer ID signing/notarisation, bundling the Python engine
  and ffmpeg inside the app for distribution, full advanced-options UI
  (the web UI in `../app.py` still has every checkbox).
