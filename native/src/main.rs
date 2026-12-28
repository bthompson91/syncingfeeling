// SyncingFeeling native shell (Tauri v2).
// The sync engine stays Python (syncingfeeling.py); this shell owns the
// window, native folder pickers, drag-drop, and streaming the engine's
// stdout into the UI. Cross-platform: macOS / Windows / Linux.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use serde::Serialize;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use tauri::{AppHandle, Emitter, Manager, State};

struct Running(Mutex<Option<Child>>);

#[derive(Serialize, Clone)]
struct Progress {
    done: u64,
    total: u64,
}

#[derive(Serialize)]
struct RunResult {
    ok: bool,
    code: Option<i32>,
    out_dir: String,
    report_json: Option<String>,
    summary: Option<String>,
}

/// Where the Python engine lives. Dev: SYNCINGFEELING_HOME, then
/// ~/source/syncingfeeling, then beside the executable, then cwd.
fn engine_dir() -> PathBuf {
    if let Ok(p) = std::env::var("SYNCINGFEELING_HOME") {
        let p = PathBuf::from(p);
        if p.join("syncingfeeling.py").exists() {
            return p;
        }
    }
    if let Some(home) = home_dir() {
        let p = home.join("source").join("syncingfeeling");
        if p.join("syncingfeeling.py").exists() {
            return p;
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for cand in [dir.to_path_buf(), dir.join(".."), dir.join("../.."),
                         dir.join("../../..")] {
                if cand.join("syncingfeeling.py").exists() {
                    return cand.canonicalize().unwrap_or(cand);
                }
            }
        }
    }
    PathBuf::from(".")
}

fn home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
}

fn python_for(engine: &Path) -> PathBuf {
    let venv = if cfg!(windows) {
        engine.join(".venv").join("Scripts").join("python.exe")
    } else {
        engine.join(".venv").join("bin").join("python")
    };
    if venv.exists() {
        venv
    } else if cfg!(windows) {
        PathBuf::from("python")
    } else {
        PathBuf::from("python3")
    }
}

#[tauri::command]
fn pick_folders(multi: bool) -> Vec<String> {
    let dlg = rfd::FileDialog::new().set_title(if multi {
        "Choose shoot folder(s)"
    } else {
        "Choose the output folder"
    });
    if multi {
        dlg.pick_folders()
            .unwrap_or_default()
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect()
    } else {
        dlg.pick_folder()
            .map(|p| vec![p.to_string_lossy().into_owned()])
            .unwrap_or_default()
    }
}

fn open_with_system(path: &str, app: Option<&str>) -> Result<(), String> {
    let mut cmd;
    if cfg!(target_os = "macos") {
        cmd = Command::new("open");
        if let Some(a) = app {
            cmd.arg("-a").arg(a);
        }
        cmd.arg(path);
    } else if cfg!(windows) {
        cmd = Command::new("explorer");
        cmd.arg(path);
    } else {
        cmd = Command::new("xdg-open");
        cmd.arg(path);
    }
    cmd.spawn().map(|_| ()).map_err(|e| e.to_string())
}

#[tauri::command]
fn open_path(path: String) -> Result<(), String> {
    open_with_system(&path, None)
}

#[tauri::command]
fn open_in_resolve(path: String) -> Result<(), String> {
    if cfg!(target_os = "macos") {
        open_with_system(&path, Some("DaVinci Resolve"))
    } else {
        open_with_system(&path, None)
    }
}

#[tauri::command]
fn cancel_sync(state: State<Running>) -> bool {
    if let Some(mut child) = state.0.lock().unwrap().take() {
        let _ = child.kill();
        true
    } else {
        false
    }
}

#[tauri::command]
async fn run_sync(
    app: AppHandle,
    folders: Vec<String>,
    out: String,
    fps: String,
    group: String,
    faces: bool,
    drift: bool,
    transcript: bool,
    extra: Vec<String>,
    clock_offsets: String,
) -> Result<RunResult, String> {
    if folders.is_empty() {
        return Err("Add at least one shoot folder.".into());
    }
    let engine = engine_dir();
    let script = engine.join("syncingfeeling.py");
    if !script.exists() {
        return Err(format!(
            "Engine not found at {}. Set SYNCINGFEELING_HOME to the SyncingFeeling folder.",
            script.display()
        ));
    }
    let mut cmd = Command::new(python_for(&engine));
    cmd.arg(&script).args(&folders);
    if !out.trim().is_empty() {
        cmd.arg("--out").arg(out.trim());
    }
    if !fps.trim().is_empty() {
        cmd.arg("--fps").arg(fps.trim());
    }
    if !group.trim().is_empty() && group != "auto" {
        cmd.arg("--group").arg(group.trim());
    }
    if !faces {
        cmd.arg("--no-faces");
    }
    if !drift {
        cmd.arg("--no-drift");
    }
    if transcript {
        cmd.arg("--transcript");
    }
    // advanced toggles, allowlisted flags only
    const ALLOWED: &[&str] = &[
        "--transcode-silly", "--fix-fps", "--correct-drift", "--aaf",
        "--edl", "--otio", "--ale", "--qc", "--replace-audio",
        "--replaced-compounds", "--bake", "--drift-render",
        "--join-spanned", "--takes", "--remove-common-gaps",
        "--trim-recorder", "--prefer-proxies", "--last-try",
        "--smartswitch", "--silence-cuts", "--contact-sheet",
        "--metadata", "--storyline",
    ];
    for spec in clock_offsets.split(',') {
        let spec = spec.trim();
        if spec.contains('=') {
            cmd.arg("--clock-offset").arg(spec);
        }
    }
    for flag in &extra {
        if ALLOWED.contains(&flag.as_str()) {
            cmd.arg(flag);
        }
    }
    cmd.current_dir(&engine)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd.spawn().map_err(|e| format!("Could not start engine: {e}"))?;
    let stdout = child.stdout.take().ok_or("no stdout")?;
    let stderr = child.stderr.take().ok_or("no stderr")?;

    // stderr forwarded as log lines too
    let app_err = app.clone();
    std::thread::spawn(move || {
        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
            let _ = app_err.emit("log", line);
        }
    });

    // store child so Cancel can kill it; poll instead of wait so the
    // stored handle stays the single owner
    let state = app.state::<Running>();
    *state.0.lock().unwrap() = Some(child);

    let mut out_dir = out.trim().to_string();
    for line in BufReader::new(stdout).lines().map_while(Result::ok) {
        if let Some(rest) = line.strip_prefix("PROGRESS ") {
            if let Some((d, t)) = rest.split_once('/') {
                if let (Ok(done), Ok(total)) = (d.trim().parse(), t.trim().parse()) {
                    let _ = app.emit("progress", Progress { done, total });
                }
            }
        }
        if out_dir.is_empty() {
            // engine prints output paths; remember the folder of any xml written
            if line.contains(".xml") || line.contains(".fcpxml") {
                if let Some(p) = line.split_whitespace().find(|w| w.contains('/')) {
                    if let Some(parent) = Path::new(p.trim_matches('"')).parent() {
                        out_dir = parent.to_string_lossy().into_owned();
                    }
                }
            }
        }
        let _ = app.emit("log", line);
    }

    let code = loop {
        let mut guard = state.0.lock().unwrap();
        match guard.as_mut() {
            Some(child) => match child.try_wait() {
                Ok(Some(status)) => {
                    *guard = None;
                    break status.code();
                }
                Ok(None) => {
                    drop(guard);
                    std::thread::sleep(std::time::Duration::from_millis(100));
                }
                Err(_) => {
                    *guard = None;
                    break None;
                }
            },
            None => break None, // cancelled
        }
    };

    if out_dir.is_empty() {
        // engine default: SyncingFeeling-output beside first folder
        if let Some(parent) = Path::new(&folders[0]).parent() {
            out_dir = parent
                .join("SyncingFeeling-output")
                .to_string_lossy()
                .into_owned();
        }
    }

    // find report json + a one-line summary
    let mut report_json = None;
    let mut summary = None;
    if let Ok(entries) = std::fs::read_dir(&out_dir) {
        for e in entries.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            if name.ends_with("-report.json") {
                report_json = Some(e.path().to_string_lossy().into_owned());
                if let Ok(text) = std::fs::read_to_string(e.path()) {
                    if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
                        summary = summarise(&v);
                    }
                }
            }
        }
    }

    Ok(RunResult {
        ok: code == Some(0),
        code,
        out_dir,
        report_json,
        summary,
    })
}

fn summarise(v: &serde_json::Value) -> Option<String> {
    let clips = v.as_array().or_else(|| v.get("clips").and_then(|c| c.as_array()))?;
    let count = |label: &str| {
        clips
            .iter()
            .filter(|c| c.get("label").and_then(|l| l.as_str()) == Some(label))
            .count()
    };
    Some(format!(
        "{} clips: {} synced, {} uncertain, {} unsynced",
        clips.len(),
        count("synced"),
        count("uncertain"),
        count("unsynced")
    ))
}

fn main() {
    tauri::Builder::default()
        .manage(Running(Mutex::new(None)))
        .invoke_handler(tauri::generate_handler![
            pick_folders,
            run_sync,
            cancel_sync,
            open_path,
            open_in_resolve
        ])
        .run(tauri::generate_context!())
        .expect("error while running SyncingFeeling");
}
