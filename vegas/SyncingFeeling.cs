// SyncingFeeling for Vegas Pro: reads a SyncingFeeling report JSON and builds tracks.
// Tools > Scripting > Run Script, pick this file, then pick the
// syncingfeeling-*-report.json from your SyncingFeeling output folder.
using System;
using System.IO;
using System.Collections.Generic;
using ScriptPortal.Vegas;

public class EntryPoint {
    public void FromVegas(Vegas vegas) {
        var dlg = new System.Windows.Forms.OpenFileDialog();
        dlg.Filter = "SyncingFeeling report|*-report.json";
        if (dlg.ShowDialog() != System.Windows.Forms.DialogResult.OK) return;
        string text = File.ReadAllText(dlg.FileName);
        // Minimal field extraction (no JSON library in Vegas scripting).
        var tracks = new Dictionary<string, VideoTrack>();
        var atracks = new Dictionary<string, AudioTrack>();
        foreach (string chunk in text.Split(new[]{"\"group\""}, StringSplitOptions.None)) {
            string row = Grab(chunk, "\"row\": \"");
            string path = Grab(chunk, "\"path\": \"");
            string off = Grab(chunk, "\"offset\": ");
            string dur = Grab(chunk, "\"duration\": ");
            string vid = Grab(chunk, "\"has_video\": ");
            if (row == null || path == null || off == null) continue;
            double offset = double.Parse(off.Split(',')[0]);
            double duration = double.Parse(dur.Split(',')[0]);
            var media = new Media(path);
            if (vid != null && vid.StartsWith("true")) {
                if (!tracks.ContainsKey(row)) {
                    var t = new VideoTrack(vegas.Project.Tracks.Count, row);
                    vegas.Project.Tracks.Add(t); tracks[row] = t;
                }
                var ev = new VideoEvent(Timecode.FromSeconds(offset),
                                        Timecode.FromSeconds(duration));
                tracks[row].Events.Add(ev);
                ev.AddTake(media.GetVideoStreamByIndex(0));
            } else {
                if (!atracks.ContainsKey(row)) {
                    var t = new AudioTrack(vegas.Project.Tracks.Count, row);
                    vegas.Project.Tracks.Add(t); atracks[row] = t;
                }
                var ev = new AudioEvent(Timecode.FromSeconds(offset),
                                        Timecode.FromSeconds(duration));
                atracks[row].Events.Add(ev);
                ev.AddTake(media.GetAudioStreamByIndex(0));
            }
        }
    }
    static string Grab(string s, string key) {
        int i = s.IndexOf(key); if (i < 0) return null;
        s = s.Substring(i + key.Length);
        int j = s.IndexOf('"'); return j >= 0 ? s.Substring(0, j) : s;
    }
}
