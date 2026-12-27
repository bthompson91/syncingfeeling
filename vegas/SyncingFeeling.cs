// SyncingFeeling for Vegas Pro: reads a SyncingFeeling report JSON and builds tracks.
// Tools > Scripting > Run Script, pick this file, then pick the
// syncingfeeling-*-report.json from your SyncingFeeling output folder.
//
// The report is a JSON array of clip objects. Vegas scripting has no JSON
// library, so this file carries a small tolerant extractor: it finds every
// balanced {...} object (string-aware, so braces/backslashes inside paths
// and notes cannot confuse it), reads each object's top-level fields in any
// order, and unescapes JSON strings properly (\\, \", \uXXXX, ...).
// Re-running removes the previous SyncingFeeling-* tracks first.
using System;
using System.IO;
using System.Globalization;
using System.Collections.Generic;
using ScriptPortal.Vegas;

public class EntryPoint {
    public void FromVegas(Vegas vegas) {
        var dlg = new System.Windows.Forms.OpenFileDialog();
        dlg.Filter = "SyncingFeeling report|*-report.json";
        if (dlg.ShowDialog() != System.Windows.Forms.DialogResult.OK) return;
        string text = File.ReadAllText(dlg.FileName);
        List<Dictionary<string, string>> clips = ParseClips(text);
        if (clips.Count == 0) {
            System.Windows.Forms.MessageBox.Show(
                "No clips found in that report JSON.");
            return;
        }
        // Clear tracks from a previous run so reruns do not duplicate them.
        for (int i = vegas.Project.Tracks.Count - 1; i >= 0; i--) {
            Track t = vegas.Project.Tracks[i];
            if (t.Name != null && t.Name.StartsWith("SyncingFeeling-"))
                vegas.Project.Tracks.Remove(t);
        }
        var vtracks = new Dictionary<string, VideoTrack>();
        var atracks = new Dictionary<string, AudioTrack>();
        int placed = 0, skipped = 0;
        foreach (Dictionary<string, string> c in clips) {
            string path = Get(c, "path");
            double offset, duration;
            if (path == null || !ParseNum(Get(c, "offset"), out offset) ||
                !ParseNum(Get(c, "duration"), out duration) || duration <= 0) {
                skipped++;   // missing/unusable duration: cannot place it
                continue;
            }
            double trimIn, trimOut;
            if (!ParseNum(Get(c, "trim_in"), out trimIn) || trimIn < 0) trimIn = 0;
            if (!ParseNum(Get(c, "trim_out"), out trimOut) || trimOut < 0) trimOut = 0;
            double length = duration - trimIn - trimOut;
            if (length <= 0) { skipped++; continue; }
            if (offset < 0) offset = 0;
            string row = Get(c, "row");
            if (string.IsNullOrEmpty(row)) row = Get(c, "group");
            if (string.IsNullOrEmpty(row)) row = "Track";
            bool hasVideo = Get(c, "has_video") == "true";
            bool hasAudio = Get(c, "has_audio") == "true";
            try {
                var media = new Media(path);
                if (hasVideo) {
                    VideoTrack vt;
                    if (!vtracks.TryGetValue(row, out vt)) {
                        vt = new VideoTrack(vegas.Project.Tracks.Count,
                                            "SyncingFeeling-" + row);
                        vegas.Project.Tracks.Add(vt);
                        vtracks[row] = vt;
                    }
                    var ev = new VideoEvent(Timecode.FromSeconds(offset),
                                            Timecode.FromSeconds(length));
                    vt.Events.Add(ev);
                    Take take = ev.AddTake(media.GetVideoStreamByIndex(0));
                    if (trimIn > 0) take.Offset = Timecode.FromSeconds(trimIn);
                }
                if (hasAudio) {
                    // Audio event on its own audio track too, including the
                    // scratch audio of camera clips (mute it in Vegas if the
                    // recorder track is the keeper).
                    AudioTrack at;
                    if (!atracks.TryGetValue(row, out at)) {
                        at = new AudioTrack(vegas.Project.Tracks.Count,
                                            "SyncingFeeling-" + row);
                        vegas.Project.Tracks.Add(at);
                        atracks[row] = at;
                    }
                    var ev = new AudioEvent(Timecode.FromSeconds(offset),
                                            Timecode.FromSeconds(length));
                    at.Events.Add(ev);
                    Take take = ev.AddTake(media.GetAudioStreamByIndex(0));
                    if (trimIn > 0) take.Offset = Timecode.FromSeconds(trimIn);
                }
                if (hasVideo || hasAudio) placed++; else skipped++;
            } catch (Exception) {
                skipped++;   // missing media etc: keep placing the rest
            }
        }
        if (skipped > 0)
            System.Windows.Forms.MessageBox.Show(
                "Placed " + placed + " clip(s), skipped " + skipped +
                " (missing media or unusable timing).");
    }

    static string Get(Dictionary<string, string> d, string key) {
        string v;
        return d.TryGetValue(key, out v) ? v : null;
    }

    static bool ParseNum(string s, out double v) {
        v = 0;
        if (string.IsNullOrEmpty(s)) return false;
        // Report JSON always uses '.' decimals; parse culture-invariantly
        // so a comma-decimal Windows locale cannot misread offsets.
        return double.TryParse(s.Trim(), NumberStyles.Float,
                               CultureInfo.InvariantCulture, out v);
    }

    // Every balanced {...} object in the text (any nesting level), as
    // top-level field dictionaries; only ones carrying path+offset are clips.
    static List<Dictionary<string, string>> ParseClips(string text) {
        var clips = new List<Dictionary<string, string>>();
        var depths = new List<int>();
        var starts = new Stack<int>();
        var startDepths = new Stack<int>();
        bool inStr = false, esc = false;
        for (int i = 0; i < text.Length; i++) {
            char ch = text[i];
            if (inStr) {
                if (esc) esc = false;
                else if (ch == '\\') esc = true;
                else if (ch == '"') inStr = false;
                continue;
            }
            if (ch == '"') inStr = true;
            else if (ch == '{') { startDepths.Push(starts.Count); starts.Push(i); }
            else if (ch == '}' && starts.Count > 0) {
                int start = starts.Pop();
                int depth = startDepths.Pop();
                Dictionary<string, string> fields =
                    ParseFields(text.Substring(start, i - start + 1));
                if (fields.ContainsKey("path") && fields.ContainsKey("offset")) {
                    clips.Add(fields);
                    depths.Add(depth);
                }
            }
        }
        // Keep only the shallowest candidates: a nested object (e.g. a
        // clip's tags) that happens to carry path/offset keys is not a
        // clip. Sibling clip objects close in document order, so the
        // survivors are already in report order.
        if (clips.Count > 0) {
            int min = depths[0];
            foreach (int d in depths) if (d < min) min = d;
            var kept = new List<Dictionary<string, string>>();
            for (int i = 0; i < clips.Count; i++)
                if (depths[i] == min) kept.Add(clips[i]);
            clips = kept;
        }
        return clips;
    }

    // Top-level "key": value pairs of one JSON object. String values are
    // unescaped; numbers/booleans/null are kept as raw tokens; nested
    // arrays/objects are skipped (balanced, string-aware).
    static Dictionary<string, string> ParseFields(string obj) {
        var fields = new Dictionary<string, string>();
        int i = 0, n = obj.Length;
        while (i < n) {
            if (obj[i] != '"') { i++; continue; }
            string key;
            i = ReadString(obj, i, out key);
            i = SkipWs(obj, i);
            if (i >= n || obj[i] != ':') continue;
            i = SkipWs(obj, i + 1);
            if (i >= n) break;
            if (obj[i] == '"') {
                string val;
                i = ReadString(obj, i, out val);
                fields[key] = val;
            } else if (obj[i] == '{' || obj[i] == '[') {
                i = SkipBalanced(obj, i);
            } else {
                int j = i;
                while (j < n && obj[j] != ',' && obj[j] != '}') j++;
                fields[key] = obj.Substring(i, j - i).Trim();
                i = j;
            }
        }
        return fields;
    }

    static int SkipWs(string s, int i) {
        while (i < s.Length && char.IsWhiteSpace(s[i])) i++;
        return i;
    }

    static int SkipBalanced(string s, int i) {
        int depth = 0;
        bool inStr = false, esc = false;
        for (; i < s.Length; i++) {
            char ch = s[i];
            if (inStr) {
                if (esc) esc = false;
                else if (ch == '\\') esc = true;
                else if (ch == '"') inStr = false;
                continue;
            }
            if (ch == '"') inStr = true;
            else if (ch == '{' || ch == '[') depth++;
            else if (ch == '}' || ch == ']') {
                depth--;
                if (depth == 0) return i + 1;
            }
        }
        return i;
    }

    // Reads a JSON string starting at s[i] == '"'; returns index past it.
    static int ReadString(string s, int i, out string value) {
        var sb = new System.Text.StringBuilder();
        i++;   // opening quote
        while (i < s.Length) {
            char ch = s[i++];
            if (ch == '"') break;
            if (ch == '\\' && i < s.Length) {
                char e = s[i++];
                switch (e) {
                    case '"': sb.Append('"'); break;
                    case '\\': sb.Append('\\'); break;
                    case '/': sb.Append('/'); break;
                    case 'b': sb.Append('\b'); break;
                    case 'f': sb.Append('\f'); break;
                    case 'n': sb.Append('\n'); break;
                    case 'r': sb.Append('\r'); break;
                    case 't': sb.Append('\t'); break;
                    case 'u':
                        int code;
                        if (i + 4 <= s.Length &&
                            int.TryParse(s.Substring(i, 4),
                                         NumberStyles.HexNumber,
                                         CultureInfo.InvariantCulture, out code)) {
                            i += 4;
                            // Combine a surrogate pair if one follows.
                            if (code >= 0xD800 && code <= 0xDBFF &&
                                i + 6 <= s.Length && s[i] == '\\' && s[i + 1] == 'u') {
                                int lo;
                                if (int.TryParse(s.Substring(i + 2, 4),
                                                 NumberStyles.HexNumber,
                                                 CultureInfo.InvariantCulture, out lo) &&
                                    lo >= 0xDC00 && lo <= 0xDFFF) {
                                    i += 6;
                                    code = 0x10000 + ((code - 0xD800) << 10) +
                                           (lo - 0xDC00);
                                    sb.Append(char.ConvertFromUtf32(code));
                                    break;
                                }
                            }
                            sb.Append((char)code);
                        }
                        break;
                    default: sb.Append(e); break;
                }
            } else {
                sb.Append(ch);
            }
        }
        value = sb.ToString();
        return i;
    }
}
