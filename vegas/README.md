# SyncingFeeling for Vegas Pro

Two routes:
1. EDL: tick "Also export EDL" (or `--edl`), File > Import > EDL in Vegas.
2. Script: Tools > Scripting > Run Script > SyncingFeeling.cs, pick the
   `syncingfeeling-*-report.json`. Builds one track per camera row with clips
   placed at synced offsets. Unverified on a real Vegas install.
