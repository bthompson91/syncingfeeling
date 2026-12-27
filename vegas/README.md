# SyncingFeeling for Vegas Pro

Two routes:
1. EDL: tick "Also export EDL" (or `--edl`), File > Import > EDL in Vegas.
2. Script: Tools > Scripting > Run Script > SyncingFeeling.cs, pick the
   `syncingfeeling-*-report.json`. Builds `SyncingFeeling-<row>` video and
   audio tracks per camera row (camera scratch audio included), clips placed
   at synced offsets with trims applied. Re-running removes the previous
   `SyncingFeeling-*` tracks first instead of duplicating them. Unverified
   on a real Vegas install.
