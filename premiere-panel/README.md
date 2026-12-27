# SyncingFeeling Premiere Pro panel (CEP)

Install: copy this folder to
`~/Library/Application Support/Adobe/CEP/extensions/au.bthompson.syncingfeeling`
(Mac) or `%APPDATA%\Adobe\CEP\extensions\au.bthompson.syncingfeeling` (Windows).
Unsigned panels need debug mode. The manifest requires the CSXS 9.0
runtime, so on Mac: `defaults write com.adobe.CSXS.9 PlayerDebugMode 1`
(if your Premiere ships a newer CSXS, set the same key for that version
too). Restart Premiere, Window > Extensions > SyncingFeeling.
The panel runs the SyncingFeeling folder's `.venv` python
(`.venv/bin/python` on Mac, `.venv\Scripts\python.exe` on Windows),
so run the launcher once first to create it.
Premiere itself imports SyncingFeeling's FCP7 XML (replaced-audio + colour
labels) with no panel at all; the panel just runs the sync and imports.
