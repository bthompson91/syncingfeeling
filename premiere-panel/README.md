# SyncingFeeling Premiere Pro panel (CEP)

Install: copy this folder to
`~/Library/Application Support/Adobe/CEP/extensions/au.bthompson.syncingfeeling`
(Mac) or `%APPDATA%\Adobe\CEP\extensions\au.bthompson.syncingfeeling` (Windows).
Unsigned panels need debug mode:
`defaults write com.adobe.CSXS.11 PlayerDebugMode 1` (Mac, adjust CSXS
version to your Premiere). Restart Premiere, Window > Extensions > SyncingFeeling.
Premiere itself imports SyncingFeeling's FCP7 XML (replaced-audio + colour
labels) with no panel at all; the panel just runs the sync and imports.
