#!/usr/bin/env python3
"""SyncingFeeling local web UI. Binds 127.0.0.1 only; nothing leaves the machine."""
import json, mimetypes, platform, subprocess, threading, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs, unquote

import syncingfeeling

STATE = {"running": False, "log": [], "clips": None, "xml": None, "mc": None, "error": None, "stages": [], "aaf": None}
LOCK = threading.Lock()          # guards STATE / OBJECTS
ACTION_LOCK = threading.Lock()   # one nudge/action at a time (status stays live)
# Exactly the opts keys the PAGE payload sends. Anything else (reference_file,
# path_map, forbidden_*, template, cache, ...) is rejected, not passed to run().
ALLOWED_OPTS = {
    "threshold", "accuracy", "order", "time_source", "wave_source",
    "unsynced_mode", "preset", "ignore_hours", "smartswitch",
    "export_otio_file", "export_ale_file", "qc", "silence_cut_list",
    "contact", "label_mode", "last_try", "join_spanned_clips", "takes",
    "remove_common_gaps", "trim_recorder", "replace_audio",
    "replaced_compounds", "storyline", "bake", "drift_render",
    "export_aaf_file", "prefer_proxies", "metadata", "trim_heads_tails",
    "delete_short", "name_prefix", "export_edl_file", "methods",
    "locked_tracks", "track_settings", "clock_offsets"}
OBJECTS = {"clips": [], "out": None, "fps": None, "correct_drift": False,
           "undo": [], "redo": [], "forbidden_pairs": [], "forbidden_shifts": {},
           "folder": None, "opts": {}}
PORT = 8791

PAGE = r"""<!doctype html><html><head><meta charset=utf-8>
<title>SyncingFeeling</title><meta name=viewport content="width=device-width,initial-scale=1">
<style>
body{background:#14100d;color:#f3e9dc;font:16px/1.5 -apple-system,system-ui,sans-serif;
 margin:0;padding:28px;max-width:980px;margin-inline:auto}
h1{font-size:28px;margin:0 0 4px} .sub{color:#c9b8a3;margin-bottom:22px}
.card{background:#211a14;border:1px solid #3a2e22;border-radius:14px;padding:18px;margin:14px 0}
input[type=text]{width:100%;box-sizing:border-box;background:#14100d;color:#f3e9dc;
 border:1px solid #4a3a2a;border-radius:9px;padding:11px;font-size:15px}
button{background:#8a2b3a;color:#fff;border:0;border-radius:9px;padding:11px 18px;
 font-size:15px;cursor:pointer} button:disabled{opacity:.45;cursor:default}
button.ghost{background:#3a2e22}
label{margin-right:18px;white-space:nowrap} select{background:#14100d;color:#f3e9dc;
 border:1px solid #4a3a2a;border-radius:7px;padding:6px}
#log{white-space:pre-wrap;font:13px ui-monospace,monospace;color:#c9b8a3;max-height:220px;overflow:auto}
table{width:100%;border-collapse:collapse;font-size:14px}
td,th{padding:7px 8px;border-bottom:1px solid #3a2e22;text-align:left;vertical-align:top}
.good{color:#9fd08a}.mid{color:#e8c476}.bad{color:#ef8f8f}
.bar-row{display:flex;align-items:center;gap:10px;margin:5px 0;font-size:13px}
.bar-label{width:170px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;text-align:right}
.bar-track{flex:1;background:#14100d;border-radius:5px;height:44px;position:relative;overflow:hidden}
.bar{position:absolute;height:44px;border-radius:5px;background:#8a2b3a;background-size:cover;background-position:center;overflow:hidden}
a{color:#e8c476}
</style></head><body>
<h1>SyncingFeeling</h1>
<div class=sub>Syncs everything: every camera, every recorder, every editor. 27 methods - audio, transcript, face, pose, timecode and more.
Exports a DaVinci Resolve timeline. Point it at one shoot folder, or add
several folders (one per camera, recorder separate) and they combine into
one synced timeline, each folder becoming a camera row.</div>
<div class=card>
 <div style="display:flex;gap:10px">
  <textarea id=folder rows=3 style="flex:1" placeholder="One folder per line - e.g. CamA folder, CamB folder, Recorder folder (or Choose folder to add)"></textarea>
  <button type=button class=ghost id=choose onclick="pick('folder')">Add folder</button>
 </div>
 <div style="display:flex;gap:10px;margin-top:10px">
  <input type=text id=out placeholder="Output folder (optional - blank puts SyncingFeeling-output inside the shoot folder)">
  <button type=button class=ghost id=chooseout onclick="pick('out')">Choose output</button>
 </div>
 <p>
  <label>Timeline fps <select id=fps>
   <option value="">Auto (camera)</option><option>25</option><option>29.97</option>
   <option>23.976</option><option>30</option><option>50</option><option>59.94</option>
  </select></label>
  <label>Grouping <select id=group>
   <option value=auto>Auto (subfolders)</option><option value=folder>Subfolder = camera</option>
   <option value=camera>Identify cameras (metadata + filename)</option><option value=each>Every clip own track</option>
  </select></label>
 </p>
 <p>
  <label><input type=checkbox id=faces checked> Face assist (tie-breaks + silent clips)</label>
  <label><input type=checkbox id=drift checked> Measure clock drift</label>
  <label><input type=checkbox id=transcript> Transcript assist (speech)</label>
  <label><input type=checkbox id=cdrift> Correct drift in XML</label>
  <label><input type=checkbox id=transcode> Rewrap/transcode silly formats (rewrap preferred)</label>
  <label><input type=checkbox id=fixfps> Fix fps per track (output folder)</label>
  <label>Whisper <select id=tmodel><option value=small>small, faster</option>
   <option value=turbo>turbo, more accurate</option></select></label>
 </p>
 <details><summary style="cursor:pointer;color:#e8c476">Advanced (PluralEyes/Syncaila parity)</summary>
 <p>
  <label>Camera clock offsets <input id=clockoffsets placeholder="Cam2=+1h, Cam3=-30m" style=width:220px title="How far ahead that camera clock reads. Cam2=+1h if Cam2 is still on DST."></label>
  <label>Match threshold <input type=number id=threshold value=0.08 step=0.01 min=0 max=1 style=width:70px></label>
  <label>Search accuracy <select id=accuracy><option>1</option><option>2</option>
   <option selected>3</option><option>4</option><option>5</option></select></label>
  <label>Clip order <select id=order><option>auto</option><option>alternate</option>
   <option>as-is</option><option>date</option><option>filename</option><option>ignore</option></select></label>
  <label>Time source <select id=timesource><option>auto</option><option>start</option>
   <option>stop</option><option>timecode</option><option>ixml</option></select></label>
  <label>Wave source <select id=wavesource><option>all</option><option>mix</option>
   <option>auto</option><option>first-stream</option>
   <option>first-channel</option><option>channel:1</option></select></label>
  <label>Preset <select id=preset><option selected>sound</option><option>filetime</option><option>camera</option><option>mixed</option><option>speech</option>
   <option>music</option></select></label>
  <label><input type=checkbox id=ignorehours> Ignore TC hours</label>
  <label><input type=checkbox id=smartswitch> SmartSwitch cuts</label>
  <label>Unsynced <select id=unsynced><option>keep</option><option>end</option>
   <option>remove</option><option>order-only</option></select></label>
  <label>Labels <select id=labelmode><option>colour</option><option>name</option>
   <option>role</option><option>disable</option><option>none</option></select></label>
 </p><p>
  <label><input type=checkbox id=lasttry> Last-try sync</label>
  <label><input type=checkbox id=spanned> Join spanned clips</label>
  <label><input type=checkbox id=takes> Takes mode</label>
  <label><input type=checkbox id=gaps> Remove common gaps</label>
  <label><input type=checkbox id=trimrec> Trim recorder to cameras</label>
  <label><input type=checkbox id=replaceaudio> Replaced audio angles</label>
  <label><input type=checkbox id=compounds> Replaced-audio compounds</label>
  <label><input type=checkbox id=storyline> Storyline export</label>
  <label><input type=checkbox id=bake> Baked good-audio files</label>
  <label><input type=checkbox id=driftrender> Render drift-corrected audio</label>
  <label><input type=checkbox id=aaf> Also export AAF</label>
  <label><input type=checkbox id=proxies> Prefer proxies</label>
  <label><input type=checkbox id=metadata> Metadata pass-through</label>
  <label><input type=checkbox id=edl> Also export EDL (Vegas/EDIUS)</label>
 </p><p>Extra sync methods:
  <label><input type=checkbox id=m-tc> Timecode primary</label>
  <label><input type=checkbox id=m-ltc> LTC audio timecode</label>
  <label><input type=checkbox id=m-qr> QR slate</label>
  <label><input type=checkbox id=m-clap> Clap/flash transient</label>
  <label><input type=checkbox id=m-identity> Face identity</label>
  <label><input type=checkbox id=m-sep> Source separation</label>
  <label><input type=checkbox id=m-gyro> Gyro/IMU</label>
  <label><input type=checkbox id=m-beat> Beat phase</label>
  <label><input type=checkbox id=m-speaker> Speaker turns</label>
  <label><input type=checkbox id=m-flicker> Mains flicker refine</label>
  <label><input type=checkbox id=m-tdoa> TDOA diagnostics</label>
  <label><input type=checkbox id=m-slides> Slide changes</label>
  <label><input type=checkbox id=m-applause> Applause envelope</label>
  <label><input type=checkbox id=m-chroma> Chroma/chords</label>
  <label><input type=checkbox id=m-headpose> Head pose</label>
  <label><input type=checkbox id=m-afblur> AF blur curve</label>
  <label><input type=checkbox id=m-exposure> Exposure curve</label>
  <label><input type=checkbox id=m-flow> Motion/shadow</label>
  <label><input type=checkbox id=m-phoneme> Phoneme sequence</label>
  <label><input type=checkbox id=m-stereo> Stereo movement</label>
  <label><input type=checkbox id=m-defects> PA squeal/dropouts</label>
  <label><input type=checkbox id=m-breath> Breath envelope</label>
  <label><input type=checkbox id=m-transients> Event transients</label>
  <label><input type=checkbox id=m-ocr> OCR clock</label>
  <label><input type=checkbox id=m-slate> Slate finder</label>
  <label><input type=checkbox id=m-shots> Shot boundaries</label>
  <label><input type=checkbox id=m-gcc> GCC-PHAT refine</label>
  <label><input type=checkbox id=m-dtw> DTW drift curve</label>
  <label><input type=checkbox id=m-pose> Pose/gesture (MediaPipe)</label>
  <label><input type=checkbox id=m-clipemb> CLIP scene match</label>
  <label><input type=checkbox id=x-otio> OTIO export</label>
  <label><input type=checkbox id=x-ale> ALE export</label>
  <label><input type=checkbox id=x-qc> QC report</label>
  <label><input type=checkbox id=x-sil> Silence cuts</label>
  <label><input type=checkbox id=x-contact> Contact sheet</label>
 </p><p>
  <label>Trim heads/tails s <input type=number id=trimht value=0 step=0.5 min=0 style=width:60px></label>
  <label>Delete shorter than s <input type=number id=delshort value=0 step=0.5 min=0 style=width:60px></label>
  <label>Name prefix <input type=text id=nameprefix style=width:110px></label>
  <label>Locked tracks (comma) <input type=text id=locked style=width:140px></label>
  <label>Per-track settings JSON <input type=text id=tracksettings placeholder='{"Cam1":{"wave_source":"first-channel"}}' style=width:260px></label>
 </p></details>
 <p><button id=run>Sync it</button>
 <button class=ghost id=theme>Light/dark</button>
 <select id=lang><option value=en>English</option><option value=es>Español</option>
 <option value=tl>Tagalog</option></select>
 <span id=history style="color:#c9b8a3;font-size:13px"></span></p>
</div>
<div class=card id=logcard style=display:none><div id=log></div></div>
<div class=card id=result style=display:none></div>
<div class=card id=verify style=display:none>
 <h3 style="margin-top:0">Verify / nudge</h3>
 <div id=vname style="color:#c9b8a3;margin-bottom:8px">Click a clip row above.</div>
 <canvas id=wave width=920 height=180 style="width:100%;background:#14100d;border-radius:9px"></canvas>
 <p>
  <button class=ghost onclick="nudge(-0.004)">-1/10 frame</button>
  <button class=ghost onclick="nudge(-0.1)">-0.1s</button>
  <button class=ghost onclick="nudge(-0.04)">-1 frame</button>
  <button class=ghost onclick="nudge(0.04)">+1 frame</button>
  <button class=ghost onclick="nudge(0.1)">+0.1s</button>
  <button class=ghost onclick="nudge(0.004)">+1/10 frame</button>
  <span id=voff style="margin-left:12px"></span>
 </p>
 <div style="color:#c9b8a3;font-size:13px">Top waveform is the reference, bottom is the
 selected clip, aligned at its current offset. Nudging re-exports the XML immediately.</div>
 <p><video id=player controls style="width:100%;max-height:320px;background:#000;border-radius:9px"></video></p>
 <p>
  <button class=ghost onclick="act('wrong-pair')">Wrong pair - resync</button>
  <button class=ghost onclick="act('wrong-shift')">Wrong shift - resync</button>
  <button class=ghost onclick="act('delete')">Delete clip</button>
  <button class=ghost onclick="act('delete-track')">Delete track</button>
  <button class=ghost onclick="act('undo')">Undo</button>
  <button class=ghost onclick="act('redo')">Redo</button>
  <button class=ghost onclick="nextUnsynced()">Next unsynced</button>
  <button class=ghost onclick="act('open-resolve')">Open in Resolve</button>
  <button class=ghost onclick="act('report')">Report problem (log)</button>
  <button class=ghost onclick="act('reset-settings')">Reset settings</button>
  <label><input type=checkbox id=solo> Solo this track</label>
  <label><input type=checkbox id=mute> Mute scratch</label>
  <span id=stages></span>
 </p>
 <div id=thumbs style="display:flex;gap:8px;flex-wrap:wrap"></div>
</div>
<script>
const $=id=>document.getElementById(id);
async function pick(id){const multi=id==='folder';
 try{
 const r=await fetch('/choose?multi='+(multi?1:0)+'&prompt='+
  encodeURIComponent(multi?'Choose shoot folder(s)':'Choose the output folder'));
 const d=await r.json();
 if(d.paths&&d.paths.length){const el=$(id);
  const NL=String.fromCharCode(10);el.value=multi&&el.value.trim()?el.value.trim()+NL+d.paths.join(NL):d.paths.join(NL);}
 else if(d.error)alert(d.error);
 }catch(e){alert('Folder picker failed: '+e.message);}}
$('choose').onclick=()=>pick('folder');
$('chooseout').onclick=()=>pick('out');
$('run').onclick=async()=>{
 const folders=$('folder').value.split(/[\n;]+/).map(s=>s.trim()).filter(Boolean);
 if(!folders.length){alert('Pick a folder first');return;}
 const folder=folders.length===1?folders[0]:folders;
 $('run').disabled=true;$('result').style.display='none';
 $('logcard').style.display='block';$('log').textContent='Starting...';
 const thr=parseFloat($('threshold').value);
 try{
 const resp=await fetch('/run',{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify({folder,out:$('out').value.trim(),fps:$('fps').value,group:$('group').value,
   faces:$('faces').checked,drift:$('drift').checked,
   transcript:$('transcript').checked,tmodel:$('tmodel').value,
   cdrift:$('cdrift').checked,transcode:$('transcode').checked,
   fixfps:$('fixfps').checked,
   opts:{clock_offsets:$('clockoffsets').value.split(',').map(x=>x.trim()).filter(Boolean),threshold:Number.isFinite(thr)?Math.min(1,Math.max(0,thr)):0.08,accuracy:parseInt($('accuracy').value),
    order:$('order').value,time_source:$('timesource').value,
    wave_source:$('wavesource').value,unsynced_mode:$('unsynced').value,
    preset:$('preset').value,ignore_hours:$('ignorehours').checked,
    smartswitch:$('smartswitch').checked,
    export_otio_file:$('x-otio').checked,export_ale_file:$('x-ale').checked,
    qc:$('x-qc').checked,silence_cut_list:$('x-sil').checked,
    contact:$('x-contact').checked,
    label_mode:$('labelmode').value,last_try:$('lasttry').checked,
    join_spanned_clips:$('spanned').checked,takes:$('takes').checked,
    remove_common_gaps:$('gaps').checked,trim_recorder:$('trimrec').checked,
    replace_audio:$('replaceaudio').checked,replaced_compounds:$('compounds').checked,
    storyline:$('storyline').checked,bake:$('bake').checked,
    drift_render:$('driftrender').checked,export_aaf_file:$('aaf').checked,
    prefer_proxies:$('proxies').checked,metadata:$('metadata').checked,
    trim_heads_tails:parseFloat($('trimht').value)||0,
    delete_short:parseFloat($('delshort').value)||0,
    name_prefix:$('nameprefix').value,export_edl_file:$('edl').checked,
    methods:[['m-tc','timecode'],['m-ltc','ltc'],['m-qr','qr'],['m-clap','clap'],
     ['m-identity','identity'],['m-sep','separation'],['m-gyro','gyro'],
     ['m-beat','beat'],['m-speaker','speaker'],['m-flicker','flicker'],
     ['m-tdoa','tdoa'],['m-slides','slides'],['m-applause','applause'],
     ['m-chroma','chroma'],['m-headpose','headpose'],['m-afblur','afblur'],
     ['m-exposure','exposure'],['m-flow','flow'],['m-phoneme','phoneme'],
     ['m-stereo','stereo'],['m-defects','defects'],['m-breath','breath'],
     ['m-transients','transients'],['m-ocr','ocr'],['m-slate','slate'],['m-shots','shots'],['m-gcc','gccphat'],['m-dtw','dtw'],['m-pose','pose'],['m-clipemb','clipemb']]
     .filter(([id])=>$(id).checked).map(([,m])=>m),
    locked_tracks:$('locked').value.split(',').map(x=>x.trim()).filter(Boolean),
    track_settings:(()=>{try{return JSON.parse($('tracksettings').value||'{}')}catch(e){return{}}})()
   }})});
 const rd=await resp.json().catch(()=>({}));
 if(!resp.ok||rd.error)throw new Error(rd.error||('HTTP '+resp.status));
 poll();
 }catch(e){$('run').disabled=false;
  $('log').textContent='Could not start: '+e.message;}};
async function poll(){
 try{
 const d=await (await fetch('/status')).json();
 $('log').textContent=d.log.join('\n'); $('log').scrollTop=1e9;
 if(d.running){setTimeout(poll,700);return;}
 $('run').disabled=false;
 if(d.error){$('log').textContent+='\nERROR: '+d.error;return;}
 if(d.clips)show(d);
 }catch(e){$('run').disabled=false;
  $('log').textContent+='\nLost contact with SyncingFeeling: '+e.message;}}
// fresh page = fresh results; past runs do not restore on refresh
fetch('/clear',{method:'POST'}).catch(()=>{});
function esc(s){return s.replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
let CLIPS=[];
function show(d){
 CLIPS=d.clips;
 const end=Math.max(...d.clips.map(c=>c.offset+c.duration));
 let h='<h3 style="margin-top:0">Synced timeline</h3>';
 const groups=[...new Set(d.clips.map(c=>c.group))];
 for(const g of groups){
  h+='<div class=bar-row><div class=bar-label>'+esc(g)+'</div><div class=bar-track>';
  for(const c of d.clips.filter(c=>c.group===g)){
   const ci=d.clips.indexOf(c);
   const col=c.label==='unsynced'?'#ef8f8f':c.label==='uncertain'?'#e8c476':'#9fd08a';
   h+='<div class=bar data-ci="'+ci+'" title="'+esc(c.name)+' '+Math.round(c.confidence*100)+'%" style="left:'+(100*c.offset/end)+
      '%;width:'+Math.max(0.4,100*c.duration/end)+'%;background-color:'+col+
      ';background-image:url(/thumb?i='+ci+'&f=0.25);opacity:'+(0.55+0.45*c.confidence)+'">'+
      '<canvas class=barwave width=400 height=44 style="width:100%;height:100%"></canvas></div>';}
  h+='</div></div>';}
 h+='<p><a href="/download?f='+encodeURIComponent(d.mc)+'">Download Multicam FCPXML</a>'+
    ' (true multicam clip, Speed Editor CAM buttons) &nbsp; '+
    '<a href="/download?f='+encodeURIComponent(d.xml)+'">Download stacked XML</a>'+
    ' &nbsp; File &gt; Import &gt; Timeline in Resolve, keep '+
    '"Automatically import source clips" ticked.</p>';
 h+='<table><tr><th>Group</th><th>Clip</th><th>Starts</th><th>Method</th><th>Confidence</th><th>Notes</th></tr>';
 d.clips.forEach((c,ci)=>{
  const cls=c.confidence>=0.7?'good':c.confidence>=0.4?'mid':'bad';
  h+='<tr data-group="'+esc(c.group)+'" style="cursor:pointer" onclick="selectClip('+ci+')"><td>'+esc(c.group)+'</td><td>'+esc(c.name)+'</td><td>'+c.offset.toFixed(2)+'s</td><td>'+
     c.method+'</td><td class='+cls+'>'+Math.round(c.confidence*100)+'%</td><td>'+
     esc(c.notes.join('; '))+'</td></tr>';});

 $('result').innerHTML=h+'</table>';$('result').style.display='block';
 document.querySelectorAll('.bar').forEach(el=>{
  const ci=+el.dataset.ci;
  fetch('/peaks?i='+ci).then(r=>r.json()).then(p=>{
   const cv=el.querySelector('canvas'),ctx=cv.getContext('2d');
   ctx.fillStyle='rgba(20,16,13,0.55)';ctx.fillRect(0,0,400,44);
   ctx.fillStyle='#f2e7d5';
   const pk=p.peaks||[];
   for(let k=0;k<pk.length;k++){const x=k/pk.length*400,ph=Math.max(1,pk[k]*40);
    ctx.fillRect(x,(44-ph)/2,Math.max(1,400/pk.length),ph);}
  }).catch(()=>{});});
 if(d.stages&&d.stages.length>1)
  $('stages').innerHTML='Stage: '+d.stages.map((s,i)=>
   '<button class=ghost onclick="act(\'stage\','+i+')">'+esc(s.name)+
   ' ('+s.placed+')</button>').join(' ');
 if(window.Notification&&Notification.permission==='granted')
  new Notification('SyncingFeeling done',{body:d.clips.length+' clips synced'});}
let SEL=null,PEAKS=null;
async function selectClip(i){
 SEL=i;let d;
 try{d=await (await fetch('/peaks?i='+i)).json();}
 catch(e){alert('Could not load clip: '+e.message);return;}
 if(d.error){alert(d.error);return;}
 PEAKS=d;
 $('verify').style.display='block';
 $('vname').textContent=d.name+'  vs reference '+d.ref_name;
 $('player').src='/media?i='+i; $('player').muted=$('mute').checked&&!$('solo').checked;
 $('thumbs').innerHTML=[0,0.25,0.5,0.75].map(f=>
  '<img src="/thumb?i='+i+'&f='+f+'" style="width:150px;border-radius:7px">').join('');
 $('voff').textContent='offset '+d.offset.toFixed(3)+'s';
 drawWave();}
function drawWave(){
 if(!PEAKS)return;const cv=$('wave'),ctx=cv.getContext('2d');
 const W=cv.width,H=cv.height;ctx.clearRect(0,0,W,H);
 const t0=Math.max(0,PEAKS.offset-2),t1=PEAKS.offset+Math.min(PEAKS.duration,18);
 const X=t=>(t-t0)/(t1-t0)*W;
 function row(peaks,off,y0,h,color){
  ctx.fillStyle=color;const per=20;
  for(let k=0;k<peaks.length;k++){
   const t=off+k/per;if(t<t0||t>t1)continue;
   const x=X(t),ph=Math.max(1,peaks[k]*h);
   ctx.fillRect(x,y0+(h-ph)/2,Math.max(1,W/(t1-t0)/per),ph);}}
 row(PEAKS.ref_peaks,PEAKS.ref_offset,8,74,'#c9b8a3');
 row(PEAKS.peaks,PEAKS.offset,96,74,'#e8c476');
 ctx.strokeStyle='#8a2b3a';ctx.beginPath();
 ctx.moveTo(X(PEAKS.offset),0);ctx.lineTo(X(PEAKS.offset),H);ctx.stroke();}
async function act(kind,arg){
 try{
 const r=await (await fetch('/action',{method:'POST',
  headers:{'Content-Type':'application/json'},
  body:JSON.stringify({kind,i:SEL,arg})})).json();
 if(r.error){alert(r.error);return;}
 const d=await (await fetch('/status')).json();show(d);
 if(SEL!==null&&d.clips&&d.clips[SEL])selectClip(SEL);
 }catch(e){alert('Action failed: '+e.message);$('run').disabled=false;}}
function nextUnsynced(){
 fetch('/status').then(r=>r.json()).then(d=>{
  if(!d.clips||!d.clips.length)return;
  const start=SEL===null?0:SEL+1;  // wraps: after the last, index 0 again
  let i=d.clips.findIndex((c,k)=>k>=start&&c.label!=='synced');
  if(i<0)i=d.clips.findIndex((c,k)=>k<start&&c.label!=='synced');
  if(i>=0)selectClip(i);
 }).catch(e=>alert('Could not check status: '+e.message));}
$('solo').onchange=()=>{
 const on=$('solo').checked, g=(SEL!==null&&CLIPS[SEL])?CLIPS[SEL].group:null;
 document.querySelectorAll('#result table tr[data-group]').forEach(tr=>{
  tr.style.display=(!on||g===null||tr.dataset.group===g)?'':'none';});
 $('player').muted=$('mute').checked&&!on;};
$('mute').onchange=()=>{$('player').muted=$('mute').checked&&!$('solo').checked;};
$('theme').onclick=()=>{document.body.style.filter=
 document.body.style.filter?'':'invert(1) hue-rotate(180deg)';};
const I18N={es:{run:'Sincronizar'},tl:{run:'I-sync'},en:{run:'Sync it'}};
$('lang').onchange=e=>{$('run').textContent=I18N[e.target.value].run;};
fetch('/history').then(r=>r.json()).then(h=>{
 if(h.length)$('history').textContent='Last: '+h[h.length-1].folder+' '+h[h.length-1].when;}).catch(()=>{});
if(window.Notification&&Notification.permission==='default')
 Notification.requestPermission();
async function nudge(d){
 if(SEL===null)return;
 try{
 const r=await (await fetch('/nudge',{method:'POST',
  headers:{'Content-Type':'application/json'},
  body:JSON.stringify({i:SEL,delta:d})})).json();
 if(r.error){alert(r.error);return;}
 PEAKS.offset=r.offset;$('voff').textContent='offset '+r.offset.toFixed(3)+'s (XML re-exported)';
 drawWave();
 }catch(e){alert('Nudge failed: '+e.message);}}
</script></body></html>"""


def _clear_run_state():
    """Drop every trace of the previous run. Caller holds LOCK (or is worker)."""
    STATE.update(log=[], clips=None, xml=None, mc=None, aaf=None,
                 error=None, stages=[])
    OBJECTS.update(clips=[], out=None, fps=None, correct_drift=False,
                   undo=[], redo=[], forbidden_pairs=[],
                   forbidden_shifts={}, folder=None, opts={})


def _log(msg):
    with LOCK:
        STATE["log"].append(str(msg))


def worker(folder, out, fps, group, faces, drift, transcript=False, tmodel='small', cdrift=False, transcode=False, fixfps=False, opts=None):
    # running was already set synchronously by the /run handler before the
    # thread started; set it again so a direct call is still safe.
    with LOCK:
        STATE["running"] = True
        _clear_run_state()
    try:
        opts = dict(opts or {})
        wave = opts.pop("wave_source", "all")
        if wave != "all":
            ts = opts.get("track_settings") or {}
            ts.setdefault("*", {})["wave_source"] = wave
            opts["track_settings"] = ts
        stages = []
        clips, xml = syncingfeeling.run(
            folder, out_dir=out or None, fps=float(fps) if fps else None,
            faces=faces, drift=drift, transcript=transcript,
            transcript_model=tmodel, correct_drift=cdrift,
            transcode_silly=transcode, fix_fps=fixfps,
            group_mode=group, stages_out=stages,
            progress=_log, **opts)
        ordered = sorted(clips, key=lambda c: (c.group, c.offset))
        # Core stages are keyed by full path (duplicate names safe).
        path_stages = stages
        with LOCK:
            STATE["stages"] = path_stages
            OBJECTS.update(folder=folder, opts=opts, undo=[], redo=[],
                           forbidden_pairs=[], forbidden_shifts={},
                           clips=ordered, out=str(Path(xml).parent),
                           fps=float(fps) if fps else None,
                           correct_drift=cdrift)
            STATE["clips"] = [c.public() for c in ordered]
            STATE["xml"] = str(xml)
            STATE["mc"] = str(Path(xml).with_name(Path(xml).stem + "-multicam.fcpxml"))
            aaf = Path(xml).with_suffix(".aaf")
            STATE["aaf"] = str(aaf) if aaf.exists() else None
    except Exception as e:                       # surfaced in UI, not swallowed
        with LOCK:
            STATE["error"] = str(e)
    finally:
        with LOCK:
            STATE["running"] = False


def _snapshot():
    # Keyed by full path: duplicate clip names (C0001.MP4 on two cameras)
    # must not collapse into one entry.
    return [(c.path, c.offset, c.method, c.label) for c in OBJECTS["clips"]]


def _restore(snap):
    by_path = {}
    for c in OBJECTS["clips"]:
        by_path.setdefault(c.path, []).append(c)
    restored = []
    for path, offset, method, label in snap:
        queue = by_path.get(path)
        if not queue:
            continue
        c = queue.pop(0)
        c.offset, c.method, c.label = offset, method, label
        restored.append(c)
    OBJECTS["clips"] = restored


def _reexport():
    clips = OBJECTS["clips"]
    xml = Path(STATE["xml"])
    syncingfeeling.assign_rows(clips)
    syncingfeeling.export_xml(clips, xml, fps=OBJECTS["fps"],
                        name=xml.stem.replace("syncingfeeling-", "SyncingFeeling "),
                        correct_drift=OBJECTS["correct_drift"])
    mc = Path(STATE["mc"])
    syncingfeeling.export_fcpxml_multicam(clips, mc, fps=OBJECTS["fps"],
                                    name=mc.stem)
    syncingfeeling.write_reports(clips, OBJECTS["out"], xml.stem)
    with LOCK:
        STATE["clips"] = [c.public() for c in clips]


def do_action(kind, i, arg):
    clips = OBJECTS["clips"]
    if kind == "report":
        log_path = Path(OBJECTS["out"] or ".") / "syncingfeeling-report.txt"
        with LOCK:
            log_lines, pub = list(STATE["log"]), STATE["clips"]
        log_path.write_text("\n".join(log_lines) + "\n\n" +
                            json.dumps(pub, indent=2, default=str))
        return {"ok": True, "note": str(log_path)}
    if kind == "reset-settings":
        syncingfeeling.SETTINGS_FILE.unlink(missing_ok=True)
        return {"ok": True}
    if kind == "open-resolve":
        target = STATE.get("mc") or STATE["xml"]
        if platform.system() == "Darwin":
            subprocess.run(["open", "-a", "DaVinci Resolve", target],
                           capture_output=True)
            return {"ok": True, "note": "sent to Resolve"}
        return {"error": "Open-in-Resolve is Mac-only; import the XML manually."}
    if kind == "undo":
        if not OBJECTS["undo"]:
            return {"error": "Nothing to undo"}
        OBJECTS["redo"].append(_snapshot())
        _restore(OBJECTS["undo"].pop())
        _reexport()
        return {"ok": True}
    if kind == "redo":
        if not OBJECTS["redo"]:
            return {"error": "Nothing to redo"}
        OBJECTS["undo"].append(_snapshot())
        _restore(OBJECTS["redo"].pop())
        _reexport()
        return {"ok": True}
    if kind == "stage":
        with LOCK:
            stages = list(STATE.get("stages") or [])
        try:
            idx = int(arg)
        except (TypeError, ValueError):
            return {"error": "No such stage"}
        if not (0 <= idx < len(stages)):
            return {"error": "No such stage"}
        OBJECTS["undo"].append(_snapshot())
        offsets = stages[idx].get("offsets", {})   # keyed by full path
        for c in clips:
            if c.path in offsets:
                c.offset = offsets[c.path]
        _reexport()
        return {"ok": True}
    try:
        i = int(i)
    except (TypeError, ValueError):
        return {"error": "Select a clip first"}
    if not (0 <= i < len(clips)):
        return {"error": "Select a clip first"}
    c = clips[i]
    OBJECTS["undo"].append(_snapshot())
    OBJECTS["redo"] = []
    if kind == "delete":
        OBJECTS["clips"] = [x for x in clips if x is not c]
        _reexport()
        return {"ok": True}
    if kind == "delete-track":
        OBJECTS["clips"] = [x for x in clips if x.row != c.row]
        _reexport()
        return {"ok": True}
    if kind in ("wrong-pair", "wrong-shift"):
        ref = next((x for x in clips if x.method == "reference"), clips[0])
        if kind == "wrong-pair":
            OBJECTS["forbidden_pairs"].append((ref.path, c.path))
        else:
            OBJECTS["forbidden_shifts"].setdefault(c.path, []).append(c.offset)
        for x in clips:
            x.notes = [n for n in x.notes if "cycle check" not in n]
            x.method, x.confidence = "unplaced", 0.0
        syncingfeeling.align(
            clips, faces=False,
            forbidden_pairs=OBJECTS["forbidden_pairs"],
            forbidden_shifts=OBJECTS["forbidden_shifts"],
            progress=_log)
        _reexport()
        return {"ok": True, "offset": c.offset}
    return {"error": f"Unknown action {kind}"}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send_json(self, obj, status=200):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _local_ok(self):
        host = (self.headers.get("Host") or "").split(":")[0]
        if host not in ("127.0.0.1", "localhost", "[::1]"):
            return False
        origin = self.headers.get("Origin")
        if origin and not origin.startswith(("http://127.0.0.1", "http://localhost")):
            return False
        return True

    def _read_json(self):
        """Parsed JSON object body, or raise ValueError with a UI message."""
        raw_len = self.headers.get("Content-Length")
        try:
            length = int(raw_len)
        except (TypeError, ValueError):
            raise ValueError("Missing or invalid Content-Length")
        if length < 0 or length > 10_000_000:
            raise ValueError("Request body too large")
        try:
            d = json.loads(self.rfile.read(length) or b"{}")
        except (ValueError, UnicodeDecodeError):
            raise ValueError("Invalid JSON body")
        if not isinstance(d, dict):
            raise ValueError("JSON body must be an object")
        return d

    @staticmethod
    def _int_param(q, key, default=0):
        try:
            return int(q.get(key, [str(default)])[0])
        except (TypeError, ValueError):
            return None

    def do_GET(self):
        if not self._local_ok():
            return self.send_error(403)
        u = urlparse(self.path)
        if u.path == "/":
            body = PAGE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif u.path == "/choose":
            q = parse_qs(u.query)
            multi = q.get("multi", ["0"])[0] == "1"
            prompt = ("Choose shoot folder(s)" if multi
                      else "Choose the output folder")
            if platform.system() != "Darwin":
                # folder picker: Mac osascript, Windows/Linux via tkinter if present
                try:
                    import tkinter as tk
                    from tkinter import filedialog
                    root = tk.Tk(); root.withdraw()
                    root.attributes("-topmost", True)
                    path = filedialog.askdirectory(title=prompt, parent=root)
                    root.destroy()
                    return self.send_json({"paths": [path]} if path
                                          else {"error": "No folder chosen."})
                except Exception:
                    return self.send_json(
                        {"error": "No folder picker here; paste the path."})
            # activate first or the dialog opens behind the browser
            multi_as = " with multiple selections allowed" if multi else ""
            script = ('tell application "System Events" to activate\n'
                      'set chosen to choose folder with prompt "%s"%s\n'
                      'if class of chosen is not list then set chosen to {chosen}\n'
                      'set out to ""\n'
                      'repeat with f in chosen\n'
                      'set out to out & POSIX path of f & linefeed\n'
                      'end repeat\nreturn out' % (prompt, multi_as))
            r = subprocess.run(["osascript", "-e", script],
                               capture_output=True, text=True)
            paths = [p for p in r.stdout.splitlines() if p.strip()]
            self.send_json({"paths": paths} if r.returncode == 0 and paths
                           else {"error": "No folder chosen."})
        elif u.path == "/peaks":
            i = self._int_param(parse_qs(u.query), "i")
            clips = list(OBJECTS["clips"])
            if i is None:
                return self.send_json({"error": "Bad clip index"}, 400)
            if not (0 <= i < len(clips)):
                return self.send_error(404)
            ref = next((c for c in clips if c.method == "reference"), clips[0])
            c = clips[i]
            self.send_json({"name": c.name, "offset": c.offset,
                            "duration": c.duration,
                            "peaks": syncingfeeling.waveform_peaks(c),
                            "ref_name": ref.name, "ref_offset": ref.offset,
                            "ref_peaks": syncingfeeling.waveform_peaks(ref)})
        elif u.path == "/history":
            self.send_json(syncingfeeling.load_settings().get("export_history", []))
        elif u.path == "/thumb":
            q = parse_qs(u.query)
            i = self._int_param(q, "i")
            try:
                frac = float(q.get("f", ["0"])[0])
            except ValueError:
                frac = None
            clips = list(OBJECTS["clips"])
            if i is None or frac is None:
                return self.send_json({"error": "Bad thumbnail parameters"}, 400)
            if not (0 <= i < len(clips)):
                return self.send_error(404)
            c = clips[i]
            r = subprocess.run(
                ["ffmpeg", "-v", "quiet", "-ss", str(c.duration * min(1.0, max(0.0, frac))),
                 "-i", c.path, "-frames:v", "1", "-vf", "scale=300:-2",
                 "-f", "image2pipe", "-vcodec", "mjpeg", "-"],
                capture_output=True)
            if not r.stdout:
                return self.send_error(404)
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(r.stdout)))
            self.end_headers()
            self.wfile.write(r.stdout)
        elif u.path == "/media":
            i = self._int_param(parse_qs(u.query), "i")
            clips = list(OBJECTS["clips"])
            if i is None:
                return self.send_json({"error": "Bad clip index"}, 400)
            if not (0 <= i < len(clips)):
                return self.send_error(404)
            f = Path(clips[i].path)
            if not f.exists():
                return self.send_error(404)
            size = f.stat().st_size
            ctype = {".mp4": "video/mp4", ".m4v": "video/mp4",
                     ".mov": "video/quicktime", ".webm": "video/webm",
                     ".mkv": "video/x-matroska", ".avi": "video/x-msvideo",
                     ".mts": "video/mp2t", ".m2ts": "video/mp2t",
                     ".ts": "video/mp2t", ".mxf": "application/mxf",
                     ".mp3": "audio/mpeg", ".wav": "audio/wav",
                     ".wave": "audio/wav", ".m4a": "audio/mp4",
                     ".aac": "audio/aac", ".flac": "audio/flac",
                     ".aif": "audio/aiff", ".aiff": "audio/aiff",
                     }.get(f.suffix.lower()) or \
                mimetypes.guess_type(f.name)[0] or "application/octet-stream"
            rng = (self.headers.get("Range") or "").strip()
            start, end, partial = 0, size - 1, False
            if rng:
                def unsatisfiable():
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                if size == 0 or not rng.startswith("bytes=") or "," in rng:
                    return unsatisfiable()
                a, sep, b = rng[6:].strip().partition("-")
                if not sep:
                    return unsatisfiable()
                a, b = a.strip(), b.strip()
                try:
                    if not a:            # suffix range: last N bytes
                        n = int(b)
                        if n <= 0:
                            return unsatisfiable()
                        start, end = max(0, size - n), size - 1
                    else:
                        start = int(a)
                        end = int(b) if b else size - 1
                except ValueError:
                    return unsatisfiable()
                if start < 0 or start >= size or end < start:
                    return unsatisfiable()
                end = min(end, size - 1)   # clamp past-EOF end
                partial = True
            length = max(0, end - start + 1) if size else 0
            self.send_response(206 if partial else 200)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            if partial:
                self.send_header("Content-Range",
                                 f"bytes {start}-{end}/{size}")
            self.send_header("Content-Length", str(length))
            self.end_headers()
            remaining = length
            try:
                with open(f, "rb") as fh:
                    fh.seek(start)
                    while remaining > 0:      # stream, never whole file in RAM
                        chunk = fh.read(min(256 * 1024, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass
        elif u.path == "/syncbin":
            try:
                t = float(parse_qs(u.query).get("t", ["0"])[0])
            except ValueError:
                return self.send_json({"error": "Bad t parameter"}, 400)
            rolling = [{"name": c.name, "row": c.row,
                        "into_clip_s": round(t - c.offset, 2)}
                       for c in OBJECTS.get("clips", [])
                       if c.offset <= t < c.offset + c.duration]
            self.send_json({"t": t, "rolling": rolling})
        elif u.path == "/status":
            with LOCK:
                snap = {**STATE, "log": list(STATE["log"]),
                        "clips": list(STATE["clips"]) if STATE["clips"] else None,
                        "stages": [{**st, "offsets": dict(st.get("offsets", {}))}
                                   for st in STATE["stages"]]}
            self.send_json(snap)
        elif u.path == "/download":
            f = Path(unquote(parse_qs(u.query).get("f", [""])[0]))
            with LOCK:
                produced = (STATE["xml"], STATE.get("mc"), STATE.get("aaf"))
            # only serve files this run produced
            if str(f) in produced and f.exists():
                body = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/xml")
                self.send_header("Content-Disposition",
                                 f'attachment; filename="{f.name}"')
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(404)
        else:
            self.send_error(404)

    def do_POST(self):
        if not self._local_ok():
            return self.send_error(403)
        path = urlparse(self.path).path
        if path == "/clear":
            with LOCK:
                if not STATE["running"]:
                    STATE.update({"log": [], "clips": None, "xml": None,
                                  "mc": None, "aaf": None, "error": None,
                                  "stages": []})
                    OBJECTS.update({"clips": [], "out": None})
            return self.send_json({"ok": True})
        if path not in ("/action", "/nudge", "/run"):
            return self.send_json({"error": "Unknown endpoint"}, 404)
        try:
            d = self._read_json()
        except ValueError as e:
            return self.send_json({"error": str(e)}, 400)
        if path in ("/action", "/nudge"):
            with LOCK:
                running = STATE["running"]
            if running:
                return self.send_json(
                    {"error": "A sync is running - wait for it to finish"}, 409)
            if not ACTION_LOCK.acquire(blocking=False):
                return self.send_json({"error": "Another action is in progress"}, 409)
            try:
                if path == "/action":
                    return self.send_json(do_action(d.get("kind"), d.get("i"),
                                                    d.get("arg")))
                clips = list(OBJECTS["clips"])
                try:
                    c = clips[int(d["i"])]
                    delta = float(d["delta"])
                except (KeyError, TypeError, ValueError, IndexError):
                    return self.send_json({"error": "Bad nudge parameters"}, 400)
                with LOCK:
                    xml_path = STATE["xml"]
                if not xml_path:
                    return self.send_json({"error": "Nothing synced yet"}, 409)
                c.offset = max(0.0, c.offset + delta)
                if "manual nudge" not in " ".join(c.notes):
                    c.notes.append("manual nudge in verify UI")
                xml = Path(xml_path)
                syncingfeeling.export_xml(clips, xml, fps=OBJECTS["fps"],
                                    name=xml.stem.replace("syncingfeeling-", "SyncingFeeling "),
                                    correct_drift=OBJECTS["correct_drift"])
                syncingfeeling.write_reports(clips, OBJECTS["out"], xml.stem)
                with LOCK:
                    OBJECTS["clips"] = clips
                    STATE["clips"] = [x.public() for x in clips]
                return self.send_json({"offset": c.offset})
            except Exception as e:
                return self.send_json({"error": str(e)}, 500)
            finally:
                ACTION_LOCK.release()
        # /run
        folder = d.get("folder")
        if not folder or not isinstance(folder, (str, list)):
            return self.send_json({"error": "Pick a folder first"}, 400)
        opts = d.get("opts") or {}
        if not isinstance(opts, dict):
            return self.send_json({"error": "opts must be an object"}, 400)
        unknown = sorted(set(opts) - ALLOWED_OPTS)
        if unknown:
            return self.send_json(
                {"error": "Unknown option(s): " + ", ".join(unknown)}, 400)
        fps = d.get("fps")
        if fps not in (None, ""):
            try:
                float(fps)
            except (TypeError, ValueError):
                return self.send_json({"error": "Bad fps"}, 400)
        with LOCK:
            if STATE["running"]:
                return self.send_json({"error": "A sync is already running"}, 409)
            # Claim the run synchronously, before the thread starts, and
            # clear stale results so /status never shows the previous run.
            STATE["running"] = True
            _clear_run_state()
        try:
            threading.Thread(target=worker, daemon=True, args=(
                folder, d.get("out"), fps, d.get("group", "auto"),
                bool(d.get("faces")), bool(d.get("drift")),
                bool(d.get("transcript")), d.get("tmodel", "small"),
                bool(d.get("cdrift")), bool(d.get("transcode")),
                bool(d.get("fixfps")), opts)).start()
        except Exception as e:
            with LOCK:
                STATE["running"] = False
                STATE["error"] = str(e)
            return self.send_json({"error": str(e)}, 500)
        self.send_json({"ok": True})

if __name__ == "__main__":
    url = f"http://127.0.0.1:{PORT}"
    print(f"SyncingFeeling UI: {url}  (Ctrl-C to stop)")
    threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
