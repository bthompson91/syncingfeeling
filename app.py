#!/usr/bin/env python3
"""SyncingFeeling local web UI. Binds 127.0.0.1 only; nothing leaves the machine."""
import json, platform, subprocess, threading, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs, unquote

import syncingfeeling

STATE = {"running": False, "log": [], "clips": None, "xml": None, "mc": None, "error": None, "stages": [], "aaf": None}
OBJECTS = {"clips": [], "out": None, "fps": None, "correct_drift": False,
           "undo": [], "redo": [], "forbidden_pairs": [], "forbidden_shifts": {},
           "folder": None, "opts": {}}
PORT = 8791

PAGE = """<!doctype html><html><head><meta charset=utf-8>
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
.bar-track{flex:1;background:#14100d;border-radius:5px;height:16px;position:relative}
.bar{position:absolute;height:16px;border-radius:5px;background:#8a2b3a}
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
  <label>Preset <select id=preset><option>mixed</option><option>speech</option>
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
 const r=await fetch('/choose?multi='+(multi?1:0)+'&prompt='+
  encodeURIComponent(multi?'Choose shoot folder(s)':'Choose the output folder'));
 const d=await r.json();
 if(d.paths&&d.paths.length){const el=$(id);
  const NL=String.fromCharCode(10);el.value=multi&&el.value.trim()?el.value.trim()+NL+d.paths.join(NL):d.paths.join(NL);}
 else if(d.error)alert(d.error);}
$('choose').onclick=()=>pick('folder');
$('chooseout').onclick=()=>pick('out');
$('run').onclick=async()=>{
 const folders=$('folder').value.split(/[\\n;]+/).map(s=>s.trim()).filter(Boolean);
 if(!folders.length){alert('Pick a folder first');return;}
 const folder=folders.length===1?folders[0]:folders;
 $('run').disabled=true;$('result').style.display='none';
 $('logcard').style.display='block';$('log').textContent='Starting...';
 await fetch('/run',{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify({folder,out:$('out').value.trim(),fps:$('fps').value,group:$('group').value,
   faces:$('faces').checked,drift:$('drift').checked,
   transcript:$('transcript').checked,tmodel:$('tmodel').value,
   cdrift:$('cdrift').checked,transcode:$('transcode').checked,
   fixfps:$('fixfps').checked,
   opts:{threshold:parseFloat($('threshold').value),accuracy:parseInt($('accuracy').value),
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
 poll();};
async function poll(){
 const d=await (await fetch('/status')).json();
 $('log').textContent=d.log.join('\\n'); $('log').scrollTop=1e9;
 if(d.running){setTimeout(poll,700);return;}
 $('run').disabled=false;
 if(d.error){$('log').textContent+='\\nERROR: '+d.error;return;}
 if(d.clips)show(d);}
fetch('/status').then(r=>r.json()).then(d=>{
 if(d.clips){$('logcard').style.display='block';
  $('log').textContent=d.log.join('\\n');show(d);}});
function esc(s){return s.replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
function show(d){
 const end=Math.max(...d.clips.map(c=>c.offset+c.duration));
 let h='<h3 style="margin-top:0">Synced timeline</h3>';
 const groups=[...new Set(d.clips.map(c=>c.group))];
 for(const g of groups){
  h+='<div class=bar-row><div class=bar-label>'+esc(g)+'</div><div class=bar-track>';
  for(const c of d.clips.filter(c=>c.group===g)){
   const col=c.label==='unsynced'?'#ef8f8f':c.label==='uncertain'?'#e8c476':'#9fd08a';
   h+='<div class=bar title="'+esc(c.name)+' '+Math.round(c.confidence*100)+'%" style="left:'+(100*c.offset/end)+
      '%;width:'+Math.max(0.4,100*c.duration/end)+'%;background:'+col+
      ';opacity:'+(0.35+0.65*c.confidence)+'"></div>';}
  h+='</div></div>';}
 h+='<p><a href="/download?f='+encodeURIComponent(d.mc)+'">Download Multicam FCPXML</a>'+
    ' (true multicam clip, Speed Editor CAM buttons) &nbsp; '+
    '<a href="/download?f='+encodeURIComponent(d.xml)+'">Download stacked XML</a>'+
    ' &nbsp; File &gt; Import &gt; Timeline in Resolve, keep '+
    '"Automatically import source clips" ticked.</p>';
 h+='<table><tr><th>Group</th><th>Clip</th><th>Starts</th><th>Method</th><th>Confidence</th><th>Notes</th></tr>';
 d.clips.forEach((c,ci)=>{
  const cls=c.confidence>=0.7?'good':c.confidence>=0.4?'mid':'bad';
  h+='<tr style="cursor:pointer" onclick="selectClip('+ci+')"><td>'+esc(c.group)+'</td><td>'+esc(c.name)+'</td><td>'+c.offset.toFixed(2)+'s</td><td>'+
     c.method+'</td><td class='+cls+'>'+Math.round(c.confidence*100)+'%</td><td>'+
     esc(c.notes.join('; '))+'</td></tr>';});

 $('result').innerHTML=h+'</table>';$('result').style.display='block';
 if(d.stages&&d.stages.length>1)
  $('stages').innerHTML='Stage: '+d.stages.map((s,i)=>
   '<button class=ghost onclick="act(\\'stage\\','+i+')">'+esc(s.name)+
   ' ('+s.placed+')</button>').join(' ');
 if(window.Notification&&Notification.permission==='granted')
  new Notification('SyncingFeeling done',{body:d.clips.length+' clips synced'});}
let SEL=null,PEAKS=null;
async function selectClip(i){
 SEL=i;const d=await (await fetch('/peaks?i='+i)).json();PEAKS=d;
 $('verify').style.display='block';
 $('vname').textContent=d.name+'  vs reference '+d.ref_name;
 $('player').src='/media?i='+i; $('player').muted=$('mute').checked;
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
 const r=await (await fetch('/action',{method:'POST',
  headers:{'Content-Type':'application/json'},
  body:JSON.stringify({kind,i:SEL,arg})})).json();
 if(r.error){alert(r.error);return;}
 const d=await (await fetch('/status')).json();show(d);
 if(SEL!==null&&d.clips[SEL])selectClip(SEL);}
function nextUnsynced(){
 const rows=[...document.querySelectorAll('#result table tr')];
 fetch('/status').then(r=>r.json()).then(d=>{
  const i=d.clips.findIndex((c,k)=>k>(SEL||0)&&c.label!=='synced');
  if(i>=0)selectClip(i);});}
$('theme').onclick=()=>{document.body.style.filter=
 document.body.style.filter?'':'invert(1) hue-rotate(180deg)';};
const I18N={es:{run:'Sincronizar'},tl:{run:'I-sync'},en:{run:'Sync it'}};
$('lang').onchange=e=>{$('run').textContent=I18N[e.target.value].run;};
fetch('/history').then(r=>r.json()).then(h=>{
 if(h.length)$('history').textContent='Last: '+h[h.length-1].folder+' '+h[h.length-1].when;});
if(window.Notification&&Notification.permission==='default')
 Notification.requestPermission();
async function nudge(d){
 if(SEL===null)return;
 const r=await (await fetch('/nudge',{method:'POST',
  headers:{'Content-Type':'application/json'},
  body:JSON.stringify({i:SEL,delta:d})})).json();
 PEAKS.offset=r.offset;$('voff').textContent='offset '+r.offset.toFixed(3)+'s (XML re-exported)';
 drawWave();}
</script></body></html>"""


def worker(folder, out, fps, group, faces, drift, transcript=False, tmodel='small', cdrift=False, transcode=False, fixfps=False, opts=None):
    STATE.update(running=True, log=[], clips=None, xml=None, error=None)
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
            progress=lambda m: STATE["log"].append(str(m)), **opts)
        STATE["stages"] = stages
        OBJECTS.update(folder=folder, opts=opts, undo=[], redo=[],
                       forbidden_pairs=[], forbidden_shifts={})
        ordered = sorted(clips, key=lambda c: (c.group, c.offset))
        OBJECTS.update(clips=ordered, out=str(Path(xml).parent),
                       fps=float(fps) if fps else None, correct_drift=cdrift)
        STATE["clips"] = [c.public() for c in ordered]
        STATE["xml"] = str(xml)
        STATE["mc"] = str(Path(xml).with_name(Path(xml).stem + "-multicam.fcpxml"))
        aaf = Path(xml).with_suffix(".aaf")
        STATE["aaf"] = str(aaf) if aaf.exists() else None
    except Exception as e:                       # surfaced in UI, not swallowed
        STATE["error"] = str(e)
    STATE["running"] = False


def _snapshot():
    return [(c.name, c.offset, c.method, c.label) for c in OBJECTS["clips"]]


def _restore(snap):
    by_name = {c.name: c for c in OBJECTS["clips"]}
    OBJECTS["clips"] = [by_name[n] for n, *_ in snap if n in by_name]
    for name, offset, method, label in snap:
        if name in by_name:
            by_name[name].offset = offset
            by_name[name].method = method
            by_name[name].label = label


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
    STATE["clips"] = [c.public() for c in clips]


def do_action(kind, i, arg):
    clips = OBJECTS["clips"]
    if kind == "report":
        log_path = Path(OBJECTS["out"] or ".") / "syncingfeeling-report.txt"
        log_path.write_text("\n".join(STATE["log"]) + "\n\n" +
                            json.dumps(STATE["clips"], indent=2, default=str))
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
        stages = STATE.get("stages") or []
        if arg is None or not (0 <= int(arg) < len(stages)):
            return {"error": "No such stage"}
        OBJECTS["undo"].append(_snapshot())
        for c in clips:
            if c.name in stages[int(arg)]["offsets"]:
                c.offset = stages[int(arg)]["offsets"][c.name]
        _reexport()
        return {"ok": True}
    if i is None or not (0 <= int(i) < len(clips)):
        return {"error": "Select a clip first"}
    c = clips[int(i)]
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
            OBJECTS["forbidden_pairs"].append((ref.name, c.name))
        else:
            OBJECTS["forbidden_shifts"].setdefault(c.name, []).append(c.offset)
        for x in clips:
            x.notes = [n for n in x.notes if "cycle check" not in n]
            x.method, x.confidence = "unplaced", 0.0
        syncingfeeling.align(clips, faces=False,
                       forbidden_pairs=OBJECTS["forbidden_pairs"],
                       forbidden_shifts=OBJECTS["forbidden_shifts"],
                       progress=lambda m: STATE["log"].append(str(m)))
        _reexport()
        return {"ok": True, "offset": c.offset}
    return {"error": f"Unknown action {kind}"}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send_json(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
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
            i = int(parse_qs(u.query).get("i", ["0"])[0])
            clips = OBJECTS["clips"]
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
            i, frac = int(q.get("i", ["0"])[0]), float(q.get("f", ["0"])[0])
            clips = OBJECTS["clips"]
            if not (0 <= i < len(clips)):
                return self.send_error(404)
            c = clips[i]
            r = subprocess.run(
                ["ffmpeg", "-v", "quiet", "-ss", str(c.duration * frac),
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
            i = int(parse_qs(u.query).get("i", ["0"])[0])
            clips = OBJECTS["clips"]
            if not (0 <= i < len(clips)):
                return self.send_error(404)
            f = Path(clips[i].path)
            if not f.exists():
                return self.send_error(404)
            size = f.stat().st_size
            rng = self.headers.get("Range", "")
            start, end = 0, size - 1
            if rng.startswith("bytes="):
                a, _, b = rng[6:].partition("-")
                start = int(a or 0)
                end = int(b) if b else size - 1
            self.send_response(206 if rng else 200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Content-Length", str(end - start + 1))
            self.end_headers()
            with open(f, "rb") as fh:
                fh.seek(start)
                self.wfile.write(fh.read(end - start + 1))
        elif u.path == "/syncbin":
            t = float(parse_qs(u.query).get("t", ["0"])[0])
            rolling = [{"name": c.name, "row": c.row,
                        "into_clip_s": round(t - c.offset, 2)}
                       for c in OBJECTS.get("clips", [])
                       if c.offset <= t < c.offset + c.duration]
            self.send_json({"t": t, "rolling": rolling})
        elif u.path == "/status":
            self.send_json(STATE)
        elif u.path == "/download":
            f = Path(unquote(parse_qs(u.query).get("f", [""])[0]))
            # only serve files this run produced
            if str(f) in (STATE["xml"], STATE.get("mc"), STATE.get("aaf")) and f.exists():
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
        if urlparse(self.path).path == "/action":
            d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            try:
                return self.send_json(do_action(d.get("kind"), d.get("i"),
                                                d.get("arg")))
            except Exception as e:
                return self.send_json({"error": str(e)})
        if urlparse(self.path).path == "/nudge":
            d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            clips = OBJECTS["clips"]
            c = clips[int(d["i"])]
            c.offset = max(0.0, c.offset + float(d["delta"]))
            if "manual nudge" not in " ".join(c.notes):
                c.notes.append("manual nudge in verify UI")
            xml = Path(STATE["xml"])
            syncingfeeling.export_xml(clips, xml, fps=OBJECTS["fps"],
                                name=xml.stem.replace("syncingfeeling-", "SyncingFeeling "),
                                correct_drift=OBJECTS["correct_drift"])
            syncingfeeling.write_reports(clips, OBJECTS["out"],
                                   xml.stem)
            STATE["clips"] = [x.public() for x in clips]
            return self.send_json({"offset": c.offset})
        if urlparse(self.path).path != "/run" or STATE["running"]:
            return self.send_json({"ok": False})
        d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        threading.Thread(target=worker, daemon=True, args=(
            d["folder"], d.get("out"), d.get("fps"), d.get("group", "auto"),
            bool(d.get("faces")), bool(d.get("drift")),
            bool(d.get("transcript")), d.get("tmodel", "small"),
            bool(d.get("cdrift")), bool(d.get("transcode")),
            bool(d.get("fixfps")), d.get("opts"))).start()
        self.send_json({"ok": True})


if __name__ == "__main__":
    url = f"http://127.0.0.1:{PORT}"
    print(f"SyncingFeeling UI: {url}  (Ctrl-C to stop)")
    threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
