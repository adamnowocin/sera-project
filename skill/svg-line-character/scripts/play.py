"""Puts drawings into motion: one page that needs nothing else, or a film.
python3 play.py SHOW.json OUT.html
python3 play.py SHOW.json OUT.mp4 --clip walk --height 1080 [--seconds 6] [--fps 24] [--back '#dfe5ea' | green]
SHOW.json: {"title": "...", "back": "#dfe5ea", "drawings": "DIR", "clips": [{"name": "stand", "frames": [["NAME", 1000]], "breathe": 0.0025}, {"name": "walk", "loop": true, "frames": [["walk-000", 125], ["walk-003", 125]]}]}
frames: which drawing, for how many milliseconds; a third value true mirrors it. A clip without "loop": false starts again from its first frame.
A drawing with a part "eyes" blinks by itself; one with an iris looks at the pointer on the page (key E turns that off)."""
import argparse, json, os, subprocess, sys
import cv2, numpy as np
sys.dont_write_bytecode = True
import raster

BLINK = ((2.6,.11),(3.9,.1),(.32,.1),(4.4,.12))           # seconds open, then seconds shut
def shut(t):
    t %= sum(a+b for a,b in BLINK)
    for a,b in BLINK:
        if t<a: return False
        if t<a+b: return True
        t -= a+b
    return False

PAGE = r'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>__TITLE__</title>
<style>html,body{margin:0;height:100%;overflow:hidden;background:__BACK__;font:15px/1.4 system-ui,sans-serif}canvas{display:block;width:100vw;height:100dvh;touch-action:none;cursor:grab}nav{position:fixed;left:0;right:0;bottom:max(16px,env(safe-area-inset-bottom));display:flex;gap:8px;justify-content:center;flex-wrap:wrap}button{min-height:44px;padding:0 18px;border:0;border-radius:22px;background:#1b2130;color:#fff;font:inherit;cursor:pointer}button[aria-pressed=true]{background:#fff;color:#1b2130;box-shadow:0 0 0 2px #1b2130}button:focus-visible{outline:3px solid #2f6fed;outline-offset:2px}</style>
<canvas aria-label="__TITLE__"></canvas><nav></nav><script>
const SHOW=__SHOW__,ART=__ART__,BLINK=__BLINK__,TALL=__TALL__
const cv=document.querySelector('canvas'),cx=cv.getContext('2d'),nav=document.querySelector('nav'),still=matchMedia('(prefers-reduced-motion: reduce)').matches
for(const j of Object.values(ART))for(const g of j.groups){g.paths=g.shapes.map(s=>[s[0],new Path2D(s[1])]);if(g.clip){g.hole=new Path2D();g.clip.forEach(d=>g.hole.addPath(new Path2D(d)))}}
let clip=SHOW.clips[0],since=performance.now(),zoom=1,px=0,py=0,look=[0,0],aim=[0,0],eyes=true,dirty=true,last=''
const full=c=>c.frames.reduce((a,f)=>a+f[1],0),shut=t=>{t%=BLINK.reduce((a,b)=>a+b[0]+b[1],0);for(const[a,b]of BLINK){if(t<a)return false;if(t<a+b)return true;t-=a+b}return false}
function at(c,ms){const n=full(c);ms=c.loop===false?Math.min(ms,n-1):ms%n;for(const f of c.frames){if(ms<f[1])return f;ms-=f[1]}return c.frames.at(-1)}
function size(){const r=devicePixelRatio||1;cv.width=innerWidth*r;cv.height=innerHeight*r;dirty=true}
const base=()=>Math.min(cv.height*.8/TALL,cv.width*.9/(TALL*.5))
function draw(now){
  requestAnimationFrame(draw);const t=now-since,f=at(clip,t),j=ART[f[0]],closed=shut(now/1000),grow=still?0:(clip.breathe||0)*(.5-.5*Math.cos(now/1000*Math.PI*2/3.8));for(const i of[0,1])look[i]+=(aim[i]-look[i])*.18
  const key=[f[0],f[2],closed,grow.toFixed(5),look[0].toFixed(1),look[1].toFixed(1)].join();if(!dirty&&key===last)return;dirty=false;last=key
  const k=base()*zoom,u=j.unit;cx.setTransform(1,0,0,1,0,0);cx.clearRect(0,0,cv.width,cv.height);cx.setTransform((f[2]?-k:k)/u,0,0,k*(1+grow)/u,cv.width/2+px,cv.height*.88+py);cx.translate(-j.anchor[0]*u,-j.anchor[1]*u)
  for(const g of j.groups){if(g.part&&g.state!==(g.part==='eyes'&&closed&&j.groups.some(q=>q.part==='eyes'&&q.state==='shut')?'shut':'open'))continue;cx.save();if(g.hole)cx.clip(g.hole,'evenodd');if(g.moves)cx.translate((f[2]?-1:1)*look[0]*u,look[1]*u);for(const[c,p]of g.paths){cx.fillStyle=c;cx.fill(p,'evenodd')}cx.restore()}
}
function play(c){clip=c;since=performance.now();dirty=true;[...nav.children].forEach(b=>b.setAttribute('aria-pressed',b.textContent===c.name))}
if(SHOW.clips.length>1)for(const c of SHOW.clips){const b=document.createElement('button');b.textContent=c.name;b.onclick=()=>play(c);nav.append(b)}
const down=new Map();let was=0
function scale(q,x,y){const n=Math.min(40,Math.max(.4,zoom*q));q=n/zoom;const r=devicePixelRatio||1;x=x*r-cv.width/2;y=y*r-cv.height*.88;px=x-(x-px)*q;py=y-(y-py)*q;zoom=n;dirty=true}
cv.onpointerdown=e=>{cv.setPointerCapture(e.pointerId);down.set(e.pointerId,[e.clientX,e.clientY]);was=0}
cv.onpointermove=e=>{const r=devicePixelRatio||1,o=down.get(e.pointerId);if(eyes){const x=(e.clientX*r-cv.width/2-px)/(base()*zoom),y=(e.clientY*r-cv.height*.88-py)/(base()*zoom)+TALL*.88;aim=[Math.max(-1,Math.min(1,x/2600))*TALL*.0034,Math.max(-1,Math.min(1,y/2600))*TALL*.0018]}if(!o)return;if(down.size===1){px+=(e.clientX-o[0])*r;py+=(e.clientY-o[1])*r;dirty=true}down.set(e.pointerId,[e.clientX,e.clientY]);if(down.size===2){const[a,b]=[...down.values()],d=Math.hypot(a[0]-b[0],a[1]-b[1]);if(was)scale(d/was,(a[0]+b[0])/2,(a[1]+b[1])/2);was=d}}
cv.onpointerup=cv.onpointercancel=e=>{down.delete(e.pointerId);was=0};cv.onwheel=e=>{e.preventDefault();scale(Math.exp(-e.deltaY*.0015),e.clientX,e.clientY)};cv.ondblclick=()=>{zoom=1;px=py=0;dirty=true}
onkeydown=e=>{if(e.key==='e'||e.key==='E'){eyes=!eyes;if(!eyes)aim=[0,0]}if(e.key==='0'){zoom=1;px=py=0;dirty=true}if(e.key==='+'||e.key==='=')scale(1.25,innerWidth/2,innerHeight/2);if(e.key==='-')scale(.8,innerWidth/2,innerHeight/2)}
onresize=size;size();play(clip);requestAnimationFrame(draw)
</script></html>'''

def arts(show, here):
    names = {f[0] for c in show['clips'] for f in c['frames']}; d = os.path.join(here,show.get('drawings','.')); return {n:json.load(open(os.path.join(d,n+'.json'))) for n in sorted(names)}

def page(show, art, out):
    small = {n:dict(unit=j['unit'],anchor=j['anchor'],groups=[{k:([s[:2] for s in v] if k=='shapes' else v) for k,v in g.items() if k!='name'} for g in j['groups']]) for n,j in art.items()}; text = PAGE
    safe = lambda v: json.dumps(v,separators=(',',':')).replace('</','<\\/'); title = show.get('title','Character').replace('&','&amp;').replace('<','&lt;').replace('"','&quot;')
    for a,b in (('__TITLE__',title),('__BACK__',show.get('back','#dfe5ea')),('__SHOW__',safe(show)),('__ART__',safe(small)),('__BLINK__',json.dumps(BLINK)),('__TALL__',str(next(iter(art.values()))['tall']))): text = text.replace(a,b)
    open(out,'w').write(text); print(f'{out}: {len(art)} drawings, {os.path.getsize(out)//1000} kB')

def film(show, art, out, o):
    c = next((c for c in show['clips'] if c['name']==o.clip),show['clips'][0]); tall = next(iter(art.values()))['tall']; H = o.height; k = H*.86/tall; used = [art[f[0]] for f in c['frames']]; side = max(max(j['anchor'][0],j['size'][0]-j['anchor'][0]) for j in used)*k*1.08; W = o.width or int(np.ceil(2*side/2)*2); back = raster.bgr('#00b140' if o.back=='green' else o.back or show.get('back','#dfe5ea')); whole = sum(f[1] for f in c['frames'])/1000; long = o.seconds or whole; done = {}
    p = subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r',str(o.fps),'-i','-','-c:v','libx264','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',out],stdin=subprocess.PIPE)
    for n in range(round(long*o.fps)):
        t = n/o.fps; ms = t*1000%(whole*1000) if c.get('loop',True) else min(t*1000,whole*1000-1)
        for f in c['frames']:
            if ms<f[1]: break
            ms -= f[1]
        j = art[f[0]]; off = shut(t) and any(g.get('part')=='eyes' and g['state']=='shut' for g in j['groups']); key = f[0],len(f)>2 and f[2],off
        if key not in done: x,y = j['anchor']; done[key] = raster.paint(j,k,(x-W/2/k,y-H*.94/k,x+W/2/k,y+H*.06/k),back,{'eyes':'shut'} if off else None); done[key] = cv2.resize(done[key],(W,H)) if done[key].shape[:2]!=(H,W) else done[key]; done[key] = done[key][:,::-1] if key[1] else done[key]
        im = done[key]; grow = c.get('breathe',0)*(.5-.5*np.cos(t*np.pi*2/3.8))
        if grow: im = cv2.warpAffine(im,np.float32([[1,0,0],[0,1+grow,-grow*H*.94]]),(W,H),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
        p.stdin.write(np.ascontiguousarray(im).tobytes())
    p.stdin.close(); p.wait(); print(f'{out}: {W} x {H}, {long:.1f} s, {len(done)} pictures painted')

if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument('show'); p.add_argument('out'); p.add_argument('--clip'); p.add_argument('--height',type=int,default=1080); p.add_argument('--width',type=int); p.add_argument('--seconds',type=float); p.add_argument('--fps',type=int,default=24); p.add_argument('--back'); o = p.parse_args(); show = json.load(open(o.show)); art = arts(show,os.path.dirname(os.path.abspath(o.show)))
    page(show,art,o.out) if o.out.endswith('.html') else film(show,art,o.out,o)
