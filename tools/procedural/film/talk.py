"""Prepares Sera's spoken lines for the page: where the mouth sits on every drawing of the head and how it opens to the sound of each line.
Usage: python3 talk.py TURN_DIR DOWN_DIR LOOP_DIR LOW_DIR [CHECK.png]   (the same drawings as gaze.py; reads web/sera/data/head.js and assets/audio/live)"""
import base64, gzip, json, os, re, subprocess, sys, tempfile
import cv2, numpy as np
from pocketsphinx import Decoder
from scipy import ndimage as ni
import gaze, mouths

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(f'{HERE}/../../..'); LIVE = f'{ROOT}/assets/audio/live'; DATA = f'{ROOT}/web/sera/data'
FPS, RATE = 12, 16000                       # like the clip, the mouth changes its drawing 12 times a second and never in between
# The letters are the shapes of mouths.py, '.' is the closed mouth of the drawing.
SOUNDS = dict(AA='A',AE='A',AH='a',AO='O',AW='Au',AY='Ai',EH='E',ER='r',EY='Ei',IH='i',IY='i',OW='Ou',OY='Oi',UH='u',UW='u',B='.',M='.',P='.',F='f',V='f',W='u',R='r',G='k',K='k',NG='k',HH='k',L='k',S='s',Z='s',SH='s',ZH='s',CH='s',JH='s',SIL='.')
WEIGHT = {'.':2.6,'f':1.8,'s':1.2,'k':.7,'i':.8}
QUIET = [(.62,dict(A='a',O='o')),(.40,dict(A='e',a='e',E='e',O='o')),(.22,dict(A='k',a='k',e='k',E='i',O='u',o='u'))]
NAMES = {'sera': 'S EH R AH', 'lindholm': 'L IH N D HH OW L M', 'cedric': 'S EH D R IH K', 'mana': 'M AA N AH'}
CODE = '0123456789abcdefghijklmnopqrstuvwxyz'

def phones(line, pcm):
    """Every sound of the line with its start and end in seconds."""
    d = Decoder(samprate=RATE,bestpath=False,loglevel='FATAL'); out = []
    for w,p in NAMES.items():
        if d.lookup_word(w) is None: d.add_word(w,p,True)
    for text,a,b in line.get('parts',[[line['en'],0,len(pcm)/RATE]]):
        x = pcm[int(a*RATE):int(b*RATE)]; x = np.pad(x*.6/abs(x).max(),RATE//5); x = (x*32767).astype(np.int16).tobytes(); d.set_align_text(' '.join(re.sub("[^a-z' ]",' ',text.lower()).split()))
        for step in range(2):
            d.start_utt(); d.process_raw(x,full_utt=True); d.end_utt()
            if not step: d.set_alignment()
        out += [(p.name,p.start/100-.2+a,(p.start+p.duration)/100-.2+a) for w in d.get_alignment() for p in w if p.name!='SIL']
    return out

def mouth(im, eyes):
    """The lip line and the shade of the lower lip: both lie on bare skin, the shade under the middle of the line."""
    A = cv2.cvtColor(im.astype(np.float32)/255,cv2.COLOR_BGR2LAB); L,a = A[...,0],A[...,1]; ex,ey = [np.mean([e[k] for e in eyes]) for k in ('cx','cy')]
    skin = (L>86)&(a>3)&(a<14)&(A[...,2]>10); n,l,st,ce = cv2.connectedComponentsWithStats(((L>64)&(L<86)&(a>11)).astype(np.uint8)); m,dl,ds,dc = cv2.connectedComponentsWithStats((L<62).astype(np.uint8)); best = None
    for i in range(1,n):
        x,y,w,h,s = st[i]; u,v = ce[i]
        if not(120<s<900 and 18<w<60 and h<24 and abs(u-ex)<230 and 90<v-ey<400): continue
        q = np.s_[y-4:y+h+4,x-4:x+w+4]; o = l[q]==i; ring = (cv2.dilate(o.astype(np.uint8),np.ones((7,7)))>0)&~o
        parts = [j for j in range(1,m) if ds[j,4]>12 and ds[j,2]<130 and ds[j,3]<34 and abs(dc[j][0]-u)<75 and 8<v-dc[j][1]<62]
        score = 2*skin[q][ring].mean()+min(sum(ds[j,2] for j in parts),110)/60
        if parts and (best is None or score>best[0]): best = (score,i,parts)
    _,i,parts = best; yy,xx = np.where(np.isin(dl,parts)); t = np.arctan(np.polyfit(xx,yy,1)[0]); u = xx*np.cos(t)+yy*np.sin(t); a,b = [(float(xx[k]),float(yy[k])) for k in (u.argmin(),u.argmax())]
    x,y,w,h,_ = st[i]; mid = ((a[0]+b[0])/2,(a[1]+b[1])/2); t = np.arctan2(b[1]-a[1],b[0]-a[0]); width = np.hypot(b[0]-a[0],b[1]-a[1])
    return dict(x=round(mid[0],1),y=round(mid[1],1),w=round(float(width),1),turn=round(float(t),3),off=round(float((ce[i][0]-mid[0])/(width/2)),2),line=[int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())],lip=[int(x),int(y),int(x+w),int(y+h)])

def sound(path, out):
    """Even loudness, a small mp3 and the loudness curve of the line."""
    f = 'highpass=f=70,loudnorm=I=-17:TP=-1.5:LRA=11'; info = subprocess.run(['ffmpeg','-hide_banner','-i',path,'-af',f+':print_format=json','-f','null','-'],capture_output=True,text=True).stderr; k = json.loads(info[info.rindex('{'):])
    f += f":measured_I={k['input_i']}:measured_TP={k['input_tp']}:measured_LRA={k['input_lra']}:measured_thresh={k['input_thresh']}:offset={k['target_offset']}:linear=true"
    subprocess.run(['ffmpeg','-v','error','-y','-i',path,'-af',f,'-ar','44100','-ac','1','-b:a','96k',out],check=True)
    pcm = np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',out,'-f','s16le','-ar',str(RATE),'-ac','1','-'],capture_output=True,check=True).stdout,np.int16)/32768
    r = np.sqrt(ni.gaussian_filter1d(pcm**2,RATE*.018)); return pcm, r

def track(line, pcm, r):
    """The shape of the mouth and the stress of the voice, FPS times a second. Of the sounds in one step the most telling one counts."""
    n = 240; loud = r[::RATE//n]; top = np.maximum(ni.maximum_filter1d(loud,int(n*1.2)),.25*np.percentile(loud,97)); level = np.clip(loud/top,0,1); P = phones(line,pcm); steps = []
    for k in range(int(len(loud)/n*FPS)+1):
        a,b = k/FPS+.03,(k+1)/FPS+.03; score = {'.':.012}
        for name,u,v in P:
            s = SOUNDS.get(name,'i'); at = np.linspace(u,min(v,u+(.16 if name in ('T','D','K','G','CH','JH','P','B') else .40)),len(s)+1)
            for c,p,q in zip(s,at,at[1:]): score[c] = score.get(c,0)+max(0,min(b,q)-max(a,p))*WEIGHT.get(c,1)
        c = max(score,key=score.get); l = float(np.max(level[int(a*n):max(int(b*n),int(a*n)+1)],initial=0))
        for limit,small in QUIET:
            if l<limit: c = small.get(c,c)
        steps.append(c if l>.05 else '.')
    # Lips that meet are what the eye checks first, so no such sound gets lost between two louder ones.
    for name,u,v in P:
        c = SOUNDS.get(name,'i')
        if c in '.f' and name!='SIL':
            k = [i for i in range(len(steps)) if (i+1)/FPS+.03>u and i/FPS+.03<v]
            if k and all(steps[i]!=c for i in k): steps[min(max(int(((u+v)/2-.03)*FPS),0),len(steps)-1)] = c
    return ''.join(steps),ni.gaussian_filter1d(level,n*.05)[::n//FPS],P

def main():
    t = open(f'{DATA}/head.js').read(); raw = gzip.decompress(base64.b64decode(re.search('[A-Za-z0-9+/=]{1000,}',t)[0])); D = json.loads(raw[:raw.index(b'\n')])['drawings']; M,sheet = {},[]
    for n in sorted(map(int,D)): M[n] = mouth(gaze.picture(n),D[str(n)]['eyes'])
    shapes = mouths.shapes()
    lines = []
    with tempfile.TemporaryDirectory() as tmp:
        for q in json.load(open(f'{LIVE}/lines.json')):
            pcm,r = sound(f"{LIVE}/{q['file']}",f'{tmp}/a.mp3'); shape,stress,P = track(q,pcm,r)
            lines.append(dict(en=q['en'],when=q['when'],mouth=shape,stress=''.join(CODE[int(round(v*35))] for v in stress),mp3=base64.b64encode(open(f'{tmp}/a.mp3','rb').read()).decode())); sheet.append((P,r,shape))
    open(f'{DATA}/talk.js','w').write('window.TALK='+json.dumps(dict(fps=FPS,mouths=M,front=mouths.FRONT,shapes=shapes,lines=lines),ensure_ascii=False,separators=(',',':'))+';\n')
    print(len(M),'mouths',len(lines),'lines',round(os.path.getsize(f'{DATA}/talk.js')/1e6,2),'MB')
    if len(sys.argv)>5:
        rows = []
        for P,r,m in sheet:
            im = np.full((96,1500,3),255,np.uint8); x = lambda s: int(s*300)
            for i in range(0,len(r),RATE//300): cv2.line(im,(i*300//RATE,90),(i*300//RATE,90-int(r[i]*260)),(225,215,200),1)
            for w,a,b in P: cv2.line(im,(x(a),0),(x(a),96),(180,180,180),1); cv2.putText(im,w,(x(a)+2,11),0,.38,(90,90,90),1)
            for i,c in enumerate(m): cv2.putText(im,c,(x(i/FPS)+8,88),0,.55,(40,40,200),2)
            rows.append(im)
        cv2.imwrite(sys.argv[5],np.vstack(rows))
if __name__=='__main__': main()
