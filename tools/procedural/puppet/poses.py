"""Builds the poses view (web/sera/data/poses.js): real drawings from two Kling 4.5 clips and two still drawings, all as curves, with eyes that can look anywhere.
Usage: python3 poses.py WORK_DIR [draw|colours|read|soft|pack]   (default: all)
       python3 poses.py SOFA_DIR nap   packs a whole scene read by film/scene.py (web/sera/data/nap.js)"""
import base64, gzip, json, os, pickle, sys
from multiprocessing import get_context
import cv2, numpy as np
from scipy import ndimage as ni
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); W = next((a for a in sys.argv[1:] if a),'.'); sys.argv = [sys.argv[0],'',W]+[a for a in sys.argv[1:] if a and a!=W]
sys.path.insert(0,HERE)
from common import clean_neck
import eyes, scene
from soft import CELL, cover, parts, soften
from vector import G, disc

ART,TEST,OUT = [os.path.join(HERE,'../../..',p) for p in ('assets/characters/sera_body','films/poses','web/sera/data')]; P = scene.P
# Every pose is a loop with a way in and a way out; numbers are the frames of the clip where a new drawing starts.
CLIP = {'kling_poses': dict(stand=[129], wave_in=[29,32,35,38,41,44,47,50,53,56,61,63,65,67,69], wave=[71,74,76,78,80,82,84], wave_out=[98,101,104,107,110,113,116], hips_in=[155,158,161,164,167,170,173,176,179,182,185], hips=[190], hips_out=[197,200,203,206,209,230,233,236,239,242,245,248]),
        'kling_walk': dict(walk=list(range(28,54,2)))}
STILL = ('sit','lie'); SIZE = 1660/2336
# How many frames the last drawing of a part lasts: one frame too many mixes the next drawing in, and it shows as a ghost.
LAST = dict(wave_in=2,wave=2,walk=2)
# Breathing lifts everything above the waist, or, lying down, the chest.
BREATH = {'stand':('up',820,430,3.2),'sit':('up',1180,700,4.5),'lie':('chest',900,800,250,170,6)}

def plan(): return [(clip,name,f,min((fs+[f+LAST.get(name,3)])[i+1]-f,5)) for clip,seq in CLIP.items() for name,fs in seq.items() for i,f in enumerate(fs)]+[(None,n,0,0) for n in STILL]

def shift(a, b, box):
    """How far the face moved from picture a to picture b."""
    x0,y0,x1,y1 = box; g = lambda i: cv2.cvtColor(i,cv2.COLOR_BGR2GRAY).astype(np.float32); R = cv2.matchTemplate(g(b[y0-24:y1+24,x0-24:x1+24]),g(a[y0:y1,x0:x1]),cv2.TM_CCOEFF_NORMED); _,v,_,(x,y) = cv2.minMaxLoc(R)
    q = lambda l,m,r: .5*(l-r)/min(l-2*m+r,-1e-6); return x-24+(q(*R[y,x-1:x+2]) if 0<x<48 else 0),y-24+(q(*R[y-1:y+2,x]) if 0<y<48 else 0),v

def look(name, im, move, scale):
    """Puts clean eye whites into a drawing; the irises become data."""
    src,closed = [cv2.imread(f'{ART}/{name}{s}.png') for s in ('','_closed')]; e = eyes.split(name,clean_neck(name,src),clean_neck(name,closed)); w,h = e['size']
    m = np.zeros((h,w),np.uint8); [cv2.fillPoly(m,[np.array(q['open'][0]).reshape(-1,2).round().astype(int)],1) for q in e['eyes']]; m = G(cv2.dilate(m,disc(23)),3.5)
    B = cv2.invertAffineTransform(e['M']); B = B*scale; B[:,2] += move; put = lambda a: cv2.warpAffine(a,B,im.shape[1::-1],flags=cv2.INTER_AREA,borderMode=cv2.BORDER_REPLICATE if a.ndim>2 else cv2.BORDER_CONSTANT); a = put(m)[...,None].clip(0,1)
    return B,e['eyes'],[(im*(1-a)+put(x).astype(np.float32)*a).round().clip(0,255).astype(np.uint8) for x in (e['base'],e['closed'])],a[...,0]>.02

def drawings():
    os.makedirs(P('drawings'),exist_ok=True); os.makedirs(P('curves'),exist_ok=True); L = plan(); caps = {}; meta = []; first = None; rig = cv2.resize(cv2.imread(f'{ART}/rig.png'),None,fx=SIZE,fy=SIZE,interpolation=cv2.INTER_AREA); box = [int(v*SIZE) for v in (745,285,935,445)]
    for clip in CLIP:
        c = cv2.VideoCapture(f'{TEST}/{clip}.mp4'); caps[clip] = []
        while True:
            ok,f = c.read()
            if not ok: break
            caps[clip].append(f)
    for j,(clip,name,f,hold) in enumerate(L):
        if clip: im = np.mean([caps[clip][i].astype(np.float32) for i in range(f+(hold>2),f+max(hold,2))],0); dx,dy,v = map(float,shift(rig,im.round().astype(np.uint8),box)); who,scale = 'rig',SIZE
        else: im = clean_neck(name,cv2.imread(f'{ART}/{name}.png')).astype(np.float32); dx,dy,v,who,scale = 0,0,1,name,1
        B,E,(op,sh),zone = look(who,im,(dx,dy),scale); cv2.imwrite(P('drawings',f'{j:03d}.png'),op); meta.append(dict(name=name,hold=hold,move=[round(dx,2),round(dy,2)],match=round(float(v),3)))
        if name in ('stand',*STILL): cv2.imwrite(P(f'{who}_shut.png'),sh); cv2.imwrite(P(f'{who}_zone.png'),zone.astype(np.uint8)*255); json.dump(dict(back=[round(float(v),5) for v in B.ravel()],eyes=E,move=[dx,dy]),open(P(f'{who}.json'),'w'))
    json.dump(meta,open(P('meta.json'),'w')); json.dump(dict(start=list(range(len(L))),frames=len(L)),open(P('holds.json'),'w')); return meta

def read(j):
    cv2.setNumThreads(1); n = len(plan()); C = np.load(P('colours.npy')); who = {n:'rig',n+1:'sit',n+2:'lie'}.get(j)
    if who: im = cv2.imread(P(f'{who}_shut.png')); z = cv2.imread(P(f'{who}_zone.png'),0)>0; layers = scene.trace(im,C,z)
    else:
        im = scene.draw(j); wall = np.median(im[:40].reshape(-1,3),0); d = G(np.abs(im-wall).max(-1),1); z = cv2.dilate(cv2.morphologyEx((d>9).astype(np.uint8),cv2.MORPH_OPEN,disc(1))|(d>30),disc(6)); k,l,st,_ = cv2.connectedComponentsWithStats(z); z = ni.binary_fill_holes(np.r_[False,st[1:,4]>4000][l]); layers = scene.trace(im,C,z,True)
    pickle.dump(layers,open(P('curves',f'{j:03d}.pkl'),'wb')); return sum(len(c) for _,s in layers for c in s)

def shades(j):
    """Soft gradients for a drawing that has been read."""
    cv2.setNumThreads(1); n = len(plan()); who = {n:'rig',n+1:'sit',n+2:'lie'}.get(j); im = cv2.imread(P(f'{who}_shut.png')) if who else scene.draw(j); layers = pickle.load(open(P('curves',f'{j:03d}.pkl'),'rb')); ink = G(scene.inkness(scene.lab(cv2.resize(im,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC))),.7); os.makedirs(P('soft'),exist_ok=True)
    out = soften(layers,im,ink,cover(parts(layers)[0],im.shape)>=0 if who else None); pickle.dump(out,open(P('soft',f'{j:03d}.pkl'),'wb')); return sum(isinstance(c,dict) for c,_ in out)

def extent(js):
    """Box of the figure over some drawings, and where it stands on the floor."""
    q = np.concatenate([c for j in js for _,cs in pickle.load(open(P('curves',f'{j:03d}.pkl'),'rb')) for c in cs]); (x0,y0),(x1,y1) = np.percentile(q,.02,0),np.percentile(q,99.98,0); f = q[q[:,1]>y1-(y1-y0)*.05,0]
    return [round(float(v)) for v in (x0,y0,x1,y1)],[round(float(v)) for v in (f.min(),f.max())]

def sheet(col):
    """A gradient for the page: twice the cell where the shape is big enough; green, then red and blue against it, in steps of 2, each value as the change from its neighbour."""
    q = col['rgb'].astype(np.float32); c = CELL
    if min(q.shape[:2])>5: q = cv2.GaussianBlur(q,(0,0),.7); q = np.pad(q,((0,1-q.shape[0]%2),(0,1-q.shape[1]%2),(0,0)),'edge')[::2,::2]; c *= 2
    q = (q/2).round().astype(int); q = np.stack([q[...,1],q[...,0]-q[...,1],q[...,2]-q[...,1]]); d = q.copy(); d[:,:,1:] -= q[:,:,:-1]; d[:,1:,0] -= q[:,:-1,0]; return [*col['at'],q.shape[2],q.shape[1],c],(d&255).astype(np.uint8).tobytes()

def pack(files, head, out, var, eps=.32, wall=None, grid=1):
    """Points as steps from the point before, in 1/8 pixel, seven bits a byte, then the gradients of the drawing; all of it gzipped."""
    body = bytearray(); D = []
    for f in files:
        layers = []; at = len(body); tones = b''
        for i,(col,cs) in enumerate(pickle.load(open(f,'rb'))):
            if wall and not D and not i: col = wall
            q = [cv2.approxPolyDP(c.astype(np.float32)[:,None],eps,True)[:,0] for c in cs]; q = [np.round(c*8/grid).astype(np.int64)*grid for c in q if len(c)>2]
            if not q: continue
            if isinstance(col,dict): col,t = sheet(col); tones += t; layers.append([col,[len(c) for c in q]])
            else: layers.append(['#%02x%02x%02x'%tuple(int(v) for v in col[2::-1]) if len(col)==3 else 'rgba(%d,%d,%d,%g)'%(*col[2::-1],col[3]),[len(c) for c in q]])
            for c in q:
                d = np.diff(np.vstack([[0,0],c]),axis=0).ravel()
                for v in np.where(d<0,-2*d-1,2*d).tolist():
                    while v>127: body.append(v&127|128); v >>= 7
                    body.append(v)
        D.append(dict(at=at,tone=len(body),layers=layers)); body += tones
    raw = json.dumps(dict(head,drawings=D),ensure_ascii=False,separators=(',',':')).encode()+b'\n'+bytes(body); z = base64.b64encode(gzip.compress(raw,9)).decode(); open(out,'w').write(f'window.{var}="{z}";\n'); return len(z)

if __name__=='__main__':
    step = sys.argv[3] if len(sys.argv)>3 else 'all'; run = lambda s: step in ('all',s); n = len(plan())
    if step=='nap':
        H = json.load(open(P('holds.json'))); st = H['start']+[H['frames']]; L = pickle.load(open(P('plate.pkl'),'rb')); os.path.isdir(P('soft')) or sys.exit('run film/scene.py WORK_DIR soft first')
        head = dict(parts={'scene':[[i+1,st[i+1]-st[i]] for i in range(len(st)-1)],'nap':[[len(st)-1,24]]},wall='#%02x%02x%02x'%tuple(int(v) for v in L[0][0][2::-1]),box={'nap':[0,0,1920,1080]})
        print(round(pack([P('soft','plate.pkl')]+[P('soft',f'{i:03d}.pkl') for i in range(len(st)-1)],head,f'{OUT}/nap.js','NAP',.42,L[0][0])/1e6,2),'MB'); sys.exit()
    if run('draw'): print([(m['name'],*m['move'],m['match']) for m in drawings()])
    if run('colours'): print(scene.colours(n),'colours')
    if run('read'):
        with get_context('spawn').Pool(4) as p: print(sum(p.map(read,range(n+3),chunksize=1)),'points')
    if run('soft'):
        with get_context('spawn').Pool(2) as p: print(sum(p.map(shades,range(n+3),chunksize=1)),'gradients')
    if run('pack'):
        M = json.load(open(P('meta.json'))); parts = {}
        for j,m in enumerate(M): parts.setdefault(m['name'],[]).append([j,m['hold'],*m['move']])
        face = {k:dict(json.load(open(P(f'{k}.json'))),shut=n+i) for i,k in enumerate(('rig','sit','lie'))}
        box,feet = {},{}
        for k,names in dict(stand=('stand','wave','hips'),walk=('walk',),sit=('sit',),lie=('lie',)).items(): box[k],feet[k] = extent([q[0] for m in names for q in parts[m]])
        # Standing, waving and hands on hips share one place: the middle is that of the standing figure.
        a,mid = box['stand'],sum(extent([parts['stand'][0][0]])[0][::2])/2; r = max(mid-a[0],a[2]-mid); a[0],a[2] = round(mid-r),round(mid+r); feet['stand'] = extent([parts['stand'][0][0]])[1]
        print(box,feet,round(pack([P('soft',f'{j:03d}.pkl') for j in range(n+3)],dict(parts=parts,face=face,breath=BREATH,box=box,feet=feet,size=SIZE),f'{OUT}/poses.js','POSES')/1e6,2),'MB')
