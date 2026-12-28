"""Reads films of Sera shot on a flat green screen (and a flat magenta desk): only what is not screen becomes curves.
Usage: python3 film.py WORK_DIR [draw|colours|read|soft|set]   WORK_DIR/plan.json: {"clips": {name: file}, "drawings": [[clip, first frame, frames], ...], "still": picture or null, "set": {name: picture}, "runs": [[from, to], ...], "head": {...}}
       python3 film.py WORK_DIR pack OUT.js NAME                      the drawings with "head"
       python3 film.py WORK_DIR things OUT.js NAME piece=WORK_DIR ...  pieces of several films in one file
Files are given from the klasa-f directory. still is the empty set of the film; the pictures in "set" are read as well, as pieces of the room that do not move."""
import json, os, pickle, sys, tempfile
from multiprocessing import get_context
import cv2, numpy as np
from scipy import ndimage as ni
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); ARGS = [a for a in sys.argv[1:] if a]; W = ARGS[0]; sys.argv = [sys.argv[0],'',*ARGS]; ROOT = os.path.join(HERE,'../../..'); sys.path[:0] = [os.path.join(HERE,'../film'),os.path.join(HERE,'../puppet')]
import scene
from soft import cover, parts, soften
from vector import G, disc, lab

P = scene.P; PLAN = json.load(open(P('plan.json'))); N = len(PLAN['drawings'])
# Green or magenta: no cloth, hair or skin of hers comes near.
MAGENTA = (160,20,222)
screen = lambda m: (m[...,1]<-14)|((m[...,1]>42)&(m[...,2]<8))

def draw():
    os.makedirs(P('drawings'),exist_ok=True); need = {}; ink = plate(); ink = None if ink is None else lines(ink)
    for j,(clip,f,n) in enumerate(PLAN['drawings']): need.setdefault(clip,{}).update({i:j for i in range(f,f+n)})
    for clip,at in need.items():
        c = cv2.VideoCapture(os.path.join(ROOT,PLAN['clips'][clip])); sums = {}; i = 0
        while True:
            ok,f = c.read()
            if not ok: break
            if i in at: a = sums.setdefault(at[i],[0,0]); a[0] = a[0]+f.astype(np.float32); a[1] += 1
            i += 1
        for j,(s,n) in sums.items(): a = (s/n).round().astype(np.uint8); cv2.imwrite(P('drawings',f'{j:03d}.png'),a if ink is None else empty(a,ink))

def ground(im):
    """Magenta of the desk, and magenta or green."""
    f = im.astype(int); m = (f[...,2]-f[...,1]>70)&(f[...,0]-f[...,1]>40)&(f.max(-1)>135); return m, m|((f[...,1]-f[...,2]>45)&(f[...,1]-f[...,0]>45))

def lines(base):
    """The ink of the flat desk in the empty set: thin dark lines beside the magenta."""
    m,s = ground(base); return cv2.dilate(((cv2.morphologyEx(s.astype(np.uint8),cv2.MORPH_CLOSE,disc(6))>0)&~s&(cv2.dilate(m.astype(np.uint8),disc(5))>0)).astype(np.uint8),disc(2))>0 if m.mean()>.02 else None

def empty(im, ink):
    """The room draws the desk itself, so its lines are screen as well, except where something wider than a line covers them."""
    m,s = ground(im); body = cv2.dilate(cv2.morphologyEx((~s).astype(np.uint8),cv2.MORPH_OPEN,disc(4)),disc(1))>0
    out = im.copy(); out[ink&~body&((im.max(-1)<125)|m)] = MAGENTA; return out

def plate(): return cv2.imread(os.path.join(ROOT,PLAN['still'])) if PLAN.get('still') else None

def still():
    a = plate()
    if a is None: a = scene.draw(0); return np.full_like(a,np.median(a[:40].reshape(-1,3),0).astype(np.uint8))
    ink = lines(a); return a if ink is None else empty(a,ink)

def zone(im, base):
    """Where a drawing differs from the empty set, without crumbs of the compression."""
    d = G(np.abs(im.astype(np.float32)-base).max(-1),1.2); z = cv2.dilate(cv2.morphologyEx((d>9).astype(np.uint8),cv2.MORPH_OPEN,disc(1))|(d>30).astype(np.uint8),disc(5)); z = ni.binary_fill_holes(cv2.morphologyEx(z,cv2.MORPH_CLOSE,disc(6)))
    n,l,st,_ = cv2.connectedComponentsWithStats(z.astype(np.uint8)); return np.r_[False,st[1:,4]>900][l]

def memory():
    base = still(); keep = scene.Memory(base); scene.trace(base,np.load(P('colours.npy')),keep=keep); pickle.dump(vars(keep),open(P('still.pkl'),'wb'))

def read(run):
    cv2.setNumThreads(1); base = still(); m = scene.Memory(base); vars(m).update(pickle.load(open(P('still.pkl'),'rb'))); C = np.load(P('colours.npy')); last = None; os.makedirs(P('curves'),exist_ok=True)
    for j in range(*run):
        im = scene.draw(j); keep = m.copy(im); L = scene.trace(im,C,zone(im,base),True,last,m,keep,screen); last = keep; pickle.dump(L+scene.eyes(im),open(P('curves',f'{j:03d}.pkl'),'wb'))

def shades(j):
    cv2.setNumThreads(1); im = scene.draw(j); L = pickle.load(open(P('curves',f'{j:03d}.pkl'),'rb')); ink = G(scene.inkness(lab(cv2.resize(im,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC))),.7); os.makedirs(P('soft'),exist_ok=True)
    pickle.dump(soften(L,im,ink,cover(parts(L)[0],im.shape)>=0),open(P('soft',f'{j:03d}.pkl'),'wb'))

def piece(name):
    cv2.setNumThreads(1); im = cv2.imread(os.path.join(ROOT,PLAN['set'][name])); L = scene.trace(im,np.load(P('colours.npy')),None,True,key=screen); ink = G(scene.inkness(lab(cv2.resize(im,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC))),.7); os.makedirs(P('soft'),exist_ok=True)
    pickle.dump(soften(L,im,ink,cover(parts(L)[0],im.shape)>=0),open(P('soft',f'{name}.pkl'),'wb'))

GREEN = np.array([102,194,88],np.float32)
def clean(q):
    """A colour (BGR) without the light of the screen: green is taken out as if it shone through, magenta is levelled."""
    q = np.asarray(q,np.float32); b,g,r = q[...,0],q[...,1],q[...,2]
    # Her dark blue hair has less green than the mean of red and blue, everything else about as much.
    usual = np.where((q.max(-1)<135)&(b>r),-5,6); a = np.clip(1-(g-(b+r)/2-usual)/(99-usual),.25,1)[...,None]; q = np.where(a<1,(q-(1-a)*GREEN)/a,q)
    over = np.clip(np.minimum(q[...,0],q[...,2])-q[...,1],0,None)[...,None]*[1,0,1]; return (q-over).clip(0,255)

def bundle(files, out, name, head, eps=.5, grid=1):
    from poses import pack
    box = []; tmp = tempfile.mkdtemp()
    for i,f in enumerate(files):
        L = [(dict(c,rgb=clean(c['rgb'][...,::-1])[...,::-1]) if isinstance(c,dict) else (*clean(c[:3]),*c[3:]),s) for c,s in pickle.load(open(f,'rb'))]; files[i] = f = os.path.join(tmp,f'{i}.pkl'); pickle.dump(L,open(f,'wb')); q = np.concatenate([c for _,cs in L for c in cs]); box.append([int(v) for v in (*np.floor(q.min(0)-2),*np.ceil(q.max(0)+3))])
    print(name,len(files),round(pack(files,dict(head,box=box),out,name,eps,None,grid)/1e6,2),'MB')

if __name__=='__main__':
    step = sys.argv[3] if len(sys.argv)>3 else 'all'; run = lambda s: step in ('all',s); extra = sys.argv[4:]; pool = lambda n: get_context('spawn').Pool(n)
    if run('draw'): draw()
    if run('colours'): print(scene.colours(N),'colours'); memory()
    if run('read'):
        with pool(4) as p: p.map(read,[tuple(r) for r in PLAN.get('runs') or [(round(i*N/4),round((i+1)*N/4)) for i in range(4)]],chunksize=1)
    if run('soft'):
        with pool(4) as p: p.map(shades,range(N),chunksize=2)
    if run('set'):
        with pool(2) as p: p.map(piece,PLAN.get('set',{}))
    if step=='pack':
        eyes = os.path.exists(P('face.json')); bundle([P('soft',f'{j:03d}.pkl') for j in range(N)]+[P('soft','shut.pkl')]*eyes,*extra[:2],dict(PLAN.get('head',{}),**(dict(face=json.load(open(P('face.json')))) if eyes else {}),**{k:json.load(open(P(k+'.json'))) for k in ('near','clip','soles') if os.path.exists(P(k+'.json'))}),*[float(extra[2]),int(extra[3])] if extra[2:] else [])
    if step=='things': q = [e.split('=') for e in extra[2:]]; bundle([os.path.join(w,'soft',f'{n}.pkl') for n,w in q],*extra[:2],dict(names=[n for n,_ in q]))
