"""Turns a whole shot (figure, props, still background) into curves: one drawing of the empty set, then for every new drawing of the clip only what differs from it.
Usage: python3 scene.py CLIP.mp4 WORK_DIR [split|colours|plate|read|soft|pack]   (default: all)
Colours are found in the clip itself, so it works for any set and costume."""
import json, os, pickle, subprocess, sys
from multiprocessing import get_context
import cv2, numpy as np
from functools import lru_cache
from scipy import ndimage as ni
from skimage import measure, segmentation
from vector import lab, G, disc, curves, irises
from soft import soften, parts, cover

W = sys.argv[2] if len(sys.argv)>2 else '.'
P = lambda *a: os.path.join(W,*a)
draw = lambda j: cv2.imread(P('drawings',f'{j:03d}.png'))
BASE = 6.0; K = 2; STEPS = (.16,.3,.44,.58,.72,.86)  # lines are read at twice the size, or an iris and the gold trim get lost

def split(clip, thr=5):
    """A TV-style clip holds every drawing for a few frames: finds where the picture really changes and averages each hold."""
    for d in ('frames','drawings'): os.makedirs(P(d),exist_ok=True)
    subprocess.run(['ffmpeg','-v','error','-y','-i',clip,'-an',P('frames','%04d.png')],check=True); n = len([f for f in os.listdir(P('frames')) if f.endswith('.png')])
    with get_context('spawn').Pool(4) as p: small = p.map(_small,range(n),chunksize=8)
    d = np.r_[0,[np.sort(cv2.blur(np.abs(a-b),(9,9)).ravel())[-1500:].mean() for a,b in zip(small,small[1:])]]
    st = [0]+[i for i in range(2,n) if d[i]>thr and d[i]>=d[max(0,i-1):i+2].max()]; json.dump({'start':st,'frames':n,'change':[round(float(v),2) for v in d]},open(P('holds.json'),'w'))
    with get_context('spawn').Pool(4) as p: p.starmap(_mean,[(j,a,b) for j,(a,b) in enumerate(zip(st,st[1:]+[n]))])
    return st

def _small(i): a = cv2.imread(P('frames',f'{i+1:04d}.png')); return cv2.cvtColor(cv2.resize(a,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY).astype(np.float32)
def _mean(j,a,b): cv2.imwrite(P('drawings',f'{j:03d}.png'),np.mean([cv2.imread(P('frames',f'{i+1:04d}.png')).astype(np.float32) for i in range(a+(b-a>1),min(b,a+6))],0).round().astype(np.uint8))

def inkness(A):
    """1 on a line, 0 beside it, measured against what is around: a line on cream and a line on a black boot both count."""
    L = A[...,0]; gold = np.clip((A[...,2]-15)/7,0,1)*np.clip((L-30)/15,0,1); out = 0
    # A faint line has to be narrow, or the soft shadow of a fold would count as one. Gold is measured against gold.
    for r,s in ((4,1.2),(6,2.)):
        ring = G(cv2.morphologyEx(L,cv2.MORPH_CLOSE,disc(r)),s); ring = ring*(1-gold)+np.minimum(ring,72)*gold
        i = np.clip((ring-L)/np.maximum(ring-BASE,9),0,1); out = np.maximum(out,i if r<6 else i*np.clip((i-.3)/.2,0,1))
    # A narrow lock of hair or a lace is dark too, but it has a colour of its own.
    low = cv2.erode(L,disc(2)); lock = np.clip((-6.5-A[...,2])/3,0,1)*np.clip((low-15)/3,0,1); return out*(1-G(lock,1))

def even(A, r, eps):
    """Smooths noise away and leaves edges (a guided filter that is its own guide)."""
    b = lambda a: cv2.blur(a,(2*r+1,2*r+1)); m = b(A); v = b(A*A)-m*m; k = (v/(v+eps)).max(-1,keepdims=True); return cv2.merge([b(k[...,0])*A[...,c]+b((1-k[...,0])*m[...,c]) for c in range(3)])

def smooth(im, still=False):
    q = cv2.resize(im,None,fx=K,fy=K,interpolation=cv2.INTER_CUBIC); A = lab(q); s = cv2.bilateralFilter(A,9,11,4); e = even(even(s,5,4.),*((14,3.) if still else (6,2.))); z = np.zeros(A.shape[:2],bool)
    # Eyes keep their small shapes.
    if not still: z = cv2.dilate(irises(A).astype(np.uint8),disc(7))>0; e = np.where(z[...,None],cv2.bilateralFilter(A,5,6,2),e)
    return A,e,z

def slope(A): return sum(cv2.Sobel(A[...,c],cv2.CV_32F,1,0)**2+cv2.Sobel(A[...,c],cv2.CV_32F,0,1)**2 for c in range(3))**.5

def flat(A, ink):
    """Places with a colour of their own: even ones, and the middle of small shapes."""
    g = slope(A); return ((g<6)&(cv2.dilate((ink>.3).astype(np.uint8),disc(1))==0))|((g<22)&(g<.45*cv2.dilate(g,disc(3)))&(ink<.1))

def spill(M, land):
    """Every colour flows from where it is certain up to the ridge between it and the next one: the middle of a line, or the steepest place of an edge without a line."""
    open_ = cv2.dilate((M<0).astype(np.uint8),disc(1))>0; W = segmentation.watershed(land,np.where(open_,M+1,0),mask=open_); return np.where(M<0,W-1,M).astype(np.int32)

def _bins(j):
    im = draw(j); A,s,_ = smooth(im); q = s[flat(s,inkness(A))]; b = np.round(q).astype(np.int32)+[0,50,50]; return np.bincount(b[:,0]*10000+b[:,1]*100+b[:,2],minlength=1020000)

def colours(n, step=3.4, most=140):
    """The colours of the clip: the most used one first, then the next that is far enough from all taken so far; then each moves to the middle of what it stands for."""
    with get_context('spawn').Pool(4) as p: c = sum(p.map(_bins,range(0,n,max(n//22,1))))
    k = np.where(c>12)[0]; q = np.stack([k//10000,k//100%100-50,k%100-50],1)*1.; m = c[k].astype(float); w = np.array([(m*np.exp(-((q-a)**2).sum(1)/5)).sum() for a in q]); out = []
    while w.max()>120 and len(out)<most: i = w.argmax(); out.append(q[i]); w[((q-q[i])**2).sum(1)<step**2] = 0
    C = np.array(out)
    for _ in range(6):
        d = ((q[:,None]-C[None])**2).sum(-1); i = d.argmin(1); v = m*np.exp(-d[np.arange(len(q)),i]/18)
        C = np.stack([np.bincount(i,v*q[:,a],len(C))/np.maximum(np.bincount(i,v,len(C)),1e-6) for a in range(3)],1)
    w = lab(np.median(draw(0)[:40].reshape(-1,3),0)[None,None])[0,0]; i = ((C-w)**2).sum(1).argmin(); C[i] = w; np.save(P('colours.npy'),C.astype(np.float32)); np.save(P('wall.npy'),i); return len(C)

@lru_cache(2)
def _table(raw):
    C = np.frombuffer(raw,np.float32).reshape(-1,3); g = np.stack(np.meshgrid(np.arange(0,102,1.5),np.arange(-40,42,1.5),np.arange(-40,62,1.5),indexing='ij'),-1).astype(np.float32); return np.stack([((g-c)**2).sum(-1) for c in C]).argmin(0).astype(np.uint8)

class Memory:
    """What the last drawing looked like. A shade read afresh in every drawing falls a little differently each time and flickers; so it is carried along with the motion, and changes only where the clip does."""
    def __init__(self, im): h,w = im.shape[:2]; self.im = im; self.own = np.full((h*K,w*K),-1,np.int16); self.look = np.zeros((h*K,w*K,3),np.float32); self.ink = np.zeros((h*K,w*K),np.float32)
    def copy(self, im): m = Memory.__new__(Memory); m.im = im; m.own,m.look,m.ink = self.own.copy(),self.look.copy(),self.ink.copy(); return m
    def put(self, at, on, own, look, ink): self.own[at] = np.where(on,own,self.own[at]); self.look[at] = np.where(on[...,None],look,self.look[at]); self.ink[at] = np.where(on,ink,self.ink[at])

def recall(im, box, last, still):
    """The last drawing moved to where things are now, and the empty set wherever it shows. own is -1 where the clip has changed."""
    y0,x0,y1,x1 = box; at = np.s_[y0*K:y1*K,x0*K:x1*K]; own = np.full((( y1-y0)*K,(x1-x0)*K),-1,np.int16); look = np.zeros((*own.shape,3),np.float32); ink = np.full(own.shape,-1.,np.float32); big = lambda a: cv2.resize(a.astype(np.float32),own.shape[::-1],interpolation=cv2.INTER_LINEAR)
    apart = lambda a,b: cv2.blur(np.abs(a.astype(np.float32)-b).max(-1),(3,3)); y,x = np.mgrid[y0:y1,x0:x1].astype(np.float32); Y,X = np.mgrid[y0*K:y1*K,x0*K:x1*K].astype(np.float32); now = im[y0:y1,x0:x1]
    if last is not None:
        gray = lambda a: cv2.GaussianBlur(cv2.cvtColor(a,cv2.COLOR_BGR2GRAY),(0,0),.8); f = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(gray(im),gray(last.im),None)[y0:y1,x0:x1]; f[np.abs(f).max(-1)<.35] = 0
        same = big(apart(now,cv2.remap(last.im,x+f[...,0],y+f[...,1],cv2.INTER_LINEAR)))<7; F = [big(f[...,c])*K for c in (0,1)]; go = lambda a,how: cv2.remap(a,X+F[0],Y+F[1],how)
        own = np.where(same,go(last.own,cv2.INTER_NEAREST),-1); look = go(last.look,cv2.INTER_NEAREST); ink = np.where(same&(F[0]==0)&(F[1]==0),last.ink[at],-1.)
    set_ = big(apart(now,still.im[y0:y1,x0:x1]))<5; return np.where(set_,still.own[at],own).astype(np.int32),np.where(set_[...,None],still.look[at],look),np.where(set_,still.ink[at],ink).astype(np.float32)

def label(A, s, ink, C, eye, past=None):
    wall = int(np.load(P('wall.npy'))); T = _table(C.astype(np.float32).tobytes()); q = [np.clip(np.round((s[...,c]-o)/1.5).astype(np.int32),0,T.shape[c]-1) for c,o in ((0,0),(1,-40),(2,-40))]
    new = T[q[0],q[1],q[2]].astype(np.int32); M = np.where(flat(s,ink),new,-1)
    if past is not None:
        own,look,_ = past; off = np.sqrt(((s-look)**2).sum(-1)); M = np.where((own>=0)&(off<np.sqrt(((s-C[new])**2).sum(-1))+5)&(ink<.5),own,M)
        # A small patch that was not there before has to stand out in the clip, or it would blink for one drawing.
        _,l,st,_ = cv2.connectedComponentsWithStats(((own>=0)&(M>=0)&(M!=own)).astype(np.uint8),connectivity=4); size = st[:,4]; weak = np.bincount(l.ravel(),off.ravel())/size*np.sqrt(size)<np.where(size<2500,260,0); weak[0] = False; M = np.where(weak[l],own,M)
    land = G(slope(A),.7)+ink*400; l = measure.label(M,background=-1,connectivity=1); M[np.bincount(l.ravel())[l]<np.where(eye,4,10)] = -1; M = spill(M,land)
    # The wall is one colour, however unevenly the film was compressed.
    near = (((s-C[wall])**2).sum(-1)<30)&(ink<.3); n,l,_,_ = cv2.connectedComponentsWithStats(near.astype(np.uint8)); edge = np.unique(np.r_[l[0],l[-1],l[:,0],l[:,-1]]); M[np.isin(l,edge[edge>0])] = wall
    M = np.where(eye,M,cv2.medianBlur(M.astype(np.uint8),5)).astype(np.int32)
    # Crumbs join their surroundings: any tiny one, and a larger one when its colour hardly differs from what is around.
    ids = measure.label(M,background=-1,connectivity=1); size = np.bincount(ids.ravel()); small = size<1600; near = spill(np.where(small[ids],-1,M),land); b = small[ids]
    gap = np.bincount(ids[b],np.sqrt(((C[near[b]]-C[M[b]])**2).sum(1)),len(size))/np.maximum(size,1); e = np.bincount(ids.ravel(),eye.ravel())>size*.5
    tiny = size<np.where(e,14,60); alike = small&~tiny&(size*np.maximum(gap-3,0)**2<np.where(e,900,9000)); return spill(np.where(tiny[ids],-1,np.where(alike[ids],near,M)),land)

def hollow(see, ids, ink, mean, size, wall, eye):
    """A field closed by lines is either wall or something worn, never both. The wall between locks of hair and along dark lines comes out a shade off, and a shadow on cream cloth has the colour of the wall: the whole field tells which is which."""
    n = len(size); d = mean-wall; light = mean[:,0]>55; pale = (d[:,0]>-16)&(np.abs(d[:,1])<3.5)&(np.abs(d[:,2])<6)&(np.bincount(ids.ravel(),eye.ravel(),n)<.2*size)
    q = ((ink<.35)&light[ids]).astype(np.uint8); m,f = cv2.connectedComponents(q,connectivity=4); area = np.bincount(f.ravel(),minlength=m).astype(float); area[0] = 1e9
    tone = [np.bincount(f.ravel(),mean[:,c][ids].ravel(),m)/area for c in range(3)]; off = np.sqrt(sum((t-w)**2 for t,w in zip(tone,wall))); part = np.bincount(f.ravel(),see[ids].ravel(),m)/area
    bare = np.bincount(f.ravel(),(pale|see)[ids].ravel(),m)/area
    own = np.unique(np.stack([ids[f>0],f[f>0]]),axis=1,return_counts=True); order = np.argsort(own[1]); home = np.zeros(n,int); home[own[0][0][order]] = own[0][1][order]
    is_wall = np.where(area<14000,(bare>.85)&((off<4.5)|((part>.25)&(off<7))),part>.5); is_wall[0] = False; g = is_wall[home]
    u,v = np.concatenate([np.stack([p[p!=q],q[p!=q]]) for x,y in ((ids[:,:-1],ids[:,1:]),(ids[:-1],ids[1:])) for p,q in ((x,y),(y,x))],1); edge = np.maximum(np.bincount(u,minlength=n),1); share = lambda k: np.bincount(u,k[v],n)/edge
    worn = share(light&~pale&~see); dark = share(~light)
    out = np.where((home>0)&(size<40000),(see&g)|(pale&g&(size<8000)&(worn<.3)),see&((home>0)|(size>300))); out &= (size>40000)|(share(out)>.05)|(dark>.1)
    grey = (d[:,0]>-32)&(np.abs(d[:,1])<3.5)&(d[:,2]>-10)&(d[:,2]<6)&(2*size/edge<9)&(dark>.1)&(np.bincount(ids.ravel(),eye.ravel(),n)<.2*size)
    hair = (mean[:,0]<52)&(mean[:,2]<-3); lock = (d[:,0]>-38)&(np.abs(d[:,1])<3.8)&(d[:,2]>-11)&(d[:,2]<4)&(size<6000)&(np.bincount(ids.ravel(),eye.ravel(),n)<.2*size)
    out |= (see&(share(hair)>.25)&(worn<.2))|((mean[:,0]>62)&(np.abs(d[:,1])<3.5)&(np.abs(d[:,2])<8)&(size<2500)&(share((mean[:,0]<52)&(mean[:,2]>-3))>.55))
    # Wall and cloth never meet without a line between them, and nothing lighter or warmer than the wall is wall.
    a,b = np.concatenate([np.stack([p[k],q[k]]) for x,y,i in ((ids[:,:-1],ids[:,1:],np.maximum(ink[:,:-1],ink[:,1:])),(ids[:-1],ids[1:],np.maximum(ink[:-1],ink[1:]))) for k in [(x!=y)&(i<.35)] for p,q in ((x,y),(y,x))],1)
    bald = np.bincount(a,(light&~pale&~see)[b],n)/edge; far = np.sqrt((d**2).sum(1)); cloth = (size<40000)&(((bald>.06)&(mean[:,0]>90)&(far>2.5))|((d[:,0]>2.3)&(share(hair)<.25))|((d[:,1]>1.7)&(share(hair)<.1))); out = (out|(see&(bald<.04)&(size>1500)&(far<2)))&~cloth
    # A shaded cuff is as grey as a gap in the hair, but no hair touches it; a small light island between wall and hair is wall.
    lock &= (share(hair)>.1)|(d[:,0]>-3); isle = (size<np.where(2*size/edge<9,4000,1500))&(mean[:,0]>58)&(np.abs(d[:,1])<2)&(mean[:,2]>-4)&(mean[:,2]<7.5)&(np.bincount(ids.ravel(),eye.ravel(),n)<.2*size)
    for _ in range(4): own = share(out); out |= ~cloth&((grey&(own>.2)&(share(light&~out&~grey)<.05))|(lock&(own>.12)&(share(hair|lock|out)>.75)))
    for _ in range(6): own = share(out); out |= isle&(own>.05)&(own+share(~light&~out)>.6)
    return out

def trace(im, C, zone=None, clear=False, last=None, still=None, keep=None, key=None):  # without a zone: the still set; clear: the wall stays see-through; key: tells from the colours of shapes which are a screen to see through; last, still, keep: the Memory of the last drawing, of the empty set, and the one to fill
    y0,x0,y1,x1 = 0,0,*im.shape[:2]
    if zone is not None: ys,xs = np.where(zone); y0,x0,y1,x1 = max(ys.min()-20,0),max(xs.min()-20,0),min(ys.max()+21,y1),min(xs.max()+21,x1); zone = cv2.resize(zone[y0:y1,x0:x1].astype(np.uint8),None,fx=K,fy=K,interpolation=cv2.INTER_NEAREST)
    wall = int(np.load(P('wall.npy'))); A,s,eye = smooth(im[y0:y1,x0:x1],zone is None); ink = inkness(A); past = None if still is None else recall(im,(y0,x0,y1,x1),last,still); M = label(A,s,ink,C,eye,past); fills = []; H,Wd = M.shape
    put = lambda cs: [(c+.5)/K-.5+[x0,y0] for c in cs]; Z = None if zone is None else (G(zone,1.5)-.5)*2
    part = 0
    if clear:  # Two pieces of wall that touch only under a line are two shapes: one of them can be a white cuff.
        pale = ((C-C[wall])**2).sum(1)<36; n,l,st,_ = cv2.connectedComponentsWithStats((pale[M]&(ink<.35)).astype(np.uint8),connectivity=4); big = st[:,4]>300; big[0] = False; part = np.where(pale[M],spill(np.where(big[l],l,-1),ink*400),0)
    ids = measure.label(M+part*(len(C)+1),background=-1,connectivity=1); box = ni.find_objects(ids); size = np.bincount(ids.ravel()); order = np.argsort(-size[1:])+1; rank = np.zeros(len(size),int); rank[order] = np.arange(1,len(size)); own = np.zeros(len(size),int); own[ids.ravel()] = M.ravel()
    # What a shape would look like without the line on it: only this counts for its colour.
    v = np.minimum(ink,.6)[...,None]; bare = (A-v*np.array([BASE,0,0],np.float32))/(1-v); w = ((1-ink)**8*np.where(flat(s,ink),1,.05)+1e-6).ravel(); mean = np.stack([np.bincount(ids.ravel(),w*bare[...,c].ravel()) for c in range(3)],1)/np.maximum(np.bincount(ids.ravel(),w),1e-9)[:,None]
    kept = {}; look = np.zeros((len(size),3),np.float32)
    if past is not None:
        a,b = ids[::2,::2].ravel(),past[1][::2,::2].reshape(-1,3); on = past[0][::2,::2].ravel()>=0; code = np.round((b+[0,60,60])*20).astype(np.int64); code = code[:,0]*2**24+code[:,1]*2**12+code[:,2]; u,i,c = np.unique(np.stack([a[on],code[on]]),axis=1,return_index=True,return_counts=True); b = b[on]; full = np.bincount(a,minlength=len(size))
        for t in np.argsort(c): kept[u[0,t]] = (c[t]/full[u[0,t]],b[i[t]])
    see = clear&((((mean-C[wall])**2).sum(1)<5)|(own==wall)); see = hollow(see,ids,ink,mean,size,C[wall],eye) if clear else see; see = see|key(mean) if key else see; rank[see] = 0
    for k in order:
        if see[k]: look[k] = C[wall]; continue
        # A shape has the colour it has in the film; when a colour of the clip is close, that one, so it does not flicker from drawing to drawing.
        col = C[own[k]] if ((mean[k]-C[own[k]])**2).sum()<9 else mean[k]; was = kept.get(k,(0,0)); gap = np.sqrt(((mean[k]-was[1])**2).sum()); col = col if was[0]<.35 or gap>14 else was[1]+(mean[k]-was[1])*max(gap-4.5,0)/gap*.35 if gap>4.5 else was[1]; look[k] = col; a,b = (max(q.start-10,0) for q in box[k-1]); c,d = box[k-1][0].stop+11,box[k-1][1].stop+11; near = ids[a:c,b:d]; m = near==k
        # It also reaches a little under every shape laid on top of it, so no gap can open between them.
        f = G(m|((rank[near]>rank[k])&(cv2.dilate(m.astype(np.uint8),disc(4))>0)),1.3)-.42
        if Z is not None: f = np.minimum(f,Z[a:c,b:d])
        cs = [q+[b,a] for q in curves(f,0,area=10 if eye[a:c,b:d][m].any() else 24,sig=1.2 if size[k]<300 else 2.0,eps=.45)]
        if cs:
            col = (cv2.cvtColor(col[None,None].astype(np.float32),cv2.COLOR_LAB2BGR)[0,0]*255).round().clip(0,255).astype(int).tolist()
            if fills and fills[-1][0]==col: fills[-1][1].extend(put(cs))
            else: fills.append((col,put(cs)))
    # Lines are laid in thin see-through steps, so a line that gets lighter stays one line instead of breaking into dashes.
    I = G(ink,.7); I = I if past is None else np.where(past[2]>=0,past[2]+np.sign(I-past[2])*np.maximum(np.abs(I-past[2])-.15,0),I).astype(np.float32)
    if keep is not None: keep.put(np.s_[y0*K:y1*K,x0*K:x1*K],np.ones(M.shape,bool) if zone is None else zone>0,M,look[ids],I)
    I = I if Z is None else np.minimum(I,Z+.5); warm = G(np.where((A[...,1]>3)&(A[...,0]>55),1.,0.),11); done = 0
    for lv in STEPS:
        a = (lv+.06-done)/(1-done); done = lv+.06
        for col,f in (((20,14,13),np.minimum(I,lv+.5-warm)),((30,38,58),np.minimum(I,lv+warm-.5))):
            cs = curves(f,lv,sig=1.0,area=14,eps=.4)
            if cs: fills.append(([*col,round(a,3)],put(cs)))
    return fills

def open_eyes(im):
    """Finds the open eyes of a drawing: small clear blue shapes with skin and eye white around them. Gives the outline of each eye: iris and white."""
    A = lab(cv2.resize(im,None,fx=K,fy=K,interpolation=cv2.INTER_CUBIC)); L,a,b = cv2.split(A); blue = cv2.morphologyEx(((b<-9)&(L>47)&(L<88)).astype(np.uint8),cv2.MORPH_OPEN,disc(1)); n,l,st,_ = cv2.connectedComponentsWithStats(cv2.morphologyEx(blue,cv2.MORPH_CLOSE,disc(4)))
    skin = (L>66)&(a>4)&(b>8); white = (L>80)&(np.abs(b)<9)&(np.abs(a)<6); out = np.zeros(L.shape,np.uint8); r = 26
    for i in range(1,n):
        x,y,w,h,z = st[i]
        if not (60<z<1500 and w<64 and h<48): continue
        at = np.s_[max(y-r,0):y+h+r,max(x-r,0):x+w+r]; q = (l[at]==i).astype(np.uint8); ring = (cv2.dilate(q,disc(14))>0)&(q==0)
        if skin[at][ring].mean()<.12 or white[at][ring].mean()<.02: continue
        e = q|(white[at]&(cv2.dilate(q,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(45,17)))>0)).astype(np.uint8); e = cv2.morphologyEx(e,cv2.MORPH_CLOSE,disc(4)); _,c = cv2.connectedComponents(e); e = np.isin(c,np.unique(c[q>0]))&(c>0); out[at] |= cv2.dilate(e.astype(np.uint8),disc(5))
    return out

def eyes(im, k=4):
    """Eyes are read once more, much closer and in their own colours, and laid on top."""
    out = []; E = open_eyes(im); n,l,st,_ = cv2.connectedComponentsWithStats(E)
    for i in range(1,n):
        x,y,w,h,_ = st[i]; X,Y,x1,y1 = x//K-3,y//K-3,(x+w)//K+4,(y+h)//K+4; q = cv2.bilateralFilter(lab(cv2.resize(im[Y:y1,X:x1],None,fx=k,fy=k,interpolation=cv2.INTER_CUBIC)),7,7,3); z = cv2.resize((l[Y*K:y1*K,X*K:x1*K]==i).astype(np.float32),q.shape[1::-1],interpolation=cv2.INTER_LINEAR); on = z>.4; z = (G(z,2)-.5)*2
        cv2.setRNGSeed(1); _,_,Q = cv2.kmeans(q[on].astype(np.float32),12,None,(3,30,.2),3,cv2.KMEANS_PP_CENTERS); T = ((q[...,None,:]-Q)**2).sum(-1).argmin(-1); order = np.argsort(-np.bincount(T[on],minlength=len(Q))); rank = np.argsort(order)[T]
        for r in range(len(Q)):
            m = rank==r; f = np.minimum(G(m|((rank>r)&(cv2.dilate(m.astype(np.uint8),disc(3))>0)),1.4)-.46,z); cs = curves(f,0,area=40,sig=1.0,eps=.5)
            if cs: out.append(((cv2.cvtColor(Q[order[r]][None,None].astype(np.float32),cv2.COLOR_LAB2BGR)[0,0]*255).round().clip(0,255).astype(int).tolist(),[(p+.5)/k-.5+[X,Y] for p in cs]))
    return out

def raster(layers, im, k=2):
    h,w = im.shape[:2]; o = cv2.resize(im,(w*k,h*k),interpolation=cv2.INTER_CUBIC)
    for col,cs in layers:
        q = [np.round((c+.5)*k*16-8).astype(np.int32) for c in cs]; p = np.vstack(q)//16; lo = np.maximum(p.min(0)-2,0); hi = np.minimum(p.max(0)+3,[w*k,h*k]); m = np.zeros((hi-lo)[::-1] if len(col)>3 else 1,np.uint8)
        if len(col)==3: cv2.fillPoly(o,q,[int(v) for v in col],cv2.LINE_AA,4); continue
        cv2.fillPoly(m,[c-lo*16 for c in q],255,cv2.LINE_AA,4); s = o[lo[1]:hi[1],lo[0]:hi[0]]; a = cv2.merge([m]*3).astype(np.float32)*(col[3]/255); s[:] = (s*(1-a)+np.array(col[:3],np.float32)*a+.5).astype(np.uint8)
    return cv2.resize(o,(w,h),interpolation=cv2.INTER_AREA)

def plate(n):
    """The empty set: every pixel from the drawings whose surroundings look most like set and least like the figure. What the figure always covers stays a guess; it is never seen."""
    D = np.stack([draw(j) for j in range(0,n,3)]); wall = np.median(D[:,:40].reshape(-1,3),0); score = []
    for d in D: A = lab(d); ok = (np.abs(d-wall).max(-1)<9)|((A[...,2]<-13)&(A[...,0]>30)); score.append(cv2.blur(ok.astype(np.float32),(31,31)))
    V = np.stack(score); V = V>=V.max(0)-.02; V &= np.cumsum(V,0)<=9; got = V.sum(0); im = np.zeros(D.shape[1:],np.uint8)
    for y in range(len(im)): v = np.where(V[:,y,:,None],D[:,y].astype(np.int32),9999); v.sort(0); im[y] = v[(got[y]-1)//2,np.arange(im.shape[1])]
    cv2.imwrite(P('plate.png'),im); keep = Memory(im); layers = trace(im,np.load(P('colours.npy')),keep=keep); pickle.dump(vars(keep),open(P('plate_memory.pkl'),'wb')); pickle.dump(layers,open(P('plate.pkl'),'wb')); cv2.imwrite(P('plate_code.png'),raster(layers,im*0+im[5,5])); return sum(len(c) for _,s in layers for c in s)

def read(run):
    """Reads drawings one after another, each with the memory of the one before. The first of a run is only a start for the second when it belongs to the run before."""
    cv2.setNumThreads(1); base = cv2.imread(P('plate.png')); still = Memory(base); vars(still).update(pickle.load(open(P('plate_memory.pkl'),'rb'))); C = np.load(P('colours.npy')); last = None; os.makedirs(P('curves'),exist_ok=True); out = 0
    for j,save in run:
        im = draw(j); d = G(np.abs(im.astype(np.float32)-base).max(-1),1.2)
        z = cv2.dilate(cv2.morphologyEx((d>9).astype(np.uint8),cv2.MORPH_OPEN,disc(1)),disc(5)); z = ni.binary_fill_holes(cv2.morphologyEx(z,cv2.MORPH_CLOSE,disc(6))); n,l,st,_ = cv2.connectedComponentsWithStats(z.astype(np.uint8)); z = np.r_[False,st[1:,4]>260][l]
        keep = still.copy(im); layers = trace(im,C,z,last=last,still=still,keep=keep); last = keep
        if save: layers += eyes(im); pickle.dump(layers,open(P('curves',f'{j:03d}.pkl'),'wb')); out += sum(len(c) for _,s in layers for c in s)
    return out

def smooth_shades(j):
    """Puts soft gradients into a drawing that has been read (j = -1: the empty set)."""
    cv2.setNumThreads(1); f = 'plate.pkl' if j<0 else os.path.join('curves',f'{j:03d}.pkl'); im = cv2.imread(P('plate.png')) if j<0 else draw(j); os.makedirs(P('soft'),exist_ok=True); layers = pickle.load(open(P(f),'rb')); ink = G(inkness(lab(cv2.resize(im,None,fx=K,fy=K,interpolation=cv2.INTER_CUBIC))),.7)
    zone = None if j<0 else cover(parts(layers)[0],im.shape)>=0; out = soften(layers,im,ink,zone); pickle.dump(out,open(P('soft','plate.pkl' if j<0 else f'{j:03d}.pkl'),'wb')); return sum(isinstance(l[0],dict) for l in out),sum(len(c) for l in out for c in l[1])

def runs(n, parts=4):
    """Splits the clip for parallel reading at the places where the picture changes most: there a new start does not show."""
    H = json.load(open(P('holds.json'))); d = [H['change'][i] for i in H['start']]; cut = [0]
    for k in range(1,parts): m = round(k*n/parts); r = max(n//(parts*4),1); cut.append(max(range(max(m-r,cut[-1]+1),min(m+r+1,n)),key=lambda j:d[j]))
    return [[(j,j>=a) for j in range(max(a-1,0),b)] for a,b in zip(cut,cut[1:]+[n])]

def pack(n):
    """drawings.bin: points in 1/8 pixel, 16 bits each; sheets.bin: colours of the gradients; drawings.json: colours and sizes. Drawing 0 is the empty set."""
    data = []; meta = []; at = 0; tone = bytearray()
    for f in [os.path.join('soft','plate.pkl')]+[os.path.join('soft',f'{j:03d}.pkl') for j in range(n)]:
        layers = []
        for col,cs in pickle.load(open(P(f),'rb')):
            q = [np.round(c*8).astype(np.int32) for c in cs]
            if isinstance(col,dict): t = col['rgb']; layers.append([[*col['at'],t.shape[1],t.shape[0],len(tone)],[len(c) for c in q]]); tone += t.tobytes(); data += q; continue
            layers.append(['#%02x%02x%02x'%tuple(int(v) for v in col[2::-1]) if len(col)==3 else 'rgba(%d,%d,%d,%g)'%(*col[2::-1],col[3]),[len(c) for c in q]]); data += [c for c in q]
        size = sum(sum(l[1]) for l in layers); meta.append(dict(at=at,layers=layers)); at += size
    np.vstack(data).astype('<i2').tofile(P('drawings.bin')); open(P('sheets.bin'),'wb').write(tone); H = json.load(open(P('holds.json'))); json.dump(dict(size=draw(0).shape[1::-1],frames=H['frames'],start=H['start'],drawings=meta),open(P('drawings.json'),'w'),separators=(',',':')); return at

if __name__=='__main__':
    step = sys.argv[3] if len(sys.argv)>3 else 'all'; run = lambda s: step in ('all',s)
    if run('split'): print(len(split(sys.argv[1])),'drawings')
    n = len(json.load(open(P('holds.json')))['start'])
    if run('colours'): print(colours(n),'colours')
    if run('plate'): print('empty set,',plate(n),'points')
    if run('read'):
        with get_context('spawn').Pool(4) as p: print(sum(p.map(read,runs(n),chunksize=1)),'points')
    if run('soft'):
        with get_context('spawn').Pool(4) as p: q = p.map(smooth_shades,range(-1,n),chunksize=1); print(sum(a for a,_ in q),'gradients,',sum(b for _,b in q),'points')
    if run('pack'): print(pack(n),'points')
