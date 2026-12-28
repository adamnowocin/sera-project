"""The way from one drawing of the head to the next without a jump: halfway, where one drawing takes over from the other, their lines lie on each other.
Every way is bent anew until they do, and her pony tail becomes a part of its own behind the head. Where it passes behind her neck the film shows only
bits of it, so there one whole pony tail, drawn by hand, slides along under all the drawings.
settle.py HEAD.js OUT.js WORK [ways|parts|tails|pack ...]    head.js of jaw.py in and out; WORK keeps what is done, under four minutes on four cores"""
import base64, gzip, json, os, sys
from concurrent.futures import ProcessPoolExecutor
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ.setdefault(k,'1')       # before numpy: many small sums, and one thread for each process
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE,f'{HERE}/../film']; sys.dont_write_bytecode = True
import scipy.sparse as sp, scipy.sparse.linalg as sl
from scipy.interpolate import splev, splprep
from scipy.spatial import cKDTree
from shapely.geometry import Polygon, box
from shapely.affinity import scale, translate
import head, jaw, steps

SIZE,N,LOOSE,UNIT = 1440,90,3,10                 # the frame; cells of the grid of a way, and how many of them make one for the pony tail; parts of a pixel in the curves
H = SIZE/N; PAPER = (220,230,234); LINE,LIGHT,DARK = '#121319','#3c4050','#222838'
FACE = dict(reach=(12,9,7,5,4,3,3,3),stiff=(5,3,2,1.2,.8,.5,.35,.3),hold=.02)
FAR = dict(reach=(40,32,25,19,14,10,7,5,4,3,3),stiff=(40,25,15,9,5,3,1.8,1,.6,.4,.3),hold=.006)
TAIL = dict(reach=(44,34,26,20,14,10,7,5,4,3),stiff=(60,30,15,8,4,2.5,1.5,1,.7,.5),hold=.004)
# How far to the right the whole pony tail lies on the drawings on which it passes behind her neck, and where it would lie on the ones next to them.
SPOT = {458:54,459:85,460:115,461:146,462:176,463:207,464:237,465:267, 430:60,429:104,428:148,427:192,426:234,425:272, 650:86,649:131,648:180,647:232,646:276, 618:30,619:88,620:140,621:178,622:212, 70:280}
NEXT = {457:24,466:297,424:308,431:18,645:318,651:42,617:-28,623:258,71:318}; LIFT = -15
UP = (425,426,427,428,429,430); CLEAR = (458,459,464,465,425,430,646,650,618,619,622,70)     # looking up her nape shows under her ears; on CLEAR the cut of head.py already knows the pony tail from the locks
# A front lock is known where no pony tail is behind it, and carried from there: left or right lock, along these drawings.
ROWS = [(1,(465,464,463,462,461,460)),(0,(458,459,460,461,462,463)),(1,(424,425,426,427,428,429)),(0,(431,430,429,428,427,426)),(1,(646,647,648,649)),(0,(650,649,648,647)),(1,(622,621,620)),(0,(618,619,620,621))]

grow = lambda m,r: cv2.dilate(m.astype(np.uint8),cv2.getStructuringElement(2,(2*r+1,2*r+1)))>0
name = lambda c: c if isinstance(c,str) else c[4]

# ---- reading

def setup(src, work):
    global DATA,D,EDGES,LINK,WORK,GRID
    cv2.setNumThreads(1); DATA,GRID = jaw.load(src); D = DATA['drawings']; EDGES = DATA['edges']; WORK = work; LINK = {}
    for i,(a,b,*_) in enumerate(EDGES): LINK[a,b] = (i,0); LINK[b,a] = (i,1)

def area(paths, n, z=1): jaw.S = z; return jaw.raster([paths] if isinstance(paths,str) else paths,0,0,SIZE*z,SIZE*z,D[str(n)]['top'])
def cut(n, part): p = D[str(n)]['cut'].get(part); return area(p,n)>0 if p else np.zeros((SIZE,SIZE),bool)

def picture(n):
    """A drawing without eyes on paper."""
    f = f'{WORK}/{n}.npy'
    if not os.path.exists(f):
        d = D[str(n)]; t = np.array([(0,0,0)]+[head.keys.bgr(name(c)) for c,_ in d['shapes']],np.uint8); p = t[area([p for _,p in d['shapes']],n,2)]; p[area(d['rim'],n,2)==0] = PAPER; np.save(f,cv2.resize(p,(SIZE,SIZE),interpolation=cv2.INTER_AREA))
    return np.load(f)

def shifts(o):
    v = []; i = o
    for _ in range(2*(N+1)**2):
        r = s = 0
        while True:
            b = GRID[i]; i += 1; r |= (b&127)<<s; s += 7
            if b<128: break
        v.append((r>>1)^-(r&1))
    return pin(np.cumsum(np.array(v,float).reshape(N+1,N+1,2),1)/4)

def pin(f): f[:,[0,-1],0] = 0; f[[0,-1],:,1] = 0; return f.astype(np.float32)

# ---- the lines of a drawing as points: where, which way they face and the colours on both sides

def outline(rings, p, step=4.):
    P,V = [],[]
    for v in rings:
        v = np.asarray(v,float)
        if len(v)<3: continue
        c = np.vstack([v,v[:1]]); l = np.r_[0,np.cumsum(np.hypot(*np.diff(c,axis=0).T))]; k = int(l[-1]//step)
        if k<2: continue
        s = (np.arange(k)+.5)*l[-1]/k; q,a,b = (np.column_stack([np.interp((s+e)%l[-1],l,c[:,j]) for j in (0,1)]) for e in (0,1.5,-1.5)); t = a-b; h = np.hypot(*t.T); ok = h>1.2; P.append(q[ok]); V.append(np.column_stack([-t[ok,1],t[ok,0]])/h[ok,None])
    P,V = np.vstack(P),np.vstack(V); look = lambda e: p[tuple(np.int64(P+V*e).clip(0,SIZE-1).T[::-1])].astype(float); w = [1,1.3,1.7]; a,b = look(2.),look(-2.)
    flip = a@w+V@[.1,.01]<b@w; V[flip] *= -1; a[flip],b[flip] = b[flip],a[flip].copy(); ok = (np.abs(a-b).max(1)>18)&(P[:,1]<1240)&(P[:,0]>8)&(P[:,0]<SIZE-8); P,V,C = P[ok],V[ok],np.c_[a,b][ok]
    k = np.unique(np.round(np.c_[P/1.5,V*2]).astype(int),axis=0,return_index=True)[1]; return P[k],V[k],C[k]

def points(n, tail):
    """The lines of her pony tail, or of everything else."""
    d = D[str(n)]; own = cut(n,'tail')&~cut(n,'neck')&~cut(n,'head')
    if tail and n in SPOT:
        g = [translate(q,SPOT[n]*UNIT,LIFT*UNIT) for q in edges()]; return outline([np.array(r.coords)[:-1]/UNIT for q in g for r in (q.exterior,*q.interiors)],draw(whole(),SPOT[n],LIFT)[0])
    P,V,C = outline([np.asarray(v,float)/UNIT+(0,d['top']) for p in [*(p for _,p in d['shapes']),d['rim']] for v in head.curves(p)],picture(n)); ok = own[tuple(P.astype(int).clip(0,SIZE-1).T[::-1])]==tail; return P[ok],V[ok],C[ok]

# ---- bending

def share(P):
    """The part of every point of the grid in each of the places."""
    g = np.clip(P/H,0,N-1e-6); i = g.astype(int); f = g-i; r = np.arange(len(P)); C = i[:,1]*(N+1)+i[:,0]; w = [((1-f[:,0])*(1-f[:,1]),0),(f[:,0]*(1-f[:,1]),1),((1-f[:,0])*f[:,1],N+1),(f[:,0]*f[:,1],N+2)]
    return sp.csr_matrix((np.concatenate([a for a,_ in w]),(np.tile(r,4),np.concatenate([C+k for _,k in w]))),(len(P),(N+1)**2))

def plate():
    """How much a grid is bent, as a square form."""
    I = np.arange((N+1)**2).reshape(N+1,N+1); R = []; rows = lambda w,*q: sp.csr_matrix((np.repeat(w,q[0].size),(np.tile(np.arange(q[0].size),len(q)),np.concatenate([v.ravel() for v in q]))),(q[0].size,(N+1)**2))
    L = sp.vstack([rows([1,-2,1],I[:,:-2],I[:,1:-1],I[:,2:]),rows([1,-2,1],I[:-2],I[1:-1],I[2:]),1.41*rows([1,-1,-1,1],I[:-1,:-1],I[:-1,1:],I[1:,:-1],I[1:,1:])]).tocsr(); return (L.T@L).tocsc()

BENT = plate(); ONE = sp.identity((N+1)**2,format='csc')

def fit(A, B, F, G, reach, stiff, hold, past=(None,None)):
    """Both shifts led on until the lines of the two drawings lie on each other halfway. past: lines that already have their place there."""
    n = (N+1)**2; F0,G0 = (v.reshape(-1,2).astype(float) for v in (F,G)); F,G = F0.copy(),G0.copy(); MA,MB = share(A[0]),share(B[0])
    def pull(X, V, C, M, Y, U, E, more, D_, R, k):
        far = np.zeros(len(Y))
        if more: Y,U,E,far = np.vstack([Y,more[0]]),np.vstack([U,more[1]]),np.vstack([E,more[2]]),np.r_[far,np.full(len(more[0]),4.)]
        dd,j = cKDTree(Y).query(X,k=12,distance_upper_bound=R*1.5); ok = np.isfinite(dd); j = np.where(ok,j,0); d = Y[j]-X[:,None]; v = V[:,None]
        turn = (U[j]*v).sum(-1); e = (d*v).sum(-1); side = np.abs(d[...,1]*v[...,0]-d[...,0]*v[...,1]); tint = np.abs(E[j]-C[:,None]).max(-1)
        cost = np.where(ok&(turn>.86)&(np.abs(e)<R)&(tint<60),np.abs(e)+.6*side+20*(1-turn)+tint/30+far[j],1e9); b = cost.argmin(1); r = np.arange(len(X)); good = cost[r,b]<1e8; e = np.where(good,e[r,b],0)
        w = np.where(good,1/(1+(e/(R*.45))**2),0); J = sp.hstack([sp.diags(V[:,0])@M,sp.diags(V[:,1])@M]).tocsr(); S = k*BENT+hold*ONE; O = (J.T@(sp.diags(w)@J)+sp.block_diag([S,S])).tocsr()
        s,_ = sl.cg(O,J.T@(w*e)-np.r_[S@D_[:,0],S@D_[:,1]],rtol=1e-3,maxiter=250,M=sp.diags(1/O.diagonal())); return D_+np.c_[s[:n],s[n:]]
    for R,k in zip(reach,stiff): X,Y = A[0]+MA@F/2,B[0]+MB@G/2; F,G = F0+pull(X,A[1],A[2],MA,Y,B[1],B[2],past[1],F-F0,R,k),G0+pull(Y,B[1],B[2],MB,X,A[1],A[2],past[0],G-G0,R,k)
    return np.array([pin(v.reshape(N+1,N+1,2)) for v in (F,G)])

def way(i):
    a,b,far = EDGES[i][:3]; return fit(points(a,False),points(b,False),*(shifts(o) for o in EDGES[i][3:5]),**(FAR if far>45 else FACE))

def loose(i):
    """The way of her pony tail: from the way of the head, or from where the whole one lies."""
    a,b = EDGES[i][:2]; W = np.load(f'{WORK}/ways.npy',mmap_mode='r')[i]
    if a in SPOT and b in SPOT: return None
    A,B = points(a,True),points(b,True)
    if min(len(A[0]),len(B[0]))<40: return np.array(W)
    if a in SPOT or b in SPOT: s = (SPOT.get(b,NEXT.get(b))-SPOT.get(a,NEXT.get(a))); W = np.array([np.full_like(W[0],(s,0)),np.full_like(W[0],(-s,0))])
    def rest(n, f):               # on some drawings the top of the pony tail belongs to her head
        P,V,C = points(n,False); ok = cut(n,'head')[tuple(P.astype(int).clip(0,SIZE-1).T[::-1])]&(C[:,2:].max(1)<110)&(C.min(1)<70); P,V,C = P[ok],V[ok],C[ok]; return P+share(P)@f.reshape(-1,2)/2,V,C
    M = np.load(f'{WORK}/ways.npy',mmap_mode='r')[i]; return fit(A,B,*W,**TAIL,past=(rest(a,M[0]),rest(b,M[1])))

# ---- the whole pony tail, seen from behind her neck; in pixels, from AT

AT = (200,480)
def line(pts, n=80): t,_ = splprep(np.array(pts,float).T,s=0,k=min(3,len(pts)-1)); return np.column_stack(splev(np.linspace(0,1,n),t))+AT
def stroke(pts, w): p = line(pts); t = np.gradient(p,axis=0); t /= np.hypot(*t.T)[:,None]; k = np.linspace(0,1,len(p)); v = np.column_stack([-t[:,1],t[:,0]])*(w/2*np.minimum(1,np.minimum(k,1-k)/.35)**.7)[:,None]; return Polygon(np.vstack([p+v,(p-v)[::-1]])*UNIT).buffer(0)
def fill(*sides): return Polygon(np.vstack([line(p) for p in sides])*UNIT).buffer(0)
MASS = [(258,-20),(228,120),(207,260),(188,372),(173,460),(166,560),(168,660),(176,800)],[(438,-20),(466,120),(490,250),(510,345),(518,440),(520,530),(514,610),(503,690),(494,800)]
LIT = [(222,800),(204,710),(196,590),(199,490),(214,400),(232,300),(246,200),(262,100),(276,0)],[(452,800),(474,710),(486,600),(492,490),(484,390),(472,290),(456,200),(440,100),(420,0)]
STRANDS = [([(262,-20),(222,60),(200,150),(180,240),(158,330),(128,425),(104,520),(95,600),(93,690),(94,800)],[(131,800),(128,690),(123,610),(126,530),(150,455),(185,372),(208,300),(226,200),(248,110),(276,20)]),
    ([(434,-20),(474,60),(499,130),(518,220),(540,325),(561,415),(574,490),(581,570),(581,650),(574,800)],[(541,800),(546,690),(554,615),(556,545),(537,440),(511,345),(492,270),(474,190),(454,110),(424,20)])]
SHADE = [(60,620),(140,540),(320,600),(540,550),(580,620),(640,630),(640,900),(60,900)]
MARKS = [(228,330),(222,400),(226,470)],[(482,320),(487,390),(478,440)]
LINES = [(288,280),(292,350),(306,430)],[(296,415),(285,530),(292,650)],[(404,300),(402,400),(394,470)],[(408,470),(408,530),(397,640)]

def edges(): return [fill(MASS[0],MASS[1][::-1]),*(fill(*s) for s in STRANDS)]
def whole():
    """The mass, a strand on either side, the lit edges and a few lines."""
    W = 2.7*UNIT; mass,*strands = edges(); inner = mass.buffer(-W); low = Polygon((np.array(SHADE,float)+AT)*UNIT)
    out = [(LINE,mass.buffer(W)),(DARK,inner),*((LIGHT,fill(a,b).intersection(inner)) for a,b in zip(MASS,LIT)),*((DARK,stroke(p,11)) for p in MARKS),*((LINE,stroke(p,4.5)) for p in LINES)]
    for g in strands: out += [(LINE,g.buffer(W)),(LIGHT,g.buffer(-W)),(DARK,g.buffer(-W).intersection(low))]
    return [(c,g.buffer(0)) for c,g in out]

def draw(shapes, dx, dy, z=2):
    p = np.full((SIZE*z,SIZE*z,3),PAPER,np.uint8); m = np.zeros(p.shape[:2],np.uint8)
    for c,g in shapes:
        rings = [np.rint(((np.array(r.coords)[:-1]/UNIT+(dx,dy))*z-.5)*16).astype(np.int32) for q in getattr(g,'geoms',[g]) if q.geom_type=='Polygon' and not q.is_empty for r in (q.exterior,*q.interiors)]
        if rings: cv2.fillPoly(p,rings,tuple(int(v) for v in head.keys.bgr(c)),shift=4); cv2.fillPoly(m,rings,255,shift=4)
    return tuple(cv2.resize(v,(SIZE,SIZE),interpolation=cv2.INTER_AREA) for v in (p,m))

# ---- taking the old pony tail out

def tones(n):
    """What every pixel is made of: 1 line, 2 hair, 3 skin, 4 cloth, 0 nothing."""
    d = D[str(n)]; t = [1]
    for c,_ in d['shapes']: b,g,r = (int(v) for v in head.keys.bgr(name(c))); l = .3*r+.59*g+.11*b; t.append(1 if l<30 and r<60 else 2 if b>r+6 and l<130 else 3 if r-b>45 and r>150 and g<235 and not (r>225 and g>232) else 4)
    m = np.array(t,np.uint8)[area([p for _,p in d['shapes']],n)]; m[area(d['rim'],n)==0] = 0; return m

def ear(n): return int(np.mean([v['cy'] for v in D[str(n)]['eyes']])+70)

def carry(m, a, b):
    """A part of one drawing as it lies on the next."""
    i,k = LINK[a,b]; W = np.load(f'{WORK}/ways.npy',mmap_mode='r')[i]; v,u = np.mgrid[0:SIZE,0:SIZE].astype(np.float32); g = cv2.remap(np.array(W[1-k]),u*N/(SIZE-1),v*N/(SIZE-1),1)/2; return cv2.remap(steps.bend(m,np.array(W[k]),.5),u+g[...,0],v+g[...,1],1)

def locks(job):
    left,row = job; n = row[0]; t = tones(n); m = ((t==1)|(t==2))&cut(n,'head')&~cut(n,'tail'); m[:ear(n)] = 0; x = int(np.mean([v['cx'] for v in D[str(n)]['eyes']])); m[:,x:] &= not left; m[:,:x] &= bool(left)
    c,l,s,_ = cv2.connectedComponentsWithStats(cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))); m = (l==1+s[1:,4].argmax()).astype(np.float32); out = {n:m>.5}
    for a,b in zip(row,row[1:]): m = carry(m,a,b); out[b] = m>.5
    return out

def reach(dark, front):
    """For every dark pixel: how wide the dark is there, and whether skin or cloth ends it on both sides."""
    w = np.zeros(dark.shape,np.int32); both = np.zeros(dark.shape,bool)
    for y in np.flatnonzero(dark.any(1)):
        e = np.flatnonzero(np.diff(np.r_[0,dark[y].astype(np.int8),0]))
        for a,b in zip(e[::2],e[1::2]): w[y,a:b] = b-a; both[y,a:b] = a>0 and b<SIZE and front[y,a-1] and front[y,b]
    return w,both

def old(n, held):
    """Every bit of the pony tail as the film has it on a drawing: dark, below her ears, and no lock, face, neck or clothes."""
    t = tones(n); dark = (t==1)|(t==2); own = cut(n,'tail'); bulk = lambda k: cv2.morphologyEx((t==k).astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))>0
    front = bulk(3)|bulk(4); d = cv2.distanceTransform((~front).astype(np.uint8),2,5); wide,both = reach(dark,(t==3)|(t==4)); y = ear(n)-(250 if n in (618,619,622) else 10)      # looking down her ears lie higher than her eyes
    if n in CLEAR: keep = (cut(n,'head')|cut(n,'neck'))&~(own&~cut(n,'head')&~cut(n,'neck')); seen = grow(own,9)
    else:
        keep = grow(sum(held)>0,2); keep[:y+40] |= dark[:y+40]&~own[:y+40]; low = np.zeros_like(keep); low[:-7] = keep[7:]; tip = keep&~low&dark; K = np.uint8([[1,1,1],[1,1,1],[0,0,0]])
        for _ in range(45): tip |= (cv2.dilate(tip.astype(np.uint8),K)>0)&dark&~own&(wide<22)
        keep |= grow(tip,1); seen = np.ones_like(own)
    if n in UP: f = bulk(3); f[ear(n)+330:] = 0; keep |= dark&(cv2.distanceTransform((~f).astype(np.uint8),2,5)<20*np.clip((ear(n)+310-np.arange(SIZE))/70,0,1)[:,None]); keep[:ear(n)+150] = True
    free = dark&seen&~keep&~((t==1)&(d<5.4)); g = free&~both; g[:y] = 0; g[1175:] = 0; g = cv2.morphologyEx(cv2.morphologyEx(g.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,1),np.uint8)),cv2.MORPH_OPEN,np.ones((2,2),np.uint8)); c,l,s,_ = cv2.connectedComponentsWithStats(g)
    g = np.isin(l,[k for k in range(1,c) if s[k,4]>(1200 if n in UP else 12) or (s[k,4]>12 and own[l==k].any())]); g |= grow(g,3)&((free&~both)|(t==0))
    # the edge runs in one sweep along the locks, and nothing is bitten out of the clothes
    even = (cv2.GaussianBlur((g|(t==0)).astype(np.float32),(0,0),2.6)>.5)&grow(g,5)&~front; g = (even|(g&(t==0)))&~((t==1)&(d<4)); c,l,s,_ = cv2.connectedComponentsWithStats(g.astype(np.uint8)); cloth = bulk(4)
    def bite(k): m = l==k; ring = grow(m,8)&~m; return s[k,4]<900 and cloth[ring].mean()>.2
    return np.isin(l,[k for k in range(1,c) if s[k,4]>40 and not bite(k)])

def parts():
    """Where the pony tail leaves the drawing it was in; for the others also how it goes on under her head."""
    held = {}
    with ProcessPoolExecutor(min(4,os.cpu_count())) as p:
        for r in p.map(locks,ROWS):
            for n,m in r.items(): held.setdefault(n,[]).append(m)
        out = dict(zip(D,p.map(part,[(int(n),held.get(int(n))) for n in D],chunksize=4)))
    json.dump(out,open(f'{WORK}/parts.json','w'))

def path(m, top, soft=.5):
    big = cv2.GaussianBlur(cv2.resize(m.astype(np.float32),None,fx=4,fy=4,interpolation=cv2.INTER_LINEAR),(0,0),4*soft)>.5; out = ''
    for c in cv2.findContours(big.astype(np.uint8),cv2.RETR_CCOMP,cv2.CHAIN_APPROX_NONE)[0]:
        q = np.rint(((cv2.approxPolyDP(c,1.2,True)[:,0]+.5)/4-(0,top))*UNIT).astype(int)
        if len(q)>3: out += 'M'+' '.join(map(str,q[0]))+'l'+' '.join(f'{x},{y}' for x,y in np.diff(q,axis=0))+'z'
    return out

def part(job):
    n,held = job; top = D[str(n)]['top']
    if n in SPOT: return dict(gone=path(old(n,held),top,2.4))
    tail,front = cut(n,'tail'),cut(n,'head')|cut(n,'neck'); g = tail&~front; return dict(gone=path(g|(grow(g,3)&(tones(n)==0)),top),more=path(grow(tail,26)&front,top))      # no rim of the old line stays on the paper, and nothing shows through between the two

# ---- packing

def pack(out):
    W = np.load(f'{WORK}/ways.npy'); T = np.load(f'{WORK}/tails.npy',allow_pickle=True); P = json.load(open(f'{WORK}/parts.json')); data = bytearray(); heads = {n:cut(n,'head')|cut(n,'neck') for n in {v for e in EDGES for v in e[:2]}}
    def put(f):
        at = len(data)
        for v in np.diff(np.rint(f*4).astype(int),axis=1,prepend=0).ravel():
            v = int(v); v = v<<1 if v>=0 else (-v<<1)-1
            while v>127: data.append(v&127|128); v >>= 7
            data.append(v)
        return at
    y,x = (np.mgrid[0:N+1,0:N+1]*H).astype(int).clip(0,SIZE-1); lay = lambda paths,top: (lambda q: [round(float(v),1) for v in (q[:,0].min(),q[:,1].min()+top,q[:,0].max(),q[:,1].max()+top)])(np.vstack([v for p in paths if p for v in head.curves(p)] or [np.zeros((2,2))])/UNIT)
    def face(n): d = D[str(n)]; w = np.exp(-2*(((x-d['x'])/330)**2+((y-d['y']-60)/400)**2)); return (w/w.sum())[...,None]
    ways = []
    for (a,b,*_),f,t in zip(EDGES,W,T):
        far = 1.25*np.mean([np.hypot(*q[heads[n][y,x]].T).mean() for n,q in zip((a,b),f)]); go = ((f[0]*face(a)).sum((0,1))-(f[1]*face(b)).sum((0,1)))/2; ways.append([a,b,round(float(far),1),[round(float(v),1) for v in go],put(f[0]),put(f[1]),*([] if t is None else [put(q[::LOOSE,::LOOSE]) for q in t])])
    for k,d in D.items():
        d['cut']['gone'] = P[k]['gone']; d['lay'] = lay([p for _,p in d['under']],d['top'])
        if int(k) in SPOT: d['tail'] = [SPOT[int(k)],LIFT]; d['behind'] = []; d['cut']['tail'] = ''; d['box']['tail'] = [0,0,1,1]
        else: d['behind'] = [[DARK,P[k]['more']]]*bool(P[k]['more'])+d['behind']; d['box']['tail'] = lay([d['cut']['tail'],*(p for _,p in d['behind'])],d['top'])
    shapes = [[c,jaw.smooth(scale(g,1/UNIT,1/UNIT,origin=(0,0)),0)] for c,g in whole()]; DATA.update(edges=ways,loose=LOOSE,tail=dict(shapes=shapes,box=lay([p for _,p in shapes],0)))
    z = gzip.compress(json.dumps(DATA,separators=(',',':')).encode()+b'\n'+bytes(data),9); open(out,'w').write('window.HEAD="'+base64.b64encode(z).decode()+'";\n'); print(len(data),len(z))

if __name__=='__main__':
    src,out,work = sys.argv[1:4]; todo = sys.argv[4:] or ['ways','parts','tails','pack']; os.makedirs(work,exist_ok=True); setup(src,work)
    if DATA.get('tail'): sys.exit('the ways are settled already')
    for what in todo:
        if what=='parts': parts()
        elif what=='pack': pack(out)
        else:
            with ProcessPoolExecutor(min(4,os.cpu_count())) as p:
                if what=='ways': list(p.map(picture,D,chunksize=4)); np.save(f'{work}/ways.npy',np.array(list(p.map(way,range(len(EDGES)),chunksize=2))))
                else: r = list(p.map(loose,range(len(EDGES)),chunksize=2)); o = np.empty(len(r),object); o[:] = r; np.save(f'{work}/tails.npy',o,allow_pickle=True)
        print(what,flush=True)
