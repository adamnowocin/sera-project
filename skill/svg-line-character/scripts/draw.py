"""Turns a picture of a character into a layered drawing: even strokes, plain colours, shadows as shapes of their own, eyes from ellipses.
python3 draw.py CHARACTER.json OUT_DIR      what CHARACTER.json holds is in references/drawing.md
python3 draw.py PICTURE.png OUT_DIR         the same with every setting at its default
Writes OUT_DIR/NAME.svg, NAME.json (for raster.py, check.py, play.py) and, for the first drawing of a character, palette.json."""
import argparse, json, os, sys, time
import cv2, numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box as box_
from shapely.ops import unary_union
from skimage import measure

sys.dont_write_bytecode = True; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'engine'))
import fit, ink, trace

TALL = 7200                                     # how many pixels a standing figure is read at: the engine's line widths are made for this
UNIT = 8                                        # whole numbers in the paths: parts of a pixel
name_of = lambda c: '#%02x%02x%02x'%tuple(int(np.clip(round(float(v)),0,255)) for v in np.ravel(c)[:3][::-1])
bgr = lambda c: np.array([int(c[i:i+2],16) for i in (5,3,1)],float)
lab = lambda c: trace.seen(np.array(c,float).reshape(-1,1,3).round().clip(0,255).astype(np.uint8)).reshape(-1,3)
flat = lambda c: np.array(c,float) if len(c)<4 else np.mean([c[4],c[5]],0)
area = lambda g: abs(sum(fit.area(fit.points(q)) for q in g))

def picture(path):
    """Colours and how much of each pixel is the figure. A picture without transparency has to stand on one plain colour."""
    a = cv2.imread(path,-1)
    if a is None: sys.exit(f'cannot read {path}')
    if a.dtype!=np.uint8: a = (a/257).astype(np.uint8)
    if a.ndim==3 and a.shape[2]==4 and (a[...,3]<128).mean()>.02: return a[...,:3],a[...,3]
    a = a[...,:3] if a.ndim==3 else cv2.cvtColor(a,cv2.COLOR_GRAY2BGR); h,w = a.shape[:2]; back = np.median(np.vstack([a[0],a[-1],a[:,0],a[:,-1]]),0); near = (np.abs(a.astype(int)-back).max(-1)<14).astype(np.uint8); n,l = cv2.connectedComponents(near,connectivity=4); edge = np.unique(np.r_[l[0],l[-1],l[:,0],l[:,-1]]); out = np.isin(l,edge[edge>0])
    if not .1<out.mean()<.97: sys.exit(f'{path}: no transparent and no plain background. Take the background away first.')
    out = cv2.dilate(out.astype(np.uint8),np.ones((3,3),np.uint8))>0; print('no transparency: the plain background was taken away, gaps inside the figure may keep it',flush=True); return a,((~out)*255).astype(np.uint8)

def read(path, box=None, standing=None):
    """The figure at TALL pixels to a standing one. -> colours, alpha 0..1, scale, corner in the picture."""
    c,a = picture(path); H,W = a.shape
    if box: x0,y0,x1,y1 = [int(v) for v in box]; keep = np.zeros_like(a); keep[y0:y1,x0:x1] = a[y0:y1,x0:x1]; a = keep
    n,l,s,_ = cv2.connectedComponentsWithStats((a>127).astype(np.uint8)); own = np.isin(l,[i for i in range(1,n) if s[i,4]>.004*s[1:,4].max()]); a = np.where(cv2.dilate(own.astype(np.uint8),np.ones((5,5),np.uint8))>0,a,0); y,x = np.nonzero(a>127); k = TALL/(standing or y.max()-y.min()+1); d = int(24/k)+1; x0,y0,x1,y1 = max(0,x.min()-d),max(0,y.min()-d),min(W,x.max()+d+1),min(H,y.max()+d+1)
    c,a = c[y0:y1,x0:x1],a[y0:y1,x0:x1]; c = trace.nearest(c,a<248); size = (round((x1-x0)*k),round((y1-y0)*k)); p = 8
    if k>1.5: c = larger(c,k)
    how = cv2.INTER_AREA if k<1 else cv2.INTER_CUBIC; c,a = cv2.resize(c,size,interpolation=cv2.INTER_AREA if c.shape[1]>size[0] else how),cv2.resize(a,size,interpolation=how)
    if x0==0 or y0==0 or x1==W or y1==H: c,a = cv2.copyMakeBorder(c,p,p,p,p,cv2.BORDER_REPLICATE),cv2.copyMakeBorder(a,p,p,p,p,cv2.BORDER_CONSTANT); return c,a.astype(np.float32)/255,k,(x0-p/k,y0-p/k)
    return c,a.astype(np.float32)/255,k,(x0,y0)

def larger(c, k):
    """A small picture enlarged step by step, its edges made steps again each time."""
    c = cv2.bilateralFilter(cv2.bilateralFilter(c,7,22,2.5),7,16,2.5); n = 1.
    while n<k: c = trace.crisp(cv2.resize(c,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC),5,5); n *= 2
    return c

def rim(m, inside=3):
    """The edge of the figure, just inside its outline."""
    e = cv2.erode((m>.5).astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*inside+1,)*2)); cs,_ = cv2.findContours(e,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_NONE); return unary_union([LineString(np.vstack([c[:,0],c[:1,0]])+.5).simplify(.4) for c in cs if len(c)>40])

def grouped(colours, weights, most, near):
    """The few colours that stand for many: each takes the largest one it is near to."""
    v = lab(colours); w = np.array(weights,float); left = np.ones(len(v),bool); out = []
    while left.any() and len(out)<most:
        i = np.argmax(np.where(left,w,-1)); own = left&(np.linalg.norm(v-v[i],axis=1)<near); out.append(np.average(np.array(colours,float)[own],0,w[own]) if own.sum()>1 else np.array(colours[i],float)); left &= ~own
    return out

def palette(c, m, base, shade, line, more=(), dark=()):
    """What the character is painted with. tones: how the picture is cut up; fills and inks: the only colours a drawing may have."""
    fills = [(flat(q),area(g)) for q,g in base[1:]+shade]; inks = [(flat(q),area(g)) for q,g in line]
    return dict(tones=np.round(trace.palette(np.where(m[...,None]>.5,c,np.uint8([90,220,90])),48),3).tolist(),fills=[name_of(q) for q in [*grouped(*zip(*fills),36,5.),*more]],inks=[name_of(q) for q in [*(grouped(*zip(*inks),7,9.) if inks else [(25,19,18)]),*dark]])

def snapped(shapes, some):
    some = np.array([bgr(q) for q in some]); v = lab(some); return [(some[np.argmin(np.linalg.norm(v-lab(flat(c)),axis=1))],g) for c,g in shapes]

def through(q):
    """A soft line through a few points, straight on past its ends."""
    q = q[np.argsort(q[:,0])]; f = PchipInterpolator(q[:,0],q[:,1]); a,b = q[0,0],q[-1,0]; return lambda x: f(np.clip(x,a,b))+np.minimum(0,x-a)*f(a,1)*.5+np.maximum(0,x-b)*f(b,1)*.5
def inked_in(g, at, z, size):
    m = np.zeros(size,np.uint8)
    for q in getattr(g,'geoms',[g]): cv2.fillPoly(m,[np.rint((np.array(q.exterior.coords)-at)*z*16).astype(np.int32)],1,shift=4)
    return m>0
def tone_of(c): return trace.seen(c)[...,0].astype(np.float32)
def bold(c, box, deep, seeds=None, near=None, z=3):
    """Lashes and other dark shapes that are no strokes: each with its own outline and sharp ends. deep: how light their ink is. seeds: points in a shape that may also touch the edge of the box; without them only what lies wholly in the box is taken. near: the area they keep to."""
    x0,y0,x1,y1 = [int(v) for v in box]; x0,y0 = max(0,x0),max(0,y0); q = cv2.resize(c[y0:y1,x0:x1],None,fx=z,fy=z,interpolation=cv2.INTER_CUBIC); tone = tone_of(q); el = lambda k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*int(k)+1,)*2); light = float(np.percentile(tone,75)); half = tone<deep+.5*(light-deep); fill = cv2.dilate(cv2.morphologyEx((half&(tone>deep+9)).astype(np.uint8),cv2.MORPH_OPEN,el(3*z)),el(1.3*z))>0; core = tone<deep+7; core |= half&~fill&(cv2.dilate(core.astype(np.uint8),el(7*z))>0); H,W = core.shape; clear = lambda k: np.isin(k,np.unique(np.r_[k[0],k[-1],k[:,0],k[:,-1]]),invert=True)&(k>0)
    if seeds is None: free = measure.label(half,connectivity=2); free = clear(free); core = free if free.sum()>250*z*z else core
    if near is not None: core &= inked_in(near,(x0,y0),z,core.shape)
    lab = measure.label(core,connectivity=2); edge = np.unique(np.r_[lab[0],lab[-1],lab[:,0],lab[:,-1]]); own = np.zeros(lab.max()+1,bool)
    for g in measure.regionprops(lab): own[g.label] = g.area>25*z*z and g.label not in edge
    for x,y in (np.array(seeds)-(x0,y0))*z if seeds is not None else (): own[lab[int(np.clip(y,0,H-1)),int(np.clip(x,0,W-1))]] = True
    own[0] = False
    if not own.any(): return []
    m = ink.exact(own[lab],tone,trace.nearest,trace.grow,2*z); lab = measure.label(m,connectivity=2); f = np.pad(cv2.GaussianBlur(m.astype(np.float32),(0,0),.55*z),1); out = []
    for n in range(1,lab.max()+1):
        k = lab==n
        if k.sum()<20*z*z: continue
        g = np.where(np.pad(trace.grow(k,3),1),f,0); cs = [ink.loop(o[:,::-1]-1,1.,2.*z)/z+(x0,y0) for o in measure.find_contours(g,.5) if len(o)>8*z]
        if cs: out.append((np.median(q[trace.inside(k.astype(np.int32),2)&k] if (trace.inside(k.astype(np.int32),2)&k).any() else q[k],0).astype(float),cs))
    return out
whole = lambda shapes, more=0.: unary_union([ink.solid(g).buffer(more) for _,g in shapes])
def without(shapes, over):
    """The strokes that do not lie under these shapes, and those that do."""
    a = whole(over,1.5); out = [],[]
    for s in shapes: g = ink.solid(s[1]); out[g.intersection(a).area>=.6*g.area].append(s)
    return out
def cropped(shapes, over):
    """Strokes that run on into these shapes end there; one that only passes them stays whole."""
    a = whole(over); out = []
    for s in shapes:
        g = ink.solid(s[1]); q = g.intersection(a)
        if g.area>q.area>40 and s[1]:
            g = g.difference(a.buffer(-1)); some = [o for o in getattr(g,'geoms',[g]) if o.area>30]
            if len(some)<2: s = (s[0],ink.drawn(some[0])) if some else None
        if s and s[1]: out.append(s)
    return out
def beside(over, shapes):
    """Lashes without the strokes that pass them."""
    a = whole(over); past = [g for g in (ink.solid(q) for _,q in shapes) if g.intersects(a) and sum(o.area>30 for o in getattr(g.difference(a),'geoms',[g]))>1]
    if not past: return over
    out = []
    for q,k in over: g = ink.solid(k).difference(unary_union(past).buffer(.3)); g = unary_union([o for o in getattr(g,'geoms',[g]) if o.area>20 and o.buffer(-1.6).area>0]); out += [(q,ink.drawn(g))] if not g.is_empty else []
    return out
def gaps(c, removed, over, fills):
    """What strokes covered that these shapes no longer do, in the colour that is there."""
    g = whole(removed,1.5); g = g.difference(whole(over)).difference(unary_union([o for o in (ink.solid(q) for _,q in fills) if o.intersects(g)])); out = []
    for q in getattr(g,'geoms',[g]):
        if q.area<4: continue
        a,b,d,e = [int(v) for v in q.bounds]; at = np.array([(x+.5,y+.5) for y in range(b,e+1) for x in range(a,d+1) if q.contains(Point(x+.5,y+.5))]).astype(int)
        if len(at): v = c[np.clip(at[:,1],0,c.shape[0]-1),np.clip(at[:,0],0,c.shape[1]-1)]; L = v.max(-1); out.append((np.median(v[L>=np.percentile(L,50)],0).astype(float),curves(q.buffer(.8),1)))
    return out

oval = lambda x,y,w,h,t: affinity.rotate(affinity.scale(Point(x,y).buffer(1,quad_segs=48),w,h,origin=(x,y)),t,origin=(x,y))
curves = lambda g, k=5: [q/k for q in ink.drawn(affinity.scale(g,k,k,origin=(0,0)))]

def pupil_in(c, ring, seen, thick, off=(0,0)):
    """The pupil as a picture (or a drawing) shows it: the round dark spot that stands out most from the iris around it. ring: the iris, seen: the area between the lids, off: the corner of c. -> x, y, half width, half height and how much of it the lids leave free, or nothing where no such spot is seen."""
    x,y,w,h,t = ring; x0,y0 = int(x-w)-1,int(y-h)-1; u0,v0 = x0-int(off[0]),y0-int(off[1])
    if u0<0 or v0<0: return None
    z = c[v0:int(y+h)+2-int(off[1]),u0:int(x+w)+2-int(off[0])]; T = tone_of(z); H,W = T.shape; V = np.zeros((H,W),np.uint8); free = seen.intersection(oval(x,y,w-1.4*thick,h-1.4*thick,t))
    for q in getattr(free,'geoms',[free]):
        if q.geom_type=='Polygon' and not q.is_empty: cv2.fillPoly(V,[np.rint((np.array(q.exterior.coords)-(x0,y0)-.5)*16).astype(np.int32)],1,shift=4)
    V[cv2.dilate((z.min(-1)>175).astype(np.uint8),np.ones((5,5),np.uint8))>0] = 0
    if V.sum()<.2*w*h: return None
    k = min(1.,32/w); size = max(1,round(W*k)),max(1,round(H*k)); a = cv2.resize(V.astype(np.float32),size,interpolation=cv2.INTER_AREA); b = cv2.resize(T*V,size,interpolation=cv2.INTER_AREA); d = cv2.resize(T*T*V,size,interpolation=cv2.INTER_AREA); best = (-99,)
    def disk(p, q, r): i,j = np.mgrid[-r:r+1,-r:r+1]; return ((j/p)**2+(i/q)**2<=1).astype(np.float32)
    for p in np.arange(.18,.6,.04)*w*k:
        for q in (p*h/w*v for v in (.8,1,1.25)):
            r = int(max(p,q)*1.5)+1; one = disk(p*.9,q*.9,r); two = disk(p*1.5,q*1.5,r)-disk(p*1.15,q*1.15,r); f = lambda v,g: cv2.filter2D(v,-1,g,borderType=cv2.BORDER_CONSTANT); n,m = f(a,one),f(a,two); mean = f(b,one)/(n+1e-3); s = f(b,two)/(m+1e-3)-mean-.7*np.sqrt(np.maximum(0,f(d,one)/(n+1e-3)-mean**2)); s[(n<.5*one.sum())|(m<.35*two.sum())] = -99; i,j = np.unravel_index(s.argmax(),s.shape)
            if s[i,j]>best[0]: best = float(s[i,j]),(j+.5)/k,(i+.5)/k,p/k,q/k
    if best[0]<0: return None
    i,j = np.mgrid[:H,:W]+.5; soft = lambda r,v: np.clip((v-r)*max(4,best[3])/2+.5,0,1)*V
    def score(p):
        r = np.hypot((j-p[0])/max(3,p[2]),(i-p[1])/max(3,p[3])); one,two = soft(r,.92),soft(r,1.5)-soft(r,1.12); n,m = one.sum(),two.sum()
        if m<20 or n<max(20,1.45*p[2]*p[3]) or not .75<p[3]*w/(p[2]*h)<1.35 or p[2]>.75*w: return 99.          # what lies behind the lid is not guessed
        mean = (T*one).sum()/n; return -((T*two).sum()/m-mean-.7*np.sqrt(((T-mean)**2*one).sum()/n))
    p = minimize(score,best[1:],method='Nelder-Mead',options=dict(initial_simplex=np.array(best[1:])+np.vstack([np.zeros(4),np.diag([3,3,2,2.])]),xatol=.1,fatol=.05,maxiter=300)); own = p.x[0]+x0,p.x[1]+y0,p.x[2],p.x[3]; return (*own,oval(*own,t).intersection(seen).area/(np.pi*own[2]*own[3])) if -p.fun>max(9,.2*(np.percentile(T[V>0],90)-np.percentile(T[V>0],5))) else None

def pupil_off(name, mine, seen, ring, k, at):
    """What is wrong with a pupil, in pixels of the picture, with the setting that puts it right; nothing where it is where it should be."""
    x,y = ((s-m)/k for s,m in zip(seen[:2],mine[:2])); h = ring[3]/k; cut = seen[4]<.93; put = [round(float(v),1) for v in (seen[0]/k+at[0],seen[1]/k+at[1],seen[2]/k,seen[3]/k)]; far = np.hypot(x,y)>max(2.,(.15 if cut else .05)*h); big = mine[2]/seen[2] if max(mine[2]/seen[2],seen[2]/mine[2])>1.22 else 0
    if not far and not big: return None
    where = ' and '.join(f'{abs(v):.0f} px too far {a if v>0 else b}' for v,a,b in ((y,'up','down'),(x,'left','right')) if abs(v)>=1) if far else ''; return f'the pupil of the {name} eye '+' and '.join(q for q in (f'lies {where}' if far else '',f'is {big:.2f} times as wide as in the picture' if big else '') if q)+f'. In the picture it is at "pupil": {put}'+(', partly under the lid, so check that by eye' if cut else '')

class Eye:
    """One eye as ellipses. e: iris [x, y, half width, half height, degrees], pupil [x, y] or [x, y, half width, half height] when it is not in the middle of the iris, lid and low (three to five points each along the lower edge of the upper lashes and along the lower lid), in pixels of the picture."""
    def __init__(self, e, c, k, at):
        go = lambda q: (np.array(q[:2],float)-at)*k; self.name = e.get('name','eye'); x,y,w,h,t = *go(e['iris']),*[v*k for v in e['iris'][2:4]],e['iris'][4] if len(e['iris'])>4 else 0; self.ring = x,y,w,h,t; lid,low = [np.array([go(q) for q in e[n]]) for n in ('lid','low')]
        xs = np.linspace(min(lid[:,0].min(),x-w-6),max(lid[:,0].max(),x+w+6),60); up,down = [through(q)(xs) for q in (lid,low)]; self.open = Polygon([*zip(xs,up-4),*zip(xs[::-1],np.maximum(down,up)[::-1]+3)]).buffer(0); self.sure = Polygon([*zip(xs,up+2),*zip(xs[::-1],np.maximum(down,up+3)[::-1]-2)]).buffer(0); self.colours = e.get('colours',{}); self.white = self.near_white(c); self.low = self.lower(c,xs,down); self.under = Polygon([*zip(xs,up+1),*zip(xs[::-1],np.maximum(down+3,up+1)[::-1])]).buffer(0); self.veil = self.shaded(c,xs,up,e.get('shadow'),k)
        self.lid = np.stack([xs,up],1); on = self.lid[8:-8]-(0,7); y_,x_ = np.clip(on[:,1].astype(int),0,c.shape[0]-1),np.clip(on[:,0].astype(int),0,c.shape[1]-1); t_ = tone_of(c[y_,x_][None])[0]; self.deep = float(np.percentile(t_,30)); self.on = on[t_<self.deep+6]; a,b,d,f = self.open.bounds; self.around = [v*k-at[i%2]*k for i,v in enumerate(e['lash'])] if 'lash' in e else (a-w*.85,b-h*.55,d+w*.85,f+h*.4)
        self.reach = e.get('reach',.8); self.thick = float(e['ring'])*k if 'ring' in e else self.measured(c); p = [float(v) for v in e.get('pupil',[])]; self.pupil = (*(go(p) if p else (x,y)),*([v*k for v in p[2:4]] if len(p)>3 else (w*.34,h*.34))); self.shapes = self.build(c); self.found = pupil_in(c,self.ring,self.sure,self.thick)
    def measured(self, c):
        """How thick the dark ring around the iris is."""
        x,y,w,h,t = self.ring; q = np.linspace(1.08,.55,120); got = []
        for a in np.radians(np.arange(0,181,12)):
            p = np.stack([x+q*(w*np.cos(a)*np.cos(np.radians(t))-h*np.sin(a)*np.sin(np.radians(t))),y+q*(w*np.cos(a)*np.sin(np.radians(t))+h*np.sin(a)*np.cos(np.radians(t)))],1); v = np.array([self.sure.contains(Point(o)) for o in p[::10]])
            if not v.all(): continue
            i = np.clip(p.astype(int),0,np.array(c.shape[1::-1])-1); L = tone_of(c[i[:,1],i[:,0]][None])[0]; dark = L[:70].min(); on = np.flatnonzero(L<dark+.35*(np.percentile(L,85)-dark)); 
            if len(on): j = on[0]; e = j; 
            else: continue
            while e+1<len(L) and L[e+1]<dark+.35*(np.percentile(L,85)-dark): e += 1
            got.append((e-j+1)*(q[0]-q[1])*(w+h)/2)
        return float(np.clip(np.median(got),w*.06,w*.24)) if len(got)>2 else w*.1
    def mask(self, g, size):
        m = np.zeros(size,np.uint8)
        for q in getattr(g,'geoms',[g]):
            if q.geom_type=='Polygon' and not q.is_empty: cv2.fillPoly(m,[np.rint(np.array(q.exterior.coords)*16).astype(np.int32)],1,shift=4)
        return m>0
    def near_white(self, c):
        x,y,w,h,t = self.ring; m = self.mask(self.open.intersection(oval(x,y,w*2.6,h*1.3,t)).difference(oval(x,y,w*1.12,h*1.08,t)),c.shape[:2]); v = c[m]
        if len(v)<30: return np.array((250,250,250.))
        L = v.min(-1); return np.median(v[L>=np.percentile(L,70)],0).astype(float)
    def lower(self, c, xs, down):
        """The line of the lower lashes where the iris hides or touches it, joined from what is seen of it on both sides: (area, colour), or nothing where there is no such line."""
        x,y,w,h,t = self.ring; T = tone_of(c); H,W = T.shape; ink_ = float(np.percentile(T[self.mask(self.open.intersection(oval(x,y,w,h,t)),(H,W))],4)); half = (ink_+tone_of(flat(self.white).reshape(1,1,3).round().astype(np.uint8))[0,0])/2; iris = oval(x,y,w+3,h+3,t); found = []
        for a,b in zip(xs,down):
            q = [(d,int(b+d)) for d in range(-8,13) if 0<=int(b+d)<H and 0<=int(a)<W]; on = [d for d,v in q if T[v,int(a)]<half]
            if on and abs(a-x)<w*1.4 and on[-1]-on[0]<10 and on[-1]<12 and not any(iris.contains(Point(a,b+d)) for d in on): found.append((a,on[0]-.5,on[-1]+1.,c[min((int(b+d) for d in on),key=lambda v: T[v,int(a)]),int(a)]))
        if not (any(a<x for a,*_ in found) and any(a>x for a,*_ in found)): return None
        i = max(q for q,v in enumerate(found) if v[0]<x); on = (xs>=found[i][0]-1)&(xs<=found[i+1][0]+1); a_,top,low,tint = map(np.array,zip(*found)); some = slice(max(0,i-2),i+4); u,v = [np.interp(xs[on],[a_[i],a_[i+1]],[np.median(q[max(0,i-2):i+1]),np.median(q[i+1:i+4])]) for q in (top,low)]
        return Polygon([*zip(xs[on],down[on]+u),*zip(xs[on][::-1],(down[on]+v)[::-1])]).buffer(0),np.median(tint[some],0)
    def shaded(self, c, xs, up, depth, k):
        """The shadow the lid throws on the white of the eye, as one even band under it. depth: how deep it reaches in pixels of the picture, 0 for none; left out, it is measured."""
        x,y,w,h,t = self.ring; size = c.shape[:2]; free = self.sure.difference(oval(x,y,w+4,h+4,t)); m = self.mask(free,size); T = tone_of(c); full = tone_of(flat(self.white).reshape(1,1,3).round().astype(np.uint8))[0,0]; dark = m&(T<full-4)&(T>full-24)
        if depth==0 or m.sum()<60 or (depth is None and dark.sum()<.12*m.sum()): return []
        rows = [(np.flatnonzero(dark[:,int(a)]),b) for a,b in zip(xs,up) if 0<=int(a)<size[1]]; rows = [q[-1]+1-b for q,b in rows if len(q)>3 and q[0]-b<7]; deep = depth*k if depth else float(np.median(rows)) if len(rows)>5 else 0
        if deep<3: return []
        tint = bgr(self.colours['shadow']) if 'shadow' in self.colours else np.median(c[dark],0).astype(float) if dark.any() else self.white*.8
        return [(tint,curves(q)) for g in [Polygon([*zip(xs,up-4),*zip(xs[::-1],up[::-1]+deep)]).buffer(0).intersection(self.open)] for q in getattr(g,'geoms',[g]) if q.area>20]
    def build(self, c):
        """The colours are read where each part lies in the picture; every one can be given in 'colours' instead."""
        x,y,w,h,t = self.ring; inside = self.open; tone = cv2.cvtColor(c,cv2.COLOR_BGR2LAB)[...,0]; size = c.shape[:2]; r = self.thick; turn = np.radians(t); px,py,pw,ph = self.pupil; sink = (py-y)*np.cos(turn)-(px-x)*np.sin(turn); at = lambda u,v: (x+u*w*np.cos(turn)-v*h*np.sin(turn),y+u*w*np.sin(turn)+v*h*np.cos(turn))
        def tint(key, g, low=30, high=70):
            if key in self.colours: return bgr(self.colours[key])
            v = c[self.mask(g.intersection(self.sure),size)]
            if len(v)<12: return None
            L = v.max(-1); a,b = np.percentile(L,(low,high)); return np.median(v[(L>=a)&(L<=b)],0).astype(float)
        whole,iris = oval(x,y,w,h,t),oval(x,y,w-r,h-r,t); ring = tint('ring',whole.difference(oval(x,y,w-r*1.3,h-r*1.3,t)),5,45); pupil = tint('pupil',oval(px,py,pw*.3/.34,ph*.3/.34,t),0,40); body = tint('iris',iris.difference(oval(px,py,pw*.45/.34,ph*.45/.34,t)),30,70); top = tint('shade',oval(*at(0,-.5),w*.7,h*.3,t),10,50); glow = tint('light',oval(*at(0,.55),w*.6,h*.28,t),45,90)
        ring = np.array((36,29,31.)) if ring is None else ring; body = ring if body is None else body; out = [(ring,whole),(body,iris)]
        if top is not None: out.append((top,oval(*at(0,-.62+sink/h),w*1.1,h*.72,t).intersection(iris)))
        if glow is not None: out += [((body+glow)/2,oval(*at(0,.72),w*.86,h*.6,t).intersection(iris)),(glow,oval(*at(0,.76),w*.56,h*.36,t).intersection(iris))]
        if pupil is not None: spot = oval(px,py,pw,ph,t); out.append((pupil,spot if whole.contains(spot) else spot.intersection(whole)))
        m = self.mask(whole.intersection(self.sure),size); v = c.min(-1); m &= self.mask(oval(x,y,w*.8,h*.8,t),size); sparks = (m&(v>max(190,np.percentile(v[m],97)-25 if m.any() else 255))).astype(np.uint8); n,l,s,_ = cv2.connectedComponentsWithStats(sparks); s = sorted((i for i in range(1,n) if s[i,4]>w*h*.012),key=lambda i: -s[i,4])[:3]
        for i in s:
            q = np.argwhere(l==i)[:,::-1].astype(np.float32); mid = q.mean(0); e = np.linalg.eigh(np.cov((q-mid).T)+np.eye(2)*.2); a,b = 2*np.sqrt(e[0]); u = e[1][:,1]; out.append((np.array((255,255,255.)),oval(*mid,b,a,np.degrees(np.arctan2(u[1],u[0]))).intersection(whole)))
        if not s: out.append((np.array((255,255,255.)),oval(*at(-.38,-.36),w*.2,h*.17,t-14)))
        return [(q,curves(g)) for q,g in out if not g.is_empty and g.area>4]
    def bare(self, c):
        """The picture with the white of the eye where the iris was, so that the strokes know nothing of it."""
        x,y,w,h,t = self.ring; m = self.mask(oval(x,y,w+5,h+5,t).intersection(self.under),c.shape[:2]); c = c.copy(); c[m] = self.white.round()
        if self.low: c[self.mask(self.low[0],c.shape[:2])] = self.low[1].round()
        return c

def core(line, c):
    """Strokes in the colour of their dark middle: the soft edge of a thin one would turn it into the colour it lies on."""
    out = []
    for q,g in line:
        o = ink.solid(g); x0,y0,x1,y1 = [int(v) for v in o.bounds]; x0,y0 = max(0,x0-1),max(0,y0-1); z = c[y0:y1+2,x0:x1+2]; own = inked_in(o,(x0,y0),1,z.shape[:2]); v = z[own]
        if len(v)>5: t = tone_of(z)[own]; q = np.median(v[t<=np.percentile(t,30)],0).astype(float)
        out.append((q,g))
    return out

def cel(c, m, tones):
    paper = cv2.GaussianBlur(m,(0,0),1.5)<.5; base,shade,line = [[s for s in l if not ink.solid(s[1]).is_empty] for l in trace.cel(trace.nearest(c,m<.97),paper,tones=tones,rim=rim(m))]; return base,shade,core(line,c)

def boxed(shapes, box):
    """The shapes that lie in the box with all they have, and the others."""
    x0,y0,x1,y1 = box; inside = lambda g: all(q.min((0,1))[0]>=x0 and q.min((0,1))[1]>=y0 and q.max((0,1))[0]<=x1 and q.max((0,1))[1]<=y1 for q in g); a,b = [],[]
    for s in shapes: (a if inside(s[1]) else b).append(s)
    return a,b

def fitted(c, m, other, box):
    """The other picture laid on this one by what both show of the figure around the box: an edited picture is seldom in the same place to the pixel, and may be a little larger or smaller."""
    x0,y0,x1,y1 = [int(v) for v in box]; d = max(x1-x0,y1-y0); a,b = max(0,x0-d),max(0,y0-d); s = np.s_[b:y1+d,a:x1+d]; see = cv2.erode((m[s]>.9).astype(np.uint8),np.ones((9,9),np.uint8)); see[max(0,y0-b):y1-b,max(0,x0-a):x1-a] = 0; f = cv2.SIFT_create(4000); one,two = [cv2.cvtColor(v[s],cv2.COLOR_BGR2GRAY) for v in (c,other)]; k1,d1 = f.detectAndCompute(one,see); k2,d2 = f.detectAndCompute(two,None); M = None
    if d1 is not None and d2 is not None and len(k1)>8 and len(k2)>8:
        pairs = [p[0] for p in cv2.BFMatcher().knnMatch(d1,d2,k=2) if len(p)==2 and p[0].distance<.75*p[1].distance]
        if len(pairs)>7: M,own = cv2.estimateAffinePartial2D(np.float32([k1[p.queryIdx].pt for p in pairs]),np.float32([k2[p.trainIdx].pt for p in pairs]),ransacReprojThreshold=2.5); M = M if M is not None and own.sum()>7 else None
    off = lambda v: float(np.abs(cv2.GaussianBlur(one,(0,0),2).astype(float)-cv2.GaussianBlur(cv2.cvtColor(v[s],cv2.COLOR_BGR2GRAY),(0,0),2))[see>0].mean()); was = off(other)
    if M is None: print(f'the second picture lies where it was put (off by {was:.1f}); check the result',flush=True); return other
    k = float(np.hypot(M[0,0],M[1,0])); M[:,2] += np.array((a,b))-M[:,:2]@np.array((a,b),float); new = cv2.warpAffine(other,M,c.shape[1::-1],flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE); now = off(new); print(f'the second picture: scale {1/k:.3f}, off by {was:.1f} before and {now:.1f} after it was laid on',flush=True)
    if min(was,now)>9: print('that is a lot: the second picture may show the head in another place. Look at the result.',flush=True)
    return new if now<was else other

def laid(c, m, k, at, swap, here):
    """This picture with what the other one shows in the box."""
    x0,y0,x1,y1 = box = [(v-at[i%2])*k for i,v in enumerate(swap['box'])]; o = cv2.imread(os.path.join(here,swap['picture']),-1); full = swap['size']; u0,v0,u1,v1 = swap.get('covers',(0,0,full[1],full[0]))
    if o is None: sys.exit(f'cannot read {swap["picture"]}')
    if o.shape[2]==4: o = trace.nearest(o[...,:3],o[...,3]<248)
    q = k*(u1-u0)/o.shape[1]; o = cv2.resize(o,None,fx=q,fy=q,interpolation=cv2.INTER_AREA if q<1 else cv2.INTER_CUBIC); M = np.float32([[1,0,(at[0]-u0)*k],[0,1,(at[1]-v0)*k]]); there = cv2.warpAffine(np.full(o.shape[:2],1,np.uint8),M,c.shape[1::-1],flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP); o = np.where(there[...,None]>0,cv2.warpAffine(o,M,c.shape[1::-1],flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP),c); o = fitted(c,m,o,box); w = np.zeros(m.shape,np.float32); w[int(y0):int(y1),int(x0):int(x1)] = 1; w = cv2.GaussianBlur(w,(0,0),4)[...,None]; return (c*(1-w)+o*w).round().astype(np.uint8)

def changed(shapes, c, others):
    """The shapes that look different in one of the other pictures, and those that stay as they are."""
    f = lambda v: cv2.GaussianBlur(v,(0,0),1.5).astype(int); out = [],[]
    for s in shapes:
        g = ink.solid(s[1]); a,b,d,e = [int(v) for v in g.bounds]; z = np.s_[max(0,b-6):e+7,max(0,a-6):d+7]; own = inked_in(g,(z[1].start,z[0].start),1,c[z].shape[:2]); out[int(not own.any() or max((np.abs(f(c[z])-f(o[z])).max(-1)[own]>36).mean() for o in others)<.12)].append(s)
    return out

def moved(c, new, box):
    """Where the two pictures differ, as areas."""
    x0,y0,x1,y1 = [int(v) for v in box]; z = np.s_[max(0,y0):y1,max(0,x0):x1]; f = lambda v: cv2.GaussianBlur(v[z],(0,0),1.2).astype(int); m = cv2.dilate((np.abs(f(c)-f(new)).max(-1)>26).astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))); cs,_ = cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); return unary_union([Polygon(q[:,0]+(z[1].start,z[0].start)).buffer(0) for q in cs if len(q)>8])

def swapped(c, new, m, k, at, swap, tones, parts, deep=None, mains=(), fills=()):
    """One more state of a part (eyes shut, a mouth): what lies in the box in the other picture, on a patch in the colour around it."""
    x0,y0,x1,y1 = box = [(v-at[i%2])*k for i,v in enumerate(swap['box'])]; d = 260; a,b,e,f = [int(v) for v in (max(0,x0-d),max(0,y0-d),min(c.shape[1],x1+d),min(c.shape[0],y1+d))]
    base,shade,line = cel(new[b:f,a:e].copy(),m[b:f,a:e],tones); move = lambda l: [(q,[g+(a,b) for g in gs]) for q,gs in l]; own = [changed(boxed(move(l),box)[0],new,[c])[0] for l in (base[1:],shade,line)]; dark = bold(new,(x0+4,y0+4,x1-4,y1-4),deep) if deep is not None else []; own[2] = without(own[2],dark)[0]+dark; skin_ = float(tone_of(new[int(y0):int(y1),int(x0):int(x1)]).max()); own[2] = [q for q in own[2] if deep is None or tone_of(flat(q[0]).reshape(1,1,3).round().astype(np.uint8))[0,0]<.45*skin_+.55*deep]
    known = whole(mains,1.5); cut = box_(x0,y0,x1,y1); own[2] += [(q,ink.drawn(g)) for q,k_ in boxed(move(line),box)[1] for g in [ink.solid(k_).intersection(cut).difference(known)] if g.area>60 and g.buffer(-2).area>0]
    skin = c[int(y0):int(y1),int(x0):int(x1)].reshape(-1,3); edge = np.vstack([new[int(y1)-3:int(y1),int(x0):int(x1)].reshape(-1,3),new[int(y0):int(y0)+3,int(x0):int(x1)].reshape(-1,3)]); L = edge.max(-1); under = np.median(edge[L>=np.percentile(L,50)],0).astype(float); hides = unary_union([whole(l,2.5) for l in parts]); other = [f for f in fills if np.linalg.norm(lab(flat(f[0]))-lab(under))>22]; hides = (hides.difference(whole(other)) if other else hides).intersection(moved(c,new,box)); return [(under,curves(hides,1))] if not hides.is_empty else [],own

def svg(j, path, tall=2400):
    w,h = j['size']; u = j['unit']; body,clips = [],[]
    for g in j['groups']:
        more = ''
        if g.get('clip'): clips.append(f'<clipPath id="open-{g["name"]}">'+''.join(f'<path d="{d}"/>' for d in g['clip'])+'</clipPath>'); more += f' clip-path="url(#open-{g["name"]})"'
        if g.get('state','open')!='open': more += ' style="display:none"'
        body.append(f'<g id="{g["name"]}" inkscape:groupmode="layer" inkscape:label="{g["name"]}"{more}>\n'+(f'<g id="{g["name"]}-moves">\n' if 'moves' in g else '')+'\n'.join(f'<path fill="{s[0]}" d="{s[1]}"/>' for s in g['shapes'])+('\n</g>' if 'moves' in g else '')+'\n</g>')
    open(path,'w').write(f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" width="{round(w*tall/TALL)}" height="{round(h*tall/TALL)}" viewBox="0 0 {round(w*u)} {round(h*u)}" fill-rule="evenodd">\n'+(f'<defs>{"".join(clips)}</defs>\n' if clips else '')+'\n'.join(body)+'\n</svg>\n')

def draw(spec, here, out):
    start = time.time(); path = os.path.join(here,spec['picture']); c,m,k,at = read(path,spec.get('box'),spec.get('standing')); known = spec.get('palette'); known = json.load(open(os.path.join(here,known))) if known else None; full = cv2.imread(path,-1).shape[:2]; print(f'{spec["name"]}: {c.shape[1]} x {c.shape[0]} pixels, {k:.2f} of the picture',flush=True)
    if k>2.2: print(f'the picture is small: its figure is enlarged {k:.1f} times, so lines and hands will be soft. Use a larger one.',flush=True)
    eyes = [Eye(e,c,k,at) for e in spec.get('eyes',[])]; seen = c
    for e in eyes: seen = e.bare(seen)
    for e in eyes:
        wrong = e.found and pupil_off(e.name,e.pupil,e.found,e.ring,k,at)
        if wrong: print(wrong,flush=True)
    lashes = [s for e in eyes for s in bold(seen,e.around,e.deep,e.on,e.open.buffer(e.ring[3]*e.reach))]
    base,shade,line = cel(seen,m,known['tones'] if known else 48); known = known or palette(seen,m,base,shade,line,[e.white for e in eyes],[q for q,_ in lashes[:1]])
    if not os.path.exists(os.path.join(out,'palette.json')): json.dump(known,open(os.path.join(out,'palette.json'),'w'))
    pack = lambda s: trace.pack(s,UNIT); fill = lambda s: snapped(s,known['fills']); inked = lambda s: snapped(s,known['inks']); groups = [('silhouette',inked(base[:1])),('colours',fill(base[1:])),('shadows',fill(shade)),('lines',inked(line))]; lashes = inked(lashes); clip = lambda e: [s[1] for s in pack([(np.zeros(3),curves(e.open,1))])]; irises = lambda more: [dict(name=f'iris-{e.name}',moves='iris',clip=clip(e),shapes=pack(e.shapes),**more) for e in eyes]
    swaps = [dict(s,size=full) for s in spec.get('swaps',[])]; parts = {}
    for s in swaps: parts.setdefault(s['part'],[]).append(s)
    g = {n:s for n,s in groups}; mid,top = [],[]
    for part,some in parts.items():
        x0,y0,x1,y1 = [(v-at[i%2])*k for i,v in enumerate(some[0]['box'])]; own = {}; news = [laid(c,m,k,at,s,here) for s in some]
        for n in ('colours','shadows','lines'): own[n],rest = boxed(g[n],(x0,y0,x1,y1)); own[n],stay = changed(own[n],c,news); g[n] = [q for q in g[n] if any(q is o for o in rest+stay)]
        if part=='eyes' and lashes: lashes = beside(lashes,g['lines']); own['lines'],gone = without(own['lines'],lashes); own['lines'] += lashes; own['shadows'] += gaps(c,gone,lashes,g['colours']+own['colours']); g['lines'] = cropped(g['lines'],lashes)
        less = own['colours']+own['shadows']+([q for e in eyes for q in e.veil] if part=='eyes' else []); mid.append(dict(name=f'{part}-open',part=part,state='open',shapes=pack(less))); is_eye = part=='eyes'; deep = min(e.deep for e in eyes) if is_eye and eyes else None
        if is_eye: mid += irises(dict(part='eyes',state='open'))
        mid.append(dict(name=f'{part}-open-lines',part=part,state='open',shapes=pack(own['lines'])))
        around = box_(x0,y0,x1,y1); near = sorted({name_of(q) for q,k_ in g['lines']+own['lines'] if k_ and ink.solid(k_).intersects(around)}) or known['inks']
        for s,new in zip(some,news): under,(b,d,l) = swapped(c,new,m,k,at,s,known['tones'],[less,own['lines']],deep,g['lines'],g['colours']); mid += [dict(name=f'{part}-{s["state"]}',part=part,state=s['state'],shapes=pack(fill(under)+fill(b)+fill(d)+snapped(l,near)))]
    if 'eyes' not in parts: g['shadows'] += [q for e in eyes for q in e.veil]; mid += irises({}); lashes = beside(lashes,g['lines']); g['lines'],gone = without(g['lines'],lashes); g['shadows'] += gaps(c,gone,lashes,g['colours']); g['lines'] = cropped(g['lines'],lashes)+lashes
    y_ = np.nonzero((m>.5).any(1))[0].max(); foot = [float(np.nonzero((m[y_-int(.025*TALL):y_+1]>.5).any(0))[0][[0,-1]].mean()),float(y_+1)]; anchor = [(v-at[i])*k for i,v in enumerate(spec['anchor'])] if 'anchor' in spec else foot
    j = dict(name=spec['name'],unit=UNIT,size=[c.shape[1],c.shape[0]],at=[float(v) for v in at],scale=k,tall=TALL,**(dict(eyes=[dict(name=e.name,iris=[round(float(v),1) for v in e.ring],ring=round(e.thick,1),seen=np.round(e.sure.exterior.coords if e.sure.geom_type=='Polygon' else max(e.sure.geoms,key=lambda q:q.area).exterior.coords,1).tolist()) for e in eyes]) if eyes else {}),anchor=[round(float(v),1) for v in anchor],groups=[dict(name=n,shapes=pack(g[n])) for n in ('silhouette','colours','shadows')]+mid+[dict(name='lines',shapes=pack(g['lines']))])
    json.dump(j,open(os.path.join(out,spec['name']+'.json'),'w'),separators=(',',':')); svg(j,os.path.join(out,spec['name']+'.svg')); print(f'{spec["name"]}: {sum(len(q["shapes"]) for q in j["groups"])} shapes, {os.path.getsize(os.path.join(out,spec["name"]+".svg"))//1000} kB, {time.time()-start:.0f} s',flush=True)
    raw = os.path.join(out,spec['name']+'.raw.json')
    if os.path.exists(raw): os.remove(raw)
    if spec.get('edits'): import mend; mend.apply(spec,out)

if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument('what'); p.add_argument('out'); p.add_argument('--palette'); p.add_argument('--standing',type=float); o = p.parse_args(); os.makedirs(o.out,exist_ok=True); here = os.path.dirname(os.path.abspath(o.what))
    spec = json.load(open(o.what)) if o.what.endswith('.json') else dict(picture=os.path.basename(o.what),name=os.path.splitext(os.path.basename(o.what))[0]); some = spec if isinstance(spec,list) else [spec]
    for s in some:
        s = dict({n:v for n,v in (('palette',o.palette and os.path.abspath(o.palette)),('standing',o.standing)) if v},**s); draw(s,here,o.out)
