"""Shadows that go with her through a motion. The sheets were drawn one by one, so the edge of a shadow lies elsewhere in each drawing and jumps when they follow each other. Here the shadows of the drawings around are carried onto each drawing by how she moves, and the mean of their shapes takes the place of its own; lines, plain colours and eyes stay.
steady.py OUT FILM [WORK]     OUT/FILM_*.json (bent.py colour) -> OUT/even/FILM_*.json, about ten minutes for 80 drawings. WORK: a folder for what is kept on the way (3 GB); a second run with it makes only the shapes again, in a minute or two"""
import glob, json, os, re, sys, tempfile
from concurrent.futures import ProcessPoolExecutor
import cv2, numpy as np
from shapely import affinity
from shapely.geometry import Polygon
from shapely.ops import unary_union
from skimage import measure

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE); sys.dont_write_bytecode = True
import fit, keys, trace

R = 3.                                           # pixels of the maps to a pixel of the film
RANK = dict(hair=(0,-2,-1,2,1),skirt=(0,-1),skin=(0,-2,-1,-3),coat=(0,-1),gold=(0,-1,-2),shirt=(0,-1),sock=(0,-1),boot=(0,-1,1))     # how much lighter or darker than its plain colour a tone is, in the order of keys.STUFF
NAMES = list(RANK); TONES = {t:(NAMES.index(n)+1,r) for n,rs in RANK.items() for t,r in zip(keys.STUFF[n],rs)}
DARK = keys.STUFF['hair'][1]                     # the one tone two things share

def load(out, key): return json.load(open(f'{out}/{key}.json'))
def frame(j): X,Y,q = j['film']; return q/j['z']*R/j['unit'],np.array([X+q*j['at'][0],Y+q*j['at'][1]])*R      # scale and shift from the units of a drawing to the maps

def curves(d, n=6):
    """The closed rows of an SVG path as points."""
    out = []; t = np.linspace(0,1,n+1)[1:,None]
    for part in re.findall(r'M[^z]*z',d):
        v = np.array(re.findall(r'-?\d+',part),float); p = v[:2]; w = v[2:].reshape(-1,3,2); a = np.vstack([p,p+np.cumsum(w[:,2],0)[:-1]]) if len(w) else p[None]; b,c,e = [a+w[:,i] for i in range(3)]
        q = ((1-t)**3)[None]*a[:,None]+(3*(1-t)**2*t)[None]*b[:,None]+(3*(1-t)*t*t)[None]*c[:,None]+(t**3)[None]*e[:,None]; out.append(np.vstack([p,q.reshape(-1,2)]))
    return out

def maps(j, box):
    """What lies where in a drawing: the thing (1 ...; 0 none, 99 other), its tone, and where a line runs. box: x, y, width, height of the maps."""
    s,o = frame(j); w,h = box[2:]; thing,tone,line = np.zeros((h,w),np.uint8),np.zeros((h,w),np.int8),np.zeros((h,w),np.uint8); n = np.cumsum(j['layers']); lone = np.zeros((h,w),np.uint8)
    for i,(c,d,*_) in enumerate(j['shapes']):
        p = [np.rint((q*s+o-box[:2])*16).astype(np.int32) for q in curves(d)]
        if i>=n[1]: cv2.fillPoly(line,p,1 if i>=n[2] else 2,shift=4); continue
        a = TONES.get(c,(99,0)) if isinstance(c,str) else (99,0); m = np.zeros((h,w),np.uint8); cv2.fillPoly(m,p,1,shift=4); m = m>0
        if c==DARK: keep = np.isin(thing,(1,2)); tone[m] = -2; tone[m&(thing==2)] = -1; lone[m&~keep] = 1; thing[m&~keep] = 1; continue
        thing[m],tone[m],lone[m] = *a,0
    known = np.isin(thing,(1,2))&(lone==0)
    if lone.any() and known.any():               # the shared tone lies on whichever of the two is nearest
        _,l = cv2.distanceTransformWithLabels((~known).astype(np.uint8),cv2.DIST_L2,3,labelType=cv2.DIST_LABEL_PIXEL); of = np.zeros(l.max()+1,np.uint8); of[l[known]] = thing[known]; f = lone>0; thing[f] = of[l[f]]; tone[f] = np.where(thing[f]==1,-2,-1)
    return thing,tone,line

FLAT = np.uint8([[215,190,165],[70,52,50],[104,62,46],[170,205,250],[222,240,248],[60,150,205],[250,250,250],[60,66,84],[40,40,40]])
def plain(m, k):
    """The drawing without its shadows, small, to follow how she moves."""
    v = FLAT[np.where(m[0]==99,0,m[0]).clip(0,8)]; v[m[0]==99] = 20; v[m[2]>0] = 10; return cv2.resize(v,None,fx=k,fy=k,interpolation=cv2.INTER_AREA)

def way(a, b):
    """Where each pixel of the drawing b was in the drawing a."""
    f = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); f.setFinestScale(1); f.setVariationalRefinementIterations(8); p,q = [cv2.cvtColor(v,cv2.COLOR_BGR2GRAY) for v in (b,a)]; return f.calc(p,q,None)


HALF,FAR,SPAN,SOFT = 2,10.,6,2.4                  # the fields are kept at every second pixel of the maps; how far a shadow is felt (pixels of the film); drawings looked at on each side, and how fast they lose their say
THIN,SPECK = 3.,200.                             # half the width and the area of the least shade, in pixels of a drawing
MOVE = 1.5                                       # pixels of the pictures the movement is read from, to one of the film
EASY = dict(coat=(4.5,1.4,110.),skirt=(3.,.9,70.),shirt=(3.,.8,50.))      # fewer and simpler shades on her clothes: how far the field is evened out, how deep a shade begins, its least area, in pixels of the film
TRUST = 1.5                                      # pixels of the film by which the way there and back may miss before a drawing loses its say

def field(tone, own, rank):
    """How far each place of a thing is from the edge of its shade: below 0 inside. rank < 0: the shades at least as dark, > 0: the lights at least as light."""
    on = own&(tone<=rank if rank<0 else tone>=rank); off = own&~on; far = lambda m: cv2.distanceTransform((~m).astype(np.uint8),cv2.DIST_L2,5)/R if m.any() else np.full(m.shape,1e3,np.float32)
    return (FAR*np.tanh(np.where(on,-far(off)+.5/R,far(on)-.5/R)/FAR)).astype(np.float32)

RANKS = {i+1:sorted({r for r in RANK[n] if r}) for i,n in enumerate(NAMES)}
def layer(m, tone, r): return field(tone,m,r)[::HALF,::HALF]

def first(job):
    out,work,key,box = job; cv2.setNumThreads(1); t,tone,line = maps(load(out,key),box); np.savez_compressed(f'{work}/{key}.npz',thing=t,tone=tone,line=line)
    y,x = np.nonzero(t[::HALF,::HALF]); w = np.s_[y.min():y.max()+1,x.min():x.max()+1]; np.savez(f'{work}/{key}_d.npz',at=[x.min(),y.min()],**{f'{i}_{r}':layer(t==i,tone,r)[w].astype(np.float16) for i in np.unique(t) if i in RANKS for r in RANKS[i]})

def moves(job):
    work,a,b = job; cv2.setNumThreads(1); A,B = [np.load(f'{work}/{k}.npz') for k in (a,b)]; A,B = [plain((v['thing'],v['tone'],v['line']),MOVE/R) for v in (A,B)]; np.save(f'{work}/{a}-{b}.npy',way(A,B).astype(np.float16)); np.save(f'{work}/{b}-{a}.npy',way(B,A).astype(np.float16))

def mean(job):
    """The fields of one drawing, each the mean over the drawings around it."""
    out,work,key,near,box = job; cv2.setNumThreads(1); a = np.load(f'{work}/{key}.npz'); own = a['thing'][::HALF,::HALF]; h,w = own.shape; y,x = np.mgrid[:h,:w].astype(np.float32); s = MOVE*HALF/R; top = {}; low = {}; ways = {}
    for d,k,o in near:                           # the nearest first; o: the drawing before it on the way
        b = a if k==key else np.load(f'{work}/{k}.npz'); e = np.load(f'{work}/{k}_d.npz'); x0,y0 = e['at']
        if k==key: X,Y,sure_ = x,y,np.ones((h,w),np.float32)
        else:
            X,Y,sure_ = ways[o]; there,back = [np.load(f'{work}/{n}.npy').astype(np.float32) for n in (f'{k}-{o}',f'{o}-{k}')]; at = lambda f,X,Y: [cv2.remap(f[...,i],X*s,Y*s,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE) for i in (0,1)]
            u,v = at(there,X,Y); X,Y = X+u/s,Y+v/s; p,q = at(back,X,Y); sure_ = sure_*np.exp(-((u+p)**2+(v+q)**2)/(MOVE*TRUST)**2)
        ways[k] = X,Y,sure_
        g = np.exp(-(d/SOFT)**2/2); t = b['thing']; there = cv2.remap(t[::HALF,::HALF],X,Y,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)
        for i in np.unique(own):
            if i not in RANKS: continue
            sure = ((there==i)&(own==i))*sure_*g
            if not sure.any(): continue
            for r in RANKS[i]: q = cv2.remap(e[f'{i}_{r}'].astype(np.float32),X-float(x0),Y-float(y0),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); top[i,r] = top.get((i,r),0)+q*sure
            low[i] = low.get(i,0)+sure
    np.savez(f'{work}/{key}_m.npz',**{f'{i}_{r}':(v/np.maximum(low[i],1e-6)).astype(np.float16) for (i,r),v in top.items()}); return laid((out,work,key,box))

def laid(job): out,work,key,box = job; cv2.setNumThreads(1); return put(out,key,box,np.load(f'{work}/{key}.npz'),{k:v.astype(np.float32) for k,v in np.load(f'{work}/{key}_m.npz').items()})

def inside(v, own, soft=1.5):
    """A field known only within a thing, carried on past its edge and evened out."""
    _,l = cv2.distanceTransformWithLabels((~own).astype(np.uint8),cv2.DIST_L2,3,labelType=cv2.DIST_LABEL_PIXEL); of = np.zeros(l.max()+1,np.float32); of[l[own]] = v[own]; return cv2.GaussianBlur(of[l],(0,0),soft)

def pools(v, least=6.):
    """Where a field is below 0, as areas in the pixels of its grid."""
    g = Polygon(); v = np.pad(v,1,constant_values=9.)
    for c in sorted((c[:,::-1]-1 for c in measure.find_contours(v,0.)),key=lambda c: -abs(np.dot(c[:-1,0],c[1:,1])-np.dot(c[1:,0],c[:-1,1]))):
        if len(c)<5: continue
        q = Polygon(c).buffer(0)
        if q.area>=least: g = g.symmetric_difference(q)
    return g

def fewer(rows, tol=1.2):
    """The same edge from fewer curves; its ends lie under the lines, so it may miss by a pixel of the drawing."""
    out = []
    for c in rows: w = fit.points(c,6); q = fit.outline(np.vstack([w,w[:1]]),tol,4,.3); out.append(q if 0<len(q)<len(c) else c)
    return out

def put(out, key, box, a, f):
    """The drawing with the mean shadows on its plain colours."""
    j = load(out,key); thing = a['thing']; u = j['unit']; s,o = frame(j); n = np.cumsum(j['layers']); hexa = lambda i,k: keys.STUFF[NAMES[i-1]][k]; tone_of = lambda i,r: hexa(i,RANK[NAMES[i-1]].index(r))
    base,over,land = [],[],{i:[] for i in np.unique(thing) if i in RANKS}; seen = np.zeros(thing.shape,np.uint8)
    for m,q in enumerate(j['shapes'][:n[1]]):
        c = q[0]; p = [np.rint((v*s+o-box[:2])*16).astype(np.int32) for v in curves(q[1])]; x0,y0,x1,y1 = [int(v) for v in np.r_[np.array(q[2:4])*s+o-box[:2]-2,np.array(q[4:6])*s+o-box[:2]+3]]; w = np.s_[max(0,y0):max(0,y1),max(0,x0):max(0,x1)]
        i = TONES.get(c,(0,0))[0] if isinstance(c,str) else 0; z = np.zeros(seen[w].shape,np.uint8); cv2.fillPoly(z,[v-np.int32([max(0,x0)*16,max(0,y0)*16]) for v in p],1,shift=4); z = z>0
        if c==DARK and z.any(): i = 1+int(np.median(thing[w][z])==2)
        same = i>0 and z.any() and (seen[w][z]==i).mean()>.995; seen[w][z] = i
        if same: continue                        # a shade on its own thing: the mean takes its place
        (base if m<n[0] else over).append([hexa(i,0) if i else c,*q[1:]]); g = trace.ink.solid(cubics_(q[1])).buffer(0)
        for k,l in land.items():
            if k==i or l: l.append((k==i,g))
    shades = []
    for i,l in land.items():
        g = Polygon(); at = 0
        while at<len(l):                         # as painted: later shapes cover the ones before
            e = at
            while e<len(l) and l[e][0]==l[at][0]: e += 1
            v = unary_union([q for _,q in l[at:e]]); g = g.union(v) if l[at][0] else g.difference(v); at = e
        g = g.buffer(.4); own = thing[::HALF,::HALF]==i
        if g.is_empty or own.sum()<20: continue
        for r in sorted(RANKS[i],key=abs):
            soft,deep,least = EASY.get(NAMES[i-1],(1.,0.,0.)); v = inside(f[f'{i}_{r}'],own,soft*R/HALF); q = pools(v+deep,max(6.,least*(R/HALF)**2))
            if q.is_empty: continue
            q = affinity.affine_transform(q,[HALF/s,0,0,HALF/s,(box[0]-o[0])/s,(box[1]-o[1])/s]).intersection(g); q = q.buffer(-THIN*u).buffer(THIN*u)
            rows = [d for w in getattr(q,'geoms',[q]) if w.geom_type=='Polygon' and w.area>SPECK*u*u for d in trace.ink.drawn(affinity.scale(w,1/u,1/u,origin=(0,0)))]
            if rows: shades += [[keys.bgr(tone_of(i,r)),fewer(rows)]]
    new = trace.pack(shades,u); lines = j['shapes'][n[1]:]; json.dump(seams(dict(j,layers=[len(base),len(over)+len(new),*j['layers'][2:]],shapes=base+over+new+lines)),open(f'{out}/even/{key}.json','w')); return key

def seams(j):
    """A thin stroke of gold in the middle of her coat, with no other gold and no gold line beside it, is a seam: it becomes a line."""
    s = frame(j)[0]/R; n = np.cumsum(j['layers']); solid = lambda q: trace.ink.solid(cubics_(q[1])).buffer(0); of = lambda tones,end: unary_union([solid(q) for q in j['shapes'][1:end] if q[0] in tones]); u = j['unit']; pack = lambda c,g: trace.pack([[keys.bgr(c),rows] for rows in [trace.ink.drawn(affinity.scale(g,1/u,1/u,origin=(0,0)))] if rows],u)
    inks = of([keys.INK['gold']],None); dark = of(list(keys.INK.values()),None); coat = of(keys.STUFF['coat'],n[1]); gold = of(keys.STUFF['gold'],n[1]); new = []; out = []; counts = list(j['layers'])
    for i,q in enumerate(j['shapes']):
        if i and i<n[1] and q[0] in keys.STUFF['gold']:
            g = solid(q); gone = []
            for v in getattr(g,'geoms',[g]):
                a = v.area*s*s; long = v.length*s/2; rim = v.buffer(1.2/s); edge = rim.difference(v)
                if 7<a<90 and long>7 and a/long<1.8 and rim.intersection(inks).area*s*s<.12*long and rim.intersection(dark).area*s*s<.4*long and edge.intersection(coat).area>.75*edge.area and edge.intersection(gold).area<.06*edge.area: gone.append(v)
            if gone: new += gone; q = pack(q[0],g.difference(unary_union(gone))); counts[int(np.searchsorted(n,i,side='right'))] += len(q)-1; out += q; continue
        out.append(q)
    if new: new = pack(keys.INK['coat'],unary_union(new)); counts[-1] += len(new)
    return dict(j,layers=counts,shapes=out+new)

def cubics_(d):
    out = []
    for part in re.findall(r'M[^z]*z',d):
        v = np.array(re.findall(r'-?\d+',part),float); w = v[2:].reshape(-1,3,2)
        if not len(w): continue
        a = np.vstack([v[:2],v[:2]+np.cumsum(w[:,2],0)[:-1]]); out.append(np.stack([a,a+w[:,0],a+w[:,1],a+w[:,2]],1))
    return out

def run(out, name, work):
    ks = sorted(int(re.search(r'_(\d+)\.json$',f)[1]) for f in glob.glob(f'{out}/{name}_*.json')); js = [load(out,f'{name}_{k}') for k in ks]; os.makedirs(f'{out}/even',exist_ok=True); os.makedirs(work,exist_ok=True)
    e = np.array([[*o,*(o+np.array(j['size'])*j['unit']*s)] for j in js for s,o in [frame(j)]]); x,y = np.floor(e[:,:2].min(0)-9); w,h = np.ceil(e[:,2:].max(0)+9-(x,y)); box = (int(x),int(y),int(w)//4*4+4,int(h)//4*4+4); names = [f'{name}_{k}' for k in ks]
    with ProcessPoolExecutor(min(3,os.cpu_count())) as p:
        if all(os.path.exists(f'{work}/{k}_m.npz') for k in names): print(*p.map(laid,[(out,work,k,box) for k in names])); return      # the means are there: only the shapes again
        list(p.map(first,[(out,work,k,box) for k in names])); print('maps',flush=True); list(p.map(moves,[(work,a,b) for a,b in zip(names[:-1],names[1:])])); print('movement',flush=True); jobs = []
        for i,k in enumerate(names): jobs.append((out,work,k,sorted([(abs(ks[j]-ks[i]),names[j],names[j-1 if j>i else j+1] if j!=i else k) for j in range(max(0,i-SPAN),min(len(names),i+SPAN+1))]),box))
        for k in p.map(mean,jobs): print(k,flush=True)

if __name__=='__main__':
    if len(sys.argv)>3: run(*sys.argv[1:4])
    else:
        with tempfile.TemporaryDirectory() as d: run(*sys.argv[1:3],d)
