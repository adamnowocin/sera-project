"""Prepares the drawings of the four reference clips for a head that looks at the cursor: every eye is split into the opening, a movable iris and the lashes on top,
every drawing gets closed lids, and every pair of near drawings a grid of shifts that bends one into the other.
Usage: python3 gaze.py TURN_DIR DOWN_DIR LOOP_DIR LOW_DIR OUT.js [CHECK_DIR]   (all made by build.py CLIP DIR split, the last one then cleaned by wipe.py)"""
import base64, gzip, json, os, sys
from multiprocessing import get_context
import cv2, numpy as np
from scipy import ndimage as ni
import steps, vector
from vector import G, curves, disc, inpaint, lab

RY = 39.0; WHITE = np.array([244,249,248],np.float32); SKIN = np.array([202,225,253],np.float32)
# Drawings in the order the head passes through them. Numbers from 400 up belong to the third clip, which goes once around: left, up on the left, up,
# up on the right, right, front and back to the left; from 600 up to the fourth one: from the right down, along the bottom to the left, up and back in a low curve.
CHAINS = [
    [26,*range(401,472),26],                    # once around
    [451,*range(601,610),*range(612,633),26],   # the lower half: right, bottom, left; 610 and 611 hide one eye
    [632,*range(642,655),451],                  # the low curve from the left to the right
    [645,623],[648,620],[652,616],              # from the low curve straight down
    [462,648],[456,651],[453,653],              # from level to the low curve
    [463,70,426],[70,71,72,73,470],             # from the front and from the left to up
]
_back = lambda a,b: [*range(a,455,-1),651,*range(650,b-1,-1)]
TURNED = {(632,26): [26,*_back(471,632)][::-1], (462,648): [*range(462,452,-1),*range(653,647,-1)]}  # the fourth clip keeps the torso to the right, so here it turns too
MOVING = {72,73,631,632,642,643}                # fringe in thin strands, or right next to a level drawing with the torso turned the other way: only on the way
CLOSED = [27,58,56,216,241]                     # drawings with closed eyes
EDGES = [(a,b) for c in CHAINS for a,b in zip(c,c[1:])]; NODES = sorted({n for e in EDGES for n in e})
GAPS = {428:(868,932),429:(433,839),454:(561,926,565,948),462:(941,840),468:(893,936),470:(899,819)}  # wall seen between two locks, but drawn grey
def picture(n):
    im = cv2.imread(f'{sys.argv[1+n//200]}/drawings/{n%200:03d}.png'); at = GAPS.get(n,())
    for x,y in zip(at[::2],at[1::2]):
        s = np.s_[y-90:y+90,x-40:x+40]; q = im[s].astype(int); l = cv2.connectedComponents(((q.max(-1)>104)&(q[...,2]-q[...,0]<22)).astype(np.uint8),connectivity=4)[1]
        k = np.bincount(l[70:111,32:49].ravel())[1:].argmax()+1; hull = cv2.convexHull(np.argwhere(l==k)[:,::-1].astype(np.int32)); hit = cv2.dilate(cv2.fillPoly(np.zeros(l.shape,np.uint8),[hull],1),np.ones((3,3)))>0; im[s][hit] = im[y,1400]
    return im

def eye(A, m):
    """Finds one iris and the opening it moves in."""
    L,a,b = A[...,0],A[...,1],A[...,2]; ys,xs = np.where(m>0)
    lash = cv2.morphologyEx(((L<24)&(b>-3)).astype(np.uint8),cv2.MORPH_OPEN,disc(2))>0
    near = cv2.dilate(m,disc(12))>0; blue = cv2.morphologyEx(m,cv2.MORPH_CLOSE,disc(7))>0
    q = cv2.morphologyEx((blue|(near&(L<44)&(b<-1)&~lash)).astype(np.uint8),cv2.MORPH_CLOSE,disc(7))
    n,l,st,_ = cv2.connectedComponentsWithStats(cv2.morphologyEx(q,cv2.MORPH_OPEN,disc(4)))
    if n<2: return None
    q = l==1+st[1:,4].argmax(); yy,xx = np.where(q)
    if len(yy)<700: return None
    rows = np.array([(y,xx[yy==y].min(),xx[yy==y].max()) for y in np.unique(yy)]); w = rows[:,2]-rows[:,1]; mid = rows[w>.9*w.max()]
    cx = float((mid[:,1]+mid[:,2]).mean()/2); rx = float(w.max()/2+.5); cy = float(yy.max()-RY)
    white = (L>58)&(((abs(b)<9.5)&(a<3.2))|((abs(b)<8.5)&(a<8.5))); near = cv2.dilate(q.astype(np.uint8),disc(60))>0
    def opening(o):
        o = cv2.morphologyEx(cv2.morphologyEx((o&near).astype(np.uint8),cv2.MORPH_OPEN,disc(2)),cv2.MORPH_CLOSE,disc(4)); n,l,_,_ = cv2.connectedComponentsWithStats(o); k = np.bincount(l[q],minlength=n); k[0]=0; return ni.binary_fill_holes(l==k.argmax())
    o = white|q|((L>40)&(b<-3)); full,o = o,opening(o)
    top = np.s_[max(int(cy-20),0):int(cy)]; side = 1 if (L[top][:,int(cx+8):int(cx+rx-4)]>93).sum()>=(L[top][:,int(cx-rx+4):int(cx-8)]>93).sum() else -1
    # Dark crumbs inside the opening and thin stubs under the lashes belong to the old iris, not to the lashes.
    n,l,st,_ = cv2.connectedComponentsWithStats((L<45).astype(np.uint8)); inside = np.bincount(l[cv2.dilate(o.astype(np.uint8),disc(2))>0],minlength=n); crumb = (inside>.9*st[:,4])&(st[:,4]<500); crumb[0] = False; crumb = crumb[l]
    yy,xx = np.indices(L.shape); dark = L<42; body = cv2.morphologyEx((dark&(b>-6)).astype(np.uint8),cv2.MORPH_OPEN,disc(4))>0; crumb |= (((xx-cx)/(rx+5))**2+((yy-cy)/(RY+5))**2<1)&dark&~body&np.maximum.accumulate(body&near,0)&~np.maximum.accumulate((body&(yy<cy+15))[::-1],0)[::-1]; o = opening(full|crumb)
    return dict(cx=cx,cy=cy,rx=rx,ry=RY,side=side), q, o|crumb, lash&~crumb, crumb

def clean(base, o, A):
    """One even white: divides the lid's shadow away, and with it the soft edge towards the lashes."""
    r = (cv2.dilate(o.astype(np.uint8),disc(4))>0)&(A[...,2]<9)&(A[...,1]<9); v = base*(o&(base.min(-1)>120))[...,None]; v = cv2.dilate(v,disc(5)); v = np.where(v>120,v,WHITE); v = np.stack([cv2.blur(v[...,c],(3,3)) for c in range(3)],-1); a = np.clip(G(r,.7),0,1)[...,None]
    return base*(1-a)+np.minimum(base*WHITE/v,WHITE)*a

def lids(A):
    """Boxes of the two upper lash lines, left to right."""
    m = cv2.morphologyEx(((A[...,0]<20)&(A[...,2]>-3)&(A[...,1]>-1)).astype(np.uint8),cv2.MORPH_OPEN,disc(3)); n,l,st,_ = cv2.connectedComponentsWithStats(cv2.dilate(m,disc(4)))
    k = [i for i in 1+st[1:,4].argsort()[::-1] if st[i,2]>1.3*st[i,3] and 380<st[i,1]<800][:2]
    return sorted([st[i,:4].tolist()+[l==i] for i in k],key=lambda b:b[0])

def blink(im, A, eyes, openings, lash):
    """The same drawing with the eyes painted over, the lash lines of the closest closed drawing (1 = no ink), and the hair over them."""
    out = im.astype(np.float32); ink = np.ones_like(out); B,src = min(((lab(q),q.astype(np.float32)) for q in map(picture,CLOSED)),key=lambda q: abs(np.mean([b[0]+b[2]/2 for b in lids(q[0])])-np.mean([e['cx'] for e in eyes]))+.7*abs(np.mean([b[1] for b in lids(q[0])])-np.mean([e['cy'] for e in eyes])))
    n,l,st,_ = cv2.connectedComponentsWithStats(cv2.morphologyEx(((A[...,2]<-4)&(A[...,0]<45)&~(cv2.dilate(vector.irises(A),disc(9))>0)).astype(np.uint8),cv2.MORPH_OPEN,disc(2)))
    hair = cv2.dilate(np.r_[False,st[1:,4]>600][l].astype(np.uint8),disc(3))>0
    far = cv2.dilate(((B[...,2]<-5)&(B[...,0]<40)).astype(np.uint8),disc(4))>0; n,l,_,_ = cv2.connectedComponentsWithStats(lash.astype(np.uint8)); boxes = []
    for o,(u,v,p,q,_) in zip(openings,lids(B)):
        ys,xs = np.where(o); near = np.zeros_like(o); near[max(ys.min()-34,0):ys.max()+16,max(xs.min()-40,0):xs.max()+40] = 1
        k = np.unique(l[(cv2.dilate(o.astype(np.uint8),disc(6))>0)&near]); m = (o|(np.isin(l,k[k>0])&near)).astype(np.uint8); mx = np.where(m)[1]
        a = G(((cv2.dilate(m,disc(3))>0)&~hair)|((cv2.dilate(m,disc(7))>0)&(A[...,0]<80)&~hair&near),.8)[...,None]; out = out*(1-a)+SKIN*a
        x,w = mx.min(),mx.max()-mx.min(); T = np.float32([[w/p,0,x-u*w/p],[0,1,ys.max()-12-(v+q/2)]]); cut = np.ones_like(src); r = np.s_[v-1:v+q+8,u-6:u+p+6]; cut[r] = np.minimum(src[r]/SKIN,1); cut[far] = 1
        cut = cv2.warpAffine(cut,T,(1440,1440),flags=cv2.INTER_CUBIC,borderValue=(1,1,1)).clip(0,1); ink *= cut
    L = G(lab(out.round().clip(0,255).astype(np.uint8))[...,0],.7); n,l,st,_ = cv2.connectedComponentsWithStats((L<cv2.medianBlur(L.astype(np.float32).round().astype(np.uint8),31)-5).astype(np.uint8)); spot = np.zeros(hair.shape,np.uint8)
    for o in openings:
        ys,xs = np.where(o); near = np.zeros_like(o); near[ys.min()-40:ys.max()+30,xs.min()-40:xs.max()+40] = 1; k = np.unique(l[near&(l>0)])
        for i in k:
            if st[i,4]>229 or max(st[i,2:4])>33: continue
            x,y,w,h = st[i,:4]; r = np.s_[max(y-6,0):y+h+6,max(x-6,0):x+w+6]; own = (l[r]==i).astype(np.uint8); ring = (cv2.dilate(own,disc(5))>0)&(cv2.dilate((l[r]>0).astype(np.uint8),disc(1))==0)
            if ring.any() and (np.abs(out[r][ring]-SKIN).max(-1)<18).mean()>(.45 if L[r][own>0].min()<45 else .7): spot[r] |= own
    a = G(cv2.dilate(spot,disc(3)),.8)[...,None]; out = out*(1-a)+SKIN*a
    return out,ink,hair

def line(shut, o):
    """The lower edge of the closed lashes in 25 columns across the opening."""
    A = lab(shut); dark = (A[...,0]<34)&(A[...,2]>-7); xs = np.where(o.any(0))[0]; q = np.linspace(xs[0]+1,xs[-1]-1,25).round().astype(int); out = []
    for x in q:
        ys = np.where(o[:,x])[0]; y0,y1 = ys[0]-2,ys[-1]+10; n,l,st,_ = cv2.connectedComponentsWithStats(dark[y0:y1,x:x+1].astype(np.uint8)); out.append(y0+st[1+st[1:,3].argmax(),[1,3]].sum() if n>1 and st[1:,3].max()>2 else np.nan)
    out = np.array(out,float); ok = ~np.isnan(out); return ni.gaussian_filter1d(np.interp(q,q[ok],out[ok]) if ok.any() else np.full(25,np.where(o)[0].max()-8.),1.2,mode='nearest').round(1).tolist()

def box(o):
    ys,xs = np.where(o); return [int(xs.min()-46),int(ys.min()-44),int(xs.max()+47),int(ys.max()+36)]

def simple(s): return [p for p in (cv2.approxPolyDP(c[:,None].astype(np.float32),.3,True)[:,0] for c in s) if len(p)>2]

def split(j):
    cv2.setNumThreads(1); im = picture(j); A = lab(im); I = vector.irises(A); zone = cv2.dilate(I,disc(42))>0
    n,l,_,_ = cv2.connectedComponentsWithStats(cv2.dilate(I,disc(6))); eyes=[]; base = im.astype(np.float32); found = []
    for i in range(1,n):
        e = eye(A,((l==i)&(I>0)).astype(np.uint8))
        if e is None: continue
        d,q,o,lash,crumb = e; wipe = ((cv2.dilate(q.astype(np.uint8),disc(4))>0)&(o|(cv2.dilate(q.astype(np.uint8),disc(2))>0))&~lash)|((cv2.dilate(crumb.astype(np.uint8),disc(1))>0)&(o|~lash))
        good = o&~cv2.dilate(wipe.astype(np.uint8),disc(1)).astype(bool)&(A[...,0]>70); fill = np.stack([G(inpaint(im[...,c].astype(np.float32),good,2),2) for c in range(3)],-1)
        a = np.clip(G(wipe,.7),0,1)[...,None]; base = clean(base*(1-a)+fill*a,o,A)
        # The opening reaches under the lashes, so no light gap shows between the iris and the lash line.
        wide = o|((cv2.dilate(o.astype(np.uint8),disc(5))>0)&(A[...,0]<30))
        d['open'] = max(curves(G(wide,1.0)-.5,0,sig=1.2),key=len).round(1).ravel().tolist(); d['box'] = box(o); found.append(({k:(round(v,1) if isinstance(v,float) else v) for k,v in d.items()},o,lash))
    found.sort(key=lambda f:f[0]['cx']); eyes = [f[0] for f in found]
    fills,inks = vector.drawing(base.round().clip(0,255).astype(np.uint8),zone if eyes else None); pack = lambda L: [(c,q) for c,q in ((c,simple(s)) for c,s in L if s) if q]
    parts = [swept(pack([(c,s) for _,c,s in fills]),eyes),swept(pack(inks),eyes)]
    if len(eyes)!=2: return j,parts,eyes,None
    bare,ink,hair = blink(im,A,eyes,[f[1] for f in found],found[0][2]); shut = np.where(hair[...,None],bare,bare*ink).round().clip(0,255).astype(np.uint8); bare = bare.round().clip(0,255).astype(np.uint8)
    lash = G(1-ink.mean(-1),.6); n,l,st,_ = cv2.connectedComponentsWithStats((lash>.45).astype(np.uint8)); lash[~cv2.dilate(np.r_[False,st[1:,4]>120][l].astype(np.uint8),disc(2)).astype(bool)] = 0; dark = np.median((ink*SKIN)[lash>.8],0).round().astype(int)
    for e,f in zip(eyes,found):
        e['shut'] = line(shut,f[1])
        x0,y0,x1,y1 = e['box']; x0,y0,x1,y1 = x0-24,y0-24,x1+24,y1+24; part,line_ = vector.drawing(bare[y0:y1,x0:x1].copy(),np.zeros((y1-y0,x1-x0),bool)); put = lambda L: [(c,[p+[x0,y0] for p in s]) for c,s in pack(L)]
        e['lid'] = put([(c,s) for _,c,s in part]+line_); e['lash'] = put([(dark,curves(lash[y0:y1,x0:x1]-.5,0,sig=.6))]); e['hair'] = put([((0,0,0),curves(G(hair[y0:y1,x0:x1],.7)-.5,0,sig=.8))])
    return j,parts,eyes,shut

def swept(part, eyes):
    """Without the small marks that lie whole on an eye white."""
    O = [np.array(e['open'],np.float32).reshape(-1,1,2) for e in eyes]; out = []
    for c,s in part:
        s = [p for p in s if cv2.contourArea(p.astype(np.float32))>160 or not any(all(cv2.pointPolygonTest(o,(float(x),float(y)),True)>1 for x,y in p) for o in O)]
        if s: out.append((c,s))
    return out

def way(e):
    cv2.setNumThreads(1); return steps.turned([picture(n) for n in TURNED[e]]) if e in TURNED else steps.both([picture(n) for n in e])

def varint(v):
    v = np.where(v>=0,2*v,-2*v-1); out = bytearray()
    for n in v.tolist():
        while n>127: out.append(n&127|128); n >>= 7
        out.append(n)
    return bytes(out)

if __name__=='__main__':
    with get_context('spawn').Pool(4) as pool: ways = pool.map(way,EDGES,chunksize=1); R = pool.map(split,NODES,chunksize=1)
    meta,edges,data = {},[],b''
    def store(part):
        global data; out = []
        for c,s in part:
            out.append(['#%02x%02x%02x'%tuple(c[::-1]),[len(p) for p in s]])
            for p in s: data += varint(np.diff((p*8).round().astype(int),axis=0,prepend=0).ravel())
        return out
    for j,(fill,ink),eyes,shut in R:
        assert len(eyes)==2,(j,len(eyes)); m = meta[j] = {'at':len(data)}; m['fill'] = store(fill); m['ink'] = store(ink); m['stop'] = j not in MOVING
        for e in eyes: e['at'] = len(data); e.update({k:store(e[k]) for k in ('lid','lash','hair')})
        m['eyes'] = eyes; m['x'],m['y'] = [round(sum(e['box'][k]+e['box'][k+2] for e in eyes)/4,1) for k in (0,1)]
        if len(sys.argv)>6: os.makedirs(sys.argv[6],exist_ok=True); cv2.imwrite(f'{sys.argv[6]}/{j:03d}.png',shut)
    for (a,b),(F,B,far) in zip(EDGES,ways):
        at = []
        for g in (F,B): at.append(len(data)); data += varint(np.diff((g*4).round().astype(int),axis=1,prepend=0).ravel())
        edges.append([a,b,round(far,1),*at])
    z = gzip.compress(json.dumps({'drawings':meta,'edges':edges,'grid':steps.N},separators=(',',':')).encode()+b'\n'+data,9)
    open(sys.argv[5],'w').write('window.HEAD="'+base64.b64encode(z).decode()+'";\n'); print(len(NODES),'drawings',len(EDGES),'ways',round(len(data)/1e6,2),'MB raw',round(len(z)/1e6,2),'MB packed')
