"""A clean drawing as real curves. It is cut into patches along its real edges (a line of ink is a patch like any other), and a patch that changes its tone is a stack of thin bands.
trace(picture, ...) gives the shapes from the back to the front: (colour, curves)."""
import os, sys, heapq
from multiprocessing import get_context
import cv2, numpy as np
from skimage import measure, segmentation
from scipy import ndimage
from shapely.ops import unary_union
from scipy.spatial import cKDTree
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import fit, ink

disc = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*int(r)+1,)*2)
G = lambda a,s: cv2.GaussianBlur(a,(0,0),s)
grow = lambda m,r: cv2.dilate(m.astype(np.uint8),disc(r)).astype(bool)
# The dark tones apart from each other, as the eye sees them: ink beside dark hair.
OPEN = (255*(np.arange(256)/255)**.45).round().astype(np.uint8)
seen = lambda im: cv2.cvtColor(cv2.LUT(im,OPEN).astype(np.float32)/255,cv2.COLOR_BGR2LAB)

def crisp(im, n=4, area=5, reach=5):
    """Edges become steps, and a line keeps its way: every pixel goes to the darker or the lighter side, seen across the line it lies on (a coherence shock filter)."""
    im = im.astype(np.float32); k = cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3))
    for _ in range(n):
        g = cv2.GaussianBlur(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(0,0),1.); e = cv2.cornerEigenValsAndVecs(g/255,area,3); x,y = e[...,2],e[...,3]; xx,xy,yy = [cv2.Sobel(g,cv2.CV_32F,a,b,ksize=reach) for a,b in ((2,0),(1,1),(0,2))]
        up = (x*x*xx+2*x*y*xy+y*y*yy<0)[...,None]; im = np.where(up,cv2.dilate(im,k),cv2.erode(im,k))*.6+im*.4
    return im.round().clip(0,255).astype(np.uint8)

def filled(im, hole, wall):
    """The hole takes the colour of what lies around it, but never across a wall: what the lines close in stays on its side of them."""
    at = np.full(hole.shape,-1,np.int64); free = ~hole; at[free] = np.flatnonzero(free.ravel()); todo = np.flatnonzero((hole&~wall).ravel()); W = hole.shape[1]; flat = at.ravel(); y,x = np.divmod(todo,W); near = [(dy*W+dx,(y+dy>=0)&(y+dy<hole.shape[0])&(x+dx>=0)&(x+dx<W)) for dy,dx in ((0,1),(0,-1),(1,0),(-1,0),(1,1),(1,-1),(-1,1),(-1,-1))]; live = np.arange(len(todo)); ok = wall.ravel()
    for _ in range(40):
        got = np.full(len(live),-1,np.int64)
        for step,may in near: q = np.where(may[live],todo[live]+step,todo[live]); v = np.where(ok[q],-1,flat[q]); got = np.where(got<0,v,got)
        if not (got>=0).any(): break
        flat[todo[live[got>=0]]] = got[got>=0]; live = live[got<0]
    new = im.reshape(-1,*im.shape[2:])[np.maximum(flat,0)].reshape(im.shape); return nearest(new,at<0)

def level(im, wall, straight, long=240, full=17, reach=28):
    """The light along a straight line runs along it, with an even edge: beside every one of them each row of pixels takes its median over a stretch of it, up to where another line crosses. A shadow that crosses the line stays where it is."""
    out = nearest(im,wall).astype(np.float32); dark = wall.astype(np.float32); H,W = wall.shape; d = np.arange(-reach,reach+1,dtype=np.float32)
    for a,b in sorted(straight,key=lambda s: np.hypot(*(s[1]-s[0]))):
        n = np.hypot(*(b-a)); g = (b-a)/n; m = np.array([-g[1],g[0]]); s = np.arange(0,n+3,3,dtype=np.float32); x,y = [(a[i]+s[None]*g[i]+d[:,None]*m[i]).astype(np.float32) for i in (0,1)]; row = cv2.remap(out,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        ink_ = cv2.remap(dark,x,y,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)
        for side in (slice(0,reach),slice(reach,None)):
            c = (ink_[reach-15:reach-5] if side.start==0 else ink_[reach+6:reach+16]).mean(0); c = c>np.median(c)+.35; e = [0,*(np.flatnonzero(np.diff(c.astype(int)))+1),len(c)]
            for p,q in zip(e,e[1:]): row[side,p:q] = np.dstack([ndimage.median_filter(row[side,p:q,i],size=(1,min(long//3,q-p)|1),mode='nearest') for i in range(3)])
        (x0,x1),(y0,y1) = [(int(np.clip(min(a[i],b[i])-reach,0,q)),int(np.clip(max(a[i],b[i])+reach+1,0,q))) for i,q in enumerate((W,H))]
        if x1<=x0 or y1<=y0: continue
        X,Y = np.meshgrid(np.arange(x0,x1,dtype=np.float32)-a[0],np.arange(y0,y1,dtype=np.float32)-a[1]); u,v = X*g[0]+Y*g[1],X*m[0]+Y*m[1]; w = (np.clip((reach-np.abs(v))/(reach-full),0,1)*((u>=0)&(u<=n)))[...,None]; new = cv2.remap(row,(u/3).astype(np.float32),(v+reach).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); q = np.s_[y0:y1,x0:x1]; out[q] = out[q]*(1-w)+new*w
    return out.round().clip(0,255).astype(np.uint8)

def nearest(im, hole):
    """The hole takes the colour of the nearest pixel outside it, so patches meet in the middle of a line."""
    lab = cv2.distanceTransformWithLabels(hole.astype(np.uint8),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)[1]; free = np.flatnonzero(~hole.ravel()); at = np.zeros(lab.max()+1,np.int64); at[lab.ravel()[free]] = free
    return im.reshape(-1,*im.shape[2:])[at[lab]]

def inside(lab, r):
    """Where all pixels within r lie in the same patch."""
    a = lab.astype(np.float32); k = disc(r); return (cv2.dilate(a,k)==cv2.erode(a,k))&(lab>0)

def parts(q):
    """The connected pieces of every colour, numbered from 1."""
    return measure.label(q,background=-1,connectivity=1).astype(np.int32)

def palette(im, tones):
    cv2.setRNGSeed(1); v = seen(im).reshape(-1,3); return cv2.kmeans(v[np.random.default_rng(1).integers(0,len(v),80000)],tones,None,(3,30,.3),2,cv2.KMEANS_PP_CENTERS)[2]

def pieces(im, tones, thin, speck, contrast, apart, hue=1e3):
    """The patches of the picture: pieces of one colour, put together wherever there is no real edge between them. tones: how many colours to look for, or the palette itself. hue: how far apart two parts of one patch may be when their lightness does not count."""
    v = seen(im); H,W = v.shape[:2]; c = palette(im,tones) if np.isscalar(tones) else np.array(tones,np.float32)
    g = np.arange(0,256,4,dtype=np.uint8)+2; cube = np.stack(np.meshgrid(g,g,g,indexing='ij'),-1).reshape(1,-1,3); table = cKDTree(c).query(seen(cube)[0])[1].astype(np.int32); i = im.astype(np.int32)>>2; lab = table[(i[...,0]<<12)|(i[...,1]<<6)|i[...,2]]
    # What lies half-way up an edge is no tone of its own: it belongs to one of the two sides.
    g = v[...,0]; k = disc(thin); low,high = cv2.erode(g,k),cv2.dilate(g,k); r = high-low; lab = parts(nearest(lab,(r>5)&(g>low+.2*r)&(g<high-.2*r)))
    lab = parts(nearest(lab,np.bincount(lab.ravel())[lab]<6))
    core = inside(lab,thin); same = (nearest(lab,~core)==lab)&(cv2.distanceTransform((~core).astype(np.uint8),cv2.DIST_L2,5)<4); deep = np.where(same[...,None],nearest(v,~core),v); n = int(lab.max())+1; A,B,D = [],[],[]
    for a,b,p,q in ((lab[:,1:],lab[:,:-1],deep[:,1:],deep[:,:-1]),(lab[1:],lab[:-1],deep[1:],deep[:-1])):
        m = a!=b; x,y = a[m],b[m]; A.append(np.minimum(x,y)); B.append(np.maximum(x,y)); D.append(np.linalg.norm(p[m]-q[m],axis=-1))
    A,B,D = map(np.concatenate,(A,B,D)); key,at = np.unique(A.astype(np.int64)*n+B,return_inverse=True); length = np.bincount(at).astype(float); total = np.bincount(at,np.minimum(D,30)); links = [{} for _ in range(n)]
    for k,l,t in zip(key.tolist(),length.tolist(),total.tolist()): a,b = divmod(k,n); links[a][b] = links[b][a] = (l,t)
    heap = [(t/l,k//n,k%n) for k,l,t in zip(key.tolist(),length.tolist(),total.tolist())]; heapq.heapify(heap); own = list(range(n)); many = np.maximum(np.bincount(lab.ravel(),minlength=n),1).astype(float); mean = np.stack([np.bincount(lab.ravel(),v[...,i].ravel(),n) for i in range(3)],1)/many[:,None]
    while heap and heap[0][0]<contrast:
        w,a,b = heapq.heappop(heap); e = links[a].get(b) if links[a] is not None and links[b] is not None else None
        if not e or abs(e[1]/e[0]-w)>1e-9: continue
        if len(links[a])<len(links[b]): a,b = b,a
        if min(many[a],many[b])>speck and (((mean[a]-mean[b])**2).sum()>apart*apart or ((mean[a]-mean[b])[1:]**2).sum()>hue*hue): continue
        own[b] = a; mean[a] = (mean[a]*many[a]+mean[b]*many[b])/(many[a]+many[b]); many[a] += many[b]
        for c_,(l,t) in links[b].items():
            links[c_].pop(b)
            if c_==a: continue
            m = links[a].get(c_,(0,0)); m = (m[0]+l,m[1]+t); links[a][c_] = links[c_][a] = m; heapq.heappush(heap,(m[1]/m[0],min(a,c_),max(a,c_)))
        links[b] = None
    for i in range(n):
        r = i
        while own[r]!=r: r = own[r]
        own[i] = r
    # What is too small, or no more than the soft side of an edge, belongs to the patch beside it; a thin line is darker (or lighter) than both its sides.
    lab = np.array(own,np.int32)[lab]; k = disc(4); line = np.maximum(cv2.morphologyEx(g,cv2.MORPH_CLOSE,k)-g,g-cv2.morphologyEx(g,cv2.MORPH_OPEN,k))>9; size = np.bincount(lab.ravel(),(inside(lab,thin)|line).ravel(),n); lab = nearest(lab,size[lab]<speck*.5); return segmentation.relabel_sequential(lab)[0].astype(np.int32)

def loops(f, level, least):
    out = []
    for c in measure.find_contours(np.pad(f,1,constant_values=min(-1.,float(f.min()))),level):
        c = c[:,::-1]-1
        if len(c)>4 and abs(fit.area(c))>=least: out.append(c)
    return out

shape = lambda cs, at, o: [((ink.loop if o.get('even') else lambda c: fit.outline(c,o['tol']))(c)+at+.5)*o['k'] for c in cs]

def weight(f, own, s):
    """The pixels that show the colour of a patch: not the faint end of a line that fell to it, nor the edge of its neighbour."""
    a = own.astype(np.float32)
    for _ in range(2): den = np.maximum(G(a,s),1e-4); mean = np.dstack([G(f[...,i]*a,s) for i in range(3)])/den[...,None]; a = (own&(np.abs(f-mean).max(-1)<14)).astype(np.float32)
    return a if a.sum()>own.sum()*.3 else own.astype(np.float32)

def ramp(f, w, x0, y0, o):
    """One colour, or one straight change from a colour to another, by no more than most: (x, y, x, y, colour, colour)."""
    y,x = np.nonzero(w); k = np.random.default_rng(1).permutation(len(x))[:6000]; p = np.stack([x[k],y[k]],1).astype(float); c = f[y[k],x[k]].astype(float); mid = p.mean(0); mean = np.median(c,0)
    if len(k)<400 or o.get('flat'): return mean
    J = np.linalg.lstsq(p-mid,c-c.mean(0),rcond=None)[0].T; d = np.linalg.svd(J@np.linalg.cholesky(np.cov((p-mid).T)+np.eye(2)))[0][:,0]@J; n = np.linalg.norm(d)
    if n<1e-9: return mean
    d /= n; t = (p-mid)@d; lo,hi = np.percentile(t,(3,97)); a,b = [np.median(c[(t<=lo+(hi-lo)*.15) if e==0 else (t>=hi-(hi-lo)*.15)],0) for e in (0,1)]
    if not 5<=np.abs(a-b).max()<=o.get('most',255): return mean
    q = [(mid+d*v+(x0,y0)+.5)*o['k'] for v in (lo,hi)]; return (*q[0],*q[1],a,b)

def off(c, val, own, x0, y0, o):
    """How far the patch is from that one colour or change, on average."""
    if len(c)==3: return float(np.abs(val[own]-c).mean())
    y,x = np.nonzero(own); a,b = np.array(c[:2]),np.array(c[2:4]); p = (np.stack([x+x0,y+y0],1)+.5)*o['k']-a; t = np.clip(p@(b-a)/((b-a)**2).sum(),0,1)[:,None]; return float(np.abs(val[own]-(c[4]*(1-t)+c[5]*t)).mean())

def flat(x0, y0, f, own, over, o):
    """A patch in one plain colour: the middle one of its pixels, away from its edge."""
    l,t,w,h = cv2.boundingRect(over.astype(np.uint8)); at = np.s_[max(0,t-8):t+h+8,max(0,l-8):l+w+8]; f,own,over = f[at],own[at],over[at]; x0,y0 = x0+at[1].start,y0+at[0].start; d = cv2.distanceTransform(own.astype(np.uint8),cv2.DIST_L2,5)
    if not own.any(): return []
    edge = G(over.astype(np.float32),float(np.clip(4*d[own].mean()*o.get('soft',.25),.6,o['round'])))-.5; y,x = np.nonzero(d>min(6,.6*d.max())); k = np.random.default_rng(1).permutation(len(x))[:6000]; cs = loops(edge,0,o['speck']*.3); return [(np.median(f[y[k],x[k]].astype(float),0),shape(cs,(x0,y0),o))] if cs else []

def patch(q):
    x0,y0,f,own,over,o,ink_ = (*q,None)[:7]
    if o['plain'] and o.get('flat'): return flat(x0,y0,f,own,over,o)
    f = f.astype(np.float32); wide = 4*cv2.distanceTransform(own.astype(np.uint8),cv2.DIST_L2,5)[own].mean(); m = over.astype(np.float32); edge = G(m,float(np.clip(wide*o.get('soft',.25),.6,o['round']))); edge = (edge if ink_ is None else edge+(G(m,.8)-edge)*(ink_/np.float32(255)))-.5; s = float(np.clip(own.sum()**.5/20,o['calm'],14)); w = weight(f,own,max(s,6.))
    den = G(w,s); val = np.dstack([G(f[...,i]*w,s) for i in range(3)])/np.maximum(den,1e-4)[...,None]
    if (den<1e-3).any(): val = nearest(val,den<1e-3)
    c = ramp(f,w,x0,y0,o); p = val[own]
    if o['plain'] or len(p)<2500 or off(c,val,own,x0,y0,o)<2.5:
        cs = loops(edge,0,o['speck']*.3); return [(c,shape(cs,(x0,y0),o))] if cs else []
    mean = p.mean(0); d = p-mean; e = np.linalg.eigh(d.T@d/len(p)+np.eye(3)*1e-6)[1][:,-1]; e = e*np.sign(e.sum() or 1); t = (val-mean)@e; v = t[own]; lo,hi = np.percentile(v,(1,99)); n = int(np.clip((hi-lo)/o['step'],1,60)); step = (hi-lo)/n; pick = np.clip(np.floor((v-lo)/max(step,1e-6)),0,n-1).astype(int); out = []
    for i in range(n):
        cs = loops(edge if i==0 else np.minimum(edge,(t-(lo+i*step))/(3*max(step,1))),0,o['speck']*(4 if i else .3))
        if cs and (pick==i).any(): out.append((p[pick==i].mean(0),shape(cs,(x0,y0),o)))
    return out

def broad(m, least=2.6):
    """The parts of a mask that are more than a hair wide."""
    l,t,w,h = cv2.boundingRect(m.astype(np.uint8)); out = np.zeros_like(m)
    if not w: return out
    at = np.s_[max(0,t-1):t+h+1,max(0,l-1):l+w+1]; c = measure.label(m[at],connectivity=1); some = np.zeros(c.max()+1,bool); some[c[cv2.distanceTransform(m[at].astype(np.uint8),cv2.DIST_L2,5)>least]] = True; some[0] = False; out[at] = some[c]; return out

def cel(im, paper, round_=(), loose=(), tones=48, smooth=12., speck=80., apart=14., under=5, small=False, rim=None):
    """A drawing the way a cel is made: the plain colour of everything the lines close in, the shadows and lights on it as shapes of their own, and the lines on top as strokes. small: for a picture that is small itself, where one field holds hundreds of tones. rim: the edge of the figure, for one in motion (ink.regained, ink.cells). Three lists of shapes."""
    f = crisp(im)
    for _ in range(2): f = cv2.bilateralFilter(f,9,smooth,4)
    f = np.where(paper[...,None],np.uint8([90,220,90]),f); lab = pieces(f,tones,1,speck,4.,apart,1e3 if rim is None else 3.3); share = np.bincount(lab.ravel(),paper.ravel())/np.maximum(np.bincount(lab.ravel()),1); lab = segmentation.relabel_sequential(np.where(paper,0,nearest(lab,paper|(share[lab]>.5))))[0].astype(np.int32)
    line = ink.find(seen(f)[...,0],lab,grow)
    if rim is not None: rough = ink.regained(f,seen(f)[...,0],line,lab,grow); line = ink.exact(rough,G(seen(im)[...,0].astype(np.float32),.8),nearest,grow)&~paper; lab = np.where(rough&~line,nearest(lab,rough),lab)
    drawn = ink.strokes(im,line,round_=round_,loose=loose,ovals=rim is not None,broad=rim is not None); full = nearest(lab,line); H,W = lab.shape
    # The colour ends in the middle of the line as it is drawn; what is left on its wrong side is no wider than a hair.
    new = ink.cover((H,W),drawn); near = grow(line,3)
    for side in (~paper&~new,paper&~new): new |= side&~broad(side)&near
    room = nearest(np.where(new|paper,0,measure.label(~paper&~new,connectivity=1)).astype(np.int32),new); line |= new; full = np.where(full==0,nearest(full,full==0),full)
    o = dict(plain=True,even=True,round=1.6,calm=3.,step=7.,speck=speck,tol=.9,k=1,under=under,flat=rim is not None); n = int(lab.max())+1; at = {r.label:r.bbox for r in measure.regionprops(room)}; base,shade = [],[]; whose = [[],[]]
    for r,(a,b,c,d) in at.items():
        s = np.s_[max(0,a-8):min(H,c+8),max(0,b-8):min(W,d+8)]; y0,x0 = s[0].start,s[1].start; here = room[s]==r; own = lab[s]; seen_ = np.bincount(own[here&~line[s]],minlength=n); kinds = [k for k in np.argsort(-seen_,kind='stable') if k and seen_[k]]
        deep = cv2.distanceTransform(here.astype(np.uint8),cv2.DIST_L2,5)
        if deep.max()<4 or not kinds: base.append((x0,y0,im[s],deep>.6*deep.max(),here,o)); whose[0].append(r); continue
        base.append((x0,y0,im[s],(own==kinds[0])&here&~line[s],here,o)); whose[0].append(r); rest = here&(full[s]!=kinds[0])
        for k in kinds[1:]:
            mine = here&(full[s]==k)
            if small: l,t,w,h = cv2.boundingRect(mine.astype(np.uint8)); z = np.s_[max(0,t-4):t+h+4,max(0,l-4):l+w+4]; mine[z] = broad(mine[z])
            else: mine = broad(mine)
            rest &= ~mine
            if not mine.any(): continue
            job = [im[s],(own==k)&mine&~line[s],mine|grow(mine,under)&rest|grow(mine,1.5)&here]; dx = dy = 0
            if not job[1].any(): continue
            if small: l,t,w,h = cv2.boundingRect(job[2].astype(np.uint8)); dx,dy = max(0,l-24),max(0,t-24); job = [v[dy:t+h+24,dx:l+w+24].copy() for v in job]
            shade.append((x0+dx,y0+dy,*job,o)); whose[1].append(r)
    with get_context("fork").Pool(os.cpu_count() or 1) as p: base,shade = [list(zip(w,p.imap(patch,j,chunksize=8))) for w,j in zip(whose,(base,shade))]
    area,black = ink.cells(np.where(new,0,room),drawn,rim=rim); area = [q for q in area if paper[q[2]].mean()<=.5]; kind = {r:l[0] for r,l in base if l}; shape_ = lambda k,g: ink.drawn(ink.solid(k).intersection(g)); more,base = [],[(np.median(im[black_],0).astype(float),ink.drawn(unary_union([black,*[q[0] for q in area]]).buffer(-.7))) for black_ in [line&~paper]]
    for g,ids,at_ in area:
        ids = [r for r in ids if r in kind]; base.append((kind[ids[0]][0] if ids else np.median(im[at_],0).astype(float),ink.drawn(g))); more += [(kind[r][0],o) for r in ids[1:] for o in [shape_(kind[r][1],g)] if o]
    shade = more+[(c,o) for r,l in shade for g,ids,_ in area if r in ids for c,k in l for o in [shape_(k,g)] if o]
    print(len(base),'colours',len(shade),'shadows and lights',len(drawn),'strokes',flush=True); return base,shade,drawn

def patches(im, lab, o, lines=None):
    """lab: the patches, 0 where there is none. Large patches lie below small ones, and each goes on a little under those above it. lines: where strokes will lie on top; there an edge keeps its corners."""
    n = lab.max()+1; size = np.bincount(lab.ravel(),minlength=n); order = np.zeros(n,int); rank = np.argsort(-size[1:],kind='stable')+1; order[rank] = np.arange(1,n); top = order[lab]; box = {r.label:r.bbox for r in measure.regionprops(lab)}; H,W = lab.shape; u = o['under']; jobs = []
    for r in rank:
        if not size[r]: continue
        a,b,c,d = box[r]; y0,x0,y1,x1 = max(0,a-u-3),max(0,b-u-3),min(H,c+u+3),min(W,d+u+3); at = np.s_[y0:y1,x0:x1]; own = lab[at]==r; jobs.append((x0,y0,im[at],own,grow(own,u)&(top[at]>=order[r]),o,None if lines is None else lines[at]))
    with get_context("fork").Pool(os.cpu_count() or 1) as p: return [s for l in p.imap(patch,jobs,chunksize=8) for s in l]

def trace(im, size=1, paper=None, tones=48, thin=1, contrast=4., apart=1e3, speck=40., calm=3., step=7., tol=.9, smooth=12., passes=2, sharp=(4,5), round_=1.6, under=5, plain=False):
    """im: size times larger than the picture the curves are for. paper: what is no drawing at all. contrast: how strong an edge has to be. apart: how far apart the colours of one patch may be. speck: the smallest patch. step: how far apart two bands of a tone are. plain: every patch is one shape in one colour (or one even change of it), as a cel is painted; otherwise bands stay where a light spreads."""
    f = crisp(im,*sharp)
    for _ in range(passes): f = cv2.bilateralFilter(f,9,smooth,4)
    if paper is not None: f = np.where(paper[...,None],np.uint8([90,220,90]),f)
    lab = pieces(f,tones,thin,speck,contrast,apart)
    if paper is not None:
        share = np.bincount(lab.ravel(),paper.ravel())/np.maximum(np.bincount(lab.ravel()),1); lab = segmentation.relabel_sequential(np.where(paper,0,nearest(lab,paper|(share[lab]>.5))))[0].astype(np.int32)
    s = patches(f,lab,dict(plain=plain,round=round_,calm=calm,step=step,speck=speck,tol=tol,k=1/size,under=under)); print(lab.max(),'patches',len(s),'shapes',flush=True); return s

def trimmed(m, whole):
    """Without the stubs that are left where an area was cut out of the lines."""
    lab = measure.label(m,connectivity=2); cut = np.unique(lab[grow(whole&~m,2)]); drop = np.zeros(lab.max()+1,bool)
    for r in measure.regionprops(lab): drop[r.label] = np.hypot(r.bbox[2]-r.bbox[0],r.bbox[3]-r.bbox[1])<34
    keep = np.zeros(len(drop),bool); keep[cut] = True; return m&~(drop&keep)[lab]

def straight(mids, least=110, give=1.6):
    """The middle lines that are straight, as their two ends."""
    out = []
    for c in mids:
        n = np.hypot(*(c[-1]-c[0])); g = (c[-1]-c[0])/max(n,1e-6)
        if n>least and np.abs((c-c[0])@np.array([-g[1],g[0]])).max()<give: out.append((c[0],c[-1]))
    return out

def scene(im, size=1., tones=96, speck=60., contrast=8., step=6., round_=4.5, under=7, tol=1.1, give=2.2, apart=(), over=(), fine=(), edges=()):
    """A room: the colours with their light and grain as patches, as if there were no lines at all, and every line on top as an even stroke. No patch goes on past a line. size: im is so much larger than the picture the shapes are for; the lines are read at full size. apart: areas of im whose lines are drawn by hand; edges: the straight ones among those, which other lines run up to; over: the shapes drawn there. fine: boxes in the picture where fainter edges count too, and how faint. Two lists of shapes."""
    line = ink.thin(G(seen(cv2.bilateralFilter(im,7,12,3))[...,0],.7)); auto = line.copy()
    for p in apart: auto &= cv2.fillPoly(np.zeros(line.shape,np.uint8),[np.rint(p).astype(np.int32)],1)==0
    auto = trimmed(auto,line); mids = []; drawn = [((*[v/size for v in c[:4]],*c[4:]) if len(c)>3 else c,[np.clip(q,0,im.shape[1::-1])/size for q in cs]) for c,cs in ink.strokes(im,auto,turn_=16,give=give,edges=edges,mids=mids)]
    h,w = [round(v/size) for v in im.shape[:2]]; im = cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA); hole = grow((cv2.resize(line.astype(np.float32),(w,h),interpolation=cv2.INTER_AREA)>.25)|ink.cover((h,w),drawn),1)
    if over: hole |= grow(ink.cover((h,w),over),3)
    wall = ink.cover((h,w),drawn+list(over)); f = filled(im,hole,wall); f = crisp(level(f,wall,[(a/size,b/size) for a,b in straight(mids)+list(edges)]),4,5)
    for _ in range(2): f = cv2.bilateralFilter(f,9,12.,4)
    f_ = np.where(hole[...,None],np.uint8([255,0,255]),f); lab = pieces(f_,tones,1,speck,contrast,1e3)
    for (x0,y0,x1,y1),c in fine:
        n = pieces(f_[y0:y1,x0:x1],tones,1,speck,c,1e3); whole = ~np.isin(n,np.unique(np.r_[n[0],n[-1],n[:,0],n[:,-1]])); lab[y0:y1,x0:x1][whole] = n[whole]+lab.max()
    if fine: lab = parts(lab)
    share = np.bincount(lab.ravel(),hole.ravel())/np.maximum(np.bincount(lab.ravel()),1); lab = segmentation.relabel_sequential(filled(lab,share[lab]>.5,wall))[0].astype(np.int32)
    s = patches(f,lab,dict(plain=False,round=round_,soft=.12,calm=3.,step=step,speck=speck,tol=tol,k=1,under=under),G(grow(wall,1).astype(np.uint8)*255,1.)); print(lab.max(),'patches',len(s),'shapes',len(drawn),'strokes',flush=True); return s,drawn

def pack(shapes, unit=10):
    """The shapes as text: (colour or gradient, SVG path in whole numbers, box). unit: parts of a pixel."""
    out = []; name = lambda v: '#%02x%02x%02x'%tuple(int(np.clip(round(float(c)),0,255)) for c in v[::-1])
    for rgb,curves in shapes:
        curves = [c for c in curves if len(c)]
        if not curves: continue
        d = ''; lo,hi = [],[]
        for c in curves:
            q = np.rint(c*unit).astype(int); x,y = q[0,0]; d += f'M{x} {y}c'; row = []; lo.append(q.min((0,1))); hi.append(q.max((0,1)))
            for b in q: row += [f'{int(px-x)},{int(py-y)}' for px,py in b[1:]]; x,y = b[3]
            d += ' '.join(row)+'z'
        out.append([name(rgb) if len(rgb)==3 else [*[int(round(v*unit)) for v in rgb[:4]],name(rgb[4]),name(rgb[5])],d,*np.min(lo,0).tolist(),*np.max(hi,0).tolist()])
    return out

def write(packed, w, h, path, unit=10, more=''):
    """The packed shapes as an SVG file. more: what lies on top, in pixels."""
    body,ramps = [],[]
    for fill,d,*_ in packed:
        if not isinstance(fill,str): ramps.append('<linearGradient id="r%d" gradientUnits="userSpaceOnUse" x1="%d" y1="%d" x2="%d" y2="%d"><stop stop-color="%s"/><stop offset="1" stop-color="%s"/></linearGradient>'%(len(ramps),*fill)); fill = f'url(#r{len(ramps)-1})'
        body.append(f'<path fill="{fill}" d="{d}"/>')
    open(path,'w').write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {round(w*unit)} {round(h*unit)}" fill-rule="evenodd">\n'+(f'<defs>{"".join(ramps)}</defs>\n' if ramps else '')+'\n'.join(body)+(f'\n<g transform="scale({unit})">\n{more}</g>' if more else '')+'\n</svg>\n')
