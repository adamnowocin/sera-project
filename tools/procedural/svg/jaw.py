"""The jaw of the head that looks at the cursor as one even stroke of one colour, so that her face never grows into her collar.
Other lines reach the jaw only from below, so its curve is read from the film on the side of the face, and what the old line leaves behind takes the colour next to it.
jaw.py HEAD.js T1 T4 T5 T6 OUT.js [CHECK.png N ...]    head.js of head.py in and out, about half a minute; CHECK.png shows the drawings N (film, before, after)"""
import base64, gzip, json, os, re, sys
from concurrent.futures import ProcessPoolExecutor
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE,f'{HERE}/../film']; sys.dont_write_bytecode = True
from scipy import ndimage
from shapely.geometry import Polygon
from shapely.ops import unary_union
import head, trace

S,NEAR,UNIT,REACH,CAST = 4,26,10,8,60            # pixels of the masks in one of the frame; the margin around the jaw; parts of a pixel in the curves; how deep the band under the jaw is drawn anew; how far down her chin casts its shadow
INK = head.INK
FLESH = ['#dea290','#dda290','#ffe1c7','#eeb8a2','#b77a71']
LOCKS = ['#3c4050','#3b4051','#222838','#6b7188']

def at(g, p): return cv2.remap(g,np.float32(p[...,0]).reshape(1,-1),np.float32(p[...,1]).reshape(1,-1),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE).reshape(p.shape[:-1])

def edge(g, p, n, back=5., out=16.):
    """Where the line begins along the normal n of p, seen from the face, and how wide it is."""
    r = np.arange(-back,out,.25); v = at(g,p+r[:,None]*n); k = int(np.argmax(v<70))
    if not v[k]<70: return None
    top = v[:k+1].max() if k else 0
    if top<130: return None
    m = (top+v[k:k+12].min())/2; i = k-int(np.argmax(v[k::-1]>m)); a = r[i]+(v[i]-m)/(v[i]-v[i+1])*.25
    q = v[k:]; j = int(np.argmax(q>85)) if (q>85).any() else len(q)-1; return a,r[k+j]-a,top

def walk(g, p, t, far=420):
    """From the tip of the chin along the line, one pixel at a time, until hair comes over it or it ends."""
    out = []; p,t = np.float64(p),np.float64(t)
    for _ in range(far):
        n = np.array([-t[1],t[0]]) if t[0]>0 else np.array([t[1],-t[0]]); n = n if len(out) or n[1]>0 else -n
        if out and n@out[-1][1]<0: n = -n
        e = edge(g,p,n)
        if not e or abs(e[0])>2.5 or (out and e[2]<out[-1][4]-60): break
        q = p+e[0]*n; out.append((q,n,e[1],t,e[2]))
        if len(out)>6: d = out[-1][0]-out[-7][0]; d = d/np.hypot(*d); turn = np.degrees(np.arccos(np.clip(d@t,-1,1))); t = d if turn<14 else t
        if len(out)>16:
            a,b = out[-1][0]-out[-6][0],out[-11][0]-out[-16][0]
            if np.degrees(np.arccos(np.clip(a@b/np.hypot(*a)/np.hypot(*b),-1,1)))>42: out = out[:-12]; break
        p = q+t
    return out

def tip(im, eyes):
    """The lowest point of her lit face."""
    x,y = np.mean([[e['cx'],e['cy']] for e in eyes],0); lit = (np.abs(np.int32(im)-np.int32([204,224,252])).max(-1)<20).astype(np.uint8); lit[:int(y)] = 0
    lit = cv2.erode(lit,np.ones((3,3),np.uint8)); n,l,st,_ = cv2.connectedComponentsWithStats(lit,connectivity=4); k = np.bincount(l[int(y)+40:int(y)+120,int(x)-60:int(x)+60].ravel(),minlength=n)[1:].argmax()+1
    b = st[k,1]+st[k,3]-1; xs = np.flatnonzero(l[b]==k); return np.array([xs.mean(),b])

def curve(im, eyes):
    """The inner edge of the jaw from her right to her left, the normals out of the face and the width of the line; nothing when no line closes the chin."""
    g = cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.float32); p = tip(im,eyes); e = edge(g,p,np.array([0.,1.]))
    if not e or abs(e[0])>4 or e[1]>14: return None
    p = p+[0,e[0]]; a,b = walk(g,p,[-1,0]),walk(g,p,[1,0]); q = a[::-1]+b[1:]
    if len(a)<30 or len(b)<30: return None
    xy = np.array([v[0] for v in q]); w = np.array([v[2] for v in q]); s = np.r_[0,np.cumsum(np.hypot(*np.diff(xy,axis=0).T))]; u = np.arange(0,s[-1],.5); xy = np.column_stack([np.interp(u,s,v) for v in xy.T]); w = np.interp(u,s,w)
    xy = ndimage.gaussian_filter1d(xy,7,axis=0,mode='nearest')[6:-6]; w = w[6:-6]
    w = .9*ndimage.gaussian_filter1d(ndimage.percentile_filter(w,30,121,mode='nearest'),30,mode='nearest').clip(4,8.5); t = np.gradient(xy,axis=0); t /= np.hypot(*t.T)[:,None]
    return xy,np.column_stack([-t[:,1],t[:,0]]),w

def raster(paths, x0, y0, w, h, top, ids=None):
    m = np.zeros((h,w),np.int32)
    for i,p in enumerate(paths): cv2.fillPoly(m,[np.rint(((v/UNIT+(0,top)-(x0,y0))*S-.5)*16).astype(np.int32) for v in head.curves(p)],i+1,shift=4)
    return m

def smooth(poly, top): return trace.pack([((0,0,0),[v-(0,top) for v in trace.ink.outlines(poly,.12)])],UNIT)[0][1]

def solid(rings):
    """Closed lines as one area: what an odd number of them encloses."""
    out = Polygon()
    for q in rings:
        if len(q)>3: g = Polygon(q); out = out.symmetric_difference(g if g.is_valid else g.buffer(0))
    return out

def text(g):
    """An area as polygons in the units of the drawing."""
    out = ''
    for q in getattr(g,'geoms',[g]):
        if q.geom_type!='Polygon' or q.is_empty: continue
        for c in (q.exterior,*q.interiors):
            v = np.rint(np.array(c.coords)[:-1]).astype(int); v = v[np.r_[True,(np.diff(v,axis=0)!=0).any(1)]]
            if len(v)>2: out += 'M'+' '.join(map(str,v[0]))+'l'+' '.join(f'{x},{y}' for x,y in np.diff(v,axis=0))+'z'
    return out

def turn(path, change):
    """The path with its area changed. Curves the change does not touch stay as they are, so that no hair of the old outline is left where the new one leaves it."""
    old,at,tell = [],{},'l' in path
    for run,q in zip(path.split('M')[1:],head.curves(path)):
        old.append(q)
        if not tell: word = run.split('c')[1].rstrip('z').replace(',',' ').replace('-',' -').split(); at.update({tuple(q[i*8]):(q[i*8:i*8+9],' '.join(f'{x},{y}' for x,y in zip(word[i*6:i*6+6:2],word[i*6+1:i*6+6:2]))) for i in range(len(word)//6)})
    out = ''; new = change(solid(old))
    for g in getattr(new,'geoms',[new]):
        if g.geom_type!='Polygon' or g.area<40: continue
        for c in (g.exterior,*g.interiors):
            p = np.array(c.coords)[:-1]
            if Polygon(p).area<40: continue
            if tell: out += text(Polygon(p)); continue
            same = lambda p,i: tuple(p[i]) in at and i+8<=len(p) and np.allclose(np.vstack([p,p[:1]])[i:i+9],at[tuple(p[i])][0],atol=1e-6) if i+9<=len(p)+1 else False
            hits = [np.array([same(v,i) for i in range(len(v))]) for v in (p,p[::-1])]; p,hit = (p,hits[0]) if hits[0].sum()>=hits[1].sum() else (p[::-1],hits[1])
            if hit.any(): k = int(np.argmax(hit)); p = np.roll(p,-k,0)
            x,y = np.rint(p[0]).astype(int); out += f'M{x} {y}c'; row = []; i = 0; full = np.vstack([p,p[:1]])
            while i<len(p):
                if same(p,i): row.append(at[tuple(p[i])][1]); i += 8
                else: i += 1; u,v = np.rint(full[i]).astype(int); row += [f'0,0 {u-x},{v-y} {u-x},{v-y}'] if (u,v)!=(x,y) else []
                x,y = np.rint(full[i]).astype(int)
            out += ' '.join(row)+'z'
    return out

def runs(row): return [(int(a),int(b)) for a,b in head.runs(row)] if row.any() else []

def stems(dark, ink):
    """The lines that leave the jaw, in the band below it (depth, place along the jaw): each goes on straight from where it enters the band up to the jaw. ok: the film has ink there too."""
    lines = []; D = REACH*4; m = np.zeros((D+1,dark.shape[1]),bool); I = np.arange(dark.shape[1]); d = np.arange(D+1)
    for a,b in runs(dark[D]):
        l = cv2.connectedComponents(dark[D:D+17].astype(np.uint8),connectivity=8)[1]; low = np.flatnonzero(l[-1]==l[0,(a+b)//2]); slope = 0
        if len(low): slope = ((a+b-1)/2-(low.min()+low.max())/2)/16
        elif b-a>24: continue
        mid,half = (a+b-1)/2+slope*(D-d),(b-a)/2+.9*np.maximum(0,2-d/4)
        t = np.abs(I-mid[:,None])<=half[:,None]; ok = ink[:D+1][t].mean()>.55 if t.any() else False; lines.append((mid,half,ok)); m |= t&ok
    return lines,m

def lengthen(xy, nor, wid, dark, hair, flesh, x0, y0):
    """The jaw led on over the old line up to the hair, and eased into it, so that no step is left where the film stops showing it."""
    R = np.arange(-5,13,.25); see = lambda g,p,n: g[tuple(np.int64(np.rint(((p+R[:,None]*n+.5-(x0,y0))*S-.5))).clip(0,(g.shape[1]-1,g.shape[0]-1)).T[::-1])]
    r = np.arange(1.5,5,.5); q = np.int64(np.rint((xy+nor*(wid+r[:,None])[...,None]+.5-(x0,y0))*S-.5)).clip(0,(hair.shape[1]-1,hair.shape[0]-1)); lock = ndimage.binary_closing(np.pad(hair[q[...,1],q[...,0]].mean(0)>.5,30,mode='edge'),np.ones(21))[30:-30]
    m = int(np.clip(xy[:,1].argmax(),60,len(xy)-60)); a = min(int(np.argmin(np.r_[lock,False])),m-50); b = min(int(np.argmin(np.r_[lock[::-1],False])),len(xy)-m-50); a,b = max(0,a-5),len(xy)-max(0,b-5); xy,nor,wid = xy[a:b],nor[a:b],wid[a:b]
    for _ in range(2):
        xy,nor,wid = xy[::-1],nor[::-1],wid[::-1]; p,n = xy[-1],nor[-1]; t = xy[-1]-xy[-13]; t = t/np.hypot(*t); at,w = 0.,wid[-1]; more = []
        for i in range(120):
            p = p+t*.5*(i>0); d,h,f = see(dark,p,n),see(hair,p,n),see(flesh,p,n); k = np.flatnonzero(d[1:]&f[:-1])+1; k = k[np.abs(R[k]-at)<(4 if not more else 1)] if len(k) else k
            if not len(k): break
            k = k[np.abs(R[k]-at).argmin()]; run = int(np.argmin(np.r_[d[k:],False]))/4
            if i and (h[max(0,k-8):k+int(run*4)+3].any() or run>w+3.5): break
            at,w = R[k],min(run,w+1) if not more else .8*w+.2*run; more.append((p+R[k]*n,w,R[k]))
        if not more: continue
        q,v,off = (np.array(c) for c in zip(*more)); q,v = q[1:],v[1:]; L = min(80,len(xy)//3); ease = np.linspace(0,1,L); ease = ease*ease*(3-2*ease); xy,wid = xy.copy(),wid.copy(); xy[-L:] += nor[-L:]*(ease*off[:4].mean())[:,None]; wid[-L:] += ease*(np.median(v[:8])-wid[-1]) if len(v) else 0
        if len(q)<3: t = np.gradient(xy,axis=0); t /= np.hypot(*t.T)[:,None]; nor = np.column_stack([-t[:,1],t[:,0]]); nor = nor if nor[len(nor)//2,1]>0 else -nor; continue
        g = q[-1]-q[-min(len(q),12)]; g = g/max(np.hypot(*g),1e-6); q = np.vstack([q,q[-1]+g*np.arange(.5,3,.5)[:,None]]); v = np.r_[v,np.full(5,v[-1])]; k = len(xy); xy = np.vstack([xy,q]); wid = np.r_[wid,v]; a = k-L-20
        xy[a:] = ndimage.gaussian_filter1d(xy,5,axis=0,mode='nearest')[a:]; wid[a:] = ndimage.gaussian_filter1d(wid,8,mode='nearest')[a:]; t = np.gradient(xy,axis=0); t /= np.hypot(*t.T)[:,None]; nor = np.column_stack([-t[:,1],t[:,0]]); nor = nor if nor[len(nor)//2,1]>0 else -nor
    return xy,nor,wid

def even(n, d, im):
    """The outline of a face whose chin no line closes: only its colour, the same as in the other drawings."""
    x,y = np.mean([[e['cx'],e['cy']] for e in d['eyes']],0); x0,y0,w,h = int(x)-260,int(y)-40,520,420; paths = [p for _,p in d['shapes']]; tone = np.array(['paper']+[c if isinstance(c,str) else c[4] for c,_ in d['shapes']]); seen = raster(paths,x0,y0,w*S,h*S,d['top']); shown = tone[seen]
    l = cv2.connectedComponents((shown=='#ffe1c7').astype(np.uint8),connectivity=4)[1]; k = np.bincount(l[60*S:200*S,180*S:340*S].ravel())[1:].argmax()+1; face = cv2.distanceTransform((l!=k).astype(np.uint8),cv2.DIST_L2,5)<16*S; other = cv2.dilate((~np.isin(shown,FLESH)&~is_dark(shown)).astype(np.uint8),head.disc(3))>0; done = 0; shapes = []
    for i,(c,p) in enumerate(d['shapes']):
        own = seen==i+1; hit = isinstance(c,str) and c!=INK and is_dark(np.array([c]))[0] and (own&face).sum()>900 and (own&other).sum()>100; shapes.append([INK if hit else c,p]); done += hit
    return n,seamless(dict(d,shapes=shapes)),(0.,0.,done,0)

def is_dark(shown): return np.isin(shown,[c for c in np.unique(shown) if c!='paper' and max(int(c[i:i+2],16) for i in (1,3,5))<80 and c not in LOCKS])

def seamless(d):
    """The neck cut a little shorter wherever its own skin goes on under it, so that no trace of the collar line it was cut along is left, and led on a little way under the head, so that nothing shines through between the two."""
    if not d['cut']['neck']: return d
    skin = unary_union([solid(head.curves(p)) for c,p in d['under'] or [] if isinstance(c,str) and c in FLESH]).buffer(-4); face = solid(head.curves(d['cut']['head']))
    return dict(d,cut=dict(d['cut'],neck=turn(d['cut']['neck'],lambda g: g.difference(g.boundary.intersection(skin).buffer(14)).union(g.buffer(9).intersection(face)))))

def redraw(job):
    n,d,films = job; cv2.setNumThreads(1); im = head.picture(int(n),films); c = curve(im,d['eyes'])
    if c is None: return even(n,d,im)
    xy,nor,wid = c; top = d['top']; D = REACH*4; x0,y0 = np.floor(xy.min(0)-NEAR-70).astype(int); w,h = (int(v)*S for v in np.ceil(xy.max(0)+NEAR+70-(x0,y0)))
    tone = np.array(['paper']+[c if isinstance(c,str) else c[4] for c,_ in d['shapes']]); shown = tone[raster([p for _,p in d['shapes']],x0,y0,w,h,top)]; shown[(shown=='paper')&(raster([d['rim']],x0,y0,w,h,top)>0)] = INK; dark,hair,flesh = is_dark(shown),np.isin(shown,LOCKS),np.isin(shown,FLESH)
    xy,nor,wid = lengthen(xy,nor,wid,dark,hair,flesh,x0,y0); k = len(xy); I = np.arange(k); zero = np.zeros(k)
    end = np.minimum(1,np.sqrt(np.minimum(I,I[::-1])/6+.15)); outer = xy+nor*(wid*end)[:,None]; lo,hi = np.vstack([xy,outer]).min(0),np.vstack([xy,outer]).max(0)

    def out(i, depth, base=wid): return (np.column_stack([np.interp(i,I,v) for v in xy.T])+np.column_stack([np.interp(i,I,v) for v in nor.T])*(np.interp(i,I,base)+np.asarray(depth,float))[:,None]+.5-(0,top))*UNIT
    def look(g, depth, base=wid): p = np.int64(np.rint((xy+nor*(base+np.reshape(depth,(-1,1) if np.ndim(depth)==1 else np.shape(depth)))[...,None]+.5-(x0,y0))*S-.5)).clip(0,(w-1,h-1)); return g[p[...,1],p[...,0]]
    def strip(a, b, near, far, base=wid): i = np.unique(np.r_[a:b:4,b-1]); near,far = (np.broadcast_to(v,k)[i] for v in (near,far)); return Polygon(np.vstack([out(i,near,base),out(i,far,base)[::-1]])).buffer(0)

    black = [INK,*np.unique(shown[dark])]; more = []
    film = cv2.cvtColor(cv2.warpAffine(im,np.float32([[S,0,-(x0-.5)*S-.5],[0,S,-(y0-.5)*S-.5]]),(w,h),flags=cv2.INTER_CUBIC),cv2.COLOR_BGR2GRAY); wide = cv2.dilate((film<95).astype(np.uint8),head.disc(4))>0

    R = np.arange(0,14,.25); dim = ~look(flesh,-R,zero); deep = np.where(dim[:8].any(0),8+np.argmin(dim[8:],0),0)/4.; deep[dim[8:].all(0)] = 0
    need = ndimage.binary_dilation(deep>0,iterations=6)&~ndimage.binary_dilation(look(hair,-R,zero).any(0),iterations=10); deep = ndimage.gaussian_filter1d(ndimage.maximum_filter1d(deep,13),4)+1; next_ = look(shown,(-deep-.5)[None],zero)[0]
    for a,b in runs(need):
        ok = np.flatnonzero(np.isin(next_[a:b],FLESH))
        if not len(ok): continue
        t = next_[a:b][ok[np.abs(np.arange(b-a)[:,None]-ok).argmin(1)]]
        for c in np.unique(t): more += [[str(c),text(strip(max(a,a+u-1),min(b,a+v+1),-deep,1.,zero))] for u,v in runs(t==c) if v-u>2]

    R = np.arange(0,REACH+4.3,.25); stale = dark&~wide; b_dark,b_ink,b_tone,b_hair = (look(g,R) for g in (dark&~stale,wide,np.where(stale,'',shown),hair))
    use = ~ndimage.binary_dilation(b_hair[:D+5].any(0),iterations=10); use[:16] = use[-16:] = False; clear = use.copy(); lines,m = stems(b_dark,b_ink)
    for mid,half,ok in lines:
        if not ok: use[max(0,int(mid.min()-half.max()-8)):max(0,int(mid.max()+half.max()+9))] = False
    lit = (b_tone[D]=='#ffe1c7')&(look(film,R[D:D+1])[0]<205); src = ~(b_dark[D]|b_hair[D]|lit|(b_tone[D]=='')); l = cv2.connectedComponents((~m&use).astype(np.uint8),connectivity=4)[1]; fills = []
    for q in range(1,l.max()+1):
        part = l==q; row = np.flatnonzero(part[D]&src)
        if not len(row): fills.append((None,part)); continue
        t = b_tone[D][row[np.abs(I[:,None]-row).argmin(1)]]; fills += [(c,part&(t==c)) for c in np.unique(t[part.any(0)])]
    paper,skin,under = Polygon(),Polygon(),Polygon()
    for c,part in sorted(fills,key=lambda v: v[0] is not None):
        if c is None and part.sum()<40: continue
        big = cv2.dilate(np.pad(part.astype(np.uint8),2),np.ones((3,5),np.uint8))[2:-2,2:-2].astype(bool)&use; rings = []
        for e in cv2.findContours(np.pad(big.astype(np.uint8),1),cv2.RETR_CCOMP,cv2.CHAIN_APPROX_NONE)[0]:
            e = cv2.approxPolyDP(e,.6,True)[:,0].astype(float)-1; e = np.vstack([np.linspace(a,b,max(2,int(np.abs(b-a).max()/6)+1))[:-1] for a,b in zip(e,np.roll(e,-1,0))]); rings.append(out(e[:,0],np.where(e[:,1]<=0,-2.,e[:,1]/4)))
        g = solid(rings)
        if c=='paper': paper = paper.union(g); continue
        more.append([INK if c is None else str(c),text(g)])
        if c in FLESH: skin = skin.union(g)
    for mid,half,ok in lines:
        i = int(np.clip(mid[-1],0,k-1))
        if not ok or not use[i]: continue
        j = np.r_[-8,np.arange(0,D+1,2),D+1]; c = b_tone[D][i]; a,b = (out(np.interp(j,np.arange(D+1),v),j/4) for v in (mid-half,mid+half)); q = Polygon(np.vstack([a,b[::-1]])).buffer(0)
        more.append([str(c) if c in black else INK,text(q)]); paper = paper.difference(q)

    line = Polygon(np.vstack([xy,outer[::-1]])).buffer(0); stroke = Polygon(np.vstack([out(I,zero,zero),out(I,wid*end,zero)[::-1]])).buffer(0); inner = strip(16,k-16,-6.,1.,zero).union(stroke)
    for a,b in runs(clear): under = under.union(strip(a,b,0.,REACH+4.))
    cut = dict(d['cut'],head=turn(d['cut']['head'],lambda g: g.difference(under).union(inner)))
    if d['cut']['neck']: cut['neck'] = turn(d['cut']['neck'],lambda g: g.union(skin))
    low = out(I,zero); cut['shade'] = text(Polygon(np.vstack([low-(0,8*UNIT),low[::-1]+(0,CAST*UNIT)])).buffer(0).simplify(.5)); edge_ = low/UNIT+(0,top)
    b = d['box']['head']; d = dict(d,shapes=d['shapes']+[v for v in more if v[1]]+[[INK,smooth(line,top)]],rim=turn(d['rim'],lambda g: g.difference(paper).union(inner)),cut=cut,box=dict(d['box'],head=[round(float(v),1) for v in (min(b[0],lo[0]),min(b[1],lo[1]),max(b[2],hi[0]+1),max(b[3],hi[1]+1))],shade=[round(float(v),1) for v in (*edge_.min(0)-(1,9),*edge_.max(0)+(1,CAST+1))]))
    return n,seamless(d),(k/2,float(np.median(wid)),len(more),sum(not v[2] for v in lines))

def load(name):
    raw = gzip.decompress(base64.b64decode(re.search('[A-Za-z0-9+/=]{1000,}',open(name).read())[0])); k = raw.index(b'\n'); return json.loads(raw[:k]),raw[k+1:]

def paint(d, x, y, z, w, h):
    s = 3; im = np.full((h*s,w*s,3),(220,230,234),np.uint8); to = lambda p: [np.rint((((v/UNIT+(0,d['top'])-(x,y))*z+(w/2,h*.6))*s-.5)*16).astype(np.int32) for v in head.curves(p)]; rim = cv2.fillPoly(np.zeros(im.shape[:2],np.uint8),to(d['rim']),1,shift=4)
    for c,p in d['shapes']: cv2.fillPoly(im,to(p),tuple(int(v) for v in head.keys.bgr(c if isinstance(c,str) else c[4])),shift=4)
    im[rim==0] = (220,230,234); return cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA)

if __name__=='__main__':
    src,films,out = sys.argv[1],sys.argv[2:6],sys.argv[6]; data,ways = load(src); show = sys.argv[8:]
    if data.get('jaw'): sys.exit('the jaws are drawn already')
    old = {n:data['drawings'][n] for n in (show or data['drawings'])}; done = {}
    with ProcessPoolExecutor(min(4,os.cpu_count())) as pool:
        for n,d,note in pool.map(redraw,[(n,d,films) for n,d in old.items()],chunksize=4): done[n] = d; print(n,' '.join(f'{v:.1f}' if isinstance(v,float) else str(v) for v in note))
    if show:
        rows = []
        for n in show:
            im = head.picture(int(n),films); x,y = tip(im,old[n]['eyes']); z,w,h = 1.7,400,260; a = cv2.warpAffine(im,np.float32([[z,0,w/2-z*x],[0,z,h*.6-z*y]]),(w,h),flags=cv2.INTER_CUBIC); cv2.putText(a,n,(4,18),0,.6,(0,0,200),2); rows.append(np.vstack([a,paint(old[n],x,y,z,w,h),paint(done[n],x,y,z,w,h)]))
        rows += [rows[0]*0]*(-len(rows)%5); cv2.imwrite(sys.argv[7],np.vstack([np.hstack(rows[i:i+5]) for i in range(0,len(rows),5)])); sys.exit()
    data['drawings'].update(done); data['jaw'] = 1; z = gzip.compress(json.dumps(data,separators=(',',':')).encode()+b'\n'+ways,9); open(out,'w').write('window.HEAD="'+base64.b64encode(z).decode()+'";\n'); print(len(z))
