"""The ink of a drawing as strokes: the middle of every line as a few long curves, with a width that changes slowly, instead of the outline of a dark patch.
A line runs straight on through a crossing and ends in a point; a corner is two strokes that cross; where two lines part, each keeps to its own side of the wedge between them."""
import os, sys
import cv2, numpy as np
from scipy import ndimage
from scipy.ndimage import gaussian_filter1d as soft
from skimage import measure, morphology
from shapely.affinity import translate
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union
from shapely.strtree import STRtree
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import fit

size = lambda v: float(np.hypot(*v))
unit = lambda v: np.asarray(v,float)/max(size(v),1e-9)
along = lambda p: np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))]
angle = lambda a,b: float(np.degrees(np.arccos(np.clip(unit(a)@unit(b),-1,1))))
mid = lambda v,k: float(np.median(v[:k]))

def even(p, *more, step=1.):
    s = along(p); n = max(2,int(round(s[-1]/step))+1); t = np.linspace(0,s[-1],n); return [np.stack([np.interp(t,s,p[:,k]) for k in (0,1)],1),*[np.interp(t,s,m) for m in more]]

def walk(px):
    """The pixels of one branch in order."""
    todo = {tuple(q) for q in px}; near = lambda q: [(q[0]+a,q[1]+b) for a,b in ((0,1),(1,0),(0,-1),(-1,0),(1,1),(1,-1),(-1,1),(-1,-1)) if (q[0]+a,q[1]+b) in todo]
    ends = [q for q in todo if len(near(q))<2]; at = min(ends) if ends else min(todo); out = [at]; todo.discard(at)
    while near(at): at = near(at)[0]; out.append(at); todo.discard(at)
    return np.array(out,float), not ends and len(out)>8

def graph(mask):
    """Branches of the middle line (points, widths, node at each end or None) and the nodes where they meet."""
    sk = morphology.skeletonize(mask); wide = 2*cv2.distanceTransform(np.pad(mask,1).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[1:-1,1:-1]-1; n = cv2.filter2D(sk.astype(np.uint8),-1,np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT)-1; cross = sk&(n>2)
    nodes = measure.label(cross,connectivity=2); rows = [None]+[dict(at=r.coords.mean(0)[::-1],w=float(wide[tuple(r.coords.T)].max())) for r in measure.regionprops(nodes)]; branches = []
    for r in measure.regionprops(measure.label(sk&~cross,connectivity=2)):
        p,closed = walk(r.coords); ends = []
        for q in (p[0],p[-1]): y,x = q.astype(int); v = nodes[max(0,y-1):y+2,max(0,x-1):x+2]; v = v[v>0]; ends.append(int(v[0]) if len(v) else None)
        branches.append(dict(p=p[:,::-1],w=wide[tuple(p.astype(int).T)],ends=ends,closed=closed and ends==[None,None]))
    return branches,rows

def tidy(branches, rows):
    """No bristles: crossings that lie on each other become one, and what sticks out of a line by no more than its own width goes."""
    own = list(range(len(rows))); keep = []; out = []
    def root(i):
        while own[i]!=i: i = own[i]
        return i
    for b in sorted(branches,key=lambda b: len(b['p'])):
        if None not in b['ends']:
            i,j = map(root,b['ends']); long = along(b['p'])[-1]
            if i!=j and long<.7*max(rows[i]['w'],rows[j]['w']): own[j] = i; rows[i] = dict(at=(rows[i]['at']+rows[j]['at'])/2,w=max(rows[i]['w'],rows[j]['w'])); continue
            if i==j and long<2.5*rows[i]['w']: continue
        keep.append(b)
    for b in keep:
        b['ends'] = [None if e is None else root(e) for e in b['ends']]; free = b['ends'].count(None)
        if not b['closed'] and free==2 and along(b['p'])[-1]<4: continue
        if free==1:
            e = rows[max(e for e in b['ends'] if e is not None)]; tip = b['p'][0 if b['ends'][0] is None else -1]
            if size(tip-e['at'])<1.05*e['w']: continue
        out.append(b)
    return out

way = lambda v,e: v if e==0 else v[::-1]

def heading(p, w):
    """The way a branch leaves the node at its start, seen past the crossing itself."""
    s = along(p); m = (s>=min(.6*w,s[-1]*.4))&(s<=max(2.8*w,12)); q = p[m] if m.sum()>2 else p; d = q-q.mean(0); v = np.linalg.svd(d,full_matrices=False)[2][0]; return v*np.sign(v@(q[-1]-q[0]) or 1)

off = lambda d,v: abs(unit(d)[0]*v[1]-unit(d)[1]*v[0])

def mid_(p, w):
    s = along(p); m = (s>=min(.6*w,s[-1]*.4))&(s<=max(2.8*w,12)); return p[m if m.any() else slice(None)].mean(0)

def meet(branches, rows, loose=(), turn_=28):
    """At every node: which branch goes straight on into which, and the wedges, where two lines run together into one. loose: boxes, each with a direction and a path: the line that leaves a node there that way ends at the other two, which are one line and follow the path. turn_: how far a line may turn and still go straight on."""
    links,wedges,at = {},{},{}
    for i,b in enumerate(branches):
        for e in (0,1):
            if b['ends'][e] is not None: at.setdefault(b['ends'][e],[]).append((i,e))
    for node,l in at.items():
        w = rows[node]['w']; to = [heading(way(branches[i]['p'],e),w) for i,e in l]; wide = [mid(way(branches[i]['w'],e)[int(.6*w):],int(1.5*w)+4) if len(branches[i]['p'])>.6*w+2 else w for i,e in l]; rows[node]['n'] = len(l)
        pairs = sorted((180-angle(to[a],to[b]),a,b) for a in range(len(l)) for b in range(a)); used = set(); alone = [d for (x0,y0,x1,y1),d,_ in loose if x0<rows[node]['at'][0]<x1 and y0<rows[node]['at'][1]<y1]
        if alone and len(l)==3: a,b = [k for k in range(3) if k!=int(np.argmax([v@np.array(alone[0]) for v in to]))]; links[l[a]] = l[b]; links[l[b]] = l[a]; continue
        if turn_<28:                            # two lines beside each other are not one
            from_ = [mid_(way(branches[i]['p'],e),w) for i,e in l]; pairs = [q for q in pairs if len(l)==2 or off(to[q[1]]-to[q[2]],from_[q[1]]-from_[q[2]])<.4*w]
        for turn,a,b in pairs:
            if (turn<turn_ or len(l)==2) and a not in used and b not in used: used |= {a,b}; links[l[a]] = l[b]; links[l[b]] = l[a]
        if len(l)!=3: continue
        for a in range(3):
            b,c = [k for k in range(3) if k!=a]
            if angle(to[b],to[c])<48 and max(angle(-to[a],to[b]),angle(-to[a],to[c]))<32:
                q,v = (way(branches[l[a][0]][k],l[a][1]) for k in 'pw'); own = max(wide[b],wide[c]); far = along(q); thin = far[soft(v,4,mode='nearest')<1.1*own]
                if not (len(thin) and thin[0]<16*own or branches[l[a][0]]['ends'][1-l[a][1]] is None and far[-1]<16*own): continue
                left = np.array([to[a][1],-to[a][0]]); s = 1 if left@to[b]>left@to[c] else -1; wedges[l[b]] = (l[a],s,wide[b],own); wedges[l[c]] = (l[a],-s,wide[c],own)
    return links,wedges,at

def beside(p, w, side, own, most):
    """The way of one of two lines along the wedge they share, from the node outwards: at its own side and in its own width, until the wedge is no wider than one line, and then in the width that is there."""
    t = np.gradient(p,axis=0); t = np.stack([soft(t[:,k],4,mode='nearest') for k in (0,1)],1); left = np.stack([t[:,1],-t[:,0]],1)/np.maximum(np.hypot(*t.T),1e-6)[:,None]; off = np.maximum(soft(w,4,mode='nearest')-most,0)/2; n = np.flatnonzero(off<.03*most); n = int(n[0]) if len(n) else len(p); off[n:] = 0; t = np.clip((np.arange(len(p))-n)/max(6*most,1),0,1)
    return p+left*(side*soft(off,3,mode='nearest'))[:,None],np.minimum(w,own)*(1-t)+w*t,n

def chains(branches, rows, loose=(), turn_=28):
    """Branches that go straight on through a crossing, put together."""
    links,wedges,at = meet(branches,rows,loose,turn_); out = []; done = set()
    for i,b in enumerate(branches):
        if b['closed']: out.append(dict(p=b['p'],w=b['w'],closed=True,ends=[None,None])); done.add(i)
    for i in range(len(branches)):
        if i in done: continue
        a = (i,0); seen = {i}
        while a in links and links[a][0] not in seen: j,e = links[a]; seen.add(j); a = (j,1-e)
        ring = a in links and links[a]==(i,1); row = []; k = a; last = None
        while True:
            j,e = k; done.add(j); row.append((j,e)); last = links.get((j,1-e))
            if last is None or last[0] in done: break
            k = last
        out.append(join(row,branches,rows,wedges,ring and last is not None))
    return out

def join(row, branches, rows, wedges, ring):
    P,W = [],[]; ends = [None,None]; last = len(row)-1
    for n,(j,e) in enumerate(row):
        b = branches[j]; p,w = way(b['p'],e).copy(),way(b['w'],e).copy(); two = [b['ends'][e],b['ends'][1-e]]; s = along(p); m = np.ones(len(p),bool)
        for node,t in ((two[0],s),(two[1],s[-1]-s)):
            if node is not None: m &= t>min((.75 if rows[node]['n']>2 else .1)*rows[node]['w'],.35*s[-1])
        for f in (0,1):
            other = row[n-1] if f==0 and n else row[n+1] if f==1 and n<last else None
            if other is None: continue
            g = wedges.get((other[0],1-other[1] if f==0 else other[1]))
            if g and g[0]==(j,e if f==0 else 1-e): q,v,_ = beside(way(p,f),way(w,f),*g[1:]); p,w = way(q,f).copy(),way(v,f).copy()
        P.append(p[m]); W.append(w[m])
        for f in (0,1):
            if (n!=0 if f==0 else n!=last) or ring: continue
            node = two[f]; ends[f] = node
            if node is None: continue
            g = wedges.get((j,e if f==0 else 1-e))
            if g:
                i,d = g[0]; q,v,k = beside(way(branches[i]['p'],d),way(branches[i]['w'],d),*g[1:]); z = along(q); cut = z>min(.75*rows[node]['w'],.35*z[-1]); cut &= np.arange(len(q))<max(k,min(len(q)*.8,2.5*rows[node]['w'])); q,v = q[cut],v[cut]*np.linspace(1,.15,cut.sum()); ends[f] = -1
                if len(q): P.insert(0,q[::-1]) if f==0 else P.append(q); W.insert(0,v[::-1]) if f==0 else W.append(v)
    p,w = np.vstack(P),np.concatenate(W)
    return dict(p=p,w=w,closed=ring,ends=ends)

def smooth(p, s):
    """Along the line, with its ends where they are."""
    if len(p)<4: return p
    k = min(len(p)-1,int(4*s)); q = np.vstack([2*p[0]-p[k:0:-1],p,2*p[-1]-p[-2:-k-2:-1]]); return soft(q,min(s,len(p)/6),axis=0,mode='nearest')[k:k+len(p)]

def bends(p, full, closed, free=(False,False), least=27, soft_=()):
    """Where the line turns sharply: more than its two arms do by themselves, seen past the round middle of the corner. No corner is a small arc, nor anything in the boxes soft_."""
    q = smooth(p,2.); n = len(q); a = max(4,int(.9*full)); b = a+max(8,int(1.8*full)); k = (a+b)//2; idx = np.arange(n)
    if n<2*a+8: return []
    at = (lambda i: q[i%n]) if closed else (lambda i: q[np.clip(i,0,n-1)]); ang = lambda u,v: np.degrees(np.arctan2(u[:,0]*v[:,1]-u[:,1]*v[:,0],(u*v).sum(1)))
    turn = ang(at(idx-a)-at(idx-b),at(idx+b)-at(idx+a)); own = ang(at(idx-k)-at(idx-b),at(idx-a)-at(idx-k))+ang(at(idx+k)-at(idx+a),at(idx+b)-at(idx+k))
    c = np.abs(turn)-np.abs(own)*(a+b)/(b-a); c[np.abs(turn)<33] = 0
    if not closed: c[:b if free[0] else a+4] = 0; c[-(b if free[1] else a+4):] = 0; c[np.minimum(idx,n-1-idx)<b] -= 18
    for x0,y0,x1,y1 in soft_: c[(q[:,0]>x0)&(q[:,0]<x1)&(q[:,1]>y0)&(q[:,1]<y1)] = 0
    out = []; near = int(1.9*full)+4; h,A = int(.9*full),int(2.2*full); one = lambda i: at(np.array([i]))[0]
    while c.max()>least:
        i = int(c.argmax()); m = np.flatnonzero(c>c[i]*.9); i = int(round(m[np.abs(m-i)<near].mean())); far = angle(one(i-h)-one(i-A),one(i+A)-one(i+h)); sharp = angle(one(i)-one(i-h),one(i+h)-one(i))/max(far,1)
        if sharp>(.42 if closed else .36) or far>95: out.append(i)
        c[np.abs((idx-i+n//2)%n-n//2)<=near if closed else np.abs(idx-i)<=near] = 0
    return sorted(out)

def calm(p, s):
    """Smooth over s points, less where the line itself bends tightly."""
    q = smooth(p,2.5)
    if s<=2.5 or len(p)<12: return q
    d = np.gradient(q,axis=0); e = np.gradient(d,axis=0); k = np.abs(d[:,0]*e[:,1]-d[:,1]*e[:,0])/np.maximum((d*d).sum(1),1e-6)**1.5; m = soft(np.clip((soft(k,3,mode='nearest')*s-.22)/.3,0,1),s*.8,mode='nearest')[:,None]; return q*m+smooth(p,s)*(1-m)

def curve(p, w, tol, closed=False):
    """A line of points as a few long cubics, sampled again two pixels apart."""
    far = len(p); give = float(np.clip(far/22,2.5,9)); tol = float(np.clip(far/160,.7,tol)); t = np.linspace(0,1,24)[:,None]
    if closed: q = calm(np.vstack([p]*3),give)[far:2*far]; c = fit.outline(np.vstack([q,q[:1]]),tol,12,9.)
    elif far<5: return even(p,w,step=2.)
    else: q = calm(p,give); c = sorted(fit.curves(np.ascontiguousarray(q),tol,min(14,max(2,far//4))),key=lambda b: int(np.argmin(np.hypot(*(q-b[0]).T))))
    q = even(np.vstack([(1-t)**3*b[0]+3*(1-t)**2*t*b[1]+3*(1-t)*t*t*b[2]+t**3*b[3] for b in c]),step=2.)[0]; return q,np.interp(np.linspace(0,1,len(q)),np.linspace(0,1,far),w)

def turns(p, full, closed, give):
    """The corners of a line made of straight pieces. A row of small turns to one side is a curve, no corners."""
    n = len(p); q = smooth(p,1.5)
    if n<2.5*full: return []
    def split(a, b):
        r = q[a:b+1]-q[a]; d = q[b]-q[a]; far = np.abs(r[:,0]*d[1]-r[:,1]*d[0])/size(d) if size(d)>1 else np.hypot(*r.T); i = int(far.argmax()); return split(a,a+i)+split(a+i,b)[1:] if far[i]>give and b-a>4 else [a,b]
    at = split(0,n//2)+split(n//2,n-1)[1:] if closed else split(0,n-1); arm = lambda i,j: unit(q[j]-q[i]); ids = list(range(len(at)-1)) if closed else list(range(1,len(at)-1)); m = len(at)-1; turn = {}
    for i in ids: a,b = at[(i-1)%m] if closed else at[i-1],at[(i+1)%m] if closed else at[i+1]; u,v = arm(a,at[i]),arm(at[i],b); turn[i] = float(np.degrees(np.arctan2(u[0]*v[1]-u[1]*v[0],u@v))),min(size(q[at[i]]-q[a]),size(q[b]-q[at[i]]))
    out = []; gap = lambda i,j: size(q[at[j]]-q[at[i]]); done = set()      # a thick corner has its middle line cut across: two turns, one corner
    for i in ids[:-1]:
        a,b = (i-1)%m if closed else i-1,(i+2)%m if closed else i+2
        if gap(i,i+1)<2.2*full and turn[i][0]*turn[i+1][0]>0 and abs(turn[i][0]+turn[i+1][0])>50 and gap(a,i)>2.5*full and gap(i+1,b)>2.5*full: out.append((at[i]+at[i+1])//2); done |= {i,i+1}
    for i in ids:
        if i in done: continue
        t,short = turn[i]; row = [turn.get((i+k)%m if closed else i+k,(0,1e9)) for k in (-1,1)]
        round_ = sum(abs(r)>12 and r*t>0 and s<3.2*full for r,s in row)
        if abs(t)>26 and short>.7*full and not (round_==2 or round_==1 and abs(t)<50 and short<2.2*full): out.append(at[i])
    return sorted(out)

def ruled(q, give):
    """What is straight but for a tremble of give pixels, as if drawn along a ruler."""
    p,w = q
    if len(p)<8: return q
    give = max(give,min(4.5,.004*len(p)))
    for a,b,most in ((0,1,give),(0,.62,.045*len(p)),(.38,1,.045*len(p))):     # or straight for most of its way, and led astray by the light at one end
        z = p[int(a*len(p)):int(np.ceil(b*len(p)))]; m = z.mean(0); d = np.linalg.svd(z-m,full_matrices=False)[2][0]; r = (p-m)@d; side = np.abs(soft((p-m)@np.array([-d[1],d[0]]),3,mode='nearest'))
        if side[int(a*len(p)):int(np.ceil(b*len(p)))].max()<min(give*(1 if b-a==1 else .8),.05*abs(r[-1]-r[0])) and side.max()<max(most,give): return m+d*np.linspace(r[0],r[-1],len(p))[:,None],soft(w,min(60,len(w)/4),mode='nearest')
    return q

def unhooked(p, w, e, full, give):
    """Without the turn a straight line seems to make at its very end, where it runs into the light."""
    p,w = way(p,e),way(w,e); a = int(3*full)
    if len(p)<8*full or len(p)<a+50: return way(p,e),way(w,e)
    z = p[a:a+min(120,len(p)-a)]; c = z.mean(0); d = np.linalg.svd(z-c,full_matrices=False)[2][0]; side = np.abs((p[:a+len(z)]-c)@np.array([-d[1],d[0]])); k = int(np.flatnonzero(side[:a]>.6*give)[-1])+1 if side[a:].max()<.6*give and side[:a].max()>1.2*give else 0
    return way(p[k:],e),way(w[k:],e)

def oval(p, most=420, off=.07):
    """A small ring that is an ellipse but for a tremble, as that ellipse; None for any other."""
    if not 12<len(p)<most: return None
    (x,y),(a,b),t = cv2.fitEllipse(p.astype(np.float32)); a,b,t = a/2,b/2,np.radians(t); d = p-(x,y); u,v = d[:,0]*np.cos(t)+d[:,1]*np.sin(t),d[:,1]*np.cos(t)-d[:,0]*np.sin(t); r = np.hypot(u/a,v/b)-1
    if min(a,b)<4 or np.sqrt((r**2).mean())>off*1.6 or np.percentile(np.abs(r),70)>off: return None
    k = np.linspace(0,2*np.pi,max(24,int(len(p))),endpoint=False); return np.stack([x+a*np.cos(k)*np.cos(t)-b*np.sin(k)*np.sin(t),y+a*np.cos(k)*np.sin(t)+b*np.sin(k)*np.cos(t)],1)

def lines(s, tol, soft_=(), give=0., ovals=False):
    """One stroke as its pieces between the corners: each a smooth middle line with its width. A corner is where two of them cross."""
    p,w = even(s['p'],s['w']); full = float(np.median(w)); closed = s['closed'] and len(p)>12; ring = oval(p) if ovals and closed else None; free = [e is None for e in s['ends']]
    for e in (0,1):
        if give and free[e] and not closed: p,w = unhooked(p,w,e,full,give)
    n = len(p)
    if closed: w = soft(w,30,mode='wrap')
    else: i = np.arange(n); tip = np.minimum(i if free[0] else 1e9,n-1-i if free[1] else 1e9); m = np.clip(tip/45,0,1); w = soft(w,5,mode='nearest')*(1-m)+soft(w,min(30,n/5),mode='nearest')*m
    if ring is not None: p,_ = even(ring,np.full(len(ring),full)); s.update(full=full,closed=True,parts=[curve(p,np.full(len(p),full),tol,True)]); return
    cut = turns(p,full,closed,give) if give else bends(p,full,closed,free,soft_=soft_); s.update(full=full,closed=closed)
    if closed and not cut: s['parts'] = [curve(p,w,tol,True)]; return
    if closed: p,w = np.roll(p,-cut[0],0),np.roll(w,-cut[0]); p,w = np.vstack([p,p[:1]]),np.r_[w,w[:1]]; cut = [c-cut[0] for c in cut[1:]]; n += 1
    edges = [0,*cut,n-1]; q = [(p[a:b+1].copy(),w[a:b+1].copy()) for a,b in zip(edges,edges[1:]) if b-a>1] or [(p,w)]; s['corner'] = closed
    if give: q = [ruled(z,give) for z in q]
    def cross(a, b):
        (p,u),(x,v) = q[a],q[b]; k,l = [min(int(1.25*full),len(z)//3) for z in (p,x)]; p,x = p[:len(p)-k],x[l:]; g = lambda z: unit(z[-1]-z[max(0,len(z)-1-int(1.5*full)-4)]); d,e = g(p),g(x[::-1]); D = np.array([d,-e]).T; at = (q[a][0][-1]+q[b][0][0])/2
        if abs(np.linalg.det(D))>.2:
            c = p[-1]+d*np.linalg.solve(D,x[0]-p[-1])[0]; at = c if size(c-at)<2*full else at
        q[a] = (np.vstack([p,at]),np.r_[u[:len(p)],u[len(p)-1]]); q[b] = (np.vstack([at,x]),np.r_[v[l],v[l:]])
    for a in range(len(q)-1): cross(a,a+1)
    if closed and len(q)>1: cross(len(q)-1,0)
    s['parts'] = [curve(*even(*z),tol) for z in q]
    if give: s['parts'] = [ruled(z,give) for z in s['parts']]

def onto(s, e, edges, most=70.):
    """A free end near a straight edge runs straight up to it."""
    j = 0 if e==0 else -1; c,v = way(s['parts'][j][0],e),way(s['parts'][j][1],e); far = np.r_[0,np.cumsum(np.hypot(*np.diff(c,axis=0).T))]; i = np.flatnonzero((far>=min(50,.3*far[-1]))&(far<260))
    if far[-1]<30 or len(i)<4: return
    z = c[i]; d = unit(z[0]-z[-1])
    for a,b in edges:
        g = unit(b-a); D = np.array([d,-g]).T
        if abs(np.linalg.det(D))<.2: continue
        t,u = np.linalg.solve(D,a-z[0]); hit = z[0]+t*d
        if t<0 or not 0<=u<=size(b-a) or size(hit-c[0])>most: continue
        f = np.linspace(0,1,max(3,int(t/2)+1))[:-1,None]; s['parts'][j] = (way(np.vstack([hit*(1-f)+z[0]*f,c[i[0]:]]),e),way(np.r_[np.full(len(f),v[i[0]]),v[i[0]:]],e)); s['ends'][e] = -2; return

def tie(all_, rows):
    """A line that ends at another one goes straight on to the middle of it: one that runs on there. Lines that all end at one place meet in it."""
    around = lambda q: (q.min(0),q.max(0))
    for s in all_: s['box'] = [around(q) for q,_ in s['parts']]
    for s in all_:
        for e in (0,1):
            node = s['ends'][e]
            if s['closed'] or node is None or node<0: continue
            c,v = s['parts'][0 if e==0 else -1]; c,v = way(c,e),way(v,e); k = min(len(c)-1,max(3,int(s['full']*.7))); d = unit(c[0]-c[k]); W = rows[node]['w']; hit = near = None
            for o in all_:
                for j,(q,u) in enumerate(o['parts']):
                    lo,hi = o['box'][j]
                    if (rows[node]['at']<lo-3*W).any() or (rows[node]['at']>hi+3*W).any(): continue
                    if o is s and (len(o['parts'])<2 or j==(0,len(o['parts'])-1)[e]): continue
                    on = np.ones(len(q),bool)
                    for f in (0,1):
                        if j==(0,len(o['parts'])-1)[f] and o['ends'][f] is not None and not o['closed']: on &= np.hypot(*(q-q[-f]).T)>(3*W if o['ends'][f]==-1 else 5)
                    far = np.hypot(*(q-rows[node]['at']).T); m = on&(far<3*W)
                    if not m.any() or far[m].min()>.9*W: continue
                    r = q-c[0]; go = r@d; side = np.abs(r[:,0]*d[1]-r[:,1]*d[0]); i = np.flatnonzero(m&(side<1.3)&(go>-.6*W)&(go<3*W))
                    if len(i): i = i[np.argmin(np.abs(go[i]))]; hit = (go[i],q[i],u[i],o) if hit is None or abs(go[i])<abs(hit[0]) else hit
                    if node in o['ends']: continue
                    i = np.flatnonzero(m)[far[m].argmin()]; near = (far[i],q[i],u[i],o) if near is None or far[i]<near[0] else near
            to = hit or near or (0,rows[node]['at'],W,s)
            if to[3] is not s: s.setdefault('under',[]).append(id(to[3]))
            if to is hit and to[0]<0: n = min(len(c)-3,int(-to[0]/2)); c,v = (c[n:],v[n:]) if n>0 else (c,v)
            t = np.linspace(0,1,max(3,int(size(to[1]-c[0])/2)+1))[:-1,None]; c = np.vstack([to[1]*(1-t)+c[0]*t,c]); v = np.r_[min(v[0],.9*to[2])*(1-t[:,0])+v[0]*t[:,0],v]; s['parts'][0 if e==0 else -1] = (way(c,e),way(v,e)); s['box'][0 if e==0 else -1] = around(c); s.setdefault('caps',[]).append((*to[1],v[0]/2))

def tips(s, tone):
    """A free end goes on as far as the drawing shows it, and thins to a point."""
    H,W = tone.shape; see = lambda q: tone[np.clip(q[:,1].round().astype(int),0,H-1),np.clip(q[:,0].round().astype(int),0,W-1)]
    for e in (0,1):
        if s['closed'] or s['ends'][e] is not None: continue
        c,v = s['parts'][0 if e==0 else -1]; c,v = way(c,1-e),way(v,1-e)
        if len(c)<4: continue
        d = unit(c[-1]-c[max(0,len(c)-6)]); n = np.array([-d[1],d[0]]); k = min(len(v)-1,12); thinner = (v[-1-k]-v[-1])/(2*k); full = s['full']; inkt = np.median(see(c)); far = 0
        for a in range(1,int(5*full)):
            q = c[-1]+d*a; across = see(q+n*np.arange(-1.5*full,1.5*full+.1,.5)[:,None]); line = see(q+n*np.arange(-2,2.1,1)[:,None]).min(); round_ = np.median(see(q+n*np.r_[-1.6*full,-1.2*full,1.2*full,1.6*full][:,None]))
            if round_-line<.3*max(round_-inkt,6) or (across<(round_+inkt)/2).sum()/2>1.15*v[-1]+1: break
            far = a
        pointed = thinner>.045 or v[-1]<.6*full or far>1.2*v[-1]; go = float(np.clip(far+1,1.3*v[-1],5*full)) if pointed else max(v[-1]*.5,1.); f = np.linspace(0,1,9)[1:]
        s['parts'][0 if e==0 else -1] = (way(np.vstack([c,c[-1]+d*f[:,None]*go]),1-e),way(np.r_[v,v[-1]*((1-f)*.97+.03 if pointed else np.sqrt(np.maximum(1-f*f,.02)))],1-e))

def shape(s):
    """The stroke as one outline."""
    out = []; q = s['parts']
    for n,(c,v) in enumerate(q):
        if len(c)<2: continue
        t = np.gradient(c,axis=0)
        if s['closed'] and not s.get('corner'): t[0] = t[-1] = c[1]-c[-2]
        m = np.stack([-t[:,1],t[:,0]],1)/np.maximum(np.hypot(*t.T),1e-6)[:,None]*v[:,None]/2; g = Polygon(np.vstack([c-m,(c+m)[::-1]]))
        if s['closed'] and not s.get('corner'): a,b = [Polygon(z).buffer(0) for z in (c-m,c+m)]; g = a.symmetric_difference(b)
        out.append(g if g.is_valid else g.buffer(0))
    for a in range(len(q)-(0 if s.get('corner') else 1)):
        (c,v),(x,y) = q[a],q[(a+1)%len(q)]; at = c[-1]; d,e = unit(c[-1]-c[-2]),unit(x[1]-x[0]); h = (v[-1]+y[0])/4; z = np.sign(d[0]*e[1]-d[1]*e[0]) or 1; m,l = np.array([d[1],-d[0]])*z*h,np.array([e[1],-e[0]])*z*h; cos = max(1e-3,float(unit(m+l)@unit(m)))
        out.append(Polygon([at,at+m,at+unit(m+l)*h/cos,at+l]).buffer(.05) if 1/cos<2.4 else Point(at).buffer(h))
    ends = [z for c,_ in q for z in (c[0],c[-1])]; out += [Point(x,y).buffer(r) for x,y,r in s.get('caps',[]) if min(np.hypot(*(z-(x,y))) for z in ends)<1]
    return unary_union(out).buffer(0)

def tones(s, im, deep, apart=16):
    """The stroke in its colour, or in two and a soft change between them where the drawing changes the ink along it. A thin tip says nothing about the ink, and deep, the darkest colour around each pixel, is what tells a change from a point beside the middle."""
    c = np.vstack([q for q,_ in s['parts']]); i = c.round().astype(int).clip(0,[im.shape[1]-1,im.shape[0]-1]); f,at = (v[i[:,1],i[:,0]].astype(float) for v in (im,deep)); s['rgb'] = np.median(f,0); w = np.concatenate([v for _,v in s['parts']]); i = np.flatnonzero(w>=.75*np.median(w)); own = f[i]; f = np.stack([soft(v,3,mode='nearest') for v in at[i].T],1); m,n = 20,len(i)
    if s['closed'] or n<2*m+2: return [s]
    sums = np.vstack([np.zeros(3),np.cumsum(f,0)]); two = np.vstack([np.zeros(3),np.cumsum(f*f,0)]); left = lambda k: (two[k]-sums[k]**2/k).sum(); right = lambda k: (two[n]-two[k]-(sums[n]-sums[k])**2/(n-k)).sum(); k = min(range(m,n-m),key=lambda k: left(k)+right(k)); a,b = np.median(own[:k],0),np.median(own[k:],0)
    if np.abs(np.median(f[:k],0)-np.median(f[k:],0)).max()<apart: return [s]
    k = int(i[k]); h = max(4,int(s['full'])); g,j = max(0,k-h),min(len(c)-1,k+h); between = (*c[g],*c[j],a,b)
    def part(a, b):
        out,at = [],0
        for q,v in s['parts']:
            x,y = max(0,a-at),min(len(q),b-at); at += len(q)
            if y-x>1: out.append((q[x:y],v[x:y]))
        return out
    return [dict(s,parts=p,rgb=f) for p,f in ((part(0,g+2),a),(part(g,j+1),between),(part(j-1,len(c)),b)) if p]

def outlines(g, fine=.35):
    out = []
    for q in (g.geoms if hasattr(g,'geoms') else [g]):
        if q.is_empty or q.geom_type!='Polygon' or q.area<6: continue
        out += [fit.outline(np.array(r.coords),fine,4,.3)+.5 for r in [q.exterior,*[h for h in q.interiors if Polygon(h).area>12]] if len(r.coords)>4]
    return out

def loop(c, tol=1.2, full=4.):
    """The outline of a patch of colour, evened out between its corners."""
    p = even(np.asarray(c,float))[0][:-1]; n = len(p)
    if n<24: return fit.outline(np.vstack([p,p[:1]]),.5)
    cut = bends(p,full,True); w = np.ones(n)
    if not cut: q = curve(p,w,tol,True)[0]; return fit.outline(np.vstack([q,q[:1]]),.35,4,.3)
    p = np.roll(p,-cut[0],0); p = np.vstack([p,p[:1]]); edges = [*[c-cut[0] for c in cut],n]; q = [curve(p[a:b+1],np.ones(b+1-a),tol)[0] for a,b in zip(edges,edges[1:]) if b>a]; return fit.outline(np.vstack(q+[q[0][:1]]),.35,4,.3)

def find(tone, lab, grow):
    """Which patches are ink: narrow ones, darker than all that lies around them."""
    n = lab.max()+1; size_ = np.maximum(np.bincount(lab.ravel(),minlength=n),1); L = np.bincount(lab.ravel(),tone.ravel(),n)/size_; a = lab.astype(np.float32); k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)); same = (cv2.dilate(a,k)==cv2.erode(a,k)).astype(np.uint8)
    wide = np.bincount(lab.ravel(),(cv2.distanceTransform(same,cv2.DIST_L2,5)+1).ravel(),n)/size_*4; is_ = (wide<16)&(L<45); is_[0] = False
    for r in measure.regionprops(lab):
        i = r.label
        if is_[i] or wide[i]>=11 or L[i]>=62 or size_[i]<60: continue
        a,b,c,e = r.bbox; z = np.s_[max(0,a-8):c+8,max(0,b-8):e+8]; own = lab[z]==i; far,near = grow(own,7)&~grow(own,3),grow(own,4)&~grow(own,1); is_[i] = np.median(tone[z][far])-L[i]>25 and np.percentile(tone[z][near],30)>L[i]+4
    return is_[lab]

def regained(im, tone, line, lab, grow, wide=11, least=250):
    """Lines that find left out: broad ones, those along the edge of the figure, and brown ink on something light that is no darker than the hair or that is one patch with a shadow. im: the drawing in even colours."""
    n = lab.max()+1; size_ = np.maximum(np.bincount(lab.ravel(),minlength=n),1); L = np.bincount(lab.ravel(),tone.ravel(),n)/size_; known = np.bincount(lab[line],minlength=n)/size_>.5; k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)); a = lab.astype(np.float32); same = (cv2.dilate(a,k)==cv2.erode(a,k)).astype(np.uint8)
    broad = np.bincount(lab.ravel(),(cv2.distanceTransform(same,cv2.DIST_L2,5)+1).ravel(),n)/size_*4; line = line.copy(); black = np.median(L[known]) if known.any() else 40.
    some = [r for r in measure.regionprops(lab) if not known[r.label] and (L[r.label]<black+6 and broad[r.label]<26 or L[r.label]<62 and broad[r.label]<14) and size_[r.label]>=max(120,3*broad[r.label]**2)]
    for r in some:
        i = r.label; a,b,c,e = r.bbox; z = np.s_[max(0,a-10):c+10,max(0,b-10):e+10]; own = lab[z]==i; ring = grow(own,8)&~grow(own,3)&(lab[z]>0)
        if ring.sum()>60 and np.median(tone[z][ring])-L[i]>8 and np.percentile(tone[z][ring],32)>L[i]+2.5: line[z] |= own
    tone = np.where(lab>0,tone,100).astype(np.float32); el = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2); side = cv2.morphologyEx(tone,cv2.MORPH_CLOSE,el(wide)); hat = side-tone; most = .5*cv2.dilate(hat,el(4))
    ink_ = (hat>np.maximum(34,most))&(tone<95)&(im[...,2].astype(int)>im[...,0]-6)&(lab>0)|(side>80)&(hat>np.maximum(16,most))&(tone<81)&(lab>0); far = cv2.morphologyEx(tone,cv2.MORPH_CLOSE,el(wide+7)); ink_ |= (far>80)&(far-tone>15)&(tone<73)&(np.abs(im[...,2].astype(int)-im[...,0]-20)<30)&(lab>0); share = np.bincount(lab[ink_],minlength=n)/size_; new = ink_&~line; new |= (share>.6)[lab]&~line&(lab>0)
    c = measure.label(new,connectivity=2); deep = np.r_[0,ndimage.maximum(cv2.distanceTransform(new.astype(np.uint8),cv2.DIST_L2,5),c,np.arange(1,c.max()+1))] if c.max() else np.zeros(1); good = (deep>2.4)&(np.bincount(c.ravel(),minlength=len(deep))>=least)
    for q in measure.regionprops(c):            # a crumb along a line that is there already, not the pale middle of one
        if good[q.label]: a,b,d,e = q.bbox; z = np.s_[max(0,a-4):d+4,max(0,b-4):e+4]; own = c[z]==q.label; ring = grow(own,3)&~own; good[q.label] = deep[q.label]>5 or line[z][ring].mean()<.33
    return full(finer(line|good[c]&new,hat,im),im,tone,el)

def full(line, im, tone, el, most=900):
    """Dark all through: a brow or a lash whose middle is a little lighter than its edge, and two lines that run side by side."""
    light = lambda r: cv2.morphologyEx(tone,cv2.MORPH_CLOSE,el(r))>80; grey = im[...,0].astype(int)-im[...,2]<9; hole = morphology.remove_small_holes(line,max_size=most)&~line; hole &= ~cv2.dilate(cv2.erode(hole.astype(np.uint8),el(4)),el(12)).astype(bool)
    return line|hole&(tone<62)&light(14)|(tone<54)&grey&light(17)

def finer(line, hat, im, low=8., long=26):
    """Fine brown lines on skin, the mouth and the crease of the lid, as far as they can be followed."""
    el = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2); light = cv2.morphologyEx(im,cv2.MORPH_CLOSE,el(9)).astype(int); skin = (light[...,2]>200)&(light[...,2]-light[...,0]>22); faint = skin&(hat>low)&(hat>.6*cv2.dilate(hat,el(3)))&(im[...,2].astype(int)>im[...,0]); some = measure.label(faint&~line,connectivity=2)
    if some.max():          # on the coat the narrow tip of a shadow is no line
        deep = np.r_[0,ndimage.maximum(cv2.distanceTransform((faint&~line).astype(np.uint8),cv2.DIST_L2,5),some,np.arange(1,some.max()+1))]; faint &= ~((deep>4.2)[some]&(light[...,2]-light[...,0]<42)&(im[...,2]>150))
    lab = measure.label(faint|line&skin&(hat>low),connectivity=2); out = line.copy()
    for q in measure.regionprops(lab):
        y0,x0,y1,x1 = q.bbox; far = np.hypot(y1-y0,x1-x0); own = q.image; had = line[q.slice]&own
        if far>=long and far*far>5*q.area and (hat[q.slice][own].max()>24): out[q.slice] |= own
    return out

def bridges(m, L, most=64):
    """Lines that stop in the dark and go on behind it, joined straight across: only through what is as dark as they are."""
    h,w = m.shape; out = np.zeros(m.shape,np.uint8); t = np.arange(3,most)[:,None]
    for b in graph(m)[0]:
        if len(b['p'])<14: continue
        for e in (0,1):
            if b['ends'][e] is not None: continue
            p = way(b['p'],e); v = way(b['w'],e); wide = mid(v,14); d = unit(p[0]-p[min(len(p)-1,18)]); dark = np.median(L[tuple(p[:12,::-1].astype(int).T)])+5; best = None
            for a in np.radians((0,-7,7,-14,14,-21,21)):
                q = np.rint(p[0]+t*(d@np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]]))).astype(int); ok = (q[:,0]>=0)&(q[:,0]<w)&(q[:,1]>=0)&(q[:,1]<h); q = q[:len(q) if ok.all() else int(ok.argmin())]
                if not len(q): continue
                on = m[q[:,1],q[:,0]]; on[:max(0,int(wide*.8)-3)] = False; stop = L[q[:,1],q[:,0]]>dark; i = int(on.argmax()) if on.any() else None
                if i is not None and not stop[:i].any() and (best is None or i*(1+abs(a))<best[0]): best = i*(1+abs(a)),q[i]
            if best: cv2.line(out,tuple(int(c) for c in np.rint(p[0])),tuple(int(c) for c in best[1]),1,max(2,int(round(wide*.8))))
    return out.astype(bool)

def resumed(m, hat, most=2000):
    """A line that fades out and comes back further on, straight ahead, is one line; and one that stops just short of another goes up to it."""
    h,w = m.shape; out = np.zeros(m.shape,np.uint8); free = []
    for b in graph(m)[0]:
        n = len(b['p'])
        if n<40: continue
        for e in (0,1):
            if b['ends'][e] is None: p,v = way(b['p'],e),way(b['w'],e); a,z = p[min(8,n//4)],p[min(240,n-1)]; d = unit(a-z); free.append((a+d*((p[0]-a)@d),d,float(np.median(v[8:60]))))
    for i,(p,d,v) in enumerate(free):
        best = None
        for q,e,u in free[i+1:]:
            r = q-p; far = float(r@d)
            if 0<far<most and d@e<(-.994 if far<280 else -.9995) and abs(r[0]*d[1]-r[1]*d[0])<.8*max(u,v)+(.02*far if far<280 else 3) and (best is None or far<best[0]): best = far,q,u
        if best:
            far,q,u = best; t = np.linspace(0,1,int(far)+2)[:,None]; x,y = np.rint(p*(1-t)+q*t).astype(int).T
            if far<5*v or np.median(hat[np.clip(y,0,h-1),np.clip(x,0,w-1)])>1.2: cv2.line(out,tuple(int(c) for c in np.rint(p)),tuple(int(c) for c in np.rint(q)),1,max(2,int(round(min(u,v)*.9))))
            continue
        t = np.arange(1,3.2*v)[:,None]; q = np.rint(p+d*t).astype(int); q = q[(q[:,0]>=0)&(q[:,0]<w)&(q[:,1]>=0)&(q[:,1]<h)]; on = m[q[:,1],q[:,0]]; k = int(on.argmin()) if len(on) and not on.all() else len(on); on[:k] = False
        if on.any(): cv2.line(out,tuple(int(c) for c in np.rint(p)),tuple(int(c) for c in q[on.argmax()]),1,max(2,int(round(v*.9))))
    return out.astype(bool)

def thin(L, low=6., high=8., reach=10, least=34):
    """Dark lines on anything, also on dark wood: L is how light the picture is, a line is darker than both its sides: on dark wood by less than on paper."""
    disc = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2); grown = lambda m,r: cv2.dilate(m.astype(np.uint8),disc(r)).astype(bool)
    side = cv2.morphologyEx(L,cv2.MORPH_CLOSE,disc(reach)); hat = (side-L)*60/np.clip(side,34,100); hat[L>cv2.medianBlur(np.clip(L*2.5,0,255).astype(np.uint8),41)/2.5-1.5] = 0          # no line between two light things: that is the thing they lie on
    m = (hat>low)&(hat>.5*cv2.dilate(hat,disc(5))); m |= grown(morphology.skeletonize(hat>low+2),2)
    faint = measure.label((hat>.55*low)&(hat>.5*cv2.dilate(hat,disc(4)))&~m,connectivity=2)                     # where a line fades and comes back
    for r in measure.regionprops(faint):
        if r.area<8: continue
        y0,x0,y1,x1 = r.bbox; f = np.s_[max(0,y0-2):y1+2,max(0,x0-2):x1+2]; own = faint[f]==r.label; ends = [q.coords.mean(0) for q in measure.regionprops(measure.label(m[f]&grown(own,1),connectivity=2))]
        far = max((size(a-b) for a in ends for b in ends),default=0)
        if far>10 and far*far>2.5*r.area: m[f] |= own
    m = cv2.GaussianBlur(m.astype(np.float32),(0,0),1.6)>.5; m |= bridges(m,L)
    rest,weak = np.zeros((2,*m.shape),bool); branches,rows = graph(m)       # a short branch paler than its line is only what lies between the line and something light
    for b in branches:
        q = tuple(b['p'][:,::-1].astype(int).T); e = [e for e in b['ends'] if e is not None]; pale = len(e)==1 and len(b['p'])<4*rows[e[0]]['w']
        if pale: x,y = rows[e[0]]['at'].astype(int); pale = np.median(hat[q])<.78*np.median(np.sort(hat[max(0,y-9):y+10,max(0,x-9):x+10],axis=None)[-60:])
        (weak if pale or len(b['p'])<24 and np.median(hat[q])<low else rest)[q] = True
    m &= ~(grown(weak,9)&~grown(rest,6))
    lab = measure.label(m,connectivity=2); n = lab.max()+1; many = np.maximum(np.bincount(lab.ravel(),minlength=n),1); dark = np.bincount(lab.ravel(),(hat>high).ravel(),n)/many; keep = np.zeros(n,bool)
    for r in measure.regionprops(lab): far = np.hypot(r.bbox[2]-r.bbox[0],r.bbox[3]-r.bbox[1]); keep[r.label] = dark[r.label]>.3 and far>least and far*far>4*r.area
    m = keep[lab]; return m|resumed(m,hat)

def cover(shape, strokes):
    """Where the strokes lie, in pixels."""
    H,W = shape; out = np.zeros(shape,bool)
    for _,cs in strokes:
        q = [fit.points(c)-.5 for c in cs]; x0,y0 = np.maximum(np.floor(np.min([v.min(0) for v in q],0)).astype(int)-1,0); x1,y1 = np.ceil(np.max([v.max(0) for v in q],0)).astype(int)+2; one = np.zeros((y1-y0,x1-x0),np.uint8); cv2.fillPoly(one,[np.rint((v-(x0,y0))*16).astype(np.int32) for v in q],1,shift=4); s = np.s_[y0:min(H,y1),x0:min(W,x1)]; out[s] |= one[:out[s].shape[0],:out[s].shape[1]]>0
    return out

def solid(cs):
    """Closed rows of curves as one area with its holes."""
    g = Polygon()
    for c in cs: q = Polygon(fit.points(c,6)); g = g.symmetric_difference(q if q.is_valid else q.buffer(0))
    return g

def drawn(g):
    """An area cut out of others, as curves again."""
    return outlines(translate(g.segmentize(2.),-.5,-.5))

def cells(room, strokes, gap=.4, under=1.2, rim=None):
    """The areas the strokes close in, each reaching a little under the lines around it but never past them. room: the number of the area at each pixel, 0 for none. rim: the edge of the figure, which closes them where a stroke ends too early.
    -> for each its outline, the numbers in it (the most frequent first; none for a splinter between lines) and its pixels; and all that is ink."""
    H,W = room.shape; ink = unary_union([solid(cs) for _,cs in strokes]); free = box(0,0,W,H).difference(ink.buffer(gap) if rim is None else ink.buffer(gap).union(rim.buffer(.05))); free = [g for g in getattr(free,'geoms',[free]) if g.area>.3]; tree = STRtree(free); out = []
    for i,g in enumerate(free):
        x0,y0,x1,y1 = g.bounds; x0,y0 = int(max(0,x0)),int(max(0,y0)); s = np.s_[y0:min(H,int(y1)+1),x0:min(W,int(x1)+1)]; m = np.zeros(room[s].shape,np.uint8); cv2.fillPoly(m,[np.rint((np.array(q.coords)-.5-(x0,y0))*16).astype(np.int32) for q in (g.exterior,*g.interiors)],1,shift=4)
        if not m.any(): continue
        ids = np.bincount(room[s][m>0]); ids[0] = 0; far = g.buffer(gap+under); y,x = np.nonzero(m); out.append((far.difference(unary_union([free[j] for j in tree.query(far) if j!=i])),[int(r) for r in np.argsort(-ids,kind='stable') if ids[r]>12] if ids.sum()>.3*m.sum() else [],(y+y0,x+x0)))
    return out,ink

def exact(line, tone, nearest, grow, reach=3):
    """The edge of the ink where the drawing itself is halfway between the ink and what lies beside it, not where two patches of colour meet."""
    el = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2); near = grow(line,reach); out = cv2.GaussianBlur(nearest(tone,near).astype(np.float32),(0,0),2.); deep = cv2.GaussianBlur(cv2.erode(np.where(near,tone,200).astype(np.float32),el(4)),(0,0),1.5); clear = out-deep; m = (np.where(clear>9,(out-tone)/np.maximum(clear,1)>.5,line)|cv2.erode(line.astype(np.uint8),el(3)).astype(bool))&near
    lab = measure.label(m,connectivity=2); own = np.zeros(lab.max()+1,bool); own[np.unique(lab[line])] = True; own[0] = False; m = own[lab]; black = float(np.percentile(tone[m],45)) if m.any() else 0
    more = cv2.morphologyEx(((tone<black+1.5)&~m).astype(np.uint8),cv2.MORPH_OPEN,el(1)); lab = measure.label(more,connectivity=2)             # as black as the ink and beside it
    for q in measure.regionprops(lab):
        y0,x0,y1,x1 = q.bbox; z = np.s_[max(0,y0-3):y1+3,max(0,x0-3):x1+3]; own = lab[z]==q.label; ring = grow(own,2)&~own
        if q.area>=40 and m[z][ring].mean()>.25: m[z] |= grow(own,1)&(tone[z]<black+5)
    return m

def solids(mask, im, wide=9, reach=14, least=500):
    """Dark shapes too broad for a line, as a lock, a brow or the lashes: each as a patch with its own outline and sharp ends. -> the patches (colour, curves), and around them the area where no stroke may leave the ink."""
    el = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2); core = cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_OPEN,el(wide)); lab = measure.label(core,connectivity=2); out,shut = [],[]
    for q in measure.regionprops(lab):
        if q.area<least or q.axis_major_length<1.8*(2*wide+1): continue
        y0,x0,y1,x1 = q.bbox; d = reach+8; pad = lambda m: np.pad(m,d); s = np.s_[max(0,y0-d):y1+d,max(0,x0-d):x1+d]; own = np.zeros(mask[s].shape,np.uint8); own[y0-s[0].start:y1-s[0].start,x0-s[1].start:x1-s[1].start] = q.image; zone = cv2.dilate(own,el(reach)); ink_ = measure.label(mask[s]&(zone>0),connectivity=2); ink_ = np.isin(ink_,np.unique(ink_[own>0])); at = (s[1].start+.5,s[0].start+.5)
        area_ = lambda m,v,t,c: [loop(k[:,::-1]-1+at,t,c) for k in measure.find_contours(np.pad(cv2.GaussianBlur(m.astype(np.float32),(0,0),v),1),.5) if len(k)>24]
        g = area_(ink_,1.1,.8,2.6)
        if g: out.append((np.median(im[s][own>0],0).astype(float),g)); shut.append(solid(area_(zone,1.,1.5,6.)).difference(unary_union([solid(area_(mask[s],1.1,.8,2.6)).buffer(.6)])))
    return out,unary_union(shut)

def kept(shape_, shut):
    """A stroke without what of it lies where none may."""
    c,cs = shape_[:2]; p = np.vstack([k[:,0] for k in cs]); (x0,y0),(x1,y1) = p.min(0),p.max(0)
    if shut.is_empty or not shut.intersects(box(x0,y0,x1,y1)): return shape_
    g = solid(cs)
    if g.intersection(shut).area<1: return shape_
    o = drawn(g.difference(shut)); return (c,o,*shape_[2:]) if o else None

def strokes(im, mask, tol=2., round_=(), loose=(), turn_=28, give=0., edges=(), mids=None, ovals=False, broad=False):
    """The shapes of the ink in mask, the darkest on top: (colour, curves). round_: boxes where nothing has a corner; loose, turn_: see meet; give: see ruled; edges: see onto; mids: a list that gets the middle lines; ovals: small rings are ellipses; broad: see solids."""
    mask = cv2.GaussianBlur(mask.astype(np.float32),(0,0),1.6)>.5; mask = ~morphology.remove_small_objects(~mask,max_size=24); patches,shut = solids(mask,im) if broad else ([],Polygon()); branches,rows = graph(mask); all_ = chains(tidy(branches,rows),rows,loose,turn_); deep = cv2.erode(im,np.ones((5,5),np.uint8)); tone = cv2.cvtColor(cv2.GaussianBlur(im,(0,0),.8),cv2.COLOR_BGR2GRAY).astype(np.float32); out = []
    for (x0,y0,x1,y1),_,path in loose:
        path = np.array(path,float); s = min((s for s in all_ if len(s['p'])>9),key=lambda s: np.hypot(*(s['p']-path[-1]).T).min()+np.hypot(*(s['p']-path[len(path)//2]).T).min()); p,w = s['p'],s['w']; far = np.flatnonzero((p[:,0]<x0)|(p[:,0]>x1)|(p[:,1]<y0)|(p[:,1]>y1)); e = int(far[0]<len(p)-1-far[-1]); q,v = way(p,e)[far[0] if e==0 else len(p)-1-far[-1]:],way(w,e)[far[0] if e==0 else len(p)-1-far[-1]:]
        s.update(p=way(np.vstack([path,q]),e),w=way(np.r_[np.full(len(path),np.median(v[:30])),v],e))
    for s in all_: lines(s,tol,round_,give,ovals)
    for s in all_:
        for e in (0,1):
            if edges and not s['closed'] and s['ends'][e] is None: onto(s,e,edges)
    tie(all_,rows)
    if mids is not None: mids += [c for s in all_ for c,_ in s['parts']]
    for s in all_:
        tips(s,tone)
        for p in tones(s,im,deep):
            o = outlines(shape(p))
            if o: out.append((p['rgb'],o,id(s),s.get('under',[])))
    out.sort(key=lambda s: -np.mean(s[0][4:] if len(s[0])>3 else s[0]))
    for _ in range(6):                          # a line that ends at another one lies under it
        for s in list(out):
            i = next(k for k,q in enumerate(out) if q is s); over = [k for k,q in enumerate(out) if q[2] in s[3] and s[2] not in q[3]]
            if over and min(over)<i: out.insert(min(over),out.pop(i))
    return patches+[s[:2] for s in out for s in [kept(s,shut)] if s]
