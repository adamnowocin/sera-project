"""Which drawing of the walk may follow which: the next one of the film for nothing, one from elsewhere that looks and moves like it for a price in seconds.
Usage: python3 joins.py OUT/feet.json WALK.js   (feet.json comes from soles.py). Puts feet and next into the finished walk.js; again after every full run of walk.py.
A mirrored drawing has 1000 added to its number. The boot she stands on keeps its place on the floor in every join, so what is left to compare is her look, the way she faces and how far her body goes."""
import base64, json, sys
import cv2, numpy as np
BACK,MIRROR = 6.4,1000
SETS_OFF = set(range(0,8))|set(range(120,127))    # both films begin with her standing: these drawings follow only each other
SEAMS = ({119,120},{239,240})                     # drawings next to each other in the list, but from two films
STEP = .115                                       # metres her body goes in one drawing of a walk

gap = lambda a,b: (b-a+540)%360-180

def looks(d):
    """Every drawing and its mirror image as 20 numbers; the unit is what usually changes between two drawings of a film."""
    P,X,Y = 40,(-.5,.5),(-1.7,.1); w,h = int((X[1]-X[0])*P),int((Y[1]-Y[0])*P); K = [k for k,v in enumerate(d['image']) if v]
    def small(k):
        a = cv2.imdecode(np.frombuffer(base64.b64decode(d['image'][k]),np.uint8),-1).astype(np.float32); a[...,:3] *= a[...,3:]/255; z = P/d['metre']; x,y = d['box'][k][:2]
        o = cv2.warpAffine(cv2.GaussianBlur(a,(0,0),6),np.float32([[z,0,x*z-X[0]*P],[0,z,y*z-Y[0]*P]]),(w,h)); o[...,3] *= 1.5; return o/255
    V = [small(k) for k in K]; V = np.stack([v.reshape(-1) for v in V]+[v[:,::-1].reshape(-1) for v in V]); mean = V.mean(0); C = (V-mean)@np.linalg.svd(V-mean,full_matrices=False)[2][:20].T; at = {k:i for i,k in enumerate(K)}
    C /= np.median([np.linalg.norm(C[at[k+1]]-C[at[k]]) for a,b in ((0,120),(120,240)) for k in range(a+8,b-1) if k in at and k+1 in at]); return {**{k:C[i] for k,i in at.items()},**{k+MIRROR:C[len(K)+i] for k,i in at.items()}}

def main():
    source = open(sys.argv[2]).read(); start = source.index('=')+1; d = json.loads(source[start:].rstrip().rstrip(';')); feet = json.load(open(sys.argv[1])); look = looks(d); half = [a for _,a in d['turn']].index(180)+1
    def side(k, a, p, m):
        f = [q and ((-q[0] if m else q[0]),q[1]) for q in feet.get(str(k),[None,None])]; return dict(k=k,id=k+MIRROR*m,a=gap(0,-a) if m else a,p=p if p is None else (p+5*m)%10,m=m,v=look[k+MIRROR*m],f=f[::-1] if m else f)
    walk = [side(k,a,p,m) for k,a,p,*_ in d['walk'] for m in (0,1)]; ring = [side(k,a,None,m) for k,a in d['turn'][:half] for m in (0,1)]; at = {n['id']:n for n in walk+ring}
    foot = lambda n: 0 if n['p']<5 else 1

    def lock(a, b, z=1.4):
        """How far her body goes when the boot stays where it is, seen from the middle of the room."""
        r = (2+b[1])/(2+a[1]); return np.array([a[0]*r-b[0],BACK-(BACK-z)*r-z])
    go = lambda n,e: lock(n['f'][foot(n)],e['f'][foot(n)]) if n['f'][foot(n)] and e['f'][foot(n)] else None
    def film(n, s):
        e = at.get(n['id']+s); a,b = (n,e) if s>0 else (e,n)
        return e if e and n['p'] is not None and e['p'] is not None and {n['k'],e['k']} not in SEAMS and (b['p']-a['p'])%10 in (0,1) and go(a,b) is not None else None
    ahead = lambda a,l: np.array([-np.sin(np.radians(a)),np.cos(np.radians(a))])*l
    astray = lambda u,a,l,slack: .12*(max(np.linalg.norm(u-ahead(a,l))-slack,0)/.04)**2      # her body goes the way she faces, not back or aside
    price = lambda look,turn,move=0: .08*max(look-.3,0)**2+.1*(turn/11)**2+.14*(move/.04)**2
    far = lambda a,b: np.linalg.norm(a['v']-b['v'])
    turned = lambda a,b: abs(gap(a['a'],b['a']))
    out = {}

    for n in walk:
        if n['m']: continue
        s = film(n,1); out[n['k']] = [[s['id'],0]] if s else []; c = []
        if n['k'] in SETS_OFF and s: continue
        for e in walk:
            if e['k'] in SETS_OFF or e is s or (e['p']-n['p'])%10!=1: continue
            u = go(n,e)
            if u is None or turned(n,e)>26 or not .045<np.linalg.norm(u)<.165: continue
            # The best of three likenesses: of the drawing after to what the film shows next, of the drawing before to what the film shows before it, and of the two to each other.
            r = film(e,-1); q = [(max(far(n,e)-.1,0),max(turned(n,e)-6,0),np.linalg.norm(u-ahead(e['a'],STEP)))]
            if s: q.append((far(s,e),turned(s,e),np.linalg.norm(u-go(n,s))))
            if r: q.append((far(r,n),turned(r,n),np.linalg.norm(u-go(r,e))))
            c.append((.04+min(price(*v) for v in q)+astray(u,n['a']+gap(n['a'],e['a'])/2,STEP,.05),e['id']))
        out[n['k']] += [[j,round(float(q),3)] for q,j in sorted(c)[:9] if q<.9]; c = []
        # Into standing: the boot in the air comes down.
        for t in ring:
            f = foot(n); both = [i for i in (0,1) if n['f'][i] and t['f'][i]]
            if f not in both:
                if n['p'] not in (0,5) or not both: continue
                f = both[0]
            if turned(n,t)<=32: c.append((.02+price(max(far(n,t)-.5,0),turned(n,t)*.8)+astray(lock(n['f'][f],t['f'][f]),n['a'],.06,.035),t['id']))
        out[n['k']] += [[j,round(float(q),3)] for q,j in sorted(c)[:3] if q<.7]
    for t in ring:
        if t['m']: continue
        c = []
        for e in walk:
            f = foot(e); begins = e['id'] in (1,121) and t['k']==242
            if (e['k'] in SETS_OFF and not begins) or not t['f'][f] or not e['f'][f] or turned(t,e)>32: continue
            c.append((.02 if begins else .02+price(max(far(t,e)-.5,0),turned(t,e)*.8)+astray(lock(t['f'][f],e['f'][f]),e['a'],.05,.035),e['id']))
        c.sort(); best = c[:6]; seen = set()
        # One more for every moment of the step, so that she can set off with either boot.
        for q,j in c:
            p = at[j]['p']
            if p not in seen and (q,j) not in best and q<.7: best.append((q,j))
            seen.add(p)
        out[t['k']] = [[j,round(float(q),3)] for q,j in best if q<.8]
    # A small step in place that frees the boot she stands wide on: from here she turns or walks to the side that is only a mirror image of the films.
    mid = at[241+MIRROR]; out['mid'] = [[k+MIRROR,round(float(.04+.08*max(far(mid,at[k+MIRROR])-.5,0)**2+(.03 if k in (244,122) else 0)),3)] for k in (244,245,246,247,122,123,124,125,126)]
    d = {k:v for k,v in d.items() if k not in ('off','feet','next')}; new = {}
    for k,v in d.items():
        new[k] = v
        if k=='turn': new.update(feet=feet,next=out)
    open(sys.argv[2],'w').write(source[:start]+json.dumps(new,separators=(',',':'))+source[source.rindex('}')+1:]); print(sum(map(len,out.values())),'joins; nothing follows',[k for k,v in out.items() if not v])

if __name__=='__main__': main()
