"""Sera's eyes in a drawing of her in motion: found by themselves and drawn as those of the standing Sera, from ellipses in her own colours. Lashes and lids stay strokes of the drawing.
All sizes are pixels at 4496 to the metre, as her drawing is read (lines.py)."""
import cv2, numpy as np
from scipy.optimize import least_squares
from shapely import affinity
from shapely.geometry import Point, Polygon
from skimage import measure
import ink, trace


HIGH = 57.6                                     # half the height of her iris with its rim
RING,DEEP,DIM,LIGHT,GLOW,PUPIL,SPARK = [tuple(int(c[i:i+2],16) for i in (4,2,0)) for c in ('1f1d24','53647f','7b91ac','b3cbe2','ccd9e7','21232f','faffff')]
G = cv2.GaussianBlur
el = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2)

def look(a):
    """What each pixel can be: the white, the blue of an iris, ink, and skin."""
    b,g,r = [a[...,i].astype(int) for i in range(3)]; low,high = a.min(-1).astype(int),a.max(-1).astype(int); return (low>205)&(high-low<26), (b-r>18)&(b>95)&(g>r-4), high<92, (r-b>22)&(r>200)

def fleshy(a):
    """Her skin, not the cream of the blouse."""
    return a.size and ((a[...,2].astype(int)-a[...,0]>42)&(a[...,2]>225)).mean()>.15

def find(a, k=4):
    """Where an iris may be: at blue beside white, and, as in profile it is but a dark sliver, at the ends of any white. Skin has to be around."""
    s = cv2.resize(a,None,fx=1/k,fy=1/k,interpolation=cv2.INTER_AREA); white,blue,ink_,skin = look(s); near = cv2.dilate(white.astype(np.uint8),el(5))>0; face = cv2.boxFilter((s[...,2].astype(int)-s[...,0]>42).astype(np.float32)*(s[...,2]>225),-1,(61,61)); out = []
    for q in measure.regionprops(measure.label(cv2.morphologyEx((blue&near).astype(np.uint8),cv2.MORPH_CLOSE,el(3)),connectivity=2)):
        h,w = q.bbox[2]-q.bbox[0],q.bbox[3]-q.bbox[1]; y,x = [int(v) for v in q.centroid]
        if q.area>28 and 9<h<34 and 2<w<32 and h>w*.6 and face[y,x]>.15 and q.solidity>.55: out.append((x*k+k/2,y*k+k/2))
    for q in measure.regionprops(measure.label(cv2.morphologyEx(white.astype(np.uint8),cv2.MORPH_OPEN,el(1)),connectivity=2)):
        y0,x0,y1,x1 = q.bbox; y = (y0+y1)/2
        if 40<q.area<700 and 6<y1-y0<34 and 3<x1-x0<34 and face[int(y),int((x0+x1)/2)]>.12: out += [(float(x*k),y*k-6) for x in (x0-4,x1+4,*(x0+(x1-x0)*f for f in (.2,.4,.6,.8)))]
    return out

def eyes(a):
    """Her eyes in a drawing, from left to right: of all places where an ellipse fits, those that hold neither skin nor much white."""
    out,places = [],[]
    for at in find(a):
        if all(np.hypot(at[0]-q[0],at[1]-q[1])>5 for q,_ in places) and len(p := edge(a,at))>=14: places.append((at,p))
    for e in (eye(a,at,p,slim) for at,p in places for slim in (True,False)):
        if not e: continue
        x,y,w,h,t = e['ring']; m = np.zeros(a.shape[:2],np.uint8); cv2.ellipse(m,((x,y),(2*w,2*h),np.degrees(t)),1,-1); m &= filled(e['open'],m.shape); s = np.s_[max(0,int(y-h)):int(y+h),max(0,int(x-h)):int(x+h)]; m = m[s]>0; white,_,dark,skin = look(a[s]); around = a[max(0,int(y)-90):int(y)+130,max(0,int(x)-120):int(x)+120]
        band = np.zeros(a.shape[:2],np.uint8); cv2.ellipse(band,((x,y),(2*w-7.4,2*h-7.4),np.degrees(t)),1,5); band = (band[s]>0)&m; rim = (a[s].max(-1)<112)[band].mean() if band.any() else 0
        if m.sum()<200 or rim<.5 or dark[m].mean()>.85 or skin[m].mean()>.12 or white[m].mean()>.27 or not fleshy(around): continue
        out.append((e['off']-4*rim+4*white[m].mean(),x,y,e))
    best = []
    for q in sorted(out,key=lambda q: q[0]):
        if all(np.hypot(q[1]-r[1],q[2]-r[2])>150 for r in best): best.append(q)
    return [q[3] for q in sorted(best[:2],key=lambda q: q[1])]

def edge(a, at, reach=90):
    """Points where the dark rim gives way to white or skin, looked for along rays from the middle."""
    s = G(a,(0,0),1.).astype(np.float32); L,cold = s.max(-1),s[...,0]-s[...,2]; out = []
    for u in np.radians(np.arange(-40,221,3)):
        r = np.arange(3,reach,.5); x,y = at[0]+r*np.cos(u),at[1]+r*np.sin(u); v = cv2.remap(L,x[None].astype(np.float32),y[None].astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)[0]; blue = cv2.remap(cold,x[None].astype(np.float32),y[None].astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)[0]; dark = v<120; i = 0
        while i<len(r):
            if not dark[i]: i += 1; continue
            j = i
            while j<len(r) and dark[j]: j += 1
            n = (j-i)*.5
            if 3<n<17 and j+12<len(r) and v[j+4:j+12].min()>165 and blue[j+4:j+12].max()<16 and r[j]>6: out.append((x[j]-.25*np.cos(u),y[j]-.25*np.sin(u))); break
            i = j
            if n>=17 and r[i-1]>30: break
    return np.array(out)

def fitted(p, at, slim):
    """The ellipse of the rim, leaning as the head does, looked for among the slim ones or among the others. Its height is hers in every drawing; how wide it is shows how far the head is turned."""
    def off(v):
        x,y,w,h,t = v; q = p-(x,y); c,n = np.cos(t),np.sin(t); d = np.hypot((q[:,0]*c+q[:,1]*n)/w,(q[:,1]*c-q[:,0]*n)/h)-1; return np.r_[d*np.sqrt(w*h),(h-HIGH)*.5,max(0,w-h*.9)*3,t*28]
    low,high = (at[0]-40,at[1]-50,7 if slim else 19,HIGH*.8,-.5),(at[0]+40,at[1]+50,21 if slim else HIGH*.95,HIGH*1.25,.5); best = min((least_squares(off,(at[0],at[1]+dy,w,HIGH,t),loss='soft_l1',f_scale=1.5,bounds=(low,high)) for w in ((13,) if slim else (24,40)) for dy in (-10,8) for t in (-.25,0,.25)),key=lambda q: q.cost); return best.x,float(np.median(np.abs(off(best.x)[:len(p)])))

def filled(g, size, at=(0,0)):
    m = np.zeros(size,np.uint8)
    for q in getattr(g,'geoms',[g]):
        if q.geom_type=='Polygon' and len(q.exterior.coords)>3: cv2.fillPoly(m,[np.rint(np.array(q.exterior.coords)-at).astype(np.int32)],1)
    return m

def eye(a, at, p, slim):
    """One eye, or None when what was found is none."""
    (x,y,w,h,t),off = fitted(p,at,slim)
    return None if off>3.2 or min(x-w-60,y-h-30)<0 or x+w+60>a.shape[1] or y+h+40>len(a) else shaped(a,(x,y,w,h,t),off)

def lidded(a, x, y, w, h, t, ink_=66):
    """How low the upper lid is: the lower edge of the lashes at the left edge of the iris, in its middle and at its right edge, in halves of its height, or None. Read from her skin above the eye downwards, so that the pupil and the rim are not taken for lashes, also where the lid is half down."""
    r = int(max(w,h)*2.2)+20; c = cv2.warpAffine(a,np.float32([[1,0,r-x],[0,1,r-y]]),(2*r,2*r),flags=cv2.INTER_LINEAR,borderValue=(40,220,40)); L = G(c.max(-1).astype(np.float32),(0,0),1.); warm = (c[...,2].astype(int)-c[...,0]>22)&(c[...,2]>165); dots = []
    for u in range(int(-w*1.35),int(w*1.35)+1,2):
        i = r+u; j = int(r-h*1.35); stop = int(r+h*.9); seen = 0
        while j<stop:
            if warm[j,i]: seen += 1
            elif L[j,i]<ink_ and seen>3:
                k = j
                while k<stop and L[k,i]<ink_: k += 1
                if k-j>=10:
                    if not warm[k+3:k+9,i].any(): dots.append((u,j-r,k-r))
                    break
                j = k; seen = 0; continue
            elif L[j,i]<ink_: seen = 0
            j += 1
    if len(dots)<8: return None
    d = np.array(dots,float); thick = d[:,2]-d[:,1]; d = d[np.abs(thick-np.percentile(thick,35))<np.percentile(thick,35)*.45]
    if len(d)<8: return None
    line = lambda p,n: np.polyfit(p[:,0],p[:,2],n); best = max((abs(d[:,2]-np.polyval(line(d[[i,j]],1),d[:,0]))<4 for i in range(0,len(d),2) for j in range(i+3,len(d),2)),key=lambda m: m.sum()); q = np.r_[0,line(d[best],1)]
    if best.sum()>12 and np.ptp(d[best,0])>w:          # a slight bow, where enough of it is seen
        near = abs(d[:,2]-np.polyval(q,d[:,0]))<7; v = line(d[near],2)
        if abs(v[0])*w*w<h*.12: q,best = v,near
    return [round(float(np.polyval(q,u))/h,3) for u in (-w,0,w)],int(best.sum()),float(np.std(d[best,2]-np.polyval(q,d[best,0]))),d[best]

def shaped(a, ring, off=0, hung=False):
    """The ellipses of an eye with this rim, and what of them is seen between the lids. hung: the upper lid may hang over the iris and is looked for first."""
    x,y,w,h,t = ring[:5]; lid = ring[5] if len(ring)>5 else None; lean = np.degrees(t)
    if hung and lid is None and w>=12 and (seen_lid := lidded(a,x,y,w,h,t)) and seen_lid[1]>12: lid = seen_lid[0]
    s = np.s_[int(y-h-30):int(y+h+40),int(x-w-60):int(x+w+60)]; oy,ox = s[0].start,s[1].start; c = a[s]; white,blue,dark,skin = look(c); L = G(c.max(-1).astype(np.float32),(0,0),.8)
    # What the lids leave open: from the lower edge of the lashes, which are thicker than any rim, down to the skin.
    up,low = [],[]; span = np.hypot(w*np.cos(t),h*np.sin(t)); xs = np.arange(int(-span*1.02),int(span*1.02)+1,2)
    beside = w<21; mid = xs                             # a sliver: the lid is read beside it, where nothing but the lid is dark
    if beside: xs = np.r_[np.arange(int(-span-34),int(-span-3),2),np.arange(int(span+4),int(span+22),2)]
    for u in xs:
        i = int(u+x-ox); m = int(y-oy+h*.25); col = L[:,i]<96; run = 0; top = None
        for j in range(m,max(0,int(y-oy-h-6)),-1):
            run = run+1 if col[j] else 0
            if run>=(9 if beside else 15) and j+run<y-oy+h*.1: top = j+run; break
        up.append(top)
    for u in mid: m = int(y-oy+h*.25); q = np.flatnonzero(skin[m:,int(u+x-ox)]); low.append(m+q[0] if len(q) else c.shape[0]-1)
    even = lambda at,v,d: np.polyval(np.polyfit(at[r],v[r],d),mid) if (r := np.abs(v-np.nanmedian(v))<h*.45).sum()>3 else np.full(len(mid),np.nanmedian(v)); up = np.array(up,float); low = np.array(low,float); up,low = (even(xs,up,1 if beside or np.isfinite(up).mean()<.7 else 2) if np.isfinite(up).sum()>3 else np.full(len(mid),y-oy-h*.6))+oy,even(mid,low,2)-4+oy; up = up if lid is None else y+h*np.polyval(np.polyfit((-w,0,w),lid,2),xs if len(up)==len(xs) and not beside else mid); xs = mid; between = lambda d: Polygon([*zip(xs+x,up+d),*zip(xs[::-1]+x,low[::-1])]).buffer(0); opened = between(-5)
    k = 1-7.4/w,1-7.4/h; oval = lambda u,v,W_,H_,turn=lean: affinity.translate(affinity.rotate(affinity.scale(Point(0,0).buffer(1,quad_segs=32),W_,H_),turn,origin=(0,0)),x+u*np.cos(t)-v*np.sin(t),y+u*np.sin(t)+v*np.cos(t))
    ring,iris = oval(0,0,w,h),oval(0,0,w*k[0],h*k[1]); seen_ = lambda g: g.intersection(opened)
    top = float(np.median((up[len(up)//2-3:len(up)//2+4]-y)/h)) if hung else -1.; py = h*np.clip(top+(1-top)*.42,.1,.62); drop = py-h*.1   # under a lowered lid she looks lower: the pupil stays in the part that is open
    pw,ph,px = w*.27,h*min(.23,(1-top)*.21),0.
    parts = [(RING,ring),(DEEP,iris),(DIM,oval(px*.5,h*.86,w*1.14,h*.65).intersection(iris)),(LIGHT,oval(px*.5,h*.86,w*.8,h*.58).intersection(iris)),(GLOW,oval(px*.5,h*.8,w*.4,h*.28).intersection(iris)),(PUPIL,oval(px,py,pw,ph)),(SPARK,oval(-w*.48,-h*.05+drop*.95,max(w*.24,4.),h*min(.15,(1-top)*.135),lean-14*w/h).intersection(ring))]
    hole = between(1).intersection(oval(0,0,w+3,h+3))
    # What the picture's own iris leaves beside this one: dark or blue between the lids, touching it.
    far = np.arange(-1.6*span,1.6*span,2); line = lambda v: np.polyval(np.polyfit(mid,v,2),far); u_,l_ = line(up)+4,line(low)-3; band = Polygon([*zip(far+x-ox,u_-oy),*zip(far[::-1]+x-ox,np.maximum(l_,u_)[::-1]-oy)]).buffer(0)
    m = filled(affinity.translate(hole,-ox,-oy),c.shape[:2])>0; left = (filled(band,c.shape[:2])>0)&~skin&((L<165)|blue)&~m; tags = measure.label(left,connectivity=2); near = np.unique(tags[cv2.dilate(m.astype(np.uint8),el(3))>0]); rest = np.isin(tags,near[near>0])&(np.convolve(((white|blue)&(filled(band,c.shape[:2])>0)).any(0),np.ones(13),'same')>0); rest = (cv2.dilate(rest.astype(np.uint8),el(3))>0)&~skin if lid is not None and w>=21 else np.zeros_like(m)
    return dict(ring=(x,y,w,h,t),open=opened,off=off,shapes=[(np.array(rgb,float),curves(g)) for rgb,q in parts for g in [seen_(q)] if g.area>6],hole=hole,rest=(oy,ox,rest))

def curves(g, k=5):
    """Fitted k times as large, so that a small ellipse stays round."""
    return [c/k for c in ink.drawn(affinity.scale(g,k,k,origin=(0,0)))]

def without(a, e):
    """The drawing with the white of the eye where the iris was, so that the strokes know nothing of it."""
    m = filled(e['hole'],a.shape[:2])>0; oy,ox,rest = e['rest']; m[oy:oy+rest.shape[0],ox:ox+rest.shape[1]] |= rest
    x,y,w,h,t = e['ring']; h = np.hypot(h*np.cos(t),w*np.sin(t)); a = a.copy()
    for j in range(max(0,int(y-h-8)),min(len(a),int(y+h+9))):
        i = np.flatnonzero(m[j])
        if not len(i): continue
        ends = [np.median(a[j,max(0,n-6):n+7],0) if a[j,max(0,n-6):n+7].min()>150 else None for n in (i[0]-9,i[-1]+9)]; ends = [v if v is not None and look(v[None,None].astype(np.uint8))[3][0,0]==False else np.array((252,253,253.)) for v in ends]; t = np.linspace(0,1,len(i))[:,None]; a[j,i] = (ends[0]*(1-t)+ends[1]*t).round()
    return a

def turned(seen, im, head, rings=None, r=900):
    """Her eyes when her head leans: x, y of her face and by how many degrees it leans to the right. They are read with the head upright and turned back. Gives them and the drawing without irises. rings: the irises, where they are known, from her face, with the head upright; a sixth value says how low the upper lid is, at the left edge, in the middle and at the right edge, in halves of the height."""
    x,y,lean = head; M = cv2.getRotationMatrix2D((x,y),lean,1); M[:,2] += r-np.array((x,y)); N = cv2.invertAffineTransform(M); a = cv2.warpAffine(seen,M,(2*r,2*r),flags=cv2.INTER_CUBIC,borderValue=(40,220,40)); out = []
    some = eyes(a) if rings is None else [shaped(a,(r+q[0],r+q[1],*q[2:]),hung=True) for q in rings]
    for e in some:
        b = without(a,e); own = cv2.warpAffine((b!=a).any(-1).astype(np.uint8)*255,N,im.shape[1::-1],flags=cv2.INTER_LINEAR)>90; back = cv2.warpAffine(b,N,im.shape[1::-1],flags=cv2.INTER_LINEAR); im = np.where(own[...,None],back,im); u = e['ring']
        out.append(dict(e,ring=(*(N[:,:2]@(u[0],u[1])+N[:,2]),u[2],u[3],u[4]+np.radians(lean)),shapes=[(c,[q@N[:,:2].T+N[:,2] for q in g]) for c,g in e['shapes']]))
    return out,im
