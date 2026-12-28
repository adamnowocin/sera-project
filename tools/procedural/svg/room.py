"""What is drawn by hand in the room, from plain figures: the pattern of the rug, laid flat and put into the picture's perspective, and its edge, the chain of the lamp and what hangs on the cork board."""
import cv2, numpy as np
from shapely import affinity
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union, transform
import ink, trace as t
from hands import smooth, poly

FLAT = 4000,1600                                                        # the rug from straight above
RUG = np.float32([(2780,3522),(5924,3522),(6350,4156),(2476,4156)])     # its corners in the room
LAY = cv2.getPerspectiveTransform(np.float32([(0,0),(FLAT[0],0),FLAT,(0,FLAT[1])]),RUG)
FRAMES = (126,80,3878,1495,34,24,32),(406,280,3592,1260,32,20,28)       # the two broad bands: box, how wide at the sides, at the top, at the bottom
RINGS = (193,130,3806,1432),(376,258,3624,1285)                         # the two thin lines the pattern runs between
FRONT = 42                                                              # how far its rolled front edge goes up
ACROSS = np.linspace(378,3626,13),(194,1358.5)                          # the flowers along the long sides, and the middle of the rows
DOWN = np.linspace(368,1250,5),(284.5,3715)
CHAIN = 1334.6,1922.,2091.; DROP = 1336,2108.5,5.2,9.3                  # its beads, and the drop at its end: x, y, half its width and height
PINS = (391,1152.5),(570,1147.6),(726,1120),(253,1406),(692,1537),(514.5,1658),(323,1706)    # on the cork board
FINE = ((4020,440,5700,1830),3.),                                          # the view from the window: small things, faint edges
BOWL = [(.64,.8),(.4,1),(.16,.84),(.08,.5),(.16,.16),(.36,0),(.56,.14),(.65,.42)]; ARCH = lambda x: [(x,.6),(x+.1,.89),(x+.27,1),(x+.43,.88),(x+.48,.6),(x+.48,0)]
LETTERS = dict(T=(.95,[[(0,1.42),(.86,1.42)],[(.43,1.42),(.43,0)]]),i=(.42,[[(.16,1),(.16,0)],[(.16,1.38),(.16,1.4)]]),m=(1.3,[[(.12,1),(.12,0)],ARCH(.12),ARCH(.6)]),e=(.84,[[(.1,.53),(.69,.53)],[(.69,.53),(.62,.86),(.39,1),(.17,.85),(.08,.5),(.17,.15),(.4,0),(.66,.13)]]),
    t=(.6,[[(.22,1.38),(.22,.7),(.22,.24),(.3,.04),(.47,.02)],[(.02,1),(.46,1)]]),a=(.84,[BOWL,[(.66,1),(.66,0)]]),b=(.84,[[(.12,1.42),(.12,0)],[(.78-x,y) for x,y in BOWL]]),l=(.42,[[(.16,1.42),(.16,0)]]))

line = lambda p,w: LineString(p).buffer(w/2,cap_style='flat',join_style='mitre')
oval = lambda x,y,a,b: affinity.scale(LineString([(x,y),(x,y+1e-3)]).buffer(1,32),a,b,origin=(x,y))
place = lambda g: transform(lambda x,y: tuple(cv2.perspectiveTransform(np.float64([np.stack([x,y],1)]),LAY)[0].T),g.segmentize(6.))

def flower(x, y, a, b, w=10):
    """Four petals in a diamond, a half wide and b half high, and four seeds."""
    q = []
    for sx,sy in ((1,-1),(1,1),(-1,1),(-1,-1)):
        up,side,nick = np.array([0,sy*b]),np.array([sx*a,0]),np.array([sx*.4*a,sy*.37*b]); half = [poly([[up,up+(sx*.09*a,-sy*.22*b),nick+(-sx*.1*a,sy*.2*b),nick]],7),poly([[nick,nick+(sx*.2*a,sy*.06*b),side-(sx*.22*a,-sy*.12*b),side]],7)]
        q += [np.vstack(half) if sx*sy<0 else np.vstack(half)[::-1]]
    ring = Polygon(np.vstack(q)+(x,y)); seeds = [oval(x+dx,y+dy,*r) for dx,dy,r in ((0,-.3*b,(5,.16*b)),(0,.3*b,(5,.16*b)),(-.25*a,0,(.13*a,5)),(.25*a,0,(.13*a,5)))]
    return [ring.buffer(w/2,join_style='mitre').difference(ring.buffer(-w/2,join_style='mitre')),*seeds]

def wave(at, near, mid, far, w=10, upright=False, ends=(True,True)):
    """The line that swings from one side of the row to its middle between two flowers and back, on both sides, with a small tooth at each bend."""
    out = []; put = (lambda p: [(b,a) for a,b in p]) if upright else (lambda p: p)
    for edge,s in ((near,1),(far,-1)):
        low = mid-s*(12 if upright else 7.5); xs = [at[0]-(at[1]-at[0]),*at,at[-1]+(at[-1]-at[-2])]
        for i,(a,b) in enumerate(zip(xs,xs[1:])):
            a,b = a+22,b-22; m = (a+b)/2; left,right = i>0 or None,i<len(xs)-2 or None; h = (m-a)
            if left: out.append(line(put(poly([[(a,edge),(a+.42*h,edge+.55*(low-edge)),(m-.42*h,low),(m,low)]],16)),w))
            if right: out.append(line(put(poly([[(m,low),(m+.42*h,low),(b-.42*h,edge+.55*(low-edge)),(b,edge)]],16)),w))
            if left and right: out.append(Polygon(put([(m-20,edge),(m,edge+s*24),(m+20,edge)])).difference(Polygon(put([(m-7,edge),(m,edge+s*9),(m+7,edge)]))))
    return out

def pattern():
    """All that is gold on the rug, laid flat."""
    g = [box(x0,y0,x1,y1).difference(box(x0+s,y0+a,x1-s,y1-b)) for x0,y0,x1,y1,s,a,b in FRAMES]+[box(x0-6,y0-5,x1+6,y1+5).difference(box(x0+6,y0+5,x1-6,y1-5)) for x0,y0,x1,y1 in RINGS]
    (x0,y0,x1,y1),(a0,b0,a1,b1) = RINGS; field = box(x0,y0,x1,y1).difference(box(a0,b0,a1,b1))
    for y,near,far in ((ACROSS[1][0],y0,b0),(ACROSS[1][1],b1,y1)): g += wave(ACROSS[0],near,y,far)+[f for x in ACROSS[0] for f in flower(x,y,66,55)]
    for x,near,far in ((DOWN[1][0],x0,a0),(DOWN[1][1],a1,x1)): g += wave(DOWN[0],near,x,far,upright=True)+[f for y in DOWN[0] for f in flower(x,y,67,56)]
    for x in (246,3753):
        for y in ACROSS[1]: g += flower(x,y,33,36,9)[:1]+[oval(x,y,8,8)]
    return unary_union([o.buffer(0) for o in g]).intersection(box(*FRAMES[0][:4]))

def round_(x, y, a, b):
    """An ellipse as four curves."""
    c = .5523; q = np.array([(1,0),(1,c),(c,1),(0,1)]); turn = np.array([(0,1),(-1,0)]); return [np.array([q@np.linalg.matrix_power(turn,i)*(a,b)+(x,y) for i in range(4)])]

def painted(g, size, k):
    """The pixels of an area in a picture k times as large as the room."""
    m = np.zeros(size,np.uint8)
    for q in sorted(getattr(g,'geoms',[g]),key=lambda q: -Polygon(q.exterior).area if q.geom_type=='Polygon' else 0):
        for ring,v in ((q.exterior,1),*((r,0) for r in q.interiors)): cv2.fillPoly(m,[np.rint(np.array(ring.coords)*k*16).astype(np.int32)],v,shift=4)
    return m.astype(bool)

def among(a, own, s):
    """Every pixel as the mean of those of its own kind around it."""
    w = own.astype(np.float32); return np.dstack([t.G(a[...,i]*w,s) for i in range(3)])/np.maximum(t.G(w,s),1e-4)[...,None]

def fringe(a, flat):
    """The dark folds at the two short sides, read from the rug laid flat: thin wedges."""
    out = []; L = t.seen(flat)[...,0]
    for x,s in ((12,1),(FLAT[0]-12,-1)):
        q = np.sort((x+s*8,x+s*76)); v = t.G(L[:,q[0]:q[1]].mean(1)[:,None],3.)[:,0]; d = t.G(v[:,None],26.)[:,0]-v; at = [i for i in range(30,FLAT[1]-60) if d[i]>1.6 and d[i]==d[max(0,i-16):i+17].max()]
        for i in at:
            far = 62+22*((i*7)%5)/4; h = float(np.clip(3+1.5*d[i],5,11)); p = [(x,i-h),(x+s*far*.6,i-h*.8),(x+s*far,i),(x+s*far*.6,i+h*.55),(x,i+h)]; c = np.median(flat[i-2:i+3,q[0]:q[1]-30].reshape(-1,3),0); out.append((c.astype(float),place(Polygon(np.vstack([poly(smooth(p[:3]),6),poly(smooth(p[2:]),6)])))))
    return out

def rug(a, k):
    """-> the picture without the pattern, and the pattern as shapes, lit as the picture is."""
    g = pattern(); laid = place(g); x0,y0,x1,y1 = [int(v) for v in (RUG[:,0].min()-20,RUG[:,1].min()-20,RUG[:,0].max()+20,RUG[:,1].max()+20)]; s = np.s_[round(y0*k):round(y1*k),round(x0*k):round(x1*k)]; at = lambda o: affinity.translate(o,-x0,-y0)
    im = a[s].astype(np.float32); size = im.shape[:2]; L = t.seen(a[s])[...,0]; F = FRAMES[0]; I = FRAMES[1]; border = painted(at(place(box(*F[:4]).buffer(6).difference(box(I[0]+I[4]+6,I[1]+I[5]+6,I[2]-I[4]-6,I[3]-I[6]-6)))),size,k)
    gold = painted(at(laid.buffer(2.6)),size,k)|border&t.grow(L-cv2.morphologyEx(L,cv2.MORPH_OPEN,t.disc(9*k))>4,3); front = painted(at(place(box(0,FLAT[1]-FRONT-8,*FLAT))),size,k); inside = painted(at(place(box(8,16,FLAT[0]-8,FLAT[1]-6))),size,k); plain = inside&~gold&~front; bare = among(im,plain,4*k); bare = np.where((t.G(plain.astype(np.float32),4*k)>.02)[...,None],bare,among(im,plain,14*k))
    m = np.linalg.inv(np.diag([k,k,1.])@LAY); flat = cv2.warpPerspective(a,m,FLAT,flags=cv2.INTER_AREA); folds = fringe(a,flat); edge = painted(at(unary_union([f.buffer(3) for _,f in folds])),size,k); bare = np.where((edge&inside)[...,None],among(im,plain&~edge,9*k),bare)
    new = a.copy(); new[s] = np.where(inside[...,None],bare,im).round().clip(0,255)
    bands = painted(at(place(unary_union([box(x0_,y0_,x1_,y1_).buffer(-7).difference(box(x0_+w,y0_+u,x1_-w,y1_-b).buffer(7)) for x0_,y0_,x1_,y1_,w,u,b in FRAMES]))),size,k); h,w = [round(v/k) for v in size]
    small = cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA); own = cv2.resize(bands.astype(np.float32),(w,h),interpolation=cv2.INTER_AREA)>.9; v = t.seen(small.astype(np.uint8))[...,0]; own &= v>among(np.dstack([v]*3),own,14)[...,0]; lit = among(small,own,14); lit = np.where((t.G(own.astype(np.float32),14)>.01)[...,None],lit,among(small,own,60)); L = t.seen(lit.round().clip(0,255).astype(np.uint8))[...,0]; here = cv2.resize(gold.astype(np.float32),(w,h),interpolation=cv2.INTER_AREA)>.5; L = t.G(t.nearest(L,~t.grow(here,12)),6.)
    lo,hi = np.percentile(L[here],(1,99)); n = int(np.ceil((hi-lo)/1.6)); out = []
    def brighter(low):
        light = Polygon()
        for c in t.loops(L-low,0,600): light = light.symmetric_difference(Polygon(c+.5).buffer(0))
        return affinity.translate(light,x0,y0)
    steps = [box(x0,y0,x1,y1),*[brighter(lo+(hi-lo)*i/n) for i in range(1,n)],Polygon()]
    for i in range(n):
        low = lo+(hi-lo)*i/n; pick = here&(L>=(low if i else -1))&(L<(low+(hi-lo)/n if i<n-1 else 1e9)); part = laid.intersection(steps[i].difference(steps[i+1].buffer(-1.5)))
        if pick.any() and not part.is_empty: out.append((np.median(lit[pick],0).astype(float),ink.drawn(part)))
    return new,[(c,ink.drawn(f)) for c,f in folds]+out

def border(a, k):
    """The edge of the rug: the rolled front, and one line all the way round."""
    see = lambda p,r: np.median(a[round((p[1]-r)*k):round((p[1]+r)*k)+1,round((p[0]-3*r)*k):round((p[0]+3*r)*k)+1].reshape(-1,3),0).astype(float); xs = np.linspace(6,FLAT[0]-6,15); put = lambda x,y: cv2.perspectiveTransform(np.float64([[(x,y)]]),LAY)[0,0]; q = [put(x,FLAT[1]-.62*FRONT) for x in xs]; c = [see(p,2.5) for p in q]; c = [np.mean(c[max(0,i-1):i+2],0) for i in range(len(c))]
    out = [((*q[i],*q[i+1],c[i],c[i+1]),ink.drawn(place(box(x0,FLAT[1]-FRONT,x1+1,FLAT[1]-3)))) for i,(x0,x1) in enumerate(zip(xs,xs[1:]))]; ring = np.array(Polygon(RUG).buffer(-1.5,join_style='mitre').exterior.coords)
    for p,z in zip(ring,ring[1:]):
        n = max(2,round(np.hypot(*(z-p))/260)); at = np.linspace(p,z,n+1); d = (z-p)/np.hypot(*(z-p)); m = np.array([-d[1],d[0]]); dark = lambda x: min((see(x+m*o,1.) for o in np.arange(-5,5.1,1)),key=np.sum); c = [np.minimum(dark(x),(46,42,52)) for x in at]; out += [((*at[i],*at[i+1],c[i],c[i+1]),ink.drawn(LineString([at[i],at[i+1]]).buffer(3.6))) for i in range(n)]
    return out

def chain(a, k):
    """-> the picture without the chain, and the chain: a thin cord, round beads, a drop."""
    x,top,end = CHAIN; X,Y,A,B = DROP; new = a.copy(); n = lambda v: int(round(v*k))
    for y0,y1,l,r in ((top-2,end+4,x-7,x+10),(Y-B-4,Y+B+4,X-A-5,X+A+5)): y0,y1,l,r = map(n,(y0,y1,l,r)); f = np.linspace(0,1,r-l)[None,:,None]; new[y0:y1,l:r] = (new[y0:y1,l-3:l].mean(1)[:,None]*(1-f)+new[y0:y1,r:r+3].mean(1)[:,None]*f).round()
    gold = np.float64([118,222,250]); dark = np.float64([24,58,84]); beads = np.linspace(top+1,end-1,18); many = lambda a,b: [round_(x,y,a,b)[0] for y in beads]
    return new,[(dark,ink.drawn(line([(x,top-3),(x,Y)],2.4))),(dark,many(4.2,4.8)+round_(X,Y,A+2,B+2)),(gold,many(2.7,3.4)+round_(X,Y,A,B))]

def rail(a, k):
    """The end of the rail on the wall, behind the chain."""
    return [(np.median(a[round(1961*k):round(1964*k)+1,round(1360.5*k):round(1363.5*k)+1].reshape(-1,3),0).astype(float),ink.drawn(LineString([(1313,1963),(1391,1962.6)]).buffer(2.2)))]

def written(text, x, y, high, slope, wide=.94):
    """A word in plain print letters: strokes of one width."""
    out = []; at = 0
    for c in text:
        step,strokes = LETTERS[c]
        for p in strokes: p = np.array(p,float)+(at,0); q = poly(smooth(p),8) if len(p)>2 else p; q = np.stack([x+q[:,0]*high*wide,y-q[:,1]*high+slope*q[:,0]*high*wide],1); out.append(LineString(q).buffer(.105*high))
        at += step
    return unary_union(out)

def board(a, k):
    """-> the picture without the pins and the heading on the cork board, and both drawn: round heads, each with a light on it, and print letters."""
    word = written('Timetable',318.5,1214.5,18.4,-.099); x0,y0,x1,y1 = 180,1080,780,1740; s = np.s_[round(y0*k):round(y1*k),round(x0*k):round(x1*k)]; im = a[s].astype(np.float32); L = t.seen(a[s])[...,0]; at = lambda o: painted(affinity.translate(o,-x0,-y0),im.shape[:2],k)
    gone = at(Polygon([(312,1184),(445,1170),(447,1212),(314,1224)]))&t.grow(L<79,3)|at(unary_union([oval(x+dx,y+dy,16,16) for x,y in PINS for dx,dy in ((0,0),(-6,7))])); own = (L>84)&~gone; new = a.copy(); new[s] = np.where(gone[...,None],among(im,own,9*k),im).round().clip(0,255)
    many = lambda dx,dy,r,q=None: [round_(x+dx,y+dy,r,q or r)[0] for x,y in PINS]; paper = lambda x,y: new[round(y*k)-3:round(y*k)+4,round(x*k)-3:round(x*k)+4].reshape(-1,3).mean(0)
    return new,[(np.float64([50,50,56]),ink.drawn(word)),*[(paper(x-6,y+8)*.8,round_(x-5.5,y+7,12.5,12.5)) for x,y in PINS],(np.float64([24,54,86]),many(0,0,13.2)),(np.float64([48,112,158]),many(0,0,10.4)),(np.float64([92,164,208]),many(1.6,-1.8,7.2)),(np.float64([190,230,248]),many(3.4,-4,2.4,1.9))]

def draw(a, k):
    """-> the picture as the tracing should see it, what it has to know about it (see trace.scene), and all the shapes on top. k: how much larger the picture is than the room."""
    end = rail(a,k); edge = border(a,k); new,gold = rug(a,k); new,beads = chain(new,k); new,sheets = board(new,k); ring = np.vstack([RUG,RUG[:1]]).astype(float); sides = list(zip(ring,ring[1:])); near = [np.array(LineString(s).buffer(11,cap_style='square').exterior.coords) for s in sides]
    return new,dict(apart=[k*np.array(p) for p in near],edges=[(k*p,k*q) for p,q in sides],over=edge,fine=FINE),edge[:14]+gold+edge[14:]+end+beads+sheets
