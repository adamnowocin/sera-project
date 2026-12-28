"""keys.py SRC PXPERM OUT [x0 y0 x1 y1]: a key drawing of Sera in motion (NB3, 8K, transparent; the box in fractions of the picture) read the way the standing Sera is (lines.py): even strokes, one plain colour in each field and the shadows on it, eyes from ellipses, all in the colours of the standing Sera. PXPERM: pixels per metre in SRC. Writes OUT.json and OUT_src.png, the drawing it was read from."""
import json, os, sys, time
import cv2, numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union
from shapely.strtree import STRtree

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE); sys.dont_write_bytecode = True
import fit, iris, trace

METRE = 4496                                    # as the standing Sera is read
lab_ = lambda c: trace.seen(np.array(c,float).reshape(-1,1,3).round().clip(0,255).astype(np.uint8)).reshape(-1,3)

gap = lambda some, c: np.linalg.norm(lab_(some)-lab_(c),axis=1)

STUFF = {k:v.split() for k,v in dict(
    line='#15161b #1b1b1c',hair='#3b4051 #222838 #2c3140 #5c647a #6b7188',skirt='#363d50 #222838',band='#3d3a3e #252426',
    skin='#ffe1c7 #dda290 #eeb8a2 #b77a71',coat='#f9f1df #d0bcab',gold='#ceaa7b #bb9a70 #a5825c',shirt='#f8f8f4 #c7c6cc',button='#4a2e21 #6b4a3a',sock='#4e4039 #352927',boot='#2f2e2b #20201e #504f4c').items()}

def stuff(c, y, size):
    """What a patch of this colour is, y of the way down her body when she stands or walks and size of her height long: her clothes and she herself have few colours, and those have their places."""
    L,a,b = cv2.cvtColor(np.float32(np.ravel(c)/255.).reshape(1,1,3),cv2.COLOR_BGR2LAB)[0,0]
    if L<9: return 'line'
    if y>.72 or y>.66 and b>-4 or y>.58 and L<38 and a>2.9 and b>0: return 'sock' if a>2.9 and L>11 else 'boot'
    if y>.53 and L>58 and b>4.5 and a>(3 if L>86 else 7): return 'gold' if b>15.5 and a<9 and L<86 else 'skin'
    if L>58:
        if y<.09 and b<-1: return 'hair'
        if b<(6 if .165<y<.2 else 4.5): return 'coat' if .36<y<.5 else 'shirt'
        if y<.165 or a>(8.5 if L>78 else 11.5): return 'skin'
        if b>14 and L<86: return 'gold'
        return 'skin' if (L>82 and a>4.2 and b>12.6 or L>88 and a>3.4 and b>11) and (y<.215 or .48<y<.64) else 'coat'
    if b<-4: return 'skirt' if y>.42 else 'hair'
    if a>8 and L>30 and (y<.215 or .44<y<.64): return 'skin'
    if L>38: return 'gold' if b>15.5 or b>11 and size<.016 and .3<y<.57 else 'hair' if y<.17 else 'coat'
    if y<.12: return 'band' if L>20 else 'line'
    if a>3 and b>3 and .165<y<.6: return 'button' if size<.016 or b>6 and y<.47 else 'line'
    return 'line' if L<17 else 'hair' if y<.42 else 'skirt'

def bent(c, down, size, wide):
    L,a,b = cv2.cvtColor(np.float32(c/255.).reshape(1,1,3),cv2.COLOR_BGR2LAB)[0,0]; seen = down[down<.7] if L>52 and b>4 else down; y = float(np.median(seen if len(seen)>.04*len(down) else down))
    if 62<L<84 and a<8.5 and b>7 and y<.215: y = .42          # her jacket next to her hair or face
    if L>66 and b<3 and y<.165: y = .3          # her shirt next to her tie
    if .165<y<.6 and 26<L<=58 and b>13.5 and a<14 and wide<75: return 'gold'          # in the shade
    if L>86 and a>3.4 and b>14.5 and size<.12: return 'skin'          # a hand in her lap
    what = stuff(c,y,size); what = 'skirt' if what in ('sock','boot') and L<20 and b<-6.5 and y<.85 else 'boot' if what=='sock' and L<20 and b<2 and y>.7 else what; return 'coat' if what=='gold' and (wide>75 or L>62 and b<17) else what

def figure(m):
    """How much of each pixel is her: no crumbs of a neighbour at the edge of the crop."""
    n,l,s,_ = cv2.connectedComponentsWithStats((m>.5).astype(np.uint8)); own = np.isin(l,[i for i in range(1,n) if s[i,4]>.02*s[1:,4].max()]); return np.where(cv2.dilate(own.astype(np.uint8),np.ones((5,5),np.uint8))>0,m,0)

def rim(m, inside=3):
    """The edge of the figure, just inside its outline."""
    e = cv2.erode((m>.5).astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*inside+1,)*2)); cs,_ = cv2.findContours(e,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_NONE); return unary_union([LineString(np.vstack([c[:,0],c[:1,0]])+.5).simplify(.4) for c in cs if len(c)>40])

bgr = lambda c: np.array([int(c[i:i+2],16) for i in (5,3,1)],float)

def area(p): x,y = p.T; return (x*np.roll(y,-1)-y*np.roll(x,-1)).sum()/2

INK = dict(line='#121319',boot='#08090b',skin='#281210',fine='#4a2e21',coat='#301d16',gold='#432a1d',pale='#3b404a')         # the lines of standing Sera: of hair, tie, shirt and skirt; of socks and boots; of the face and the hands, and the fine ones there; on the jacket and along its gold edge; inside the hair

def ground(shapes, kinds, size, k=4):
    """What lies at each place, k pixels apart: numbers in STUFF, 0 for nothing."""
    out = np.zeros((int(size[1]/k)+2,int(size[0]/k)+2),np.uint8); names = list(STUFF)
    for (_,g),what in zip(shapes,kinds): cv2.fillPoly(out,[np.rint(fit.points(q)/k*16).astype(np.int32) for q in g],names.index(what)+1,shift=4)
    return out

def lying(land, kinds, more, k=4):
    """Where some of the stuffs lie, and more pixels around."""
    m = np.isin(land,[list(STUFF).index(v)+1 for v in kinds]).astype(np.uint8); r = round(more/k); m = cv2.dilate(m,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2)); cs,_ = cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE); return unary_union([Polygon(c[:,0]*float(k)).buffer(0) for c in cs if len(c)>3])

def beside(g, land, far, k=4):
    """How much of what lies around a shape, and how much of it is outside of her."""
    p = np.vstack([fit.points(q) for q in g]); n = 12; t = np.arange(n)*2*np.pi/n; q = (p[::3,None]+far*np.stack([np.cos(t),np.sin(t)],1)).reshape(-1,2)/k; i = np.rint(q).astype(int).clip(0,[land.shape[1]-1,land.shape[0]-1]); n = np.bincount(land[i[:,1],i[:,0]],minlength=len(STUFF)+1)/len(i); return dict(zip([None,*STUFF],n))

plain = lambda c: np.array(c,float).ravel() if len(c)<4 else np.mean([c[4],c[5]],0)

tint = lambda c: cv2.cvtColor(np.float32(plain(c)/255.).reshape(1,1,3),cv2.COLOR_BGR2LAB)[0,0]

def thick(g): p = [q[:,0] for q in g]; return abs(2*sum(area(q) for q in p)/max(sum(np.hypot(*(q-np.roll(q,1,0)).T).sum() for q in p),1e-6))

class Bent:
    """A body that sits, bends or lies: down, a map with k pixels to one, says how far down the standing body each place would be; tall is her height."""
    def __init__(self, down, tall, k): self.down,self.tall,self.k = down,tall,k
    def under(self, g):
        p = [q[:,0]/self.k for q in g]; lo = np.floor(np.min([q.min(0) for q in p],0)).astype(int).clip(0); hi = np.ceil(np.max([q.max(0) for q in p],0)).astype(int)+2; d = self.down[lo[1]:hi[1],lo[0]:hi[0]]; m = np.zeros(d.shape,np.uint8); cv2.fillPoly(m,[np.rint(q-lo).astype(np.int32) for q in p],1); return d[m>0] if m.any() else np.array([self.down[tuple(np.rint(p[0][0]).astype(int).clip(0,np.array(self.down.shape[::-1])-1)[::-1])]])

def middle(g, height):
    if isinstance(height,Bent): return float(np.median(height.under(g)))
    v = [q[:,0,1] for q in g]; return (min(q.min() for q in v)+max(q.max() for q in v))/2/height

def span(g, height):
    """From where to where down her body a shape reaches."""
    if isinstance(height,Bent): v = height.under(g); return float(v.min()),float(v.max())
    v = [q[:,0,1] for q in g]; return min(q.min() for q in v)/height,max(q.max() for q in v)/height

tall = lambda height: height.tall if isinstance(height,Bent) else height

def kind(c, g, height):
    """What a shape is part of. A field reaches under what lies on it: her hand is not where her boot is."""
    if isinstance(height,Bent): return bent(plain(c),height.under(g),np.ptp(np.vstack([q[:,0] for q in g]),0).max()/height.tall,thick(g))
    p = np.vstack([q[:,0] for q in g]); return stuff(plain(c),middle(g,height),np.ptp(p,0).max()/tall(height))

def painted(shapes, kinds):
    """The shapes, each in the nearest colour of what it is a part of."""
    out = []
    for (c,g),what in zip(shapes,kinds): some = np.array([bgr(v) for v in STUFF[what]]); out.append((some[gap(some,plain(c)).argmin()],g))
    return out

def inked(shapes, land, height):
    """The strokes in few inks: a line has the ink of what it runs along, so that it is one from end to end."""
    out,cover = [],None
    for c,g in shapes:
        n = beside(g,land,7.); c = plain(c) if len(c)==3 else np.array(min((c[4],c[5]),key=np.sum),float); L = lab_(c)[0,0]; y = middle(g,height); lo,hi = span(g,height)
        cloth = n['coat']+n['gold']+n['button']; dark = n['hair']+n['skirt']+n['band']; wide = thick(g); shade = wide>20 and dark>.12
        what = 'boot' if n['sock']+n['boot']>.25 else 'line' if shade else 'skin' if n['skin']>max(.22,cloth) and dark<.2 else 'gold' if n['gold']>.22 and cloth>.4*dark else 'coat' if cloth>max(.18,.5*(dark+n['shirt'])) else 'line'
        if what=='skin': what = 'line' if y<.13 and n[None]<.15 and wide>7 or wide>9 and c[2]-c[0]<12 else 'fine' if L>=46 or c[2]-c[0]>24 and L>40 else 'skin'          # brow and lashes; the mouth and the crease of the lid; the edge of the face
        if what=='line' and L>=53 and dark>.6: what = 'pale'
        out.append((bgr(INK[what]),g))
        if what in ('coat','gold','line') and hi>.45>lo-.08:          # the shadow under the hem, where a line runs into it, and the crease of the skirt below
            whole = trace.ink.solid(g); core = whole.buffer(-11).buffer(12.5).intersection(whole)
            if what!='line':
                if cover is None: cover = lying(land,('coat','gold','button','skin','shirt'),14.)
                low = whole.buffer(0).difference(cover)
                for q in getattr(low,'geoms',[low]):
                    if q.area>300 and (d := trace.ink.drawn(q)) and beside(d,land,9.)['skirt']>.3: out.append((bgr(INK['line'] if max(q.bounds[3]-q.bounds[1],q.bounds[2]-q.bounds[0] if isinstance(height,Bent) else 0)>.04*tall(height) else STUFF['skirt'][1]),d))
            for q in getattr(core,'geoms',[core]):
                if q.area>900 and (d := trace.ink.drawn(q)) and (m := beside(d,land,9.))['skirt']+m['hair']>.12:
                    if .44<middle(d,height)<.6 and m['skirt']>m['hair']:
                        broad = q.buffer(-4.5).buffer(4.5); out += [(bgr(STUFF['skirt'][1]),e) for v in getattr(broad,'geoms',[broad]) if v.area>900 and (e := trace.ink.drawn(v))]
                    elif what!='line': out.append((bgr(INK['line']),d))
    return out

def joined(lines, extra, reach=4.):
    """Dark patches made one with the lines they touch, so that the edge of the line stays even."""
    if not extra: return lines
    own = [trace.ink.solid(g) for _,g in lines]; tree = STRtree(own); of = ['#%02x%02x%02x'%tuple(int(v) for v in c[::-1]) for c,_ in lines]; groups = []
    for c,g in extra:
        q = trace.ink.solid(g).buffer(0)
        if q.area<30: continue
        near = {int(i) for i in tree.query(q.buffer(1.5),predicate='intersects') if of[i]==c or c!=INK['line'] and of[i] in (INK['coat'],INK['gold'])}; inks = [c]*2+[of[i] for i in near]; new = [near,[q],inks]
        for old in [o for o in groups if o[0]&near]: groups.remove(old); new = [new[0]|old[0],new[1]+old[1],new[2]+old[2]]
        groups.append(new)
    gone = set().union(*(g[0] for g in groups)) if groups else set(); out = [s for i,s in enumerate(lines) if i not in gone]
    for near,some,inks in groups:
        q = unary_union([own[i].buffer(0) for i in near]+some).buffer(reach).buffer(-reach-.8).buffer(.8); out += [(bgr(max(inks,key=inks.count)),d) for v in getattr(q,'geoms',[q]) if v.area>60 and (d := trace.ink.drawn(v))]
    return out

def ribboned(lines, land, height):
    """What runs inside the ribbon or a lock has their ink, also where it is one with a line of the jacket."""
    dark = lying(land,('hair','band'),9.).difference(lying(land,('coat','gold','button','shirt','skin'),5.)); out = []
    for c,g in lines:
        out.append((c,g))
        if tuple(c) not in (tuple(bgr(INK['coat'])),tuple(bgr(INK['gold']))) or span(g,height)[0]>.34: continue
        low = trace.ink.solid(g).buffer(0).intersection(dark).buffer(-1).buffer(1.6)
        for q in getattr(low,'geoms',[low]):
            if q.area>60 and (d := trace.ink.drawn(q)): out.append((bgr(INK['line']),d))
    return out

def browed(lines, eyes, brown=(bgr(INK['fine']),bgr(INK['skin']))):
    """Her brows and upper lashes are of one ink from end to end, also where they cross a lock or its shadow."""
    out = []; brown = [tuple(c) for c in brown]
    for c,g in lines:
        if tuple(c) in brown and g:
            p = np.vstack([q[:,0] for q in g]); x,y = (p.min(0)+p.max(0))/2; long = np.ptp(p,0).max()
            for e in eyes:
                u,v,_,h,t = e['ring']; dx,dy = x-u,y-v; a,b = dx*np.cos(t*.4)+dy*np.sin(t*.4),dy*np.cos(t*.4)-dx*np.sin(t*.4)
                if long<5*h and abs(a)<2.8*h and (-3*h<b<-1.25*h or -1.25*h<=b<-.7*h and not trace.ink.solid(g).buffer(-3.4).is_empty or abs(a)<2.2*h and -1.25*h<=b<.5*h and thick(g)>7): c = bgr(INK['line']); break
        out.append((c,g))
    return out

def parted(base, shade, of, on, ink):
    """Where a line has a gap, the skirt is read as a shadow on the jacket: it gets a ground of its own, or the jacket shows at every seam."""
    whole = dict(coat='coat',gold='coat',button='coat',shirt='coat',skin='skin',hair='hair',skirt='skirt',sock='sock',boot='boot'); over = [(trace.ink.solid(g).buffer(0),whole.get(w)) for (_,g),w in zip(shade,on)]; lay,kinds,lines = [],[],None
    shape = lambda q: [d for v in getattr(q,'geoms',[q]) if v.area>60 for d in trace.ink.drawn(v)]
    for i,((c,g),what) in enumerate(zip(base,of)):
        at = len(lay); lay.append((c,g)); kinds.append(what)
        if not i or what not in whole: continue
        body = trace.ink.solid(g).buffer(0); near = {}
        for q,w in over:
            if w and w!=whole[what] and q.area>1200 and q.intersects(body): near.setdefault(w,[]).append(q)
        for w,some in near.items():
            some = unary_union(some)
            if some.intersection(body).area<9000: continue
            if lines is None: lines = unary_union([trace.ink.solid(l).buffer(0) for _,l in ink]).buffer(3)
            q = some.buffer(14).buffer(-14).intersection(body); bare = q.difference(some.buffer(2)).difference(lines).buffer(-3).buffer(4); q = q.difference(bare).buffer(0); left = body.difference(q.buffer(-3)).buffer(-1).buffer(1)
            if (a := shape(left)) and (b := shape(q)): body = left; lay[at] = (c,a); lay.append((bgr(STUFF[w][0]),b)); kinds.append(w)
    return lay,kinds

def even(g, leg, soft=24., k=4):
    """A shadow with its edge drawn in one sweep: levelled inside the leg it lies on."""
    q = trace.ink.solid(g).buffer(0)
    if q.is_empty: return []
    x0,y0,x1,y1 = q.bounds; at = np.array([x0,y0])-60; w,h = int((x1-x0+120)/k)+1,int((y1-y0+120)/k)+1
    def full(p):
        m = np.zeros((h,w),np.uint8)
        for v in getattr(p,'geoms',[p]):
            if v.geom_type=='Polygon' and not v.is_empty: cv2.fillPoly(m,[np.rint((np.array(r.coords)-at)/k).astype(np.int32) for r in (v.exterior,*v.interiors)],1)
        return m.astype(np.float32)
    on,room = full(q),full(leg.intersection(box(x0-60,y0-60,x1+60,y1+60))); blur = lambda m: cv2.GaussianBlur(m,(0,0),soft/k); v = blur(on*room)/np.maximum(blur(room),.05); v = cv2.resize(v,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC); found,_ = cv2.findContours((v>.5).astype(np.uint8),cv2.RETR_CCOMP,cv2.CHAIN_APPROX_NONE)
    lines = [Polygon((c[:,0]+.5)*k/2+at).buffer(3).buffer(-3).simplify(.6) for c in found if len(c)>40]; q = unary_union([v for v in lines if v.is_valid]).intersection(leg).buffer(-6).buffer(6) if lines else None
    return [d for v in getattr(q,'geoms',[q]) if v.geom_type=='Polygon' and v.area>900 for d in trace.ink.drawn(v)] if q else []

def coloured(base, shade, ink, eyes, height):
    base,shade,ink = [[(c,g) for c,g in ((c,[q for q in g if len(q)]) for c,g in l) if g] for l in (base,shade,ink)]; size = np.max([q[:,0].max(0) for l in (base,ink) for _,g in l for q in g],0)+20
    if isinstance(height,Bent):          # the gold edge in deep shade is read as a stroke
        dark = [i for i,(c,g) in enumerate(ink) if 13<thick(g)<40 and (v := tint(c))[2]>11.5 and 36<v[0]<60 and .165<float(np.percentile(height.under(g),80))<.6]; shade = shade+[(plain(ink[i][0]),ink[i][1]) for i in dark]; ink = [s for i,s in enumerate(ink) if i not in dark]
        thin = [i for i,(c,g) in enumerate(shade) if thick(g)<9 and (v := tint(c))[2]<17 and 42<v[0]<62 and v[1]<9 and v[2]>12 and np.ptp(np.vstack([q[:,0] for q in g]),0).max()>70 and kind(c,g,height)=='gold']; ink = ink+[(plain(shade[i][0]),shade[i][1]) for i in thin]; shade = [s for i,s in enumerate(shade) if i not in thin]          # a crease of the jacket
        deep = [i for i,(c,g) in enumerate(ink) if thick(g)>19 and tint(c)[2]<-6 and float(np.percentile(height.under(g),50))<.2]; shade = shade+[(bgr(STUFF['hair'][1]),ink[i][1]) for i in deep]; ink = [s for i,s in enumerate(ink) if i not in deep]          # so are the hollows of her hair
    cuff = lambda c,g: .52<middle(g,height)<.57 and 8<thick(g)<32 and lab_(plain(c))[0,2]<9          # of the shirt, below the sleeve
    def settled(what, c, g):
        """Gold in the shade and skin in the shade are nearly one colour: the neighbours tell."""
        y = middle(g,height)
        if what not in ('skin','gold') or not .165<y<.6: return what
        rest = all_.copy(); rest[ground([(c,g)],['line'],size)>0] = len(STUFF)+1; m = beside(g,rest,14.); n = max(sum(m.values()),.05); m = {k:v/n for k,v in m.items()}
        if what=='skin' and (y<.54 or isinstance(height,Bent)) and lab_(plain(c))[0,0]<82 and m['skin']<.12 and m['coat']+m['gold']>.4: return 'gold'
        return 'skin' if what=='gold' and y>(.3 if isinstance(height,Bent) else .48) and m['skin']>.25 and m['skin']>m['coat']+m['gold'] else what
    of = ['line',*('shirt' if (what := kind(c,g,height))=='coat' and cuff(c,g) else what for c,g in base[1:])]; under = ground(base,of,size); all_ = ground(base+shade,of+[kind(c,g,height) for c,g in shade],size); of = [settled(w,c,g) for w,(c,g) in zip(of,base)]; under = ground(base,of,size); on = []
    for c,g in shade:
        what = kind(c,g,height); n = beside(g,under,0.)
        if what=='coat' and cuff(c,g): what = 'shirt'
        if what in ('coat','gold','skin') and n['shirt']>.6 and not (isinstance(height,Bent) and (tint(c)[1]>14 or tint(c)[2]>8)): what = 'shirt'          # a crease of the shirt
        if what in ('coat','gold') and middle(g,height)<.21 and (m := beside(g,under,14.))['hair']>.4 and m['coat']+m['gold']<.1: what = 'skin' if lab_(plain(c))[0,1]>7 else 'shirt'          # the neck or the collar between two locks
        what = settled(what,c,g)
        if what=='line' and middle(g,height)<.2 and lab_(plain(c))[0,0]>30: what = 'hair'
        on.append(what)
    for l,k in ((base,of),(shade,on)):
        for i,(c,g) in enumerate(l):
            if i and k[i]=='button' and middle(g,height)<.225 and thick(g)>14 and beside(g,under,14.)[None]>.1: k[i] = 'hair'          # the ribbon, where it is drawn brown
    base,of = parted(base,shade,of,on,ink); land = ground(base+shade,of+on,size); base,shade = [[(c,g) for c,g in painted(l,k)] for l,k in ((base,of),(shade,on))]
    pale,deep = bgr(STUFF['skin'][2]),bgr(STUFF['skin'][1])          # one tone for the neck and one for the wrist, so that they do not flicker
    for l in (base,shade):
        for i,(c,g) in enumerate(l):
            y = middle(g,height)
            if .13<y<.2 and tuple(c)==tuple(pale) and thick(g)>12: l[i] = deep,g
            if .5<y<.545 and tuple(c)==tuple(deep): l[i] = pale,g
    lines = inked(ink,land,height); extra = []
    for l,k in ((base,of),(shade,on)):
        for i,what in enumerate(k):
            if i and what=='line' and middle(l[i][1],height)>.44 and thick(l[i][1])>8:          # the shadow under the hem, without the frayed edge it is read with
                q = trace.ink.solid(l[i][1]).buffer(5).buffer(-10).buffer(5); q = [d for v in getattr(q,'geoms',[q]) if v.area>200 for d in trace.ink.drawn(v)]
                if q: hem = middle(q,height)<.6 and beside(q,land,9.)['skirt']>.25; l[i] = (bgr(STUFF['skirt'][1]) if hem else l[i][0]),q
                if q and hem: continue
            if not i or what not in ('hair','line','skirt','button') or not .165<middle(l[i][1],height)<.5: continue
            g = l[i][1]; n = beside(g,land,14.); cloth = n['coat']+n['gold']+n['button']; wide = thick(g)
            if wide>60: continue
            if what=='hair' and middle(g,height)<.27 and n['hair']>.4 and (l is shade or wide>12): continue          # a fold of the ribbon
            p = np.vstack([q[:,0] for q in g]); long = np.ptp(p,0).max()>7*wide
            if what=='button': dark = 'coat' if long and wide<24 else None
            else: dark = 'line' if n['skirt']>cloth>.08 and what!='skirt' else 'gold' if cloth>.55 else 'coat' if cloth>n['shirt'] else 'line'
            if dark and isinstance(height,Bent) and n['hair']+n['band']>.25: dark = 'line'
            if dark and (what=='button' or cloth>.55 or cloth+n['shirt']>.08 and wide<14): extra.append((INK[dark],g)); l[i] = None          # the pale middle of a line, or the dark under a lapel
    if isinstance(height,Bent):          # her tights are shaded softly: the shadow gets one even edge
        leg = unary_union([trace.ink.solid(s[1]).buffer(0) for s,w in zip(base,of) if s and w=='sock'])
        for i,what in enumerate(on):
            if what!='sock' or not shade[i]: continue
            if (q := even(shade[i][1],leg)): shade[i] = shade[i][0],q
            else: shade[i] = None
    lines = joined(lines,extra)
    if isinstance(height,Bent): lines = ribboned(lines,land,height)
    if isinstance(height,Bent) and eyes:
        lines = browed(lines,eyes); shade = browed([s for s in shade if s],eyes,(bgr(STUFF['button'][0]),)); base = browed([s for s in base if s],eyes,(bgr(STUFF['button'][0]),))
    return [[s for s in base if s],[s for s in shade if s],[s for e in eyes for s in e['shapes']],lines]

def repainted(layers, patches):
    """Fields put right by hand where the picture gives them another tone than its neighbours in the motion. patches: from, to (a stuff and which of its colours, as coat0), corners of a loose zone, a point: inside the zone the field with the point is painted as far as the lines round it."""
    tone = lambda n: tuple(int(v) for v in bgr(STUFF[n[:-1]][int(n[-1])])); shape = lambda q: [d for v in getattr(q,'geoms',[q]) if v.geom_type=='Polygon' and v.area>30 for d in trace.ink.drawn(v)]
    same = lambda c,t: max(abs(float(a)-b) for a,b in zip(c,t))<1.5; ink = unary_union([trace.ink.solid(g).buffer(0) for _,g in layers[3]]) if patches else None
    for was,now,corners,point in patches:
        zone = Polygon(corners).buffer(0); own = Polygon()
        for c,g in layers[0]+layers[1]: q = trace.ink.solid(g).buffer(0).intersection(zone); own = own.union(q) if same(c,tone(was)) else own.difference(q)
        field = [q for q in getattr(own.difference(ink),'geoms',[own.difference(ink)]) if q.distance(Point(point))<1]; field = unary_union(field).buffer(14).intersection(zone).buffer(0).intersection(own.buffer(.01).union(ink.intersection(zone).buffer(.01)).buffer(0))
        layers[1].append((np.array(tone(now)),shape(field)))
    return layers

def dyed(layers, picture, patches):
    """A field that ran together with its neighbour through a gap in a line, read again from the picture: its own colour, and its shade where the picture is darker than a lightness. patches: a stuff, the lightness, corners of a loose zone, a point in the field."""
    shape = lambda q, least=30: [d for v in getattr(q,'geoms',[q]) if v.geom_type=='Polygon' and v.area>least for d in trace.ink.drawn(v)]; ink = unary_union([trace.ink.solid(g).buffer(0) for _,g in layers[3]]) if patches else None; her = trace.ink.solid(layers[0][0][1]).buffer(0) if patches else None
    for what,limit,corners,point in patches:
        zone = (corners if hasattr(corners,'geom_type') else Polygon(corners)).buffer(0).intersection(her); free = zone.difference(ink); field = min(getattr(free,'geoms',[free]),key=lambda q: q.distance(Point(point))).buffer(14).intersection(zone); field = Polygon(max(getattr(field,'geoms',[field]),key=lambda q: q.area).exterior)
        x0,y0,x1,y1 = [int(v) for v in field.bounds]; L = cv2.cvtColor(np.float32(picture[y0:y1,x0:x1])/255.,cv2.COLOR_BGR2LAB)[...,0]; m = np.zeros(L.shape,np.uint8); cv2.fillPoly(m,[np.rint(np.array(field.exterior.coords)-[x0,y0]).astype(np.int32)],1)
        dark = ((cv2.medianBlur(L.astype(np.uint8),5)<limit)&(m>0)).astype(np.uint8); dark = cv2.morphologyEx(dark,cv2.MORPH_OPEN,np.ones((31,31),np.uint8)); found,_ = cv2.findContours(dark,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
        layers[1].append((np.array(bgr(STUFF[what][0])),shape(field)))
        for c in found:
            if cv2.contourArea(c)<3000: continue
            rough = Polygon(c[:,0]+[x0,y0]).buffer(16).intersection(field); g = even([d for v in getattr(rough,'geoms',[rough]) if v.geom_type=='Polygon' for d in trace.ink.drawn(v)],field)
            if g: layers[1].append((np.array(bgr(STUFF[what][1])),g))
    return layers

def legs(layers, picture, height, least=20000):
    """Her legs that took another colour, as one with the skirt or with an outline: where the body map has tights and the drawing has not, the field is read again from the picture. picture: the function that opens it."""
    on = (abs(height.down-.75)<.01).astype(np.float32); k = height.k; v = cv2.resize(cv2.GaussianBlur(on,(0,0),1.2),None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC); found,_ = cv2.findContours((v>.5).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    zones = [Polygon((c[:,0]+.5)*k/2).buffer(0) for c in found if len(c)>20]
    if not zones: return layers
    tone = [bgr(c) for c in STUFF['sock']]; same = lambda c: any(np.abs(np.asarray(c,float)-t).max()<1.5 for t in tone if len(np.shape(c))==1 and len(c)==3); pale = lambda c: len(np.shape(c))==1 and len(c)==3 and np.mean(c)>120; own = Polygon(); kept = Polygon()
    for c,g in layers[0]+layers[1]: q = trace.ink.solid(g).buffer(0); own = own.union(q) if same(c) else own.difference(q); kept = kept.union(q) if pale(c) else kept.difference(q)
    ink = unary_union([trace.ink.solid(g).buffer(0) for _,g in layers[3]]); free = unary_union(zones).intersection(trace.ink.solid(layers[0][0][1]).buffer(0)).difference(ink); lost = [q for q in getattr(free,'geoms',[free]) if q.geom_type=='Polygon' and q.area>least and q.intersection(own).area<.5*q.area]
    return dyed(layers,picture(),[['sock',22,q.buffer(16).intersection(unary_union(zones)).difference(kept).buffer(-2).buffer(2),q.representative_point().coords[0]] for q in lost]) if lost else layers

def lifted(layers, picture, height, line=6.3, k=2):
    """Her boots are almost as dark as their lines: where a mass of ink lies on what the picture has a shade lighter than a line, it is the shaded leather."""
    size = [int(v/k)+1 for v in picture.shape[:2]]; on = np.zeros(size,np.uint8); boot = cv2.resize((abs(height.down-.93)<.01).astype(np.uint8),(size[1],size[0]),interpolation=cv2.INTER_NEAREST)>0
    if not boot.any(): return layers
    for _,g in layers[3]:
        if g: cv2.fillPoly(on,[np.rint(fit.points(q)/k*16).astype(np.int32) for q in g if len(q)],1,shift=4)
    L = cv2.GaussianBlur(cv2.cvtColor(np.float32(cv2.resize(picture,(size[1],size[0]),interpolation=cv2.INTER_AREA))/255.,cv2.COLOR_BGR2LAB)[...,0],(0,0),1.2); round_ = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
    m = cv2.morphologyEx(((L>line)&(L<30)&(on>0)&boot).astype(np.uint8),cv2.MORPH_OPEN,round_(7)); m = cv2.dilate(m,round_(3))&(L>line-1.2)&boot; n,l,st,_ = cv2.connectedComponentsWithStats(m.astype(np.uint8)); m = np.isin(l,[i for i in range(1,n) if st[i,4]*k*k>4500]); found,tree = cv2.findContours(m.astype(np.uint8),cv2.RETR_CCOMP,cv2.CHAIN_APPROX_NONE); q = Polygon()
    for c,(_,_,_,up) in zip(found,tree[0] if tree is not None else []):
        if len(c)>16: r = Polygon((c[:,0]+.5)*k).buffer(0); q = q.union(r) if up<0 else q.difference(r) if r.area>200 else q
    q = q.buffer(-3).buffer(6).buffer(-3).simplify(1.); layers[3] += [(np.array(bgr(STUFF['boot'][1])),d) for v in getattr(q,'geoms',[q]) if v.geom_type=='Polygon' and v.area>500 and (d := trace.ink.drawn(v))]
    return layers

def gaps(layers, height):
    """What shows between her fingers is a dark gap in the ink of her skin, and what shows between the laces is the leather: neither is a crumb of the skirt or the hair."""
    tone = lambda *kinds: [bgr(c) for n in kinds for c in STUFF[n]]; same = lambda c,t: len(np.shape(c))==1 and len(c)==3 and any(np.abs(np.asarray(c,float)-v).max()<1.5 for v in t); blue,dark = tone('skirt','hair'),tone('skirt','hair','boot','sock')
    for l in layers[:2]:
        for i,(c,g) in enumerate(l):
            if not g or not same(c,dark): continue
            y = float(np.median(height.under(g))); size = trace.ink.solid(g).area
            if abs(y-.58)<.02 and size<7000: l[i] = (np.array(bgr(INK['skin'])),g)
            elif abs(y-.93)<.02 and same(c,blue): l[i] = (np.array(bgr(STUFF['boot'][1])),g)
    ink = tone('line')+[bgr(INK['line'])]
    warm = [bgr(INK[n]) for n in ('coat','gold','skin','fine')]
    for i,(c,g) in enumerate(layers[3]):          # a line across her tights
        if g and same(c,warm) and np.mean(abs(height.under(g)-.75)<.02)>.85: layers[3][i] = (np.array(bgr(INK['line'])),g)
    for n,l in enumerate(layers):
        for i,(c,g) in enumerate(l):
            if (n or i) and g and same(c,ink) and abs(float(np.median(height.under(g)))-.93)<.02: l[i] = (np.array(bgr('#111110')),g)
    return layers

def honest(layers, picture, least=2600, k=2):
    """Her skin and the cream of her jacket are both light and warm: a field that took the other's colour is put right from the picture, a whole field by what most of it is, a broad part of one by its own edge."""
    size = [int(v/k)+1 for v in picture.shape[:2]]; on = np.zeros(size,np.int32); flat = []; tone = lambda n: np.array(bgr(STUFF[n[:-1]][int(n[-1])])); names = ('skin0','skin1','skin2','coat0','coat1','gold0','gold1','shirt0','shirt1'); round_ = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
    named = lambda c: next((n for n in names if len(np.shape(c))==1 and len(c)==3 and np.abs(np.asarray(c,float)-tone(n)).max()<1.5),'else')
    for n,l in enumerate(layers):
        for i,(c,g) in enumerate(l):
            flat.append((n,i,named(c) if n<2 and (n or i) else 'line'))
            if g: cv2.fillPoly(on,[np.rint(fit.points(q)/k*16).astype(np.int32) for q in g if len(q)],len(flat),shift=4)
    v = cv2.cvtColor(np.float32(cv2.medianBlur(cv2.resize(picture,(size[1],size[0]),interpolation=cv2.INTER_AREA),5))/255.,cv2.COLOR_BGR2LAB); L,A,B = v[...,0],v[...,1],v[...,2]
    order = np.argsort(on,None,kind='stable'); ends = np.searchsorted(on.ravel()[order],np.arange(len(flat)+2)); what = np.array(['line']+[f[2] for f in flat],dtype=object)
    for q,(n,i,was) in enumerate(flat,1):
        at = order[ends[q]:ends[q+1]]
        if was not in ('skin0','skin1','coat0') or len(at)<150: continue
        l,a,b = [float(np.median(u.ravel()[at])) for u in (L,A,B)]
        now = 'gold1' if was[:4]=='skin' and l<78 and a<9.5 and b>19.5 else 'coat0' if was=='skin0' and l>86 and a<3.4 and b<14 else 'coat1' if was[:4]=='skin' and 66<l<82 and a<9 and b<16 else 'coat1' if was=='coat0' and 66<l<82 and 2<a<9.5 and 7<b<16 else 'skin0' if was=='coat0' and l>83 and a>5 and b>14.5 else None
        if now: layers[n][i] = (tone(now),layers[n][i][1]); what[q] = now
    drawn_ = what[on]; line = drawn_=='line'
    for now,seen,right in (('skin0',(L>83)&(A>4.8)&(B>14.),('skin0','skin1','skin2','gold0','gold1')),('coat0',(L>87)&(A<3.4)&(B>6)&(B<14.5),('coat0','shirt0','gold0','gold1'))):
        m = (seen&~line&~np.isin(drawn_,right)).astype(np.uint8); m = cv2.morphologyEx(m,cv2.MORPH_OPEN,round_(5)); n,l,s,_ = cv2.connectedComponentsWithStats(m)
        for i in range(1,n):
            if s[i,4]*k*k<least: continue
            f = (cv2.dilate((l==i).astype(np.uint8),round_(4))>0)&((l==i)|line|(seen&~np.isin(drawn_,right))); found,_ = cv2.findContours(f.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); q = unary_union([Polygon((c[:,0]+.5)*k).buffer(0) for c in found if len(c)>8]).buffer(5).buffer(-8).buffer(5).simplify(1.)
            layers[1] += [(tone(now),d) for w in getattr(q,'geoms',[q]) if w.geom_type=='Polygon' and w.area>least/2 and (d := trace.ink.drawn(w))]
    return layers

def mended(layers, picture, height, least=520, k=2):
    """Small fields that ran into their neighbours: gold edging swallowed by the ink round it, a fold of the skirt taken for ink. Every part that is broader than a line and has another material than the picture is painted again, and cut out of the ink where the ink had swallowed it."""
    size = [int(v/k)+1 for v in picture.shape[:2]]; on = np.zeros(size,np.uint8); tone = lambda n: np.array(bgr(STUFF[n[:-1]][int(n[-1])])); round_ = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1)); warm = [np.array(bgr(INK[n])) for n in ('coat','gold','skin','fine')]; near = lambda c,t: len(np.shape(c))==1 and len(c)==3 and np.abs(np.asarray(c,float)-t).max()<1.5
    kinds = ['ink','brown','eyes','else']+list(STUFF); code = {n:i for i,n in enumerate(kinds,1)}
    def told(n, i, c):
        if n==2: return code['eyes']
        if n==3: return code['brown' if any(near(c,t) for t in warm) else 'ink']
        return next((code[w] for w in STUFF for v in STUFF[w] if near(c,np.array(bgr(v)))),code['else']) if n or i else code['ink']
    for n,l in enumerate(layers):
        for i,(c,g) in enumerate(l):
            if g: cv2.fillPoly(on,[np.rint(fit.points(q)/k*16).astype(np.int32) for q in g if len(q)],told(n,i,c),shift=4)
    v = cv2.cvtColor(np.float32(cv2.medianBlur(cv2.resize(picture,(size[1],size[0]),interpolation=cv2.INTER_AREA),3))/255.,cv2.COLOR_BGR2LAB); L,A,B = v[...,0],v[...,1],v[...,2]
    cell = height.k/k; part = cv2.resize(height.down.astype(np.float32),None,fx=cell,fy=cell,interpolation=cv2.INTER_NEAREST); part = np.pad(part,((0,max(0,size[0]-part.shape[0])),(0,max(0,size[1]-part.shape[1]))),mode='edge')[:size[0],:size[1]]; low = part>.35
    is_ = lambda *w: np.isin(on,[code[q] for q in w]); mass = cv2.morphologyEx(is_('ink','brown').astype(np.uint8),cv2.MORPH_OPEN,round_(5))>0; brown = cv2.morphologyEx(is_('brown').astype(np.uint8),cv2.MORPH_OPEN,round_(4))>0; body = is_('ink','brown') ; new = []
    for now,seen,right in (('gold1',(L>45)&(L<=68)&(A<14)&(B>18.5)&low,('gold','button','skin')),('gold0',(L>68)&(L<82)&(A<13)&(B>21)&low,('gold','button','skin')),
                           ('coat1',(L>66)&(L<84)&(A<9.5)&(B>6.5)&(B<16)&low,('coat','gold','shirt','skin')),('coat0',(L>87)&(A<3.4)&(B>6)&(B<14.5)&low,('coat','gold','shirt','skin')),
                           ('skirt1',(L>5)&(L<=17)&(B<-7.5)&(part>.4),('skirt','hair','boot','band','shirt','coat')),('skirt0',(L>17)&(L<34)&(B<-7.5)&(part>.4),('skirt','hair','boot','band','shirt','coat'))):
        ink_ = mass if now[:5]!='skirt' else brown; m = seen&~is_('eyes',*right)&(~body|ink_); m = cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_OPEN,round_(3)); n,l,s,_ = cv2.connectedComponentsWithStats(m)
        for i in range(1,n):
            if s[i,4]*k*k<least: continue
            x,y,w,h = s[i,:4]; y0,x0 = max(y-8,0),max(x-8,0); box = np.s_[y0:y+h+8,x0:x+w+8]; own = l[box]==i; f = (cv2.dilate(own.astype(np.uint8),round_(3))>0)&(own|seen[box]|body[box])
            line = lambda u,grow: unary_union([Polygon((c[:,0]+.5+[x0,y0])*k).buffer(0) for c in cv2.findContours(u.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0] if len(c)>8]).buffer(4).buffer(-7).buffer(3+grow).simplify(.8)
            new.append((tone(now),line(f,4),line(own,0).buffer(12).buffer(-20).buffer(9).simplify(2.) if (own&body[box]).any() else None))
    beside_ = cv2.dilate(cv2.morphologyEx(is_('skirt').astype(np.uint8),cv2.MORPH_OPEN,round_(7)),round_(11))>0
    cool = cv2.morphologyEx((is_('brown')&(L<27)&(B<-3.5)&low&beside_).astype(np.uint8),cv2.MORPH_OPEN,round_(2)); n,l,s,_ = cv2.connectedComponentsWithStats(cool); cold = []      # brown ink where the picture's line is as dark as the skirt beside it
    for i in range(1,n):
        if s[i,4]<150: continue
        x,y,w,h = s[i,:4]; y0,x0 = max(y-8,0),max(x-8,0); own = l[y0:y+h+8,x0:x+w+8]==i; f = (cv2.dilate(own.astype(np.uint8),round_(3))>0)&is_('brown')[y0:y+h+8,x0:x+w+8]
        cold.append(unary_union([Polygon((c[:,0]+.5+[x0,y0])*k).buffer(0) for c in cv2.findContours(f.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0] if len(c)>8]).buffer(5).buffer(-8).buffer(4).simplify(.8))
    if not new and not cold: return layers
    cut = [q for _,_,q in new if q is not None and not q.is_empty]; cut = unary_union(cut) if cut else Polygon(); cold = unary_union(cold).difference(cut.buffer(3)).buffer(-2).buffer(2) if cold else Polygon()
    if not cut.is_empty:
        for i,(c,g) in enumerate(layers[3]):
            q = trace.ink.solid(g).buffer(0)
            if q.intersects(cut) and q.intersection(cut).area>120: r = q.difference(cut.buffer(3)).buffer(-2.6).buffer(2.6); layers[3][i] = (c,[d for w in getattr(r,'geoms',[r]) if w.geom_type=='Polygon' and (w.area>420 or w.distance(cut)>30) for d in trace.ink.drawn(w)])
    layers[3] += [(np.array(bgr(INK['line'])),trace.ink.drawn(w)) for w in getattr(cold,'geoms',[cold]) if w.geom_type=='Polygon' and w.area>300]
    layers[1] += [(c,[d for w in getattr(q,'geoms',[q]) if w.geom_type=='Polygon' and w.area>least/3 for d in trace.ink.drawn(w)]) for c,q,_ in new]; layers[1] = [z for z in layers[1] if z[1]]; layers[3] = [z for z in layers[3] if z[1]]
    return layers

def shaded(layers, picture, what='coat', limit=84, least=9000, k=2):
    """Shadows of her jacket that were lost, as one with the light part beside them: where the drawing has the light colour and the picture is dark over a broad field."""
    size = [int(v/k)+1 for v in picture.shape[:2]]; on = np.zeros(size,np.uint8); light = bgr(STUFF[what][0])
    for n,l in enumerate(layers):
        for c,g in l:
            if not g: continue
            own = n<2 and len(np.shape(c))==1 and len(c)==3 and np.abs(np.asarray(c,float)-light).max()<1.5; cv2.fillPoly(on,[np.rint(fit.points(q)/k*16).astype(np.int32) for q in g if len(q)],1 if own else 3 if n==3 else 2,shift=4)
    L = cv2.cvtColor(np.float32(cv2.resize(picture,(size[1],size[0]),interpolation=cv2.INTER_AREA))/255.,cv2.COLOR_BGR2LAB)[...,0]; dark = ((cv2.medianBlur(L.astype(np.uint8),7)<limit)&(on==1)).astype(np.uint8); round_ = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
    dark = cv2.morphologyEx(cv2.morphologyEx(dark,cv2.MORPH_OPEN,round_(11)),cv2.MORPH_CLOSE,round_(6))&(on==1); n,l,s,_ = cv2.connectedComponentsWithStats(dark.astype(np.uint8))
    for i in range(1,n):
        if s[i,4]*k*k<least: continue
        m = (cv2.dilate((l==i).astype(np.uint8),round_(5))>0)&((l==i)|(on==3)); found,tree = cv2.findContours(m.astype(np.uint8),cv2.RETR_CCOMP,cv2.CHAIN_APPROX_NONE); q = Polygon()
        for c,(_,_,_,up) in zip(found,tree[0]):
            if len(c)>8: r = Polygon((c[:,0]+.5)*k).buffer(0); q = q.union(r) if up<0 else q.difference(r) if r.area>1500 else q
        q = q.buffer(7).buffer(-14).buffer(7).simplify(1.2)
        layers[1] += [(np.array(bgr(STUFF[what][1])),d) for w in getattr(q,'geoms',[q]) if w.geom_type=='Polygon' and w.area>least/2 and (d := trace.ink.drawn(w))]
    return layers

def locks(layers, picture, height):
    """The ends of her locks that were left bare: where the picture has hair and the drawing has skin."""
    head = np.argwhere(height.down<.2); (y0,x0),(y1,x1) = (head.min(0)*height.k).astype(int),((head.max(0)+1)*height.k).astype(int); a = picture[y0:y1,x0:x1]; size = a.shape[:2]; on = np.zeros(size,np.uint8); skin = [bgr(c) for c in STUFF['skin']+STUFF['button'][:1]]
    for n,l in enumerate(layers):
        for c,g in l:
            if not g: continue
            bare = n<2 and len(np.shape(c))==1 and len(c)==3 and any(np.abs(np.asarray(c,float)-t).max()<1.5 for t in skin); hairy = n<2 and not bare and len(np.shape(c))==1 and len(c)==3 and any(np.abs(np.asarray(c,float)-bgr(t)).max()<1.5 for t in STUFF['hair']); cv2.fillPoly(on,[np.rint((fit.points(q)-(x0,y0))*16).astype(np.int32) for q in g if len(q)],1 if bare else 3 if hairy else 2,shift=4)
    v = cv2.cvtColor(np.float32(a)/255.,cv2.COLOR_BGR2LAB); near = cv2.resize(height.down[y0//height.k:,x0//height.k:],None,fx=height.k,fy=height.k,interpolation=cv2.INTER_NEAREST)[:size[0],:size[1]]<.2; near = np.pad(near,((0,size[0]-near.shape[0]),(0,size[1]-near.shape[1])))
    m = ((v[...,0]<40)&(v[...,2]<6)&(on==1)&near).astype(np.uint8); n,l,s,_ = cv2.connectedComponentsWithStats(m); new = []; hair = cv2.dilate((on==3).astype(np.uint8),np.ones((5,5),np.uint8))
    for i in range(1,n):
        if s[i,4]<60: continue
        x,y,w,h = s[i,:4]; part = np.s_[y:y+h,x:x+w]; own = l[part]==i; L = v[...,0][part][own]; full = cv2.erode(own.astype(np.uint8),np.ones((5,5),np.uint8)).any()
        if not ((hair[part]>0)&own).sum()>14 and not (full and s[i,4]>150 and (L>16).mean()>.45): continue
        found,_ = cv2.findContours((l==i).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); q = unary_union([Polygon(c[:,0]+.5+[x0,y0]).buffer(0) for c in found if len(c)>6]).buffer(6).buffer(-2).simplify(.6)
        new += [(np.array(bgr(STUFF['hair'][0 if not (L>16).any() or np.median(L[L>16])>21 else 1])),d) for w in getattr(q,'geoms',[q]) if w.geom_type=='Polygon' and (d := trace.ink.drawn(w))]
    layers[1] = layers[1]+new; return layers

def stroked(layers, patches):
    """Lines the picture has and the reading lost. patches: the ink, the width, points from end to end (the ends run out thin when the width is negative)."""
    for ink,wide,points in patches:
        p = np.array(points,float); t = np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]; n = max(int(t[-1]/8),6); at = np.linspace(0,t[-1],n); c = np.stack([np.interp(at,t,p[:,i]) for i in (0,1)],1)
        for _ in range(12): c[1:-1] = (c[:-2]+2*c[1:-1]+c[2:])/4
        r = abs(wide)/2*np.minimum(1,.55+np.minimum(np.linspace(0,t[-1],n),np.linspace(t[-1],0,n))/130) if wide>0 else abs(wide)/2*np.clip(np.sin(np.linspace(0,np.pi,n))**.6,.12,1)
        layers[3].append((np.array(bgr(INK[ink])),[d for d in trace.ink.drawn(unary_union([LineString([a,b]).buffer((u+v)/2) for a,b,u,v in zip(c[:-1],c[1:],r[:-1],r[1:])]))]))
    return layers

def cleared(layers, patches):
    """What does not belong to her is taken away: lines, gold and shades inside a zone. patches: the tone that stays there (a stuff and which of its colours, as coat0), corners of the zone."""
    shape = lambda q, least=30: [d for v in getattr(q,'geoms',[q]) if v.geom_type=='Polygon' and v.area>least for d in trace.ink.drawn(v)]
    for now,corners in patches:
        zone = Polygon(corners).buffer(0); layers[1].append((np.array(bgr(STUFF[now[:-1]][int(now[-1])])),shape(zone)))
        for i,(c,g) in enumerate(layers[3]):
            q = trace.ink.solid(g).buffer(0)
            if q.intersects(zone): layers[3][i] = (c,shape(q.difference(zone)))
    return layers

def opened(layers, patches):
    """A dark fold read as one mass of ink is ink only round its edge. patches: the colour inside, corners of a loose zone."""
    shape = lambda q, least=30: [d for v in getattr(q,'geoms',[q]) if v.geom_type=='Polygon' and v.area>least for d in trace.ink.drawn(v)]
    for now,corners in patches:
        zone = Polygon(corners).buffer(0)
        for i,(c,g) in enumerate(layers[3]):
            q = trace.ink.solid(g).buffer(0)
            if not q.intersects(zone): continue
            core = q.buffer(-13).buffer(5).intersection(zone).buffer(-2).buffer(2)
            if core.area<400: continue
            layers[3][i] = (c,shape(q.difference(core))); layers[1].append((np.array(bgr(STUFF[now[:-1]][int(now[-1])])),shape(core.buffer(3))))
    return layers

def read(path, scale, box=(0,0,1,1)):
    a = cv2.imread(path,-1); H,W = a.shape[:2]; a = a[int(box[1]*H):int(box[3]*H),int(box[0]*W):int(box[2]*W)]; z = METRE/scale; how = cv2.INTER_AREA if z<1 else cv2.INTER_CUBIC; al = a[...,3:]/255.; p = cv2.resize((a[...,:3]*al).astype(np.float32),None,fx=z,fy=z,interpolation=how); m = figure(cv2.resize(al.astype(np.float32),p.shape[1::-1],interpolation=how).clip(0,1)); c = (p/np.maximum(m,.02)[...,None]).clip(0,255).astype(np.uint8)
    y,x = np.nonzero(m>.02); y0,x0 = max(0,y.min()-30),max(0,x.min()-30); return c[y0:y.max()+30,x0:x.max()+30],m[y0:y.max()+30,x0:x.max()+30],((x0/z)+int(box[0]*W),(y0/z)+int(box[1]*H))

def layers(c, m, rings=None, head=None):
    """rings: the irises, where they are known: x, y, half width, half height, lean. head: x, y of her face and by how many degrees it leans, where it does."""
    paper = cv2.GaussianBlur(m,(0,0),1.5)<.5; im = trace.nearest(c,m<.97); seen = np.where(m[...,None]>.5,im,np.uint8([40,220,40])); eyes = [] if head else iris.eyes(seen) if rings is None else [iris.shaped(seen,r) for r in rings]
    if head: eyes,im = iris.turned(seen,im,head,rings)
    for e in ([] if head else eyes): im = iris.without(im,e)
    return *trace.cel(im,paper,tones=json.load(open(f'{HERE}/sera_tones.json')),rim=rim(m)),eyes

if __name__=='__main__':
    src,scale,out = sys.argv[1],float(sys.argv[2]),sys.argv[3]; box = list(map(float,sys.argv[4:8])) or [0,0,1,1]; T = time.time(); c,m,at = read(src,scale,box); raw = layers(c,m); drawn,eyes = coloured(*raw,len(c)),raw[-1]
    json.dump(dict(unit=8,size=[c.shape[1],c.shape[0]],at=at,layers=[len(l) for l in drawn],shapes=trace.pack(sum(drawn,[]),8)),open(f'{out}.json','w')); cv2.imwrite(f'{out}_src.png',np.dstack([c,(m*255).round().astype(np.uint8)])); print(os.path.basename(out),'eyes',[[round(float(v),1) for v in e['ring']] for e in eyes],round(time.time()-T,1),'s',flush=True)

def whites(layers):
    """What was read as the cream of her jacket beside an iris is the white of her eye."""
    near = lambda g: tuple(np.r_[np.min([c.min((0,1)) for c in g],0),np.max([c.max((0,1)) for c in g],0)]); irises = [near(g) for c,g in layers[2] if g]; cream = dict(zip(map(tuple,STUFF['coat']),STUFF['shirt']))
    beside = lambda b: any(b[0]>i[0]-1.6*(i[3]-i[1]) and b[2]<i[2]+1.6*(i[3]-i[1]) and b[1]>i[1]-.6*(i[3]-i[1]) and b[3]<i[3]+.6*(i[3]-i[1]) for i in irises if i[3]-i[1]>40)
    return [l if n>1 else [(cream.get(tuple(c),c),g) if g and tuple(c) in cream and beside(near(g)) else (c,g) for c,g in l] for n,l in enumerate(layers)]

def light(layers, tol=.6):
    """The same drawing with fewer curves: every outline but those of the eyes is fitted again, never further off than a hair of its own line."""
    def again(c):
        w = fit.points(c,6); q = fit.outline(np.vstack([w,w[:1]]),tol,4,.3); return q if 0<len(q)<len(c) else c
    return [l if n==2 else [(rgb,[again(c) for c in g]) for rgb,g in l] for n,l in enumerate(layers)]
