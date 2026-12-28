"""The back of her skirt, the same in every drawing of sitting down and lying down. Each pose comes from its own image, and only some of them have the tip of a fold sticking out there, or a brown outline: it came and went while she moved.
skirt.py OUT [KEYS]: OUT/even -> OUT/held (a drawing already there is the one it starts from)"""
import glob, json, os, re, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from shapely import affinity
from shapely.geometry import Polygon, box
from shapely.geometry.polygon import orient
from shapely.ops import unary_union
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import asleep, keys, steady, trace

LINE,DEEP,BASE = keys.INK['line'],'#222838','#363d50'
WHERE = dict(lie=(range(0,53),(990,572,1040,609),950),sit=(range(17,32),(985,650,1035,692),900))      # drawings, where the tip is, in pixels of the film (above the corner of the hem), and how far to the left the outline may be in the colour of a shade
CHORD = {'sit_19':((1013.1,655),(1013.5,660),(1012.7,666),(1010.4,673),(1007.8,679.6),(1007.3,684.4)),'lie_2':((1016.9,583),(1012.6,600)),'lie_48':((1008,585.5),(1007,600)),'lie_20':((1018.5,579),(1014.3,601)),'lie_4':((1017.4,580),(1012.8,599))}      # where the tip begins and ends, in drawings where it has a second corner
WIDTH = 2.1
HEM = ((895,711),(906,715),(918,719),(932,721),(946,721),(960,718.5),(974,714),(986.6,706))
FRONT = ((911,689),(921,699.5),(931,706.5),(944,713.5),(957,719.4))
# Single drawings, by hand, in pixels of the film. off: what is taken away, 'all' or only the lines; fill: colour and outline; lines: ink, width, how the ends thin out, points.
REPAIR = {
    'sit_16':dict(fill=((BASE,((952,694),(975,694),(978.5,702.5),(968,706),(957,709),(951,710.6))),),lines=(('line',WIDTH,(0,0),((948,711.9),(957,709.2),(967,706.4),(978.4,703)),),)),
    'sit_17':dict(off=(('all',(*HEM,(990,712),(990,740),(890,740),(890,711))),('lines',((896,708.4),(919,703.8),(923.6,700),(933,701),(948,699.6),(956.5,708),(960,706),(984.6,700),(984.6,722),(896,722)))),
        fill=((DEEP,((895,707.4),(918,703),*FRONT[1:],*HEM[4::-1])),(BASE,(*FRONT[1:],*HEM[5:],(985.6,700),(966,697),(952,696),(936,696),(924,697)))),lines=(('line',WIDTH,(0,0),HEM),('line',1.8,(.1,0),FRONT),('line',1.6,(0,0),((956.4,706),(956.8,712),(957,719))))),
    'sit_18':dict(fill=((DEEP,((899,708),(922,706.6),(936,708.6),(950,716),(948,721),(936,719.6),(925,717),(912,714.4),(903,712.8))),),lines=(('line',WIDTH,(0,0),((902,712.4),(913,715),(925,717.8),(936,720),(948,721.8))),)),
    'lie_0':dict(off=(('lines',((991.6,604.6),(1000,603.4),(1007,606),(1007,624.6),(1007,627),(996,633),(991.6,633))),),fill=((BASE,((994,606),(1000,606),(1006.4,608),(1006.4,628.4),(994,631))),),lines=(('line',WIDTH,(0,0),((993.4,602.6),(993.3,616),(993,633))),('line',WIDTH,(0,0),((993.6,630.8),(1000,629.2),(1007.6,627.7))))),
    'lie_22':dict(lines=(('boot',2.4,(0,0),((888.6,565.4),(881,572),(872.4,579.6),(866.2,588),(862.8,598))),)),
    'lie_53':dict(off=(('all',((1017.6,575.4),(1016.9,583.8),(1013,586.4),(1013.3,600),(1030,600),(1030,575.4))),)),
    'lie_62':dict(fill=((BASE,((969.6,484.8),(978,481.4),(986,481.6),(995,484.6),(995,487.6),(970,487.6))),(DEEP,((999,483.4),(1003,483.6),(1006.4,487.4),(1004,488),(999,486))),(DEEP,((1016.6,501),(1021,501.4),(1029,508.6),(1028,511),(1020,505)))),lines=(('coat',1.7,(0,0),((968,482.6),(974,481.3),(981,481),(988,482.2),(995,484.2),(1001,485.2))),))}

class Page:
    """A drawing with its shapes as areas in pixels of the film."""
    def __init__(self, j):
        s,o = steady.frame(j); self.j,self.s,self.o = j,s/steady.R,o/steady.R; self.n = np.cumsum(j['layers']); self.shapes = [[q,int(np.searchsorted(self.n,i,side='right')),None] for i,q in enumerate(j['shapes'])]
    def bounds(self, q): return np.array(q[2:6],float)*self.s+[*self.o,*self.o]
    def area(self, r):
        if r[2] is None: r[2] = affinity.affine_transform(trace.ink.solid(steady.cubics_(r[0][1])),[self.s,0,0,self.s,*self.o]).buffer(0)
        return r[2]
    def near(self, b): return [r for r in self.shapes if (lambda v: v[2]>b[0] and v[3]>b[1] and v[0]<b[2] and v[1]<b[3])(self.bounds(r[0]))]
    def pack(self, colour, g):
        k = self.s*self.j['unit']; g = affinity.affine_transform(g,[1/k,0,0,1/k,*(-self.o/k)]); return trace.pack([[keys.bgr(colour),rows] for rows in [trace.ink.drawn(g)] if rows],self.j['unit'])
    def put(self, r, *parts):
        """Another set of (colour, area) in the place of one shape."""
        i = next(i for i,q in enumerate(self.shapes) if q is r); self.shapes[i:i+1] = [[q,r[1],None] for c,g in parts if not g.is_empty for q in self.pack(c,g)]
    def add(self, layer, colour, g):
        i = sum(r[1]<=layer for r in self.shapes); self.shapes[i:i] = [[q,layer,None] for q in self.pack(colour,g)]
    def done(self): return dict(self.j,layers=[sum(r[1]==i for r in self.shapes) for i in range(len(self.n))],shapes=[r[0] for r in self.shapes])

def tip(edge, where, reach=16., step=.25, span=2.):
    """The tip on an outline: where it begins, its point, where it ends. Its point is the sharpest corner outwards, the two others the sharpest inwards beside it."""
    p = np.array(edge.coords); d = np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))]; t = np.arange(0,d[-1],step); p = np.stack([np.interp(t,d,p[:,i]) for i in (0,1)],1); k = int(span/step); a,b = p-np.roll(p,k,0),np.roll(p,-k,0)-p
    turn = np.degrees(np.arctan2(a[:,0]*b[:,1]-a[:,1]*b[:,0],(a*b).sum(1))); x,y,X,Y = where; ok = (p[:,0]>x)&(p[:,0]<X)&(p[:,1]>y)&(p[:,1]<Y); m = int(reach/step)
    for i in np.argsort(-np.where(ok,turn,-999))[:1]:
        if turn[i]<45: return
        u = [int(np.argmin(turn[np.arange(i-m,i)%len(p)]))-m+i,int(np.argmin(turn[np.arange(i,i+m)%len(p)]))+i]
        if max(turn[v%len(p)] for v in u)>-14: return
        return np.array([p[v%len(p)] for v in range(u[0],u[1]+1)])

def cut(page, where, chord=None):
    """The tip taken off, and the outline closed with one even line: with a soft corner inwards where the two pleats meet, or along the points of chord."""
    x,y,X,Y = where; b = (x-45,y-45,X+30,Y+45); rs = page.near(b); S = unary_union([page.area(r).intersection(box(*b)) for r in rs]).buffer(.05); S = max(getattr(S,'geoms',[S]),key=lambda g: g.area)
    p = np.array(chord) if chord else tip(orient(Polygon(S.exterior)).exterior,where)
    if p is None: return
    A,B = sorted((p[0],p[-1]),key=lambda v: v[1]); long = np.hypot(*(B-A)); d = (B-A)/long; out = np.array([d[1],-d[0]])*(1 if d[1]>0 else -1); i = -out*WIDTH/2; C = A+(B-A)*.62-out*.1*long; edge = p if chord and len(p)>2 else np.array([A,C,B])
    gone = Polygon([*edge,B+out*14,A+out*14]).buffer(.02)
    if not chord: gone = gone.intersection(Polygon([*p,C]).buffer(.35))
    for r in rs:
        g = page.area(r)
        if g.intersects(gone): page.put(r,(r[0][0],g.difference(gone)))
    page.add(3,LINE,unary_union([line(v,WIDTH) for v in ([edge+i] if len(edge)>3 else [(A-d*.8+i,(A+C)/2+i,C+i),(C+i,(C+B)/2+i,B+d*.8+i)])])); return A,B

def outlined(page, where):
    """A line where her skirt ends without one."""
    x,y,X,Y = where; b = (x-90,y-120,X+20,Y+60); rs = page.near(b); S = unary_union([page.area(r).intersection(box(*b)) for r in rs]); ink = unary_union([page.area(r) for r in rs if r[1]>1]+[Polygon()]).buffer(.5); own = unary_union([page.area(r) for r in rs if r[1]<2 and r[0][0] in keys.STUFF['skirt']]+[Polygon()]).buffer(.35)
    bare = S.boundary.intersection(box(*b).buffer(-1)).intersection(own).difference(ink); long = [q for q in getattr(bare,'geoms',[bare]) if q.geom_type=='LineString' and q.length>3]
    if long: page.add(3,LINE,unary_union([q.simplify(.2).buffer(WIDTH*.9) for q in long]).intersection(S.buffer(.05)))
    return len(long)

def repaired(page, off=(), fill=(), lines=()):
    for what,p in off:
        gone = Polygon(p).buffer(0)
        for r in page.near(gone.bounds):
            g = page.area(r)
            if (what=='all' or r[1]>1) and g.intersects(gone): page.put(r,(r[0][0],g.difference(gone)))
    for c,p in fill: page.add(1,c,Polygon(p).buffer(0))
    for k,w,e,p in lines: page.add(3,keys.INK[k],line(p,w,e))

def line(p, w, ends=(0,0)):
    return affinity.scale(asleep.stroke([(8*a,8*b) for a,b in p],8*w,ends),1/8,1/8,origin=(0,0))

def black(page, where, left, off=5.):
    """The outline of the skirt in its own ink: brown only beside the jacket, never in the colour of its shade."""
    x,y,X,Y = where; b = (x-90,y-120,X+20,Y+60); rs = page.near(b); own = lambda *k: unary_union([page.area(r) for r in rs if r[1]<2 and any(r[0][0] in keys.STUFF[v] for v in k)]+[Polygon()]); jacket,skirt,skin = own('coat','gold').buffer(off),own('skirt').buffer(1.2),own('skin','shirt').buffer(1.5); n = 0; S = unary_union([page.area(r) for r in rs]); rim = S.boundary.buffer(1.6)
    for r in rs:
        if r[1]<2: continue
        g = page.area(r); c = r[0][0]
        if c==DEEP and g.centroid.x>left and g.intersection(rim).area>.3*g.area: page.put(r,(LINE,g)); n += 1
        elif c in (keys.INK['coat'],keys.INK['gold']):
            far = g.difference(jacket).difference(skin); far = unary_union([q for q in asleep.cells(far) if q.area>2 and q.intersection(skirt).area>.55*q.area]+[Polygon()])
            if far.is_empty: continue
            page.put(r,(c,g.difference(far)),(LINE,far.buffer(.05))); n += 1
    return n

def one(a):
    out,key = a; film,k = key.split('_'); src = next(f'{out}/{d}/{key}.json' for d in ('held','even') if os.path.exists(f'{out}/{d}/{key}.json')); page = Page(json.load(open(src))); where = WHERE[film][1]; n = black(page,where,WHERE[film][2]); c = cut(page,where,CHORD.get(key)) if int(k) in WHERE[film][0] else None
    if key in REPAIR: repaired(page,**REPAIR[key]); n += 1
    n += outlined(page,where)
    if n or c is not None: json.dump(page.done(),open(f'{out}/held/{key}.json','w'),separators=(',',':'))
    return key,n,None if c is None else [round(float(v),1) for q in c for v in q]

if __name__=='__main__':
    out = sys.argv[1]; ks = sys.argv[2:] or [f'{f}_{k}' for f,r in (('lie',range(63)),('sit',range(15,32))) for k in r if os.path.exists(f'{out}/even/{f}_{k}.json')]; os.makedirs(f'{out}/held',exist_ok=True)
    with ProcessPoolExecutor(3) as p:
        for v in p.map(one,[(out,k) for k in ks]): print(*v)
