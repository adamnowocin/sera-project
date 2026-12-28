"""clear.py OUT [KEYS] [INTO]: what was left of the sofa between her fingers and at her cuffs is cut out, so that the real one is seen there. Points are pixels of the film. -> OUT/held/lie_K.json"""
import json, os, sys
import numpy as np
from shapely import affinity
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); sys.dont_write_bytecode = True
import keys, steady, trace
from asleep import areas, cells

NAVY = ('#222838','#363d50','#2c3140','#3b4051')
# zone: where nothing of the colour of her skirt can be hers (boxes); lines: edges of the old sofa that ran on past her hand (corners)
PLACES = {
0:dict(zones=((670,730,688,760),(689,684,700,720)),lines=()),
2:dict(zones=((664,725,680,756),(685,736,697,756)),lines=(((687.4,739.6),(695.4,738.6),(694.6,745),(686.8,745)),)),
4:dict(zones=((647,726,662,762),),lines=(((653,739),(659,739),(659,743),(653,743)),((673.4,738.4),(694.6,738.2),(694.6,743.4),(672.8,743.4)),)),
6:dict(zones=((668,724,684,744),(690,706,699,722)),lines=(((671.6,737),(680.6,737),(680.8,743),(671,743)),((643,735),(648.2,735),(647.6,740),(647.9,746),(643,746)))),
7:dict(zones=((672,728,688,768),(688,682,700,716)),lines=(((678,739),(685.2,739),(685.4,743.6),(678,743.6)),((645,735),(650,735),(649.2,740.6),(649.6,746),(645,746)))),
8:dict(zones=((656,722,674,756),(754,678,772,710)),lines=(((677.4,737.4),(694.6,737.4),(694.6,742.6),(677.4,742.6)),))}

# spots of shade on her forehead that no strand throws: middle and half the size
SPOTS = {82:((581,318.6,6),(558,333,9)),84:((580.3,320.5,8),(556.5,335,9))}
# a slit between two fingers that got the colour of her jacket: a point in it. The edge of the jacket runs lower, behind the little finger, so the sofa is seen through it
SLITS = {85:(845,442.6),86:(847,440.4),87:(849,441.6),90:(852,446.8),94:(851.5,443)}
UNDER = {85:[(857,447),(860.5,444.9),(863,444.2),(868,443.4),(868,446),(860,450)]}      # the jacket behind the tip of the little finger
def under(j, P):
    s,o = steady.frame(j); u,o = s/steady.R,o/steady.R; n = next(i for i,q in enumerate(j['shapes']) if q[0]!=j['shapes'][0][0]); new = trace.pack([[keys.bgr('#f9f1df'),trace.ink.drawn(affinity.scale(Polygon((np.array(P)-o)/u),1/j['unit'],1/j['unit'],origin=(0,0)))]],j['unit'])
    return dict(j,layers=[j['layers'][0]+len(new),*j['layers'][1:]],shapes=j['shapes'][:n]+new+j['shapes'][n:])
def opened(j, p):
    s,o = steady.frame(j); u,o = s/steady.R,o/steady.R; g = areas(j); at = np.searchsorted(np.cumsum(j['layers']),np.arange(len(g)),side='right'); out = []; counts = [0]*len(j['layers'])
    slit = [k for k,(q,a) in enumerate(zip(j['shapes'],g)) if q[0]=='#d0bcab' and at[k]<3 and (a.bounds[2]-a.bounds[0])*u<18 and a.convex_hull.contains(Point((np.array(p)-o)/u))]; assert len(slit)==1,slit
    near = g[slit[0]].buffer(5/u); lines = unary_union([a.intersection(near) for i,a in zip(at,g) if i==3 and a.intersects(near)]); spot = Point((np.array(p)-o)/u)
    hole = next(w for w in cells(near.difference(lines.buffer(.15/u))) if w.distance(spot)<.4/u); assert hole.area*u*u<40,hole.area*u*u; hole = hole.buffer(.5/u)      # all that the two lines enclose, and a little under them
    for k,(i,q,a) in enumerate(zip(at,j['shapes'],g)):
        if k==slit[0]: continue
        if i==3 or not a.intersects(hole): out.append(q); counts[i] += 1; continue
        w = a.difference(hole); rows = trace.ink.drawn(affinity.scale(w,1/j['unit'],1/j['unit'],origin=(0,0))) if not w.is_empty else []; new = trace.pack([[keys.bgr(q[0]),rows]],j['unit']) if rows else []; out += new; counts[i] += len(new); print('  cut',q[0])
    return dict(j,layers=counts,shapes=out)
def wiped(j, v):
    s,o = steady.frame(j); s,o = s/steady.R,o/steady.R; out = []; counts = [0]*len(j['layers']); at = np.searchsorted(np.cumsum(j['layers']),np.arange(len(j['shapes'])),side='right')
    for i,q,g in zip(at,j['shapes'],areas(j)):
        spot = lambda w: any(w.bounds[0]*s+o[0]>x-r and w.bounds[2]*s+o[0]<x+r and w.bounds[1]*s+o[1]>y-r and w.bounds[3]*s+o[1]<y+r for x,y,r in v)
        kept = [w for w in cells(g) if not (q[0] in ('#dda290','#eeb8a2','#b77a71') and spot(w))]
        if len(kept)==len(cells(g)): out.append(q); counts[i] += 1; continue
        rows = trace.ink.drawn(affinity.scale(unary_union(kept),1/j['unit'],1/j['unit'],origin=(0,0))) if kept else []; new = trace.pack([[keys.bgr(q[0]),rows]],j['unit']) if rows else []; print('spot',q[0],len(cells(g))-len(kept)); out += new; counts[i] += len(new)
    return dict(j,layers=counts,shapes=out)

def cleared(j, h):
    s,o = steady.frame(j); u,o = s/steady.R,o/steady.R; s = u*j['unit']; back = lambda q: affinity.affine_transform(q,[1/u,0,0,1/u,*(-o/u)]); g = areas(j); zone = unary_union([box(*q) for q in h['zones']]); zones = back(zone); n = np.cumsum(j['layers']); at = np.searchsorted(n,np.arange(len(g)),side='right'); out = []; counts = [0]*len(n)
    seen = Polygon()                                                         # what of the navy can be seen there, and the lines between two pieces of it
    for q,a in zip(j['shapes'],g):
        if a.intersects(zones): seen = seen.union(a.intersection(zones)) if q[0] in NAVY else seen.difference(a)
    seen = unary_union([w for w in cells(seen) if w.area*u*u>.3]); round = unary_union([w for w in cells(seen.buffer(1.3/u).buffer(-1.8/u).buffer(.6/u)) if w.area*u*u>2]); hole = round.union(back(unary_union([Polygon(q) for q in h['lines']])))
    within = unary_union([w.convex_hull for w in cells(round)]).buffer(-.4/u)
    def add(c, q, least=.6):
        q = unary_union([w for w in cells(q) if w.area*u*u>least and not w.within(within)]); rows = trace.ink.drawn(affinity.scale(q,1/j['unit'],1/j['unit'],origin=(0,0))) if not q.isempty else []; return trace.pack([[keys.bgr(c),rows]],j['unit']) if rows else []
    for i,q,a in zip(at,j['shapes'],g): new = add(q[0],a.difference(hole)) if a.intersects(hole) else [q]; out += new; counts[i] += len(new)
    body = unary_union([a for i,a in zip(at,g) if i==0 and a.intersects(zones)]).difference(hole)
    rim = [w for w in cells(round.boundary.buffer(.62/u).intersection(body.buffer(.1/u))) if w.length*u>5]; new = add(keys.INK['skin'],unary_union(rim),1.); out += new; counts[3] += len(new)
    return dict(j,layers=counts,shapes=out)

if __name__=='__main__':
    out = sys.argv[1]; into = sys.argv[3] if len(sys.argv)>3 else f'{out}/held'
    for k in [int(v) for v in sys.argv[2].split(',')] if len(sys.argv)>2 else (*PLACES,*SPOTS,*SLITS):
        path = next(p for p in (f'{out}/{d}lie_{k}.json' for d in ('held/','even/','')) if os.path.exists(p)); j = json.load(open(path)); json.dump(wiped(j,SPOTS[k]) if k in SPOTS else (under(opened(j,SLITS[k]),UNDER[k]) if k in UNDER else opened(j,SLITS[k])) if k in SLITS else cleared(j,PLACES[k]),open(f'{into}/lie_{k}.json','w')); print(k,path)
