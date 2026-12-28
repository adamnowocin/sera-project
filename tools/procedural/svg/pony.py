"""pony.py [OUT]: the ponytail of sleeping Sera (drawing 94, drawn from curves in tail.py) in the kept drawings before it, carried there by the film, and the hand of drawing 85 in drawing 84. Points are pixels of the film in the drawing it is taken from. -> bent/held/lie_84|82|78.json"""
import json, os, sys
import numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); sys.dont_write_bytecode = True
import asleep, carry, inlay, join, keys, steady, trace
from shapely import affinity
from shapely.geometry import Polygon

TAIL = [(412,300),(430,288),(452,288),(465,296),(461,305),(457,318),(456,330),(458,342),(462,354),(468,366),(477,378),(488,390),(500,398),(512,403),(524,412),(538,426),(548,430),(549.5,436),(549.5,457),(549,471),(543.5,487),(544,500),(549,513),(559,525),(571,537),(560,542),(530,540),(505,520),(478,510),(478,490),(495,470),(480,440),(430,418),(412,400)]
REST = [[(476,240),(476,340),(500,375),(530,400),(558,420),(700,420),(700,240)],[(558,424),(555.5,436),(555.5,458),(562,474),(561,489),(562,499),(567,508),(580,519),(700,600),(700,430)]]
HAND = [(780,471),(786,458),(795,440),(806,428),(826,417),(842,420),(856,427),(868,440),(866,452),(850,457),(844,468),(843,484),(828,486),(817,491),(814,503),(809,513),(803,519),(795,526),(788,533),(781,533),(777,528),(774,518),(768,506),(763,494),(762,482),(766,475)]
DOWN = {82:8}                                                                # so that the trim of the collar meets
# under the lock at her neck: the shade of the jacket, not scraps of the collar
NECK = {84:[(554.8,430.6),(559.6,434.6),(560,438.5),(554.6,438.5)],82:[(555.3,429.4),(559.2,431.6),(563.8,434.8),(568,439.5),(566,444),(555,444)],78:[(562.2,413.4),(570,420.6),(574,423.2),(572,428),(561,428)]}
def shaded(j,P,colour='#d0bcab'):
    s,o = steady.frame(j); u,o = s/steady.R,o/steady.R; spot = Polygon((np.array(P)-o)/u); out = []; counts = [0]*4; at = np.searchsorted(np.cumsum(j['layers']),np.arange(len(j['shapes'])),side='right'); pack = lambda c,g: trace.pack([[keys.bgr(c),trace.ink.drawn(affinity.scale(g,1/j['unit'],1/j['unit'],origin=(0,0)))]],j['unit'])
    for i,q,g in zip(at,j['shapes'],asleep.areas(j)):
        if i==3 and counts[3]==0: new = pack(colour,spot); out += new; counts[2] += len(new)
        new = [q] if i==3 or not g.intersects(spot) else pack(q[0],g.difference(spot)) if not g.difference(spot).is_empty else []; out += new; counts[i] += len(new)
    return dict(j,layers=counts,shapes=out)
CHIPS = {85:((778.7,477.7,3),),84:((504.4,371.4,4),),82:((506.2,370.3,4),),78:((517.6,356.9,4),)}          # what is left of the old ear, and a dot on the cuff
def chipped(j,v):
    s,o = steady.frame(j); u,o = s/steady.R,o/steady.R; out = []; counts = [0]*4; at = np.searchsorted(np.cumsum(j['layers']),np.arange(len(j['shapes'])),side='right')
    for i,q,g in zip(at,j['shapes'],asleep.areas(j)):
        near = [w for w in asleep.cells(g) if any(w.bounds[0]*u+o[0]>x-r and w.bounds[2]*u+o[0]<x+r and w.bounds[1]*u+o[1]>y-r and w.bounds[3]*u+o[1]<y+r for x,y,r in v)]
        if near: print('  chip',q[0],round(sum(w.area for w in near)*u*u,1)); g = g.difference(asleep.unary_union([w.buffer(.01/u) for w in near])); q = None if g.is_empty else trace.pack([[keys.bgr(q[0]),trace.ink.drawn(affinity.scale(g,1/j['unit'],1/j['unit'],origin=(0,0)))]],j['unit'])[0]
        if q: out.append(q); counts[i] += 1
    return dict(j,layers=counts,shapes=out)
def went(F,A,b,R):
    p = np.array(Polygon(R).segmentize(4).exterior.coords)[:,:2]; return (p+join.shift(join.basis(p,F.at,A.at,A.n),A.K[b]+A.r,A.n[0])).tolist()
def taken(F,k,j,b,into,must,never,room,down=0):
    A = join.Cel(F,k,j); must,never = [[went(F,A,b,R) for R in Q] for Q in (must,never)]; c = A.put(b,1.); c['at'] = [c['at'][0],c['at'][1]+down]; return inlay.inlay(F,into,c,[must,never],room=room),must,never

if __name__=='__main__':
    F = carry.Film('lie'); src = lambda k: json.load(open(carry.path(f'lie_{k}'))); own = lambda k: json.load(open(f'{sys.argv[1]}/own_{k}.json')) if len(sys.argv)>1 else src(k); out = sys.argv[2] if len(sys.argv)>2 else 'bent/held'
    j,k,m,n = src(94),94,[TAIL],REST; cuff = chipped(src(85),CHIPS[85]); json.dump(cuff,open(f'{out}/lie_85.json','w'))
    for b in (84,82,78): j,m,n = taken(F,k,j,b,own(b),m,n,26,DOWN.get(b,0)); j = chipped(shaded(j,NECK[b]),CHIPS[b]); k = b; m,n = [[np.array(R) for R in Q] for Q in (m,n)]; json.dump(j if b!=84 else taken(F,85,cuff,84,j,[HAND],[],8,4)[0],open(f'{out}/lie_{b}.json','w')); print(b,flush=True)
