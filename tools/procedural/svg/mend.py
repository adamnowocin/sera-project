"""mend.py OUT [KEYS]: single faults of drawings put right by hand: shapes that got the colour of something else, and lines drawn anew. Points are pixels of the film. -> OUT/held/KEY.json"""
import json, os, sys
import numpy as np
from shapely import affinity
from shapely.geometry import Polygon
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); sys.dont_write_bytecode = True
import keys, steady, trace
from tail import fine

# paint: colour, a point that the shape lies round (its box holds it, no wider than the last number), the colour it should have (None: gone); fills: laid over the shades; lines: as in tail.py
MENDS = {
'lie_46':dict(paint=[('#281210',(631,705),12,'#08090b'),('#281210',(634.5,705),6,'#08090b')],lines=[]),
'lie_47':dict(paint=[('#4a2e21',(598,736),14,'#20201e')],lines=[]),
'lie_69':dict(paint=[('#f9f1df',(669,603),16,'#ffe1c7')],lines=[]),
'lie_70':dict(paint=[('#f9f1df',(692,618),11,'#eeb8a2'),('#ffe1c7',(692,612),11,'#eeb8a2'),('#121319',(687,609),6,None),('#121319',(691,613),16,None),('#121319',(697,612),4,'#281210')],
    fills=[('#ffe1c7',((684.2,600.6),(689,600.6),(689,606),(687,614.6),(685.4,616),(684,618.4))),('#eeb8a2',((687.6,605),(691,604.2),(695.4,605.6),(696.6,612),(697.2,618.6),(695.6,621.6),(693.4,622.8),(690.2,621.4),(687.6,617.6),(686.9,612)))],
    lines=[('fine',1.2,(.3,0),((687.6,600.6),(686.7,606),(686.4,611),(686.6,616.4))),('skin',1.2,(0,0),((684,619.4),(685.6,616.6),(686.6,615.4),(687.4,618),(690,621.6),(693.6,623),(696.2,621.4),(697.4,618),(697.8,614.4)))])}

# arms/KEY: rags of the old sofa round the line of the elbow (box); crumbs.py would take the line with them
RAGS = {'lie_80':(640,600,713,613)}; ELBOW = {'lie_80':[('#d0bcab',((645,602),(660,602),(680,600),(712,598),(712,602.6),(700,603.8),(690,604.9),(680,606.6),(670,607.8),(655,608.7),(649,608)))]}
def rid(j, box, colours=('#3b4051','#2c3140','#222838')):
    import re; s,o = steady.frame(j); s,o = s/steady.R,o/steady.R; shapes,counts = [],[0]*len(j['layers']); at = np.searchsorted(np.cumsum(j['layers']),np.arange(len(j['shapes'])),side='right')
    for i,q in zip(at,j['shapes']):
        if q[0] in colours:
            kept = [d for d,c in zip(re.findall(r'M[^z]*z',q[1]),steady.curves(q[1])) if not ((c*s+o).min(0)>box[:2]).all() or not ((c*s+o).max(0)<box[2:]).all()]; q = [q[0],''.join(kept),*q[2:]] if kept else None
        if q: shapes.append(q); counts[i] += 1
    return dict(j,shapes=shapes,layers=counts)
def mended(j, h):
    s,o = steady.frame(j); u,o = s/steady.R,o/steady.R; shapes,counts = [],[]; at = np.searchsorted(np.cumsum(j['layers']),np.arange(len(j['shapes'])),side='right'); counts = [0]*len(j['layers']); left = list(h['paint'])
    for i,q in zip(at,j['shapes']):
        x0,y0,x1,y1 = [v*u+o[k%2] for k,v in enumerate(q[2:6])]; hit = next((p for p in left if p[0]==q[0] and x0<p[1][0]<x1 and y0<p[1][1]<y1 and x1-x0<p[2]),None)
        if hit: left.remove(hit); q = [hit[3],*q[1:]] if hit[3] else None
        if q: shapes.append(q); counts[i] += 1
    if left: raise SystemExit(f'not found: {left}')
    s = u*j['unit']; drawn = lambda c,q: trace.pack([[keys.bgr(c),trace.ink.drawn(affinity.affine_transform(q,[1/s,0,0,1/s,*(-o/s)]))]],j['unit'])
    for c,p in h.get('fills',()): new = drawn(c,Polygon(p)); at = sum(counts[:3]); shapes[at:at] = new; counts[2] += len(new)
    for k,w,t,p in h['lines']: new = drawn(keys.INK[k],fine(k,w,t,p)); shapes += new; counts[3] += len(new)
    return dict(j,shapes=shapes,layers=counts)

if __name__=='__main__':
    out = sys.argv[1]
    for k,box in RAGS.items(): p = f'{out}/arms/{k}.json'; j = mended(rid(json.load(open(p)),box),dict(paint=[],lines=[],fills=ELBOW[k])); json.dump(j,open(p,'w'))
    for k in sys.argv[2].split(',') if len(sys.argv)>2 else MENDS:
        path = next(p for p in (f'{out}/{d}{k}.json' for d in ('held/','even/','')) if os.path.exists(p)); j = mended(json.load(open(path)),MENDS[k]); json.dump(j,open(f'{out}/held/{k}.json','w')); print(k,path,j['layers'])
