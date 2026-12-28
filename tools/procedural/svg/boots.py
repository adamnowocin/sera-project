"""boots.py OUT: her boots as they are left beside the sofa. Each is taken once from a drawing in which it stands free, so that it is the same in every drawing after that.
-> OUT/made/standing.json {left, right: [x, y, width and height in the film, shapes in sixteenths of a film pixel]}"""
import json, os, re, sys
import numpy as np
from shapely.geometry import Polygon,box
from shapely.ops import unary_union
import fit, trace
from keys import bgr,INK

# The first stands free in drawing 47. The second is still between her fingers in 49: it is cut out along the loop at its heel.
LEFT,RIGHT = 47,49
LOOP = [(600,5100),(600,4500),(880,3900),(880,3790),(1174,3818),(1192,3789),(1197,3765),(1194,3745),(1205,3727),(1222,3712),(1232,3711),(1255,3713),(1278,3717),(1290,3721),(1297,3745),(1297,3775),(1288,3795),(1285,3812),(1293,3823),(1345,3862),(1450,3900),(1450,5100)]
UNIT = 16

def cubics(part, u):
    v = [int(x) for x in re.findall(r'-?\d+',part)]; X,Y = v[:2]; out = []
    for i in range(2,len(v),6): out.append([[X,Y],*[[X+v[i+o],Y+v[i+o+1]] for o in (0,2,4)]]); X += v[i+4]; Y += v[i+5]
    return np.array(out,float)/u

def cut(j, choose):
    """The shapes of a drawing that lie in one part of its outline, in the film."""
    u = j['unit']; X,Y,q = j['film']; s = q/j['z']; read = lambda d: [cubics(p,u) for p in re.findall(r'M[^z]*z',d)]; whole = unary_union([Polygon(fit.points(c,5)).buffer(0) for c in read(j['shapes'][0][1])]); zone = choose(sorted(getattr(whole,'geoms',[whole]),key=lambda g: -g.area)); out = []
    warm = [bgr(INK[n]) for n in ('coat','gold','skin','fine')]; dark = '#08090b'
    for c,d,x0,y0,x1,y1 in j['shapes']:
        a,b,e,f = zone.bounds
        if x1/u<a or x0/u>e or y1/u<b or y0/u>f: continue
        g = read(d); p = trace.ink.solid(g).buffer(0); r = p.intersection(zone)
        if r.area<20: continue
        if r.area<p.area*.995: g = [v for w in getattr(r,'geoms',[r]) if w.geom_type=='Polygon' and w.area>30 for v in trace.ink.drawn(w)]
        if not g: continue
        if isinstance(c,str) and any(np.abs(np.array(bgr(c),float)-t).max()<1.5 for t in warm): c = dark
        out.append((c if isinstance(c,str) else [*[v/u*s*UNIT for v in c[:4]],*c[4:]],[v*s*UNIT for v in g]))
    at = np.min([v.min((0,1)) for _,g in out for v in g],0); done = []
    for c,g in out:
        t = ''
        for v in g:
            v = np.rint(v-at).astype(int); x,y = v[0,0]; t += f'M{x} {y}c'; row = []
            for b in v: row += [w for px,py in b[1:] for w in (int(px-x),int(py-y))]; x,y = b[3]
            t += ' '.join(map(str,row)).replace(' -','-')+'z'
        done.append([c if isinstance(c,str) else [*[round(v-at[i%2]) for i,v in enumerate(c[:4])],*c[4:]],t])
    size = np.max([v.max((0,1)) for _,g in out for v in g],0)-at; return [X+q*j['at'][0]+at[0]/UNIT,Y+q*j['at'][1]+at[1]/UNIT,*[float(v)/UNIT for v in size],done]

def stood(k):
    """Which of them stand on the floor in a drawing of the sofa."""
    return ('left',) if 32<=k<=49 else ('left','right') if k>=50 else ()

def without(j, places):
    """A drawing without the boot that stands apart from her: it has a place of its own. Any other part that is on its own (an arm, a leg, her body above a fold) stays."""
    u = j['unit']; X,Y,q = j['film']; s = q/j['z']; at = (X+q*j['at'][0],Y+q*j['at'][1]); spots = [box((x-at[0])/s-60,(y-at[1])/s-60,(x+w-at[0])/s+60,(y+h-at[1])/s+60) for x,y,w,h in places]; read = lambda d: [(p,cubics(p,u)) for p in re.findall(r'M[^z]*z',d)]; whole = unary_union([Polygon(fit.points(c,5)).buffer(0) for _,c in read(j['shapes'][0][1])]); parts = sorted(getattr(whole,'geoms',[whole]),key=lambda g: -g.area); apart = [g.buffer(4) for g in parts[1:] if g.area>9000 and any(b.contains(g) for b in spots)]
    if not apart: return j
    own = lambda c: any(g.contains(Polygon(fit.points(c,5)).buffer(0)) for g in apart); shapes = [[c,''.join(p for p,q in read(d) if not own(q)),*box] for c,d,*box in j['shapes']]; return dict(j,shapes=[q for q in shapes if q[1]])

def added(entry, which, standing):
    """The packed drawing with the names of the boots that lie under it: its corner moves to where they begin, by whole units, so that they never move."""
    X,Y,k,w,h,shapes = entry; own = [standing[n] for n in which]
    if not own: return entry
    corner = lambda v,i: own[0][i]-max(0,*[np.ceil((own[0][i]-q)*UNIT) for q in (v,*[b[i] for b in own])])/UNIT; x,y = corner(X,0),corner(Y,1); x1,y1 = [max(v+q,*[b[i]+b[i+2] for b in own]) for i,(v,q) in enumerate(((X,w),(Y,h)))]; dx,dy = round((X-x)*UNIT),round((Y-y)*UNIT)
    to = lambda d: re.sub(r'M *(-?\d+)[ ,]*(-?\d+)',lambda m: f'M{int(m[1])+dx} {int(m[2])+dy}',d); return [x,y,k,round(x1-x)+1,round(y1-y)+1,[[c if isinstance(c,str) else [c[0]+dx,c[1]+dy,c[2]+dx,c[3]+dy,*c[4:]],to(d)] for c,d in shapes],[f'lie/{n}' for n in which]]

if __name__=='__main__':
    out = sys.argv[1]; os.makedirs(f'{out}/made',exist_ok=True); left,right = [json.load(open(f'{out}/lie_{k}.json')) for k in (LEFT,RIGHT)]
    json.dump(dict(left=cut(left,lambda g: g[1].buffer(3)),right=cut(right,lambda g: g[0].buffer(3).intersection(Polygon(LOOP)))),open(f'{out}/made/standing.json','w'))
