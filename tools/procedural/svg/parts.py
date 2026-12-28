"""Parts of finished drawings: read back from their paths, cut along a line, slid, turned and put together again."""
import json, re
import numpy as np
from shapely.geometry import box
from shapely.ops import unary_union
import ink, trace

def curves(d, unit):
    """A path of the drawings -> its closed rows of curves (n,4,2) in pixels."""
    out = []
    for part in re.findall(r'M[^z]*z',d):
        v = np.array(re.findall(r'-?\d+',part),float); at = v[:2]; q = v[2:].reshape(-1,3,2); ends = at+np.cumsum(q[:,2],0); starts = np.vstack([at,ends[:-1]]); out.append(np.concatenate([starts[:,None],q+starts[:,None]],1)/unit)
    return out

class Drawing:
    """layers: rows of [colour, curves]; at, s: film pixels of its corner and of one of its pixels."""
    def __init__(self, path):
        j = json.load(open(path)); u = j['unit']; X,Y,q = j['film']; self.size = j['size']; self.s = q/j['z']; self.at = np.array([X+q*j['at'][0],Y+q*j['at'][1]]); shapes = [[c if isinstance(c,str) else [*[v/u for v in c[:4]],*c[4:]],curves(d,u)] for c,d,*_ in j['shapes']]; n = np.cumsum([0,*j['layers']]); self.layers = [shapes[a:b] for a,b in zip(n,n[1:])]

area = lambda g: ink.solid(g).buffer(0)
spread = lambda g: (lambda p: (*p.min(0),*p.max(0)))(np.vstack([q.reshape(-1,2) for q in g]))

def rows(q, least=12):
    return [d for v in getattr(q,'geoms',[q]) if v.geom_type=='Polygon' and v.area>least for d in ink.drawn(v)]

def cut(shapes, zone, least=12):
    """What of the shapes lies in the zone; a shape wholly in it keeps its own curves."""
    out = []; B = box(*zone.bounds)
    for c,g in shapes:
        if not g or not box(*spread(g)).intersects(B): continue
        q = area(g)
        if not q.intersects(zone): continue
        if zone.contains(q): out.append([c,g]); continue
        d = rows(q.intersection(zone),least)
        if d: out.append([c,d])
    return out

def without(shapes, zone, least=12):
    out = []; B = box(*zone.bounds)
    for c,g in shapes:
        if not g: continue
        q = area(g) if box(*spread(g)).intersects(B) else None
        if q is None or not q.intersects(zone): out.append([c,g]); continue
        d = rows(q.difference(zone),least)
        if d: out.append([c,d])
    return out

def moved(shapes, by=(0,0), turn=0., about=(0,0), scale=1.):
    """Slid by, turned by degrees (clockwise on the page) about a point."""
    t = np.radians(turn); R = scale*np.array([[np.cos(t),np.sin(t)],[-np.sin(t),np.cos(t)]]); f = lambda p: (np.asarray(p,float)-about)@R+about+by
    return [[c if isinstance(c,str) else [*f(c[:2]),*f(c[2:4]),*c[4:]],[f(q) for q in g]] for c,g in shapes]

def named(c):
    return c if isinstance(c,str) else '#%02x%02x%02x'%tuple(int(round(v)) for v in reversed(c))

def packed(shapes, size, at, s, unit=8):
    """As the page's packing step reads it: at and s in film pixels."""
    bgr = lambda c: np.array([int(c[i:i+2],16) for i in (5,3,1)],float) if isinstance(c,str) else c if len(c)==3 else (*c[:4],bgr(c[4]),bgr(c[5]))
    return dict(unit=unit,size=[int(v) for v in size],film=[float(at[0]),float(at[1]),float(s)],at=[0,0],z=1.,shapes=trace.pack([(bgr(c),g) for c,g in shapes],unit))
