"""Hand work on a finished drawing: takes crumbs away, adds strokes, shapes and ovals, opens gaps. Takes seconds, the picture is not traced again.
python3 mend.py CHARACTER.json OUT_DIR        applies the "edits" of every drawing in CHARACTER.json to OUT_DIR/NAME.json and NAME.svg
Always starts from the drawing as it was traced (kept as NAME.raw.json), so the list can be changed and run again. draw.py applies the same list by itself.
Every place is in pixels of the picture (look.py ruler shows them):
{"drop": [x, y]}                         the topmost shape at this point; "group": "lines" to look only there; "any": true to allow a large one
{"clear": [x0, y0, x1, y1]}              every shape that lies wholly inside; "group" as above
{"line": [[x, y], ...], "width": 7}      a stroke through these points; "colour": "#15161c"; "taper": "both" | "start" | "end" | "none"
{"shape": [[x, y], [x, y, 1], ...]}      a filled area through these points, a third value 1 makes a corner; "colour"; "group": "shadows"
{"oval": [x, y, half width, half height, degrees]}   filled with "colour", or with "width" only its ring
{"gap": [[x, y], ...]}                   an opening through which the background is seen (between fingers, under an arm)
{"recolour": "#aabbcc", "to": "#a0b0c0"} one colour everywhere
"group" says where the new shape goes (silhouette, colours, shadows, lines, eyes-open ...), "under": true puts it at the bottom of that group."""
import json, os, shutil, sys
import numpy as np
from scipy.interpolate import CubicSpline
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union
sys.dont_write_bytecode = True
import raster

INK = '#15161c'

def area(path, u):
    """A packed path as an area, in pixels of the drawing."""
    g = Polygon()
    for q in raster.outlines(path):
        if len(q)>3: g = g.symmetric_difference(Polygon(q/u).buffer(0))
    return g

def oval(x, y, a, b, deg=0):
    """An ellipse as four exact arcs."""
    q = .5522847; v = np.array([[1,0],[1,q],[q,1],[0,1],[-q,1],[-1,q],[-1,0],[-1,-q],[-q,-1],[0,-1],[q,-1],[1,-q],[1,0]],float)*(a,b); c,s = np.cos(np.radians(deg)),np.sin(np.radians(deg)); v = v@np.array([[c,s],[-s,c]])+(x,y); return np.stack([v[i:i+4] for i in (0,3,6,9)])

def through(p, closed=False, n=14):
    """A smooth curve through points; a point with a third value 1 is a corner."""
    q = np.array([v[:2] for v in p],float); hard = [len(v)>2 and bool(v[2]) for v in p]
    if closed and not any(hard):
        q = np.vstack([q,q[:1]]); t = np.r_[0,np.cumsum(np.maximum(np.hypot(*np.diff(q,axis=0).T),1e-6)**.5)]; return CubicSpline(t,q,bc_type='periodic')(np.concatenate([np.linspace(a,b,n,endpoint=False) for a,b in zip(t,t[1:])]))
    if closed: i = hard.index(True); q = np.vstack([q[i:],q[:i+1]]); hard = hard[i:]+hard[:i+1]
    cut = [0]+[i for i in range(1,len(q)-1) if hard[i]]+[len(q)-1]; out = []
    for a,b in zip(cut,cut[1:]):
        s = q[a:b+1]
        if len(s)<3: out.append(np.linspace(s[0],s[-1],n)); continue
        t = np.r_[0,np.cumsum(np.maximum(np.hypot(*np.diff(s,axis=0).T),1e-6)**.5)]; out.append(CubicSpline(t,s,bc_type='natural')(np.linspace(0,t[-1],n*(len(s)-1)+1)))
    return np.vstack(out)

def stroke(p, width, taper='both'):
    """An even pen stroke along a curve, thin at the ends that taper."""
    c = through(p,n=22); c = c[np.r_[True,np.hypot(*np.diff(c,axis=0).T)>1e-6]]; s = np.r_[0,np.cumsum(np.hypot(*np.diff(c,axis=0).T))]; full = s[-1]; g = min(full*.42,width*7); w = np.ones(len(c))
    if taper in ('both','start'): w = np.minimum(w,.12+.88*np.sin(np.clip(s/g,0,1)*np.pi/2))
    if taper in ('both','end'): w = np.minimum(w,.12+.88*np.sin(np.clip((full-s)/g,0,1)*np.pi/2))
    r = np.maximum(w*width/2,.35); d = np.gradient(c,axis=0); d /= np.maximum(np.hypot(*d.T),1e-9)[:,None]; m = np.c_[-d[:,1],d[:,0]]*r[:,None]; pieces = [Polygon([c[i]+m[i],c[i+1]+m[i+1],c[i+1]-m[i+1],c[i]-m[i]]).buffer(.02) for i in range(len(c)-1)]
    return unary_union(pieces+[Point(*c[i]).buffer(r[i],12) for i in range(len(c))])

def mended(j, edits):
    from draw import curves, trace, UNIT
    u = j['unit']; k = j['scale']; at = np.array(j['at'],float); here = lambda p: [[(v[0]-at[0])*k,(v[1]-at[1])*k,*v[2:]] for v in p]; groups = {g['name']:g for g in j['groups']}; whole = j['size'][0]*j['size'][1]; col = lambda s: raster.bgr(s)
    packed = lambda g,c,k_=4: [[c,*s[1:]] for s in trace.pack([(col(c),curves(g,k_) if not isinstance(g,list) else g)],UNIT)]
    for n,e in enumerate(edits,1):
        say = lambda t: print(f'edit {n}: {t}',flush=True); only = e.get('group'); bad = only and only not in groups
        if bad: say(f'there is no group {only}; there are {", ".join(groups)}'); continue
        look = [groups[only]] if only else [g for g in j['groups'] if g.get('state','open')=='open']; new = None; c = e.get('colour',INK)
        if 'drop' in e:
            p = Point(*here([e['drop']])[0]); hit = next(((g,s) for g in reversed(look) for s in reversed(g['shapes']) if s[2]<=p.x*u<=s[4] and s[3]<=p.y*u<=s[5] and area(s[1],u).buffer(1).contains(p)),None)
            if hit is None: say('nothing lies there'); continue
            g,s = hit; big = area(s[1],u).area/whole
            if big>.012 and not e.get('any'): say(f'the shape there is large ({big*100:.1f} % of the drawing), left alone; "any": true to take it away'); continue
            g['shapes'] = [q for q in g['shapes'] if q is not s]; say(f'took a {s[0]} shape out of {g["name"]}')
        elif 'clear' in e:
            a,b = here([e['clear'][:2],e['clear'][2:]]); d = 0
            for g in look: keep = [s for s in g['shapes'] if not (s[2]>=a[0]*u and s[3]>=a[1]*u and s[4]<=b[0]*u and s[5]<=b[1]*u)]; d += len(g['shapes'])-len(keep); g['shapes'] = keep
            say(f'took {d} shapes away')
        elif 'gap' in e:
            hole = Polygon(through(here(e['gap']),True)).buffer(0); x0,y0,x1,y1 = [v*u for v in hole.bounds]; d = 0
            for g in look:
                out = []
                for s in g['shapes']:
                    if s[2]>x1 or s[4]<x0 or s[3]>y1 or s[5]<y0: out.append(s); continue
                    was = area(s[1],u); now = was.difference(hole)
                    if was.area-now.area<.5: out.append(s); continue
                    d += 1
                    if now.area>3: out += packed(now,s[0],4 if was.area<40000 else 1.5)
                g['shapes'] = out
            say(f'opened, {d} shapes cut')
        elif 'recolour' in e:
            d = 0
            for g in j['groups']:
                for s in g['shapes']:
                    if s[0].lower()==e['recolour'].lower(): s[0] = e['to']; d += 1
            say(f'{d} shapes have the new colour')
        elif 'line' in e: new = stroke(here(e['line']),e.get('width',7)*k,e.get('taper','both')),'lines'
        elif 'shape' in e: new = Polygon(through(here(e['shape']),True)).buffer(0),'shadows'
        elif 'oval' in e:
            x,y,a,b,*t = e['oval']; (x,y), = here([[x,y]]); w = e.get('width',0)*k/2; new = ([oval(x,y,a*k+w,b*k+w,*t),oval(x,y,max(.1,a*k-w),max(.1,b*k-w),*t)] if w else [oval(x,y,a*k,b*k,*t)]),'lines'
        else: say(f'unknown: {list(e)}')
        if new is not None:
            g = groups[only or new[1]]; s = packed(new[0],c); g['shapes'] = s+g['shapes'] if e.get('under') else g['shapes']+s; say(f'added to {g["name"]}')
    return j

def apply(spec, out):
    from draw import svg
    f = os.path.join(out,spec['name']+'.json'); raw = os.path.join(out,spec['name']+'.raw.json')
    if not os.path.exists(raw): shutil.copyfile(f,raw)
    print(f'{spec["name"]}: {len(spec["edits"])} edits'); j = mended(json.load(open(raw)),spec['edits']); json.dump(j,open(f,'w'),separators=(',',':')); svg(j,f[:-5]+'.svg')

if __name__=='__main__':
    if len(sys.argv)!=3: sys.exit(__doc__)
    some = json.load(open(sys.argv[1])); some = some if isinstance(some,list) else [some]; some = [s for s in some if s.get('edits')]
    if not some: sys.exit('no drawing in this file has "edits"')
    for s in some: apply(s,sys.argv[2])
