"""The pen: the one on the desk, drawn with a ruler, and the same one in her hand, where only what her fingers leave free is seen."""
import numpy as np
from shapely import affinity
from shapely.geometry import LineString,Polygon,box
from shapely.ops import unary_union
import trace

LONG = 223.69                                    # from its point to its button, in the pixels of the room; all measures below are in these
BLUE,STEEL,INK = (122,66,40),(176,168,160),(30,22,20)

def drawn(a, b, clip=True, line=2.6):
    """Its point a and its button b -> the fields (colour, area), the ink on them and its whole outline."""
    a,b = np.array(a,float),np.array(b,float); z = np.hypot(*(b-a))/LONG; d = (b-a)/np.hypot(*(b-a)); n = np.array([-d[1],d[0]]); at = lambda *p: Polygon([a+z*(u*d+v*n) for u,v in p]); bar = lambda u0,u1,v0,v1=None: at((u0,-v0),(u1,-v0 if v1 is None else -v1),(u1,v0 if v1 is None else v1),(u0,v0)); rib = lambda u0,u1,v0,v1: at((u0,v0),(u1,v0),(u1,v1),(u0,v1))
    end = LONG-16; nib,cone,ring,body,band,cap,knob = bar(0,9,1.5,2.6),bar(8,40,2.8,7.6),bar(40,46,8.2),bar(46,166,8.6),bar(166,171,8.9),bar(171,end,8.6),rib(end,LONG,-4.6,4.6); hook = unary_union([rib(128,end-6,-14,-9),rib(end-14,end-6,-14,-2),affinity.rotate(affinity.scale(Polygon([a+z*(130*d-11*n)+z*4*np.array([np.cos(t),np.sin(t)]) for t in np.linspace(0,2*np.pi,24,endpoint=False)]),1,.95),0)])
    fields = [((92,88,84),nib),(STEEL,cone),((232,228,222),rib(12,40,-3.4,-.6)),((112,106,100),at((12,2),(40,3.4),(40,7.6),(8,2.8))),((214,208,200),ring),(BLUE,body.union(cap)),((186,132,96),rib(46,end,-5.4,-2.4)),((84,42,26),rib(46,end,3.4,8.6)),((214,208,200),band),(STEEL,knob),((232,228,222),rib(end+1,LONG-1,-3,-.6))]
    all_ = unary_union([nib,cone,ring,body,band,cap,knob]); ink = [rib(u-.9,u+.9,-8.6,8.6) for u in (40,46,166,171,end)]+[bar(8,9.6,2.8)]
    if clip: fields += [(INK,hook.buffer(1.7*z)),((206,200,192),hook),((240,238,234),rib(134,end-10,-13,-11.4))]; all_ = all_.union(hook)
    return fields,unary_union(ink),all_,line*z

def held(layers, a, b, clip=True, near=None, wide=13., edge=8.):
    """The layers of a drawing with this pen in place of the one read there: a its point, b its button. It lies over her hand, and only the thumb over it; near: from this height down the other hand is in front of it too."""
    base,shade,eyes,lines = layers; fields,ink,all_,line = drawn(a,b,clip); solid = lambda g: trace.ink.solid(g).buffer(0); flesh = lambda c: c[2]-c[0]>45 and c[2]>170
    shape = lambda q: [d for v in getattr(q,'geoms',[q]) if v.geom_type=='Polygon' and v.area>12 for d in trace.ink.drawn(v)]
    areas = [[(c,g,solid(g)) for c,g in l] for l in (base,shade)]; old = LineString([a,b]).buffer(.125*np.hypot(b[0]-a[0],b[1]-a[1]),cap_style='square'); hand = unary_union([q for l in areas for c,_,q in l if flesh(c)]).intersection(old.buffer(300))
    away = lambda c,q: not flesh(c) and q.area>0 and q.intersection(old).area>.8*q.area; keep = [[(c,g) for c,g,q in l if not away(c,q)] for l in areas]
    around = all_.buffer(30); axis = LineString([a,b]); thumb = hand.intersection(around).buffer(-9).buffer(9); thumb = unary_union([v for v in getattr(thumb,'geoms',[thumb]) if v.intersection(axis).length>18]+([hand.intersection(box(-1e4,near,1e4,1e4))] if near else [])).buffer(edge).intersection(hand.buffer(edge))
    rest = unary_union([q for l,(k,n) in zip(areas,((0,1),(1,0))) for c,_,q in l[n:] if not away(c,q)]); gone = old.difference(rest.buffer(wide)); keep[0][0] = (base[0][0],shape(areas[0][0][2].difference(gone)))
    rim = all_.buffer(line,join_style='round'); by = rim.buffer(9); left = lambda q: unary_union([v for v in (lambda u: getattr(u,'geoms',[u]))(q.difference(rim)) if not by.contains(v)]+[q.intersection(rim)])
    out = [(c,g) if not (q := solid(g)).intersects(by) else (c,shape(left(q.difference(gone)))) for c,g in lines]; put = lambda c,q: (np.array(c,float),shape(q.difference(thumb)))
    return [keep[0],keep[1],eyes,[s for s in out+[put(INK,rim)]+[put(c,q) for c,q in fields]+[put(INK,ink)] if s[1]]]
