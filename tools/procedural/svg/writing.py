"""She writes: forty drawings from one body, one sleeve and one hand with the pen, all of them real ones. The arm slides behind the lapel and lifts from the shoulder; the hand rocks about the point of the pen."""
import json, os, sys
import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union
import ink, parts, pen
from parts import area, cut, moved, rows, spread, without

BODY = 'write_31'                                                            # the drawing everything is taken from
CHEST = [(1799,1574),(1803,1590),(1820,1646),(1809,1672),(1794,1705),(1774,1745),(1759,1775),(1753,1800),(1755,1830),(1756,1858),(1747,1880),(1736,1920),(1729,1960),(1726,1995),(1728,2030),(1735,2070),(1740,2092)]          # where the ribbon and the lapel begin, over the sleeve
ARM = Polygon([(-200,1500),(1790,1500),*CHEST,(1742,2112),(1700,2214),(1640,2246),(900,2277),(-200,2277)])
HAND = Polygon([(-200,1500),(718,1500),(718,2011),(738,2010.5),(752,2041),(758,2070),(759,2100),(758,2130),(757,2167),(729,2168.5),(722,2171),(690,2300),(-200,2300)])          # her hand as far as the cuff
LINING = Polygon([(690,2300),(722,2171),(729,2168.5),(757,2167),(752,2190),(746,2190),(740,2300)])                    # what of the cuff is seen behind her wrist
SHOULDER = 1900,2060                                                          # it turns about here when it lifts
MENDED = [(293.5,2108),(294,2128),(296.5,2147),(304,2166)],[(408,2060),(425,2051.5),(446,2046)],[(350,2070),(350.5,2085),(347,2096)]          # where the lines of her finger and thumb are broken at the pen
POINT = 280,2265                                                              # of the pen

def taken(layers, zone, part=.9):
    """The layers cut in two: what lies in the zone, and the rest. A colour that mostly lies in it goes with it whole, so that no sliver stays."""
    base,shade,eyes,lines = layers; mine = [[(q := area(g)).area>0 and q.intersection(zone).area>part*q.area for c,g in l] for l in (base[1:],shade)]; whole = unary_union([area(g) for l,m in zip((base[1:],shade),mine) for (c,g),o in zip(l,m) if o]+[zone])
    inside = [cut(base[:1],whole)+[s for s,o in zip(base[1:],mine[0]) if o]+cut([s for s,o in zip(base[1:],mine[0]) if not o],zone),[s for s,o in zip(shade,mine[1]) if o]+cut([s for s,o in zip(shade,mine[1]) if not o],zone),[],cut(lines,zone)]
    outside = [without(base[:1],whole)+without([s for s,o in zip(base[1:],mine[0]) if not o],zone),without([s for s,o in zip(shade,mine[1]) if not o],zone),eyes,without(lines,zone)]
    return inside,outside

SKIN,COAT,INKED,SHADE = '#ffe1c7','#f9f1df','#2c3a60','#dccdb8'
EYE = 1640,718,1800,862
SEEN = [(0,0,0),(1,2.5,0),(2,5.5,0),(3,9,0),(4,13.5,0),(5,17,0),(6,20,0),(7,24,0),(8,28,0),(9,31.5,0),(10,22,-5),(11,9,-15),(12,-7.5,-8),(13,-20,-3.5),(14,-30,0),(15,-28,0),(16,-25,0),(17,-22,0),(18,-19,0),(19,-15.5,0),(20,-12,0),(21,-9,0),(22,-7,0),(23,-14.5,-8),(24,-24,-16.5),(25,-38,-8.5),(26,-51,-5),(27,-61,0),(28,-58.5,0),(29,-55.5,0),(30,-52.5,0),(31,-50,0),(32,-47.5,0),(33,-45,0),(34,-42.5,0),(35,-39.5,0),(36,-34,-7),(37,-24,-16.5),(38,-12.5,-8),(39,-5,-4)]          # how far her hand is from where it was at first, in film pixels, as the film has it
UPRIGHT = {1,3,5,7,9,15,18,21,28,30,32,33,35}                                 # the drawings in which the pen stands steeper
WORDS = (2,9),(14,22),(27,35)
FAR = -50.                                                                    # the sleeve reaches no further than on its drawing
where = lambda k: (SEEN[k][1]*(-FAR/61 if SEEN[k][1]<0 else 1.),SEEN[k][2])

def tapered(p, w):
    """A stroke through the points, as wide as given at each."""
    from scipy.interpolate import PchipInterpolator, CubicSpline
    p = np.array(p,float); t = np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))]; u = np.linspace(0,t[-1],60); q = CubicSpline(t,p)(u); r = PchipInterpolator(t,np.array(w)/2)(u); d = np.gradient(q,axis=0); n = np.c_[-d[:,1],d[:,0]]/np.hypot(*d.T)[:,None]; return Polygon(np.vstack([q+n*r[:,None],(q-n*r[:,None])[::-1]])).buffer(0)

def lids(layers, shut):
    """Her eye half shut or shut: the lashes come down over the iris, no lash below."""
    base,shade,eyes,lines = layers; x0,y0,x1,y1 = EYE; own = lambda g: (lambda b: x0<b[0] and b[2]<x1 and y0-8<b[1] and b[3]<y1)(spread(g)); old = [s for l in (base[1:],shade,eyes,lines) for s in l if own(s[1])]; lash = max((s for s in lines if own(s[1])),key=lambda s: area(s[1]).area)
    skin = [[SKIN,rows(unary_union([area(g) for _,g in old]).buffer(4))]]; keep = lambda l: [s for s in l if not own(s[1])]; base,shade,lines = base[:1]+keep(base[1:]),keep(shade),keep(lines)
    if shut: return [base,shade+skin,[],lines+[[lash[0],rows(tapered([(1671,846),(1704,838),(1745,816),(1782,791),(1811,768)],[7,19,18,11,1]))],['#281210',rows(tapered([(1674,806),(1698,798),(1722,792)],[2,5,1]))]]]
    low = moved([lash],(1,27),-3,(1720,760))[0]; under = Polygon([(1600,790),(1700,797),(1800,757),(1800,900),(1600,900)]); return [base,shade+skin+cut([s for s in old if s[0]!=SKIN and s is not lash and s in eyes],under),[],lines+[low,['#281210',rows(tapered([(1652,752),(1690,741),(1729,735)],[2,6,1]))]]]

def word(x0, x1, y, seed):
    """Small even loops of a running hand, in film pixels."""
    r = np.random.default_rng(seed); n = max(3,round((x1-x0)/3.4)); t = np.linspace(0,n,n*24); tall = np.interp(t,np.arange(n+1)+.5,r.choice([.8,1,1.1,2.],n+1)); up = 1.7*tall*(1-np.cos(2*np.pi*t))/2; return np.c_[x0+(x1-x0-1.2)*t/n+1.15*np.sin(2*np.pi*t)*np.interp(t,np.arange(n+1)+.5,r.uniform(.5,1.1,n+1))+.32*up,y-up+.6]

def composed(D):
    arm,body = taken(D.layers,ARM); hand,rest = taken(arm,HAND); hand[0] = [[SKIN if c==COAT else c,g] for c,g in hand[0]]; hand[3] += [['#281210',rows(tapered(m,[5]*len(m)))] for m in MENDED]; lining,sleeve = taken(rest,LINING); flat = lambda l: sum(l,[]); film = lambda p: (np.asarray(p,float)-D.at)/D.s; point = D.at+np.array(POINT)*D.s
    on = lambda q: np.c_[q[:,0]+13,2100+(q[:,1]-2100)*.972]; wrist = [[c,[on(q.reshape(-1,2)).reshape(q.shape) for q in g]] for l in hand for c,g in cut(l,Polygon([(650,1900),(800,1900),(800,2300),(650,2300)])) if area(g).area>40]; edge = [[c,[on(q.reshape(-1,2)).reshape(q.shape) for q in g]] for c,g in cut(hand[3],Polygon([(702,1980),(720,1980),(720,2030),(702,2030)]))]; look = {24:lids(body,True),25:lids(body,False)}; texts = [word(point[0]+where(a)[0]-FAR-1,point[0]+where(b)[0]-FAR+1.5,point[1],i) for i,(a,b) in enumerate(WORDS)]; sheet = sheet_(film)
    for k in range(len(SEEN)):
        dx,dy = where(k); by = ((dx-FAR)/D.s,0.); lift = np.degrees(np.arcsin(-dy/D.s/(SHOULDER[0]-POINT[0]))); about = np.array(SHOULDER)+by; all_ = lambda l: moved(moved(l,by),(0,0),lift,about); tip = np.array(all_([['',[np.array([[POINT]*4],float)]]])[0][1][0][0,0]); rock = -1.3*(k in UPRIGHT)
        put = [[SHADE,rows(Polygon(film(np.c_[point[0]+dx-FAR+58+(58+dy*1.6)*np.cos(v),point[1]+.8+(4.6+dy*.15)*np.sin(v)])).intersection(sheet))] for v in (np.linspace(0,2*np.pi,60,endpoint=False),)]
        for (a,b),t in zip(WORDS,texts):
            if k<a or k>37: continue
            q = t if k>=b else t[t[:,0]<=point[0]+dx-FAR]
            if len(q)>3: put.append([INKED,rows(LineString(film(q)).buffer(.42/D.s),4)])
        put = [s for s in put if s[1]]; grip = lambda l: moved(all_(l),(0,0),rock,tip); yield k,put+all_(flat(lining))+grip(wrist)+grip(flat(hand)+edge)+all_(flat(sleeve))+flat(look.get(k,body))

def sheet_(film):
    """The sheet on the desk of the room, in the pixels of the drawing."""
    from furniture import SHEETS
    q,X,Y = 2.70703,64.03,385; return Polygon(film((np.array(SHEETS[2],float)/4.25-(X,Y))*q))

if __name__ == '__main__':
    out = sys.argv[1]; os.makedirs(f'{out}/made',exist_ok=True); D = parts.Drawing(f'{out}/{BODY}.json')
    for k,shapes in composed(D): json.dump(parts.packed(shapes,D.size,D.at,D.s),open(f'{out}/made/write_{k}.json','w'))
