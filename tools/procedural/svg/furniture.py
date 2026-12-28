"""What is drawn with a ruler in the room: the bookcase with its books, the lamp, the paper and the pen, the mug, the edges of the desk and the foot of the wardrobe.
Every shape is a (colour, area); a colour is one, or a straight change from one to another (x, y, x, y, colour, colour)."""
import cv2, numpy as np
from scipy import ndimage
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union
from shapely.prepared import prep
import ink, room, trace as t
from hands import smooth, poly
from room import oval, painted

INK = 9,13,27                                   # the lines of the bookcase
BRASS = 16,44,74                                # those of the lamp
PALE = 122,158,182; LABEL = 134,184,208; BROWN = 34,48,74
VIEW = 3700,1150                                # where the edges that lead into the picture meet, seen from the bookcase
CASE = [(1370.5,704),(2643,704),(2714,724.5),(2714,761),(2708.5,761),(2697.5,787.5),(2696,787.5),(2696,2929),(2625,3037),(2300,3037),(2300,2958),(2578.5,2958),(2578.5,2552),(1393.5,2552),(1393.5,773),(1389,773),(1377,746),(1370.5,746)]
SHELVES = (1208.5,1212.5,1246,1250),(1645.5,1649.5,1680,1684),(2077.5,2082,2115,2118.5),(2513,2518,2550,2553)       # the front of each: its upper line, the board from and to, its lower line
DESK = [(900,2313.5),(1859,2313.5),(1859,2371),(1819.6,2397),(1819.6,2900),(900,2900)]
CHAIR = [(2223,2354),(2230,2344),(2249,2336),(2279,2330),(2361,2258),(2361,2246),(2378,2236),(2419,2241),(2401,2480),(2371,3090),(2171,3090),(2209,2480)]
DOME = [(2063.5,1601),(2063.5,1450),(2069,1420),(2087,1393),(2112,1378),(2140,1373.5),(2168,1378),(2193,1393),(2211,1420),(2216.5,1450),(2216.5,1601),(2225,1604),(2225,1620),(2200,1632),(2140,1638),(2080,1632),(2055,1620),(2055,1604)]
PAPERS = [(900,2060),(985,2086),(1016,2080),(998.7,2097),(1021,2106),(1008,2123),(1012,2140),(1006,2158.7),(1034,2172.5),(1006,2180),(1009,2205),(1006,2239),(1008,2249.4),(1025,2257.6),(1045,2270.7),(1006,2276),(1011.7,2295),(1015.5,2317),(1006,2328.6),(1009,2369.7),(1030.4,2379),(1011.7,2386.5),(1013.6,2410.7),(1018,2446),(980,2470),(900,2470)]
# Books: from, to, top, where the label is, bands above and below; a colour of its own where the picture has another book there.
CREAM,TAN = (118,150,166),(62,92,128)
ROWS = [(1204.5,[
    (1453,1508,905,998,(921,941),(1163,1185)),(1515,1555,910,999,(),(1185,)),(1561,1600,928,1003,(),(1165,1179)),(1606,1655,956,0,(977,994,1008),(1138,1154,1190)),(1662,1681,932,0,(972,984),(1180,)),(1688,1721,942,1014,(),(1163,1180)),(1727,1772,888,974,(),(1142,)),
    (1808,1852,936,1007,(954,970),(1159,1173,1186)),(1858,1896,956,1025,(983,),(1168,1186)),(1902,1945,936,0,(957,985,1002),(1163,1171,1186)),(1952,2000,924,0,(947,990,1013),(1172,1186)),(2008,2034,941,1011,(),()),(2041,2074,910,0,(922,937,953,968,985),(1168,1181)),(2081,2100,920,998,(),()),(2107,2124,906,987,(),()),
    (2131,2182,881,971,(905,919),(1166,1180)),(2189,2218,938,1011,(),()),(2224,2242,918,998,(),()),(2249,2294,897,980,(),()),(2301,2348,920,1001,(941,960),(1152,1168,1191)),(2406,2443,939,1012,(),()),(2451,2491,956,1021,(976,994),(1165,1183)),(2498,2535,930,0,(950,964),(1166,1182),TAN),(2542,2573,946,1012,(),(1176,),(74,46,38))]),
    (1641,[
    (1453,1507,1390,1457,(1420,),(1610,)),(1514,1560,1392,0,(1420,1463,1481),(1604,1617)),(1567,1594,1336,1420,(),()),(1601,1636,1382,0,(1408,1428,1443),(1609,1622)),(1643,1669,1348,0,(1366,),(1620,)),(1676,1721,1354,0,(1387,1406,1423),(1586,1609,1618)),(1729,1776,1370,1428,(),(1606,),CREAM),
    (1785,1834,1346,1429,(1376,),(1588,1611,1630)),(1842,1885,1400,0,(1420,1434),(1604,1618),(104,132,150)),(1894,1926,1352,0,(1377,1390,1412),(1588,1610)),(1932,1972,1325,1412,(1369,),()),(1979,1998,1398,1470,(1427,),()),(2528,2570,1366,1440,(1392,1404),(1606,1622),CREAM)]),
    (2073,[
    (1452,1479,1791,1868,(),()),(1486,1514,1769,0,(1790,),(2045,)),(1520,1565,1790,1868,(1814,),(2037,2056)),(1571.5,1617,1758,1844,(1781,),(2043,)),(1623.5,1665,1814,1885,(),(2032,2048)),(1671.5,1694.5,1752,0,(1776,1788),(2048,)),(1701.5,1750.5,1786,1866,(1805,1824),(2032,2050)),(1757,1776,1823,1892,(),(2039,)),(1782,1821,1812,0,(1836,),(2051,)),
    (1881.5,1902,1789,0,(1812,),(2050,)),(1908,1938.5,1780,1860,(),(2045,)),(1944.5,1989,1799,1873,(1831,1840),(2044,2056)),(1995,2029,1765,0,(1788,1820,1864),(2050,)),(2036,2072,1757,0,(1782,1794),(2044,2056)),(2080,2123.5,1767,1846,(1794,),(2030,2054)),(2130,2187,1814,0,(1845,1868),(2041,2066)),(2194,2212,1794,0,(),()),(2218.5,2249.5,1764,0,(1784,1797),(2040,2052)),
    (2257,2307,1830,1897,(1848,),(2038,2048)),(2314,2357,1826,1894,(1850,1859),(2037,2048)),(2365,2407,1775,0,(1800,1812),(2048,)),(2413.5,2443.5,1791,1868,(),()),(2451,2483,1768,1851,(),(2046,)),(2490,2548,1778,0,(1797,1828,1836),(2035,2045,2058))]),
    (2505,[
    (1453,1471,2257,0,(),()),(1479,1528,2229,0,(2243,2255,2266),(2470,)),(1589,1643,2258,0,(2295,),(2480,)),(1649,1683.5,2199,2286,(),(2480,)),(1689,1745,2241,0,(2262,2305),(2480,)),(1751.5,1783,2196,2281,(),(2480,)),(1789.5,1816.5,2214,2294,(),(2480,)),(1823,1846,2217,2293,(),(2465,2480)),(1852.5,1898,2229,0,(2254,2300),(2434,2480)),(1905,1932,2220,2299,(),(2480,)),(1939.5,1988.5,2197,2284,(2231,2254),(2463,2480)),
    (1996,2016.5,2257,0,(2276,),(2480,)),(2024,2045.5,2218,2297,(),(2480,)),(2050,2080,2242,0,(2262,2274),(2480,)),(2087,2126,2190,0,(2216,2228),(2478,)),(2132.5,2165,2250,2323,(),(2499,)),(2172,2218,2196,0,(2221,2259,2275),(2482,)),(2280,2319,2203,2288,(2220,),(2482,))])]

arc = lambda x,y,a,b,f,g,s=14: [(x+a*np.cos(v),y+b*np.sin(v)) for v in np.radians(np.linspace(f,g,max(5,int(abs(g-f)/s))))]

mix = lambda a,b,v: tuple(np.asarray(a,float)*(1-v)+np.asarray(b,float)*v)
rule = lambda p,w,cap='flat': LineString(p).buffer(w/2,cap_style=cap,join_style='mitre')
bent = lambda p,w: LineString(poly(smooth(np.array(p,float)),10)).buffer(w/2)
soft = lambda p: Polygon(poly(smooth(np.array(p,float),closed=True),10))
back = lambda p,v: (p[0]+(VIEW[0]-p[0])*v,p[1]+(VIEW[1]-p[1])*v)

def curves(g, k=5):
    """An area as curves. One of a few straight edges keeps them as they are; the others are fitted k times as large, so that small shapes keep theirs."""
    out = []
    for q in getattr(g,'geoms',[g]):
        if q.geom_type!='Polygon' or q.area<.4: continue
        q = q.simplify(.01); rings = [np.array(r.coords) for r in (q.exterior,*q.interiors)]
        if sum(map(len,rings))<44: out += [np.stack([p[:-1]+(p[1:]-p[:-1])*v/3 for v in range(4)],1) for p in rings]
        else: out += [c/k for c in ink.drawn(affinity.scale(q,k,k,origin=(0,0)))]
    return out

class Look:
    """Colours read from the picture, k times as large as the room."""
    def __init__(s, a, k): s.a,s.k = a,k
    def at(s, x0, y0, x1, y1): return np.median(s.a[round(y0*s.k):round(y1*s.k)+1,round(x0*s.k):round(x1*s.k)+1].reshape(-1,3),0).astype(float)
    def run(s, b, n, down=False, cut=None):
        """A board: its colour changes along it as in the picture. Each part goes on to the end under the next one, so no seam shows."""
        x0,y0,x1,y1 = b; e = np.linspace(y0,y1,n+1) if down else np.linspace(x0,x1,n+1); r = (e[1]-e[0])*.2; m = (y0+y1)/2 if not down else (x0+x1)/2; q = max(1,((x1-x0) if down else (y1-y0))*.3)
        c = [s.at(m-q,max(y0,v-r),m+q,min(y1,v+r)) if down else s.at(max(x0,v-r),m-q,min(x1,v+r),m+q) for v in e]; c = [np.mean(c[max(0,i-1):i+2],0) for i in range(n+1)]
        part = [box(x0,e[i],x1,y1) if down else box(e[i],y0,x1,y1) for i in range(n)]; return [((x0,e[i],x0,e[i+1],c[i],c[i+1]) if down else (e[i],y0,e[i+1],y0,c[i],c[i+1]),p if cut is None else p.intersection(cut)) for i,p in enumerate(part)]
    def spine(s, x0, x1, y0, y1):
        """The colours of the back of a book, above and below, at its side and in its light: without its bands and labels."""
        w = x1-x0; out = []
        for u0,u1 in ((.12,.26),(.4,.6)):
            q = np.median(s.a[round((y0+16)*s.k):round((y1-16)*s.k),round((x0+u0*w)*s.k):round((x0+u1*w)*s.k)+1],1).astype(float); L = q.sum(1); near = np.abs(L-np.median(L))<36; n = len(q)//2; out += [np.median(p[m] if m.sum()>20 else p,0) for p,m in ((q[:n],near[:n]),(q[n:],near[n:]))]
        return out

def book(see, x0, x1, top, foot, tag_y, above, below, own=None, deep=.031):
    """One that stands: its back towards us, the side of its cover and, from above, its pages."""
    w = x1-x0; m = (x0+x1)/2; bow = lambda y: (y-VIEW[1])*.0045*min(1,w/45); edge = lambda y: [(x0+w*v,y+bow(y)*4*v*(1-v)) for v in np.linspace(0,1,9)]
    a,b,c,d = see.spine(x0,x1,top,min(foot,2306) if x0<1850 else foot) if own is None else (mix(own,(0,0,0),.24),mix(own,(0,0,0),.1),own,mix(own,(255,255,255),.05)); dark = np.mean(b)<105; front = Polygon(edge(top)+edge(foot)[::-1]); q = lambda x,y: back((x,y),deep)
    side = Polygon([(x1,top),q(x1,top),q(x1,foot),(x1,foot)]); out = [((x1,top,x1,foot,mix(a,INK,.42),mix(b,INK,.42)),side)]; lines = [side.exterior.buffer(2.6)]
    if top>1300:
        lid = Polygon([(x0,top),q(x0,top),q(x1,top),(x1,top)]); out.append((mix(a,INK,.3),lid)); lines.append(lid.exterior.buffer(2.4))
        if top>1500: i = min(5.,w*.16); out.append((mix(PALE,INK,.12),Polygon([(x0+i,top-1),q(x0+i,top),q(x1-i,top),(x1-i,top-1)])))
    out += [(INK,unary_union(lines)),((x0,top,x0,foot,a,b),front)]
    if w>17: out.append(((m,top,m,foot,mix(c,a,.3),mix(d,b,.1)),box(m-w*.2,top+min(24,(foot-top)*.1),m+w*.1,foot-14).intersection(front)))
    if not dark: out.append((mix(b,INK,.16),box(x1-w*.17,top,x1,foot).intersection(front)))
    pale = PALE if dark else mix(b,BROWN,.45)
    if above or below: out.append((mix(c,pale,.62) if dark else pale,unary_union([box(x0+w*.11,y-2.6,x1-w*.11,y+2.6) for y in above+below])))
    if tag_y:
        h = 10.5 if w>24 else 9; r = min(w*.34,16); out.append((mix(mix(a,b,.5),LABEL,.38),box(m-r,tag_y-h-2,m+r,tag_y+h+2)))
    out.append((INK,front.buffer(3.2,join_style='mitre').difference(front.buffer(-2.8,join_style='mitre')))); return out

def lying(cover, light, front, ends, lid):
    """One that lies, its back towards us: front as a box, its pages at the right, the lid."""
    x0,y0,x1,y1 = front; h = y1-y0; f = box(*front); e,l = Polygon(ends),Polygon(lid)
    return [(mix(cover,INK,.35),l),(INK,l.exterior.buffer(2.7)),(mix(PALE,INK,.05),e),(INK,e.exterior.buffer(2.7)),((x0,y0,x0,y1,cover,mix(cover,INK,.3)),f),(light,box(x0+3,y0+h*.2,x1-3,y0+h*.42)),(mix(cover,PALE,.6),unary_union([box(x0+22,y0,x0+28,y1),box(x1-28,y0,x1-22,y1)])),(INK,f.buffer(3.2,join_style='mitre').difference(f.buffer(-2.8,join_style='mitre')))]

def bookcase(see):
    out = []; line = lambda *p,w=7.5,cap='flat': (INK,rule(p,w,cap)); top = 830
    for i,(up,b0,b1,low) in enumerate(SHELVES):
        dim = lambda c,v=.0: mix(c,INK,v); at = [see.at(x-14,top+16,x+14,top+30) for x in (1490,1600,2100,2560)]; floor = up-max(0,(up-VIEW[1])*.055)
        out += [((1437,top,1539,top,at[0],dim(at[0],.1)),box(1436,top-12,1539,up)),((1539,top,2100,top,at[1],at[2]),box(1539,top-12,2579,up)),((2100,top,2579,top,at[2],at[3]),box(2100,top-12,2579,up)),(dim(at[2],.45),box(1539,top-2,2579,top+13))]
        if up-floor>4: c = see.at(2235,1618,2245,1632) if i==1 else see.at(1862,2062,1872,2070); out.append((c,Polygon([(1437,up),(1539,floor),(2579,floor),(2579,up)]))); out.append(line((1437,up),(1539,floor),(2579,floor),w=4.5))
        out.append(line((1539,top-2),(1539,floor),w=5)); top = low
    out += [line((1436.5,818),(1539,830),(2578.5,830),w=5.5)]
    for foot,books in ROWS:
        for b in books: out += book(see,*b[:3],foot,*b[3:])
        if foot==1641: out += stack(see)
        if foot==2505: out += pile()
    for up,b0,b1,low in SHELVES: out += see.run((1437,b0-3,2579,b0+8),12)+see.run((1437,b0+7,2579,b1+3),12)+[line((1436.5,up),(2578.5,up)),line((1436.5,low),(2578.5,low))]
    out += see.run((1393,826,1409,2330),8,True)+see.run((1408.4,826,1437,2330),8,True)+see.run((2578.5,826,2604,2960),10,True)+see.run((2603.4,826,2623.5,2960),10,True)+see.run((2300,2960,2624,2971),3)+see.run((2300,2970,2624,3037),3)
    out += see.run((1437,775,2579,790),12)+see.run((1437,789.4,2579,817),12)+see.run((1376,748,2640,773),12,cut=Polygon([(1377,746),(2637,746),(2630,773),(1389,773)]))+see.run((1370.5,704,2643,717),12)+see.run((1370.5,716.4,2643,746),12)
    side = lambda p,q: (see.at(q[0],q[1],q[2],q[3]),Polygon(p)); out += [side([(2643,704),(2714,724.5),(2714,761),(2643,746)],(2655,722,2700,742)),side([(2637,746),(2708.5,761),(2697.5,787.5),(2630,773)],(2650,757,2690,770)),side([(2623.5,2958),(2696,2860),(2696,2929),(2625,3037)],(2640,2958,2660,2980))]
    out += see.run((2623.5,773,2643,2985),10,True)+see.run((2642.4,773,2696,2985),10,True,cut=Polygon([(2623,770),(2697,787.5),(2696,2860),(2623.5,2958)]))
    for x in (1415,2601): out += [((x,778,x,822,(62,132,152),(66,150,184)),box(x-22,773,x+22,826)),((86,186,222),box(x+7,777,x+14,823)),((30,72,96),unary_union([oval(x+dx,y,4.4,4.4) for dx in (-11,11) for y in (788,812)]))]
    f = lambda y,*x: line(*[(v,y) for v in x])
    out += [f(817,1436.5,2578.5),f(826,1393.5,1436.5),f(826,2578.5,2623.5),line((1436.5,773),(1436.5,2330)),line((1393.5,773),(1393.5,2330),w=8),line((2578.5,773),(2578.5,2960)),line((2623.5,773),(2623.5,3037)),f(2958,2300,2623.5),line((2300,3037),(2625,3037),(2696,2929),w=8.5),line((2623.5,2958),(2696,2860)),line((2696,787),(2696,2931),w=8),
        f(773,1389,2630),line((1377,746),(1389,773),(1396,773),w=8),line((2643,746),(2637,746),(2630,773)),line((2630,773),(2697.5,787.5),(2708.5,761),w=8.5),f(746,1370.5,2643),line((2643,746),(2714,761)),line((2643,704),(2643,746)),(INK,rule([(1500,704),(2643,704),(2714,724.5),(2714,761)],8)),(INK,rule([(1376,746),(1370.5,746),(1370.5,704),(1501,704)],8)),(INK,rule([(2714,750),(2714,761),(2700,758)],7.5))]
    return out

def stack(see):
    """The books that lie beside the crystal."""
    pages = box(2247,1597,2481,1634); wide = [(2238,1591),(2262,1582),(2497,1582),(2486,1591)]
    return [(mix((62,82,96),INK,.1),Polygon(wide)),(INK,Polygon(wide).exterior.buffer(2.7)),((62,82,96),Polygon([(2486,1591),(2497,1582),(2497,1626),(2486,1637)])),(INK,rule([(2486,1591),(2497,1582),(2497,1626),(2486,1637)],6)),((2247,1597,2247,1634,(136,164,180),(116,142,158)),pages),((92,116,132),unary_union([rule([(a,y),(b,y+.6)],2.4) for a,b,y in ((2250,2474,1604),(2300,2478,1611.5),(2250,2400,1618),(2350,2478,1625))])),(INK,unary_union([rule([(2238,1637),(2489,1637)],7),rule([(2238,1593.5),(2489,1593.5)],7),rule([(2481.5,1593),(2481.5,1637)],6),rule([(2244,1593),(2244,1637)],6)]))]+\
        lying((50,40,120),(74,66,156),(2257,1545,2462,1582),[(2462,1545),(2496,1537),(2496,1571),(2462,1582)],[(2257,1545),(2283,1536),(2496,1536),(2462,1545)])+lying((92,60,50),(128,90,78),(2281,1499,2449,1537.5),[(2449,1499),(2482,1491),(2482,1526),(2449,1537.5)],[(2281,1499),(2330,1485),(2482,1489),(2449,1499)])

def tome(spine, deep, cover, lid, bands, thick=13):
    """A thick one on the desk, its back towards us and its pages at the right. spine: its box; deep: the way its sides go back; cover: the back, above and below; lid: the upper cover, from left to right; bands: across the back."""
    x0,y0,x1,y1 = spine; d = np.array(deep,float); at = lambda x,y,u=0.: np.array([x,y])+d*u; u = np.linspace(0,1,13); left = np.c_[x0+8*(2*u-1)**2,y0+(y1-y0)*u]; back = Polygon([*left,(x1,y1),(x1,y0)]); h = y1-y0
    top = Polygon([at(x0+8,y0),(x0+8+d[0]*1.07,y0+d[1]),at(x1,y0,1),at(x1,y0)]); high = Polygon([at(x1,y0),at(x1,y0,1),at(x1,y0+thick,1),at(x1,y0+thick)]); low = Polygon([at(x1,y1-thick),at(x1+4,y1-thick,1),at(x1+4,y1,1),at(x1,y1)]); pages = Polygon([at(x1+3,y0+thick),at(x1-4,y0+thick,1),at(x1-4,y1-thick,1),at(x1+3,y1-thick)])
    gap = h-2*thick; row = lambda v,a,b,w: rule([at(x1+3,y0+thick+gap*v,a),at(x1-4,y0+thick+gap*v,b)],w); gold = lambda x,w=6: LineString([(x+5*(2*v-1)**2-2,y0+h*(.16+.68*v)) for v in u]).buffer(w/2,cap_style='flat')
    return [((x0+60,y0,x1+d[0]-40,y0,*lid),top),(mix(lid[1],(176,214,236),.3),unary_union([Polygon([at(x1,y0),at(x1,y0,1),(x1+d[0]-13,y0+d[1]),(x1-13,y0)]),box(x0+10,y0-6,x1-2,y0)]).intersection(top)),(mix(lid[1],WOOD,.35),high),(SHEET,pages),(mix(SHEET,WOOD,.26),Polygon([at(x1+3,y0+thick),at(x1-4,y0+thick,1),at(x1-4,y0+thick+gap*.13,1),at(x1+3,y0+thick+gap*.2)])),(mix(SHEET,WOOD,.42),unary_union([row(.36,0,.7,2.6),row(.5,.24,1,2.6),row(.64,0,.55,2.6),row(.78,.4,1,2.6),row(.88,.05,.6,2.2)])),
        (mix(lid[1],WOOD,.12),low),((x0,y0,x0,y1,*cover),back),(mix(cover[0],lid[1],.55),unary_union([box(x1-9,y0,x1,y1),box(x0+6,y0+3,x1,y0+8)])),(mix(LABEL,cover[0],.25),unary_union([gold(b) for b in bands]))]+[(WOOD,LineString(p).buffer(w/2)) for p,w in (([*left,(x1,y1),at(x1+4,y1,1),at(x1+4,y1-thick,1)],7),([at(x1+4,y1-thick,1),at(x1,y1-thick)],4.5),([at(x1-4,y1-thick,1),at(x1-4,y0+thick,1)],6),([(x1,y1),(x1,y0),(x0+8,y0),(x0+8+d[0]*1.07,y0+d[1]),at(x1,y0,1),at(x1,y0+thick,1)],7),([at(x1,y0+thick,1),at(x1,y0+thick)],4.5),([at(x1,y0),at(x1,y0,1)],4.5))]

def heap():
    """The three books on the desk, from the lowest up."""
    return tome((399,2607,818,2671),(150,-87),((44,40,102),(34,30,76)),((56,50,120),(66,60,140)),(428,757,779))+tome((420,2541,838,2602),(150,-83),((88,62,54),(72,54,46)),((112,84,68),(130,98,80)),(465,775,795))+tome((380,2470,799,2538),(147,-73),((40,62,84),(50,74,92)),((52,92,122),(66,126,170)),(412,441,460,722,741,760))

def pile():
    """The two that lie on the lowest shelf, behind the chair."""
    out = []; cover = (48,62,86)
    for y0,y1,far in ((2446,2494,0),(2369,2423,54)):
        up,low = y0-6,y1+8; out += [(mix(cover,(70,90,120),.35) if far else cover,Polygon([(2380,up),(2551,up),(2579,up-22),(2579,up-22-far),(2380,up-22-far)])),(mix(cover,INK,.25),Polygon([(2551,up),(2579,up-22),(2579,low-22),(2551,low)])),((2380,y0,2380,y1,(150,172,184),(126,148,162)),box(2380,y0,2545,y1)),((104,124,138),unary_union([rule([(a,y0+(y1-y0)*v),(b,y0+(y1-y0)*v+.5)],2.6) for a,b,v in ((2380,2540,.2),(2440,2545,.4),(2380,2500,.6),(2420,2545,.8))])),(cover,unary_union([box(2380,up,2551,y0),box(2380,y1,2551,low),box(2545,up,2551,low)])),
            (INK,unary_union([rule(p,w) for p,w in (([(2380,up),(2551,up),(2579,up-22)],7),([(2380,low),(2551,low),(2579,low-22)],7),([(2551,up),(2551,low)],6),([(2380,y0),(2545,y0),(2545,y1),(2380,y1)],4))]+([rule([(2380,up-22-far),(2579,up-22-far)],7)] if far else [])))]
    return out

def turned(x, rows, looks, flat=(.26,.26)):
    """A piece from the lathe, seen a little from above: rows of (height, half its width); looks: strips of light and shade from the left (-1) to the right (1); flat: how round its upper and lower end look. -> all of it, the strips, and its lower edge."""
    y = np.array([r[0] for r in rows],float); w = np.array([r[1] for r in rows],float); q = np.array(poly(smooth(np.stack([w,y],1)),12)) if len(rows)>2 else np.stack([w,y],1); yy = np.linspace(y[0],y[-1],16) if len(rows)>2 else y; ww = np.interp(yy,q[:,1],q[:,0]); ff = np.interp(yy,(y[0],y[-1]),flat); dip = lambda u,i: yy[i]+ww[i]*ff[i]*np.sqrt(np.maximum(0,1-u**2))
    def strip(a, b):
        u = np.sin(np.linspace(np.arcsin(a),np.arcsin(b),max(4,int((np.arcsin(b)-np.arcsin(a))*14)))); n = range(len(yy)); return Polygon([(x+a*ww[i],dip(a,i)) for i in n]+list(zip(x+u*ww[-1],dip(u,-1)))+[(x+b*ww[i],dip(b,i)) for i in n[::-1]]+list(zip(x+u*ww[0],dip(u,0)))[::-1]).buffer(0)
    u = np.sin(np.linspace(-np.pi/2,np.pi/2,30)); whole = strip(-1,1).union(oval(x,y[0],w[0],w[0]*flat[0])); return whole,[(looks[0][2],whole)]+[(c,strip(a,b)) for a,b,c in looks[1:]],LineString(np.stack([x+u*ww[-1],dip(u,-1)],1))

def tube(p, w, pen, looks, shade, cap='flat'):
    """A bent rod: looks are strips (how far from the middle, how wide, colour), as parts of its width."""
    c = LineString(poly(smooth(np.array(p,float)),12)); full = c.buffer(w/2,cap_style=cap); out = [(shade,c.buffer(w/2+pen,cap_style=cap))]
    return out+[(col,full if h>=1 else (c if not o else c.offset_curve(-o*w)).buffer(h*w/2,cap_style='flat').intersection(full)) for o,h,col in looks]

GOLD = [(-1,1,(66,142,176)),(-.8,-.28,(42,104,136)),(-.28,.12,(58,132,166)),(.12,.4,(132,226,248)),(.4,.8,(72,158,194)),(.8,1,(98,186,218))]
SHADE = [(996,1916),(998,1890.5),(1003,1862),(1012.4,1839),(1023.8,1819.5),(1040.8,1801),(1057.9,1789.6),(1080.6,1782),(1129,1774),(1200,1764.6),(1271,1756),(1305,1753.2),(1328,1754),(1350.6,1760.4),(1370.5,1771),(1390.4,1789),(1407.5,1813.8),(1421.7,1842),(1434.5,1868.5),(1440,1884.5),(1437,1893.6),(1427,1898.6),(1384.7,1906.2),(1299.5,1921),(1214,1937),(1171.6,1943.2),(1149,1944.5),(1114.7,1941.7),(1058,1933),(1015,1923)]
CAP = [(1036,1803),(1050,1802.5),(1068,1807),(1090,1820),(1112,1845),(1129,1873.5),(1142,1905),(1150,1938)]          # the edge of the end of the shade
LAMP = 1101.4

def lamp(see):
    """-> all but the glow of the shade, which stays as it is in the picture; the whole; its shade; and the lights on the shade, which are drawn anew."""
    shade = Polygon(np.vstack([poly(smooth(np.array(SHADE,float)),8),SHADE[:1]])).buffer(0); edge = np.array(poly(smooth(np.array(CAP,float)),10)); inner = shade.buffer(-2); out = []; whole = []
    end = inner.intersection(Polygon([(950,1700),(1036,1700),*edge,(1150,1980),(950,1980)])); curve = lambda *p: np.array(poly(smooth(np.array(p,float)),10)); leaf = lambda a,b: Polygon(np.vstack([curve(*a),curve(*b)[::-1]])).buffer(0)
    lights = [leaf(((1099,1811),(1121,1838),(1136,1869),(1145,1897)),((1108,1806),(1131,1830),(1147,1864),(1151,1896))),rule([(1160,1828),(1193,1816)],8.5).buffer(1.5),soft([(1327,1791),(1346,1788),(1361,1795),(1371,1813),(1357,1815),(1339,1806)]),leaf(((1322,1759),(1350,1766),(1374,1783),(1398,1813),(1418,1848),(1433,1884)),((1326,1765),(1352,1776),(1377,1801),(1400,1836),(1414,1866),(1421,1886)))]
    rim = leaf(((1150,1939),(1214,1932),(1299.5,1916),(1384.7,1901),(1434,1891)),((1152,1929),(1214,1921),(1299.5,1904),(1384.7,1889),(1424,1884))).intersection(inner)
    glow = [((1020,1800,1090,1930,(66,142,62),(46,106,44)),end),((1005,1925,1150,1940,(84,140,74),(96,166,92)),leaf(((998,1914),(1058,1929),(1112,1938),(1150,1940)),((999,1906),(1058,1920),(1112,1929),(1149,1931))).intersection(inner)),((1150,1935,1240,1920,(92,190,118),(142,240,206)),rim),*[(c,g.intersection(inner).buffer(-2).buffer(2)) for c,g in zip(((168,222,176),(132,204,148),(154,214,164),(138,204,140)),lights)]]
    ring = np.array(SHADE,float); n = 20; dark = lambda p,c: (c,LineString(poly(smooth(p),8)).buffer(3.8)); hull = [dark(np.vstack([ring[n-1:],ring[:1]]),(990,1920,1230,1920,(26,58,18),(14,112,74))),dark(ring[:n+1],(1000,1850,1440,1850,(26,58,18),(22,82,40)))]
    rod = [(0,1,(62,142,178)),(-.27,.44,(44,102,132)),(.2,.26,(140,232,250))]; stem = tube([(1062,1932),(1045,1965),(1038.8,1998.5),(1041.5,2021),(1051,2048.5),(1068.7,2085),(1096,2140)],18,5.4,rod,BRASS)
    pieces = [([(2332,98),(2339,99.5)],[(-1,1,(44,104,134)),(.12,.4,(92,184,212))]),([(2291,35.5),(2304,54),(2317,77),(2332,98)],GOLD),([(2272,27.5),(2281,29.5),(2291,35.5)],GOLD),([(2224,48),(2240,42),(2258,33),(2272,27.5)],GOLD),([(2184,29),(2196,29.5),(2206,34),(2216,42),(2224,48)],GOLD),([(2160,17),(2172,25),(2184,29)],GOLD)]
    solids = [turned(LAMP,[(2346,133),(2358,136),(2381,137)],GOLD)]+[turned(LAMP,rows,looks) for rows,looks in pieces]; neck = turned(LAMP,[(2137,15.5),(2150,16.5),(2160,15)],GOLD); face = oval(LAMP,2346,132,34); out = []; seam = lambda l: (BRASS,l.buffer(2.7))
    for i,(g,s,l) in enumerate(solids): out += s+([((1000,2346,1236,2346,(60,136,170),(110,206,234)),face),seam(LineString(arc(LAMP,2346,132,34,180,0,3)))] if i==0 else [seam(l)])
    whole = [g for g,_,_ in solids]; body = unary_union(whole); out += [(BRASS,body.exterior.buffer(3.2))]+stem+[(BRASS,neck[0].buffer(5.4))]+neck[1]+[seam(neck[2])]; whole += [stem[0][1],neck[0].buffer(5.4),body.buffer(3.2)]
    behind = tube([(956,1871),(972,1861),(1006,1853)],9,5.4,[(0,1,(62,130,164)),(.2,.3,(120,196,220))],BRASS); arm = tube([(955,1872),(1000,1877),(1046,1881)],13,5.6,[(0,1,(62,130,164)),(-.3,.4,(44,98,128)),(.22,.24,(128,208,232))],BRASS,'round'); round_ = lambda x,y,a,b,c: (c,oval(x,y,a,b))
    knob = [round_(1052.5,1879.7,21.5,25.5,BRASS),round_(1052.5,1879.7,16,20,(86,170,204)),round_(1049,1880,12,15.5,(44,98,128)),round_(1045.5,1880,14.5,15,BRASS),round_(1044,1880,9.6,10,(84,166,198)),round_(1042.5,1877.6,5,4.6,(138,218,240))]
    rear = behind; fore = arm+knob; whole += [behind[0][1],*[g for _,g in fore]]; whole = unary_union(whole)
    return out+rear,glow+hull+fore,whole.union(shade.buffer(3.8)),shade,lights+[rim,end.buffer(1)]

SHEETS = [[(1230,2404),(1545,2425),(1452,2515.5),(1096,2496)],[(1218,2401),(1540.5,2414),(1449.5,2512.5),(1094,2495)],[(1221.5,2399),(1522.5,2412.5),(1444.5,2503.5),(1115.5,2487)]]
PEN = (1211,2464.5),(1434,2447)                 # its point and its end

def paper():
    """Three sheets and the pen on them: a metal point, a ring, a barrel, a clip and a button."""
    out = []; dark = 26,42,72
    for q,c in zip(SHEETS,((192,216,232),(204,228,240),(222,240,250))): g = Polygon(q); out += [(c,g),(dark,g.buffer(2.3,join_style='mitre').difference(g.buffer(-2.3,join_style='mitre')))]
    a,b = np.array(PEN,float); d = (b-a)/np.hypot(*(b-a)); n = np.array([-d[1],d[0]]); at = lambda *p: Polygon([a+u*d+v*n for u,v in p]); bar = lambda u0,u1,v0,v1=None: at((u0,-v0),(u1,-v0 if v1 is None else -v1),(u1,v0 if v1 is None else v1),(u0,v0)); rib = lambda u0,u1,v0,v1: at((u0,v0),(u1,v0),(u1,v1),(u0,v1)); long = np.hypot(*(b-a)); blue = 122,66,40; steel = 176,168,160
    nib,cone,ring,body,band,cap,knob,clip = bar(0,9,1.5,2.6),bar(8,40,2.8,7.6),bar(40,46,8.2),bar(46,166,8.6),bar(166,171,8.9),bar(171,long-16,8.6),rib(long-16,long,-4.6,4.6),unary_union([rib(128,long-22,-14,-9),rib(long-30,long-22,-14,-2)]).union(oval(*(a+130*d-11*n),4,3.8)); all_ = unary_union([nib,cone,ring,body,band,cap,knob,clip]); ink_ = 30,22,20
    return out+[((196,214,226),affinity.translate(unary_union([cone,ring,body,band,cap]).convex_hull,4,10)),(ink_,all_.buffer(2.6,join_style='mitre',mitre_limit=2)),((92,88,84),nib),(steel,cone),((232,228,222),rib(12,40,-3.4,-.6)),((112,106,100),at((12,2),(40,3.4),(40,7.6),(8,2.8))),((214,208,200),ring),(blue,body.union(cap)),((186,132,96),rib(46,long-16,-5.4,-2.4)),((84,42,26),rib(46,long-16,3.4,8.6)),((214,208,200),band),(steel,knob),((232,228,222),rib(long-15,long-1,-3,-.6)),
        (ink_,unary_union([rib(u-.9,u+.9,-8.6,8.6) for u in (40,46,166,171,long-16)]+[bar(8,9.6,2.8)])),(ink_,clip.buffer(1.7)),((206,200,192),clip),((240,238,234),rib(134,long-26,-13,-11.4))]

def mug():
    x = 553.5; looks = [(-1,1,(176,190,202)),(-.86,-.22,(130,138,152)),(-.22,.46,(168,188,204)),(.46,.7,(214,230,238)),(.7,1,(184,204,216))]; dark = 14,16,34
    body,s,_ = turned(x,[(2567,67),(2702,66)],looks,(.27,.34)); handle = tube([(490,2597),(471,2595.5),(455,2606),(447.5,2629),(453,2650),(467,2667),(490,2683)],11,5.8,[(0,1,(158,170,184)),(-.24,.4,(196,208,218))],dark); mouth = oval(x,2567,66.5,18); hole = oval(x,2568.5,54,11.5); s = s+[((x,2560,x,2590,(214,228,236),(196,212,222)),mouth),((x,2557,x,2580,(96,104,120),(124,132,148)),hole),(dark,hole.exterior.buffer(2.2)),(dark,body.exterior.buffer(3.5))]; return handle+s,unary_union([body.buffer(3.5),handle[0][1]])

WOOD = 8,12,26
RULED = [([(28.5,2781),(1172.5,2780)],6.5,6),([(28.5,2849),(1172.5,2848)],9,5),([(28.5,2777.8),(28.5,2853.5)],8.5,6),([(1172.5,2776.8),(1172.5,2852.5)],7.5,7),([(1172.5,2780),(1859,2313.5)],7,6),([(1172.5,2848),(1859,2371)],8,8),([(1859,2310),(1859,2375)],7.5,5),([(1190,2313.5),(1859,2313.5)],7.5,5)]
SHEET = 176,208,228
PANEL = [([(1120,2208),(1270.5,2132),(1270.5,2311)],4.6,5),([(1120,2232),(1254.5,2162.5),(1254.5,2311)],4.2,5),([(1120,2250.5),(1241.5,2191),(1241.5,2311)],4.6,5)]         # the wall behind the lamp
FOOT = [([(6842,3452.5),(7668,3452.5),(7684.5,3476),(7684.5,3581),(7538,3581),(7536,3578),(7510,3547),(7492,3538.5),(7024,3538.5),(7006,3550),(6979,3580),(6979,3585),(6833,3585),(6833,3476),(6842,3452.5)],8.5,6),([(6833,3476.5),(7684.5,3476.5)],4.5,6),([(6470,3197),(6733,3453),(6748,3504),(6831,3582)],9.5,6),([(2696,2926),(2874,2925)],7,5)]
RAILS = [([(962,2081.4),(1313,1944.7),(1392,1944.7)],6,6),([(1019,2085.6),(1319,1964),(1392,1964)],5.4,6),([(1014,2156.7),(1319,2024),(1392,2024)],8,6),([(935,2085),(985,2083),(1012,2081.5),(997,2096.5),(955,2119)],5,4),([(997,2096.5),(1018,2104),(1008.5,2122),(1011.5,2140),(1006.5,2158),(1029,2170.5)],4.6,3)]          # the wainscot behind the lamp
PULLS = [[(6528.5,1970),(6528.5,1997),(6509,2010),(6509,2104),(6528,2128),(6528,2151)],[(6562,1986),(6562,2014),(6544,2028),(6544,2120),(6558,2142),(6558,2165)]]                    # the two handles of the wardrobe
DOORS = [([(6522.8,976),(6523.4,1976)],6.8,(13,30,66)),([(6523.6,2150),(6524,2900)],6.6,(12,24,54)),([(6546.4,900),(6546.3,2021)],7.2,(13,30,66)),([(6546.3,2140),(6546.3,2900)],7,(12,24,54)),([(6572,979),(6570.8,1900),(6570.5,2900)],6.2,(12,26,56)),
         ([(6347,1899.8),(6523,1985.8)],4.7,(10,35,82)),([(6334,1908.8),(6409,1945.5),(6512,1997)],4.7,(13,40,88)),([(6334,2021),(6508,2116.4)],5.2,(8,21,56))]          # the lines of its doors which end at the handles
PLANKS = [([(5866,4366.5),(6221,4366.5)],5,7),([(6117,4380),(6223,4592)],2.8,6)]                                                    # on the floor, in its own brown
ARCH = [(6979,3588.5),(6979,3580),(7006,3550),(7024,3538.5),(7492,3538.5),(7510,3547),(7536,3578),(7538,3588.5)]; BOARD = [(7000,3561),(7396,3561),(7424,3540)]                      # what is seen under the wardrobe
MOULDING = [([(1056,-6),(1330,65),(6832,65),(7100,-6)],8),([(959,-6),(1323.5,87.3),(6835.5,87),(7197,-6)],5),([(775,-6),(1315.5,126.5),(6842,126.5),(7376,-6)],6),([(664,-6),(1316,147.2),(6842.5,147),(7486,-6)],8),([(1330,65),(1323.5,87.5),(1318,106),(1315.5,126.5),(1316,147)],5.5),([(6832,65),(6835.5,87),(6839,106),(6842,126.5),(6842.5,147)],5.5)]    # under the ceiling

UP = (4113,4137.5),(4471.5,4512),(4842.5,4906),(5241,5285),(5611,5640.5); BETWEEN = [(a[1],b[0]) for a,b in zip(UP,UP[1:])]
BARS = [(4195,268,5570,452,0),(4085,1603.5,5680,1660,0),(4031,1660,5744.5,1714,0),(4036,1714,5735,1752,0)]+[(a,803.5,b,849,0) for a,b in [*BETWEEN,(5640.5,5700)]]+[(a,y0,b,y1,0) for y0,y1 in ((1202.5,1245),(1581,1604)) for a,b in BETWEEN]+[(a,433.5,b,1603.5,1) for a,b in UP]    # the straight parts of the window: box, 1 for an upright one
UPRIGHT = [(-1,4117,7,1),(4120,4130),(-1,4133,7,1)],[(4475,4502),(4501.5,4505),(-1,4475.3,7,1),(-1,4507.8,6.2,1)],[(4847,4856.5),(4860,4900),(-1,4847,6.6,1),(-1,4859.5,7,1),(-1,4901.2,7.2,1)],[(5245,5254),(5253.7,5281),(-1,5245,6.4,1),(-1,5281.4,6,1)],[(5615,5634),(-1,5614.6,6.8,1),(-1,5634.8,7.4,1)]    # what each upright bar is made of: a strip from and to, or -1, the middle of a line, its width
LEVEL = [(807,838),(836.3,843),(-1,807,6.8,1),(-1,843,6,1)],[(1206,1213),(1212.8,1239),(-1,1206,6,1),(-1,1239.2,6.2,1)],[(1585,1599),(-1,1585.2,6,1)]
TOP = [(273,286),(286,293),(293,306),(306,335.7),(335.7,346),(346,354),(354,381),(381,428),(428,446),(-1,273.3,7.6,0),(-1,306,8,0),(-1,354.6,5.6,1),(-1,381.2,9,0),(-1,446,7,1)]
SILL = [(1599,1638),(1638,1664),(-1,1638.5,8,1)],[(1664,1709)]; FRAME = (22,40,62),(48,76,112)
CURTAINS = [(4231,240),(4231,268),(4228,300),(4223,385),(4218,450),(4214,500),(4201,624),(4183,731),(4165,820),(4137,911),(4107,990),(4080,1044),(4055,1090),(4045,1160),(4068,1304),(4090,1438),(4100,1560),(4106,1610),(4106,1635),(4099,1649),(4089,1656),(4075,1662),(4060,1664.5),(4045,1664),(4035,1661),(4025,1662),(4018,1666),(4010,1674),(3995,1684),(3950,1692),(3800,1700),(3800,240)],[(5531,240),(5533,270),(5539,290),(5535,310),(5537,360),(5541,410),(5545,470),(5552,543),(5570,677),(5592,803),(5619,892),(5651,973),(5686,1035),(5710,1083),(5722,1156),(5709,1214),(5691,1322),(5677,1438),(5667,1527),(5657,1590),(5656,1640),(5662,1650),(5680,1660),(5695,1664.5),(5740,1664.5),(5750,1668),(5760,1676),(5780,1686),(5800,1688),(5950,1690),(5950,240)]

def even(im, k, long=420):
    """Each bar of the window with one even section: along it every row of pixels takes its running median. It goes on in the same way behind the curtains."""
    out = im.copy(); cloth = unary_union([Polygon(c).buffer(2) for c in CURTAINS]); n = round(12*k)
    for x0,y0,x1,y1,up in BARS:
        s = np.s_[round(y0*k):round(y1*k),round(x0*k):round(x1*k)]; p = im[s].astype(np.float32); veil = painted(affinity.translate(cloth.intersection(box(x0-9,y0-9,x1+9,y1+9)),-x0,-y0),p.shape[:2],k) if cloth.intersects(box(x0,y0,x1,y1)) else np.zeros(p.shape[:2],bool)
        if up: p,veil = p.transpose(1,0,2),veil.T
        w = p.shape[1]//n; at = np.array([i for i in range(w) if not veil[:,i*n:(i+1)*n].any()])
        if len(at)<3: continue
        rows = np.stack([np.median(p[:,i*n:(i+1)*n],1) for i in at],1); size = min(round(long*k/n),len(at))|1; rows = ndimage.gaussian_filter1d(np.stack([ndimage.median_filter(rows[...,c],size=(1,size),mode='nearest') for c in range(3)],-1),1.5,axis=1,mode='nearest')
        i = np.interp((np.arange(p.shape[1])+.5)/n-.5,at,np.arange(len(at))); a = i.astype(int); b = np.minimum(a+1,len(at)-1); u = (i-a)[None,:,None]; new = rows[:,a]*(1-u)+rows[:,b]*u
        out[s] = (new.transpose(1,0,2) if up else new).round().clip(0,255).astype(np.uint8)
    return out

def window(see):
    """The frame of the window, its sill and its two handles: -> all of it, the lines alone, and the area it takes, without what the curtains hide."""
    cloth = unary_union([Polygon(c).buffer(-4.5) for c in CURTAINS]); out,lines = [],[]
    def bar(parts, a, b, up=False):
        for p in parts:
            if p[0]>=0: g = (p[0],a,p[1],b) if up else (a,p[0],b,p[1]); out.extend(see.run(g,max(2,round((b-a)/110)),up))
            else: q = LineString([(p[1],a),(p[1],b)] if up else [(a,p[1]),(b,p[1])]).buffer(p[2]/2,cap_style='flat'); out.append((FRAME[p[3]],q)); lines.append(q)
    def line(p, w): q = rule(p,w,'square'); out.append((FRAME[1],q)); lines.append(q)
    bar(TOP,4195,5570); ends = [(4133,4475.3),(4507.8,4847),(4901.2,5245),(5281.4,5614.6)]
    for parts in LEVEL:
        for a,b in ends: bar(parts,a,b)
    bar(SILL[0],4080,5690); bar(SILL[1],4026.5,5749.5)
    for parts in UPRIGHT: bar(parts,429,1599,True)
    line([(4195,428.5),(5570,428.5)],6.4); line([(4117,1599),(5634.8,1599)],6.6); line([(4026.5,1664.5),(5749.5,1664.5),(5749.5,1709),(4026.5,1709),(4026.5,1664.5)],7.4)
    for x in (4871.5,4888.5):
        g = LineString([(x,1034.5),(x,1108.5)]).buffer(7); out += [(FRAME[1],g),((92,150,184),LineString([(x,1034.5),(x,1108.5)]).buffer(3)),((112,176,212),LineString([(x+1.3,1036),(x+1.3,1107)]).buffer(1.5))]; lines.append(g)
    whole = unary_union([box(4195,269.5,5570,449.5),box(4113.5,429,5638.5,1602),box(4080,1599,5690,1664),box(4022.8,1660.8,5753.2,1712.7)]); glass = unary_union([box(a+3,y0,b-3,y1) for a,b in ends for y0,y1 in ((449.5,803.6),(846,1203),(1242.3,1582.2))]); area = whole.difference(glass).difference(cloth)
    return [(c,g.difference(cloth)) for c,g in out],unary_union(lines).difference(cloth),area


parts_ = lambda g: list(getattr(g,'geoms',[g]))

def tint(p):
    """The colour of a ruled line: most of them are as dark as the furniture's outlines."""
    return next((c for c,rows in (((26,48,78),PANEL+PLANKS),((50,92,122),RAILS[:2]),((38,66,92),RAILS[2:3]),((46,80,108),RAILS[3:])) if any(p is q[0] for q in rows)),WOOD)

def pulls():
    """The handles of the wardrobe: brass rods with a light on the left. -> the shapes, and all they take."""
    out,held = [(c,rule(p,w)) for p,w,c in DOORS],[]
    for p in PULLS:
        q = np.array(p,float)
        for _ in range(4): q = np.vstack([q[:1],*[v for a,b in zip(q,q[1:]) for v in ([.75*a+.25*b],[.25*a+.75*b])],q[-1:]])
        c = LineString(q); rod = c.buffer(4.9); held.append(c.buffer(9.6)); out += [((16,34,62),held[-1]),((110,170,200),rod),((58,104,134),rod.difference(affinity.translate(c.buffer(5.2),-3.2,0))),((160,226,248),affinity.translate(c,-1.5,0).buffer(1.5).intersection(rod.buffer(-.8)))]
    return out,unary_union(held)

def draw(a, k):
    """As room.draw, with the furniture: -> the picture as the tracing should see it, what it has to know about it, the shapes that lie under the traced lines, those on top, the area they hide, and what stands in front of them."""
    new,known,extra = room.draw(a,k); see = Look(a,k); pane,bars,frame = window(Look(even(a,k),k)); cloths = unary_union([Polygon(c) for c in CURTAINS]); case,desk,chair,dome,papers = map(Polygon,(CASE,DESK,CHAIR,DOME,PAPERS)); front = unary_union([desk,chair,dome])
    def fill(hole, keep=None):
        x0,y0,x1,y1 = [int(v) for v in np.array(hole.bounds)+(-14,-14,14,14)]; x0,y0 = max(0,x0),max(0,y0); s = np.s_[round(y0*k):round(y1*k),round(x0*k):round(x1*k)]; at = lambda g: painted(affinity.translate(g,-x0,-y0),new[s].shape[:2],k); m = at(hole)
        if keep is not None: m &= ~at(keep)
        new[s] = t.nearest(new[s],m)
    low,high,whole,shade,lights = lamp(see); cup,mug_ = mug(); sheets = paper(); tomes = heap(); brass,held = pulls(); lie = unary_union([g.buffer(.2) for _,g in tomes]); things = unary_union([whole,lie,mug_,papers,chair,dome]).buffer(3); flat = unary_union([Polygon(q).buffer(2.3,join_style='mitre') for q in SHEETS]); rows = RULED+FOOT+PANEL+PLANKS+RAILS+[(p,w,4) for p,w in MOULDING]; within = box(0,0,a.shape[1]/k,a.shape[0]/k); arch = Polygon(ARCH)
    ring = case.exterior.buffer(9,join_style='mitre'); fill(ring.union(box(2610,700,2727,2935)),front.buffer(8)); fill(unary_union([whole.difference(shade),flat]).buffer(6),papers.buffer(5).union(shade.buffer(-6))); fill(mug_.buffer(6)); fill(shade.exterior.buffer(9))
    for g in lights: fill(g.buffer(4))
    fill(frame.buffer(4),cloths.buffer(3)); fill(lie.buffer(6))
    for p,w,r in rows: fill(rule(p,w+2*r))
    fill(unary_union([held.buffer(5),Point(6536,2005).buffer(9)]).union(unary_union([rule(p,w+4) for p,w,_ in DOORS]).intersection(box(6480,1940,6585,2200))))
    p,q = np.array([(1172.5,2780),(1859,2313.5)]); d = (q-p)/np.hypot(*(q-p)); m = np.array([d[1],-d[0]]); m = m*(-1 if m[1]>0 else 1); up = p+m*14; low_ = up+d*((2766.3-up[1])/d[1]); top_ = up+d*((2313.5-up[1])/d[1]); n = 12; at = lambda u: see.at(*(low_*(1-u)+top_*u-m*6-2),*(low_*(1-u)+top_*u-m*6+2)); c = [at(u) for u in np.linspace(.02,.98,n+1)]; c = [np.mean(c[max(0,i-1):i+2],0) for i in range(n+1)]
    edge = Polygon([low_,p,q,top_]); strip = see.run((36,2766.3,1172.5,2780),14,cut=Polygon([(57,2766.3),low_,p,(36,2780),(36,2776.5)]))+[((*(p+(q-p)*i/n),*(p+(q-p)*(i+1)/n),c[i],c[i+1]),edge.intersection(Polygon([z+m*30,z-m*5,q+d*40-m*5,q+d*40+m*30]))) for i in range(n) for z in [p+(q-p)*i/n-d*(40 if i==0 else 0)]]
    fill(box(60,2763,1172,2778).union(edge.buffer(3))); fill(arch.buffer(3))
    strip += [(see.at(1014,2070,1022,2076),Polygon([(958,2083.5),(1052,2046.7),(1064,2060),(1024,2080),(1012,2081)])),(see.at(955,2089,970,2093),Polygon([(980,2083),(1012,2081.5),(997,2097),(980,2100)])),(see.at(690,2678,740,2682),Polygon([(402,2670),(824,2670),(780,2684),(620,2690),(402,2692)])),((24,34,50),arch),(mix((24,34,50),(40,56,84),.45),Polygon([(7000,3561),(7396,3561),(7422,3538.5),(7024,3538.5)]))]
    books = case.difference(front).difference(shade); under = [(c,g.intersection(books)) for c,g in bookcase(see)]; ruled = [(tint(p),rule(p,w,'square' if len(p)>2 else 'flat').intersection(within)) for p,w,_ in rows+[(BOARD,6.5,0),([(7126,3561),(7153,3588)],5,0),([(7396,3561),(7425,3588)],5,0)]]
    low = [(c,g.difference(papers)) for c,g in low]; below = pane+under+strip+ruled+sheets+low+high+tomes+cup+brass; below = [(c,curves(g)) for c,g in below if not g.is_empty]; below = [(c,g) for c,g in below if g]
    cover = [(c,ink.drawn(g)) for c,g in [(INK,case.exterior.buffer(4).difference(front).difference(things)),(BRASS,whole.difference(papers).difference(shade.buffer(-4))),(INK,flat),(WOOD,arch),(INK,mug_),(FRAME[1],bars),(WOOD,lie.exterior.buffer(4)),((16,34,62),held)]+[(c,g.difference(things)) for c,g in ruled] if not g.is_empty]; cover = [(c,g) for c,g in cover if g]; solid = unary_union([frame,books,lie,held,whole.difference(papers.buffer(1)).difference(shade.buffer(-3)),flat,mug_])
    drop = [books.buffer(1).difference(front.buffer(7)).difference(shade.buffer(3)),unary_union([whole.buffer(-3),flat.buffer(-3)]).difference(papers.buffer(7)),shade.buffer(1),mug_.buffer(-3),lie.buffer(2),held.buffer(2),arch,frame.buffer(3).difference(cloths.buffer(5)),*[rule(p,w+2*r-3).difference(chair.buffer(4)) for p,w,r in rows]]; known = dict(known,apart=known['apart']+[k*np.array(q.exterior.coords) for g in drop for q in getattr(g,'geoms',[g])],over=known['over']+cover,edges=known['edges']+[(k*np.array(p,float),k*np.array(q,float)) for l in [*[list(g.coords) for g in parts_(case.exterior.difference(front.union(things).buffer(1)))],*[list(g.coords) for p,_,_ in rows for g in parts_(LineString(p).difference(things)) if g.length>30],*[list(g.simplify(2).exterior.coords) for g in (whole,flat,mug_,lie)]] for p,q in zip(l,l[1:])],fine=[*known['fine'],((2050,1360,2226,1612),5.)])
    return new,known,below,extra,solid,unary_union([papers,chair,dome,cloths]).buffer(5)

def seen(shapes, solid):
    """Without the traced shapes that lie wholly under what is drawn by hand."""
    x0,y0,x1,y1 = solid.bounds; p = prep(solid.buffer(-1)); hide = lambda cs: all((lambda lo,hi: lo[0]>x0 and lo[1]>y0 and hi[0]<x1 and hi[1]<y1)(c.min((0,1)),c.max((0,1))) for c in cs) and all(p.contains(Polygon(c.reshape(-1,2)).buffer(0)) for c in cs); return [s for s in shapes if not hide(s[1])]

def split(line, front):
    """The traced strokes behind what is drawn by hand, and those of the things in front of it."""
    p = prep(front); own = [np.mean([p.contains(Point(q)) for c in cs for q in c.reshape(-1,2)[::4]])>.6 for _,cs in line]; return [s for s,o in zip(line,own) if not o],[s for s,o in zip(line,own) if o]
