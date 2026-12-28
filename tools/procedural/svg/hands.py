"""Sera's thumbs and the gaps between her fingers, built by hand from plain shapes over the traced drawing. Coordinates: pixels in her box (lines.py).
line: the middle of the thumb's outline from one side of the hand round the tip to the other; nail: the middle of its base; gaps: what shows of the other fingers; plain: skin over what was untidy there; lines: outlines drawn again, with their width; fingers: the lines between her fingers where they come out again behind the thumb; hole: the empty space between her forefinger and the others, under the edges of the two around it (fore, middle); mend: painted over with what lies so far below; shade: a shadow with an edge of its own on the plain colour of the fingers (inside)."""
import cv2, numpy as np

LEFT = dict(plain=(), lines=(), skin=(225,4040), nail=(229.5,4079), turn=2, line=((192.3,3990),(193.8,4010),(195,4030),(195.7,4049),(196.1,4066),(197.5,4079),(202,4092),(208.3,4105),(214.3,4115.3),(222,4120.5),(231,4120.5),(238.3,4115.3),(243.4,4104),(247.5,4089),(251.5,4070),(254.5,4049),(255.7,4030),(256,4010),(256.7,3990)),
    gaps=(((184,3957.5),(187.3,3975),(189,3995),(190.5,4015),(191.5,4038),(181,4024.5),(171.7,4014),(172.5,4000),(175.5,3972),(179,3965)), ((169.5,4018.5),(181,4032),(191.5,4046.5),(193.3,4084.5),(176.5,4072),(174,4058),(170,4038),(165.5,4021.5)),
        ((257.5,4041),(270,4042.5),(257.5,4127.5),(243,4132),(226,4134),(204,4133),(198,4092),(250,4085))), fore=((172,4114.5),(185,4123.5),(199,4132.5),(213,4140.5),(227,4146.3),(241,4149),(254.5,4149.5)), middle=((198,4131),(212,4133.5),(226,4134),(243,4132),(258,4127.5)),
    hole=((204,4134.5),(212,4133.5),(226,4134),(243,4132),(257,4127.7),(253.5,4149.5),(241,4149),(227,4146.3),(213,4140.5)), mend=(((190,4128),(206,4137),(227,4147),(254,4151),(250.5,4168),(240,4168),(222,4156),(204,4146),(191,4137)),17),
    inside=((168,3916),(146,3970),(140.5,3985),(141,3994),(145.5,4008),(149.5,4040),(156,4097),(190,4128),(204,4122),(197,4090),(189,4040),(190,3985)), shade=((167.5,3917),(156.8,3940),(146,3961),(139.4,3976),(137.4,3988),(138.6,3999),(142.5,4025),(145,4060),(149.5,4045),(151.5,4014),(152,3990),(156,3974),(165,3957),(172.5,3943),(178,3934)),
    fingers=(((252.5,4058.5),(261,4056.6),(271,4053.3)),((249.5,4090),(257,4088.2),(266.8,4085.3))))
RIGHT = dict(plain=(((2066,3978),(2079,3978),(2066,4035),(2061,4060),(2050,4060)),((1982.5,3966),(2004,3966),(2004,4095),(1987.5,4095),(1989.5,4060),(1992.5,4025),(1993.5,4008),(1988.5,3985))), lines=((((2094,3960),(2087,3984),(2073.5,4020),(2061.5,4053),(2052,4085)),8.),), skin=(1908,4040), nail=(1908,4077), turn=-2, line=((1879,4000),(1878.8,4020),(1879,4040),(1880.4,4058),(1884.3,4077),(1889.6,4095.5),(1894,4109),(1900.5,4117.5),(1909,4121),(1917.5,4118),(1924.5,4110),(1931.3,4095.5),(1935.3,4077),(1936.9,4058),(1939,4040),(1940.5,4020),(1941.4,4000)),
    gaps=(((1949,3967),(1961,3994),(1960.5,4024),(1954,4030),(1943,4044),(1944.5,4010),(1947,3985)), ((1965,4030),(1963,4050),(1961,4069.5),(1939.5,4083.5),(1940,4068),(1941.7,4052.5),(1956,4037)), ((1865.5,4046),(1878,4041.5),(1883,4085),(1936,4092),(1928,4133.5),(1911,4133.5),(1894,4131),(1878.7,4126.5))), fore=((1968,4110),(1957,4119),(1945,4128.5),(1930,4138),(1912,4145.3),(1897,4148),(1882,4149)), middle=((1941,4131.5),(1926,4133.5),(1911,4133.5),(1894,4131),(1878.5,4126.5)),
    hole=((1932,4134),(1926,4133.5),(1911,4133.5),(1894,4131),(1879.5,4126.7),(1884,4149),(1897,4148),(1912,4145.3),(1930,4138)), mend=(((1950,4127),(1930,4139),(1912,4147),(1883,4150.5),(1886.5,4168),(1905,4157),(1925,4148),(1947,4136)),18), shade=(), fingers=(((1880.5,4065.5),(1872,4063.2),(1863.3,4060.1)),((1887,4091.7),(1878.5,4089.6),(1869.4,4086.6))))
FOLD = (2073,3985),(2069.5,3999),(2065.5,4016),(2061.5,4036),(2059,4054)
WIDTH = 7.; INK = 18,11,33
ROUND = (185,4060,265,4145),(1870,4060,1945,4145)           # the tips of the thumbs: no corners there

def smooth(p, closed=False):
    """A soft curve through points, as cubics."""
    p = np.array(p,float); q = np.vstack([p[-1:],p,p[:2]]) if closed else np.vstack([2*p[0]-p[1],p,2*p[-1]-p[-2]]); return np.array([[b,b+(c-a)/6,c-(d-b)/6,c] for a,b,c,d in zip(q,q[1:],q[2:],q[3:])])
def straight(p): p = np.array(p,float); return np.array([[a,a+(b-a)/3,b-(b-a)/3,b] for a,b in zip(p,p[1:])])
back = lambda c: c[::-1,::-1]
def sides(p, w):
    p = np.array(p,float); t = np.gradient(p,axis=0); n = np.stack([-t[:,1],t[:,0]],1)/np.hypot(*t.T)[:,None]*np.broadcast_to(w,len(p))[:,None]/2; return p-n,p+n
def ribbon(p, w):
    """A stroke along points as one closed shape."""
    a,b = map(smooth,sides(p,w)); return np.vstack([a,straight([a[-1,3],b[-1,3]]),back(b),straight([b[0,0],a[0,0]])])
def poly(c, n=12): t = np.linspace(0,1,n)[:,None]; return np.vstack([(1-t)**3*b[0]+3*(1-t)**2*t*b[1]+3*(1-t)*t*t*b[2]+t**3*b[3] for b in c])

def inner(h):
    a,b = sides(h['line'],WIDTH); c = smooth(min((a,b),key=lambda s: abs(cv2.contourArea(s.astype(np.float32))))); return np.vstack([c,straight([c[-1,3],c[0,0]])])

def flat(a, p, c):
    """One colour over whatever is not ink inside p."""
    m = np.zeros(a.shape[:2],np.uint8); cv2.fillPoly(m,[np.rint(np.array(p)).astype(np.int32)],1); g = a[...,2].astype(float); m = m*np.clip((g-90)/70,0,1); a[...,:3] = np.rint(a[...,:3]*(1-m[...,None])+c*m[...,None])

def bare(a):
    """Her drawing with the thumbs drawn anew, without nails, and the gaps beside them filled to the new line."""
    a = a.copy(); fix = lambda p: np.rint(np.array(p)*16).astype(np.int32); look = lambda x,y,r=2: np.median(a[int(y)-r:int(y)+r+1,int(x)-r:int(x)+r+1,:3].reshape(-1,3),0); put = lambda p,c: cv2.fillPoly(a,[fix(p)],(*map(float,c),255),cv2.LINE_AA,4)
    for h in (LEFT,RIGHT):
        skin,pink = look(*h['skin'],6),np.median([look(*np.mean(g,0)) for g in h['gaps'][:2]],0)
        if h['shade']: flat(a,h['inside'],pink)
        for g in h['gaps']: put(g,pink)
        for p in h['plain']: put(p,skin)
        for p,w in h['lines']: put(poly(ribbon(p,w)),INK)
        if h['mend']: p,far = h['mend']; m = np.zeros(a.shape[:2],np.uint8); cv2.fillPoly(m,[fix(p)],255,cv2.LINE_AA,4); m = m[...,None]/255.; a[:] = np.rint(a*(1-m)+np.roll(a,-far,0)*m)
        cv2.fillPoly(a,[fix(h['hole'])],(0,0,0,0),cv2.LINE_AA,4); put(poly(ribbon(h['fore'],7.)),INK); put(poly(ribbon(h['middle'],5.)),INK)
        put(poly(ribbon(h['line'],WIDTH)),INK); put(poly(inner(h)),skin)
    return a

def shadows(a):
    """The shadow between her fingers and her skin: under the lines."""
    return [(np.median(a[4070:4090,158:164,:3].reshape(-1,3),0)*(.81,.79,.855),[smooth(LEFT['shade'],True)])]

def shapes(a):
    """The nails, the lines between her fingers and the fold at her wrist: what lies on the drawing."""
    out = [(np.array(INK,float),[ribbon(FOLD,[.5,2.2,3.2,3.2,1.5])]),*[(np.array(INK,float),[ribbon(p,4.6)]) for h in (LEFT,RIGHT) for p in h['fingers']]]
    for h in (LEFT,RIGHT):
        x,y = h['skin']; tint = np.median(a[y-6:y+7,x-6:x+7,:3].reshape(-1,3),0)
        r = np.deg2rad(h['turn']); put = lambda p: np.array(p,float)@np.array([[np.cos(r),np.sin(r)],[-np.sin(r),np.cos(r)]])+h['nail']
        plate = [(0,0),(5.5,1.2),(9,5.5),(10,13),(9.6,22),(8,29.5),(4.5,32.8),(0,33.6),(-4.5,32.8),(-8,29.5),(-9.6,22),(-10,13),(-9,5.5),(-5.5,1.2)]; edge = plate[4::-1]+plate[:9:-1]; edge = edge[:5]+edge[6:] if edge[4]==edge[5] else edge
        out += [(tint*.72+np.array([176,190,246.])*.28,[smooth(put(plate),True)]),(np.array([108,128,196.]),[ribbon(put(edge),[.3,1.2,1.9,2.3,2.5,2.3,1.9,1.2,.3][:len(edge)] if len(edge)==9 else np.sin(np.linspace(.12,np.pi-.12,len(edge)))*2.5)]),(tint*.35+255*.65,[smooth(put([(-5,8.5),(-3.6,10.5),(-3.8,17),(-5.2,20),(-6.3,17),(-6.3,11)]),True)])]
    return out

def draw(a, packed, unit):
    """Packed shapes painted into a picture (BGRA)."""
    for fill,d,x0,y0,x1,y1 in packed:
        loops = []; at = np.zeros(2)
        for piece in d.split('M')[1:]:
            head,rest = piece.rstrip('z').split('c'); at = np.array(head.split(),float); v = np.array(rest.replace(',',' ').split(),float).reshape(-1,3,2); row = []
            for q in v: row.append(np.vstack([at,at+q])); at = at+q[-1]
            loops.append(np.rint(poly(row)/unit*16*4).astype(np.int32))
        x,y,w,h = int(x0/unit)-2,int(y0/unit)-2,int((x1-x0)/unit)+6,int((y1-y0)/unit)+6; m = np.zeros((h*4,w*4),np.uint8); cv2.fillPoly(m,[l-np.array([x,y])*64 for l in loops],255,shift=4); m = cv2.resize(m,(w,h),interpolation=cv2.INTER_AREA)[...,None]/255.
        rgb = lambda s: np.array([int(s[i:i+2],16) for i in (5,3,1)],float)
        if isinstance(fill,str): c = rgb(fill)
        else: p,q = np.array(fill[:2])/unit,np.array(fill[2:4])/unit; g = np.stack(np.meshgrid(np.arange(x,x+w),np.arange(y,y+h)),-1)-p; c = rgb(fill[4])+(rgb(fill[5])-rgb(fill[4]))*np.clip((g@(q-p))/((q-p)**2).sum(),0,1)[...,None]
        s = np.s_[y:y+h,x:x+w]; a[s][...,:3] = (a[s][...,:3]*(1-m)+c*m).round(); a[s][...,3] = np.maximum(a[s][...,3],(m[...,0]*255).round())
    return a
