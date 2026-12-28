"""edge.py IN OUT KEYS: the outline of her hair, as wide in every drawing. Where the line round her hair is missing or thinner than a pixel of the film, it is drawn along the edge."""
import json,os,sys,cv2,numpy as np
from concurrent.futures import ProcessPoolExecutor
from skimage import measure
from shapely.geometry import LineString,Point,Polygon
from shapely.ops import unary_union
from skirt import Page,LINE
import steady

PX = 4                                           # pixels of the check for one of the film
WIDTH = 1.6
END = 5                                          # over how many pixels of the film a stretch of it grows thin at its ends
HAIR = np.array([[0x3b,0x40,0x51],[0x22,0x28,0x38],[0x2c,0x31,0x40],[0x5c,0x64,0x7a],[0x6b,0x71,0x88]])
BACK = (150,170,190)

def seen(page):
    """The drawing as it looks, and where the picture begins in the film."""
    b = np.array([page.bounds(r[0]) for r in page.shapes]); at = np.floor(b[:,:2].min(0))-4; w,h = (np.ceil(b[:,2:].max(0)-at).astype(int)+4)*PX; f = np.full((h,w,3),BACK,np.uint8); her = np.zeros((h,w),np.uint8)
    for r,o in zip(page.shapes,b):
        q = r[0]; x,y,X,Y = [int(v) for v in ((o-[*at,*at])*PX+(-3,-3,4,4))]; p = [np.rint(((c*page.s+page.o-at)*PX-(x,y))*16).astype(np.int32) for c in steady.curves(q[1])]; c = q[0] if isinstance(q[0],str) else q[0][4]; m = np.zeros((Y-y,X-x),np.uint8); cv2.fillPoly(m,p,255,lineType=cv2.LINE_AA,shift=4)
        w = np.s_[y:Y,x:X]; a = m[...,None]/255.; f[w] = f[w]*(1-a)+np.array([int(c[i:i+2],16) for i in (1,3,5)])*a; her[w] |= m
    return f,her,at

def runs(on, gap, least):
    """Stretches of a closed edge: (first, last), last may pass the end."""
    n = len(on)
    if on.all(): return [(0,n)]
    if not on.any(): return []
    s = int(np.argmin(on)); v = np.roll(on,-s).astype(int); d = np.diff(np.r_[0,v,0]); a,b = np.nonzero(d>0)[0],np.nonzero(d<0)[0]; out = []
    for x,y in zip(a,b):
        if out and x-out[-1][1]<gap: out[-1][1] = y
        else: out.append([x,y])
    return [(x+s,y+s) for x,y in out if y-x>=least]

def bare(f, her):
    """The parts of the edge of her hair with no line, or a thin one, as rows of points in the picture."""
    v = cv2.GaussianBlur(her.astype(np.float32)/255,(0,0),1.2); gy,gx = np.gradient(cv2.GaussianBlur(v,(0,0),PX*.5)); hair = (np.abs(f[:,:,None].astype(int)-HAIR).max(3).min(2)<9).astype(np.uint8); out = []
    for c in measure.find_contours(v,.5):
        if len(c)<PX*8 or np.abs(c[0]-c[-1]).max()>.01: continue
        c = c[:-1]; t = np.r_[0,np.cumsum(np.hypot(*np.diff(np.vstack([c,c[:1]]),axis=0).T))]; k = np.arange(0,t[-1],1.); c = np.stack([np.interp(k,t,np.r_[c[:,i],c[0,i]]) for i in (0,1)],1); i = np.rint(c).astype(int); g = np.stack([gy[i[:,0],i[:,1]],gx[i[:,0],i[:,1]]],1); g /= np.hypot(*g.T)[:,None]+1e-6
        at = lambda r: (lambda q: hair[q[:,0].clip(0,hair.shape[0]-1),q[:,1].clip(0,hair.shape[1]-1)]>0)(np.rint(c+g*r*PX).astype(int)); none,thin = at(.45),at(.95)&at(2.2); on = np.zeros(len(c),bool)
        for v,gap,least in ((none|thin,8,9),(none,3,2)):
            for a,b in runs(v,PX*gap,PX*least): on[np.arange(a,b)%len(c)] = True
        for a,b in runs(on,PX*8,1):
            loop = b-a>=len(c)-PX*END; k = np.arange(a,b+1) if loop else np.arange(a-PX*END,b+PX*END+1); e = np.exp(-.5*(np.arange(-3*PX,3*PX+1)/(PX*.7))**2); e /= e.sum(); q,d = [np.stack([np.convolve(v[(np.arange(k[0]-3*PX,k[-1]+3*PX+1))%len(c),i],e,'valid') for i in (0,1)],1) for v in (c,g)]; d /= np.hypot(*d.T)[:,None]+1e-6
            w = np.full(len(k),WIDTH) if loop else WIDTH*np.clip(np.minimum(np.arange(len(k)),np.arange(len(k))[::-1])/(PX*END),.12,1)**.6; out.append(np.c_[(q+d*(w[:,None]/2-.2)*PX)[:,::-1],w][::2])
    return out

def ribbon(q):
    """A line as an area: rows of x, y, width."""
    p,w = q[:,:2],q[:,2:]/2; t = np.gradient(p,axis=0); t /= np.hypot(*t.T)[:,None]+1e-9; n = np.c_[-t[:,1],t[:,0]]; ends = [Point(v[:2]).buffer(v[2]/2) for v in q[[0,-1]]]
    return unary_union([Polygon(np.vstack([a,b[::-1]])).buffer(0) for i in range(0,len(p)-1,12) for a,b in [((p+n*w)[i:i+13],(p-n*w)[i:i+13])]]+[Point(v[:2]).buffer(v[2]/2) for v in q[::12]]+ends).buffer(.02).simplify(.05)

def one(a):
    src,out,key = a; page = Page(json.load(open(f'{src}/{key}.json'))); f,her,at = seen(page); L = [np.c_[q[:,:2]/PX+at,q[:,2]] for q in bare(f,her) if len(q)>1]
    if L: page.add(3,LINE,unary_union([ribbon(q) for q in L]))
    json.dump(page.done(),open(f'{out}/{key}.json','w'),separators=(',',':')); return key,len(L),round(sum(LineString(q[:,:2]).length for q in L))

if __name__=='__main__':
    src,out,*ks = sys.argv[1:]; ks = ks or sorted(f[:-5] for f in os.listdir(src)); os.makedirs(out,exist_ok=True)
    with ProcessPoolExecutor(4) as p: print(' | '.join(' '.join(map(str,v)) for v in p.map(one,[(src,out,k) for k in ks])))
