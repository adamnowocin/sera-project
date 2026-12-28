"""Soft shading: shapes that differ only by a soft step in the film become one shape filled with a smooth gradient (a small sheet of colours, one every 5 pixels). Hard shadows and lines stay as they are."""
import cv2, numpy as np
from scipy import ndimage as ni
from skimage import measure
from vector import lab, G, disc, curves

K = 2; CELL = 5; HARD = 1.3

def parts(layers):
    """Fills, lines and eyes of one drawing."""
    a = next((i for i,l in enumerate(layers) if len(l[0])>3),len(layers)); b = max([i for i,l in enumerate(layers) if len(l[0])>3],default=a-1)+1; return layers[:a],layers[a:b],layers[b:]

def cover(layers, shape, value=None):
    """Which shape is on top at every point; -1 where there is none."""
    o = np.full((shape[0]*K,shape[1]*K),-1,np.int32)
    for i,(_,cs) in enumerate(layers): cv2.fillPoly(o,[np.round((c+.5)*K*16-8).astype(np.int32) for c in cs],i,cv2.LINE_8,4)
    return o

def merge(ids, n, hard):
    """Joins neighbours wherever most of the border between them is soft in the film."""
    A,B,V = [],[],[]
    for s,t in ((np.s_[:,:-1],np.s_[:,1:]),(np.s_[:-1],np.s_[1:])): k = (ids[s]!=ids[t])&(ids[s]>0)&(ids[t]>0); A.append(ids[s][k]); B.append(ids[t][k]); V.append(np.maximum(hard[s][k],hard[t][k]))
    a,b,v = map(np.concatenate,(A,B,V)); lo,hi = np.minimum(a,b).astype(np.int64),np.maximum(a,b); u,i,c = np.unique(lo*(n+1)+hi,return_inverse=True,return_counts=True); share = np.bincount(i,v)/c; top = np.arange(n+1)
    def root(x):
        while top[x]!=x: top[x] = top[top[x]]; x = top[x]
        return x
    for q in np.argsort(share):
        if share[q]>.4: break
        x,y = root(u[q]//(n+1)),root(u[q]%(n+1)); top[max(x,y)] = min(x,y)
    return np.array([root(x) for x in range(n+1)])

def sheet(im, m, w, x0, y0):
    """Colours of a shape without its lines, one every CELL pixels, carried on past its edge."""
    h_,w_ = m.shape; gx,gy = np.arange(-CELL,w_+2*CELL,CELL),np.arange(-CELL,h_+2*CELL,CELL); pad = 3*CELL; q = cv2.copyMakeBorder(im*w[...,None],pad,pad,pad,pad,cv2.BORDER_CONSTANT); v = cv2.copyMakeBorder(w,pad,pad,pad,pad,cv2.BORDER_CONSTANT); out,got = 0.,0.
    for s,k in ((2.1,1.),(6,.02),(26,4e-4),(90,1e-5)): a,b = cv2.GaussianBlur(q,(0,0),s),cv2.GaussianBlur(v,(0,0),s); at = np.ix_(np.clip(gy+pad,0,v.shape[0]-1),np.clip(gx+pad,0,v.shape[1]-1)); out = out+a[at]*k; got = got+b[at]*k
    mean = q.sum((0,1))/max(v.sum(),1e-9); c = (out+mean*1e-9)/(got+1e-9)[...,None]; return dict(at=[int(x0-CELL),int(y0-CELL)],rgb=c[...,::-1].round().clip(0,255).astype(np.uint8))

def soften(layers, im, ink, zone=None, small=300):
    """layers of trace() for picture im; ink: how much of a line is at every point, at K times the size."""
    fills,lines,eyes = parts(layers); o = cover(fills,im.shape); ids = measure.label(o,background=-1,connectivity=1); n = ids.max(); g = cv2.GaussianBlur(lab(im),(0,0),.7); sl = sum(cv2.Sobel(g[...,c],cv2.CV_32F,*d,scale=1/8)**2 for c in range(3) for d in ((1,0),(0,1)))**.5
    big = lambda a: cv2.resize(a,ids.shape[::-1],interpolation=cv2.INTER_LINEAR); hard = ((big(sl)>HARD)|(ink>.22)).astype(np.float32); top = merge(ids,n,hard); ids = top[ids]; u,ids = np.unique(ids,return_inverse=True); ids = ids.reshape(o.shape); size = np.bincount(ids.ravel()); void = u[0]==0
    if void: size[0] = 0
    order = np.argsort(-size); rank = np.zeros(len(size),int); rank[order] = np.arange(1,len(size)+1); rank[0] = 0 if void else rank[0]; box = ni.find_objects(ids+1); out = []; light = np.maximum((1-cv2.resize(ink,im.shape[1::-1],interpolation=cv2.INTER_AREA))**10-.02,0); Z = None if zone is None else (G(big(zone.astype(np.uint8)).astype(np.float32) if zone.shape!=ids.shape else zone.astype(np.float32),1.5)-.5)*2; F = im.astype(np.float32); H,W_ = ids.shape
    for k in order:
        if size[k]<4 or (void and k==0): continue
        ys,xs = box[k]; a,b = max(ys.start-10,0)//2*2,max(xs.start-10,0)//2*2; c,d = min(ys.stop+12,H)//2*2,min(xs.stop+12,W_)//2*2; near = ids[a:c,b:d]; m = near==k; f = G(m|((rank[near]>rank[k])&(cv2.dilate(m.astype(np.uint8),disc(4))>0)),1.3)-.42
        if Z is not None: f = np.minimum(f,Z[a:c,b:d])
        cs = [(q+[b,a]+.5)/K-.5 for q in curves(f,0,area=16,sig=1.2 if size[k]<300 else 1.8,eps=.45)]
        if not cs: continue
        at = np.s_[a//2:c//2,b//2:d//2]; w = cv2.resize(m.astype(np.float32),None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)**2*light[at]
        if size[k]<small: q = w+1e-6*cv2.resize(m.astype(np.float32),None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA); col = (F[at]*q[...,None]).sum((0,1))/q.sum(); out.append((col.round().clip(0,255).astype(int).tolist(),cs))
        else: out.append((sheet(F[at],m[::2,::2],w,b//2,a//2),cs))
    return out+lines+eyes
