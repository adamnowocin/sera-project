"""How the points of one key drawing travel to a neighbouring one: motion measured on the clip, snapped to the lines of the target, smoothed along each contour."""
import cv2, numpy as np
from scipy.ndimage import gaussian_filter1d as g1, map_coordinates
from scipy.spatial import cKDTree
import vector

def gray(im): return cv2.createCLAHE(3,(12,12)).apply(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY))

def flows(a, b):
    f = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); f.setFinestScale(1); f.setVariationalRefinementIterations(8); f.setVariationalRefinementAlpha(40)
    a,b = gray(a),gray(b); return f.calc(a,b,None),f.calc(b,a,None)

def clean(there, back, im):
    """Drops vectors that do not lead back to where they came from and fills them from their neighbours."""
    h,w = im.shape[:2]; y,x = np.mgrid[0:h,0:w].astype(np.float32); r = cv2.remap(back,x+there[...,0],y+there[...,1],cv2.INTER_LINEAR)
    e = np.hypot(*(there+r).transpose(2,0,1)); m = np.hypot(there[...,0],there[...,1]); W = (1/(1+(e/(1.2+.06*m))**2)).astype(np.float32)**2+1e-4
    g = im.mean(2).astype(np.float32); W *= .02+np.minimum(np.hypot(cv2.Sobel(g,cv2.CV_32F,1,0),cv2.Sobel(g,cv2.CV_32F,0,1))/60,1)
    o = t = 0
    for s,q in ((3,1.),(9,.05),(30,.002),(90,.0001)): o = o+q*cv2.GaussianBlur(there*W[...,None],(0,0),s); t = t+q*cv2.GaussianBlur(W,(0,0),s)
    return o/t[...,None]

def track(p, fields):
    q = p.copy()
    for f in fields: q = q+np.stack([map_coordinates(f[...,c],[q[:,1].clip(0,f.shape[0]-1),q[:,0].clip(0,f.shape[1]-1)],order=1) for c in (0,1)],1)
    return q

def dense(c, h=1.5):
    p = np.vstack([c,c[:1]]).astype(np.float64); L = np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))]; n = max(int(L[-1]/h),6); u = np.arange(n)*L[-1]/n
    q = np.stack([np.interp(u,L,p[:,k]) for k in (0,1)],1); return q,normal(np.roll(q,-2,0)-np.roll(q,2,0)),u,L

def normal(t):
    t = t/np.maximum(np.hypot(*t.T),1e-6)[:,None]; return np.stack([-t[:,1],t[:,0]],1)

class Move:
    def __init__(self, fields, target):
        self.fields = fields; T = {}
        for k,(name,_,cs) in enumerate(target):
            if name not in ('iris','spark'): T.setdefault(name,[]).extend(dense(c)[:2] for c in cs)
        self.tree = {k:(cKDTree(np.vstack([np.hstack([p,q*7]) for p,q in w])),np.vstack([p for p,_ in w])) for k,w in T.items() if w}
    def shift(self, name, c, sigma=7.):
        q,_,u,L = dense(c); e = track(q,self.fields); w = np.full(len(q),.25); tr = self.tree.get(name)
        if tr:
            d,i = tr[0].query(np.hstack([e,normal(np.roll(e,-3,0)-np.roll(e,3,0))*7]),distance_upper_bound=9); ok = np.isfinite(d)
            e[ok] = tr[1][i[ok]]; w[ok] = 1/(1+(d[ok]/3)**2)+.05; w[~ok] = .05
        d = e-q; med = np.stack([cv2.medianBlur(np.pad(d[:,j],12,mode='wrap').astype(np.float32)[None],5)[0][12:-12] for j in (0,1)],1); w = w/(1+(np.hypot(*(d-med).T)/2.5)**2)
        s = min(sigma,len(q)/8); d = g1(d*w[:,None],s,axis=0,mode='wrap')/np.maximum(g1(w,s,mode='wrap'),1e-6)[:,None]
        r = np.stack([np.interp(L[:-1],np.r_[u,L[-1]],np.r_[d[:,j],d[0,j]]) for j in (0,1)],1); h,w = self.fields[0].shape[:2]
        for j,n in ((0,w),(1,h)): r[(c[:,j]<1)|(c[:,j]>n-2),j] = 0
        return r

def between(drawing, move, s): return [(n,c,[q+s*move.shift(n,q) for q in S]) for n,c,S in drawing]
