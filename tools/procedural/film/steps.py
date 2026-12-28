"""How the whole picture bends from one drawing to a near one: a small smooth grid of shifts, measured on the clip.
The page bends both drawings towards each other and swaps them halfway, so the head turns without steps."""
import cv2, numpy as np
import motion

N = 90; SIZE = 1440; HALF = SIZE//2

def fill(there, back, im):
    """Keeps shifts that lead back to where they came from; the rest is filled from ever wider surroundings."""
    h,w = im.shape[:2]; r = cv2.remap(back,x+there[...,0],y+there[...,1],1)
    e = np.hypot(*(there+r).transpose(2,0,1)); m = np.hypot(there[...,0],there[...,1]); W = np.exp(-(e/(1+.05*m))**2).astype(np.float32)
    W = np.minimum(W,cv2.erode(W,np.ones((3,3)))+.02)*cv2.blur(W,(9,9))**2; g = im.mean(2).astype(np.float32); W *= .02+np.minimum(np.hypot(cv2.Sobel(g,5,1,0),cv2.Sobel(g,5,0,1))/60,1)
    o = t = 0; A = there*W[...,None]
    for k,q in ((2,1.),(4,.2),(8,.03),(16,.004),(32,.0004)):
        f = lambda v: cv2.resize(cv2.GaussianBlur(cv2.resize(v,(w//k,h//k),interpolation=cv2.INTER_AREA),(0,0),1.8),(w,h)); o = o+q*f(A); t = t+q*f(W)
    return o/(t[...,None]+1e-9)

def skin(im):
    L = cv2.cvtColor(im.astype(np.float32)/255,cv2.COLOR_BGR2LAB); f = cv2.morphologyEx(((L[...,0]>72)&(L[...,1]>6)&(L[...,2]>8)).astype(np.uint8),cv2.MORPH_OPEN,np.ones((7,7))); f[520:] = 0
    return np.clip(2.2*cv2.GaussianBlur(f.astype(np.float32),(0,0),16),0,1)[...,None]

def calm(v, face, a, b):
    """The face keeps exact shifts, hair gets smoother ones, or its outline turns wavy."""
    return face*cv2.GaussianBlur(v,(0,0),a)+(1-face)*cv2.GaussianBlur(v,(0,0),b)

y,x = np.mgrid[0:HALF,0:HALF].astype(np.float32); _q = np.meshgrid(*[np.linspace(0,HALF-1,N+1,dtype=np.float32)]*2)
grid = lambda v: cv2.remap(v,*_q,1)
dense = lambda g: cv2.remap(g,x*N/(HALF-1),y*N/(HALF-1),1)

def settle(a, b, v, rounds=5):
    """Bends the target back with the shifts found so far and measures what is still left, until the jaw and the eyes lie on each other."""
    face = skin(a); g = grid(calm(v,face,4,12))
    for _ in range(rounds):
        d = dense(g); r,s = motion.flows(a,cv2.remap(b,x+d[...,0],y+d[...,1],1,borderMode=cv2.BORDER_REPLICATE))
        g = grid(calm(dense(g+grid(calm(fill(r,s,a),face,3,9))),face,2,5))
    return g

def both(pics):
    """Shift grids there and back between the first and the last picture. Pictures in between help where the way is long."""
    P = [cv2.resize(p,(HALF,HALF),interpolation=cv2.INTER_AREA) for p in pics]; step = [motion.flows(a,b) for a,b in zip(P,P[1:])]
    def chain(S):
        f = S[0]
        for s in S[1:]: f = f+cv2.remap(s,x+f[...,0],y+f[...,1],1,borderMode=cv2.BORDER_REPLICATE)
        return f
    f,g = chain([s[0] for s in step]),chain([s[1] for s in step[::-1]]); F,B = settle(P[0],P[-1],fill(f,g,P[0])),settle(P[-1],P[0],fill(g,f,P[-1]))
    # How long the way is for the eye: half the face, half the hair, which swings further.
    d = dense(F); m = 2*np.hypot(d[...,0],d[...,1]); far = .65*np.average(m,weights=skin(P[0])[...,0]+1e-6)+.5*np.percentile(m[cv2.cvtColor(P[0],cv2.COLOR_BGR2GRAY)<200],90)
    return 2*F,2*B,float(far)

_k = np.clip((np.linspace(0,HALF-1,N+1,dtype=np.float32)-450)/170,0,1)[:,None,None]; LOW = _k*_k*(3-2*_k)

def turned(pics):
    """A way on which the torso turns much further than the head: the head is measured straight, the torso, from the chin down, through the pictures in between.
    It counts double, so that the head takes its time there."""
    (F,B,_),(f,b,far) = both([pics[0],pics[-1]]),both(pics); return (1-LOW)*F+LOW*f,(1-LOW)*B+LOW*b,2*far

def bend(im, g, t):
    """The picture bent by a part of the shifts, as the page does it; works at any size."""
    n = im.shape[0]; k = n/SIZE; v,u = np.mgrid[0:n,0:n].astype(np.float32); f = cv2.remap(g.astype(np.float32),u*N/(n-1),v*N/(n-1),1)*t*k; p,q = u.copy(),v.copy()
    for _ in range(14): r = cv2.remap(f,p,q,1,borderMode=cv2.BORDER_REPLICATE); p = .4*p+.6*(u-r[...,0]); q = .4*q+.6*(v-r[...,1])
    return cv2.remap(im,p,q,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)

def between(a, b, F, B, t):
    """One in-between: dissolves where both bent drawings agree, switches at once where they do not, so nothing shows twice."""
    ss = lambda p,q,v: (lambda k: k*k*(3-2*k))(np.clip((v-p)/(q-p),0,1)); p,q = bend(a,F,t).astype(np.float32),bend(b,B,1-t).astype(np.float32)
    d = ss(20,70,np.abs(p-q).max(-1)); w = (ss(.3,.7,t)*(1-d)+ss(.49,.51,t)*d)[...,None]; return (p*(1-w)+q*w).astype(np.uint8)
