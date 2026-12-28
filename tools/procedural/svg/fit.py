"""A dense outline (points about a pixel apart, closed) as a row of cubic Bezier curves: split at its corners, each piece fitted by least squares and halved where it is off by more than the tolerance (Schneider's method)."""
import numpy as np
from numba import njit

@njit(cache=True)
def point(b, t):
    s = 1-t; return s*s*s*b[0]+3*s*s*t*b[1]+3*s*t*t*b[2]+t*t*t*b[3]

@njit(cache=True)
def unit(v):
    n = np.sqrt((v*v).sum()); return v/n if n>1e-9 else v

@njit(cache=True)
def solve(p, u, t0, t1):
    n = len(p); a,b,c,x,y = 0.,0.,0.,0.,0.; d = np.sqrt(((p[0]-p[-1])**2).sum())
    for i in range(n):
        t = u[i]; s = 1-t; b0,b1,b2,b3 = s*s*s,3*s*s*t,3*s*t*t,t*t*t; v = t0*b1; w = t1*b2; r = p[i]-p[0]*(b0+b1)-p[-1]*(b2+b3)
        a += (v*v).sum(); b += (v*w).sum(); c += (w*w).sum(); x += (v*r).sum(); y += (w*r).sum()
    q = a*c-b*b; l,m = (0.,0.) if abs(q)<1e-9 else ((x*c-y*b)/q,(a*y-b*x)/q)
    if l<1e-3*d or m<1e-3*d or l>3*d+1 or m>3*d+1: l = m = d/3
    o = np.empty((4,2)); o[0] = p[0]; o[1] = p[0]+t0*l; o[2] = p[-1]+t1*m; o[3] = p[-1]; return o

@njit(cache=True)
def nearer(b, p, u):
    for i in range(1,len(p)-1):
        t = u[i]; s = 1-t; d1 = 3*(s*s*(b[1]-b[0])+2*s*t*(b[2]-b[1])+t*t*(b[3]-b[2])); d2 = 6*(s*(b[2]-2*b[1]+b[0])+t*(b[3]-2*b[2]+b[1])); r = point(b,t)-p[i]
        q = (d1*d1).sum()+(r*d2).sum()
        if abs(q)>1e-9: u[i] = min(1.,max(0.,t-(r*d1).sum()/q))

@njit(cache=True)
def slope(p, i, step, reach):
    """The direction of the outline at one end of a piece, from the points within reach."""
    v = np.zeros(2); n = len(p); j = i+step; k = 0
    while 0<=j<n and k<reach: v += p[j]-p[i]; j += step; k += 1
    return unit(v)

@njit(cache=True)
def curves(p, tol, reach):
    out = []; todo = [(0,len(p)-1,slope(p,0,1,reach),slope(p,len(p)-1,-1,reach))]
    while todo:
        a,z,t0,t1 = todo.pop(); q = p[a:z+1]; n = len(q)
        if n<3: d = q[-1]-q[0]; o = np.empty((4,2)); o[0] = q[0]; o[1] = q[0]+d/3; o[2] = q[-1]-d/3; o[3] = q[-1]; out.append(o); continue
        u = np.zeros(n)
        for i in range(1,n): u[i] = u[i-1]+np.sqrt(((q[i]-q[i-1])**2).sum())
        if u[-1]<1e-9: continue
        u /= u[-1]; worst,at,best = 1e9,n//2,solve(q,u,t0,t1)
        for k in range(5):
            b = solve(q,u,t0,t1); m,w = 0.,n//2
            for i in range(1,n-1):
                e = ((point(b,u[i])-q[i])**2).sum()
                if e>m: m,w = e,i
            if m<worst: worst,at,best = m,w,b
            if m<=tol*tol or m>tol*tol*40: break
            nearer(b,q,u)
        if worst<=tol*tol or n<5: out.append(best); continue
        at = min(n-2,max(1,at)); c = a+at; lo,hi = max(a,c-reach),min(z,c+reach); t = unit(p[hi]-p[lo])
        todo.append((c,z,t,t1)); todo.append((a,c,t0,-t))
    return out

@njit(cache=True)
def corners(p, reach, limit):
    """Where the closed outline turns sharply within a few points."""
    n = len(p); turn = np.zeros(n)
    for i in range(n):
        a = unit(p[i]-p[(i-reach)%n]); b = unit(p[(i+reach)%n]-p[i]); turn[i] = 1-(a*b).sum()
    out = []
    for i in range(n):
        if turn[i]<limit: continue
        top = True
        for j in range(-reach,reach+1):
            if turn[(i+j)%n]>turn[i] or (turn[(i+j)%n]==turn[i] and j<0): top = False; break
        if top: out.append(i)
    return out

def even(c, step=1.):
    """Points at equal distances along a closed outline."""
    d = np.r_[0,np.cumsum(np.hypot(*np.diff(c,axis=0).T))]; n = max(6,int(round(d[-1]/step))); s = np.linspace(0,d[-1],n,endpoint=False); return np.stack([np.interp(s,d,c[:,k]) for k in (0,1)],1)

def outline(c, tol=.3, reach=4, limit=.45):
    """c: closed (first point = last). Returns an array of cubics, n x 4 x 2."""
    p = even(np.asarray(c,float)); n = len(p); r = min(reach,max(1,n//6)); k = list(corners(p,r,limit)) or [0]; out = []
    for i,a in enumerate(k):
        z = k[(i+1)%len(k)]; z += n if z<=a else 0; out += curves(p[np.arange(a,z+1)%n],tol,r)
    return np.array(out)

def points(c, n=8):
    """Points along cubics."""
    t = np.linspace(0,1,n)[:,None]; return np.vstack([(1-t)**3*b[0]+3*(1-t)**2*t*b[1]+3*(1-t)*t*t*b[2]+t**3*b[3] for b in c])

def area(c): return .5*float(np.sum(c[:-1,0]*c[1:,1]-c[1:,0]*c[:-1,1]))
