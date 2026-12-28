"""Where the head points in every drawing of a clip: a stiff head with two eyes and a mouth on a bending neck, solved for all drawings of all clips at once.
Directions already in gaze.js only hold the answer in place, and along the new clip (the last one given) the head turns evenly, from drawing HOME back to drawing HOME.
Usage: python3 aim.py CLIP_DIR...   prints number, degrees to the right, degrees down and the misfit in pixels, writes aim.json in the last directory"""
import json, os, re, sys
from multiprocessing import get_context
import cv2, numpy as np
from scipy.optimize import least_squares
import gaze, vector
from talk import mouth

HERE = os.path.dirname(os.path.abspath(__file__))

def known():
    t = open(f'{HERE}/../../../web/sera/gaze.js').read(); t = t[t.index('AIM = {'):]; t = t[:t.index('};')]
    return {int(n):(float(a),float(b)) for n,a,b in re.findall(r'(\d+): \[(-?[\d.]+), (-?[\d.]+)\]',t)}

def points(path):
    """Left eye, right eye, middle of the lip line."""
    cv2.setNumThreads(1); im = cv2.imread(path); A = vector.lab(im); I = vector.irises(A); n,l,_,_ = cv2.connectedComponentsWithStats(cv2.dilate(I,vector.disc(6))); E = []
    for i in range(1,n):
        e = gaze.eye(A,((l==i)&(I>0)).astype(np.uint8))
        if e: E.append(e[0])
    if len(E)!=2: return None
    E.sort(key=lambda e:e['cx'])
    try: m = mouth(im,E)
    except Exception: return None
    return [E[0]['cx'],E[0]['cy'],E[1]['cx'],E[1]['cy'],m['x'],m['y']]

START = [715,600,0,0,0,0,0,-105,40,200,105,40,200,0,240,210]; HOME = 451

def place(v, A):
    """The three points of the head turned by A: yaw and pitch, one row for each drawing."""
    a,b = np.radians(A).T[...,None]; cx,cy,a1,a2,c1,c2,c3 = v[:7]; x,y,z = np.array(v[7:16]).reshape(3,3).T; far = z*np.cos(b)-y*np.sin(b)
    X = cx+(a1+a2*np.sin(b)+far)*np.sin(a)+x*np.cos(a); Y = cy+c1*np.sin(b)+c2*(1-np.cos(a))+c3*np.sin(b)**2+y*np.cos(b)+z*np.sin(b)
    return np.stack([X,Y],-1).reshape(len(A),6)

def solve(K, Q, home):
    """K: directions known so far, Q: points of the known drawings and then of the new clip."""
    n = len(K); v = least_squares(lambda v: np.r_[((place(v,K)-Q[:n])/3).ravel(),v[2:7]/80],START,loss='soft_l1').x
    first = [min((least_squares(lambda u: (place(v,u[None])[0]-q)/3,s,loss='soft_l1') for s in ((-30.,0),(0.,0),(30.,0),(-30.,-25),(30.,-25),(-30.,25),(0.,25),(30.,25))),key=lambda r:r.cost).x for q in Q[n:]]
    def miss(u):
        v,A = u[:16],u[16:].reshape(-1,2); N = A[n:]
        return np.r_[((place(v,A)-Q)/3).ravel(),((A[:n]-K)/2.5).ravel(),(np.diff(N,n=2,axis=0)/1.2).ravel(),N[0]-home,N[-1]-home,v[2:7]/80,(v[8]-v[11])/10,(v[9]-v[12])/10,(v[7]+v[10])/10]
    u = least_squares(miss,np.r_[v,K.ravel(),np.ravel(first)],loss='soft_l1',max_nfev=60).x; A = u[16:].reshape(-1,2)
    return A,np.abs(place(u[:16],A)-Q).mean(1)

if __name__=='__main__':
    dirs = sys.argv[1:]; base = 200*(len(dirs)-1); K = {n:d for n,d in known().items() if n<base}; names = sorted(K); new = [base+i for i in range(len(os.listdir(f'{dirs[-1]}/drawings')))]
    with get_context('spawn').Pool(4) as pool: R = pool.map(points,[f'{dirs[n//200]}/drawings/{n%200:03d}.png' for n in names+new],chunksize=2)
    lost = [n for n,q in zip(names+new,R) if not q]; print('left out, an eye or the mouth is hidden:',*lost); assert not set(lost)&set(names); new = [n for n in new if n not in lost]; R = [q for q in R if q]
    A,e = solve(np.array([K[n] for n in names]),np.array(R),K[HOME]); out = {n:[round(a,1),round(b,1),round(m,1)] for n,(a,b),m in zip(names+new,A,e)}
    for n,r in out.items(): print(n,*r)
    json.dump(out,open(f'{dirs[-1]}/aim.json','w'))
