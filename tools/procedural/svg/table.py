"""table.py FILM [REACH] [KEYS]: how far every drawing can be carried -> fl/k/FILM_K.npz (the knots of its movement for each drawing around it, and what does not fit there)"""
import sys,os,json,time,re,cv2,numpy as np; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import warnings; warnings.filterwarnings('ignore'); import carry,steady as st
from concurrent.futures import ProcessPoolExecutor
F=None
def begin(n): global F; cv2.setNumThreads(1); F=carry.Film(n)
def things(j): r,st.R=st.R,1.; m=st.maps(j,(int(F.at[0]),int(F.at[1]),F.shape[1],F.shape[0])); st.R=r; return m
EL=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))
def differ(a,b):
    """The area of things of one drawing where the other has nothing like it within four pixels."""
    n=0
    for i in range(0,9):
        p,q=[(v==i).astype(np.uint8) for v in (a,b)]; n+=int((p&~cv2.dilate(q,EL)&1).sum())+int((q&~cv2.dilate(p,EL)&1).sum())
    return n
def one(a):
    k,reach=a; T=time.time(); name=F.name; j=carry.load(f'{name}_{k}'); rows=carry.curves(j); L=carry.Lines(F,k); N=None; res={}; P=None
    for d in (1,-1):
        lo,hi=(k,min(len(F.hold)-1,k+reach)) if d==1 else (max(0,k-reach),k); C,m=carry.carry(F,k,lo,hi,stop=.16); N=N or carry.Grid(F,k,L,m); r=C[k][0]; bad=0; Kr=N.fit(r,np.ones_like(C[k][1]),r,np.zeros_like(r))
        for b in range(k+d,(hi if d==1 else lo)+d,d):
            if b not in C: break
            K=N.fit(*C[b],r); q=b if b in F.keys else None; c=float((C[b][1][m['thing']>0]<.4).mean())
            e=differ(things(carry.moved(j,rows,lambda p: N.basis(L.anchor(p))@K))[0],things(carry.load(f'{name}_{q}'))[0]) if q is not None else -1; res[b]=(K.astype(np.float32),e,c); bad+=e>6000
            if bad>2: break
    np.savez(f'fl/k/{name}_{k}.npz',at=[N.x0,N.y0],n=N.n,r=Kr.astype(np.float32),ks=sorted(res),K=np.array([res[b][0] for b in sorted(res)],np.float32),e=[res[b][1] for b in sorted(res)],c=[res[b][2] for b in sorted(res)]); return k,round(time.time()-T),' '.join(f'{b}:{res[b][1]}' for b in sorted(res))
if __name__=='__main__':
    n=sys.argv[1]; reach=int(sys.argv[2]) if len(sys.argv)>2 else 9; K=[int(v) for v in sys.argv[3].split(',')] if len(sys.argv)>3 else carry.Film(n).keys; K=[k for k in K if len(sys.argv)>3 or not os.path.exists(f'fl/k/{n}_{k}.npz')]
    with ProcessPoolExecutor(3,mp_context=__import__('multiprocessing').get_context('spawn'),initializer=begin,initargs=(n,)) as p:
        for r in p.map(one,[(k,reach) for k in K]): print(*r,flush=True)
