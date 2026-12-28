"""One drawing made of two: her body from the one that is carried through the movement, and what cannot be carried (fingers, laces, a boot in the hand) from the one drawn for that moment. The seam runs where the two look the same."""
import sys,os,json,cv2,numpy as np; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import warnings; warnings.filterwarnings('ignore')
import carry,steady as st,trace
from draw import render
from shapely import affinity
from shapely.geometry import Polygon
from shapely.ops import unary_union
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow,breadth_first_order
from skimage import measure
STEP=carry.STEP
def basis(p,at,corner,n):
    q=(p-at-corner)/STEP; q=np.stack([q[:,0].clip(0,n[0]-3.001),q[:,1].clip(0,n[1]-3.001)],1); i=np.floor(q).astype(int); f=q-i; b=lambda t: np.stack([(1-t)**3,3*t**3-6*t*t+4,-3*t**3+3*t*t+3*t+1,t**3],1)/6; return i[:,0]+i[:,1]*n[0],b(f[:,0]),b(f[:,1])
def shift(B,K,nx):
    i,X,Y=B; out=0
    for a in range(4):
        for b in range(4): out=out+(Y[:,a]*X[:,b])[:,None]*K[i+a*nx+b]
    return out
class Cel:
    """A drawing that can be put where she is in any drawing near it, in the place the film gives it."""
    def __init__(s,F,k,j=None):
        s.F,s.k=F,k; s.j=j or carry.load(f'{F.name}_{k}'); s.rows=carry.curves(s.j); s.L=carry.Lines(F,k); z=np.load(f'fl/k/{F.name}_{k}.npz'); s.at,s.n,s.r=z['at'],z['n'],z['r']; s.K={int(b):v for b,v in zip(z['ks'],z['K'])}; s.K[k]=s.r*0; s.e={int(b):int(v) for b,v in zip(z['ks'],z['e'])}; s.e[k]=0; s.B=None
    def put(s,b,g=1.):
        K=s.K[b]+g*s.r
        def f(p):
            if s.B is None: s.B=basis(s.L.anchor(p),s.F.at,s.at,s.n)
            return shift(s.B,K,s.n[0])
        return carry.moved(s.j,s.rows,f)
def things(F,j): r,st.R=st.R,1.; m=st.maps(j,(int(F.at[0]),int(F.at[1]),F.shape[1],F.shape[0])); st.R=r; return m
def seen(F,j,px=1,bg=(190,170,150),box=None):
    q,o=st.frame(j); q,o=q/st.R*j['unit'],o/st.R; b=box or (0,0,F.shape[1],F.shape[0]); B=np.array([F.at[0]+b[0],F.at[1]+b[1],F.at[0]+b[2],F.at[1]+b[3]],float); return cv2.resize(render(j,q*px,tuple((B-np.tile(o,2))/q),bg),(round((b[2]-b[0])*px),round((b[3]-b[1])*px)))
def cut(data,cost):
    """The cheapest border between what must be taken (data > 0) and what must not (< 0). cost: of a border through a place."""
    h,w=data.shape; n=h*w; at=np.arange(n).reshape(h,w); e=[]; C=(cost*100).astype(int)+2
    for a,b,p,q in ((at[:,1:],at[:,:-1],C[:,1:],C[:,:-1]),(at[1:],at[:-1],C[1:],C[:-1])): v=(p+q).ravel(); e+=[(a.ravel(),b.ravel(),v),(b.ravel(),a.ravel(),v)]
    d=(data*100).astype(int).ravel(); i=np.arange(n); p,q=d>0,d<0; e+=[(np.full(p.sum(),n),i[p],d[p]),(i[q],np.full(q.sum(),n+1),-d[q])]; r,c,v=[np.concatenate(x) for x in zip(*e)]; G=csr_matrix((v.astype(np.int32),(r,c)),(n+2,n+2)); G.sum_duplicates(); f=maximum_flow(G,n,n+1,method='dinic').flow; R=(G-f); R.data=np.maximum(R.data,0); R.eliminate_zeros(); on=np.zeros(n+2,bool); on[breadth_first_order(R,n,return_predecessors=False)]=True; return on[:n].reshape(h,w)
def misfit(F,a,b,near=3):
    """Where the two drawings show different things."""
    A,B=things(F,a)[0],things(F,b)[0]; e=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*near+1,)*2); out=np.zeros(A.shape,np.uint8)
    for i in range(0,9): p,q=[(v==i).astype(np.uint8) for v in (A,B)]; out|=p&(1-cv2.dilate(q,e)); out|=q&(1-cv2.dilate(p,e))
    return cv2.morphologyEx(out,cv2.MORPH_OPEN,np.ones((2,2),np.uint8)),A,B
def fit(F,j,b):
    """How much a drawing differs from the film in a drawing's moment: the whole, and where."""
    s1=lambda v: cv2.GaussianBlur(v,(0,0),1.5); her=cv2.erode((things(F,j)[0]>0).astype(np.uint8),np.ones((3,3)))>0; d=cv2.absdiff(s1(seen(F,j)),s1(F.im[b])).max(2).astype(np.float32); d=np.where(her,np.minimum(d,90),0); return float(d.sum())/1000,d
def region(F,a,b,must=None,never=None,least=25,room=34,film=None):
    """The part of the film where the drawing b takes the place of a."""
    m,A,B=misfit(F,a,b); n,l,s,_=cv2.connectedComponentsWithStats(m); m=np.isin(l,[i for i in range(1,n) if s[i,4]>=least]).astype(np.uint8)
    if film is not None:
        n,l,s,_=cv2.connectedComponentsWithStats(m); e=cv2.dilate(film,np.ones((7,7),np.uint8))|((A==0)&(B>0)).astype(np.uint8); share=np.bincount(l.ravel(),(e>0).ravel(),n)/np.maximum(np.bincount(l.ravel(),minlength=n),1); m=np.isin(l,[i for i in range(1,n) if share[i]>.3]).astype(np.uint8)
    if must is not None: m|=must
    if never is not None: m&=1-never
    if not m.any(): return None,m
    p,q=[seen(F,j).astype(np.float32) for j in (a,b)]; d=cv2.blur(np.abs(p-q).max(2),(3,3))/60; grow=lambda v,r: cv2.dilate(v,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2)); far=grow(m,room)==0; y,x=np.nonzero(~far); w=np.s_[max(0,y.min()-1):y.max()+2,max(0,x.min()-1):x.max()+2]
    data=np.where(m[w]>0,50.,np.where(far[w]|(never[w]>0 if never is not None else False),-50.,-.004)); on=cut(data,np.minimum(d[w],4)+.03); full=np.zeros_like(m); full[w]=on; return full,m
def changed(F,cel,b,least=20.):
    """Where the film shows something else than the drawing carried there: what is new, and what is hidden by then."""
    H,W=F.shape; y,x=np.mgrid[0:H,0:W].astype(np.float32); p=np.stack([x.ravel(),y.ravel()],1)+F.at; q=basis(p,F.at,cel.at,cel.n); r=shift(q,cel.r,cel.n[0]).reshape(H,W,2).astype(np.float32); d=shift(q,cel.K[b],cel.n[0]).reshape(H,W,2).astype(np.float32); s1=lambda v: cv2.GaussianBlur(v,(0,0),1.2)
    e=cv2.absdiff(s1(carry.warp(F.im[cel.k],r)),s1(carry.warp(F.im[b],r+d))).max(2); her=things(F,cel.j)[0]>0; e=((cv2.blur(e.astype(np.float32),(3,3))>least)&her).astype(np.uint8); e=cv2.morphologyEx(e,cv2.MORPH_OPEN,np.ones((3,3),np.uint8)); out=np.zeros((H,W),np.uint8); y,x=np.nonzero(e); t=np.stack([x,y],1)+(r+d)[y,x]; t=np.rint(t).astype(int); t=t[(t[:,0]>=0)&(t[:,0]<W)&(t[:,1]>=0)&(t[:,1]<H)]; out[t[:,1],t[:,0]]=1; return cv2.morphologyEx(out,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
def outline(F,m):
    """A mask as an area with a smooth edge, in the pixels of the film."""
    v=cv2.GaussianBlur(np.pad(m.astype(np.float32),2),(0,0),1.); g=Polygon()
    for c in sorted((c[:,::-1]-2 for c in measure.find_contours(v,.5)),key=lambda c: -Polygon(c).area if len(c)>3 else 0):
        if len(c)>4: q=Polygon(c).buffer(0); g=g.symmetric_difference(q) if q.area>12 else g
    return affinity.translate(g.simplify(.15),*(F.at.astype(float)))
def areas(j): return [trace.ink.solid(st.cubics_(q[1])).buffer(0) for q in j['shapes']]
def clipped(j,g,where,among=(0,1,2,3)):
    """The shapes of a drawing inside an area (given in the film); shapes wholly inside stay as they are."""
    s,o=st.frame(j); s,o=s/st.R,o/st.R; w=affinity.affine_transform(where,[1/s,0,0,1/s,*(-o/s)]); u=j['unit']; out=[]; n=np.searchsorted(np.cumsum(j['layers']),np.arange(len(g)),side='right')
    from shapely.prepared import prep
    W=prep(w)
    for q,v,l in zip(j['shapes'],g,n):
        if l not in among or v.is_empty or not W.intersects(v): continue
        if W.contains(v): out.append((l,q)); continue
        r=v.intersection(w); r=unary_union([p for p in getattr(r,'geoms',[r]) if p.geom_type=='Polygon' and p.area*s*s>.12])
        if r.is_empty: continue
        rows=trace.ink.drawn(affinity.scale(r,1/u,1/u,origin=(0,0)))
        if rows: out+=[(l,[q[0],*z[1:]]) for z in trace.pack([[(0,0,0),rows]],u)]
    return out
def frames(j,to):
    """The shapes of a drawing in the units of another."""
    s,o=st.frame(j); S,O=st.frame(to); k=s/S; d=(o-O)/S; out=[]
    for q,rows in zip(j['shapes'],carry.curves(j)):
        t=[]; box=[]
        for p in rows:
            p=np.rint(p*k+d).astype(int); box.append(p); t.append(f'M{p[0,0]} {p[0,1]}c'); 
            if len(p)>1: t.append(' '.join(map(str,(p[1:]-np.vstack([p[:1],p[3:-1:3]]).repeat(3,0)).ravel().tolist())))
            t.append('z')
        p=np.vstack(box); out.append([q[0],''.join(t),*p.min(0).tolist(),*p.max(0).tolist()])
    return dict(to,layers=j['layers'],shapes=out)
BASE='#15161b'          # what lies under all of her: always first, or it shows along the seams
def joined(F,a,b,mask):
    """b inside the mask, a outside."""
    b=frames(b,a); w=outline(F,mask); x,y=F.at; H,W=F.shape; all_=Polygon([(x-90,y-90),(x+W+90,y-90),(x+W+90,y+H+90),(x-90,y+H+90)]); A=clipped(a,areas(a),all_.difference(w)); g=areas(b); B=clipped(b,g,w.buffer(1.2),(0,1))+clipped(b,g,w.buffer(.35),(2,3));          # colour goes on under the seam, or what lies below shines through it
    L=[[q for l,q in (*A,*B) if l==i] for i in range(4)]; L[0].sort(key=lambda q: q[0]!=BASE); return dict(a,layers=[len(v) for v in L],shapes=[q for v in L for q in v])
