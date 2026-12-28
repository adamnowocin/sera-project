"""How a drawing moves through the drawings around it, read from the film the poses came from."""
import sys,os,json,re,glob,cv2,numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE); import flow, steady as st
from draw import render
SRC=os.environ.get('SERA_SRC','src'); FILM=dict(lie='nap',sit='sit',desk='desk')
def path(key): return next(p for p in (f'bent/{d}{key}.json' for d in ('held/','even/','')) if os.path.exists(p))
def load(key): return json.load(open(path(key)))
class Film:
    """The still moments of a film: one picture for each drawing."""
    def __init__(s,name):
        s.name=name; v,s.at=flow.frames(FILM[name]); s.hold=json.load(open(f'{SRC}/{name}.json'))['frames']; s.start=np.cumsum([0]+s.hold); s.im=[np.array(v[min(len(v)-1,a+min(1,h-1))]) for a,h in zip(s.start,s.hold)]; s.shape=s.im[0].shape[:2]; s.grey=[flow.grey(v) for v in s.im]; s.keys=sorted(int(re.search(r'_(\d+)\.json$',f)[1]) for f in glob.glob(f'bent/{name}_*.json')); s.boxes={}
    def maps(s,k,R=1):
        """The drawing in the pixels of the film: things, tones, lines."""
        r,st.R=st.R,float(R); m=st.maps(load(f'{s.name}_{k}'),(int(s.at[0]*R),int(s.at[1]*R),s.shape[1]*R,s.shape[0]*R)); st.R=r; return m
    def look(s,k):
        """The drawing itself on the film."""
        j=load(f'{s.name}_{k}'); q,o=st.frame(j); q,o=q/st.R*j['unit'],o/st.R; h,w=s.shape; m=lambda bg: cv2.resize(render(j,q*2,tuple((np.array([s.at[0],s.at[1],s.at[0]+w,s.at[1]+h])-np.tile(o,2))/q),bg),(w,h),interpolation=cv2.INTER_AREA).astype(np.float32); a,b=m((0,0,0)),m((255,255,255)); al=1-(b-a).mean(2,keepdims=True)/255; return (a+s.im[k]*(1-al)).clip(0,255).astype(np.uint8)
    def box(s,k):
        """Where she is in a drawing, or in the ones around it."""
        def one(i): j=load(f'{s.name}_{i}'); q,o=st.frame(j); return [*(o/st.R-s.at),*((o+np.array(j['size'])*j['unit']*q)/st.R-s.at)]
        near=[max([i for i in s.keys if i<=k] or s.keys[:1]),min([i for i in s.keys if i>=k] or s.keys[-1:])]; a=np.array([s.boxes.setdefault(i,one(i)) for i in near]); return [*a[:,:2].min(0),*a[:,2:].max(0)]
def G(a,s):
    n=max(1,int(s/3)); h,w=a.shape[:2]
    if n==1: return cv2.GaussianBlur(a,(0,0),s,borderType=cv2.BORDER_CONSTANT)
    H,W_=-(-h//n),-(-w//n); v=cv2.copyMakeBorder(a,0,H*n-h,0,W_*n-w,cv2.BORDER_CONSTANT); v=cv2.GaussianBlur(cv2.resize(v,(W_,H),interpolation=cv2.INTER_AREA),(0,0),s/n,borderType=cv2.BORDER_CONSTANT); return cv2.resize(v,(W_*n,H*n),interpolation=cv2.INTER_LINEAR)[:h,:w]
def even(D,w,sizes=(3.,8.,20.,45.,120.)):
    """A field known here and there (w), carried on to everywhere: close by where it is well known, from farther away where it is not."""
    out=None
    for s in reversed(sizes):
        n=G(w,s); v=np.dstack([G(D[...,i]*w,s) for i in (0,1)])/np.maximum(n,1e-6)[...,None]
        if out is None: out=v; continue
        a=np.clip(n/.12,0,1)[...,None]; out=out*(1-a)+v*a
    return out
GRID={}
def grid(h,w):
    if (h,w) not in GRID: y,x=np.mgrid[:h,:w].astype(np.float32); GRID[h,w]=x,y
    return GRID[h,w]
def warp(v,D,how=cv2.INTER_LINEAR): x,y=grid(*D.shape[:2]); return cv2.remap(v,x+D[...,0],y+D[...,1],how,borderMode=cv2.BORDER_REPLICATE)
def refined(ref,to,D,lim):
    """D, better by what still differs."""
    u=flow.dis().calc(ref,warp(to,D),None); m=np.hypot(u[...,0],u[...,1]); u=u*np.minimum(1,lim/np.maximum(m,1e-6))[...,None]; return warp(D,u)+u
def miss(soft,to,D): return cv2.blur(cv2.absdiff(soft,warp(to,D)).max(2),(5,5)).astype(np.float32)
RING=[(round(7*np.cos(a)),round(7*np.sin(a))) for a in np.arange(8)*np.pi/4]
def chosen(soft,to,D):
    """At the edge of an arm the movement of the arm and of what lies behind it meet; every place takes the one of its neighbours' that fits the picture."""
    best=miss(soft,to,D); out=D.copy(); first=best*.85
    for x,y in RING:
        E=np.roll(D,(y,x),(0,1)); e=miss(soft,to,E)+1.5; m=e<np.minimum(first,best); out[m]=E[m]; best=np.where(m,e,best)
    return np.dstack([cv2.medianBlur(out[...,i].astype(np.float32),5) for i in (0,1)]),np.minimum(best,miss(soft,to,out))
def carry(F,k,lo,hi,stop=1.,room=70):
    """For each drawing from lo to hi: where every place of her in drawing k is in the film then (a shift), and how well that is known. at k itself: how the drawing differs from the film. Everything as large as the film, worked out near her only."""
    thing,tone,line=F.maps(k); H,W=F.shape; near=[F.box(i) for i in range(lo,hi+1)]; x0,y0,x1,y1=[int(v) for v in (max(0,min(b[0] for b in near)-room),max(0,min(b[1] for b in near)-room),min(W,max(b[2] for b in near)+room),min(H,max(b[3] for b in near)+room))]; w=np.s_[y0:y1,x0:x1]; full=lambda v: np.pad(v,((y0,H-y1),(x0,W-x1))+((0,0),)*(v.ndim-2)).astype(np.float32); sh=(y1-y0,x1-x0); im,grey={},{}
    for i in range(lo,hi+1): im[i],grey[i]=F.im[i][w].copy(),F.grey[i][w].copy()
    her=cv2.erode((thing[w]>0).astype(np.uint8),np.ones((3,3)))>0; own=F.look(k)[w].copy(); g=flow.grey(own); tex=np.abs(cv2.Laplacian(cv2.GaussianBlur(g,(0,0),1.),cv2.CV_32F)); tex=(np.clip(cv2.GaussianBlur(tex,(0,0),2.)/3,.02,1)*her).astype(np.float32)
    r=np.zeros((*sh,2),np.float32); wide=(6.,12.,25.,60.,120.); s1=lambda v: cv2.GaussianBlur(v,(0,0),1.)
    for lim in (8.,5.,3.): r=refined(g,grey[k],r,lim); c=np.exp(-(cv2.blur(np.abs(s1(g).astype(np.float32)-s1(warp(grey[k],r))),(5,5))/14)**2); r=even(r,c*tex,wide)
    A=warp(im[k],r); gA=flow.grey(A); soft=s1(A); out={k:(full(r),full(her),full(r))}
    for d in (1,-1):
        D=r; b=k+d
        while lo<=b<=hi:
            to=s1(im[b]); D=D+warp(flow.dis().calc(grey[b-d],grey[b],None),D); D=refined(gA,grey[b],D,8.); D,e=chosen(soft,to,D); D=even(D,np.exp(-(e/14)**2)*tex); D=refined(gA,grey[b],D,3.); D,e=chosen(soft,to,D); c=np.exp(-(e/14)**2); raw=D; D=even(D,c*tex); out[b]=full(D),full(c*her),full(raw); b+=d
            if (c[thing[w]>0]<.4).mean()>stop: break
    return out,dict(thing=thing,tone=tone,line=line)
def curves(j):
    """The points of each shape of a drawing: the start of each row and three for each curve."""
    out=[]
    for q in j['shapes']:
        rows=[]
        for part in re.findall(r'M[^z]*z',q[1]):
            v=np.array(re.findall(r'-?\d+',part),float); w=v[2:].reshape(-1,3,2)
            rows.append(v[None,:2] if not len(w) else np.vstack([v[:2],(np.vstack([v[:2],v[:2]+np.cumsum(w[:,2],0)[:-1]])[:,None]+w).reshape(-1,2)]))
        out.append(rows)
    return out
def moved(j,rows,f):
    """The drawing with every point of its curves carried along; f: points of the film -> their shift."""
    s,o=st.frame(j); s,o=s/st.R,o/st.R; out=[]; n=[len(p) for r in rows for p in r]; P=np.vstack([p for r in rows for p in r]); P=np.rint(P+f(P*s+o)/s).astype(int); at=np.cumsum([0]+n); i=0
    for q,r in zip(j['shapes'],rows):
        t=[]; a=at[i]
        for _ in r:
            p=P[at[i]:at[i+1]]; i+=1; t.append(f'M{p[0,0]} {p[0,1]}c')
            if len(p)>1: b=np.vstack([p[:1],p[3:-1:3]]).repeat(3,0); t.append(' '.join(map(str,(p[1:]-b).ravel().tolist())))
            t.append('z')
        p=P[a:at[i]]; out.append([q[0],''.join(t),*p.min(0).tolist(),*p.max(0).tolist()])
    return dict(j,shapes=out)
def sampled(F,D):
    def f(p):
        n=len(p); q=np.pad(p-F.at,((0,-n%1000),(0,0))).astype(np.float32).reshape(-1,1000,2); return np.dstack([cv2.remap(D[...,i],q[...,0],q[...,1],cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE) for i in (0,1)]).reshape(-1,2)[:n]
    return f

STEP=8                                           # the movement is kept at every eighth pixel of the film, and is smooth between
class Lines:
    """The middles of the lines of a drawing: a line goes where its middle goes, so it keeps its width."""
    def __init__(s,F,k,R=3):
        t,_,l=F.maps(k,R); on=l>0; bone=skeletonize(on); s.R=R; s.on=on; s.her=t>0
        _,lab=cv2.distanceTransformWithLabels((~bone).astype(np.uint8),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL); y,x=np.nonzero(bone); at=np.zeros((lab.max()+1,2),np.float32); at[lab[y,x]]=np.stack([x,y],1); s.near=at[lab]; s.near_on=cv2.dilate(on.astype(np.uint8),np.ones((3,3)))>0
        q=np.unique((np.stack([x,y],1)//R),axis=0); s.mid=(q+.0).astype(np.float32); s.at=F.at.astype(np.float32); s.tree=cKDTree(s.mid); s.pairs=s.tree.query_pairs(9.,output_type='ndarray')
    def anchor(s,p):
        """p: points of the film -> for each the point whose way it goes: the middle of the line it belongs to, or itself."""
        q=(p-s.at)*s.R; i=np.rint(q).astype(int); h,w=s.on.shape; i=np.stack([i[:,0].clip(0,w-1),i[:,1].clip(0,h-1)],1); on=s.near_on[i[:,1],i[:,0]]; m=s.near[i[:,1],i[:,0]]; far=np.hypot(*(m-q).T)>4.5*s.R; return np.where((on&~far)[:,None],m/s.R+s.at,p)
def pick(v,p): i=np.rint(p).astype(int); return v[i[:,1].clip(0,v.shape[0]-1),i[:,0].clip(0,v.shape[1]-1)]
class Grid:
    """A smooth movement (cubic B-spline) that goes through the middles of the lines and follows the rest loosely."""
    def __init__(s,F,k,L,m):
        t=m['thing']>0; y,x=np.nonzero(t); s.x0,s.y0=x.min()-STEP,y.min()-STEP; s.n=int(np.ceil((x.max()-s.x0)/STEP))+4,int(np.ceil((y.max()-s.y0)/STEP))+4; s.at=F.at; s.L=L; z=np.zeros_like(t); z[2::4,2::4]=1; y,x=np.nonzero(z&t); s.flat=np.stack([x,y],1).astype(np.float32); s.A=s.basis(L.mid+F.at),s.basis(s.flat+F.at); nx,ny=s.n
        d2=lambda n: sp.diags([1.,-2.,1.],[0,1,2],(n-2,n)); s.C=(sp.kron(sp.eye(ny),d2(nx)).T@sp.kron(sp.eye(ny),d2(nx))+sp.kron(d2(ny),sp.eye(nx)).T@sp.kron(d2(ny),sp.eye(nx))).tocsc()
        s.u,s.v=L.pairs.T; s.g=np.exp(-((L.mid[s.u]-L.mid[s.v])**2).sum(1)/2/4.**2)
    def basis(s,p):
        q=(p-s.at-(s.x0,s.y0))/STEP; q=np.stack([q[:,0].clip(0,s.n[0]-3.001),q[:,1].clip(0,s.n[1]-3.001)],1); i=np.floor(q).astype(int); f=q-i; b=lambda t: np.stack([(1-t)**3,3*t**3-6*t*t+4,-3*t**3+3*t*t+3*t+1,t**3],1)/6; X,Y=b(f[:,0]),b(f[:,1]); r=np.arange(len(p)).repeat(16); c=((i[:,1,None,None]+np.arange(4)[None,:,None])*s.n[0]+i[:,0,None,None]+np.arange(4)[None,None]).ravel(); return sp.csr_matrix(((Y[:,:,None]*X[:,None]).ravel(),(r,c)),(len(p),s.n[0]*s.n[1]))
    def fit(s,D,c,raw,r):
        """The knots of the movement; D: a field, c: how well it is known, raw: as it was read, r: how the drawing differs from the film."""
        L=s.L; w=pick(c,L.mid)+.02; v=pick(raw,L.mid); n=len(v)
        for tau in (6.,3.,2.):                   # each middle takes what most of its line does
            g=s.g*np.exp(-((v[s.u]-v[s.v])**2).sum(1)/2/tau**2); a=np.bincount(s.u,g*w[s.v],n)+np.bincount(s.v,g*w[s.u],n)+w; v=np.stack([(np.bincount(s.u,g*w[s.v]*v[s.v,i],n)+np.bincount(s.v,g*w[s.u]*v[s.u,i],n)+w*v[:,i])/a for i in (0,1)],1); w=np.maximum(w,.6*a/(a+2))
        A,B=s.A; wb=.03*pick(c,s.flat)+.002; N=(A.T@A.multiply(w[:,None])+B.T@B.multiply(wb[:,None])+.02*s.C+1e-6*sp.eye(A.shape[1])).tocsc(); f=v-pick(r,L.mid); g=pick(D-r,s.flat); R=np.stack([A.T@(w*f[:,i])+B.T@(wb*g[:,i]) for i in (0,1)],1); return splu(N).solve(R)
