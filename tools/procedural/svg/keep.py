"""keep.py FILM [STEPS]: every drawing of a film made from the few that are kept (out/masters_FILM.json) -> bent/kept/FILM_K.json. A kept drawing is carried to the place she is in; fingers, laces and whatever else the film changes come from the drawing made for that moment."""
import sys,os,json,time,re; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import warnings; warnings.filterwarnings('ignore')
import numpy as np,cv2,carry,join,trace,front,steady as st
from shapely.geometry import Point
from shapely.ops import unary_union
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
S={}
def init(name): cv2.setNumThreads(1); S['F']=carry.Film(name); S['c']={}
def cel(k):
    if k not in S['c']:
        if len(S['c'])>2: S['c'].pop(next(iter(S['c'])))
        S['c'][k]=join.Cel(S['F'],k)
    return S['c'][k]
DRIFT=12
def solve(P,V,lam=.002):
    """Knots of a smooth field that takes the points P by V: one for every DRIFT pixels, 0 where nothing is drawn of the film."""
    import scipy.sparse as sp; from scipy.sparse.linalg import splu
    at=np.floor(P.min(0)/DRIFT)*DRIFT-DRIFT; n=np.ceil((P.max(0)-at)/DRIFT).astype(int)+3; q=(P-at)/DRIFT; i=np.floor(q).astype(int); f=q-i; b=lambda t: np.stack([(1-t)**3,3*t**3-6*t*t+4,-3*t**3+3*t*t+3*t+1,t**3],1)/6; X,Y=b(f[:,0]),b(f[:,1]); r=np.repeat(np.arange(len(P)),16); c=(i[:,0]+i[:,1]*n[0])[:,None]+(np.arange(4)*n[0])[:,None].repeat(4,1).ravel()+np.tile(np.arange(4),4); w=(Y[:,:,None]*X[:,None,:]).reshape(len(P),16); B=sp.csr_matrix((w.ravel(),(r,c.ravel())),(len(P),n[0]*n[1])); d=lambda m: sp.diags([1.,-2.,1.],[0,1,2],(m-2,m)); R=sp.vstack([sp.kron(sp.eye(n[1]),d(n[0])),sp.kron(d(n[1]),sp.eye(n[0]))]); A=(B.T@B/len(P)*n[0]*n[1]+lam*R.T@R+1e-6*sp.eye(n[0]*n[1])).tocsc(); K=np.stack([splu(A).solve(B.T@V[:,k]/len(P)*n[0]*n[1]) for k in (0,1)],1); K[np.asarray(B.sum(0)).ravel()<1e-9]=0; return at,n,K,np.abs(B@K-V)
LAST=94                                          # from here on she sleeps: the page breathes for her
def when(F,b): return min(b,LAST) if F.name=='lie' else b
def placed(c,b,g):
    """The points of a kept drawing in a moment, in the film."""
    j=c.put(b,g); s,o=st.frame(j); s,o=s/st.R,o/st.R; return np.vstack([p for r in carry.curves(j) for p in r])*s+o
def drift(F,parts,b,g):
    """How the drawing of a moment goes on to the ones before and after it. parts: the kept drawings it is made of and where each of them shows."""
    out={}; G={i:g(i) for i in (b-1,b,b+1)}; H,W=F.shape
    for d in (-1,1):
        P,V=[],[]
        for c,m,h in parts:
            to=when(F,b+d)
            if to not in c.K: continue
            p=placed(c,b,G[b]*h); q=np.rint(p-F.at).astype(int); ok=(q[:,0]>=0)&(q[:,0]<W)&(q[:,1]>=0)&(q[:,1]<H); ok[ok]&=m[q[ok,1],q[ok,0]] if m is not None else True; P.append(p[ok]); V.append((placed(c,to,G[to]*h)-p)[ok])
        if not P or not sum(map(len,P)): continue
        at,n,K,e=solve(np.vstack(P),np.vstack(V)); out[d]=dict(at=at.tolist(),n=n.tolist(),k=np.rint(K*16).astype(int).ravel().tolist(),e=round(float(np.percentile(e,99)),2))
    return out
COAT=(4,5,6)
def firm(F,m,A,c,a,b,g):
    """The front of the jacket is never changed for the one of another drawing: where it is in a moment, as long as both show the jacket there."""
    h=front.FRONTS.get(m if F.name=='lie' else f'{F.name}_{m}')
    if not h: return None
    w=unary_union([front.whole(h)['wipe'].buffer(5),*[Point(q[0]).buffer(9) for q in h.get('buttons',())]]); out=np.zeros(F.shape,np.uint8)
    for q in front.cells(w): p=np.array(q.exterior.coords)[:,:2]; p=p+join.shift(join.basis(p,F.at,A.at,A.n),A.K[b]+g*A.r,A.n[0]); cv2.fillPoly(out,[np.rint(p-F.at).astype(np.int32)],1)
    return out&np.isin(join.things(F,a)[0],COAT).astype(np.uint8)&np.isin(join.things(F,c)[0],COAT).astype(np.uint8)
TURNS={'sit':(*range(0,12),17,18),'lie':(21,27,32,44,46,50,60)}                        # her head turns round here: all of it comes from the drawing made for the moment
INKS=('#1a2a54','#28427a','#54585c','#6084ba','#646a70','#a0a8b0','#c0c8ce','#c8d0d6','#dee4e8','#eaeef0')      # colours that only the pen has
def blue(F,j):
    s,o=st.frame(j); s,o=s/st.R,o/st.R; m=np.zeros(F.shape,np.uint8)
    for q in j['shapes']:
        if q[0] in INKS: cv2.fillPoly(m,[np.rint((p*s+o-F.at)*16).astype(np.int32) for p in st.curves(q[1])],1,shift=4)
    return cv2.dilate(m,np.ones((5,5),np.uint8))>0
PEN=24                                          # from here on she holds the pen: it and the hand round it come from one drawing
HAIR={'lie':(*range(0,54),*range(77,84)),'sit':range(10,33)}     # here her head hardly turns: all her hair stays the one of the kept drawing
def locks(F,a,c,b,never):
    if b not in HAIR.get(F.name,()) or b in TURNS.get(F.name,()): return never
    v=np.zeros(F.shape,np.uint8)
    for j in (a,c): v|=(join.things(F,j)[0]==1).astype(np.uint8)
    r=11 if F.name=='lie' and b>53 else 5; v=cv2.dilate(v,np.ones((r,r),np.uint8)); return v if never is None else v|never
def head(F,a,c,b):
    """Her hair, face and neck in either of two drawings, or the pen with the hand that holds it."""
    if F.name=='desk' and b>=PEN:
        v=np.zeros(F.shape,bool)
        for j in (a,c): t=join.things(F,j)[0]; pen=blue(F,j); n,l,_,_=cv2.connectedComponentsWithStats((pen|(t==3)).astype(np.uint8)); k=np.bincount(l[pen],minlength=n)>12; k[0]=False; v|=k[l]
        return cv2.dilate(v.astype(np.uint8),np.ones((5,5),np.uint8)) if v.any() else None
    if b not in TURNS.get(F.name,()): return None
    v=np.zeros(F.shape,bool)
    for j in (a,c): t=join.things(F,j)[0]; n,l,_,_=cv2.connectedComponentsWithStats(np.isin(t,(1,3)).astype(np.uint8)); v|=np.isin(l,np.unique(l[t==1]))&np.isin(t,(1,3))
    return cv2.dilate(v.astype(np.uint8),np.ones((5,5),np.uint8))
EARLY={('lie',78,b):1 for b in range(73,77)}     # while she falls the shoulder is not kept: background shows between it and the ponytail
SLEEVES={('lie',78):([[(585,535),(600,520),(625,528),(645,537),(662,549),(750,548),(772,549),(790,556),(835,560),(858,577),(868,597),(860,606),(835,603),(800,592),(780,592),(772,610),(740,620),(700,624),(640,626),(612,616),(592,578)],[(785,430),(805,430),(828,420),(850,412),(880,406),(903,411),(914,427),(910,442),(890,445),(850,443),(820,445),(800,438)]],
    [[(640,385),(700,395),(735,412),(752,440),(780,455),(860,462),(880,480),(870,505),(800,508),(780,520),(700,530),(680,525),(660,505),(650,485),(640,470),(600,452),(585,430),(610,400)],[(545,400),(560,405),(590,425),(640,440),(625,485),(600,500),(585,515),(577,528),(560,530),(540,515),(530,470)]]),
    ('lie',82):([],[[(550,420),(570,425),(600,440),(650,450),(635,490),(605,503),(590,518),(582,530),(565,532),(545,518),(536,480),(545,455)]]),
    ('desk',16):([],[[(1000,690),(1042,690),(1042,930),(990,930)]]),('desk',18):([],[[(1000,690),(1042,690),(1042,930),(990,930)]]),
    ('lie',54):([],[[(842,392),(868,405),(874,430),(876,470),(865,490),(835,498),(838,470),(845,445),(843,420)],[(906,392),(930,384),(955,376),(960,395),(958,430),(962,455),(972,455),(979,461),(981,470),(981,484),(972,492),(930,500),(905,505),(895,480),(893,440),(893,410)]])}     # the arms of a kept drawing, taken whole from bent/arms, and the body between them, never changed
GAP={('lie',b):[[(974,440),(1000,440),(998,500),(974,500)]] for b in (53,55,56,57,58)}     # the slit between the waist and the sleeve hardly changes in these
def moved(F,A,b,g,R):
    out=np.zeros(F.shape,np.uint8)
    for q in R: p=front.Polygon(q).segmentize(4).exterior.coords; p=np.array(p)[:,:2]; p=p+join.shift(join.basis(p,F.at,A.at,A.n),A.K[b]+g*A.r,A.n[0]); cv2.fillPoly(out,[np.rint(p-F.at).astype(np.int32)],1)
    return out
HANDS={('lie',46):[(600,650),(655,650),(655,712),(640,722),(585,722),(585,690)],('lie',47):[(580,680),(640,690),(632,722),(622,752),(596,752),(562,760),(562,715)],('lie',70):[(677,586),(686,576),(714,569),(750,585),(745,625),(675,628)],('lie',85):[(780,468),(788,455),(797,440),(808,429),(826,419.5),(842,421),(858,429),(866,440),(865,449),(857,453),(848,458),(846,470),(842,484),(828,486),(817,491),(814,503),(809,513),(803,519),(795,526),(788,533),(781,533),(777,528),(774,518),(768,506),(763,494),(762,482),(766,472),(776,466)],('lie',86):[(780,465),(788,452),(797,437),(808,426),(826,416.5),(842,418),(858,426),(866,437),(865,446),(857,450),(848,455),(846,467),(842,481),(828,483),(817,488),(814,500),(809,510),(803,516),(795,523),(788,530),(781,530),(777,525),(774,515),(768,503),(763,491),(762,479),(766,469),(776,463)]}   # a hand that comes whole from the drawing made for the moment: a seam would cut its fingers
WHOLE={('lie',88)}                               # better without anything from another drawing
def weight(n,b,last): return 1. if n!='lie' else float(np.clip((last-b)/6,0,1))
def one(job):
    step,m=job; F=S['F']; b=when(F,step); T=time.time(); last=LAST; A=cel(m); g=weight(F.name,b,last); a=A.put(b,g); part=0; own=m; near=sorted((i for i in F.keys if (F.name,step) not in WHOLE and i!=m and abs(i-b)<=(0 if b in F.keys else 2)),key=lambda i:(abs(i-b),i))[:3]; e0,_=join.fit(F,a,b); best=None; stiff=F.name=='desk' and b>=PEN
    for i in near:
        c=cel(i)
        if b in c.K: q=c.put(b,0. if stiff else g); e,_=join.fit(F,q,b); best=(e,i,c,q) if best is None or e<best[0]*.98 else best
    if best:
        e,own,c0,c=best; film=join.changed(F,A,b); face=head(F,a,c,b); never=locks(F,a,c,b,firm(F,m,A,c,a,b,g))
        if (F.name,m) in SLEEVES and b!=m:
            arms,body=SLEEVES[F.name,m]; arms,body=moved(F,A,b,g,arms),moved(F,A,b,g,body[:EARLY.get((F.name,m,b))]); body|=moved(F,A,b,g,GAP.get((F.name,b),[]))
            if arms.any(): c=json.load(open(f'bent/arms/{F.name}_{b}.json')); face=arms if face is None else arms|face
            never=body if never is None else body|never
        if (F.name,b) in HANDS and own==b:
            hand=np.zeros(F.shape,np.uint8); cv2.fillPoly(hand,[np.rint(np.array(HANDS[F.name,b])-F.at).astype(np.int32)],1); face=hand if face is None else face|hand
        mask,miss=join.region(F,a,c,film=film,must=face,never=never if face is None or never is None else never&(1-face))
        if mask is not None and mask.any():
            q=join.joined(F,a,c,mask)
            if face is not None or join.fit(F,q,b)[0]<e0+15: a=q; part=int(mask.sum())
    e1,_=join.fit(F,a,b); parts=[(A,None,1)]
    if part: parts=[(A,mask==0,1),(c0,mask>0,0 if stiff else 1)]
    a=dict(a,drift=drift(F,parts,b,lambda i: weight(F.name,i,last))); T=time.time()-T
    json.dump(a,open(f'bent/kept/{F.name}_{step}.json','w')); return step,m,own,part,round(e0),round(best[0]) if best else -1,round(e1),[v['e'] for v in a['drift'].values()],round(T,1)
if __name__=='__main__':
    name=sys.argv[1]; runs=json.load(open(f'out/masters_{name}.json')); want=[int(v) for v in sys.argv[2].split(',')] if len(sys.argv)>2 else None; jobs=[(b,k) for k,a,z in runs for b in range(a,z+1) if want is None or b in want]
    with ProcessPoolExecutor(4,mp_context=get_context('spawn'),initializer=init,initargs=(name,)) as P:
        for r in P.map(one,jobs): print(*r,flush=True)
