# Layout sketches in the room's own perspective: metres, eye 2 m high, 6.4 m from the back wall
import cv2,numpy as np
G=(106,195,89)  # BGR of the flat green
class V:
    def __init__(s,k,cx,top,w,h): s.k,s.ox,s.oy=k,cx-w/2/k,top; s.im=np.full((h*2,w*2,3),G,np.uint8)
    def p(s,q):
        x,y,z=q; f=1600/(6.4-z); return np.array([(960+x*f-s.ox)*s.k,(190+(2-y)*f-s.oy)*s.k])*2
    def poly(s,P,c,edge=(40,30,25)):
        q=np.round([s.p(v) for v in P]).astype(np.int32); cv2.fillPoly(s.im,[q],c,cv2.LINE_AA); cv2.polylines(s.im,[q],True,edge,6,cv2.LINE_AA)
    def box(s,x0,x1,y0,y1,z0,z1,c):
        d=lambda f:tuple(int(min(255,v*f)) for v in c)
        if x1<0: s.poly([(x1,y0,z0),(x1,y0,z1),(x1,y1,z1),(x1,y1,z0)],d(.8))
        if x0>0: s.poly([(x0,y0,z0),(x0,y0,z1),(x0,y1,z1),(x0,y1,z0)],d(.8))
        if y1<2: s.poly([(x0,y1,z0),(x1,y1,z0),(x1,y1,z1),(x0,y1,z1)],d(1.18))
        s.poly([(x0,y0,z1),(x1,y0,z1),(x1,y1,z1),(x0,y1,z1)],c)
    def limb(s,A,B,ra,rb,c,edge=(40,30,25)):
        for grow,col in ((5,edge),(0,c)):
            a,b=s.p(A),s.p(B); fa=1600/(6.4-A[2])*s.k*2; fb=1600/(6.4-B[2])*s.k*2; r0,r1=ra*fa+grow,rb*fb+grow; d=b-a; L=np.hypot(*d)+1e-6; n=np.array([-d[1],d[0]])/L
            cv2.fillPoly(s.im,[np.round([a+n*r0,b+n*r1,b-n*r1,a-n*r0]).astype(np.int32)],col,cv2.LINE_AA)
            for c0,r in ((a,r0),(b,r1)): cv2.circle(s.im,tuple(np.round(c0).astype(int).tolist()),int(r),col,-1,cv2.LINE_AA)
    def out(s,f): cv2.imwrite(f,cv2.resize(s.im,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA))
NAVY,SHADE=(112,80,58),(96,66,48); CREAM,SKIRT,LEG,BOOT,HAIR,SKIN=(212,234,245),(70,45,36),(50,58,74),(38,36,36),(80,56,44),(190,214,250)
X=.82
def soft(v,P,c,r=.05,edge=(40,30,25)):
    # a flat shape with rounded corners
    q=np.round([v.p(p) for p in P]).astype(np.int32); m=np.zeros(v.im.shape[:2],np.uint8); cv2.fillPoly(m,[q],255); n=int(r*1600/5.4*v.k*2)|1
    m=cv2.morphologyEx(m,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n*2+1,n*2+1))); k,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(v.im,k,-1,c,-1,cv2.LINE_AA); cv2.drawContours(v.im,k,-1,edge,6,cv2.LINE_AA)
def sofa(v,pillow=True):
    x0,x1=X-1.05,X+1.05; f=lambda a,b,y0,y1,z:[(a,y0,z),(b,y0,z),(b,y1,z),(a,y1,z)]; t=lambda a,b,y,z0,z1:[(a,y,z0),(b,y,z0),(b,y,z1),(a,y,z1)]
    for a in (x0+.03,x1-.13): v.box(a,a+.10,0,.05,.8,.9,(45,55,80))
    for a,b in ((x0+.14,X+.0),(X+.0,x1-.14)): soft(v,f(a,b,.30,.85,.28),NAVY,.07)
    v.poly([(x1-.18,.40,.25),(x1-.18,.40,.93),(x1-.18,.61,.93),(x1-.18,.61,.10)],(80,56,40)); v.poly([(x0+.18,.40,.25),(x0+.18,.40,.93),(x0+.18,.61,.93),(x0+.18,.61,.10)],(80,56,40))
    v.poly(f(x0+.18,x1-.18,.05,.27,.93),SHADE)
    for a,b in ((x0+.18,X),(X,x1-.18)): v.poly(t(a,b,.44,.28,.95),(136,102,76)); v.poly(f(a,b,.26,.44,.95),NAVY)
    for a,b in ((x0,x0+.18),(x1-.18,x1)): v.poly(t(a,b,.61,.10,.93),(128,94,70)); soft(v,f(a,b,.05,.62,.93),SHADE,.03)
    if pillow: soft(v,[(x0+.12,.70,.55),(x0+.46,.86,.42),(x0+.62,.52,.50),(x0+.28,.42,.68)],(130,96,72),.03)
view=lambda: V(2.18,960+X*293.6,362,1920,1080)
v=view(); sofa(v); v.out('in/g_sofa.png')
v=view(); sofa(v)
# sitting in three-quarter view to the left, both hands at the lace of the nearer-left boot
H=X-.05
def leg(hx,hz,kx,kz,ax,az):
    v.limb((hx,.53,hz),(kx,.53,kz),.085,.065,LEG); v.limb((kx,.52,kz),(ax,.13,az),.06,.045,LEG); v.limb((ax,.26,az),(ax,.07,az),.06,.055,BOOT); v.limb((ax,.05,az),(ax-.11,.04,az+.16),.05,.045,BOOT)
leg(H+.09,.72,H-.10,1.08,H-.12,1.16); leg(H-.13,.64,H-.36,1.02,H-.42,1.18)
v.limb((H-.02,.55,.62),(H-.12,.57,.84),.17,.14,SKIRT); v.limb((H,.60,.62),(H-.12,.96,.90),.15,.12,CREAM)
v.limb((H-.08,1.18,.92),(H+.04,.86,.80),.05,.03,HAIR); v.limb((H-.20,1.08,1.02),(H-.19,1.15,1.0),.09,.10,HAIR); v.limb((H-.24,1.05,1.09),(H-.24,1.08,1.09),.06,.06,SKIN)
v.limb((H-.26,.92,.96),(H-.40,.66,1.12),.055,.045,CREAM); v.limb((H-.40,.66,1.12),(H-.48,.40,1.24),.045,.035,CREAM); v.limb((H-.48,.38,1.24),(H-.47,.29,1.26),.03,.025,SKIN)
v.limb((H+.02,.92,.90),(H-.08,.66,1.12),.055,.045,CREAM); v.limb((H-.08,.66,1.12),(H-.32,.40,1.26),.045,.035,CREAM); v.limb((H-.34,.38,1.26),(H-.39,.29,1.27),.03,.025,SKIN); v.out('in/g_sit.png')
v=view(); sofa(v)
# lying: head on the left arm rest side, near knee bent
L=X-.72; v.limb((L+.72,.54,.45),(L+1.05,.80,.42),.085,.06,LEG); v.limb((L+1.05,.80,.42),(L+1.32,.50,.42),.06,.04,LEG); v.limb((L+1.32,.48,.42),(L+1.44,.47,.44),.04,.035,LEG)
v.limb((L+.72,.53,.66),(L+1.12,.51,.68),.085,.06,LEG); v.limb((L+1.12,.51,.68),(L+1.50,.49,.66),.06,.04,LEG); v.limb((L+1.50,.49,.66),(L+1.54,.58,.64),.04,.035,LEG)
v.limb((L+.25,.60,.58),(L+.62,.55,.58),.14,.14,CREAM); v.limb((L+.62,.55,.58),(L+.86,.55,.58),.14,.17,SKIRT)
v.limb((L+.02,.72,.58),(L-.01,.74,.58),.105,.105,HAIR); v.limb((L+.05,.73,.62),(L+.05,.74,.62),.07,.07,SKIN)
v.limb((L+.24,.66,.50),(L+.16,.92,.55),.055,.045,CREAM); v.limb((L+.16,.92,.55),(L+.02,.80,.68),.045,.035,CREAM); v.limb((L+.01,.79,.69),(L-.06,.75,.69),.03,.025,SKIN)
v.limb((L+.24,.60,.74),(L+.44,.52,.82),.055,.045,CREAM); v.limb((L+.44,.52,.82),(L+.62,.66,.70),.045,.035,CREAM); v.limb((L+.63,.67,.70),(L+.70,.68,.68),.03,.025,SKIN)

for bx,bz in ((X-.78,1.12),(X-.60,1.16)): v.limb((bx,.26,bz),(bx,.07,bz),.055,.055,BOOT); v.limb((bx,.05,bz),(bx-.11,.04,bz+.12),.05,.045,BOOT)
v.out('in/g_lie.png')
# desk: flat magenta top, near drawers and far panel; chair; Sera from the side, writing
M=(190,60,205); C=-1.5; W=(60,95,150)
v=V(3.85,330,385,2048,2048)
v.box(-2.56,-1.88,0,.70,.76,.80,M)
v.box(C-.2,C+.2,.40,.45,1.2,1.6,W); v.box(C+.17,C+.21,.45,.9,1.2,1.6,W)
for x in (C-.18,C+.18):
    for z in (1.22,1.58): v.limb((x,.4,z),(x,.02,z),.018,.018,W)
for z in (1.3,1.5):
    v.limb((C+.02,.53,z),(C-.40,.54,z),.085,.065,LEG); v.limb((C-.40,.54,z),(C-.36,.12,z),.06,.045,LEG); v.limb((C-.36,.26,z),(C-.36,.07,z),.06,.055,BOOT); v.limb((C-.36,.05,z),(C-.52,.04,z),.05,.045,BOOT)
v.limb((C+.04,.55,1.4),(C-.16,.57,1.4),.16,.13,SKIRT)
v.box(-2.56,-1.88,0,.70,1.64,2.04,M); v.box(-2.58,-1.85,.70,.74,.74,2.07,M)
v.limb((C+.02,.62,1.4),(C-.06,1.0,1.4),.13,.115,CREAM); v.limb((C+.0,1.28,1.36),(C+.13,.84,1.36),.05,.03,HAIR)
v.limb((C-.12,1.18,1.4),(C-.10,1.24,1.4),.09,.105,HAIR); v.limb((C-.18,1.15,1.42),(C-.18,1.18,1.42),.055,.06,SKIN)
v.limb((C-.05,.98,1.55),(C-.10,.80,1.60),.055,.045,CREAM); v.limb((C-.10,.80,1.60),(C-.40,.80,1.52),.045,.035,CREAM); v.limb((C-.43,.79,1.51),(C-.50,.78,1.5),.03,.025,SKIN); v.out('in/g_desk.png')
q=[cv2.imread('in/g_%s.png'%n) for n in ('sofa','sit','lie','desk')]; q=[cv2.resize(a,(960,540) if a.shape[1]==1920 else (540,540),interpolation=cv2.INTER_AREA) for a in q]; e=np.zeros((540,420,3),np.uint8); cv2.imwrite('v.png',np.vstack([np.hstack(q[:2]),np.hstack([q[2],q[3],e])]))
