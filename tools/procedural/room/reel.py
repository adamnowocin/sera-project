"""The sofa scenes straight from the film: every drawing is a patch around Sera that holds the sofa under her as well, so she is cut out only where the green screen was behind her.
Usage: python3 reel.py PICTURE OUT_DIR NAME=WORK_DIR ...   (after film.py draw and cutout.py; PICTURE: the painted room). Writes OUT_DIR/NAME.js, OUT_DIR/sofa.png (the empty sofa in the room) and OUT_DIR/look_NAME.png
The page draws a patch over the empty sofa of the same film: at the rim of a patch both are equal, so the rim cannot be seen."""
import json, os, sys
from multiprocessing import get_context
import cv2, numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE); PIC,OUT = sys.argv[1:3]; WORK = dict(a.split('=') for a in sys.argv[3:])
from green import key, crisp, webp
import walk

Q,K,SLOW = 2,1.5,14                               # pixels of the page per pixel of the room, of a patch per pixel of the film; the drawings she breathes in
FILMS = dict(sit=(1.9,695.49,275),lie=(2.18,760.38,362))  # as in set.js: pixels of the film per pixel of the room, corner of the film
LIGHT = .62                                       # how much of the light of the painted room lies on the sofa of the film
G = lambda a,s: cv2.GaussianBlur(a,(0,0),s)
disc = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
P = lambda n,*p: os.path.join(WORK[n],*p)

def place(n):
    """From the film to the page's picture of the room."""
    q,X,Y = FILMS[n]; s = Q/q; return np.float32([[s,0,(X+.5/q)*Q-.5],[0,s,(Y+.5/q)*Q-.5]])
to_room = lambda a,n: cv2.warpAffine(a,place(n),(1920*Q,1080*Q),flags=cv2.INTER_CUBIC)
to_film = lambda a,n: cv2.warpAffine(a,place(n),(1920,1080),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)

def light():
    """Soft light and shade of the painted sofa, as a factor for the sofa of the film."""
    n = next(iter(WORK)); room = cv2.imread(PIC).astype(np.float32); a,c = key(cv2.imread(P(n,'../'+PLATE[n]))); a = cv2.erode(to_room(a,n).clip(0,1),disc(7)); c = to_room(c,n).clip(1,255)
    calm = a*(cv2.erode(c.max(-1),disc(3))>62)*(cv2.erode(room.max(-1),disc(3))>42); f = lambda q: np.dstack([G(q[...,i]*calm,26) for i in range(3)]); w = G(calm,26)[...,None]+1e-3
    r = (f(room)/w+2)/(f(c)/w+2); far = G(a,40)[...,None]; return 1+(np.clip(r,.5,1.5)-1)*LIGHT*np.clip(far*4,0,1)

PLATE = dict(sit='sit_plate.png',lie='nap_plate.png')
def lit(c, L, her=0): return c*(1+(L-1)*(1-her)[...,None]) if np.ndim(her) else c*L

# Drawings whose first frame had the gaps by her arms painted white: the floor under her there, and white lines too narrow for the rule (see gaps in walk.py).
OPEN = dict(sit={0:(855,1010,[-161.5,-553,2.5,-1,-162.3,-537],[-162.3,-537,1.8,-1,-163.8,-524],[-163.8,-524,1.8,-1,-166,-511],[83.4,-535,2,-1,85.6,-525],[85.6,-525,2,-1,88,-511]),1:(853,1009,[-152.3,-556,2,-1,-153,-546],[89.5,-556,2.2,-1,90.5,-548],[58.6,-703,1.6,-1,59.8,-696],[56.8,-700,1.6,-1,57.3,-693],[59.8,-696,1.5,-1,62.5,-672]),2:(848,1005)})
TALL = 578                                        # pixels of the film in a metre of her

def opened(im, base, at):
    """The sofa and the green in place of the white between her arms and her body (see gaps in walk.py)."""
    k = walk.METRE/TALL; f = im.astype(np.float32); green = np.median(base[20:60,20:200].reshape(-1,3),0).astype(np.float32); s = np.broadcast_to(green,f.shape).astype(np.float32); bare = G(np.abs(f-base).max(-1),1)<7; f = np.where(bare[...,None],s,f)
    b = cv2.resize(f,None,fx=k,fy=k,interpolation=cv2.INTER_CUBIC); g = walk.gaps(b,cv2.resize(s,(b.shape[1],b.shape[0])),(-at[0]*k,-at[1]*k),at[2:],ringed=.7); g = (cv2.resize(g.astype(np.float32),(im.shape[1],im.shape[0]),interpolation=cv2.INTER_AREA)>.5).astype(np.uint8)
    a,c = walk.cut(np.ones(g.shape,np.float32),im.astype(np.float32),im.astype(np.float32),g); near = cv2.dilate(g,disc(4))[...,None]>0; a = a[...,None]; return np.where(near,c*a+base.astype(np.float32)*(1-a),im).round().clip(0,255).astype(np.uint8)

def task(q):
    cv2.setNumThreads(1); n,j,last = q; im = cv2.imread(P(n,'drawings',f'{j:03d}.png')); base = cv2.imread(P(n,'../'+PLATE[n])); im = opened(im,base,OPEN[n][j]) if j in OPEN.get(n,{}) else im; L = np.load(os.path.join(OUT,n+'.npy')); clip = json.load(open(P(n,'clip.json')))[j]
    her = np.full(im.shape[:2],255,np.uint8)
    cv2.fillPoly(her,[np.round((np.array(c).reshape(-1,2))*16).astype(np.int32) for c in clip],0,cv2.LINE_AA,4); her = np.clip(G(cv2.erode(her,disc(1)).astype(np.float32)/255,.8),0,1)
    a,c = key(im); d = G(np.abs(im.astype(np.float32)-base).max(-1),1.4); z = cv2.morphologyEx((d>6).astype(np.uint8),cv2.MORPH_OPEN,disc(1)); z = cv2.morphologyEx(z,cv2.MORPH_CLOSE,disc(12)); m,l,s,_ = cv2.connectedComponentsWithStats(z); z = np.r_[False,s[1:,4]>700][l].astype(np.uint8)
    z = np.clip(G(cv2.dilate(z,disc(13)).astype(np.float32),4.5)*1.1-.05,0,1); y,x = np.where(z>.004); x0,y0,x1,y1 = [int(v)//4*4 for v in (x.min(),y.min(),x.max()+4,y.max()+4)]; x1,y1 = min(x1,1920),min(y1,1080)
    body = her*(cv2.dilate((d>6).astype(np.uint8),disc(2))>0); c = lit(c,L,body); rim = 8; X0,Y0,X1,Y1 = max(x0-rim,0),max(y0-rim,0),min(x1+rim,1920),min(y1+rim,1080)
    # Where nothing is left of a pixel its colour comes from beside it, or the enlarging would draw the green in.
    solid = (a>.5).astype(np.float32)[...,None]; near = np.dstack([G(c[...,i]*solid[...,0],2.2) for i in range(3)])/(G(solid[...,0],2.2)[...,None]+1e-3); c = np.where(a[...,None]>.12,c,near)
    cut = lambda q: q[Y0:Y1,X0:X1]; big = crisp(np.dstack([cut(c),cut(a)*255]).astype(np.float32),K); o = [round((y0-Y0)*K),round((x0-X0)*K)]; h,w = round((y1-y0)*K),round((x1-x0)*K); big = big[o[0]:o[0]+h,o[1]:o[1]+w].round().astype(np.uint8)
    soft = cv2.resize(z[y0:y1,x0:x1],None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA); mask = np.zeros((*soft.shape,4),np.uint8); mask[...,3] = (soft*255).round()
    r = dict(box=[x0,y0,x1,y1],image=webp(big,86),rim=webp(mask,80))
    if last: m = np.zeros((h,w,4),np.uint8); m[...,3] = (cv2.resize(body[y0:y1,x0:x1],(w,h),interpolation=cv2.INTER_LINEAR)*255).round(); r['her'] = webp(m,70)
    return r

def main():
    os.makedirs(OUT,exist_ok=True); L = light(); names = list(WORK); room = cv2.imread(PIC).astype(np.float32); sofas = []
    for n in names: np.save(os.path.join(OUT,n+'.npy'),to_film(L.astype(np.float32),n))
    # The empty sofa in the room, and the room without it: beside its outline, which is all that ever shows.
    n = names[0]; a,c = key(cv2.imread(P(n,'../'+PLATE[n]))); c = lit(c,np.load(os.path.join(OUT,n+'.npy'))); y,x = np.where(a>.02); x0,y0,x1,y1 = x.min()-4,y.min()-4,x.max()+5,y.max()+5; big = crisp(np.dstack([c,a*255])[max(y0,0):y1,max(x0,0):x1].astype(np.float32),K)
    q,X,Y = FILMS[n]; s = Q/q/K; M = np.float32([[s,0,((X+max(x0,0)/q)*Q)+s/2-.5],[0,s,((Y+max(y0,0)/q)*Q)+s/2-.5]]); A = cv2.warpAffine(big,M,(1920*Q,1080*Q),flags=cv2.INTER_AREA if s<1 else cv2.INTER_CUBIC); a = A[...,3:].clip(0,255)/255
    old = cv2.dilate((a[...,0]>.02).astype(np.uint8),disc(7)); feet = np.zeros_like(old); inner = old.copy(); idx = cv2.distanceTransformWithLabels(old,cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)[1]; free = np.where(old==0); at = np.zeros((idx.max()+1,2),int); at[idx[free]] = np.stack(free,1); bare = room[at[idx][...,0],at[idx][...,1]]
    bare = np.where(old[...,None]>0,bare,room); full = bare*(1-a)+A[...,:3]*a; cv2.imwrite(os.path.join(OUT,'bare.png'),bare.round().clip(0,255).astype(np.uint8)); cv2.imwrite(os.path.join(OUT,'sofa.png'),full.round().clip(0,255).astype(np.uint8)); cv2.imwrite(os.path.join(OUT,'alone.png'),big.round().clip(0,255).astype(np.uint8)); json.dump([int(max(x0,0)),int(max(y0,0)),int(x1),int(y1)],open(os.path.join(OUT,'alone.json'),'w'))
    for n in names:
        N = len(json.load(open(P(n,'plan.json')))['drawings']); todo = [int(v) for v in os.environ['ONLY'].split(',')] if os.environ.get('ONLY') else range(N)
        with get_context('spawn').Pool(4) as p: R = p.map(task,[(n,j,n=='lie' and j>=N-SLOW) for j in todo],chunksize=2)
        head = dict(scale=K,frames=json.load(open(P(n,'plan.json')))['head']['frames'],soles=json.load(open(P(n,'soles.json'))),box=[r['box'] for r in R],image=[r['image'] for r in R],rim=[r['rim'] for r in R],her=[r.get('her',0) for r in R])
        open(os.path.join(OUT,n+'.js'),'w').write(f'window.{n.upper()}='+json.dumps(head,separators=(',',':'))); print(n,len(R),'patches',round(sum(len(r['image'])+len(r['rim'])+len(r.get('her','')) for r in R)/1e6,2),'MB')

if __name__=='__main__': main()
