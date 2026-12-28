"""What to leave out of every drawing of a scene: the sofa or the chair of the film, so the painted room shows instead. Sera herself is not cut anywhere, and nothing is cut where only the green screen was behind her.
Usage: python3 cutout.py WORK_DIR sofa|chair   writes clip.json (outlines of the furniture) or, for the chair, her/*.png (where she is), and soles.json (x, y and half the width of what touches the floor)"""
import base64, json, os, sys
from multiprocessing import get_context
import cv2, numpy as np
from scipy import ndimage as ni
sys.dont_write_bytecode = True
FULL = sys.argv[:]; W,KIND = FULL[1:3]; ONLY = [0,*map(int,sys.argv[3:])]; sys.argv = [sys.argv[0],W]
import film
from film import P, N, scene, disc, lab

# The desk scene is filmed twice, the second time from closer: her hem and her back, and the box the paper lies in.
NAME = os.path.basename(os.path.normpath(W)); DESK = NAME=='desk'; PAPER = (400,520,730,700) if DESK else (480,450,830,590)

# Below this line of the film is the floor in front of the furniture.
FLOOR = dict(sit=968,nap=922,desk=1187,write=1171)[NAME]

# The middle of the head in every drawing, held where near.py gives none, and how far the hair reaches from it.
def middle(q): h,w = cv2.imdecode(np.frombuffer(base64.b64decode(q[2]),np.uint8),cv2.IMREAD_UNCHANGED).shape[:2]; return q[0]+w//4,q[1]+h//4
HEAD = json.load(open(P('near.json')))['at']; HEAD = [middle(q) if q else None for q in HEAD]; HEAD = [next(q for q in HEAD[j::-1]+HEAD[j:] if q) for j in range(N)]; HAIR = 330 if NAME in ('desk','write') else 260

def thing(im):
    """Colours of the sofa, or of the chair below her jacket and behind her back."""
    b,g,r = [im[...,i].astype(int) for i in range(3)]
    if KIND=='sofa': return (b-r>36)&(b>84)
    y,x = np.indices(b.shape); s = b.shape[0]/1440; hem,back = (865,1005) if DESK else (800,1195)
    return (r-b>48)&(r>98)&(b<128)&(g<r-22)&((y>hem*s)|(x>back*s))

def bare(her, im, base, solid):
    """The rim of her without wood: her skirt throws a shade on the seat, which thing() does not take for the chair, and the lines of the chair end at her."""
    wood = lambda q,t: (q[...,2].astype(int)-q[...,0]>t)&(q[...,0]<128)&(q[...,1].astype(int)<q[...,2]-6)&(q[...,2]>q[...,0]*1.55)
    chair = cv2.dilate(cv2.morphologyEx(wood(base,30).astype(np.uint8),cv2.MORPH_CLOSE,disc(4)),disc(3))>0; rest = wood(im,27)&chair; off = (her==0)&(solid>0)
    same = cv2.morphologyEx((wood(im,48)&wood(base,48)&(np.abs(im.astype(int)-base).max(-1)<16)).astype(np.uint8),cv2.MORPH_OPEN,disc(1))>0; off |= same&(her>0)
    # Between her legs and in the loops of her laces the wood is only a few pixels wide.
    low = np.indices(her.shape)[0]>930; off |= low&chair&(her>0)&(im[...,2]>116)&(im[...,2]<205)&(im[...,2].astype(int)-im[...,0]>30)
    for _ in range(9): off |= (cv2.dilate(off.astype(np.uint8),disc(1))>0)&rest&(her>0)
    q = (her>0)&~off; ends = q&(cv2.morphologyEx(q.astype(np.uint8),cv2.MORPH_OPEN,disc(3))==0)&chair&(cv2.dilate((base.max(-1)<75).astype(np.uint8),disc(2))>0)&(cv2.dilate(off.astype(np.uint8),disc(3))>0)
    return (q&~ends).astype(np.uint8)

def outline(j):
    cv2.setNumThreads(1); im = cv2.GaussianBlur(scene.draw(j),(0,0),.6); base = film.still(); empty = film.screen(lab(im)); diff = np.abs(im.astype(int)-base).max(-1); T = thing(im)
    # A piece of the furniture, not a spot on her skirt of the same colour: much of it looks as it does in the empty film.
    T = cv2.morphologyEx(T.astype(np.uint8),cv2.MORPH_OPEN,disc(1))>0; l,n = ni.label(T); size = np.bincount(l.ravel()); like = np.bincount(l.ravel(),diff.ravel()<11); T = ((size>60)&(like>size*(.3 if KIND=='sofa' else 0))&(np.arange(n+1)>0))[l]
    # Its lines are where they are in the empty film.
    near = np.full(diff.shape,255,np.uint8); u8 = im.astype(np.uint8); b8 = base.astype(np.uint8)
    for q in range(25): near = np.minimum(near,cv2.absdiff(u8,np.roll(b8,(q//5-2,q%5-2),(0,1))).max(-1))
    hair = np.zeros(diff.shape,np.uint8); cv2.circle(hair,HEAD[j],HAIR,1,-1); by = (T|empty).astype(np.uint8)
    T |= (near<26)&~film.screen(lab(base))&(np.where(hair,cv2.dilate(by,disc(3)),cv2.dilate(by,disc(8)))>0)
    left = (~(T|empty)).astype(np.uint8)
    if KIND=='sofa': left &= ~(cv2.morphologyEx(left,cv2.MORPH_OPEN,np.ones((1,41),np.uint8))&(1-cv2.dilate(cv2.morphologyEx(left,cv2.MORPH_OPEN,disc(5)),disc(3))))  # the lines of the seat, lower while she sits on it
    grown = cv2.morphologyEx(left,cv2.MORPH_OPEN,disc(3))
    for _ in range(5): grown = cv2.dilate(grown,disc(2))&left
    _,l,s,_ = cv2.connectedComponentsWithStats(grown); moved = np.bincount(l.ravel(),diff.ravel()>30); keep = np.r_[False,(s[1:,4]>900)&(moved[1:]>s[1:,4]*.3)][l]&(cv2.dilate((diff>30).astype(np.uint8),disc(4))>0)
    keep = cv2.morphologyEx(keep.astype(np.uint8),cv2.MORPH_OPEN,disc(2)); _,l,s,_ = cv2.connectedComponentsWithStats(keep); keep = np.r_[False,s[1:,4]>900][l]
    l,n = ni.label(~keep); size = np.bincount(l.ravel()); real = np.bincount(l.ravel(),(cv2.erode((T|empty).astype(np.uint8),disc(2))>0).ravel()); keep |= ((size<150)|(real<size*.2))[l]&~keep
    if KIND=='chair':  # until her hand is on it, the paper of the room lies on the desk
        x0,y0,x1,y1 = PAPER; white = np.zeros(keep.shape,np.uint8); white[y0:y1,x0:x1] = (im.min(-1)>185)[y0:y1,x0:x1]; white = cv2.morphologyEx(white,cv2.MORPH_OPEN,disc(2))
        if not DESK or (diff[y0:y1,x0:x1]>60).mean()>.15: keep |= (cv2.fillConvexPoly(np.zeros(keep.shape,np.uint8),cv2.convexHull(np.argwhere(white)[:,::-1].astype(np.int32)),1)>0)&~empty
    # The ink around her and, by the head, the thin strands, which the steps above wear away.
    thin = (~(T|empty)&(diff>22)).astype(np.uint8)&left; her = keep.astype(np.uint8)
    for k in range(45): her |= cv2.dilate(her,disc(2))&thin&(hair if k>1 else 1)
    if KIND=='chair':  # her leg where a line of the chair behind it has nearly its colour: there the film differs from the empty one, and it is no wood
        b,g,r = [im[...,i] for i in range(3)]; new = cv2.morphologyEx(((diff>20)&~empty&(r<b*1.5)&(r-b<44)).astype(np.uint8),cv2.MORPH_CLOSE,disc(2))&(1-hair)
        for _ in range(4): her |= cv2.morphologyEx(cv2.dilate(her,disc(2))&new,cv2.MORPH_OPEN,disc(1))
    # The pony-tail and the boots where they hide a dark line of the sofa.
    dark = im.max(-1); her |= (cv2.morphologyEx(her,cv2.MORPH_CLOSE,disc(9))&hair&(dark<105))|(cv2.morphologyEx(her,cv2.MORPH_CLOSE,disc(6))&(dark<75))
    if KIND=='sofa':  # her skirt has the colour of the sofa: its edge is smoothed, away from her jacket, hands and legs
        blue = im[...,0]-im[...,2]>9; other = cv2.dilate((~blue&(dark>58)|(dark>150)).astype(np.uint8),disc(3)); zone = cv2.morphologyEx(((dark<150)&(other==0)&(hair==0)&~empty).astype(np.uint8),cv2.MORPH_OPEN,disc(2))>0; zone[FLOOR-120:] = False
        her = np.where(zone,cv2.medianBlur(her*255,25)>127,her>0).astype(np.uint8)
    her = cv2.dilate(her,disc(1)); solid = (~film.screen(lab(base))).astype(np.uint8)
    if KIND=='chair': her = bare(her,im,base,solid)
    if KIND=='chair': os.makedirs(P('her'),exist_ok=True); cv2.imwrite(P('her',f'{j:03d}.png'),her*255); return None,soles(keep)
    out = (cv2.dilate(solid,disc(4))>0)&(her==0)
    l,n = ni.label(out); size = np.bincount(l.ravel()); out = (size>60)[l]&out
    m = cv2.GaussianBlur(cv2.resize(out.astype(np.float32),None,fx=2,fy=2,interpolation=cv2.INTER_LINEAR),(0,0),1.1); C,_ = cv2.findContours((m>.5).astype(np.uint8),cv2.RETR_CCOMP,cv2.CHAIN_APPROX_NONE)
    return [((cv2.approxPolyDP(c,.9,True)[:,0]+.5)/2-.5).round(1).ravel().tolist() for c in C if cv2.contourArea(c)>60], soles(keep)

def soles(keep):
    """Runs of the lowest points of her: boots, socks, the legs of nothing else."""
    step = 10; L = []; run = None
    for x in range(0,keep.shape[1]-step,step):
        q = np.where(keep[FLOOR:,x:x+step].any(1))[0]
        if not len(q): run = None; continue
        y = FLOOR+int(q[-1])
        if run is None or abs(y-run[2])>28: run = [x,x,y,0,0]; L.append(run)
        run[1] = x+step; run[2] = y; run[3] += y; run[4] += 1
    return [[(a+b)//2,round(t/n),(b-a)//2] for a,b,_,t,n in L if n>3]

if __name__=='__main__':
    if len(ONLY)>1: R = {j:outline(j)[0] for j in ONLY[1:]}; KIND=='sofa' and json.dump(R,open(P('try.json'),'w')); sys.exit()
    sys.argv = FULL  # read again by every process of the pool
    with get_context('spawn').Pool(4) as p: R = p.map(outline,range(N),chunksize=4)
    json.dump([r[1] for r in R],open(P('soles.json'),'w'),separators=(',',':'))
    if KIND=='sofa': json.dump([r[0] for r in R],open(P('clip.json'),'w'),separators=(',',':')); print(N,'drawings',sum(len(c) for r in R for c in r[0])//2,'points')
