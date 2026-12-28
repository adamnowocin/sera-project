"""Where the parts of her body are in a drawing in which she sits or lies: how far down her body each place would be if she stood (0 the top of her head, 1 her soles), for keys.py."""
import cv2, numpy as np
from skimage.segmentation import watershed

METRE,K = 4496,8                                 # pixels to a metre, and to one place of the map
el = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2)
mm = lambda v: max(1,round(v*METRE/K/1000))
opened = lambda m,r: cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_OPEN,el(r))>0
grown = lambda m,r: cv2.dilate(m.astype(np.uint8),el(r))>0
PARTS = dict(hair=.08,face=.11,neck=.185,tie=.24,shirt=.32,coat=.42,cuff=.54,hand=.58,skirt=.49,sock=.75,boot=.93)

def parts(c, m, face):
    """The part of her body at each place, K pixels apart."""
    size = (c.shape[1]//K+1,c.shape[0]//K+1); s = cv2.resize((c*m[...,None]).astype(np.float32),size,interpolation=cv2.INTER_AREA); q = cv2.resize(m,size,interpolation=cv2.INTER_AREA); s = s/np.maximum(q,.02)[...,None]; her = q>.4
    L,a,b = cv2.split(cv2.cvtColor((s/255).clip(0,1).astype(np.float32),cv2.COLOR_BGR2LAB)); fx,fy = face[0]/K,face[1]/K; yy,xx = np.mgrid[:size[1],:size[0]]; d = np.hypot(xx-fx,yy-fy)/METRE*K*1000
    blue = her&(b<-3.5)&(L>10)&(L<62); brown = her&(L>13)&(L<42)&(a>2.6)&(b>.5); grey = her&(L<34)&(b>-3.5)&~brown; skin = her&(L>52)&((a>5.2)&(L>84)&(b>10)|(a>8.5)&(b<24)); white = her&(L>66)&(b<5)&~skin; cream = her&(L>50)&~skin&~white
    seed = {k:np.zeros(her.shape,bool) for k in PARTS}
    seed['sock'] = opened(brown,mm(6)); seed['boot'] = opened(grey,mm(7))&~grown(seed['sock'],1); seed['coat'] = opened(cream,mm(5))
    n,l,st,_ = cv2.connectedComponentsWithStats(opened(skin,mm(2)).astype(np.uint8))
    for i in range(1,n):
        if st[i,4]<mm(11)**2: continue
        o = l==i; near = np.median(d[o])
        seed['hand' if near>190 else 'face' if near<95 else 'neck'] |= o
    thick = opened(blue,mm(3.5)); n,l,st,_ = cv2.connectedComponentsWithStats(thick.astype(np.uint8)); hair = thick&(d<115); low = grown(seed['sock'],mm(22))&thick&(d>260)
    mark = np.zeros(her.shape,np.int32); mark[hair] = 1; mark[low] = 2
    # hair and skirt have one colour: each blue place belongs to the one it is nearer to, going through blue only
    w = watershed((L<14).astype(np.uint8),mark,mask=thick); left = thick&(w==0)
    n,l,st,_ = cv2.connectedComponentsWithStats(left.astype(np.uint8)); dh,ds = [cv2.distanceTransform((~(w==t)).astype(np.uint8),cv2.DIST_L2,5) if (w==t).any() else np.full(her.shape,1e6,np.float32) for t in (1,2)]
    for i in range(1,n):
        o = l==i
        if st[i,4]<mm(4)**2: continue
        nw = grown(o,mm(6))&her&~o; ring = (white|cream)[nw].mean() if nw.any() else 0; t = 'tie' if 90<np.median(d[o])<260 and ring>.42 and st[i,4]<mm(60)**2 else None
        if t: seed['tie'] |= o
        else: w[o] = 1 if dh[o].min()<ds[o].min() else 2
    seed['hair'] = w==1; seed['skirt'] = w==2
    n,l,st,_ = cv2.connectedComponentsWithStats(opened(white,mm(2)).astype(np.uint8)); hands = grown(seed['hand'],mm(26))
    for i in range(1,n):
        o = l==i
        if st[i,4]<mm(5)**2: continue
        near = np.median(d[o]); seed['cuff' if near>190 and hands[o].mean()>.4 else 'neck' if near<150 else 'shirt' if near<330 else 'coat'] |= o
    out = np.zeros(her.shape,np.uint8); D = []
    for i,(k,v) in enumerate(seed.items(),1): D.append(cv2.distanceTransform((~v).astype(np.uint8),cv2.DIST_L2,5) if v.any() else np.full(her.shape,1e6,np.float32))
    return np.argmin(D,0),her
def depth(p):
    return np.array(list(PARTS.values()),np.float32)[p]
