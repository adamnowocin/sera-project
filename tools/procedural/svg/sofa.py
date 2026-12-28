"""Sera alone in the drawings of the sofa films, which show her together with the sofa: her mask in the film's size, read against the empty sofa of the room, and the same mask brought to her outline once the drawing is four times as large."""
import cv2, json, numpy as np
from skimage import measure

SRC = None; FILMS = dict(sit=(1.9,695.49,275),lie=(2.18,760.38,362)); K = 1.5; room = None; J = {}; T = 6.
G = lambda a,s: cv2.GaussianBlur(a,(0,0),s); disc = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*int(r)+1,)*2); lab = lambda im: cv2.cvtColor(im.astype(np.float32)/255,cv2.COLOR_BGR2LAB)

def base(n,k,j):
    """The empty sofa of the room under a drawing."""
    global room
    if room is None: room=cv2.imread(f'{SRC}/room.webp')
    q,X,Y=FILMS[n]; x0,y0,x1,y1=j['box'][k]; r=room.shape[1]/1920; s=r/q/K; w,h=round((x1-x0)*K),round((y1-y0)*K)
    M=np.float32([[s,0,(X+x0/q)*r+s/2-.5],[0,s,(Y+y0/q)*r+s/2-.5]]); return cv2.warpAffine(room,M,(w,h),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)

def read(n,k):
    j=J.setdefault(n,json.load(open(f'{SRC}/{n}.json'))); a=cv2.imread(f'{SRC}/{n}/{k}.webp',-1); b=base(n,k,j); al=a[...,3:]/255. if a.shape[2]==4 else np.ones((*a.shape[:2],1)); return (a[...,:3]*al+b*(1-al)).astype(np.uint8),b,al[...,0],j

def her(n, k):
    """Where she is in drawing k of film n."""
    c,b,al,j=read(n,k); C,B=[G(v.astype(np.float32),.8)+3 for v in (c,b)]
    best=np.full(c.shape[:2],1e9,np.float32); f=np.ones_like(best); off=best.copy()
    for dy in (-2,0,2):
        for dx in (-2,0,2):
            D=np.roll(B,(dy,dx),(0,1)); g=(C*D).sum(-1)/(D*D).sum(-1); e=np.sqrt(((C-g[...,None]*D)**2).sum(-1)); d=np.sqrt(((C-D)**2).sum(-1)); q=d<best; best[q]=d[q]; f[q]=g[q]; off[q]=e[q]
    L=lab(G(c.astype(np.float32),.5))[...,0]; hat=cv2.morphologyEx(L,cv2.MORPH_CLOSE,disc(5))-L; Bl=lab(B); sofa=Bl[...,2]<-9
    same=best<T; shade=sofa&(f<1.02)&(f>.55)&(off<11); lb=lab(G(b.astype(np.float32),.5))[...,0]; seam=cv2.dilate(((cv2.morphologyEx(lb,cv2.MORPH_CLOSE,disc(5))-lb)>2).astype(np.uint8),disc(2))>0
    rest=~seam; mean=lambda m: cv2.blur(m.astype(np.float32),(31,31)); calm=mean((best<4)&rest)/np.maximum(mean(rest),.05)>.93; same|=seam&calm&(best<22); line=(hat>2.6)&~same
    way=(same|shade)&~line; way=cv2.erode(way.astype(np.uint8),disc(2)); l=measure.label(way,connectivity=1); m=np.bincount(l.ravel()).astype(float); own=np.bincount(l.ravel(),same.ravel()); own[0]=0; mid=np.array([0]+[np.median(best[l==i]) if 60<m[i] else 9 for i in range(1,len(m))]); out=(own>60)&(own>.55*m)&((mid<3)|(m>2e4))
    o=out[l]; o=(cv2.dilate(o.astype(np.uint8),disc(3))>0)&~line&(same|shade); o=(cv2.dilate(o.astype(np.uint8),disc(3))>0)&~line&(same|shade)
    h=~o; h=cv2.morphologyEx(h.astype(np.uint8),cv2.MORPH_OPEN,disc(2)); thick=cv2.morphologyEx(h,cv2.MORPH_OPEN,disc(6))>0; h[(~thick)&cv2.dilate(seam.astype(np.uint8),disc(2)).astype(bool)&(best<45)&~(cv2.dilate(thick.astype(np.uint8),disc(2))>0)]=0; l=measure.label(h,connectivity=1); s=np.bincount(l.ravel()); s[0]=0; h=(s>max(500,.02*s.max()))[l]; h=cv2.morphologyEx(h.astype(np.uint8),cv2.MORPH_CLOSE,disc(2))>0
    for _ in range(2):
        q=h&~line&(((f>.6)&(f<1.12)&(off<16)&sofa)|((best<42)&(f>.8)&(f<1.3)&(off<20))); l=measure.label(cv2.morphologyEx(q.astype(np.uint8),cv2.MORPH_OPEN,disc(1)),connectivity=1); near=cv2.dilate((~h).astype(np.uint8),disc(2))>0; m=np.bincount(l.ravel()); touch=np.bincount(l.ravel(),near.ravel()); fat=np.bincount(l.ravel(),cv2.erode((l>0).astype(np.uint8),disc(9)).ravel()); go=(touch>6)&(touch>.05*m)&(fat<1); go[0]=False; h&=~(cv2.dilate(go[l].astype(np.uint8),disc(1))>0)
    v=lab(G(c.astype(np.float32),1.5)); vL,va,vb=[v[...,i] for i in range(3)]; q=h&~line&(vb<-5)&(vL>30.5)&(vL<62)&(va<1.8)&((vL>34)|(va<1.1))&(off<14)&(best<60)&(Bl[...,2]<-3); l=measure.label(cv2.morphologyEx(q.astype(np.uint8),cv2.MORPH_OPEN,disc(3)),connectivity=1); m=np.maximum(np.bincount(l.ravel()),1); mL,ma=[np.bincount(l.ravel(),x.ravel())/m for x in (vL,va)]; go=(m>80)&((mL>35)&(ma<1.4)|(ma<.9)); go[0]=False; dark=h&(vL<33)&(va>.2)
    for r in measure.regionprops(l):
        if not go[r.label] or r.area>1500: continue
        y0,x0,y1,x1=r.bbox; w=np.s_[max(0,y0-9):y1+9,max(0,x0-9):x1+9]; own=(l[w]==r.label).astype(np.uint8); ring=(cv2.dilate(own,disc(8))>0)&~(cv2.dilate(own,disc(4))>0); inn=ring&h[w]; go[r.label]=inn.sum()<.45*ring.sum() or dark[w][inn].mean()<.7
    h&=~(cv2.dilate(go[l].astype(np.uint8),disc(4)).astype(bool)&~line)
    if n=='sit' and 14<k<24:
        x0,y0=j['box'][k][:2]; w=np.s_[int((402-y0)*K):int((434-y0)*K),max(0,int((690-x0)*K)):int(((770 if k<17 else 826)-x0)*K)]; g=(vL[w]>33)&(vL[w]<70)&(vb[w]<3); h[w]&=~(cv2.dilate(g.astype(np.uint8),disc(2))>0)
    h=cv2.morphologyEx(h.astype(np.uint8),cv2.MORPH_OPEN,disc(2)); l=measure.label(h,connectivity=1); s=np.bincount(l.ravel()); s[0]=0; h=(s>max(500,.02*s.max()))[l]
    inv=measure.label(~h,connectivity=1); s=np.bincount(inv.ravel()); h=cv2.morphologyEx(h.astype(np.uint8),cv2.MORPH_CLOSE,disc(4))>0; inv=measure.label(~h,connectivity=1); s=np.bincount(inv.ravel()); h|=(s<260)[inv]
    return h

def under(n, k, j):
    """The empty room under an enlarged drawing, at the same place and size. j: where the enlarged drawing lies."""
    if n not in J: J[n] = json.load(open(f'{SRC}/{n}.json'))
    b = base(n,k,J[n]).astype(np.float32); bx = J[n]['box'][k]; w,h = j['size']; u = j['unit']/4; return cv2.warpAffine(b,np.float32([[u*K,0,(j['x']-bx[0])*K],[0,u*K,(j['y']-bx[1])*K]]),(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE).clip(0,255).astype(np.uint8)

# Holes of the mask that are part of her (a point in each) and the toes it lacks where the tights have the colour of the floor, in pixels of the film.
HOLES = {('lie',67):(601,438),('lie',85):(121,119),('lie',91):(111,106)}
TOES = {('lie',63):[(391, 847), (390, 860), (395, 870), (408, 879), (423, 883), (433, 883), (439, 873), (443, 854), (444, 829), (419, 828), (391, 833)]}

def kept(n, k, her):
    """What belongs to her whatever trim says, in the size of her mask, which is four times the film: also a pleat of her skirt in the first drawings, as grey as the sofa behind it."""
    out = np.zeros(her.shape,np.uint8)
    if n=='sit' and k<3: y,x = np.nonzero(her); x0,y0,w,h = x.min(),y.min(),np.ptp(x),np.ptp(y); q = np.s_[y0+int(.6*h):y0+int(.665*h),x0+int(.15*w):x0+int(.33*w)]; out[q] = cv2.morphologyEx(her.astype(np.uint8),cv2.MORPH_OPEN,disc(9))[q]
    if (n,k) in HOLES: x,y = HOLES[n,k]; l = cv2.connectedComponents((~her).astype(np.uint8),connectivity=4)[1]; out |= cv2.dilate((l==l[y*4,x*4]).astype(np.uint8),disc(26)) if l[y*4,x*4] else 0
    if (n,k) in TOES: cv2.fillPoly(out,[np.int32(TOES[n,k])*4],1)
    return out>0

def seams(n, k, her):
    """Bits of the sofa's own lines that stick out of her: thin, below her hair, and not the laces of her boots."""
    m = her.astype(np.uint8); s = cv2.connectedComponentsWithStats(m)[2]; X,Y,W,H,_ = s[1+s[1:,4].argmax()]; thin = her&(cv2.dilate(cv2.morphologyEx(m,cv2.MORPH_OPEN,disc(9)),disc(4))==0)
    l = measure.label(thin,connectivity=2); out = np.zeros(her.shape,bool)
    for r in measure.regionprops(l):
        y0,x0,y1,x1 = r.bbox; fx,fy = ((x0+x1)/2-X)/W,((y0+y1)/2-Y)/H; lying = n=='lie' and k>61
        if r.area<90 or max(y1-y0,x1-x0)<20 or not 0<=fx<=1 or (fy<.55 or (k>67 and fx<.2 and fy<.75) if lying else not .47<fy<.78): continue
        q = np.s_[max(0,y0-6):y1+6,max(0,x0-6):x1+6]; out[q] |= cv2.dilate((l[q]==r.label).astype(np.uint8),disc(5))>0
    return out

def trim(a,b,her,deep=6):
    """a: the drawing, b: the empty room, her: the mask, all four times as large as the film."""
    her=her.copy(); A,B=G(a.astype(np.float32),1.2),G(b.astype(np.float32),1.2); f=(A*B).sum(2)/np.maximum((B*B).sum(2),1); off=np.abs(A-B*f[...,None]).max(2); v,w=lab(A),lab(B); L=v[...,0]; hat=cv2.morphologyEx(G(L,1),cv2.MORPH_CLOSE,disc(9))-G(L,1); line=(hat>5)&(L<34)|(L<13)
    wood=(w[...,2]>8)&(v[...,2]>9)&(v[...,1]>2); cut=her&wood&(f>.42)&(f<1.12)&(off<11)&(L<66)&(np.abs(v[...,2]/np.maximum(L,8)-w[...,2]/np.maximum(w[...,0],8))<.2); cut=cv2.morphologyEx(cut.astype(np.uint8),cv2.MORPH_OPEN,disc(2)); l=measure.label(cut,connectivity=1); s=np.bincount(l.ravel()); s[0]=0
    hair=her&(L<44)&(v[...,2]<0); far=cv2.distanceTransform(her.astype(np.uint8),cv2.DIST_L2,5); wall=np.zeros(her.shape,bool)
    for r in measure.regionprops(l):
        if r.area<60 or far[r.coords[:,0],r.coords[:,1]].min()>60: continue
        y0,x0,y1,x1=r.bbox; q=np.s_[max(0,y0-9):y1+9,max(0,x0-9):x1+9]; own=(l[q]==r.label).astype(np.uint8); ring=(cv2.dilate(own,disc(8))>0)&(own==0)&~line[q]
        if ring.sum()==0 or (hair[q]|~her[q])[ring].mean()>.62: wall[q]|=own>0
    her&=~(cv2.dilate(wall.astype(np.uint8),disc(4))>0)|line
    blue=her&~line&(w[...,2]<-3); a_=G(v[...,1],3); grey=blue&(L>38)&(L<68)&(np.abs(v[...,1])<3)&(v[...,2]>-9)&(v[...,2]<3); shade=cv2.morphologyEx((blue&(L>28)&(L<60)&(v[...,2]>-14)&(v[...,2]<-4)&(a_<1.05)|grey).astype(np.uint8),cv2.MORPH_OPEN,disc(3))>0
    l=measure.label(shade,connectivity=1); s=np.maximum(np.bincount(l.ravel()),1); m=np.bincount(l.ravel(),v[...,1].ravel())/s; g=np.bincount(l.ravel(),grey.ravel())/s; dark=her&(L<36)&(v[...,2]<0); deep_=cv2.distanceTransform(her.astype(np.uint8),cv2.DIST_L2,5); gone=np.zeros(her.shape,bool)
    for r in measure.regionprops(l):
        if r.area<100 or (m[r.label]>.95 and g[r.label]<.5) or deep_[r.coords[:,0],r.coords[:,1]].min()>28: continue
        y0,x0,y1,x1=r.bbox; q=np.s_[max(0,y0-9):y1+9,max(0,x0-9):x1+9]; own=(l[q]==r.label).astype(np.uint8); ring=(cv2.dilate(own,disc(8))>0)&(own==0)&~line[q]
        if r.area>9000 or ring.sum()==0 or (dark[q]&her[q])[ring].mean()<.7: gone[q]|=own>0
    her&=~(cv2.dilate(gone.astype(np.uint8),disc(4))>0)|line
    like=her&~line&(np.abs(v-w).max(2)<5.5)|blue&her&(f>.74)&(f<1.15)&(off<9)|her&~line&wood&(f>.42)&(off<12)&(L<66); d=cv2.distanceTransform(her.astype(np.uint8),cv2.DIST_L2,5); near=like&(d<deep*4); l=measure.label(near,connectivity=1); edge=np.unique(l[(d<2.5)&near]); out=np.isin(l,edge[edge>0]); out=cv2.morphologyEx(out.astype(np.uint8),cv2.MORPH_OPEN,disc(1))>0; her&=~out
    wl=G(w[...,0],1); seam=cv2.dilate((cv2.morphologyEx(wl,cv2.MORPH_CLOSE,disc(9))-wl>3).astype(np.uint8),disc(5))>0; thin=her&(cv2.morphologyEx(her.astype(np.uint8),cv2.MORPH_OPEN,disc(10))==0); l=measure.label(thin,connectivity=1); s=np.maximum(np.bincount(l.ravel()),1); m=np.bincount(l.ravel(),seam.ravel())/s; her&=~((m>.5)&(np.arange(len(s))>0))[l]
    her=cv2.morphologyEx(her.astype(np.uint8),cv2.MORPH_OPEN,disc(4)); l=measure.label(her,connectivity=1); s=np.bincount(l.ravel()); s[0]=0; her=(s>max(6000,.01*s.max()))[l]; inv=measure.label(~her,connectivity=1); s=np.bincount(inv.ravel()); her|=(s<260)[inv]; return her
