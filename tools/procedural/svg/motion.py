"""Drawings of Sera in motion as lines: the drawings of the room's films, enlarged, each with her outline, even strokes, plain colours with one step of shade, and her eyes read closer than the rest.
figure(big, her) gives the shapes from the back to the front, in pixels of the film; big is the drawing at BIG times its size, her is where she is in it."""
import cv2, numpy as np
from skimage import measure, segmentation
import ink, trace as t

BIG,OUT = 4,2                                     # pixels of the enlarged drawing, and of the picture the colours are read from, per pixel of the film
AWAY = np.uint8([90,220,90])                      # what is not her
LINE = (24,18,18)                                  # an outline, where the drawing does not say
G = lambda a,s: cv2.GaussianBlur(a,(0,0),s)
lab_ = lambda im: cv2.cvtColor(im.astype(np.float32)/255,cv2.COLOR_BGR2LAB)
opened = lambda m,r: cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_OPEN,t.disc(r))>0
closed = lambda m,r: cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_CLOSE,t.disc(r))>0

def rimmed(c, her, w=1.8*BIG, reach=2.6*BIG, soft=5*BIG, dark=30.):
    """Her outline as a line of its own: along the edge of her, as dark as the drawing is there, where the drawing has a line at all."""
    d = cv2.distanceTransform(her.astype(np.uint8),cv2.DIST_L2,5); band = (d>0)&(d<=w); L = np.where(her,t.seen(c)[...,0],200).astype(np.float32); r = int(round(reach)); y,x = np.nonzero(band); best = np.full(len(y),1e9,np.float32); tone = np.zeros((len(y),3),np.float32); P = np.pad(L,r,constant_values=200); C = np.pad(c,((r,r),(r,r),(0,0)))
    for dy in range(-r,r+1,2):
        for dx in range(-r,r+1,2):
            if dx*dx+dy*dy>r*r: continue
            v = P[y+r+dy,x+r+dx]; q = v<best; best[q] = v[q]; tone[q] = C[y+r+dy,x+r+dx][q]
    e = np.zeros(c.shape,np.float32); e[band] = tone; drawn = np.zeros(band.shape,np.float32); drawn[band] = lab_(np.uint8(tone)[None])[0,:,0]<58; den = np.maximum(G(band.astype(np.float32),soft),1e-4); e = np.dstack([G(e[...,i],soft) for i in range(3)])/den[...,None]
    e *= np.minimum(1,dark/np.maximum(t.seen(e.clip(0,255).astype(np.uint8))[...,0],1))[...,None]; o = c.copy(); band &= G(drawn,2*BIG)>.45*G(band.astype(np.float32),2*BIG); o[band] = e[band].clip(0,255); return o

def face(b, her):
    """Her skin, and the box of her face (None from behind): the largest skin with dark hair around it."""
    s = BIG; L,A,B = cv2.split(lab_(b)); skin = opened(her&(L>68)&(A>1.5)&(A<22)&(B>6)&(B<34),s); hair = her&(L<40)&(B<0); best = None
    for r in measure.regionprops(measure.label(skin,connectivity=1)):
        y0,x0,y1,x1 = r.bbox
        if r.area<450*s*s: continue
        share = hair[max(0,y0-20*s):y1+8*s,max(0,x0-14*s):x1+14*s].mean()
        if share>.1 and (best is None or r.area*share>best[0]): best = (r.area*share,r)
    return skin,best and best[1]

def eyes(b, her, skin, r):
    """Where her open eyes are, with their lashes: something white and something grey or blue in the skin of her face, under a dark edge."""
    s = BIG; out = np.zeros(her.shape,bool); L,A,B = cv2.split(lab_(b)); hull = t.grow(cv2.fillConvexPoly(np.zeros(her.shape,np.uint8),cv2.convexHull(r.coords[:,::-1].astype(np.int32)),1)>0,3*s)&her
    white = hull&(L>80)&(B<7)&(A<6); iris = hull&(L>38)&(L<=80)&(B<1)&~opened(hull&(L<46)&(B<0),2.5*s); core = opened(white|iris,.6*s); wide = measure.label(closed(core,1.2*s),connectivity=1)
    for e in measure.regionprops(wide):
        m = (wide==e.label)&core
        if e.area<12*s*s or e.area>420*s*s or (m&white).sum()<4*s*s or (m&iris).sum()<4*s*s: continue
        m = cv2.fillConvexPoly(np.zeros(her.shape,np.uint8),cv2.convexHull(np.argwhere(m)[:,::-1].astype(np.int32)),1)>0; ring = t.grow(m,3*s)&~m
        if (L[ring]<45).mean()<.12: continue
        near = t.grow(m,3.2*s)&her&(L<62)&~opened(her&(L<46)&(B<-3),2.5*s); parts = measure.label(near|m,connectivity=1); out |= np.isin(parts,np.unique(parts[m]))&(near|m)
    return G(out.astype(np.float32),.35*s)>.5

def looked(b, her):
    """-> the drawing with skin in place of her eyes, and the eyes as shapes, in pixels of b."""
    skin,r = face(b,her); m = eyes(b,her,skin,r) if r else None
    if r is None or not m.any(): return b,[],r
    wide = t.grow(m,.8*BIG); y,x = np.nonzero(wide); q = np.s_[max(0,y.min()-60):y.max()+60,max(0,x.min()-60):x.max()+60]; w = b.copy(); w[q] = np.where(wide[q][...,None],t.nearest(b[q],~opened(skin[q]&~t.grow(m[q],1.5*BIG),2)),b[q]); w[q] = np.where(t.grow(wide[q],2)[...,None]&t.grow(skin[q],3*BIG)[...,None]&wide[q][...,None],G(w[q],4),w[q])
    tone = np.median(b[q][skin[q]],0); at = np.array([q[1].start,q[0].start]); more = []
    for c,cs in t.trace(b[q],1,~wide[q],32,contrast=4.,speck=14.,plain=True,passes=2,tol=.8,round_=1.6,under=3):
        mean = c if len(c)==3 else (np.array(c[4])+c[5])/2
        if np.abs(np.array(mean)-tone).max()>=12: more.append((c if len(c)==3 else (*(np.array(c[:2])+at),*(np.array(c[2:4])+at),c[4],c[5]),[z+at for z in cs]))
    return w,more,r

def navy(im, r, k):
    """Her hair in its own colour also where the drawing lets the skin glow through at its ends."""
    y0,x0,y1,x1 = [int(v*k) for v in r.bbox]; q = np.s_[max(0,y0-60*OUT):y1+20*OUT,max(0,x0-60*OUT):x1+60*OUT]; v = lab_(im[q]); dark = v[...,0]<46; w = np.clip((46-v[...,0])/8,0,1)*G(t.grow(opened(dark,2.5*OUT),1.5*OUT).astype(np.float32),1)*np.clip((v[...,2]+7)/4,0,1); v[...,1] += w*(1-v[...,1]); v[...,2] += w*(-9-v[...,2])
    o = im.copy(); o[q] = (cv2.cvtColor(v,cv2.COLOR_LAB2BGR)*255).clip(0,255); return o

def by(shapes, k):
    return [(c if len(c)==3 else (*[v*k for v in c[:4]],*c[4:]),[q*k for q in cs]) for c,cs in shapes]

def figure(big, her, speck=24., contrast=6., tones=96, give=.7, apart=36.):
    her = G(her.astype(np.float32),1.1*BIG)>.5; w,more,r = looked(big,her); c = np.where(her[...,None],rimmed(t.nearest(w,~her),her),AWAY); z = BIG/OUT
    line = ink.thin(G(t.seen(cv2.bilateralFilter(c,7,12,3))[...,0],.7)); strokes = by(ink.strokes(c,line,turn_=24,give=give,tol=2.4),1/z)
    h,w_ = [round(v/z) for v in big.shape[:2]]; small = lambda a: cv2.resize(a,(w_,h),interpolation=cv2.INTER_AREA); im = small(c); im = navy(im,r,OUT/BIG) if r else im; hole = t.grow((small(line.astype(np.float32))>.25)|ink.cover((h,w_),strokes),1); wall = ink.cover((h,w_),strokes); f = t.crisp(t.filled(im,hole,wall),4,5)
    for _ in range(2): f = cv2.bilateralFilter(f,9,14.,4)
    f_ = np.where(hole[...,None],np.uint8([255,0,255]),f); lab = t.pieces(f_,tones,1,speck,contrast,apart); share = np.bincount(lab.ravel(),hole.ravel())/np.maximum(np.bincount(lab.ravel()),1); lab = segmentation.relabel_sequential(t.filled(lab,share[lab]>.5,wall))[0].astype(np.int32)
    # What is not her holds no patch, so no colour goes on under it: a gap between her chin and a strand would show it.
    away = np.bincount(lab.ravel(),small((~her).astype(np.float32)).ravel()>.5)/np.maximum(np.bincount(lab.ravel()),1); lab[(away>.5)[lab]] = 0
    s = t.patches(f,lab,dict(plain=True,round=2.5,soft=.12,calm=3.,step=8.,speck=speck,tol=1.,k=1,under=5,most=34),G(t.grow(wall,1).astype(np.uint8)*255,1.))
    # Where two outlines meet in a gap too narrow for a colour of its own, they are one dark line.
    dark = lambda v,o: o if v[1]-max(v[0],v[2])>=20 else v
    strokes = [(dark(c,LINE) if len(c)==3 else (*c[:4],*[dark(v,LINE if dark(o,LINE) is LINE else o) for v,o in (c[4:6],c[5:3:-1])]),q) for c,q in strokes]
    green = lambda v: v[1]-max(v[0],v[2])>=8
    s = [q for q in s if not any(map(green,[q[0]] if len(q[0])==3 else q[0][4:6]))]; return by(s,1/OUT),by(strokes,1/OUT),by(more,1/BIG)
