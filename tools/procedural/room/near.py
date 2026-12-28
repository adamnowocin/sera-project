"""The inside of her head straight from the film: in the films of the whole figure her face is so small that curves lose the irises and the thin lines.
Usage: python3 near.py WORK_DIR X Y SIZE   after film.py; X, Y: the middle of the face in the first drawing, SIZE: from there to the chin. PLAN may give "face": [[drawing, X, Y], ...] where she moves too far to be followed, and "faces": how many drawings from the first (the page bends the later ones). Writes near.json and near.png to look at. For the desk only the place of her head is used, by cutout.py: the pictures of desk.py have her face from the film already"""
import base64, json, os, sys
import cv2, numpy as np
sys.dont_write_bytecode = True
ARGS = [a for a in sys.argv[1:] if a]; sys.argv = [sys.argv[0],ARGS[0]]
import film
from film import P, N, scene, G, disc

K,EDGE = 2,4

def skin(im):
    b,g,r = np.moveaxis(im.astype(int),-1,0); q = ((r>190)&(g>145)&(b>115)&(r-b>24)&(r-b<100)&(r-g>8)&(r-g<62)).astype(np.uint8)
    return cv2.connectedComponentsWithStats(cv2.morphologyEx(q,cv2.MORPH_OPEN,disc(1)))

def crisp(im, depth=1.4, k=3):
    """Enlarged; soft edges are drawn together, so lines get thin and dark again without halos."""
    b = cv2.resize(im,None,fx=k,fy=k,interpolation=cv2.INTER_LANCZOS4).astype(np.float32); yy,xx = np.mgrid[:b.shape[0],:b.shape[1]].astype(np.float32); D = lambda m,x: cv2.Sobel(m,cv2.CV_32F,x,1-x,scale=1/8)
    for _ in range(2):
        g = cv2.cvtColor(b.clip(0,255).astype(np.uint8),cv2.COLOR_BGR2GRAY).astype(np.float32); m = G(np.minimum(np.hypot(D(g,1),D(g,0)),24),.5*k); dx,dy = D(m,1),D(m,0); n = np.maximum(np.hypot(dx,dy)/1.2,1)
        b = cv2.remap(b,xx-dx/n*depth/1.2,yy-dy/n*depth/1.2,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    return cv2.resize(b.clip(0,255),None,fx=K/k,fy=K/k,interpolation=cv2.INTER_AREA)

def main():
    at = np.array([float(v) for v in ARGS[1:3]]); base = film.still(); cuts = []; reach = float(ARGS[3]); told = np.array(film.PLAN.get('face') or [[1e9,0,0]],float)
    for j in range(N):
        if j>=film.PLAN.get('faces',N): cuts.append(None); continue
        im = scene.draw(j); n,l,st,mid = skin(im); at = np.array([np.interp(j,told[:,0],v) for v in told.T[1:]]) if j>=told[0,0] else at
        for _ in range(3):
            near = [i for i in range(1,n) if np.hypot(*(mid[i]-at))<reach and st[i,4]>25]
            if near: at = at*.2+.8*np.average(mid[near],axis=0,weights=st[near,4])
        if sum(st[i,4] for i in near)<.05*reach**2: cuts.append(None); continue
        # The outline stays with the curves: only what lies well inside her is taken, always within the same circle.
        f = im.astype(int); green = (f[...,1]-np.maximum(f[...,0],f[...,2])>14)|((np.minimum(f[...,0],f[...,2])-f[...,1]>30)&(f[...,2]>120)); m = np.zeros(im.shape[:2],np.uint8); cv2.circle(m,tuple(int(v) for v in at.round()),round(1.15*reach),1,-1)
        m = m.astype(bool)&cv2.erode((film.zone(im,base)&~cv2.dilate(green.astype(np.uint8),disc(1)).astype(bool)).astype(np.uint8),disc(2)).astype(bool)
        n,l,st,_ = cv2.connectedComponentsWithStats(m.astype(np.uint8)); m = np.r_[False,st[1:,4]>120][l]
        if not m.any(): cuts.append(None); continue
        y,x = np.where(m); x0,y0,x1,y1 = max(x.min()-EDGE,0),max(y.min()-EDGE,0),x.max()+EDGE+1,y.max()+EDGE+1; a,b = max(x0-6,0),max(y0-6,0); q = crisp(im[b:y1+6,a:x1+6])[(y0-b)*K:,(x0-a)*K:][:(y1-y0)*K,:(x1-x0)*K]
        a = cv2.resize(m[y0:y1,x0:x1].astype(np.float32),None,fx=K,fy=K,interpolation=cv2.INTER_LINEAR); a = np.clip(G(a,1.6*K)*2-1,0,1); cuts.append((x0,y0,np.dstack([film.clean(q),a*255]).round().astype(np.uint8)))
    at = [0 if c is None else [int(c[0]),int(c[1]),base64.b64encode(cv2.imencode('.webp',c[2],[cv2.IMWRITE_WEBP_QUALITY,88])[1].tobytes()).decode()] for c in cuts]; json.dump(dict(scale=K,at=at),open(P('near.json'),'w'))
    size = max(max(c[2].shape[:2]) for c in cuts if c); wide = 12; look = np.full((-(-N//wide)*size,wide*size,3),(255,170,200),np.float32)
    for j,c in enumerate(cuts):
        if c: q = c[2].astype(np.float32); v = look[j//wide*size:,j%wide*size:][:q.shape[0],:q.shape[1]]; v += (q[...,:3]-v)*q[...,3:]/255
    cv2.imwrite(P('near.png'),look.round().astype(np.uint8)); print(N-at.count(0),'faces, none in',[j for j,p in enumerate(at) if not p],round(sum(len(p[2]) for p in at if p)/1e6,2),'MB')

if __name__=='__main__': main()
