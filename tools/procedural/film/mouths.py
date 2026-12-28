"""Mouth shapes of Sera as curves, traced from the close-up clip in which only her mouth moves.
The clip starts from drawing 41 enlarged twice, so every shape is stored in the measure of that drawing, around the middle of its lip line."""
import os
import cv2, numpy as np
from scipy import ndimage as ni
import vector as V

FILM = os.path.abspath(f'{os.path.dirname(os.path.abspath(__file__))}/../../../assets/characters/sera_mouths/film_kling45.mp4')
ZOOM, LEFT, TOP = 2, 263, 520               # the enlarged part of drawing 41
FRONT = dict(x=741.,y=857.5,w=104.1,turn=-.048,off=.07,line=[689,852,793,860])   # its lip line
# One letter for every shape, with the frame of the clip that shows it best (counted from 1).
FRAMES = dict(A=53, a=204, e=12, E=66, i=51, k=63, o=119, O=173, u=123, r=101, s=32, f=141)
INK, DEEP, TONGUE, TEETH, SHADE = '#24110f', '#944741', '#d97a72', '#fafbf6', '#d9dad8'
PARTS = [(INK, (15,17,36)), (DEEP, (65,71,148)), (TONGUE, (114,122,217)), (TEETH, (246,251,250)), (SHADE, (214,216,216))]

def frames():
    c = cv2.VideoCapture(FILM); out = []
    while True:
        ok,f = c.read()
        if not ok: return out
        out.append(f)

def still(F, n):
    """The mean of the frames that hold the same drawing."""
    q = [F[n-1]]+[F[k] for k in (n-2,n,n+1) if 0<=k<len(F) and np.abs(F[k].astype(int)-F[n-1])[560:800,820:1100].max()<60]; return np.mean(q,0).astype(np.float32)

def outline(m, k):
    """Smooth outlines of a soft mask that was enlarged k times."""
    out = []
    for c in cv2.findContours((m>.5).astype(np.uint8),cv2.RETR_CCOMP,cv2.CHAIN_APPROX_NONE)[0]:
        if cv2.contourArea(c)<3*k*k: continue
        p = ni.gaussian_filter1d(c[:,0].astype(np.float32),k*.8,axis=0,mode='wrap'); out.append(cv2.approxPolyDP(p[:,None],.12*k,True)[:,0]/k)
    return [p for p in out if len(p)>2]

def shapes(m=FRONT):
    """Every shape as layers from the back: the whole mouth in ink, the open part, tongue, teeth. Also how far the lower lip and the chin go down."""
    F = frames(); shut = still(F,1); x0,y0,x1,y1 = [int(v) for v in ((m['x']-LEFT)*ZOOM-120,(m['y']-TOP)*ZOOM-70,(m['x']-LEFT)*ZOOM+120,(m['y']-TOP)*ZOOM+100)]; k = 4; out = {}
    skin = np.median(shut[y0:y0+20,x0:x1].reshape(-1,3),0); c,s = np.cos(-m['turn']),np.sin(-m['turn'])
    def lip(f):
        q = f[y0+70:y1+20,x0:x1]; w = np.clip((skin[0]-q[...,0])/50,0,1)*(np.abs(q-(146,162,214)).max(-1)<34); yy,xx = np.mgrid[0:q.shape[0],0:q.shape[1]]; return (w*yy).sum()/w.sum()
    def chin(f): col = f[y1+20:y1+160,int((m['x']-LEFT)*ZOOM)].mean(-1); return float((np.clip(150-col,0,None)*np.arange(len(col))).sum()/np.clip(150-col,0,None).sum())
    def place(p):
        p = (p+[x0,y0]+.5)/ZOOM+[LEFT-m['x']-.5,TOP-m['y']-.5]; return (p@np.array([[c,s],[-s,c]])).round(2)
    for name,n in FRAMES.items():
        f = still(F,n); q = cv2.resize(f[y0:y1,x0:x1],None,fx=k,fy=k,interpolation=cv2.INTER_CUBIC); d = np.stack([np.linalg.norm(q-v,axis=-1) for v in [skin,(146,162,214)]+[v for _,v in PARTS]],-1); near = d.argmin(-1)
        off = cv2.morphologyEx(cv2.morphologyEx((d[...,0]>42).astype(np.uint8),cv2.MORPH_OPEN,np.ones((5,5))),cv2.MORPH_CLOSE,V.disc(5)); l,_ = ni.label(off[:int(k*(75+70))]); body = ni.binary_fill_holes(l==1+np.bincount(l.ravel())[1:].argmax()); body = np.pad(body,((0,len(off)-len(body)),(0,0)))
        # Where ink runs into skin or teeth, the colours in between look like the inside of the mouth; such thin seams are no part of it.
        soft = lambda m: cv2.GaussianBlur(m.astype(np.float32),(0,0),2.2); thick = lambda m: cv2.morphologyEx((m&body).astype(np.uint8),cv2.MORPH_OPEN,V.disc(6))>0
        teeth = body&((near==5)|(near==6)); tongue = thick((near==4)|(near<2)); layers = [(INK,soft(body)),(DEEP,soft(thick((near==3)|(near==4)|(near<2)))),(TONGUE,soft(tongue)),(TEETH,soft(teeth)),(SHADE,soft(cv2.morphologyEx((near==6).astype(np.uint8),cv2.MORPH_OPEN,V.disc(5))>0))]
        out[name] = dict(low=round(float(lip(f)-lip(shut))/ZOOM,2),chin=round((chin(f)-chin(shut))/ZOOM,2),parts=[[col,[place(p).ravel().tolist() for p in outline(w,k)]] for col,w in layers]); out[name]['parts'] = [p for p in out[name]['parts'] if p[1]]
    return out

if __name__=='__main__':
    import json,sys
    m = FRONT; R = shapes(); json.dump(R,open(sys.argv[1]+'.json','w')); Z = 6; row = []; F = frames()
    for name,r in R.items():
        im = np.full((560,960,3),(202,225,253),np.uint8); T = np.array([[np.cos(m['turn']),np.sin(m['turn'])],[-np.sin(m['turn']),np.cos(m['turn'])]])
        for col,ps in r['parts']: cv2.fillPoly(im,[(((np.array(p).reshape(-1,2)@T)*Z+[480,220])*16).round().astype(np.int32) for p in ps],tuple(int(col[i:i+2],16) for i in (5,3,1)),cv2.LINE_AA,4)
        f = F[FRAMES[name]-1]; x,y = int((m['x']-LEFT)*ZOOM),int((m['y']-TOP)*ZOOM); g = cv2.resize(f[y-73:y+113,x-160:x+160],(960,560),interpolation=cv2.INTER_CUBIC); row.append(cv2.resize(cv2.putText(np.vstack([im,g]),f"{name} lip {r['low']} chin {r['chin']}",(8,30),0,.9,(0,0,200),2),None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA))
    cv2.imwrite(sys.argv[1]+'.png',np.vstack([np.hstack(row[i:i+4]) for i in range(0,len(row),4)])); print(len(json.dumps(R)))
