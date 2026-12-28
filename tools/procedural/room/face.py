"""Movable eyes and a blink for the drawing of Sera standing with her face to the viewer (the only one she rests in).
Usage: python3 face.py HER_DIR DRAWING   writes soft/DRAWING.pkl with empty eyes, soft/shut.pkl with closed ones and face.json"""
import json, os, pickle, sys
import cv2, numpy as np
sys.dont_write_bytecode = True
W,J = sys.argv[1],int(sys.argv[2]); sys.argv = [sys.argv[0],W]
import film
from film import P, scene, soften, cover, parts, G, disc, lab

# The face enlarged: middle between the eyes in the drawing, scale, size. Outlines measured by hand on that picture.
X,Y,K,SW,SH = 625,254,3.15,560,270; M = np.float32([[K,0,SW/2-K*X],[0,K,SH/2-K*Y]]); B = cv2.invertAffineTransform(M)
OPEN = [[(101,135),(112,125),(134,119),(165,117),(194,121),(208,133),(210,150),(197,165),(170,172),(142,170),(122,158),(108,147)],
        [(349,133),(364,121),(396,117),(430,120),(455,128),(462,136),(452,152),(436,164),(405,171),(376,170),(356,158),(349,146)]]
IRIS = [(165,129,31.5),(395.5,129,31.5)]; RY = 39; LASH = [[(100,143),(125,157),(165,165),(192,161),(213,148)],[(346,148),(368,161),(396,165),(436,157),(464,142)]]

def smooth(q, closed=True):
    q = np.array(q,float); n = len(q); t = np.arange(n+closed); from scipy.interpolate import CubicSpline as S
    q = np.vstack([q,q[:1]]) if closed else q; return S(t,q,bc_type='periodic' if closed else 'natural')(np.linspace(0,t[-1],120))

def main():
    im = scene.draw(J).astype(np.float32); big = cv2.warpAffine(im,M,(SW,SH),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE); fill = lambda q: G(cv2.fillPoly(np.zeros((SH,SW),np.uint8),[np.round(q*8).astype(int)],1,cv2.LINE_AA,3).astype(np.float32),.8)[...,None]
    skin = np.median(big[185:200,140:200].reshape(-1,3),0); a,b = big.copy(),big.copy(); eyes = []; zone = np.zeros((SH,SW),np.uint8)
    for o,(cx,cy,rx),l in zip(OPEN,IRIS,LASH):
        q = smooth(o); m = fill(q); shade = np.clip(m-np.roll(m,9,0),0,1); a = a*(1-m)+(np.array([246,250,250])*(1-shade)+np.array([188,196,206])*shade)*m; eyes.append(dict(cx=cx,cy=cy,rx=rx,ry=RY,side=1,open=[q.round(1).ravel().tolist()]))
        w = cv2.dilate((m[...,0]>.05).astype(np.uint8),disc(13)); x = np.arange(SW); w[:102] = 0; hair = (lab(big.clip(0,255).astype(np.uint8))[...,2]<-6)&(np.abs(x-280)>190); s = G(cv2.dilate(w,disc(2)).astype(np.float32)*~hair,1.5)[...,None]
        c = skin*.985; b = b*(1-s)+c*s; zone |= cv2.dilate(w,disc(8))
        p = smooth(l,False); t = np.linspace(0,1,len(p)); d = np.gradient(p,axis=0); d = np.stack([-d[:,1],d[:,0]],1)/np.hypot(*d.T)[:,None]*(1.6+4*np.sin(np.pi*np.clip(t*.92+.05,0,1)))[:,None]; k = fill(np.vstack([p-d*.5,(p+d*.7)[::-1]])); b = b*(1-k)+np.array([34,26,30])*k
    put = lambda q,mode: cv2.warpAffine(q,B,im.shape[1::-1],flags=cv2.INTER_AREA,borderMode=mode); z = put(cv2.dilate(zone,disc(6)).astype(np.float32),cv2.BORDER_CONSTANT)[...,None]
    op,sh = [(im*(1-z)+put(q,cv2.BORDER_REPLICATE)*z).round().clip(0,255).astype(np.uint8) for q in (a,b)]; C = np.load(P('colours.npy')); base = film.still()
    ink = lambda q: G(scene.inkness(lab(cv2.resize(q,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC))),.7)
    for q,where,name in ((op,film.zone(op,base),f'{J:03d}'),(sh,z[...,0]>.02,'shut')):
        L = scene.trace(q,C,where,name!='shut',key=film.screen); pickle.dump(soften(L,q,ink(q),cover(parts(L)[0],q.shape)>=0),open(P('soft',f'{name}.pkl'),'wb'))
    json.dump(dict(front=dict(back=B.ravel().round(5).tolist(),eyes=eyes,move=[0,0],shut=film.N)),open(P('face.json'),'w'))
    r = cv2.warpAffine(op,M,(SW,SH),flags=cv2.INTER_CUBIC); cv2.imwrite(P('face.png'),np.hstack([big.clip(0,255).astype(np.uint8),r,cv2.warpAffine(sh,M,(SW,SH),flags=cv2.INTER_CUBIC)]))

if __name__=='__main__': main()
