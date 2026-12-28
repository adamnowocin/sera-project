"""Draws the first picture of the film in which Sera walks round a path seen at 45 degrees all the way.
Usage: python3 start.py stand_front.webp OUT.png"""
import sys
import cv2, numpy as np
W,H,F,HZ,EYE,S = 1920,1080,2200,-55,2.,2
NEAR,FAR,TURN = 4.,6.06,.1                 # closest and furthest point of the path in metres from the eye, and the radius of its corners seen from the eye
GAPS = ((750,327),(649,1251),(1111,1253))          # white left between her hands and the skirt and under a strand of hair, in the picture of her
AT,TALL = .012,1.62                        # how far down the first side she stands, and her height

mid = (np.log(NEAR)+np.log(FAR))/2; half = (np.log(FAR)-np.log(NEAR))/2+TURN*(2**.5-1); side = half/2**.5
yy,xx = np.mgrid[0:H*S,0:W*S].astype(np.float32)/S; d = F*EYE/np.maximum(yy-HZ,1); X = (xx-W/2)*d/F; floor = (d<7.6)[...,None]
base = np.zeros((H*S,W*S,3),np.float32); base[:] = (64,177,0); line = np.zeros_like(d)
for k in np.arange(-3,3.1,.5): line = np.maximum(line,np.clip(1-(np.abs(X-k)-.004)*F/d*.9,0,1))
for k in np.arange(3,7.7,.5): line = np.maximum(line,np.clip(1-np.abs(d-k)/(.006+d*d/F/EYE*.6),0,1))
t = line[...,None]*floor*.8; base = base*(1-t)+np.array((52,150,0),np.float32)*t
# On the plane (x / distance, log distance) a straight line is seen from one side all the way: there the path is a square standing on its corner.
u,w = X/d,np.log(d)-mid; p,q = np.abs(u+w)/2**.5-(side-TURN),np.abs(u-w)/2**.5-(side-TURN)
far = np.hypot(np.maximum(p,0),np.maximum(q,0))+np.minimum(np.maximum(p,q),0)-TURN
t = np.clip((.07-np.abs(far)*d)*F/d*.6+.5,0,1)[...,None]; base = base*(1-t*.75)+np.array((40,120,0),np.float32)*t*.75
base = cv2.resize(base,(W,H),interpolation=cv2.INTER_AREA)

im = cv2.imread(sys.argv[1]).astype(np.float32); b,g,r = im[...,0],im[...,1],im[...,2]; ex = g-np.maximum(b,r); a = 1-np.clip((ex-12)/(np.median(ex[:40])*.62-12),0,1)
# Crumbs of the white the picture was first drawn on: small light places right beside the green.
n,l,s,c = cv2.connectedComponentsWithStats((im.min(2)>150).astype(np.uint8)); near = cv2.dilate((a<.3).astype(np.uint8),np.ones((9,9),np.uint8))>0
for k in range(1,n):
    if 12<s[k,4]<900 and (near[l==k].mean()>.5 or any(l[y,x]==k for x,y in GAPS)): print('crumb',c[k].astype(int),s[k,4]); m = cv2.dilate((l==k).astype(np.uint8),np.ones((7,7),np.uint8))>0; a[m&(im.min(2)>70)] = 0
n,l,s,_ = cv2.connectedComponentsWithStats((a>.5).astype(np.uint8)); k = 1+np.argmax(s[1:,4]); x0,y0,ww,hh = s[k,:4]+np.array((-6,-6,12,10)); im[...,1] = np.minimum(g,np.maximum(b,r)+np.where(a>.98,60,4))
u0 = side*2**.5-TURN*(2**.5-1)-TURN*(1-2**-.5); w0 = -TURN*2**-.5; u0 -= AT; w0 -= AT; D0 = float(np.exp(w0+mid)); X0 = u0*D0; m = F/D0
fg,al = im[y0:y0+hh,x0:x0+ww],a[y0:y0+hh,x0:x0+ww,None]; k = TALL*m/(hh-14); fg = cv2.resize(fg*al,None,fx=k,fy=k,interpolation=cv2.INTER_AREA); al = cv2.resize(al,fg.shape[1::-1],interpolation=cv2.INTER_AREA)[...,None]
fx,fy = W/2+X0*m,HZ+EYE*m+14*m/550; sh = np.exp(-(((np.arange(W)[None]-fx)/(.2*m))**2+((np.arange(H)[:,None]-fy+22*m/550)/(20*m/550))**2)*1.2)[...,None]; base = base*(1-.35*sh)
x,y = int(fx-fg.shape[1]/2),int(fy-fg.shape[0]); part = base[y:y+fg.shape[0],x:x+fg.shape[1]]; part[:] = part*(1-al)+fg
cv2.imwrite(sys.argv[2],np.clip(base,0,255).astype(np.uint8)); print(f'she stands at x {X0:.2f} m, {D0:.2f} m away, {TALL*m:.0f} px tall; side {side*2*np.exp(mid):.2f} m')
