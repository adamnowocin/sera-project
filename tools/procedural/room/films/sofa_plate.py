# Wherever a film shows the bare sofa, the empty sofa takes the pixels of the film itself
import cv2,numpy as np
for n,L in (('sit',range(1,98,4)),('nap',list(range(1,275,9))+[290,310,330,350])):
    p=cv2.imread(f'{n}_still.png').astype(np.float32); S=np.zeros_like(p); C=np.zeros(p.shape[:2],np.float32)
    for i in L:
        a=cv2.imread(f'f/{n}/{i:03d}.png').astype(np.float32); d=cv2.GaussianBlur(np.abs(cv2.GaussianBlur(a-p,(0,0),1.5)).max(2),(0,0),5); m=cv2.erode((d<3.2).astype(np.uint8),np.ones((9,9),np.uint8)).astype(np.float32); S+=a*m[...,None]; C+=m
    w=np.clip(C/3,0,1); w=np.minimum(w,cv2.GaussianBlur(w,(0,0),2))[...,None]; q=np.where(C[...,None]>0,S/np.maximum(C,1)[...,None],p)*w+p*(1-w); cv2.imwrite(f'{n}_plate.png',q.clip(0,255).round().astype(np.uint8)); cv2.imwrite(f'{n}_got.png',(w[...,0]*255).astype(np.uint8))
    for i in L[::6] if not isinstance(L,range) else L[::8]:
        a=cv2.imread(f'f/{n}/{i:03d}.png').astype(np.float32); d=np.abs(a-q).max(2)[430:930,1000:1500]; print(n,i,(d>9).mean().round(5),(d>20).mean().round(5))
f=lambda x:cv2.resize(cv2.imread(x),(900,506),interpolation=cv2.INTER_AREA)
cv2.imwrite('v.png',np.vstack([np.hstack([f('sit_plate.png'),f('sit_got.png')]),np.hstack([f('nap_plate.png'),f('nap_got.png')])]))
