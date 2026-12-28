import cv2,numpy as np
p=cv2.imread('desk_plate.png'); f=p.astype(int); G=np.array([102,194,88],np.float32); E=lambda r:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2)
wood=((f[...,2]-f[...,0]>35)&(f[...,1]>55)&(f[...,1]>f[...,0]+8)&(np.abs(f-G).max(2)>60)).astype(np.uint8); core=cv2.morphologyEx(wood,cv2.MORPH_OPEN,np.ones((5,5),np.uint8)); wood=cv2.dilate(core,E(3))&wood|core
pap=((f.min(2)>215)&(f.max(2)-f.min(2)<25)).astype(np.uint8); pap=cv2.morphologyEx(pap,cv2.MORPH_CLOSE,np.ones((31,31),np.uint8))
dark=((f.max(2)<118)&(f[...,2]-f[...,1]<55)&(f[...,1]-f[...,2]<45)).astype(np.uint8); magenta=(f[...,2]-f[...,1]>70)&(f[...,0]-f[...,1]>40)
for m,n,g in ((wood,'chair',5),(pap,'paper',4)):
    k=((m>0)|((cv2.dilate(m,E(g))>0)&(dark>0))).astype(np.uint8); k=cv2.morphologyEx(k,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8)); k=cv2.morphologyEx(k,cv2.MORPH_OPEN,np.ones((3,3),np.uint8)) if n=='chair' else k; c,l,s,_=cv2.connectedComponentsWithStats(k); k=np.r_[False,s[1:,4]>400][l].astype(np.float32); q=np.where(magenta[...,None],np.array([28,22,30]),p); k=cv2.GaussianBlur(k,(0,0),.5)[...,None]; cv2.imwrite(f'desk_{n}.png',(q*k+G*(1-k)).round().astype(np.uint8))
a=cv2.imread('desk_chair.png'); b=cv2.imread('desk_paper.png'); cv2.imwrite('v.png',np.hstack([a[500:1300,700:1160],cv2.copyMakeBorder(cv2.resize(b[580:720,410:700],None,fx=3,fy=3),0,380,0,0,cv2.BORDER_CONSTANT)]))
