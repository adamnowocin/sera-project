# Brings the parts drawn too large back to the scale of the room and puts them on the empty sofa again
import cv2,numpy as np
from size import matte
full=cv2.imread('out/sofa2.jpg')
def solid(m,l,i):
    p=(l==i).astype(np.uint8); p=cv2.morphologyEx(p,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8)); c,_=cv2.findContours(p,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); o=np.zeros_like(p); cv2.drawContours(o,c,-1,1,-1); return o,c
def put(base,a,al,k,ax,ay,bx,by):
    M=np.float32([[k,0,bx-ax*k],[0,k,by-ay*k]]); al=cv2.GaussianBlur(al.astype(np.float32),(0,0),.8); f=np.dstack([a.astype(np.float32)*al[...,None],al]); w=cv2.warpAffine(cv2.GaussianBlur(f,(0,0),.45),M,(base.shape[1],base.shape[0]),flags=cv2.INTER_LINEAR); return (base*(1-w[...,3:])+w[...,:3]).clip(0,255).astype(np.uint8)
# boots beside the sofa
a,m,l,s=matte('out/lie.jpg',None); i=max((j for j in range(1,len(s)) if s[j,1]>900),key=lambda j:s[j,4]); o,_=solid(m,l,i); g=(np.abs(a-np.array([106,195,89])).max(2)<60)&(a[...,1]>a.max(2)-1); o[g]=0; o=cv2.erode(o,np.ones((3,3),np.uint8))
lie=cv2.imread('out/lie.jpg'); z=cv2.dilate((l==i).astype(np.uint8),np.ones((15,15),np.uint8))>0; lie[z]=full[z]; x,y,w,h=s[i,:4]; lie=put(lie,a,o,.76,x+w*.5,y+h,x+w*.5+10,y+h-52); cv2.imwrite('out/lie2.png',lie)
# sitting figure, scaled about the place where she touches the seat
a,m,l,s=matte('out/sit2.jpg',None); hsv=a.max(2)-a.min(2); sofa=(a[...,0]>a[...,2]+38)&(a[...,0]>78); p=((l==1)&~sofa).astype(np.uint8); p=cv2.morphologyEx(p,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8)); c,lb,st,_=cv2.connectedComponentsWithStats(p); p=(lb==1+st[1:,4].argmax()).astype(np.uint8); g=(np.abs(a-np.array([106,195,89])).max(2)<60)&(a[...,1]>a.max(2)-1); p[g]=0
sit=put(full.copy(),a,p,.84,1480,885,1450,880); cv2.imwrite('in/sit_small.png',sit)
cv2.imwrite('v.png',np.hstack([cv2.resize(t,(960,540),interpolation=cv2.INTER_AREA) for t in (sit,lie)]))
