# The desk and the chair without her, as the film shows them
import cv2,numpy as np,sys
n,src,K0,X00,Y00,K,X0,Y0,S=sys.argv[1],sys.argv[2],3.85,64.03,385,float(sys.argv[3]),64.03,float(sys.argv[4]),int(sys.argv[5])
G=np.array([106,195,89.]); e=cv2.imread(src).astype(np.float32); s=K*S/2048/K0; k=K*S/2048
p=cv2.warpAffine(cv2.GaussianBlur(e,(0,0),.38/s) if s<1 else e,np.float32([[s,0,0],[0,s,(Y00-Y0)*k]]),(S,S),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=tuple(G))
if n=='desk': # the same frame as starts.py made: floor line under the desk, green around
    f=cv2.imread('../keys/films/desk_a.png'); f=cv2.resize(f,(S,S),interpolation=cv2.INTER_AREA).astype(np.float32); y=int((385-Y0)*k)+3; p[:y]=G; b=int((917-Y0)*k)-6; p[b:]=f[b:]; 
fr=range(1,98,5); A=[cv2.imread(f'f/{n}/{i:03d}.png').astype(np.float32) for i in fr if i<=int(sys.argv[6])]
box=np.s_[int(S*.62):int(S*.95),0:int(S*.4)]; g=lambda a:cv2.cvtColor(a.clip(0,255).astype(np.uint8),cv2.COLOR_BGR2GRAY).astype(np.float32); (dx,dy),_=cv2.phaseCorrelate(g(p[box]),g(A[0][box])); print('shift',round(dx,2),round(dy,2))
p=cv2.warpAffine(p,np.float32([[1,0,dx],[0,1,dy]]),(S,S),borderMode=cv2.BORDER_REPLICATE)
Q=np.zeros_like(p); C=np.zeros(p.shape[:2],np.float32)
for a in A:
    d=cv2.GaussianBlur(np.abs(cv2.GaussianBlur(a-p,(0,0),1.5)).max(2),(0,0),4); m=cv2.erode((d<9).astype(np.uint8),np.ones((9,9),np.uint8)).astype(np.float32); Q+=a*m[...,None]; C+=m
w=np.clip(C/2,0,1); w=np.minimum(w,cv2.GaussianBlur(w,(0,0),2))[...,None]; q=np.where(C[...,None]>0,Q/np.maximum(C,1)[...,None],p)*w+p*(1-w); cv2.imwrite(f'{n}_plate.png',q.clip(0,255).round().astype(np.uint8))
r=lambda a:cv2.resize(a.clip(0,255).astype(np.uint8),(640,640),interpolation=cv2.INTER_AREA); cv2.imwrite('v.png',np.hstack([r(q),r(w[...,0:1].repeat(3,2)*255),r(np.abs(A[0]-q)*4)]))
