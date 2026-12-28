# The empty sofa in the frame of each film, moved and tinted as the film shows it
import cv2,numpy as np
e=cv2.imread('../keys/fin/sofa_empty.png').astype(np.float32); W,H=1920,1080; CX=960+.82*293.6; ks=2.18*2720/1920; xs=CX-1360/ks
g=lambda a:cv2.cvtColor(a.clip(0,255).astype(np.uint8),cv2.COLOR_BGR2GRAY).astype(np.float32)
def view(K,X0,Y0,dx=0,dy=0): s=K/ks; return cv2.warpAffine(cv2.GaussianBlur(e,(0,0),.38/s),np.float32([[s,0,(xs-X0)*K+dx],[0,s,(362-Y0)*K+dy]]),(W,H),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=(106,195,89))
for n,K,Y0,box,fr in (('sit',1.9,275,np.s_[430:960,1120:1560],(1,40,60,97)),('nap',2.18,362,np.s_[230:930,1000:1560],(1,30,60,120,165))):
    X0=CX-W/2/K; b=view(K,X0,Y0); s=[];q=[]
    for i in fr:
        a=cv2.imread(f'f/{n}/{i:03d}.png').astype(np.float32); (dx,dy),v=cv2.phaseCorrelate(g(b[box]),g(a[box])); s.append((dx,dy)); q.append((a[box]-b[box]).reshape(-1,3).mean(0))
    print(n,np.round(s,2).tolist(),np.round(q,1).tolist()); m=np.mean(s,0); c=np.mean(q,0); p=view(K,X0,Y0,*m); green=np.abs(p-np.array([106,195,89])).max(2)<14; p=p+c; a=cv2.imread(f'f/{n}/001.png').astype(np.float32); p[green]=np.median(a[:40].reshape(-1,3),0); cv2.imwrite(f'{n}_still.png',p.clip(0,255).round().astype(np.uint8))
    for i in fr: a=cv2.imread(f'f/{n}/{i:03d}.png').astype(np.float32); d=np.abs(a-p).max(2)[box]; print(i,'left',(d>9).mean().round(5),(d>20).mean().round(5))
