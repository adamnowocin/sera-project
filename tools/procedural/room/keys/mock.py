# the new pictures in the real room, in its scale
import cv2,numpy as np
room=cv2.imread('room.png'); 
def put(im,cut,k,ox,oy):
    c=cv2.imread(f'fin/{cut}_cut.png',-1).astype(np.float32); c[...,:3]*=c[...,3:]/255; M=np.float32([[1/k,0,ox],[0,1/k,oy]]); W,H=im.shape[1],im.shape[0]; s=cv2.GaussianBlur(c,(0,0),max(.01,.35*k)) if k>1.2 else c
    w=cv2.warpAffine(s,M,(W,H),flags=cv2.INTER_LINEAR); return (im*(1-w[...,3:]/255)+w[...,:3]).clip(0,255).astype(np.uint8)
def figure(im,cut,x,z,tall=1.62):
    c=cv2.imread(f'fin/{cut}_cut.png',-1); y=np.where(c[...,3].max(1)>40)[0]; xs=np.where(c[int(y[-1])-300:,:,3].max(0)>40)[0]; s=1600/(6.4-z); k=(y[-1]-y[0])/(tall*s); return put(im,cut,k,960+x*s-(xs[0]+xs[-1])/2/k,190+2*s-y[-1]/k)
def sofa(im,cut):
    q=2720/1920; k=2.18*q; X=960+.82*293.6; return put(im,cut,k,X-1360/k,362)
if __name__=='__main__':
    E=[]
    a=figure(sofa(room,'sofa_empty'),'stand_front',.45,1.45); cv2.imwrite('m_stand.png',a)
    cv2.imwrite('m_boots.png',sofa(room,'sofa_boots')); cv2.imwrite('m_nap.png',sofa(room,'sofa_nap'))
    d=put(sofa(room,'sofa_empty'),'desk_write',3.85,330-1024/3.85,385); f=cv2.imread('front.png',-1).astype(float); d=(d*(1-f[...,3:]/255)+f[...,:3]*f[...,3:]/255).astype(np.uint8) if f.shape[2]==4 else d; cv2.imwrite('m_desk.png',d)
