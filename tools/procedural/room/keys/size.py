import cv2,numpy as np
q=2720/1920; full=cv2.imread('out/sofa2.jpg').astype(int)
def matte(f,seed):
    a=cv2.imread(f).astype(int); d=np.abs(cv2.GaussianBlur(a.astype(np.float32),(0,0),1)-cv2.GaussianBlur(full.astype(np.float32),(0,0),1)).max(2); m=(d>16).astype(np.uint8); m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8)); c,l,s,_=cv2.connectedComponentsWithStats(m)
    return a,m,l,s
if __name__=='__main__':
    o=[]
    for f in ('out/sit2.jpg','out/lie.jpg'):
        a,m,l,s=matte(f,None); v=a.copy(); v[m==0]=(255,0,255); o.append(cv2.resize(v.astype(np.uint8),None,fx=.4,fy=.4,interpolation=cv2.INTER_AREA)); print(f,[(i,*map(int,s[i])) for i in range(1,len(s)) if s[i,4]>3000])
    cv2.imwrite('v.png',np.hstack(o))
