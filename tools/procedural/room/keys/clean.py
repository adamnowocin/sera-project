import cv2,numpy as np
BG=np.array([106,195,89])
for n in ('front','side','walk0'):
    a=cv2.imread(f'in/{n}.png'); own=np.median(a[:30].reshape(-1,3),0); m=(np.abs(a.astype(int)-own).max(2)>16).astype(np.uint8)
    c,l,s,_=cv2.connectedComponentsWithStats(cv2.dilate(m,np.ones((3,3),np.uint8))); big=1+np.argmax(s[1:,4]); body=(l==big).astype(np.uint8)
    # everything outside the figure's outline becomes one flat colour
    h,w=m.shape; f=np.zeros((h+2,w+2),np.uint8); q=(body&m).copy(); q=cv2.morphologyEx(q,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)); r=q.copy(); cv2.floodFill(r,f,(2,2),2); out=cv2.dilate((r==2).astype(np.uint8),np.ones((3,3),np.uint8))>0
    o=a.copy(); o[out]=BG; cv2.imwrite(f'in/{n}_c.png',o); print(n,own,s[big],out.mean())
v=[]
for n in ('front','side','walk0'):
    a=cv2.imread(f'in/{n}_c.png'); b=a.copy(); v.append(cv2.resize(b,(660,880),interpolation=cv2.INTER_AREA))
cv2.imwrite('v.png',np.hstack(v))
for n in ('front','side','walk0'):
    a=cv2.imread(f'in/{n}.png').astype(int); o=cv2.imread(f'in/{n}_c.png'); own=np.median(a[:30].reshape(-1,3),0); h=a.shape[0]
    m=((np.abs(a-own).max(2)<=9)&(np.abs(o.astype(int)-BG).max(2)>4)).astype(np.uint8); m[int(h*.36):]=0; m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3),np.uint8)); c,l,s,ce=cv2.connectedComponentsWithStats(m)
    for i in range(1,c):
        if s[i,4]<150: continue
        near=(l==i).astype(np.uint8); ring=(cv2.dilate(near,np.ones((13,13),np.uint8))>0)&(near==0); dark=(a[ring].max(1)<110).mean(); ok=dark>.25
        print(n,s[i].tolist(),round(float(dark),2),ok)
        if ok: o[cv2.dilate(near,np.ones((5,5),np.uint8))>0]=BG
    cv2.imwrite(f'in/{n}_c.png',o)
cv2.imwrite('v.png',np.hstack([cv2.resize(cv2.imread(f'in/{n}_c.png'),(990,1320),interpolation=cv2.INTER_AREA)[40:620,200:860] for n in ('front','side','walk0')]))
