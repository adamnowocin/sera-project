import cv2,numpy as np,glob,sys
n=sys.argv[1]; G=np.array([106,195,89.]); P=None; out=[]
for i,f in enumerate(sorted(glob.glob(f'f/{n}/*.png'))):
    a=cv2.imread(f).astype(np.float32); bg=np.median(np.concatenate([a[:,:40].reshape(-1,3),a[:,-40:].reshape(-1,3)]),0)
    m=np.abs(a-bg).max(2)>28; m=cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8)); c,l,s,_=cv2.connectedComponentsWithStats(m); k=1+np.argmax(s[1:,4]); x,y,w,h,_=s[k]
    d=0 if P is None else float(np.abs(a-P).mean()); P=a; ft=l[y+h-90:y+h]==k; xs=np.where(ft.any(0))[0]; hd=np.where((l[y:y+200]==k).any(0))[0]
    out.append((i,*bg.round(1),x,y,x+w,y+h,xs[0],xs[-1],hd[0],hd[-1],round(d,2)))
np.savetxt(f'{n}.txt',out,fmt='%.4g'); o=np.array(out); print('bg',o[:,1:4].min(0),o[:,1:4].max(0)); print('top',o[:,5].min(),o[:,5].max(),'foot',o[:,7].min(),o[:,7].max()); print('repeated frames',[int(v) for v in o[1:,0][o[1:,-1]<.35]])
