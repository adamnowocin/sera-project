import cv2,numpy as np,json
P=json.load(open('her/plan.json'))['drawings']; o=[]
for j,(c,f,n) in enumerate(P):
    a=cv2.imread(f'her/drawings/{j:03d}.png').astype(np.float32); bg=np.median(a[:,:40].reshape(-1,3),0); m=(np.abs(a-bg).max(2)>28).astype(np.uint8); m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3),np.uint8)); k,l,s,_=cv2.connectedComponentsWithStats(m); i=1+np.argmax(s[1:,4]); x,y,w,h,_=s[i]; b=l==i
    xs=np.where(b[y+h-213:y+h].any(0))[0]; hip=np.where(b[y+int(h*.55):y+int(h*.58)].any(0))[0]; o.append((j,f,x,y,x+w,y+h,(xs[0]+xs[-1])/2,(hip[0]+hip[-1])/2))
np.savetxt('her/feet.txt',o,fmt='%.5g'); o=np.array(o)
for r in o[[0,3,8,10,13,18,20,23,28,30,33,40,43,48]]: print(r.tolist())
print('turn'); [print(r.tolist()) for r in o[81:114:2]]
