# Cleans the pale slivers next to the hair and writes the flat-green pictures and the cut-outs
import cv2,numpy as np
from multiprocessing.pool import ThreadPool
G=np.array([106,195,89.]); SRC={'stand_front':'in/front_c.png','stand_side':'in/side_c.png','stand_back':'out/back.jpg','stand_back34':'out/back34.jpg','walk_front':'out/walk_front.jpg','walk_side':'out/walk_side.jpg','walk_back':'out/walk_back2.jpg','desk_write':'out/desk.jpg','sofa_empty':'out/sofa2.jpg','sofa_boots':'out/sit3.jpg','sofa_nap':'out/lie2.png'}
HAND={'stand_back34':[(766,2097),(771,2140),(915,2084),(917,2103)],'walk_front':[(772,515),(1003,500),(1027,535),(767,440)],'stand_front':[(772,515),(1003,500),(1027,535)],'stand_back':[(797,430),(776,478),(967,430),(984,478)],'walk_back':[(777,475),(985,478)],'walk_side':[(1038,516),(1149,583)],'desk_write':[(1654,426)]}
BOX={'stand_side':[(985,400,1150,524),(1015,400,1150,900),(700,480,800,560),(985,300,1000,470),(942,345,985,425),(959,452,985,484),(978,518,1015,566),(1006,575,1018,610)],'stand_back34':[(1034,380,1200,735)],'walk_side':[(1095,400,1165,640),(800,440,815,470)]}
def one(n):
    a=cv2.imread(SRC[n]); f=a.astype(np.float32); d=np.abs(f-G).max(2); bg=((f[...,1]-np.maximum(f[...,0],f[...,2]))>45)&(d<70)
    hsv=f.max(2)-f.min(2); pale=(f.min(2)>165)&(hsv<70)&~bg; dark=(f.max(2)<125)&(f[...,0]>f[...,2]+8)
    c,l,s,_=cv2.connectedComponentsWithStats(pale.astype(np.uint8)); fix=np.zeros(pale.shape,bool); K=np.ones((9,9),np.uint8); cnt=0; H=a.shape[0]
    top=int(H*(.5 if 'sofa' not in n else .45))
    for i in range(1,c):
        x,y,w,h,ar=s[i]
        if not 6<=ar<=2500 or y>top: continue
        p=(slice(max(0,y-6),y+h+6),slice(max(0,x-6),x+w+6)); m=(l[p]==i).astype(np.uint8); r=(cv2.dilate(m,K)>0)&(m==0); g=bg[p][r].mean(); k=dark[p][r].mean(); sk=((f[p][...,2]-f[p][...,0]>38)&(f[p][...,2]>190))[r].mean()
        if ar>=40 and k>.3: print(n,x+w//2,y+h//2,ar,'g%.2f k%.2f s%.2f'%(g,k,sk))
        if sk<.06 and k>.12 and g+k>.62 and (g>.05 or k>.62): fix[p]|=cv2.dilate(m,np.ones((5,5),np.uint8))>0; cnt+=1
    soft=(f.min(2)>135)&(hsv<(26 if 'back' in n else 60))&~bg&~((f[...,2]-f[...,0]>30)&(f[...,2]>200)&('back' in n)); cs,ls,ss,_=cv2.connectedComponentsWithStats(soft.astype(np.uint8))
    for x,y in HAND.get(n,[]):
        q=np.unique(ls[y-9:y+10,x-7:x+8]); q=[i for i in q if i and ss[i,4]<(500 if 'back' in n else 3500)]; fix|=cv2.dilate(np.isin(ls,q).astype(np.uint8),np.ones((3,3),np.uint8))>0
        if not q: print('no patch',n,x,y)
    for x0,y0,x1,y1 in BOX.get(n,[]):
        z=np.zeros(soft.shape,np.uint8); z[y0:y1,x0:x1]=soft[y0:y1,x0:x1]&(np.array(ss[:,4])<9000)[ls[y0:y1,x0:x1]]; fix|=cv2.dilate(z,np.ones((3,3),np.uint8))>0
    b=a.copy(); b[fix&~dark]=G; b[bg]=G; k3=np.ones((3,3),np.uint8); g0=(bg|(fix&~dark)).astype(np.uint8); lum=a.astype(int).min(2)
    if 'sofa' not in n:
        for _ in range(3): g0|=((cv2.dilate(g0,k3)>0)&(lum>105)&(np.abs(a.astype(int)-G).max(2)>3)).astype(np.uint8)
    b[g0>0]=G; cv2.imwrite(f'fin/{n}.png',b)
    if 'sofa' in n:
        z=b.astype(int); gr=(z[...,1]>np.maximum(z[...,0],z[...,2])+2)&(cv2.dilate((g0>0).astype(np.uint8),np.ones((5,5),np.uint8))==0); b[...,1][gr]=np.maximum(b[...,0],b[...,2])[gr]; b[gr]=(b[gr]*.8).astype(np.uint8); cv2.imwrite(f'fin/{n}.png',b)
    # cut-out: how green a pixel is gives its cover, the green is taken out of the edge
    f=b.astype(np.float32); ex=f[...,1]-np.maximum(f[...,0],f[...,2]); al=1-np.clip(ex/86,0,1); al[al>.93]=1; col=(f-G*(1-al[...,None]))/np.maximum(al[...,None],.05); col[...,1]=np.minimum(col[...,1],np.maximum(col[...,0],col[...,2])+6)
    if n=='desk_write':
        mg=((f[...,2]-f[...,1])>90)&((f[...,0]-f[...,1])>60); q=cv2.morphologyEx(mg.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((11,11),np.uint8))>0; ink=q&(f.max(2)<150)&~cv2.dilate(((f.max(2)>150)&~mg&~bg).astype(np.uint8),np.ones((7,7),np.uint8)).astype(bool); al[mg|ink]=0; o=cv2.dilate(cv2.morphologyEx((al>.5).astype(np.uint8),cv2.MORPH_OPEN,np.ones((9,9),np.uint8)),np.ones((13,13),np.uint8)); al[(o==0)]=0
    cv2.imwrite(f'fin/{n}_cut.png',np.dstack([np.clip(col,0,255),al*255]).astype(np.uint8)); return n,cnt,a.shape
for r in ThreadPool(4).imap(one,SRC): print(*r)
# the card has a plain seam at the back of the blazer: closes the vent
def seam(a):
    q=cv2.resize(a[990:1160,900:1020,:3],None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC); P=lambda *v:np.array([[(x-900)*4,(y-990)*4] for x,y in v],np.int32); cr=[int(v) for v in np.median(a[1070:1100,915:940,:3].reshape(-1,3),0)]; gd=[int(v) for v in np.median(a[1131:1134,905:935,:3].reshape(-1,3),0)]
    gd=[int(v) for v in np.median(np.concatenate([a[1131:1136,930:942,:3].reshape(-1,3),a[1126:1130,984:996,:3].reshape(-1,3)]),0)]; col=a[1122:1132,934,:3]; ln=[int(v) for v in col[col.sum(1).argmin()]]
    cv2.fillPoly(q,[P((948,1034),(944,1100),(944,1126),(980,1122),(971,1100),(954,1040))],cr,cv2.LINE_AA); cv2.fillPoly(q,[P((944,1126.6),(960,1125.2),(980,1122.6),(980,1133.6),(964,1136.6),(944,1139.2))],gd,cv2.LINE_AA)
    cv2.polylines(q,[P((943,1126.7),(952,1126),(964,1124.8),(979,1122.7))],False,ln,8,cv2.LINE_AA); cv2.polylines(q,[P((943,1139.6),(951,1138.8),(964,1137),(979,1134.2))],False,(16,20,28),13,cv2.LINE_AA); cv2.polylines(q,[P((949.4,1034),(954,1070),(959,1105),(962.5,1137))],False,ln,7,cv2.LINE_AA)
    q=cv2.GaussianBlur(q,(0,0),1.6)
    a[990:1160,900:1020,:3]=cv2.resize(q,(120,170),interpolation=cv2.INTER_AREA); return a
for f in ('fin/stand_back34.png','fin/stand_back34_cut.png'): cv2.imwrite(f,seam(cv2.imread(f,-1)))
# the head of the two back views is the same drawing: the gap under the ear comes from the standing one
a=cv2.imread('fin/stand_back.png'); s=cv2.imread('fin/stand_back_cut.png',-1); b=cv2.imread('fin/walk_back.png'); c=cv2.imread('fin/walk_back_cut.png',-1)
for x0,x1 in ((786,806),(956,978)):
    p=(slice(410,440),slice(x0,x1)); b[p]=a[p]; c[p]=s[p]
cv2.imwrite('fin/walk_back.png',b); cv2.imwrite('fin/walk_back_cut.png',c)
