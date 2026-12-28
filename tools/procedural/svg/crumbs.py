"""crumbs.py DIR OUT [KEYS]: takes out what was left of the old sofa along the outer edge of the jacket: small spots in the blue of the skirt with nothing but the jacket and the air around them, with their shade and their dark rim. Before edge.py"""
import sys,os,re,json,glob,cv2,numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import steady as st
from concurrent.futures import ProcessPoolExecutor
BLUE=('#363d50','#222838','#3b4051','#2c3140','#5c647a','#6b7188'); DARK=('#121319','#15161b','#08090b'); COAT=('#f9f1df','#d0bcab','#ceaa7b','#bb9a70','#a5825c','#301d16','#432a1d'); N=3; SMALL,WIDE,NEAR,LONE,FAR,TICK=260,9.,4,.16,45,30
def one(a):
    p,to=a; j=json.load(open(p)); s,o=st.frame(j); s,o=s/st.R,o/st.R; at=o-8; w,h=(np.array(j['size'])*j['unit']*s+16)*N; shape=(int(h),int(w)); L=np.cumsum(j['layers']); top=np.zeros(shape,np.uint8); skirt=np.zeros(shape,np.uint8); hair=np.zeros(shape,np.uint8); P=[[np.rint((c*s+o-at)*N*16).astype(np.int32) for c in st.curves(q[1])] for q in j['shapes']]
    for i,q in enumerate(j['shapes'][:L[2]]): cv2.fillPoly(top,P[i],1 if q[0] in BLUE else 2 if q[0] in COAT else 4 if q[0]==DARK[1] else 3,shift=4); q[0]==BLUE[0] and cv2.fillPoly(skirt,P[i],1,shift=4); q[0]==BLUE[2] and cv2.fillPoly(hair,P[i],1,shift=4)
    blue=(top==1).astype(np.uint8); disc=lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2); n,l,b,_=cv2.connectedComponentsWithStats(cv2.dilate(blue,disc(3))); size=np.bincount(l[blue>0],minlength=n); big=(size>=SMALL*N*N)[l]&(blue>0); zone=np.zeros(shape,np.uint8); found=[]; far=cv2.distanceTransform((~(big&(hair>0))).astype(np.uint8),cv2.DIST_L2,3)>FAR*N
    for k in range(1,n):
        if not 0<size[k]<SMALL*N*N or not (skirt[(l==k)&(blue>0)].mean()>=.25 or far[l==k].all()): continue
        x,y,w,h=b[k][:4]; r=NEAR*N+4; X,Y=max(x-r,0),max(y-r,0); m=(l[Y:y+h+r,X:x+w+r]==k); t=top[Y:y+h+r,X:x+w+r]; u=(cv2.dilate(m.astype(np.uint8),disc(NEAR*N))>0)&~m; ring=t[u]
        air,coat,other=[(ring==v).mean() for v in (0,2,3)]; wide=cv2.distanceTransform((m&(t==1)).astype(np.uint8),cv2.DIST_L2,3).max()*2/N
        if other+big[Y:y+h+r,X:x+w+r][u].mean()<LONE and air>.2 and coat>.2 and wide<(WIDE if skirt[(l==k)&(blue>0)].mean()>=.25 else 6.2): zone[l==k]=1; found.append(([round(float(v)) for v in (x/N+at[0],y/N+at[1],(x+w)/N+at[0],(y+h)/N+at[1])],round(size[k]/N/N)))
    if found:
        zone=cv2.dilate(zone,disc(6)); keep=[]; c=[0]*4
        for i,q in enumerate(j['shapes']):
            layer=int(np.searchsorted(L,i,'right'))
            if q[0] in BLUE or q[0] in DARK:
                part=re.findall(r'M[^z]*z',q[1]); left=[]
                for d,c0 in zip(part,P[i]):
                    x,y=np.maximum(c0.min(0)//16,0); X,Y=np.minimum(c0.max(0)//16+1,(shape[1]-1,shape[0]-1))
                    if X<=x or Y<=y: left.append(d); continue
                    t=np.zeros((Y-y+1,X-x+1),np.uint8); cv2.fillPoly(t,[c0-np.array([x*16,y*16],np.int32)],1,shift=4); u=zone[y:Y+1,x:X+1]; t=t[:u.shape[0],:u.shape[1]]
                    if not t.sum() or (t&u).sum()<=.75*t.sum(): left.append(d)
                if not left: continue
                if len(left)<len(part): q[1]=''.join(left)
            keep.append(q); c[layer]+=1
        found.append(len(j['shapes'])-len(keep)); j['shapes']=keep; j['layers']=c
    top[(top==1)&(zone>0)]=0; lone=0; keep=[]; c=[0]*4; L=np.cumsum(j['layers'])                  # a dark tick on the edge of a sleeve, far from everything dark
    for i,q in enumerate(j['shapes']):
        layer=int(np.searchsorted(L,i,'right'))
        if layer==3 and q[0] in DARK[:2]:
            part=re.findall(r'M[^z]*z',q[1]); left=[]
            for d,c0 in zip(part,st.curves(q[1])):
                v=(c0*s+o-at)*N; x,y=np.floor(v.min(0)).astype(int)-12; X,Y=np.ceil(v.max(0)).astype(int)+12
                if (X-x)*(Y-y)>3600 or min(x,y)<0 or x>=top.shape[1] or y>=top.shape[0]: left.append(d); continue
                t=np.zeros((Y-y,X-x),np.uint8); cv2.fillPoly(t,[np.rint((v-[x,y])*16).astype(np.int32)],1,shift=4); u=top[y:Y,x:X]; t=t[:u.shape[0],:u.shape[1]]; near=u[cv2.dilate(t,disc(9))>0]
                if t.sum()<TICK*N*N and near.size and not np.isin(near,(1,3)).any() and (near==2).mean()>.2 and np.isin(near,(0,4)).mean()>.2: lone+=1; continue
                left.append(d)
            if not left: continue
            if len(left)<len(part): q[1]=''.join(left)
        keep.append(q); c[layer]+=1
    j['shapes']=keep; j['layers']=c
    if lone: found.append(f'ticks {lone}')
    json.dump(j,open(f'{to}/{os.path.basename(p)}','w')); return os.path.basename(p)[:-5],found
if __name__=='__main__':
    d,to,*K=sys.argv[1:]; os.makedirs(to,exist_ok=True); P=[f'{d}/{k}.json' for k in K] or sorted(glob.glob(d+'/*.json'))
    with ProcessPoolExecutor(3) as e:
        for k,f in e.map(one,[(p,to) for p in P],chunksize=2):
            if f: print(k,*f,flush=True)
