"""inlay.py KEY FROM OUT: a part of a kept drawing taken from another one, so that what she wears is the same on both sides of a change of drawing. FROM: a drawing of the same moment (carry it there first)"""
import sys,os,json
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np,cv2,carry,join,steady as st
BACK=[[(1012,706),(1042,700),(1042,930),(1020,930),(1010,892)]],[[(880,640),(1042,640),(1042,684),(992,690),(988,745),(950,770),(950,940),(880,940)]],None,(965,780,1004,925)     # her back and skirt, cut straight where the chair of the film stood before her
PARTS={   # key -> (what is taken, what stays, a box to clear of the lines left in it, a box where the two have to lie on each other), in the pixels of the film
'lie_54':([[(906,392),(930,384),(955,376),(960,395),(958,430),(962,455),(972,455),(979,461),(982.5,470),(982,484),(972,492),(930,500),(905,505),(895,480),(893,440),(893,410)],[(835,385),(850,392),(868,402),(874,430),(876,470),(865,490),(840,500),(820,503),(832,482),(840,465),(842,445),(840,420)]],
    [[(780,300),(818,340),(822,375),(832,410),(828,440),(815,480),(790,520),(770,520)],[(985,400),(990,430),(986.5,470),(985,488),(990,520),(1020,520),(1020,300),(975,330)],[(838,300),(850,360),(880,392),(885,395),(890,392),(950,310),(920,250),(850,250)],[(790,512),(845,522),(880,502),(905,530),(980,530),(1000,560),(780,560)]],
    (981.9,473,985.2,489.2)),
'desk_16':BACK,'desk_18':BACK,
}
def area(F,R):
    m=np.zeros(F.shape,np.uint8)
    for r in R: cv2.fillPoly(m,[np.rint(np.array(r)-F.at).astype(np.int32)],1)
    return m
def cleared(j,box):
    s,o=st.frame(j); s,o=s/st.R,o/st.R; L=np.cumsum(j['layers']); c=[0]*4; keep=[]
    for i,q in enumerate(j['shapes']):
        l=int(np.searchsorted(L,i,'right')); p=np.vstack(st.curves(q[1]))*s+o
        if l==3 and (p.min(0)>=box[:2]).all() and (p.max(0)<=box[2:]).all(): continue
        keep.append(q); c[l]+=1
    return dict(j,layers=c,shapes=keep)
def slid(F,a,b,box):
    """b moved by up to 4 pixels, so that it lies on a inside the box."""
    p,q = [cv2.GaussianBlur(join.seen(F,j).astype(np.float32),(3,3),0) for j in (a,b)]; x0,y0,x1,y1 = [int(v-F.at[i%2]) for i,v in enumerate(box)]
    off = lambda d: float(np.abs(p[y0:y1,x0:x1]-cv2.warpAffine(q,np.float32([[1,0,d[0]],[0,1,d[1]]]),q.shape[1::-1])[y0:y1,x0:x1]).mean())
    dx,dy = min(((x/2,y/2) for x in range(-8,9) for y in range(-8,9)),key=off); X,Y,k = b['film']; return dict(b,film=[X+dx,Y+dy,k])
def inlay(F,a,b,parts,room=60):
    if len(parts)>3: b = slid(F,a,b,parts[3])
    must,never=[area(F,R) for R in parts[:2]]; p,q=[join.seen(F,j).astype(np.float32) for j in (a,b)]; d=cv2.blur(np.abs(p-q).max(2),(3,3))/60; far=cv2.dilate(must,np.ones((2*room+1,)*2,np.uint8))==0; data=np.where(must>0,50.,np.where((never>0)|far,-50.,-.002)); y,x=np.nonzero(~far); w=np.s_[y.min():y.max()+1,x.min():x.max()+1]; m=np.zeros(F.shape,np.uint8); m[w]=join.cut(data[w],np.minimum(d[w],4)+.03); j=join.joined(F,a,b,m); return cleared(j,parts[2]) if len(parts)>2 and parts[2] else j
if __name__=='__main__':
    key,b,out=sys.argv[1:4]; a=json.load(open(sys.argv[4] if len(sys.argv)>4 else carry.path(key))); json.dump(inlay(carry.Film(key.split('_')[0]),a,json.load(open(b)),PARTS[key]),open(out,'w'))
