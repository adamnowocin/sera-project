"""Where each of her boots stands in every drawing of the walk: one place for as long as the boot is on the floor.
Usage: python3 soles.py ROUND.json SLANT.json OUT/feet.json [SHEET.png]   (from the klasa-f directory; both plans come from round.py)
In the films the camera is fixed, so the boot she stands on is the part of the picture that does not move between two drawings. Writes {drawing: [left, right]} in metres to the right of and below the point of the floor she stands on; null for a boot in the air. SHEET shows the place found in every stance, to check by eye."""
import json, sys
from multiprocessing import Pool
import cv2, numpy as np
EYE,F,TOP = 2.,2200,-55                           # the camera of the films, as in round.py
SMALL = np.ones((5,5),np.uint8)
FIRST = 2                                         # the drawing in which both films set off
# By eye, in pixels of 350 a metre: the boot that leaves the floor first, and both boots at the stops of the turn on the spot.
LEAVES = dict(round=('R',(-23,-14)),slant=('L',(62,-11)))
STOPS = {0:dict(R=(-23,-21),L=(61,-22)),45:dict(R=(-22,-27),L=(18,-17)),90:dict(R=(-7,-23),L=(-7,-11)),135:dict(L=(-28,-22),R=(19,-28)),180:dict(L=(-23,-24),R=(20,-24))}
# From which drawing of the turn to which a boot stays at a stop.
STAYS = dict(R=[(242,247,0),(251,252,45),(256,266,90),(270,272,135),(276,279,180)],L=[(242,242,0),(247,257,45),(260,262,90),(266,276,135),(277,279,180)])
SINGLE = {240:dict(L=(15,-10)),241:dict(L=(15,-18))}

def frames(path):
    c = cv2.VideoCapture(path); o = []; i = 0
    while True:
        ok,f = c.read()
        if not ok: return o
        if i%3==1: o.append(f)
        i += 1

def boot(im):
    g = im.max(2); return cv2.morphologyEx(((im[...,2]-im[...,0]<14)&(g<95)&(im[...,1]-np.maximum(im[...,0],im[...,2])<14)).astype(np.uint8),cv2.MORPH_OPEN,SMALL)

def still(q):
    """The largest part of the boots that is the same in the next drawing, and how far it moved."""
    a,b,x0,y0 = q; a = a.astype(np.float32); on = boot(a); h,w = on.shape; best = None
    for near in (False,True):
        for dx,dy in [(best[1]+i,best[2]+j) for i in (-1,0,1) for j in (-1,0,1)] if near else [(i,j) for i in range(-12,13,2) for j in range(-8,9,2)]:
            s = cv2.warpAffine(b,np.float32([[1,0,-dx],[0,1,-dy]]),(w,h),borderValue=(0,255,0)).astype(np.float32); ok = ((np.abs(a-s).max(2)<16)&(on>0)).astype(np.uint8); n = int(cv2.erode(ok,SMALL).sum())
            if best is None or n>best[0]: best = (n,dx,dy,ok)
    _,dx,dy,ok = best; k,_,st,_ = cv2.connectedComponentsWithStats(cv2.morphologyEx(ok,cv2.MORPH_OPEN,SMALL))
    if k<2: return None
    x,y,w,h,n = st[1+np.argmax(st[1:,4])]; return dict(n=int(n),dx=dx,dy=dy,box=[int(x0+x),int(y0+y),int(x0+x+w),int(y0+y+h)])

def stances(name, plan, pool):
    D = plan['drawings']; film = frames(plan['film']); n = len(D); c = [round(d['p']*10)%10 for d in D]; q = []
    for d,a,b in zip(D,film,film[1:n]):
        m = d['metre']; x0,x1 = max(int(d['x']-.6*m),0),min(int(d['x']+.6*m),1920); y0,y1 = max(int(d['y']-.33*m),0),min(int(d['y']+.14*m),1080); q.append((a[y0:y1,x0:x1],b[y0:y1,x0:x1],x0,y0))
    S = pool.map(still,q,chunksize=4); starts = [FIRST]+[k for k in range(FIRST+1,n) if c[k] in (0,5) and c[k-1]!=c[k]]; out = []
    for s,e in zip(starts,starts[1:]+[n-1]):
        r = [(j,S[j]) for j in range(s+1,min(e,s+4)) if j<len(S) and S[j]]; r = [v for v in r if abs(v[1]['dx'])<=3 and abs(v[1]['dy'])<=3] or r[:1]
        if not r: continue
        k,b = max(r,key=lambda v:v[1]['n']); d = D[k]; a = np.radians(d['a']); x0,_,x1,y1 = b['box']
        # The middle of the sole: half its length back from the edge nearest to the viewer.
        out.append(dict(s=s,e=e,k=k,foot='L' if c[s]==0 else 'R',at=((x0+x1)/2,y1-(abs(np.cos(a))*.27+abs(np.sin(a))*.09)/2*EYE*d['metre']/(EYE*F/(d['y']-TOP))),picture=film[k]))
    return out

def main():
    feet,cells = {},[]; place = lambda at,d: [round((at[0]-d['x'])/d['metre'],4),round((at[1]-d['y'])/d['metre'],4)]; px = lambda q: [round(v/350,4) for v in q]
    with Pool(4) as pool:
        for name,path,base in (('round',sys.argv[1],0),('slant',sys.argv[2],120)):
            plan = json.load(open(path)); D = plan['drawings']; R = stances(name,plan,pool)
            for r in R:
                for k in range(r['s'],min(r['e'],len(D)-1)+1): feet.setdefault(base+k,{})[r['foot']] = place(r['at'],D[k])
                d = D[r['k']]; m = d['metre']; z = 230/(.62*m); x,y = r['at']; im = cv2.warpAffine(r['picture'],np.float32([[z,0,(.31*m-x)*z],[0,z,(.3*m-y)*z]]),(230,150),flags=cv2.INTER_AREA)
                cv2.drawMarker(im,(115,int(.3*m*z)),(0,255,255),cv2.MARKER_CROSS,12,2); cv2.putText(im,f"{r['foot']} {base+r['s']}-{base+r['e']}",(3,12),0,.42,(255,255,255),1); cells.append(im)
            foot,at = LEAVES[name]; first = next(r for r in R if r['s']==FIRST); e = D[0]; assert first['foot']!=foot
            for k in range(FIRST): feet[base+k] = {first['foot']:place(first['at'],D[k]),foot:place((e['x']+at[0]/350*e['metre'],e['y']+at[1]/350*e['metre']),D[k])}
    for k in range(242,280): feet[k] = {f:px(STOPS[w][f]) for f in 'RL' for a,b,w in STAYS[f] if a<=k<=b}
    for k,q in SINGLE.items(): feet[k] = {f:px(v) for f,v in q.items()}
    json.dump({k:[q.get(f) for f in 'LR'] for k,q in feet.items()},open(sys.argv[3],'w'),separators=(',',':'))
    if len(sys.argv)>4: cells += [cells[0]*0]*(-len(cells)%7); cv2.imwrite(sys.argv[4],np.vstack([np.hstack(cells[i:i+7]) for i in range(0,len(cells),7)]))
    print(len(feet),'drawings')

if __name__=='__main__': main()
