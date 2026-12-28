"""The gestures of standing Sera: which frames of each film make one drawing and how long it stays.
Usage: python3 idle.py FILM_DIR OUT/plan.json   (FILM_DIR holds hair.mp4, yawn.mp4, jacket.mp4). Then NAME=idle python3 walk.py OUT/plan.json OUT"""
import json, os, sys
import cv2, numpy as np

FEET, METRE, ACTS, NEW, STILL = (627,1632), 953, ('hair','yawn','jacket'), 1.1, 1.6

# For gaps in walk.py, by drawing: x, y, radius of her raised cuff, which is no gap; with 1 the shaded side of a finger or her sleeve, where nothing is taken.
OWN = {**{n:[[-118,-605,24],[80,-608,14]] for n in range(67,82)},0:[[126.6,-509.6,1.7,1]],3:[[103,-662,6]],4:[[138,-732,12]],5:[[130,-785,34]],33:[[126.5,-565.3,3.2,1]],36:[[126,-506.3,3,1]],37:[[126.3,-508,3.3,1]],40:[[-98,-680,34]],41:[[-97,-748,20]],42:[[-42,-800,32]],51:[[135.7,-508.5,2.8,1]],53:[[128.7,-504.8,3,1]],54:[[128.7,-504.8,3,1]],55:[[-62,-790,40],[128,-505,2.8,1]],56:[[-62,-769,36],[127.3,-505.4,2.8,1]],57:[[-78,-688,36]],66:[[-135,-571,5],[96,-572,5]]}
OWN[67].append([-123,-535.5,4,1])
# White the rules leave in the narrowest gaps: x, y, radius and, for a line, its other end.
WHITE = {0:[[91.5,-674,1.8,95,-660]],5:[[-125.4,-517,1,-125.7,-514]],9:[[-120.8,-553,2.2,-120.6,-549]],10:[[-120.5,-553.5,2]],11:[[-120.5,-553.5,1.8]],13:[[-120.3,-554,1.6]],21:[[-121.3,-553,2.5,-122,-545]],25:[[-95,-672,2,-97.5,-662]],30:[[-94,-671,1.7,-95.6,-664.5]],33:[[98.8,-647,2,108.5,-616]],36:[[91.2,-671.5,2,92.5,-667.5]],37:[[91.3,-673.5,2,93.5,-665]],38:[[91.5,-673.5,2,93.7,-665]],40:[[127,-496,1.7],[127.9,-491.3,1.4],[125.6,-506.5,2]],41:[[-84.5,-706,4.5],[111.8,-575.5,1.4,112.8,-572]],42:[[136,-514,3.4]],47:[[105.5,-636,2,108.3,-624]],53:[[120,-542,1.5,121.4,-528]],54:[[120.3,-541,1.6,121.6,-528]],63:[[80.2,-667,1.8,82,-661]],64:[[78.5,-667.5,2,80.5,-659],[-134.3,-550.5,1.7]],65:[[77,-668,2,79,-660]],66:[[-134.4,-566.9,2.2],[-146,-529,2.4,-146,-533.5]],82:[[-98.8,-669.5,2,-101,-663],[-100,-675,1.5,-99,-670],[108.3,-569.5,1.5]],83:[[89.3,-669.5,1.8,90.7,-664.5],[114,-558,2,114.3,-554]]}
# White patches of the first drawing: beside the strand at her temple, at the hem of her skirt, by her thumb.
SCRAPS = [[-100,-1060,-58,-1005,70],[-125,-402,-90,-385,25],[-128,-535,-116,-508,80,1]]

def main():
    src,out = sys.argv[1:3]; D,acts,clips = [],{},{}
    for name in ACTS:
        path = os.path.join(src,name+'.mp4')
        if not os.path.exists(path): print(name,'missing'); continue
        cap = cv2.VideoCapture(path); small,runs = [],[]
        while True:
            ok,f = cap.read()
            if not ok: break
            small.append(cv2.resize(f,(311,415),interpolation=cv2.INTER_AREA).astype(np.float32))
        change = lambda a,b: float(np.sort(np.abs(a-b).max(2).ravel())[-1200:].mean()/10)
        for i,f in enumerate(small):
            if not runs or change(f,small[i-1])>NEW: runs.append([i,1])
            else: runs[-1][1] += 1
        away = [change(small[i],small[0]) for i,_ in runs]; busy = [j for j,v in enumerate(away) if v>STILL]; runs = runs[busy[0]:busy[-1]+1]
        clips[name] = os.path.abspath(path); acts[name] = [[len(D)+j,n] for j,(_,n) in enumerate(runs)]; D += [dict(clip=name,frame=i+n//2,x=FEET[0],y=FEET[1],metre=METRE,scraps=SCRAPS,open=[]) for i,n in runs]
        print(name,len(small),'frames',len(runs),'drawings',round(sum(n for _,n in runs)/24,2),'s; frames',[i for i,_ in runs]); print('  away from standing',[round(v,1) for v in away])
    for n in {*OWN,*WHITE}: D[n]['open'] = OWN.get(n,[])+[[x,y,q,-1,*to] for x,y,q,*to in WHITE.get(n,[])]
    D[66]['scraps'] = D[66]['scraps']+[[-158,-566,-126,-498,400,1]]
    json.dump(dict(clips=clips,drawings=D,head=dict(acts=acts)),open(out,'w')); print(len(D),'drawings')

if __name__=='__main__': main()
