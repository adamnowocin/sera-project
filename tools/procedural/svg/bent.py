"""Sera at the desk and on the sofa, read from the 8K sheets (NB3) as the walk is. bent.json has for each drawing its sheet and the pieces of it that are her, where the sheet lies in the film (x, y, film pixels to one of the sheet), her face, her irises, and what was put right by hand; pass.json has the same for the drawings between the walk and the furniture (../pass/), with the film pixels to a metre, the place on the floor (metres), her size against the page and the number on the page.
bent.py read OUT [KEY ...]     the layers of the drawings KEY (all without KEY): OUT/KEY.pkl and the picture they come from, about a minute each
bent.py colour OUT [KEY ...]   from these the shapes in her colours: OUT/KEY.json, about 15 s each"""
import json, os, pickle, sys
from concurrent.futures import ProcessPoolExecutor
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE); sys.dont_write_bytecode = True
import keys, pen, pose, trace

SHEETS = f'{HERE}/../../../assets/characters/sera_body/room/bent'
FIGURES = {**json.load(open(f'{HERE}/bent.json')),**{k:f for k,f in json.load(open(f'{HERE}/pass.json')).items() if 'sheet' in f}}
PER = dict(desk=2.25*1600/4.52,write=2.70703*1600/4.52,sit=1.9*1600/5.15,lie=2.18*1600/5.15)     # film pixels to a metre
TALL = 7400                                      # her height standing, in pixels at keys.METRE

def figure(k):
    """One figure cut out of its sheet: colours, mask, the corner on the sheet, pixels to one of the sheet, and her face."""
    f = FIGURES[k]; a = cv2.imread(f'{SHEETS}/{f["sheet"]}.webp',-1); H,W = a.shape[:2]; q = f['film'][2]
    small = cv2.resize(a[...,3],(W//8,H//8),interpolation=cv2.INTER_AREA); l = cv2.connectedComponents((small>76).astype(np.uint8))[1]; own = np.isin(l,f['parts']); y,x = np.nonzero(own); y0,y1,x0,x1 = max(0,y.min()-4),min(H//8,y.max()+5),max(0,x.min()-4),min(W//8,x.max()+5)
    free = (cv2.dilate(own.astype(np.uint8),np.ones((7,7)))>0)&((l==0)|own); free = cv2.resize(free[y0:y1,x0:x1].astype(np.uint8),None,fx=8,fy=8,interpolation=cv2.INTER_NEAREST); c = a[y0*8:y1*8,x0*8:x1*8]
    al = (c[...,3]*free).astype(np.float32)[...,None]/255; z = keys.METRE/((f.get('metre') or PER[k.split('_')[0]])/q); how = cv2.INTER_AREA if z<1 else cv2.INTER_CUBIC; p = cv2.resize(c[...,:3]*al,None,fx=z,fy=z,interpolation=how); m = cv2.resize(al,p.shape[1::-1],interpolation=how).clip(0,1)
    return (p/np.maximum(m,.02)[...,None]).clip(0,255).astype(np.uint8),m,(int(x0*8),int(y0*8)),z,[(v-o*8)*z for v,o in zip(f['face'],(x0,y0))]

def read(job):
    out,k = job; cv2.setNumThreads(1); f = FIGURES[k]; c,m,at,z,face = figure(k); down = pose.depth(pose.parts(c,m,face)[0])
    cv2.imwrite(f'{out}/{k}_src.jpg',(c*m[...,None]+np.array([190,170,150])*(1-m[...,None])).astype(np.uint8),[cv2.IMWRITE_JPEG_QUALITY,90])
    pickle.dump((keys.layers(c,m,f['eyes'],(*face,f.get('lean',0))),c.shape,at,z,f['film'],down),open(f'{out}/{k}.pkl','wb')); print(k,flush=True)

def colour(job):
    out,k = job; cv2.setNumThreads(1); f = FIGURES[k]; raw,(h,w,_),at,z,film,down = pickle.load(open(f'{out}/{k}.pkl','rb')); b = keys.Bent(down,TALL,pose.K); a = cv2.imread(f'{out}/{k}_src.jpg')
    d = keys.honest(keys.locks(keys.coloured(*raw,b),a,b),a); d = keys.gaps(keys.lifted(keys.mended(keys.shaded(d,a),a,b),a,b),b)
    d = keys.opened(keys.dyed(keys.repainted(d,f.get('paint',[])),a,f.get('dye',[])),f.get('open',[])); d = keys.stroked(keys.cleared(keys.legs(d,lambda: a,b),f.get('clear',[])),f.get('stroke',[])); d = pen.held(d,*f['pen']) if 'pen' in f else d; d = keys.light(keys.whites([[s for s in l if s[1]] for l in d]))
    json.dump(dict(unit=8,size=[w,h],at=list(map(int,at)),z=z,film=film,layers=[len(l) for l in d],shapes=trace.pack(sum(d,[]),8)),open(f'{out}/{k}.json','w')); print(k,flush=True)

if __name__=='__main__':
    what,out,ks = sys.argv[1],sys.argv[2],sys.argv[3:] or list(FIGURES); os.makedirs(out,exist_ok=True)
    with ProcessPoolExecutor(min(3,os.cpu_count())) as p: list(p.map(dict(read=read,colour=colour)[what],[(out,k) for k in ks]))
