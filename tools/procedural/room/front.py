"""The standing drawing with her face to the viewer, with eyes that move: the picture that the films of her gestures begin with, her two irises, the openings of her eyes and her closed eyes.
Usage: NAME=idle python3 front.py FILM_DIR OUT   (FILM_DIR: hair.mp4, yawn.mp4, jacket.mp4; writes OUT/front.js)"""
import base64, json, os, sys
import cv2, numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import walk as w

FEET, FILM, FINE = (627,1632), 953, 3
# Pixels of the film. iris: its middle and half its size; top and low: the edges of the lids; the closed eyes: frames of a blink in jacket.mp4.
EYES = [dict(iris=(588.4,254.2,10.1,10.4), top=[(569.5,253.5),(571,252.3),(575,251),(579,250.1),(588,249.6),(595,250.2),(599,252.2),(602.5,256)], low=[(569.5,255),(572,259.5),(575,262.5),(579,264.6),(584,265.8),(590,266.2),(596,265.6),(600,263.6),(602.5,259)]),
        dict(iris=(662.2,254.2,10.1,10.4), top=[(648,256),(651,252.4),(655,250.4),(662,249.6),(670,249.8),(675,250.8),(679,252),(680.5,253.5)], low=[(648,259),(650,263),(654,265.4),(660,266.2),(666,265.9),(671,264.6),(675,262.4),(678.5,259),(680.5,255)])]
SHUT, LIDS = (84,85,86), (556,226,694,276)

def frames(path, keep):
    cap = cv2.VideoCapture(path); out,i = [],0
    while i<=max(keep):
        ok,f = cap.read()
        if not ok: break
        if i in keep: out.append(f.astype(np.float32))
        i += 1
    return np.mean(out,0)

def eye(im, e):
    """im: the finished picture. Returns it with a white eye in place of the iris, the iris with its hidden top, the opening of the eye (both FINE times larger) and their place in the picture."""
    cx,cy,rx,ry = e['iris']; x0,y0,x1,y1 = [int(v) for v in (cx-19,cy-12,cx+20,cy+14)]; q = im[y0:y1,x0:x1,:3]; n = FINE; big = cv2.resize(q,None,fx=n,fy=n,interpolation=cv2.INTER_CUBIC); H,W = big.shape[:2]
    x = (np.arange(W)+.5)/n+x0; y = (np.arange(H)+.5)/n+y0; X,Y = np.meshgrid(x,y); edge = lambda p: np.interp(x,*zip(*p))[None]; pick = lambda b,u,v: cv2.remap(b,((u-x0)*n-.5).astype(np.float32),((v-y0)*n-.5).astype(np.float32),cv2.INTER_LINEAR)
    top,low = edge(e['top']),edge(e['low']); soft = lambda d,s: np.clip(d/s+.5,0,1); hole = soft(Y-top,1)*soft(low-Y,.9)*soft(X-e['low'][0][0],1.2)*soft(e['low'][-1][0]-X,1.2)
    r = np.hypot((X-cx)/rx,(Y-cy)/ry); disc = soft((1-r)*rx,.9)
    # The part of the iris under the lid: its shade beside the pupil, and its rim.
    show = float(np.interp(cx,*zip(*e['top'])))+1.3; shade = np.mean([pick(big,np.float32([[cx+t*rx*.55]]),np.float32([[show+.4]]))[0,0] for t in (-1,1)],0); rim = np.mean([pick(big,np.float32([[cx+t*rx*.9]]),np.float32([[cy+1]]))[0,0] for t in (-1,1)],0)
    t = soft(r-.8,.12)[...,None]; hidden = shade*(1-t)+rim*t; k = soft(show-Y,1)[...,None]
    # Past its rim the iris keeps the colour of the rim, so no white of the old place moves with it.
    s = np.minimum(1,.9/np.maximum(r,1e-3)); iris = pick(big,cx+(X-cx)*s,cy+(Y-cy)*s)*(1-k)+hidden*k
    # White between the whites on both sides, a little darker under the lid.
    v = np.clip(y,cy+1.2,cy+6.5); d = rx*np.sqrt(1-((v-cy)/ry)**2)+1.5; a,b = [pick(big,(cx+t*d)[:,None],v[:,None]) for t in (-1,1)]; t = np.clip((X-(cx-d[:,None]))/(2*d[:,None]),0,1)[...,None]; white = (a*(1-t)+b*t)*(1-.1*np.exp(-np.clip(Y-top,0,None)/1.2))[...,None]
    # The lid itself, without the iris that showed through its edge.
    lid = pick(big,X,np.minimum(Y,top-.7)); m = (soft((1.15-r)*rx,1.2)*soft(Y-top+1.6,1))[...,None]; h = (hole*soft(Y-top-.9,1))[...,None]; low_side = (Y>cy)[...,None]; clean = big*(1-m)+(white*h+np.where(low_side,big,lid)*(1-h))*m
    small = lambda b: cv2.resize(b.astype(np.float32),(x1-x0,y1-y0),interpolation=cv2.INTER_AREA); out = im.copy(); w8 = small(m)[...,None]; out[y0:y1,x0:x1,:3] = np.where(w8>.002,small(clean)+(q-small(big))*(1-w8),q)
    return out,np.dstack([iris,disc*255]),np.dstack([np.zeros((H,W,3)),hole*255]),(x0,y0,x1,y1)

def closed(im, blink):
    """Her closed eyes from a blink with a lowered head, laid over the face of the standing drawing."""
    x0,y0,x1,y1 = 545,200,705,330; a,b = [cv2.cvtColor(v.clip(0,255).astype(np.uint8),cv2.COLOR_BGR2GRAY) for v in (im,blink)]; M = np.float32([[1,0,-10],[0,1,24]]); keep = np.zeros_like(a); keep[y0:y1,x0:x1] = 255; keep[246:270,562:690] = 0
    _,M = cv2.findTransformECC(a,b,M,cv2.MOTION_AFFINE,(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,300,1e-6),keep,5)
    print('blink laid over by',M.round(3).tolist()); lid = cv2.warpAffine(blink,M,(im.shape[1],im.shape[0]),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP); m = np.zeros(im.shape[:2],np.float32)
    for e in EYES: cv2.ellipse(m,(int(round((e['low'][0][0]+e['low'][-1][0])/2)),256),(23,14),0,0,360,1.,-1)
    m = w.G(m,1.6)[...,None]; return im*(1-m)+lid*m

def main():
    import films.idle as idle
    src,out = sys.argv[1:3]; first = np.mean([frames(os.path.join(src,n+'.mp4'),(0,)) for n in ('hair','yawn','jacket')],0); shut = closed(first,frames(os.path.join(src,'jacket.mp4'),SHUT)); os.makedirs(out+'/frames',exist_ok=True); D = []
    for n,im in enumerate((first,shut)): cv2.imwrite(f'{out}/frames/{n:03d}.png',im.clip(0,255).round().astype(np.uint8)); D.append(w.task((n,dict(x=FEET[0],y=FEET[1],metre=FILM,scraps=idle.SCRAPS,open=[]))))
    read = lambda s: cv2.imdecode(np.frombuffer(base64.b64decode(s),np.uint8),-1); K = w.METRE/FILM; one,two = read(D[0]['image']),read(D[1]['image']); assert D[0]['box']==D[1]['box']; bx,by = D[0]['box'][:2]
    # From a pixel of the film to a pixel of the picture.
    U,V = [lambda v,f=f,b=b: (v-f+.5)*K-.5-b for f,b in ((FEET[0],bx),(FEET[1],by))]; x0,y0,x1,y1 = [int(round(f(v))) for f,v in zip((U,V,U,V),LIDS)]; base,parts = one.astype(np.float32),[]
    for e in EYES:
        a,b,c,d = e['iris']; e = dict(iris=(U(a),V(b),c*K,d*K),**{k:[(U(x),V(y)) for x,y in e[k]] for k in ('top','low')}); base,*p = eye(base,e); parts.append((e['iris'],*p))
    pack = lambda v,q: w.webp(v.clip(0,255).round().astype(np.uint8),q); at = lambda b: [round(float(v+(by if i%2 else bx)),2) for i,v in enumerate(b)]
    image,box = [pack(base,90),w.webp(two[y0:y1,x0:x1],92)],[D[0]['box'],at((x0,y0,x1,y1))]
    for _,iris,hole,b in parts: image += [pack(iris,94),pack(hole,94)]; box += [at(b)]*2
    head = dict(scale=1,metre=w.METRE,eyes=[[*at(i[:2]),round(i[2],2)] for i,*_ in parts],box=box,image=image)
    s = 'window.FRONT='+json.dumps(head,separators=(',',':'))+'\n'; open(out+'/front.js','w').write(s); print(len(s)//1024,'KB',head['eyes'],[[round(v) for v in b] for b in box])
    if os.environ.get('LOOK'):
        for n,v in enumerate(image+[D[0]['image']]): cv2.imwrite(f'{out}/{n}.png',read(v))

if __name__=='__main__': main()
