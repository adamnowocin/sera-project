"""Pictures to judge a drawing by, small enough to be shown (under 500 kB each).
python3 look.py ruler PICTURE OUT.jpg [x0 y0 x1 y1]           a part of a picture under a grid with its own pixel numbers, to read places off
python3 look.py spec CHARACTER.json OUT.jpg                    the eyes and boxes of a CHARACTER.json laid over the picture
python3 look.py pair DRAWING.json PICTURE OUT.jpg [x0 y0 x1 y1]   the picture beside the drawing, the same part of both (picture pixels)
python3 look.py parts DRAWING.json PICTURE OUT.jpg             the same, for the head, the middle, the hands' height and the feet at once
python3 look.py sheet OUT.jpg DRAWING.json ...                 many drawings in a row at one scale"""
import json, os, sys
import cv2, numpy as np
sys.dont_write_bytecode = True
import raster

BACK = (140,125,111)
def load(path):
    a = cv2.imread(path,-1)
    if a.ndim==3 and a.shape[2]==4: w = a[...,3:].astype(np.float32)/255; a = (a[...,:3]*w+np.array(BACK,np.float32)*(1-w)).astype(np.uint8)
    return a[...,:3] if a.ndim==3 else cv2.cvtColor(a,cv2.COLOR_GRAY2BGR)
def save(path, im, most=480000):
    q = 92
    while True:
        ok,b = cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,q])
        if len(b)<most: break
        if q>60: q -= 8
        else: im = cv2.resize(im,None,fx=.85,fy=.85,interpolation=cv2.INTER_AREA)
    open(path,'wb').write(b.tobytes()); print(path,im.shape[1],'x',im.shape[0])
def part(a, box, h=1200, w=1500):
    x0,y0,x1,y1 = [int(v) for v in box]; H,W = a.shape[:2]; c = np.full((y1-y0,x1-x0,3),BACK,np.uint8); l,t,r,b = max(0,x0),max(0,y0),min(W,x1),min(H,y1); c[t-y0:b-y0,l-x0:r-x0] = a[t:b,l:r]; k = min(h/(y1-y0),w/(x1-x0)); return cv2.resize(c,(max(1,round((x1-x0)*k)),max(1,round((y1-y0)*k))),interpolation=cv2.INTER_AREA if k<1 else cv2.INTER_CUBIC),k
def grid(im, box, k):
    x0,y0,x1,y1 = box; span = max(x1-x0,y1-y0); step = next(s for s in (5,10,20,50,100,200,500,1000,2000) if span/s<=16); im = im.copy()
    for axis,(a,b) in enumerate(((x0,x1),(y0,y1))):
        for v in range(int(np.ceil(a/step))*step,int(b)+1,step):
            p = round((v-a)*k); ends = ((p,0),(p,im.shape[0])) if axis==0 else ((0,p),(im.shape[1],p)); cv2.line(im,*ends,(60,60,230),1,cv2.LINE_AA); at = (p+3,14) if axis==0 else (3,p-3)
            for c,t in (((255,255,255),3),((0,0,160),1)): cv2.putText(im,str(v),at,cv2.FONT_HERSHEY_SIMPLEX,.45,c,t,cv2.LINE_AA)
    return im
def drawn(j, box, k):
    """The part of the picture's box as the drawing has it, k pixels to a picture pixel."""
    s = j['scale']; x,y = j['at']; b = [(box[0]-x)*s,(box[1]-y)*s,(box[2]-x)*s,(box[3]-y)*s]; return raster.paint(j,k/s,b,BACK)
def beside(j, a, box, h=1100, w=950):
    p,k = part(a,box,h,w); d = drawn(j,box,k); d = cv2.resize(d,p.shape[1::-1]) if d.shape!=p.shape else d; return np.hstack([p,np.full((p.shape[0],8,3),30,np.uint8),d])
def figure(j): x,y = j['at']; w,h = [v/j['scale'] for v in j['size']]; return x,y,x+w,y+h

if __name__=='__main__':
    if len(sys.argv)<4: sys.exit(__doc__)
    how,*o = sys.argv[1:]; box = lambda v,full: [float(q) for q in v] if len(v)==4 else full
    if how=='ruler': a = load(o[0]); b = box(o[2:],(0,0,a.shape[1],a.shape[0])); im,k = part(a,b); save(o[1],grid(im,b,k))
    elif how=='spec':
        from draw import through
        s = json.load(open(o[0])); a = load(os.path.join(os.path.dirname(os.path.abspath(o[0])),s['picture'])); out = []
        for e in s.get('eyes',[]):
            x,y,w,h = e['iris'][:4]; t = e['iris'][4] if len(e['iris'])>4 else 0; p = np.array([(x-w,y-h),(x+w,y+h),*e['lid'],*e['low']],float); m = max(w,h)*.8; b = [*(p.min(0)-m),*(p.max(0)+m)]; im,k = part(a,b,900,900); b = [int(v) for v in b]; go = lambda q: (np.array(q,float)-b[:2])*k; cv2.ellipse(im,(tuple(go((x,y))),(2*w*k,2*h*k),t),(40,40,240),2,cv2.LINE_AA); q = [*e.get('pupil',(x,y)),w*.34,h*.34]; q = q[:4] if len(e.get('pupil',()))>3 else [*q[:2],w*.34,h*.34]; cv2.ellipse(im,(tuple(go(q[:2])),(2*q[2]*k,2*q[3]*k),t),(40,220,240),2,cv2.LINE_AA)
            for n,c in (('lid',(40,200,40)),('low',(230,140,20))):
                q = np.array([go(v) for v in e[n]]); xs = np.linspace(q[:,0].min(),q[:,0].max(),40); cv2.polylines(im,[np.int32(np.stack([xs,through(q)(xs)],1))],False,c,2,cv2.LINE_AA); [cv2.circle(im,tuple(np.int32(v)),5,c,-1) for v in q]
            out.append(im)
        for w in s.get('swaps',[]): im,k = part(a,(w['box'][0]-60,w['box'][1]-60,w['box'][2]+60,w['box'][3]+60),700,900); p = round(60*k); cv2.rectangle(im,(p,p),(im.shape[1]-p,im.shape[0]-p),(200,40,200),2); out.append(im)
        h = max(i.shape[0] for i in out); save(o[1],np.hstack([cv2.copyMakeBorder(i,0,h-i.shape[0],0,8,cv2.BORDER_CONSTANT) for i in out]))
    elif how=='pair': j = json.load(open(o[0])); save(o[2],beside(j,load(o[1]),box(o[3:],figure(j)),1500,900))
    elif how=='parts':
        j = json.load(open(o[0])); a = load(o[1]); x0,y0,x1,y1 = figure(j); h = y1-y0; w = x1-x0; rows = [beside(j,a,(x0,y0+f*h,x1,y0+min(1,f+n)*h),620,900) for f,n in ((0,.16),(.14,.2),(.4,.2),(.8,.2))]; W = max(r.shape[1] for r in rows); save(o[2],np.vstack([cv2.copyMakeBorder(r,0,8,0,W-r.shape[1],cv2.BORDER_CONSTANT) for r in rows]))
    elif how=='sheet':
        some = [json.load(open(p)) for p in o[1:]]; k = min(900/max(j['size'][1] for j in some),2400/sum(j['size'][0] for j in some)); im = [raster.paint(j,k) for j in some]; h = max(i.shape[0] for i in im); save(o[0],np.hstack([cv2.copyMakeBorder(i,h-i.shape[0],0,0,6,cv2.BORDER_CONSTANT,value=BACK) for i in im]))
    else: sys.exit(__doc__)
