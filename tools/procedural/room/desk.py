"""The desk scenes straight from the film: Sera alone, without the chair and the flat desk behind her, and the shade she throws on the chair.
Usage: python3 desk.py OUT_DIR NAME=WORK_DIR ...   (NAME: desk or write, after film.py draw, near.py, legs.py and cutout.py WORK_DIR chair). Writes OUT_DIR/NAME.js and, with LOOK=1, OUT_DIR/NAME/NNN.png; ONLY=3,5 makes just these pictures
Beside the chair and the desk the outline is mixed with their colour. There it is taken apart and put on green, so one key serves the whole picture."""
import json, os, sys
from multiprocessing import get_context
import cv2, numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE); OUT = sys.argv[1]; WORK = dict(a.split('=') for a in sys.argv[2:])
from green import key, crisp, webp, G, INK

SCALE = dict(desk=1.25,write=1.05)                # pixels of a picture for a pixel of the film
SHADE = .62                                       # how much of the shade on the flat chair falls on the painted one
disc = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
grown = lambda m,r: cv2.dilate(m.astype(np.uint8),disc(r))>0
P = lambda n,*p: os.path.join(WORK[n],*p)

def spread(f, m, s):
    """The colour around every pixel, taken only from the places in m."""
    m = m.astype(np.float32); w = G(m,s); return np.dstack([G(f[...,i]*m,s) for i in range(3)])/(w[...,None]+1e-5),w

def colours(im):
    f = im.astype(int); b,g,r = f[...,0],f[...,1],f[...,2]
    low = np.minimum(b,r)-g; return (g-b>35)&(g-r>35),(low>16)&(low>.3*f.max(-1))     # green, magenta

def lines(plate):
    """The ink of the flat desk in the empty set."""
    green,magenta = colours(plate); s = green|magenta; return (grown(green,3)&grown(magenta,3))|grown((cv2.morphologyEx(s.astype(np.uint8),cv2.MORPH_CLOSE,disc(6))>0)&~s&grown(magenta,5),2)

def stubs(im, her, ink):
    """Ends of the desk's lines that stay where they touch her: thin and dark, and all of it on such a line."""
    thin = her&~grown(cv2.morphologyEx(her.astype(np.uint8),cv2.MORPH_OPEN,disc(4)),1)&(im.max(-1)<120); _,l,s,_ = cv2.connectedComponentsWithStats(thin.astype(np.uint8)); on = np.bincount(l.ravel(),grown(ink,1).ravel()); return np.r_[False,(on[1:]>s[1:,4]*.8)&(s[1:,4]<260)][l]

def alone(im, her, plate):
    """The drawing with green in place of the chair, the desk and its lines."""
    f = im.astype(np.float32); green,magenta = colours(im); screen = np.median(f[green],0); her = her&~magenta; her = her&~stubs(im,her,lines(plate)); other = ~her&~green&(magenta|grown(~colours(plate)[0],2))
    pure = other&~grown(her,1); back,w = spread(f,pure,2.2); far,_ = spread(f,pure,9); back = np.where((w>.02)[...,None],back,far); rim = grown(other,3)&(her|grown(her,1)); d = back-INK
    t = np.clip((((back-f)*d).sum(-1)/((d*d).sum(-1)+1)-.08)/.84,0,1); core = her&~grown(other,2); inner = her&(grey_(f)>grey_(back)+14); a = np.where(core|inner,1,t)
    tone,_ = spread(f,core&(f.max(-1)<110),4); inside,sure = spread(f,core,3); own = np.where((f.max(-1)<150)[...,None],np.minimum((f-(1-a[...,None])*back)/np.maximum(a,.3)[...,None],tone*.6+INK*.4+10),f).clip(8,255)
    # Beside the magenta desk the share of its colour says how much of a pixel is hers.
    low = lambda q: np.minimum(q[...,0],q[...,2])-q[...,1]; share = np.where(low(back)>60,np.clip((low(f)-7)/np.maximum(low(back)-7,1),0,1),0)*(grown(other,6)&~green); less = 1-share; clean = ((f-share[...,None]*back)/np.maximum(less,.25)[...,None]).clip(8,255); clean[...,1] = np.maximum(clean[...,1],np.minimum(clean[...,0],clean[...,2])-7)
    own = np.where((share>.02)[...,None],np.where((f.max(-1)<150)[...,None],np.minimum(clean,own+40),clean),own); own = np.where(((share>.02)&(sure>.02))[...,None],np.minimum(own,inside*np.where(grey_(inside)<110,.8,1)[...,None]+4),own); a = np.minimum(a,less)
    out = np.where(other[...,None]&~rim[...,None],screen,f); edge = (rim&~core&~inner)|((share>.02)&~(other&~rim)); out = np.where(edge[...,None],own*a[...,None]+screen*(1-a[...,None]),out); return out.round().clip(0,255).astype(np.uint8),other,screen

grey_ = lambda f: f@np.float32([.114,.587,.299])

def shade(im, plate, other):
    """How dark her shade makes the wood of the chair."""
    f,b = G(im.astype(np.float32),1.2),G(plate.astype(np.float32),1.2); wood = (plate[...,2].astype(int)-plate[...,0]>45)&(plate[...,2]>105)&(plate[...,0]<130)&other&(f[...,2]-f[...,0]>30); q = np.clip(1-(grey_(f)+4)/(grey_(b)+4),0,.6); q[q<.05] = 0; q,w = q*wood,wood.astype(np.float32); return G(q,2)/(G(w,2)+.05)

def task(q):
    cv2.setNumThreads(1); n,j = q; im = cv2.imread(P(n,'drawings',f'{j:03d}.png')); her = cv2.imread(P(n,'her',f'{j:03d}.png'),0)>127; plate = cv2.imread(os.path.join(HERE,'../../..',json.load(open(P(n,'plan.json')))['still']))
    f,other,screen = alone(im,her,plate); a,c = key(f,screen); a = np.where(grown(her,2)|~grown(~colours(plate)[0],4),a,0); k,l,s,_ = cv2.connectedComponentsWithStats((a>.05).astype(np.uint8)); a = np.where(np.r_[False,s[1:,4]>40][l],a,0)
    c[...,1] = np.maximum(c[...,1],np.minimum(c[...,0],c[...,2])-7)
    # Where nothing is left of a pixel its colour comes from beside it, or the enlarging would draw the green in.
    near,_ = spread(c,a>.5,2.2); c = np.where(a[...,None]>.12,c,near)
    if SHADE: dark = shade(im,plate,other)*SHADE*(1-a); both = a+dark; c = np.where(both[...,None]>0,(c*a[...,None]+np.float32([14,18,30])*dark[...,None])/np.maximum(both,1e-3)[...,None],c); a = both
    y,x = np.where(a>.03); x0,y0,x1,y1 = max(int(x.min())//4*4-4,0),max(int(y.min())//4*4-4,0),min(int(x.max())//4*4+8,im.shape[1]),min(int(y.max())//4*4+8,im.shape[0]); big = crisp(np.dstack([c,a*255])[y0:y1,x0:x1].astype(np.float32),SCALE[n]).round().clip(0,255).astype(np.uint8)
    if os.environ.get('LOOK'): os.makedirs(os.path.join(OUT,n),exist_ok=True); cv2.imwrite(os.path.join(OUT,n,f'{j:03d}.png'),big); json.dump([x0,y0,x1,y1],open(os.path.join(OUT,n,f'{j:03d}.json'),'w'))
    return dict(box=[x0,y0,x1,y1],image=webp(big,88))

if __name__=='__main__':
    os.makedirs(OUT,exist_ok=True)
    for n in WORK:
        plan = json.load(open(P(n,'plan.json'))); only = os.environ.get('ONLY'); todo = [int(v) for v in only.split(',')] if only else range(len(plan['drawings']))
        with get_context('spawn').Pool(4) as p: R = p.map(task,[(n,j) for j in todo],chunksize=2)
        if only: continue
        head = dict(scale=SCALE[n],frames=plan['head']['frames'],soles=json.load(open(P(n,'soles.json'))),box=[r['box'] for r in R],image=[r['image'] for r in R])
        open(os.path.join(OUT,n+'.js'),'w').write(f'window.{n.upper()}='+json.dumps(head,separators=(',',':'))); print(n,len(R),'pictures',round(sum(len(r['image']) for r in R)/1e6,2),'MB')
