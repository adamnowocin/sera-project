"""Sera walking and turning as pictures straight from the films, all at one scale and on their own feet.
Usage: python3 walk.py PLAN.json OUT_DIR   (from the klasa-f directory, after films/steps.py). Writes OUT_DIR/walk.js and, with LOOK=1, OUT_DIR/NNN.png
Every drawing is kept with the place of its box around the point of the floor she stands on. HEAD=1 writes only a changed plan into a finished walk.js; DROP=3,5 leaves out pictures the page never shows; ONLY=3,5 cuts these again and puts them into a finished walk.js. NAME=idle writes idle.js instead (the gestures, after films/idle.py)."""
import json, os, sys
from multiprocessing import get_context
import cv2, numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
from green import crisp, webp, disc, grey, step, G, INK

HAIR = np.float32([57,47,45])/grey(np.float32([57,47,45]))
NAME = os.environ.get('NAME','walk')
DEEP = 160 if NAME=='idle' else 64                # the darkest green that is still the background: the walking films have a shadow on the floor
SLITS = []
METRE = 700                                       # pixels of a picture for a metre of the room

def screen(im):
    """The green behind her, with its lines and her shadow: from the pure green around every pixel. A very dark green is her outline."""
    f = im.astype(np.float32); pure = (f[...,1]-np.maximum(f[...,0],f[...,2]))/np.maximum(f[...,1],1)
    m = cv2.erode(((pure>np.median(pure[:40])*.86)&(f[...,1]>DEEP)).astype(np.uint8),disc(1)).astype(np.float32); out = np.zeros_like(f); left = np.ones(m.shape,np.float32)
    for s in (2,8,40):
        w = G(m,s); c = np.dstack([G(f[...,i]*m,s) for i in range(3)])/(w[...,None]+1e-4); t = left*np.clip(w*(6 if s<40 else 1e4),0,1); out += c*t[...,None]; left -= t
    return out+left[...,None]*np.median(f[:40].reshape(-1,3),0),m

over = lambda f: f[...,1]-np.maximum(f[...,0],f[...,2])

def scraps(b, s, at, places):
    """White patches the drawing or the film left between her and the green, in the places given in the plan: x0, y0, x1, y1 around her feet and the largest size. A sixth value: the patch runs on past the place, so only the part inside goes, with the pale line along the green."""
    y,green = grey(b),over(b)>over(s)*.45; warm = b[...,2]-b[...,0]; white = (y>150)&~green&(warm<30); out = np.zeros(y.shape,np.float32); v,u = np.mgrid[:y.shape[0],:y.shape[1]]; u,v = u+at[0],v+at[1]
    for x0,y0,x1,y1,most,*cut in places:
        inside = (u>x0)&(u<x1)&(v>y0)&(v<y1); k,l,st,ce = cv2.connectedComponentsWithStats((white&(inside if cut else True)).astype(np.uint8))
        for j in range(1,k):
            if x0<ce[j][0]+at[0]<x1 and y0<ce[j][1]+at[1]<y1 and st[j,4]<most and warm[l==j].mean()<24: out[l==j] = 1
        if cut: out[inside&(y>130)&~green&(b[...,1]>b[...,2]+2)] = 1
    return out

def outward(m, green, x0, y0, side):
    """How far it is from a patch to the green on the outer side of her: an arm away for a gap, a line away for the arm itself."""
    d = []
    for j,row in enumerate(m):
        u = np.where(row)[0]
        if len(u): g = green[y0+j,x0+u[-1]:] if side>0 else green[y0+j,:x0+u[0]+1][::-1]; d.append(np.argmax(g) if g.any() else len(g))
    return np.percentile(d,70)

def gaps(b, s, at, keep=(), light=None, ringed=.9):
    """The gaps between her arms and her body, and between her hands and her skirt, that the first picture of a film had white: pale, tall and closed in by her outline or by the green, below her chest; or of any shape where nothing divides it from the green. keep: her own pale places, a cuff or the far sleeve, as (x, y, radius); with 1 after them nothing at all is taken inside, with -1 what is pale there is background, up to the lines around it and as far as a second point where one follows."""
    y,green = grey(b),over(b)>over(s)*.45; warm = b[...,2]-b[...,0]; core = ((y>186)&~green).astype(np.uint8); k,l,st,ce = cv2.connectedComponentsWithStats(core,connectivity=4); beside = cv2.dilate(green.astype(np.uint8),disc(2))>0; near = (cv2.erode(y,np.ones((5,5)))<140)|beside; out = np.zeros(y.shape,np.uint8)
    for i in range(1,k):
        x0,y0,w,h,n = st[i]; X,Y = ce[i][0]+at[0],ce[i][1]+at[1]
        if n<12 or not -830<Y<-430 or not 30<abs(X)<(125 if Y<-640 else 999) or any(np.hypot(X-u,Y-v)<q for u,v,q,*w_ in keep if w_[:1]!=[-1]): continue
        at_i = np.s_[y0:y0+h,x0:x0+w]; m = l[at_i]==i; p = np.pad(m,1).astype(np.uint8); ring = (p-cv2.erode(p,np.ones((3,3),np.uint8)))[1:-1,1:-1]>0
        if Y>-740 or beside[at_i][ring].mean()<.25:
            if h<1.25*w or Y<-800 or (-700<Y<-655 and h<34) or outward(m,green,x0,y0,X)<12: continue
        if np.median(warm[at_i][m])<26 and np.median(y[at_i][m])>200 and near[at_i][ring].mean()>ringed: out[l==i] = 1
    # On into the narrow ends, where the two outlines meet.
    thin = ((y>140)&~green&(warm<24)&near).astype(np.uint8)
    for _ in range(5 if out.any() else 0): out |= cv2.dilate(out,np.ones((3,3),np.uint8))&thin
    # By her hands the softer films fill the gap with grey and green in patches: from any of them on to the lines around.
    v,u = np.mgrid[:y.shape[0],:y.shape[1]]; hand = (v+at[1]>-640)&(v+at[1]<-470)&(np.abs(u+at[0])>85); pale = (hand&~green&(y>140)&(G(b[...,1]-b[...,2],.8)>-.3)&(y<216)).astype(np.uint8); k,l,st,ce = cv2.connectedComponentsWithStats(pale,connectivity=4)
    for i in range(1,k):
        x0,y0,w,h,n = st[i]; m = l[y0:y0+h,x0:x0+w]==i
        if n>=8 and outward(m,green,x0,y0,ce[i][0]+at[0])>=14 and (h>1.6*w or (light is not None and light[l==i].any())): out[l==i] = 1
    grey_ = ((y>112)&~green&(warm<16)&(b[...,1]>=b[...,2]-1)&hand).astype(np.uint8)
    for _ in range(2): out |= cv2.dilate(out,np.ones((3,3),np.uint8))&grey_
    # Small islands left in the open.
    free = cv2.dilate((green|(out>0)).astype(np.uint8),disc(2))>0; k,l,st,ce = cv2.connectedComponentsWithStats(((y>150)&(warm<22)&~green&(out==0)).astype(np.uint8),connectivity=4)
    for i in range(1,k):
        x0,y0,w,h,n = st[i]
        if n>160 or not -800<ce[i][1]+at[1]<-430 or abs(ce[i][0]+at[0])<30: continue
        m = l[y0:y0+h,x0:x0+w]==i; p = np.pad(m,1).astype(np.uint8); ring = (p-cv2.erode(p,np.ones((3,3),np.uint8)))[1:-1,1:-1]>0
        if free[y0:y0+h,x0:x0+w][ring].mean()>.55 and outward(m,green,x0,y0,ce[i][0]+at[0])>=12: out[l==i] = 1
    # Narrow slits, a line of white between two outlines: under the flap of her pocket, between her sleeve and her skirt, in the bend of her elbow. In the walk buttons and flaps look the same, so there they are given by hand.
    row = np.ones((1,6),np.uint8); sides = np.maximum(cv2.erode(y,row,anchor=(5,0)),cv2.erode(y,row,anchor=(0,0))); slim = ((y>64)&(y-sides>14)&(sides<112)&~green&(out==0)&(warm<.075*y+np.where((v+at[1]>-560)&(v+at[1]<-518),14,8))&(np.abs(u+at[0])>76)&(np.abs(u+at[0])<150)&(v+at[1]>-815)&(v+at[1]<-505)).astype(np.uint8); tall = cv2.morphologyEx(slim,cv2.MORPH_OPEN,np.ones((3,1),np.uint8)); k,l,st,ce = cv2.connectedComponentsWithStats(slim)
    for i in range(1,k if NAME=='idle' else 0):
        x0,y0,w,h,n = st[i]; m = l[y0:y0+h,x0:x0+w]==i
        if n>=5 and h>=1.3*w and n<2.7*h and y[l==i].max()>84 and not any(np.hypot(ce[i][0]+at[0]-u_,ce[i][1]+at[1]-v_)<q for u_,v_,q,*w_ in keep if w_[:1]!=[-1]) and outward(m,green,x0,y0,ce[i][0]+at[0])>=12: out[(l==i)&(tall>0)] = 1; SLITS.append((round(ce[i][0]+at[0]),round(ce[i][1]+at[1]),int(w),int(h),int(n),int(y[l==i].max()),int(warm[l==i].mean())))
    for x_,y_,q,*what in keep:
        if not what: continue
        dx,dy = (what[1]-x_,what[2]-y_) if what[1:] else (0,0); t = np.clip(((u+at[0]-x_)*dx+(v+at[1]-y_)*dy)/max(dx*dx+dy*dy,1),0,1); far = np.hypot(u+at[0]-x_-t*dx,v+at[1]-y_-t*dy)
        if what[0]>0: out[far<q] = 0; continue
        _,l = cv2.connectedComponents(((far<q)&(y>(105 if q>=1.5 else 80))).astype(np.uint8),connectivity=4); out[np.isin(l,np.setdiff1d(l[far<1.2],[0]))] = 1
    return out

def cut(a, c, b, gap):
    """Her outline beside a gap, without the white in it: only as far as the darkest line of the outline."""
    y = grey(b); g = gap.astype(np.float32); white = G(y*g*(y>186),4)/(G(g*(y>186),4)+1e-3); white = np.where(white>150,white,225); deep = np.minimum(cv2.erode(y,np.ones((5,5))),135); t = np.clip((y-deep)/np.maximum(white-10-deep,20),0,1); seen = gap>0; a = np.where(seen,np.minimum(a,1-t),a); low = np.where(seen,y,999); line = seen.copy()
    for _ in range(3):
        side = (cv2.dilate(seen.astype(np.uint8),np.ones((3,3),np.uint8))>0)&~seen; side &= y<=cv2.erode(np.where(seen,low,999).astype(np.float32),np.ones((3,3)))+1; a = np.where(side,np.minimum(a,1-t),a); low = np.where(side,y,low); seen |= side; line |= side
    m = line&(t>.03); c = np.where(m[...,None],np.clip((c-t[...,None]*np.dstack([white]*3))/np.maximum(1-t,.25)[...,None],14,None).clip(None,np.dstack([deep*.92,deep*.97,deep*1.12])+12),c)
    # Specks of a pixel or two that the noise of the film leaves in the open; in the gestures a small warm place is the tip of a finger.
    k,l,st,_ = cv2.connectedComponentsWithStats((a>.02).astype(np.uint8)); a = np.where(np.isin(l,np.where(st[:,4]<14)[0]),0,a)
    k,l,st,_ = cv2.connectedComponentsWithStats(((a>.1)&(grey(c)>118)).astype(np.uint8),connectivity=4); by = np.unique(l[cv2.dilate(gap.astype(np.uint8),disc(3))>0]); a = np.where(np.isin(l,[i for i in by if i and st[i,4]<12 and (NAME!='idle' or st[i,4]<4 or (b[...,2]-b[...,0])[l==i].mean()<26)]),0,a)
    return a,c

def matte(b, s, at=(0,0), places=(), open_=None):
    """How much of every pixel is her, and her colour there. A film keeps colours at half the resolution of the lines, so beside the green the colour comes from her own dark and light places close by, and only the brightness from the pixel."""
    far = 1-np.clip(G(over(b),1.1)/(over(s)*.94),0,1); d = s-INK; dark = np.clip((((s-b)*d).sum(-1)/(d*d).sum(-1)-.05)/.88,0,1); a = np.maximum(dark*step(.05,.22,far),step(.45,.85,far))
    y,ys = grey(b),grey(s); o = G(over(b),1); raw = b
    light = cv2.morphologyEx(((o>3.5)&(o<over(s)*.3)&(y>150)).astype(np.uint8),cv2.MORPH_OPEN,disc(2))
    # The white of her own cuff, with green spilled on its end, is no gap.
    k,l,st,ce = cv2.connectedComponentsWithStats(light); green = over(b)>over(s)*.45
    for i in range(1,k):
        x0,y0,w,h,_ = st[i]; X,Y = ce[i][0]+at[0],ce[i][1]+at[1]
        if abs(X)>100 and -640<Y<-480 and y[l==i].mean()>215 and outward(l[y0:y0+h,x0:x0+w]==i,green,x0,y0,X)<6: light[l==i] = 0
    gap = None if open_ is None else gaps(b,s,at,open_,light)
    # A gap between her arm and her body that the film filled with a pale green.
    if gap is not None: light = light*(1-cv2.dilate(gap,disc(3)))
    if places: light = np.maximum(light,scraps(b,s,at,places))
    for X,Y,q,*what in open_ or ():
        if what[:1]==[1]: v,u = np.mgrid[:y.shape[0],:y.shape[1]]; light[np.hypot(u+at[0]-X,v+at[1]-Y)<q] = 0
    if light.any(): a = a*(1-G(cv2.dilate(light,disc(1)).astype(np.float32),.7)*(1-step(.15,.5,dark) if places else 1)).clip(0,1)
    own = np.clip((y-(1-a)*ys)/np.maximum(a,.2),14,255); sure = cv2.erode(((far>.975)&(a>.99)).astype(np.uint8),disc(3)).astype(np.float32); tone = []
    for low in (True,False):
        m = sure*((y<88) if low else (y>125)); w = G(m,7)[...,None]; base = INK if low else np.float32([205,222,236]); c = np.dstack([G(b[...,i]*m,7) for i in range(3)])+base*2e-3; tone.append(c/np.maximum(grey(c),1e-3)[...,None])
    t = step(80,140,own)[...,None]; c = (tone[0]*(1-t)+tone[1]*t)*own[...,None]; m = (far>.97).astype(np.uint8); m = G(1-np.where(own<110,cv2.erode(m,disc(5)),cv2.erode(m,disc(2))).astype(np.float32),1)[...,None]
    c = b*(1-m)+c*m; y = grey(c); w = ((1-step(85,115,y))*step(-.5,2.5,G(c[...,1]-(c[...,0]+c[...,2])/2,1.5)))[...,None]; w[int(len(w)*.42):] = 0
    # Fast hair takes on some of the green: dark places above her waist get the tone of her hair.
    c = c*(1-w)+HAIR*y[...,None]*w
    # The green around her still shows a little in the navy of her hair and skirt close to the edge.
    b,g,r = [c[...,i] for i in range(3)]; t = np.maximum(g-(b+r)/2+.09*y,0)*step(3,9,G(b-r,1.5))*(1-step(85,115,y))
    b,g,r = b+.587*t,g-.413*t,r+.587*t
    # A gap between her fingers keeps some green: no colour of hers is greener than her gold.
    if NAME=='idle': g = np.where(r>=b,np.minimum(g,b+.64*(r-b)+2),g)
    c = np.dstack([b,g,r]).clip(0,255); return cut(a,c,raw,gap) if gap is not None and gap.any() else (a,c)

def task(q):
    cv2.setNumThreads(1); n,d = q; im = cv2.imread(os.path.join(sys.argv[2],'frames',f'{n:03d}.png')); s,_ = screen(im); K = METRE/d['metre']
    y,x = np.where(cv2.morphologyEx((over(im.astype(np.float32))<over(s)*.5).astype(np.uint8),cv2.MORPH_OPEN,disc(2))>0); X0,Y0,X1,Y1 = max(x.min()-14,0),max(y.min()-14,0),min(x.max()+15,im.shape[1]),min(y.max()+15,im.shape[0])
    SLITS.clear(); b = crisp(im[Y0:Y1,X0:X1].astype(np.float32),K,3,1.5 if K>1 else .9); a,c = matte(b,cv2.resize(s[Y0:Y1,X0:X1],(b.shape[1],b.shape[0]),interpolation=cv2.INTER_LINEAR),((X0-d['x'])*K,(Y0-d['y'])*K),d.get('scraps',()),d.get('open'))
    if SLITS and os.environ.get('LOOK'): print(n,*SLITS,flush=True)
    k,l,st,_ = cv2.connectedComponentsWithStats((a>.35).astype(np.uint8)); big = 1+np.argmax(st[1:,4]); a = np.where(cv2.dilate((l==big).astype(np.uint8),disc(6))>0,a,0); a[a<.03] = 0
    # Past her edge the colour goes on, so that nothing else shows when the page makes the picture smaller.
    m = (a>.5).astype(np.float32); w = G(m,3)[...,None]; near = np.dstack([G(c[...,i]*m,3) for i in range(3)])/(w+1e-3); c = np.where(a[...,None]>.08,c,near); b = np.dstack([c,a*255])
    y,x = np.where(a>.02); x0,y0,x1,y1 = x.min(),y.min(),x.max()+1,y.max()+1; b = b[y0:y1,x0:x1].round().clip(0,255).astype(np.uint8)
    at = [round(float((X0-d['x']+.5)*K+x0-.5),1),round(float((Y0-d['y']+.5)*K+y0-.5),1)]
    if os.environ.get('LOOK'): cv2.imwrite(os.path.join(sys.argv[2],f'{n:03d}.png'),b)
    return dict(box=[*at,round(at[0]+b.shape[1],1),round(at[1]+b.shape[0],1)],image=webp(b,86))

def main():
    P = json.load(open(sys.argv[1])); D,out = P['drawings'],sys.argv[2]
    if os.environ.get('HEAD'):
        t = os.path.join(out,NAME+'.js'); w = json.loads(open(t).read()[len(f'window.{NAME.upper()}='):]); w.update(P['head']); gone = {int(v) for v in os.environ.get('DROP','').split(',') if v}
        w['image'] = [0 if k in gone else v for k,v in enumerate(w['image'])]; w['walk'] = [q for q in w['walk'] if q[0] not in gone]; open(t,'w').write(f'window.{NAME.upper()}='+json.dumps(w,separators=(',',':'))); return print(len(D)-len(gone),'drawings',round(os.path.getsize(t)/1e6,2),'MB')
    os.makedirs(os.path.join(out,'frames'),exist_ok=True)
    todo = [int(v) for v in os.environ['ONLY'].split(',')] if os.environ.get('ONLY') else range(len(D))
    for clip in {D[n]['clip'] for n in todo}:
        want = {}; [want.setdefault(D[n]['frame'],[]).append(n) for n in todo if D[n]['clip']==clip]; cap = cv2.VideoCapture(P['clips'][clip]); i = 0
        while want:
            ok,f = cap.read()
            if not ok: raise SystemExit(f'{clip}: no frame {list(want)}')
            for n in want.pop(i,[]): cv2.imwrite(os.path.join(out,'frames',f'{n:03d}.png'),f,[cv2.IMWRITE_PNG_COMPRESSION,1])
            i += 1
    with get_context('spawn').Pool(4) as p: R = p.map(task,[(n,D[n]) for n in todo],chunksize=2)
    json.dump(dict(scale=1,metre=METRE,**P['head'],box=[r['box'] for r in R]),open(os.path.join(out,'head.json'),'w')); t = os.path.join(out,NAME+'.js')
    if len(R)<len(D) and os.path.exists(t):
        w = json.loads(open(t).read()[len(f'window.{NAME.upper()}='):])
        for n,r in zip(todo,R): w['box'][n] = r['box']; w['image'][n] = r['image'] if w['image'][n] else 0
        open(t,'w').write(f'window.{NAME.upper()}='+json.dumps(w,separators=(',',':')))
    if len(R)==len(D): open(t,'w').write(f'window.{NAME.upper()}='+json.dumps(dict(scale=1,metre=METRE,**P['head'],box=[r['box'] for r in R],image=[r['image'] for r in R]),separators=(',',':')))
    print(len(R),'drawings',round(sum(len(r['image']) for r in R)/1e6,2),'MB')

if __name__=='__main__': main()
