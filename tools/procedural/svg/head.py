"""The head that looks at the cursor, read from the frames of the head films the way the standing Sera is. The frames are the drawings of film/build.py;
the ways between them, the irises and the openings of her eyes come from the data that film/gaze.py made (HEAD.json, HEAD.raw: its two halves).
head.py open GAZE.js HEAD.json HEAD.raw            unpacks what film/gaze.py wrote
head.py lids OUT T1 T4 T5 T6 HEAD.json             how her eyes are open in all the drawings and her lashes: OUT/lids.*
head.py read OUT T1 T4 T5 T6 HEAD.json [N ...]     the layers of the drawings N (all without N): OUT/N.pkl, about a minute each
head.py colour OUT T1 T4 T5 T6 HEAD.json [N ...]   from these the shapes in her colours: OUT/N.json
head.py parts OUT T1 T4 T5 T6 HEAD.json [N ...]    what of the drawing is her head, her neck and her pony tail, for a body that stands still: added to OUT/N.json
head.py pack OUT HEAD.json HEAD.raw BODY.json data/head.js    everything the page needs, with the body of torso.py"""
import base64, gzip, json, os, pickle, re, sys
from concurrent.futures import ProcessPoolExecutor
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE,f'{HERE}/../film']; sys.dont_write_bytecode = True
from scipy import ndimage
from shapely.affinity import translate
from shapely.geometry import Polygon
from skimage import measure
import keys, pose, trace

Z,TALL,LOW = 1.25,7400,1413                      # frame pixels to those of keys.METRE; her height standing; the last row of the frame that is hers
up = lambda q: cv2.resize(q,None,fx=Z,fy=Z,interpolation=cv2.INTER_CUBIC)
disc = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2)

def picture(n, films):
    import gaze
    keep,sys.argv = sys.argv,['',*films]
    try: return gaze.picture(n)[:LOW]
    finally: sys.argv = keep

def cut(im, eyes):
    """How much of each pixel is her: the wall has one flat colour, and what borders on it is ink."""
    q = cv2.cvtColor(np.float32(im/255.),cv2.COLOR_BGR2LAB); wall = np.median(q[20:200,20:120].reshape(-1,3),0); d = np.linalg.norm(q-wall,axis=2)
    n,l,s,_ = cv2.connectedComponentsWithStats((d<1.6).astype(np.uint8),connectivity=4); sure = np.isin(l,[i for i in range(1,n) if s[i,4]>14]); l = cv2.connectedComponents(((d<6.5)&(q[...,0]>82)|sure).astype(np.uint8),connectivity=4)[1]          # the film is noisy next to an outline
    free = np.isin(l,np.unique(l[sure])); near = (cv2.dilate(free.astype(np.uint8),disc(3))>0)&~free
    a = np.where(free,0,np.where(near,np.clip((wall[0]-q[...,0])/52,0,1),1)).astype(np.float32); deep = cv2.erode(q[...,0],disc(2)); a = np.where(near&(deep>60),1,a)          # beside a pale cloth without an outline
    body = (a>.35).astype(np.uint8); body[1150:] = 1; thin = body&(1-cv2.dilate(cv2.morphologyEx(body,cv2.MORPH_OPEN,disc(5)),disc(1))); n,l,s,_ = cv2.connectedComponentsWithStats(thin,connectivity=8); gone = np.zeros(a.shape,bool)
    for i in range(1,n):          # a loose hair of the pony tail is a grey thread in the film and is left out; the tips of the locks are ink
        x,y,w,h,k = s[i]; m = l[y:y+h,x:x+w]==i; core = m&(cv2.erode(body[y:y+h,x:x+w],disc(2))>0)
        if k>300 and max(w,h)>45 and core.sum()>20 and np.median(q[y:y+h,x:x+w,0][core])>19: gone |= l==i
        elif k<900: a[l==i] = np.minimum(1,a[l==i]*1.5)
    pale = (q[...,0]>61)&(q[...,1]<4)&(q[...,2]>-1)&(q[...,2]<12)&(np.arange(len(a))[:,None]<958)          # the wall in a gap between her locks
    for e in eyes: x0,y0,x1,y1 = e['box']; pale[max(0,y0-10):y1+10,max(0,x0-10):x1+10] = False
    n,l,s,_ = cv2.connectedComponentsWithStats(pale.astype(np.uint8),connectivity=8); pale = np.isin(l,[i for i in range(1,n) if s[i,4]>60])&(a>.5); by = (cv2.dilate(pale.astype(np.uint8),disc(2))>0)&~pale; a = np.where(pale,0,np.where(by,np.minimum(a,np.clip((wall[0]-q[...,0])/52,0,1)),a)); near |= by
    if gone.any():
        out = (a<.35)|(cv2.dilate(gone.astype(np.uint8),disc(3))>0); by = (cv2.dilate(gone.astype(np.uint8),disc(45))>0)&(np.arange(len(a))[:,None]<1150); grey = by&(q[...,0]>15)&(cv2.dilate(out.astype(np.uint8),disc(10))>0); l = cv2.connectedComponents((out|grey).astype(np.uint8),connectivity=4)[1]; out |= grey&np.isin(l,np.unique(l[free]))          # what is left of it along the outline
        body = (~out).astype(np.uint8); body[1150:] = 1; round_ = cv2.GaussianBlur(cv2.morphologyEx(cv2.morphologyEx(body,cv2.MORPH_CLOSE,disc(6)),cv2.MORPH_OPEN,disc(7)).astype(np.float32),(0,0),1.); round_ = np.where(cv2.dilate(out.astype(np.uint8)&(a>.35).astype(np.uint8),disc(6))>0,round_,1); a = np.where(by,np.minimum(a,round_),a); near &= a>0
    n,l,s,_ = cv2.connectedComponentsWithStats((a>.2).astype(np.uint8)); a[np.isin(l,[i for i in range(1,n) if s[i,4]<150])] = 0
    rgb = np.array(im,np.float32); w = np.median(rgb[20:200,20:120].reshape(-1,3),0); k = np.maximum(a,.12)[...,None]; return a,np.where(near[...,None],(rgb-w*(1-k))/k,rgb).clip(0,255).astype(np.uint8)

def lids(im, e):
    """The two lids of an eye as smooth curves over its width, from the lower edge of the lashes and the edge of the cheek."""
    p = np.array(e['open'],float).reshape(-1,2); a,b = p[:,0].min(),p[:,0].max(); xs = np.arange(int(np.ceil(a))+1,int(b)); q = np.vstack([np.linspace(u,v,5)[:-1] for u,v in zip(p,np.roll(p,-1,0))]); top,low = [np.array([f(near) if len(near := q[abs(q[:,0]-x)<1.2,1]) else np.nan for x in xs]) for f in (np.min,np.max)]
    c = im.astype(int); brown = (c.max(-1)<112)&(c[...,2]>=c[...,0]-3)
    for i,x in enumerate(xs):
        if np.isnan(top[i]): continue
        y = int(top[i])-2
        while brown[y,x] and y<top[i]+9: y += 1
        top[i] = max(top[i],y-.5)
    u = (xs-(a+b)/2)/(b-a)*2; w = np.ones(len(xs))
    def even(v, w, n):
        ok = ~np.isnan(v); w = w*ok; v = np.where(ok,v,0)
        for _ in range(6): k = np.polyfit(u,v,n,w=w+1e-6); w = ok/(1+((v-np.polyval(k,u))/1.6)**2)
        return k
    up_,down = even(top,w,4),even(low,w,4); t = np.linspace(-1,1,33); top,low = np.polyval(up_,t),np.polyval(down,t); xs = (a+b)/2+t*(b-a)/2; low = np.maximum(low,top)
    return xs,top,low

def even(eyes):
    """The lids of all drawings together: how an eye is open changes evenly with the direction of the head, so each is fitted to those that look nearly the same way."""
    ks = list(eyes); D = np.array([AIM[int(k)] for k in ks],float)
    for i in range(2):
        E = [eyes[k][i] for k in ks]; V = np.array([[*(np.array(e['x'])-e['cx']),*(np.array(e['top'])-e['cy']),*(np.array(e['low'])-e['cy']),*(np.array(e['shut'])-e['cy'])] for e in E]); out = V.copy()
        for n in range(len(ks)):
            d = D-D[n]; far = np.exp(-(d**2).sum(1)/(2*4.**2)); A = np.c_[np.ones(len(d)),d]; w = np.repeat(far[:,None],V.shape[1],1); own = far>1e-3
            for _ in range(5):
                fit = np.array([np.linalg.lstsq(A[own]*np.sqrt(w[own,c])[:,None],V[own,c]*np.sqrt(w[own,c]),rcond=None)[0] for c in range(V.shape[1])]); left = abs(V[own]-A[own]@fit.T); w[own] = far[own][:,None]/(1+(left/1.5)**2)
            out[n] = fit[:,0]
        m = len(E[0]['top']); u = np.linspace(-1,1,m); T = np.array([np.polyval(np.polyfit(u,v,4),u) for v in out[:,2:2+m]]); base = np.linalg.svd(T-T.mean(0),full_matrices=False)[2][:3]; out[:,2:2+m] = T.mean(0)+(T-T.mean(0))@base.T@base          # three shapes make every lid of the film; what does not fit is a slip
        for e,v in zip(E,out):
            e['x'] = [float(q+e['cx']) for q in v[:2]]; top,low,shut = v[2:].reshape(3,m)+e['cy']; mid = abs(u)<.8; low = np.polyval(np.polyfit(u[mid],low[mid],4),np.clip(u,-.85,.85)); end = np.clip((abs(np.linspace(-1,1,m))-.76)/.24,0,1); low = top+np.maximum(low-top,0)*(1-end**2.4)**(1/2.4); e['top'],e['low'],e['shut'] = [[float(q) for q in l] for l in (top,low,shut)]
    return eyes

U,V = np.linspace(-2.2,2.2,441),np.arange(-14,33,.5)          # along the lid, from its middle to its ends at 1, and up from its edge in pixels
def spread(m, xs, top):
    """A mask around an eye laid out along the edge of the lid."""
    X = (xs[0]+xs[-1])/2+U*(xs[-1]-xs[0])/2; return cv2.remap(m.astype(np.float32),np.float32(np.tile(X,(len(V),1))),np.float32(np.interp(X,xs,top)-V[:,None]),cv2.INTER_LINEAR)

def gathered(m, xs, top, shape):
    X = np.arange(shape[1]); u = ((X-(xs[0]+xs[-1])/2)*2/(xs[-1]-xs[0])-U[0])/(U[1]-U[0]); v = (np.interp(X,xs,top)-np.arange(shape[0])[:,None]-V[0])/(V[1]-V[0]); return cv2.remap(m.astype(np.float32),np.float32(np.tile(u,(shape[0],1))),np.float32(v),cv2.INTER_LINEAR)

def agreed(ks, masks, seen):
    """One lash for every direction: where most of the drawings that look nearly the same way have it."""
    D = np.array([AIM[int(k)] for k in ks],float); M,S = np.array(masks),np.array(seen); out = []
    for d in D: w = np.exp(-((D-d)**2).sum(1)/(2*3.5**2)); w[w<.01] = 0; out.append(np.einsum('i,i...->...',w,M*S)/np.maximum(np.einsum('i,i...->...',w,S),.25))
    return np.array(out)

def lashes(im, xs, top, low, nose):
    """The lashes: all that is dark and brown and hangs together with the edge of the lid, but for the outlines of the hair. How dark they are, all that has to go with them, what is hair, and which of it stays because it only passes by."""
    a,b = xs[0],xs[-1]; c = im.astype(int); X = np.arange(im.shape[1]); edge = np.interp(X,xs,top); Y = np.arange(im.shape[0])[:,None]; side = (X-(a+b)/2)*nose/(b-a)*2; fill = (c[...,0]>c[...,2]+9)&(c.max(-1)>38)&(c.max(-1)<130)&(Y<edge+60)&((Y<edge-9)|(X<a-3)|(X>b+3)); n,l,s,_ = cv2.connectedComponentsWithStats(cv2.morphologyEx(fill.astype(np.uint8),cv2.MORPH_OPEN,disc(1))); hair = np.isin(l,[i for i in range(1,n) if s[i,4]>220]); n,l,s,_ = cv2.connectedComponentsWithStats(((c.max(-1)<118)&(Y<edge-9)&(Y>edge-120)&((X-(a+b)/2)*nose>(b-a)*.42)&((X-(a+b)/2)*nose<(b-a)*.5+70)).astype(np.uint8)); tip = np.isin(l,[i for i in np.unique(l[hair]) if i and s[i,4]>400]); hair = (cv2.dilate(hair.astype(np.uint8),disc(8))>0)|(cv2.dilate(tip.astype(np.uint8),disc(3))>0)
    room = (Y>edge-29)&(Y<edge+13)&(side>-1-92/(b-a))&(side<1+92/(b-a))&~hair&((Y<=edge+.5)|(X<a+7)|(X>b-7)); core = (c.max(-1)<92)&room; l = cv2.connectedComponents(core.astype(np.uint8))[1]; seed = np.unique(l[(abs(Y-edge+3)<4)&(X>a+4)&(X<b-4)&core]); own = cv2.dilate(np.isin(l,seed[seed>0]).astype(np.uint8),disc(3))>0
    dim = np.where(own&~hair&room,np.clip((236-c.max(-1))/196.,0,1),0).astype(np.float32); gone = dim>.12; slim = np.clip((74-(b-a))/16,0,1); dim[(Y<edge-np.interp(side,[.5,1,1.3],[29,17,9])*(1-slim)-np.interp(side,[0,.44,.75,1],[25,15,11,8])*slim)|((side>.9)&(Y>edge+8))|(side>1+36/(b-a))] = 0; band = (Y>edge-7)&(X>a+3)&(X<b-3)&~hair; dim[band] = np.maximum(dim,np.clip(edge+1.5-Y,0,1))[band]; n,l,s,_ = cv2.connectedComponentsWithStats((dim<.5).astype(np.uint8),connectivity=4); dim[np.isin(l,[i for i in range(1,n) if s[i,4]<90])] = 1; band = (Y>edge-1)&(X>a+9)&(X<b-9); dim[band] = np.minimum(dim,np.clip(edge+2-Y,0,1))[band]; own = dim>.12; dark = (c.max(-1)<118)&~cv2.dilate(own.astype(np.uint8),disc(1)).astype(bool)&(Y>edge-90)&(Y<edge+60)&(X>a-90)&(X<b+90)
    l = cv2.connectedComponents(dark.astype(np.uint8),connectivity=8)[1]; n = np.bincount(l[(Y<edge-32)|(X<a-52)|(X>b+52)],minlength=l.max()+1); n[0] = 0; stay = (cv2.dilate(np.isin(l,np.flatnonzero(n>25)).astype(np.uint8),disc(2))>0)&~own|(cv2.dilate(tip.astype(np.uint8),disc(1))>0); return dim.astype(np.float32),gone|own,hair|stay,stay

def without(im, e, xs, top, low, gone, stay):
    """The drawing with bare skin where the eye is."""
    X = np.arange(im.shape[1]); Y = np.arange(im.shape[0])[:,None]; a,b = xs[0],xs[-1]; t,l = np.interp(X,xs,top),np.interp(X,xs,low); q = im.astype(int); hair = (q.max(-1)<175)&(q[...,0]>q[...,2]+3); hair = cv2.morphologyEx(hair.astype(np.uint8),cv2.MORPH_OPEN,disc(1))>0
    inside = (Y>=t-2)&(Y<=l+2)&(X>=a-2)&(X<=b+2); under = (Y>l-3)&(Y<l+17)&(X>a-14)&(X<b+14)&(q.max(-1)<232); lash = cv2.dilate(gone.astype(np.uint8),disc(4))>0; n,c,s,_ = cv2.connectedComponentsWithStats((hair&~inside).astype(np.uint8)); big = np.isin(c,[i for i in range(1,n) if s[i,4]>500]); near = cv2.dilate(big.astype(np.uint8),disc(3))>0
    skin = np.median(im[(q[...,2]>240)&(q[...,0]>185)&(Y>l+18)&(Y<l+40)&(X>a)&(X<b)],0); out = im.copy(); out[inside|(under|lash)&~near&~stay] = skin
    return out,big

def calm(q, s):
    """The closed outline without its small waves; the tips of the lashes stay."""
    v = ndimage.gaussian_filter1d(q[:-1],s,axis=0,mode='wrap'); far = ndimage.gaussian_filter1d(np.hypot(*(v-q[:-1]).T),s/2,mode='wrap'); w = np.clip((far-.25*s)/(.2*s),0,1)[:,None]; v = v*(1-w)+q[:-1]*w; return np.vstack([v,v[:1]])

def shapes(dark, k=3, wave=0):
    """A soft mask as smooth outlines, in its own pixels."""
    y,x = np.nonzero(dark>.05)
    if not len(y): return []
    y0,x0 = max(0,y.min()-6),max(0,x.min()-6); c = cv2.resize(dark[y0:y.max()+7,x0:x.max()+7],None,fx=k,fy=k,interpolation=cv2.INTER_CUBIC); c = cv2.GaussianBlur(c,(0,0),k*.8); out = []
    for q in measure.find_contours(np.pad(c,2),.5):
        q = q[:,::-1]-2; q = calm(q,wave*k) if wave and len(q)>12*k else q; p = Polygon(q)
        if len(q)<8 or p.area<k*k*14 or not p.is_valid: continue
        out += [v/k+(x0-.33,y0-.33) for v in trace.ink.outlines(translate(p.segmentize(2.),-.5,-.5),.25*k)]
    return out

def mask(m):
    """Where a part is, as plain polygons: nobody sees this edge."""
    return ''.join('M'+' '.join(map(str,q[0]))+'l'+' '.join(f'{x},{y}' for x,y in np.diff(q,axis=0))+'z' for q in (np.rint((cv2.approxPolyDP(c,.8,True)[:,0]+.5)*8).astype(int) for c in cv2.findContours(m.astype(np.uint8),cv2.RETR_CCOMP,cv2.CHAIN_APPROX_NONE)[0]) if len(q)>3)

def opened(job):
    """The lids of one drawing, before they are evened."""
    films,head,n = job; cv2.setNumThreads(1); old = json.load(open(head))['drawings'][str(n)]['eyes']; im = cut(picture(n,films),old)[1]; out = []
    for e in old:
        xs,top,low = lids(im,e); out.append(dict(cx=e['cx'],cy=e['cy'],x=[xs[0],xs[-1]],top=[*top],low=[*low],shut=[*np.interp(np.linspace(0,1,33),np.linspace(0,1,len(e['shut'])),e['shut'])]))
    return n,out

def lashed(job):
    films,head,n,lid = job; cv2.setNumThreads(1); im = cut(picture(n,films),json.load(open(head))['drawings'][str(n)]['eyes'])[1]; out = []
    for q,nose in zip(lid,(1,-1)): xs,top,low = np.linspace(*q['x'],33),np.array(q['top']),np.array(q['low']); dim,_,hair,_ = lashes(im,xs,top,low,nose); out.append((spread(dim,xs,top),spread(~hair,xs,top)))
    return out

def read(job):
    out,films,head,n = job; cv2.setNumThreads(1); old = json.load(open(head))['drawings'][str(n)]['eyes']; a,im = cut(picture(n,films),old); eyes,bare = [],im; one = np.load(f'{out}/lids.npz')[str(n)]
    for e,q,nose,all_ in zip(old,json.load(open(f'{out}/lids.json'))[str(n)],(1,-1),one):
        xs,top,low = np.linspace(*q['x'],33),np.array(q['top']),np.array(q['low']); _,gone,_,stay = lashes(im,xs,top,low,nose); dim = gathered(all_,xs,top,im.shape[:2]); bare,hair = without(bare,e,xs,top,low,gone,stay); x0,x1,y0,y1 = int(xs[0])-60,int(xs[-1])+60,int(top.min())-50,int(low.max())+40; near = np.zeros_like(dim); near[y0:y1,x0:x1] = hair[y0:y1,x0:x1]
        eyes.append(dict(cx=e['cx'],cy=e['cy'],rx=e['rx'],ry=e['ry'],side=e['side'],xs=xs,top=top,low=low,shut=q['shut'],lash=shapes(dim,wave=2),locks=shapes(cv2.dilate(near,disc(1)))))
    c = up(bare); m = keys.figure(up(a).clip(0,1)); top = max(0,np.nonzero(m>.02)[0].min()-30); c,m = c[top:],m[top:]
    face = np.mean([(e['cx']*Z,e['cy']*Z-top+80) for e in eyes],0); down = pose.depth(pose.parts(c,m,face)[0])
    cv2.imwrite(f'{out}/{n}_src.jpg',(c*m[...,None]+np.array([190,170,150])*(1-m[...,None])).astype(np.uint8),[cv2.IMWRITE_JPEG_QUALITY,95]); paper = cv2.GaussianBlur(m,(0,0),1.5)<.5
    raw = trace.cel(trace.nearest(c,m<.97),paper,tones=json.load(open(f'{HERE}/sera_tones.json')),rim=keys.rim(m)); pickle.dump((raw,c.shape,int(top),down,eyes),open(f'{out}/{n}.pkl','wb')); print(n,flush=True)

def hollow(lines, a):
    """The deep shade of her hair laid over the lines it was taken for: a line is darker."""
    q = cv2.cvtColor(np.float32(a/255.),cv2.COLOR_BGR2LAB); deep = (q[...,0]>10.5)&(q[...,0]<30)&(q[...,2]<-5); hair = cv2.blur(((q[...,2]<-5)&(q[...,0]<32)).astype(np.float32),(41,41)); more = []; m = np.zeros(a.shape[:2],np.uint8)
    for c,g in lines:
        if keys.thick(g)>7: cv2.fillPoly(m,[np.rint(np.array(keys.fit.points(v))*16).astype(np.int32) for v in g],1,shift=4)
    m = cv2.morphologyEx(m&cv2.medianBlur(deep.astype(np.uint8),5)&(hair>.42),cv2.MORPH_OPEN,disc(3)); n,l,s,_ = cv2.connectedComponentsWithStats(m)
    for i in range(1,n):
        if s[i,4]<160: continue
        x,y,w,h = s[i,:4]; o = np.pad((l[y:y+h,x:x+w]==i).astype(np.float32),8); g = shapes(cv2.GaussianBlur(o,(0,0),1.6),2)
        if g: more.append((keys.bgr(keys.STUFF['hair'][1]),[v+(x-8.,y-8.) for v in g]))
    return lines+more

TORSO,HEAD,TAIL,NECK,LINE = 1,2,3,4,5
AIM = {int(k):(int(x),int(y)) for k,x,y in re.findall(r'(\d+): \[(-?\d+), (-?\d+)\]',re.search(r'const AIM = \{(.*?)\};',open(f'{HERE}/../../../web/sera/gaze.js').read(),re.S)[1])}
KIND = {**{c:'hair' for c in keys.STUFF['hair']+keys.STUFF['skirt']},**{c:'skin' for c in keys.STUFF['skin']}}

def flat(shapes, w, h):
    """Which shape each pixel shows, without soft edges, and of what each shape is."""
    seen = np.zeros((h,w),np.int32); of = ['paper']; tone = [None]
    for i,(c,p,*_) in enumerate(shapes):
        rgb = c if isinstance(c,str) else c[4] if isinstance(c[4],str) else c[5]; q = keys.bgr(rgb); best = min(KIND,key=lambda k: np.abs(np.int32(keys.bgr(k))-q).sum()); near = np.abs(np.int32(keys.bgr(best))-q).sum()<30
        of.append('line' if max(q)<80 and not q[0]>44 else KIND[best] if near else 'cloth'); tone.append(rgb); cv2.fillPoly(seen,[np.rint(v*2-8).astype(np.int32) for v in curves(p)],i+1,shift=4)
    return seen,np.array(of),tone

def curves(p):
    out = []
    for run in p.split('M')[1:]:
        if 'l' in run: head,rest = run.rstrip('z').split('l'); out.append(np.cumsum(np.array([v.replace(',',' ').split() for v in [head.replace(' ',','),*rest.split()]],float),0)); continue
        head,rest = run.split('c'); q = np.array(head.split(),float); d = np.array(rest.replace('z','').replace(',',' ').replace('-',' -').split(),float).reshape(-1,3,2); at = np.vstack([q,q+np.cumsum(d[:,2],0)]); t = np.linspace(0,1,9)[1:,None]; pts = [q[None]]
        for k in range(len(d)): a,b,c,e = at[k],at[k]+d[k,0],at[k]+d[k,1],at[k+1]; pts.append((1-t)**3*a+3*(1-t)**2*t*b+3*(1-t)*t*t*c+t**3*e)
        out.append(np.vstack(pts))
    return out

def parts(job):
    """Her head, the pony tail behind her body and her neck as outlines to cut the drawing with, so that they can be laid on a body that stands still; the neck goes on below the collar."""
    out,_,_,n = job; j = json.load(open(f'{out}/{n}.json')); (w,h),top = j['size'],j['top']; seen,of,tone = flat(j['shapes'],w,h); seen[~within(j['rim'],w,h)] = 0; what = of[seen]; row = np.arange(h)[:,None]; line = lambda v: v*Z-top; yaw,pitch = AIM[n]
    for c,m in [*specks(what,seen,tone),*misread(what,seen,tone,cv2.imread(f'{out}/{n}_src.jpg')[:h,:w],line)]: j['shapes'] += trace.pack([(keys.bgr(c),[v+.5 for v in shapes(cv2.dilate(m,disc(1 if c==PALE else 2)).astype(np.float32),2)])],8); j['rim'] = closed(j['rim'],m)
    seen,of,tone = flat(j['shapes'],w,h); seen[~within(j['rim'],w,h)] = 0; what = of[seen]
    x,y = np.mean([e['at'] for e in j['eyes']],0); own = np.zeros((h,w),np.uint8); own[what=='cloth'] = TORSO; own[(what=='cloth')&(row<line(925))] = 0
    k,l,s,_ = cv2.connectedComponentsWithStats((what=='hair').astype(np.uint8),connectivity=4); big = 1+int(np.argmax([s[i,4] if s[i,1]<y else 0 for i in range(1,k)]))
    for i in range(1,k):
        x0,y0,a,b,m = s[i]; mid = x0+a/2; side = abs(yaw)>14 and (mid-x)*yaw>0
        own[y0:y0+b,x0:x0+a][l[y0:y0+b,x0:x0+a]==i] = HEAD if i==big else TORSO if y0>line(1035) and abs(mid-705*Z)<250*Z else TAIL if (y0+b>line(900) or y0+b/2>y+165) and not side else HEAD
    small = [i for i in range(1,k) if s[i,4]<900 and i!=big and own[l==i][0]!=TORSO]; own[np.isin(l,small)] = 0; far = {t:cv2.distanceTransform((own!=t).astype(np.uint8),cv2.DIST_L2,5) for t in (HEAD,TAIL)}
    for i in small: own[l==i] = min((HEAD,TAIL),key=lambda t: far[t][l==i].min() if (own==t).any() else 1e9)
    k,l,s,_ = cv2.connectedComponentsWithStats((what=='skin').astype(np.uint8),connectivity=4); face = l[int(y+150),int(x)]
    for i in range(1,k):
        x0,y0,a,b,m = s[i]; own[y0:y0+b,x0:x0+a][l[y0:y0+b,x0:x0+a]==i] = NECK if y0+b>line(945) and (i!=face or y0+b>line(985) and pitch<-3) else HEAD
    if own[int(y+150),int(x)]==NECK: own[chin(l==face,own==TORSO,int(x),int(y+150))] = HEAD
    ink = own==0; ink &= what!='paper'; near = {t:cv2.distanceTransform((own!=t).astype(np.uint8),cv2.DIST_L2,5) for t in (HEAD,TORSO,NECK,TAIL)}; reach = 11; left = ink.copy()
    for t in (HEAD,TORSO,NECK,TAIL): hit = left&(near[t]<=reach); hit &= (t not in (HEAD,TAIL))|(near[t]<=6)&(near[t]<near[TORSO]+(6 if t==HEAD else -2))|(near[t]<near[TORSO]-4); own[hit] = t; left &= ~hit
    own[left&(own==0)] = np.array([HEAD,TORSO,NECK,TAIL])[np.argmin([near[t][left&(own==0)] for t in (HEAD,TORSO,NECK,TAIL)],0)]; spurs(own,what,points(own,what)); crumbs(own,what)
    for c,m in recoloured(own,what,seen,tone): v = [v+.5 for v in shapes(cv2.GaussianBlur(m.astype(np.float32),(0,0),1.6),2)]; j['shapes'] += trace.pack([(keys.bgr(c),v)],8) if v else []
    head,neck,tail = [own==t for t in (HEAD,NECK,TAIL)]; grow = lambda m,r: cv2.dilate(m.astype(np.uint8),disc(r))>0
    body = own==TORSO; more = under(seen,tone,neck,what,body); neck &= ~grow(body,8); on = behind(seen,tone,tail,what,body,head,neck|sum((m for _,m in more),np.zeros(neck.shape,bool))); tail &= ~grow(body,7); neck |= grow(neck,5)&head; tail |= grow(tail,6)&(head|neck)&(what!='cloth'); head,neck,tail = [m|grow(m,4)&(what=='paper') for m in (head,neck,tail)]; mine = lambda v: [[c,p] for c,p in ((c,line_of(m)) for c,m in v) if p]
    j['cut'] = dict(head=mask(head),neck=mask(neck),tail=mask(tail)); j['under'],j['behind'] = mine(more),mine(on); j.pop('of',None); json.dump(j,open(f'{out}/{n}.json','w')); np.savez_compressed(f'{out}/{n}_own.npz',own=own); print(n,flush=True)

def chin(skin, body, x, y):
    """The face where a gap in the jaw line joins it to the neck: worn thinner until the two come apart. Nothing when the jaw is open wide."""
    small = skin[::2,::2].astype(np.uint8); y,x = y//2,x//2; low = cv2.dilate(body[::2,::2].astype(np.uint8),disc(20))>0; low[:y] = False
    for r in (1,2,3,4,6,8,10,13):
        l = cv2.connectedComponents(cv2.erode(small,disc(r)),connectivity=4)[1]; face = l==l[y,x]
        neck = (l>0)&~face&np.isin(l,np.unique(l[low&(l>0)]))
        if l[y,x] and neck.sum()>1000 and not (face&low).sum()>1000:
            a,b = [cv2.distanceTransform((~m).astype(np.uint8),cv2.DIST_L2,5) for m in (face,neck)]; return skin&(cv2.resize((a<=b).astype(np.uint8),skin.shape[::-1],interpolation=cv2.INTER_NEAREST)>0)
    return np.zeros(skin.shape,bool)

def specks(what, seen, tone):
    """Bits read as another material: the shade of the coat on the face, the clothes inside a lock, the wall on the skin."""
    def bits(old,size):
        k,l,s,_ = cv2.connectedComponentsWithStats((what==old).astype(np.uint8),connectivity=4); far = cv2.distanceTransform((~np.isin(l,[i for i in range(1,k) if s[i,4]>3000 and old=='cloth'])).astype(np.uint8),cv2.DIST_L2,5)
        for i in range(1,k):
            if not 6<s[i,4]<size: continue
            q = l==i; ring = (cv2.dilate(q.astype(np.uint8),disc(5))>0)&~q&(what!='line'); yield q.astype(np.uint8),ring,far[q].min()
    share = lambda ring,new: (what[ring]==new).mean() if ring.sum()>8 else 0
    for q,ring,far in bits('cloth',3000):
        if far>50 and share(ring,'skin')>.3: yield PALE,q
        elif q.sum()<600 and share(ring,'hair')>.6: yield tone[np.bincount(seen[ring&(what=='hair')]).argmax()],q
    for q,ring,_ in bits('paper',1500):
        if share(ring,'skin')>.35: yield tone[np.bincount(seen[ring&(what=='skin')]).argmax()],q

def misread(what, seen, tone, film, line):
    """Small bits below her chin whose colour is not the film's: light hair where two locks meet, skin where the trim of the coat shows between them."""
    lab = lambda v: cv2.cvtColor(np.float32(v).reshape(1,-1,3)/255,cv2.COLOR_BGR2LAB)[0]; row = np.arange(len(seen))[:,None]
    ids,at = np.unique(seen,return_index=True); kind = dict(zip(ids,what.flat[at])); cut = int(max(0,line(840)))
    for old,new,start,size in (('skin','cloth',1010,1500),('hair','hair',840,600)):
        ways = sorted({tone[i] for i in ids if kind[i]==new and (new=='cloth' or tone[i] in keys.STUFF['hair'])}); there = lab([keys.bgr(t) for t in ways]) if ways else []
        for i in np.unique(seen[(what==old)&(row>line(start))]):
            if old=='hair' and tone[i]!=SHINE: continue
            k,l,s,_ = cv2.connectedComponentsWithStats((seen[cut:]==i).astype(np.uint8),connectivity=4)
            for m in range(1,k):
                if not 80<s[m,4]<size or s[m,1]+cut<line(start) or not len(there): continue
                q = np.zeros(seen.shape,np.uint8); q[cut:][l==m] = 1; now = lab([np.median(film[q>0],0)]); far = np.linalg.norm(there-now,axis=1)
                if np.linalg.norm(lab([keys.bgr(tone[i])])-now)-far.min()>8: yield ways[int(np.argmin(far))],q if old=='hair' else cv2.erode(q,disc(1))

def closed(path, m):
    """Her outline without the hole that a filled bit of the wall had in it."""
    y,x = np.nonzero(m); box = [x.min()-8,y.min()-8,x.max()+8,y.max()+8]; keep = []
    for p in re.findall('M[^M]*',path):
        v = np.concatenate(curves(p))/8; keep += [p]*(not (box[0]<v[:,0].min() and v[:,0].max()<box[2] and box[1]<v[:,1].min() and v[:,1].max()<box[3]))
    return ''.join(keep)

def line_of(m):
    v = [v+.5 for v in shapes(m.astype(np.float32),2)]; return trace.pack([((0,0,0),v)],8)[0][1] if v else ''

def runs(row):
    e = np.flatnonzero(np.diff(np.concatenate([[0],row.astype(np.int8),[0]]))); return e.reshape(-1,2)

def points(own, what):
    """Where a lock crosses the shoulder, the collar or the neck its last bit is a dark line on them: followed from the lock's end, along its way, as far as it goes."""
    ink = what=='line'; h,w = own.shape; hair = own==HEAD; new = np.zeros(own.shape,np.uint8)
    for y in range(60,h-2):
        for a,b in runs(hair[y]):
            if b-a>30 or hair[y+1,max(0,a-1):b+1].any() or not ink[y+1:y+4,max(0,a-2):b+2].any() or new[y,a:b].any(): continue
            way,p = [],(a,b)
            for u in range(y,y-50,-1):
                p = [v for v in runs(hair[u]) if v[0]<p[1] and v[1]>p[0] and v[1]-v[0]<46]
                if not p: break
                p = p[0]; way.append((u,(p[0]+p[1])/2,p[1]-p[0]))
            if len(way)<24 or np.median([m for _,_,m in way[4:13]])<7.5: continue          # a lock that already comes to a point ends there
            v = np.array(way[6:]); first = float(np.clip(np.polyfit(v[:,0],v[:,1],1)[0],-1.2,1.2)); lean = first; at = y-6; c,wide,took = v[0,1],min(float(np.median(v[:10,2])),16.),[(at,v[0,1],min(float(np.median(v[:10,2])),16.))]; last = 0
            for u in range(at+1,min(h,at+160)):
                c += lean; p = [v for v in runs(ink[u]) if v[0]<c+wide/2+2 and v[1]>c-wide/2-2]
                if not p: break
                p = min(p,key=lambda v: abs((v[0]+v[1])/2-c))
                if p[1]-p[0]<=1.4*wide+3: m = (p[0]+p[1])/2; lean = float(np.clip(lean+.05*(m-c),first-.3,first+.3)); c += .4*(m-c); wide = min(wide,.8*wide+.2*(p[1]-p[0])); took.append((u,m,min(wide,p[1]-p[0])))
                elif u-took[-1][0]>30: break
            t = np.array(took)
            if len(t)<10 or t[-3:,2].mean()>4.2: t = np.array([(at+i,v[0,1]+first*i,t[0,2]) for i in range(0,28,2)])          # a line of the clothes, not a tip: the lock just comes to a point
            deg = 2 if len(t)>20 else 1; k = np.linspace(0,1,24); u = t[0,0]+k*(t[-1,0]-t[0,0]); x = np.polyval(np.polyfit(t[:,0],t[:,1],deg),u); half = t[0,2]/2*(1-k**1.6); q = np.vstack([np.c_[x-half,u],np.c_[x+half,u][::-1]]); cv2.fillPoly(new,[np.rint(q*16).astype(np.int32)],1,shift=4)
    own[(new>0)&ink] = HEAD; return new>0

def spurs(own, what, tips):
    """Where a lock crosses a line of the clothes a stub of that line sticks out of it: only the lock, its outline and its point are hers."""
    near = lambda m,r: cv2.distanceTransform((~m).astype(np.uint8),cv2.DIST_L2,5)<=r; part = own==HEAD; hair = part&(what=='hair'); down = np.zeros((49,5),np.uint8); down[:25] = 1
    keep = near(hair,8)|cv2.dilate(cv2.dilate(hair.astype(np.uint8),disc(3)),down,anchor=(2,24))>0; keep |= tips|near(part&(what=='skin'),10)|cv2.morphologyEx(part.astype(np.uint8),cv2.MORPH_OPEN,disc(6))>0
    own[part&~keep&near(own==TORSO,12)] = TORSO
    part = cv2.copyMakeBorder((own==HEAD).astype(np.uint8),40,40,3,3,cv2.BORDER_CONSTANT); own[(cv2.morphologyEx(part,cv2.MORPH_CLOSE,np.ones((31,3),np.uint8))[40:-40,3:-3]>0)&(what=='line')] = HEAD          # a point that a line of the clothes cut off its lock
    k,l,s,_ = cv2.connectedComponentsWithStats((own==HEAD).astype(np.uint8),connectivity=8); own[np.isin(l,[i for i in range(1,k) if s[i,4]<1500 and not (hair&(l==i)).any()])&near(own==TORSO,12)] = TORSO

BROWN = ('#301d16','#432a1d','#4a2e21','#281210','#331f17')

def recoloured(own, what, seen, tone):
    """A lock is outlined in the ink of her hair also where a line of the clothes ran along it; the line of the shoulder goes on up to her edge, where the page would show the ink of its own stroke."""
    far = lambda m: cv2.distanceTransform((~m).astype(np.uint8),cv2.DIST_L2,5); line = what=='line'; brown = line&np.isin(seen,[i for i,t in enumerate(tone) if t in BROWN])
    a = brown&(far(what=='skin')>9)&((far((own==HEAD)&(what=='hair'))<8.5)|(own==HEAD)|(own==TAIL)&(far(own==TORSO)>14)); b = (what=='paper')&(far(brown&(own==TORSO))<7)&(far(what=='hair')>12)
    return [(c,m) for c,m in (('#121319',a),(BROWN[0],b|(far(b)<2))) if m.any()]

def crumbs(own, what):
    """Specks that hang on nothing go to what is around them."""
    for t,other in ((HEAD,TAIL),(TAIL,HEAD)):
        k,l,s,_ = cv2.connectedComponentsWithStats((own==t).astype(np.uint8),connectivity=8); far = cv2.distanceTransform((own!=other).astype(np.uint8),cv2.DIST_L2,5)
        for i in range(1,k):
            if s[i,4]<260: q = l==i; own[q] = other if far[q].min()<5 else TORSO
    k,l,s,_ = cv2.connectedComponentsWithStats((own==TORSO).astype(np.uint8),connectivity=8)
    for i in range(1,k):
        q = l==i
        if s[i,4]<2500 and (what[q]=='cloth').mean()<.3:
            ring = own[(cv2.dilate(q.astype(np.uint8),disc(4))>0)&~q]; ring = ring[(ring>0)&(ring!=TORSO)]
            if len(ring): own[q] = np.bincount(ring).argmax()
    k,l,s,_ = cv2.connectedComponentsWithStats((what=='hair').astype(np.uint8),connectivity=4)
    for i in range(1,k):
        x0,y0,a,b,m = s[i]
        if m>=900: continue
        beside = np.isin(l[y0:y0+b,max(0,x0-45):x0+a+45],[t for t in range(1,k) if s[t,4]>=900]).any(1).mean()
        if beside<.6: continue
        q = l==i; ring = (cv2.dilate(q.astype(np.uint8),disc(14))>0)&~q
        if (what[ring]=='cloth').sum()>.4*(what[ring]!='line').sum(): own[(cv2.dilate(q.astype(np.uint8),disc(9))>0)&(q|(what=='line'))&(cv2.dilate((what=='hair').astype(np.uint8)*(l!=i).astype(np.uint8),disc(9))==0)] = TORSO; own[q] = TORSO

def under(seen, tone, neck, what, body):
    """The neck carried on under the collar that cuts it: straight down, every bit in the colour of the nearest skin, with the outline on both sides."""
    skin = neck&(what=='skin'); h,w = neck.shape
    if skin.sum()<200: return []
    k,l,q,_ = cv2.connectedComponentsWithStats(skin.astype(np.uint8)); big = 1+int(np.argmax(q[1:,4])); skin = np.isin(l,[i for i in range(1,k) if q[i,4]>.06*q[big,4] or q[i,4]>150 and max(q[big,0]-q[i,0]-q[i,2],q[i,0]-q[big,0]-q[big,2])<110])
    own = neck&(what=='line')&~(cv2.dilate(body.astype(np.uint8),disc(8))>0); own[:-12] &= own[12:]
    near,label = cv2.distanceTransformWithLabels((~skin).astype(np.uint8),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL); at = np.zeros(label.max()+1,int); at[label[skin]] = seen[skin]; tint = at[label]; by = cv2.dilate(body.astype(np.uint8),disc(9))>0
    wide = skin|(near<6)&(by|neck); ys = h-1-np.argmax(wide[::-1],0); xs = np.array([x for x in np.flatnonzero(wide.any(0)) if body[ys[x]+1:ys[x]+30,x].any()]); low = np.zeros(neck.shape,bool)
    if len(xs)<20: return []
    for x in range(xs[0],xs[-1]+1): y = ys[xs[np.argmin(np.abs(xs-x))]]; low[max(0,y-6):min(h,y+int(110*Z)),x] = True
    whole = wide&(cv2.dilate(body.astype(np.uint8),disc(16))>0)|low; whole = cv2.morphologyEx(whole.astype(np.uint8),cv2.MORPH_CLOSE,disc(14))>0; edge = np.zeros(neck.shape,bool)
    for y in np.flatnonzero(whole.any(1)):
        q = np.flatnonzero(whole[y]|wide[y]); e = np.flatnonzero(whole[y]); l,m = q[0],q[-1]
        if e[0]<=l+12: whole[y,l:e[0]] = True; edge[y,l-4:l+6] = not own[y,max(0,l-16):l+16].any()
        if e[-1]>=m-12: whole[y,e[-1]:m+1] = True; edge[y,m-5:m+5] = not own[y,max(0,m-16):m+16].any()
    ink = seen[neck&(what=='line')]; dark = tone[np.bincount(ink).argmax()] if len(ink)>60 else '#2a110d'; return layered(tone,tint,whole)+[(dark,edge)]

def layered(tone, kind, area):
    """The commonest colour over the whole area, the others on it: nothing shines through between them."""
    v = sorted([(int((area&(kind==k)).sum()),k) for k in np.unique(kind[area]) if k and tone[k]],reverse=True); return [(tone[k],area&(kind==k) if i else area) for i,(_,k) in enumerate(v)]

def behind(seen, tone, tail, what, body, head, neck):
    """The pony tail carried on behind the shoulder that cuts it, along its own slant."""
    hair = tail&(what=='hair'); h,w = tail.shape; full = tail&((what=='hair')|(what=='line')); ys = np.where(full.any(0),h-1-np.argmax(full[::-1],0),0); near = lambda x: body[ys[x]+1:ys[x]+24,x].any()
    ok = np.array([ys[x]>40 and near(x) for x in range(w)])
    if ok.sum()<8 or hair.sum()<200: return []
    kind = np.zeros(w,int); locks = set(np.unique(seen[hair]))
    for x in np.flatnonzero(ok):
        v = seen[max(0,ys[x]-34):ys[x]-8,x][tail[max(0,ys[x]-34):ys[x]-8,x]]
        if len(v): kind[x] = np.bincount(v).argmax()
        else: ok[x] = False
    xs = np.flatnonzero(ok)
    for a,b in zip(xs[:-1],xs[1:]):          # a lock before the tail hides what is behind it
        if 1<b-a<60 and head[min(ys[a],ys[b])-20:max(ys[a],ys[b])+4,a+1:b].mean()>.4: ok[a+1:b] = True; kind[a+1:b] = kind[a] if kind[a] in locks else kind[b]; ys[a+1:b] = np.linspace(ys[a],ys[b],b-a+1)[1:-1]
    xs = np.flatnonzero(ok); area,line = np.zeros((2,*tail.shape),bool); shown = np.zeros(tail.shape,int); Y,X = np.mgrid[0:h,0:w]
    for g in np.split(xs,np.flatnonzero(np.diff(xs)>1)+1):
        if len(g)<5: continue
        p,q = np.polyfit(g,ys[g],1) if len(g)>24 else (0.,ys[g].mean()); top = int(ys[g].min()); side = []
        for y in range(max(0,top-80),top-8):
            v = [u for u in runs(full[y]) if u[0]<=g[-1] and u[1]>=g[0]]
            if v: side.append((y,(v[0][0]+v[-1][1])/2))
        lean = float(np.clip(np.polyfit(*np.array(side).T,1)[0],-.3,.3)) if len(side)>40 else 0.; lean *= abs(lean)<.29; c = np.rint((X-lean*(Y-q))/(1-lean*p)).astype(int); good = (c>=g[0])&(c<=g[-1]); c = np.clip(c,g[0],g[-1])
        m = good&(Y>=ys[c]-26)&(Y<ys[c]+int(110*Z)); area |= m; shown[m] = kind[c][m]
        for x,e in ((g[0],c<=g[0]+5),(g[-1],c>=g[-1]-5)): line |= m&e&(not head[ys[x]-24:ys[x]+4,max(0,x-9):x+10].any())
    if not area.any(): return []
    rest = full&(cv2.dilate(body.astype(np.uint8),disc(11))>0)&~area; shown[rest] = seen[rest]; area |= rest
    full = area|tail|head|neck; gap = cv2.morphologyEx(full.astype(np.uint8),cv2.MORPH_CLOSE,disc(11))>0; gap &= ~full&(cv2.dilate(body.astype(np.uint8),disc(3))>0); shown[gap&(shown==0)] = np.bincount(shown[area]).argmax(); area |= gap
    k,l,s,_ = cv2.connectedComponentsWithStats((area|tail).astype(np.uint8),connectivity=8); lost = np.isin(l,[i for i in range(1,k) if s[i,4]<5000 and s[i,1]>900*Z-1413*Z+h])          # a piece of the tail in the gap between two locks hangs on nothing
    area &= ~lost; tail &= ~lost; return [(c,cv2.GaussianBlur(m.astype(np.float32),(0,0),2.5)>.5) for c,m in layered(tone,shown,area)+[(tone[1],line&area)]] if area.any() else []

def colour(job):
    out,films,head,n = job; cv2.setNumThreads(1); raw,(h,w,_),top,down,eyes = pickle.load(open(f'{out}/{n}.pkl','rb')); b = keys.Bent(down,TALL,pose.K); a = cv2.imread(f'{out}/{n}_src.jpg'); im = picture(n,films); old = json.load(open(head))['drawings'][str(n)]['eyes']; edge = rim(im,cut(im,old)[0],old,top,h,w)
    d = keys.coloured(*raw,[dict(ring=(e['cx']*Z,e['cy']*Z-top,e['rx']*Z,e['ry']*Z,0),shapes=[]) for e in eyes],b); d = keys.honest(keys.locks(d,a,b),a); d = keys.gaps(keys.lifted(keys.mended(keys.shaded(d,a),a,b),a,b),b); d = keys.light([[s for s in l if s[1]] for l in d]); d[3] = [q for q in hollow(d[3],a) if np.ptp(np.vstack([v[:,0] for v in q[1]]),0).max()>10]
    put = lambda gs: trace.pack([((0,0,0),[(g+.5)*Z-(0,top) for g in gs])],8)[0][1] if gs else ''
    own = [dict(at=[round(e['cx']*Z,1),round(e['cy']*Z-top,1)],r=[round(e['rx']*Z,1),round(e['ry']*Z,1)],side=e['side'],x=[round(float(e['xs'][i]*Z),1) for i in (0,-1)],**{k:[round(float(v*Z-top),1) for v in e[k]] for k in ('top','low','shut')},lash=put(e['lash']),locks=put(e['locks'])) for e in eyes]
    json.dump(dict(unit=8,size=[w,h],top=top,layers=[len(l) for l in d],rim=edge,shapes=true(hem(film(*tidy(trace.pack(sum(d,[]),8),own,[len(l) for l in d]),own,a),edge,a,top,w,h),edge,a,own,top,w,h),eyes=own),open(f'{out}/{n}.json','w'),default=lambda v: v.item() if isinstance(v,np.generic) else v.tolist()); print(n,flush=True)

INK,HAIR,SHADE,SKIN,FACE = '#121319','#3c4050','#222838','#dea290','#ffe1c7'
PALE = '#eeb8a2'                                  # the light shade on her skin
SHINE = '#6b7188'
STUFF = {INK:'dark','#301d16':'dark','#4a2e21':'dark',SHADE:'dark',HAIR:'dark',SHINE:'shine',SKIN:'skin',FACE:'skin','#eeb8a2':'skin','#b77a71':'skin','#f9f1df':'cream','#d0bcab':'cream','#cfa876':'cream','#f8f8f4':'white','#c7c6cc':'white'}
def tidy(all_, eyes, layers):
    """What a frame of 1440 pixels gets wrong around the face, the same way in all the drawings: brows are one dark stroke and no cloth shows between the locks. Also where the lines begin."""
    cx,cy = np.mean([e['at'] for e in eyes],0); out = []; lines = 0
    for i,s in enumerate(all_):
        if i==sum(layers[:3]): lines = len(out)
        x0,y0,x1,y1 = [v/8 for v in s[2:6]]; x,y,w,h = ((x0+x1)/2-cx)/Z,((y0+y1)/2-cy)/Z,(x1-x0)/Z,(y1-y0)/Z; c = s[0]
        if not isinstance(c,str) or abs(x)>=230: out.append(s); continue
        if max(int(c[k:k+2],16) for k in (1,3,5))>60:
            keep = [p for p in re.findall('M[^M]*',s[1]) if max(np.ptp(np.vstack(curves(p)),0))/8/Z>6]
            if not keep: continue
            s = [c,''.join(keep),*s[2:]]
        b,q = int(c[5:],16),int(c[1:3],16); cloth = q>150 and not q-b>45 and (y1-cy)/Z<130; long,thin = sorted(cv2.minAreaRect(np.float32(np.vstack(curves(s[1]))/8/Z))[1])[::-1]
        if cloth and (i>=layers[0] or abs(x)<150): s = [SKIN,*s[1:]]
        elif cloth and w*h<9000: continue
        elif q-b>45 and q<205 and q>120 and w<26 and h<26 and abs(y)<60: continue
        elif max(w,h)<12 and -150<y<130: continue
        elif q<80 and b>=q and long>2.4*thin and long<130 and w>h and -130<y<-45: s = [INK,*s[1:]]
        out.append(s)
    return out,lines or len(out)

def end(e, nose, dark, dim, hair, o):
    """The tip of a lock that hangs over an eye was wiped off with the lashes: its two edges are carried on until they meet, and it is drawn over the eye as well."""
    a,b = np.array(e['x'])-o[0]; near = lambda m,r: cv2.dilate(m.astype(np.uint8),disc(r))>0; X = np.arange(dark.shape[1]); side = (X-(a+b)/2)*nose/(b-a)*2; edge = np.interp(X,np.linspace(a,b,len(e['top'])),np.array(e['top'])-o[1]); Y = np.arange(dark.shape[0])[:,None]
    l = cv2.connectedComponents((dark|hair).astype(np.uint8),connectivity=8)[1]; n = np.bincount(l[hair],minlength=l.max()+1); n[0] = 0; lock = np.isin(l,np.flatnonzero(n>900*Z)); stop = near(dim,int(9*Z))&(Y<edge)&(side>.25)&(side<1.5)&(X>=0); out = []; k,l,s,_ = cv2.connectedComponentsWithStats((lock&stop).astype(np.uint8),connectivity=8)
    for i in range(1,k):
        x,y,w,h,m = s[i]; q = l==i
        if m<20*Z or h<3: continue
        row = np.flatnonzero(q.any(1)); y0 = row[max(0,len(row)//3)]; xs = np.flatnonzero(q[y0]); at = float(xs.mean()); left = []
        for v in range(y0,max(0,y0-int(34*Z)),-1):
            line = lock[v]; c = int(round(at))
            if not line[c]: break
            p = c-np.argmin(line[:c+1][::-1]) if not line[:c+1].all() else 0; r_ = c+np.argmin(line[c:]) if not line[c:].all() else len(line); left.append((v,p+1,r_)); at = (p+r_)/2
            if r_-p>44*Z: break
        v = np.array(left,float)
        if len(v)<14*Z: continue
        wide = v[:,2]-v[:,1]; slope = np.polyfit(v[:,0]-y0,wide,1); mid = np.polyfit(v[:,0]-y0,(v[:,1]+v[:,2])/2,1); w0 = slope[1]
        if slope[0]>-.12 or w0>34*Z or w0<3*Z: continue
        t = min(-w0/slope[0],46*Z); u = np.linspace(-8*Z,t,24); half = np.maximum(np.where(u<0,w0+u*slope[0],w0*(1-u/t)),0)/2; c = np.polyval(mid,u); edge_ = np.r_[np.c_[c-half,u+y0],np.c_[c+half,u+y0][::-1][1:]]+o
        g = trace.pack([((0,0,0),trace.ink.drawn(Polygon(edge_).buffer(0)))],8)[0]; out.append([INK,*g[1:]])
    if out:
        m = np.zeros(dark.shape,np.uint8); cv2.fillPoly(m,[np.rint((v/8-o)*16).astype(np.int32) for v in curves(e['locks'])],1,shift=4) if e['locks'] else None
        for g in out: cv2.fillPoly(m,[np.rint((v/8-o)*16).astype(np.int32) for v in curves(g[1])],1,shift=4)
        e['locks'] = trace.pack([((0,0,0),[v+(o[0]+.5,o[1]+.5) for v in shapes(cv2.GaussianBlur(m.astype(np.float32),(0,0),.8))])],8)[0][1]
    return out

def film(shapes_, lines, eyes, a):
    """The drawing held against the frame around the face: locks and brows are dark up to where they are dark in the film, so no line breaks off or swells, and where two lines ran into one the skin or the hair between them comes back."""
    h,w = a.shape[:2]; cx,cy = np.mean([e['at'] for e in eyes],0); x0,x1,y0,y1 = [int(np.clip(v,0,m)) for v,m in ((cx-240*Z,w),(cx+240*Z,w),(cy-330*Z,h),(cy+50*Z,h))]; cut_ = np.s_[y0:y1,x0:x1]
    seen,of,tone = flat(shapes_,w,h); seen = seen[cut_]; what = of[seen]; L = cv2.cvtColor(cv2.GaussianBlur(np.float32(a[cut_])/255,(0,0),.7),cv2.COLOR_BGR2LAB)[...,0]; y,x = np.mgrid[y0:y1,x0:x1]
    near = lambda m,r: cv2.dilate(m.astype(np.uint8),disc(r))>0; opened_ = lambda m,r: cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_OPEN,disc(r))>0; soft = lambda m: cv2.GaussianBlur(m.astype(np.float32),(0,0),1.3); edge = np.clip((45-L)/24+.5,0,1)
    def put(c, m):
        found = [v+(x0+.5,y0+.5) for v in shapes(m.astype(np.float32),3)]; return [[c,*v[1:]] for v in trace.pack([((0,0,0),found)],8)] if found else []
    def each(m, least):
        k,l,s,_ = cv2.connectedComponentsWithStats(m.astype(np.uint8),connectivity=8)
        for i in range(1,k):
            if s[i,4]>=least: yield l==i,*s[i,2:4]
    shapes_ = [list(q) for q in shapes_]; hair = what=='hair'; brown = np.zeros(seen.shape,bool)
    for i in np.unique(seen[seen>0]):
        r,b = int(tone[i][1:3],16),int(tone[i][5:],16); m = seen==i
        if b>r+16 and b>95 and np.median(L[m])<36: shapes_[i-1][0] = HAIR
        if r>120 or r<=b+8: continue
        by = near(m,2)&~m
        if (hair&by).sum()>.3*by.sum(): shapes_[i-1][0] = INK
        else: brown |= m
    line = (what=='line')&~brown; zone = (abs(x-cx)<232*Z)&(what!='paper')&~near(brown,3); dark = zone&(L<45); k,l = cv2.connectedComponents((dark|(hair|line)&zone).astype(np.uint8),connectivity=4); dark &= np.isin(l,np.flatnonzero(np.bincount(l.ravel())>150)[1:]); below,above = [],[]
    def common(m, other):
        n = np.bincount(seen[m]); return shapes_[int(n.argmax())-1][0] if n.sum() and isinstance(shapes_[int(n.argmax())-1][0],str) else other
    for m,_,_ in each(hair&zone,20):
        by = near(m,2)&~m
        if m.sum()<1400 and np.median(L[m])<21 and (y[m]<cy-45*Z).all() and (y[m]>cy-130*Z).all() and (line&by).sum()>.4*by.sum(): above += put(INK,soft(near(m,2)&(L<45)))
    for m,_,_ in each(dark&~hair&~line,6): below += put(common(near(m,6)&hair,HAIR),soft(near(m,3)&(dark|hair)))
    above += put(INK,edge*soft(near(opened_(dark&~near(hair,1),1),2)&~near(hair,2)&zone))
    for m,a_,b_ in each(opened_(line&(L>17)&(L<36)&cv2.erode(dark.astype(np.uint8),disc(2)).astype(bool),2),50):
        if b_>1.2*a_: above += put(HAIR if np.median(L[m])>21 else SHADE,soft(near(m,1)))
    dim = np.zeros(seen.shape,np.uint8)
    for e in eyes:
        if e['lash']: cv2.fillPoly(dim,[np.rint((v/8-(x0,y0))*16).astype(np.int32) for v in curves(e['lash'])],1,shift=4)
    for e,nose in zip(eyes,(1,-1)): above += end(e,nose,cv2.erode((dark&(L<43)|hair|line).astype(np.uint8),np.ones((1,3),np.uint8))>0,dim>0,hair,(x0,y0))
    for m,_,_ in each(opened_(line|hair,3)&zone&(L>52),12): above += put(common(near(m,7)&np.isin(what,['skin','cloth'])&(L>60),FACE),(1-edge)*soft(near(m,4)&~near(brown,1)))
    return shapes_[:lines]+below+shapes_[lines:]+above

def rim(im, a, eyes, top, h, w):
    """Her outline against the wall as one smooth path. What is neither ink nor her hair and hangs together with the wall is wall, so the gaps between her locks run up to a point; so is what shows its colour in a gap that is closed all round."""
    q = cv2.cvtColor(np.float32(im/255.),cv2.COLOR_BGR2LAB); wall = np.median(q[20:200,20:120].reshape(-1,3),0); L = q[...,0]; row = np.arange(len(a))[:,None]; k,l,s,_ = cv2.connectedComponentsWithStats((a<.3).astype(np.uint8),connectivity=4); a = np.where(np.isin(l,[i for i in range(1,k) if s[i,4]<2500 and np.linalg.norm(np.median(q[l==i],0)-wall)>9]),1,a); free = a<.05; pale = (L>36)&(q[...,1]<6)&(q[...,2]>-7)&(np.hypot(q[...,1],q[...,2])<10)&(row<1010); near = lambda m,r: cv2.dilate(m.astype(np.uint8),disc(r))>0
    pale &= ~near((cv2.dilate(L,disc(2))-cv2.erode(L,disc(2))<4)&(np.linalg.norm(q-wall,axis=2)>7),2)          # an even patch of another colour is cloth
    for e in eyes: x0,y0,x1,y1 = e['box']; pale[max(0,y0-10):y1+10,max(0,x0-10):x1+10] = False
    k,l,s,_ = cv2.connectedComponentsWithStats((pale|free).astype(np.uint8),connectivity=4); like = np.bincount(l[np.linalg.norm(q-wall,axis=2)<5.5],minlength=k); open_ = np.zeros(k,bool); open_[np.unique(l[free])] = True
    for i in range(1,k):
        x,y,b,c,m = s[i]
        if open_[i] or m>2500 or like[i]<6: continue
        box = np.s_[max(0,y-4):y+c+4,max(0,x-4):x+b+4]; z = l[box]==i; ring = near(z,3)&~near(z,1); open_[i] = (L[box][ring]<45).mean()>.85 and np.linalg.norm(np.median(q[box][z&(L[box]>=np.percentile(L[box][z],65))],0)-wall)<6.5
    out = open_[l]&(l>0); far = cv2.distanceTransform((~out).astype(np.uint8),cv2.DIST_L2,5); deep = cv2.erode(L,disc(2)); a = np.where((far<3.5)&(deep<34),np.clip((wall[0]-L)/(wall[0]-8),0,1),a); a = np.where(out,np.minimum(a,.4),a).astype(np.float32)
    body = (a>.5).astype(np.uint8); body[1150:] = 1; k,l,s,_ = cv2.connectedComponentsWithStats(body&(1-near(cv2.morphologyEx(body,cv2.MORPH_OPEN,disc(5)),1).astype(np.uint8)),connectivity=8)
    for i in range(1,k):          # a loose hair is a grey thread in the film; the tips of the locks are ink
        x,y,b,c,m = s[i]
        if m>25 and max(b,c)>14 and np.median(cv2.erode(L[y:y+c,x:x+b],disc(1))[l[y:y+c,x:x+b]==i])>24: a[l==i] = 0
    for v,least in ((0,150),(1,10)):
        k,l,s,_ = cv2.connectedComponentsWithStats(((a>.5)!=v).astype(np.uint8),connectivity=8-4*v); a[np.isin(l,[i for i in range(1,k) if s[i,4]<least])] = v
    m = np.pad(cv2.GaussianBlur(up(a).clip(0,1),(0,0),.8)[top:top+h,:w],10,mode='edge'); return trace.pack([((0,0,0),[v-9.5 for v in shapes(m,3,2)])],8)[0][1]

def within(path, w, h):
    m = np.zeros((h,w),np.uint8); cv2.fillPoly(m,[np.rint(v*2-8).astype(np.int32) for v in curves(path)],1,shift=4); return m>0

def hem(shapes_, path, a, top, w, h):
    """Along her outline: what the drawing leaves open is filled, and where the dark line around her hair breaks off or frays, one even line follows the edge."""
    seen,of,tone = flat(shapes_,w,h); inside = within(path,w,h); seen[~inside] = 0; what = of[seen]; ink = what=='line'; hair = what=='hair'; near = lambda m,r: cv2.dilate(m.astype(np.uint8),disc(r))>0; below,runs = [],[]
    bare = inside&(seen==0); sure = seen*cv2.erode((seen>0).astype(np.uint8),np.ones((3,3),np.uint8)); far = cv2.distanceTransform(inside.astype(np.uint8),cv2.DIST_L2,5); band = near(bare&(far>2.8),4)&(sure==0); _,l = cv2.distanceTransformWithLabels((sure==0).astype(np.uint8),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL); of_ = np.zeros(l.max()+1,np.int32); of_[l[sure>0]] = sure[sure>0]; next_ = np.where(band,of_[l],0)
    for c in sorted({tone[i] for i in np.unique(next_[next_>0])}):
        found = [v+.5 for v in shapes(near(np.isin(next_,[i for i in range(1,len(tone)) if tone[i]==c]),2).astype(np.float32),2)]
        if found: below += [[c,*v[1:]] for v in trace.pack([((0,0,0),found)],8)]
    seen = np.where(bare,np.where(of_[l]>0,of_[l],0),seen); what = of[seen]; ink = what=='line'; hair = what=='hair'; q = cv2.cvtColor(np.float32(a)/255,cv2.COLOR_BGR2LAB); shine = np.isin(seen,[i for i in range(1,len(tone)) if of[i]=='hair' and tone[i] not in (HAIR,SHADE)]); out = []
    k,l,s,_ = cv2.connectedComponentsWithStats((inside&(shine|~ink&~hair)).astype(np.uint8),connectivity=4)
    for i in range(1,k):          # what is left of the wall along a gap is a mix of wall and ink
        x,y,b,c,m = s[i]
        if m>1500 or y+c+top>1010*Z: continue
        box = np.s_[max(0,y-6):y+c+6,max(0,x-6):x+b+6]; z = l[box]==i; v = np.median(q[box][z],0)
        if v[1]<6 and v[2]<8 and cv2.distanceTransform(np.pad(z,1).astype(np.uint8),cv2.DIST_L2,5).max()<5.5 and np.isin(what[box][near(z,3)&~near(z,1)],['line','hair','paper']).mean()>.8: pass          # a bright thread between the locks
        elif v[0]>80 or v[1]>6 or np.hypot(v[1],v[2])>11 or m>500 and not (far[box][z]<3.5).any() or np.isin(what[box][near(z,2)&~z],['skin','cloth']).any(): continue
        out += [[INK,*g[1:]] for g in trace.pack([((0,0,0),[d+(max(0,x-6)+.5,max(0,y-6)+.5) for d in shapes(near(z,2).astype(np.float32),2)])],8)]
    gy,gx = np.gradient(cv2.GaussianBlur(inside.astype(np.float32),(0,0),2)); at = lambda m,q: m[np.clip(np.rint(q[:,1]-.5).astype(int),0,h-1),np.clip(np.rint(q[:,0]-.5).astype(int),0,w-1)]
    for c in curves(path):
        c = c/8; step = np.r_[0,np.cumsum(np.linalg.norm(np.diff(c,axis=0),axis=1))]
        if step[-1]<30: continue
        t = np.arange(0,step[-1]); c = np.c_[np.interp(t,step,c[:,0]),np.interp(t,step,c[:,1])]; n = np.c_[at(gx,c),at(gy,c)]; n = ndimage.gaussian_filter1d(n,2,axis=0,mode='wrap'); n /= np.maximum(np.linalg.norm(n,axis=1),1e-6)[:,None]
        runs.append((c,n,np.array([at(ink,c+n*k) for k in np.arange(1,8)]).sum(0),np.array([at(hair,c+n*k) for k in range(2,13)]).any(0)))
    known = np.concatenate([d[k&(d>1)] for _,_,d,k in runs]); wide = float(np.clip(np.median(known),3.5,5)) if len(known) else 4.
    for c,n,d,lock in runs:
        bad = lock&(d<.6*wide)
        if bad.sum()<4: continue
        s = int(np.flatnonzero(~bad)[0]) if (~bad).any() else 0; c,n,bad = [np.roll(v,-s,0) for v in (c,n,bad)]; l,q = ndimage.label(ndimage.binary_closing(np.pad(bad,40),np.ones(31))[40:-40])
        for i in range(1,q+1):
            r = np.flatnonzero(l==i)
            if bad[r].sum()<4: continue
            v = np.arange(max(0,r[0]-12),min(len(c),r[-1]+13)); thick = wide*np.clip(np.minimum(v-v[0],v[-1]-v)/10,.3,1)[:,None]; p = Polygon(np.r_[c[v]-n[v]*1.5,(c[v]+n[v]*thick)[::-1]]).buffer(0)
            for z in getattr(p,'geoms',[p]):
                if z.area>12: out += [[INK,*g[1:]] for g in trace.pack([((0,0,0),trace.ink.drawn(z))],8)]
    return below+shapes_+out

def true(shapes_, path, a, eyes, top, w, h):
    """A patch that took the colour of the wrong stuff gets the one it has in the film."""
    seen,of,tone = flat(shapes_,w,h); names = sorted({c for c in tone if c}); of_ = np.array([-1]+[names.index(c) for c in tone[1:]]); lab = np.where(within(path,w,h),of_[seen],-1); q = cv2.cvtColor(np.float32(a)/255,cv2.COLOR_BGR2LAB); own,out = {},[]
    stuff = [min(STUFF,key=lambda k: np.abs(np.int32(keys.bgr(k))-np.int32(keys.bgr(c))).sum()) for c in names]
    for c in range(len(names)):
        m = cv2.erode((lab==c).astype(np.uint8),np.ones((5,5),np.uint8))>0
        if m.sum()>1500: own[c] = np.median(q[m],0)
    for c in range(len(names)):
        k,l,s,mid = cv2.connectedComponentsWithStats(cv2.erode((lab==c).astype(np.uint8),np.ones((3,3),np.uint8)),connectivity=4)
        for i in range(1,k):
            x,y,b,g,m = s[i]
            if m<30 or m>4000 or y+g+top>1200*Z or any(abs(mid[i][0]-e['at'][0])<2.6*e['r'][0] and abs(mid[i][1]-e['at'][1])<2*e['r'][1] for e in eyes): continue
            box = np.s_[max(0,y-6):y+g+6,max(0,x-6):x+b+6]; z = l[box]==i; v = np.median(q[box][z],0); far = {j: np.linalg.norm(v-p) for j,p in own.items()}; best = min(far,key=far.get)
            if STUFF[stuff[best]]!=STUFF[stuff[c]] and far[best]<18 and far.get(c,99)>max(9,far[best]+7): out += [[names[best],*p[1:]] for p in trace.pack([((0,0,0),[d+(max(0,x-6)+.5,max(0,y-6)+.5) for d in shapes(cv2.dilate(z.astype(np.float32),disc(2)),2)])],8)]
    return shapes_+out

def pack(out, head, raw, body, name):
    """What the page needs: the shapes, the eyes in pixels of the frame, the outlines of her parts, the body that stands still and the ways between the drawings."""
    old = json.load(open(head)); data = open(raw,'rb').read(); ways = bytearray(); n = 2*(old['grid']+1)**2; at = lambda v,t: [round((q+t)/Z,1) for q in v]
    def way(o):
        k,i = 0,o
        while k<n: k += data[i]<128; i += 1
        ways.extend(data[o:i]); return len(ways)-(i-o)
    def eye(e, t):
        lash = curves(e['lash'])[0:] if e['lash'] else []; q = np.vstack(lash)/8 if lash else np.array([[e['x'][0],e['top'][0]]]); xs = np.linspace(*e['x'],len(e['top'])); down = np.interp(q[:,0],xs,np.array(e['shut'])-e['top'])
        x0,x1 = min(q[:,0].min(),e['x'][0])-5,max(q[:,0].max(),e['x'][1])+5; y0,y1 = min(q[:,1].min(),min(e['top']))-5,max((q[:,1]+down).max(),max(e['low'])+14,max(e['shut']))+5
        return dict(cx=round(e['at'][0]/Z,1),cy=round((e['at'][1]+t)/Z,1),rx=round(e['r'][0]/Z,1),ry=round(e['r'][1]/Z,1),side=e['side'],x=at(e['x'],0),**{k:at(e[k],t) for k in ('top','low','shut')},lash=e['lash'],locks=e['locks'],box=[*at((x0,),0),*at((y0,),t),*at((x1,),0),*at((y1,),t)])
    def lay(paths, t):
        q = np.vstack([v for p in paths if p for v in curves(p)] or [np.array([[7040,9200],[7056,9216.]])])/8; return [*at(q.min(0)[:1],0),*at(q.min(0)[1:],t),*at(q.max(0)[:1],0),*at(q.max(0)[1:],t)]
    def drawing(k, d):
        j = json.load(open(f'{out}/{k}.json')); t = j['top']; near = [[c,p] for c,p,*_ in j['shapes']]
        return dict(stop=d['stop'],x=d['x'],y=d['y'],top=round(t/Z,2),shapes=near,rim=j['rim'],eyes=[eye(e,t) for e in j['eyes']],cut=j['cut'],under=j['under'],behind=j['behind'],lay=lay([p for k in ('under','behind') for _,p in j[k]],t),box={q:lay([p],t) for q,p in j['cut'].items()})
    draw = {k:drawing(k,d) for k,d in old['drawings'].items()}; edges = [[a,b,far,way(i),way(o)] for a,b,far,i,o in old['edges']]; still = json.load(open(body)); dx,dy = still['step']; still['box'] = {q:[a+b/Z for a,b in zip(lay(p,0),(dx,dy,dx,dy))] for q,p in (('back',[p for _,p in still['back']]),('front',[still['cut'],still['hand']]))}; still['step'] = [round(v/Z,2) for v in still['step']]
    text = json.dumps(dict(unit=8*Z,grid=old['grid'],body=still,edges=edges,drawings=draw),separators=(',',':')).encode(); z = gzip.compress(text+b'\n'+bytes(ways),9); open(name,'w').write('window.HEAD="'+base64.b64encode(z).decode()+'";\n'); print(len(text),len(ways),len(z))

if __name__=='__main__':
    if sys.argv[1]=='open':
        raw = gzip.decompress(base64.b64decode(re.search('[A-Za-z0-9+/=]{1000,}',open(sys.argv[2]).read())[0])); k = raw.index(b'\n'); open(sys.argv[3],'wb').write(raw[:k]); open(sys.argv[4],'wb').write(raw[k+1:]); sys.exit()
    if sys.argv[1]=='pack': pack(*sys.argv[2:]); sys.exit()
    what,out,films,head = sys.argv[1],sys.argv[2],sys.argv[3:7],sys.argv[7]; ks = list(map(int,sys.argv[8:] or json.load(open(head))['drawings'])); os.makedirs(out,exist_ok=True)
    with ProcessPoolExecutor(min(4,os.cpu_count())) as p:
        if what=='lids':
            lid = even({str(n):e for n,e in p.map(opened,[(films,head,n) for n in ks])}); json.dump(lid,open(f'{out}/lids.json','w')); m = list(p.map(lashed,[(films,head,n,lid[str(n)]) for n in ks]))
            both = [agreed(ks,[q[i][0] for q in m],[q[i][1] for q in m]) for i in range(2)]; np.savez_compressed(f'{out}/lids.npz',**{str(n):np.array([b[i] for b in both],np.float32) for i,n in enumerate(ks)}); sys.exit()
        list(p.map(dict(read=read,colour=colour,parts=parts)[what],[(out,films,head,n) for n in ks]))
