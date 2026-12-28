"""Turns one drawing of the clip into curves: a flat shape per material, shadow and light tones inside it, and ink with its real thick-to-thin outline."""
import cv2, numpy as np
from scipy import ndimage as ni
from skimage import measure

PAL = {'bg':'eae6dc','hair':'3c4356','hairD':'222736','hairH':'6c7186','skin':'fde1ca','skinM':'efc6b0','skinS':'d5a190','shirt':'f8f8f3','shirtS':'bfbdc3','coat':'f9f0e2','coatS':'c8b6a9','gold':'d3b07d','goldD':'9d805a','iris':'86a9c9','irisL':'b9cde0','irisD':'4c6480'}
NAMES = list(PAL); BASE = 6.0; RAMP = 9
GROUP = {'bg':['bg'],'coat':['coat','coatS'],'shirt':['shirt','shirtS'],'gold':['gold','goldD'],'skin':['skin','skinM','skinS'],'hair':['hair','hairD','hairH']}
TONES = {'hair':[('hairD',21.8,-1),('hairH',35,1)],'skin':[('skinM',87.2,-1),('skinS',79.5,-1)],'shirt':[('shirtS',87,-1)],'coat':[('coatS',85.5,-1)],'gold':[('goldD',64,-1)]}
hx = lambda h: np.array([int(h[i:i+2],16) for i in (4,2,0)], np.uint8)
lab = lambda im: cv2.cvtColor(im.astype(np.float32)/255, cv2.COLOR_BGR2LAB)
LABS = np.array([lab(hx(PAL[n])[None,None])[0,0] for n in NAMES])
G = lambda a,s: cv2.GaussianBlur(a.astype(np.float32),(0,0),s)
disc = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
_G = np.stack(np.meshgrid(np.arange(0,102,2),np.arange(-40,42,2),np.arange(-40,62,2),indexing='ij'),-1).astype(np.float32)
_LUT = np.stack([((_G-c)**2).sum(-1) for c in LABS]).argmin(0).astype(np.int8)

def nearest(A):
    q = [np.clip(((A[...,c]-o)/2).round().astype(np.int32),0,_LUT.shape[c]-1) for c,o in ((0,0),(1,-40),(2,-40))]
    return _LUT[q[0],q[1],q[2]].astype(np.int32)

def inkness(A):
    """1 on a line, 0 beside it."""
    L = A[...,0]
    ring = G(cv2.morphologyEx(L,cv2.MORPH_CLOSE,disc(9)),2)
    eye = cv2.dilate(irises(A),disc(9))>0
    navy = np.clip((-4-A[...,2])/4,0,1)*(L<34)*~eye
    wide = np.clip((ring-L)/np.maximum(ring-BASE,5),0,1)
    # Hair is dark itself: base 28, shadow 16, line 4. Next to hair only a truly dark pixel is a line, so shadow tips and loose strands stay clean.
    hair = cv2.dilate(((A[...,2]<-2.5)&(L>13)&(L<62)&~eye).astype(np.uint8),disc(4))>0
    shirt = cv2.blur(((L>70)&(A[...,2]<3.9)&(A[...,1]<3)).astype(np.float32),(13,13))>.6
    wide = wide*np.where(hair&~shirt,np.clip((20-cv2.erode(L,disc(2)))/8,0,1),1)
    ink = navy*np.clip((13-L)/6,0,1)+(1-navy)*wide
    # The lash line is wider than any other line, but it is warm black, unlike the hair.
    lash = cv2.morphologyEx(((L<20)&(A[...,2]>-4)).astype(np.uint8),cv2.MORPH_OPEN,disc(2)).astype(np.float32)
    return np.maximum(ink,G(lash,.7)), navy

def grow(o):
    i = ni.distance_transform_edt(o<0,return_distances=False,return_indices=True)
    return o[i[0],i[1]]

def curves(field, level, eps=.14, area=5, sig=1.0):
    out=[]; ys,xs = np.where(field>level)
    if not len(ys): return out
    y0,x0 = max(ys.min()-3,0),max(xs.min()-3,0)
    F = np.pad(field[y0:ys.max()+4,x0:xs.max()+4],1,constant_values=-1)
    for c in measure.find_contours(F,level):
        if len(c)<6 or not np.allclose(c[0],c[-1]): continue
        c = c[:-1,::-1]-1+[x0,y0]
        if abs(.5*np.sum(c[:,0]*np.roll(c[:,1],-1)-c[:,1]*np.roll(c[:,0],-1)))<area: continue
        if len(c)>12: c = ni.gaussian_filter1d(c,sig,axis=0,mode='wrap')
        c = cv2.approxPolyDP(c.astype(np.float32)[:,None],eps,True)[:,0]
        if len(c)>=3: out.append(c)
    return out

def sharpen(c, im, sig=1.2):
    """Moves an edge without a line to where the colours really change, so it does not follow the pixel grid."""
    q = np.vstack([c,c[:1]]); L = np.r_[0,np.cumsum(np.hypot(*np.diff(q,axis=0).T))]; n = max(int(L[-1]/1.2),8); u = np.arange(n)*L[-1]/n
    p = np.stack([np.interp(u,L,q[:,k]) for k in (0,1)],1); s = ni.gaussian_filter1d(p,2.5,axis=0,mode='wrap') if n>30 else p; t = np.roll(s,-2,0)-np.roll(s,2,0); t /= np.maximum(np.hypot(*t.T),1e-6)[:,None]
    N = np.stack([-t[:,1],t[:,0]],1); o = np.arange(-3.5,3.51,.5); X = p[:,None]+N[:,None]*o[None,:,None]
    V = cv2.remap(im.astype(np.float32),X[...,0].astype(np.float32),X[...,1].astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    a,b = V[:,:2].mean(1),V[:,-2:].mean(1); d = b-a; k = (d*d).sum(1); w = ((V-a[:,None])*d[:,None]).sum(2)/np.maximum(k,1)[:,None]
    side = np.sqrt(((V-a[:,None]-w[...,None]*d[:,None])**2).sum(2)).max(1); good = (k>900)&(w.min(1)>-.2)&(w.max(1)<1.2)&(side<26)
    up = (w[:,:-1]<.5)&(w[:,1:]>=.5); i = np.where(up,abs(o[:-1]+.25),99).argmin(1); r = np.arange(n); good &= up[r,i]
    e = o[i]+.5*(.5-w[r,i])/np.maximum(w[r,i+1]-w[r,i],1e-3); good &= abs(e)<2
    g = ni.gaussian_filter1d(good.astype(float),1.5,mode='wrap'); e = ni.gaussian_filter1d(np.where(good,e,0),1.5,mode='wrap')/np.maximum(g,1e-3)*np.clip(g*1.5,0,1)
    p = p+N*e[:,None]; return cv2.approxPolyDP((ni.gaussian_filter1d(p,min(sig,n/12),axis=0,mode='wrap')).astype(np.float32)[:,None],.14,True)[:,0]

def lashes(A): return cv2.morphologyEx(((A[...,0]<20)&(A[...,2]>-4)).astype(np.uint8),cv2.MORPH_OPEN,disc(4))

def irises(A):
    blue = cv2.morphologyEx(((A[...,2]<-9)&(A[...,0]>44)&(A[...,1]<2)).astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    n,l,_,_ = cv2.connectedComponentsWithStats(cv2.dilate(blue,np.ones((9,9),np.uint8)))
    m = np.zeros(blue.shape,np.uint8); size = np.bincount(l[blue>0],minlength=n)
    white = (A[...,0]>94.5)&(abs(A[...,2])<6); lash = lashes(A)>0
    for i in range(1,n):
        if size[i]<=25: continue
        q = l==i; ring = (cv2.dilate(q.astype(np.uint8),disc(18))>0)&~q
        if (size[i]>90 and (white&ring).sum()>60) or (lash&ring).sum()>80: m[q]=1
    return m

def inpaint(X, w, s=1.3, best=None):
    """Values where w holds, spread smoothly under the lines. Where there are `best` pixels nearby, only they count."""
    b = w if best is None else best; W = G(w,s); B = G(b,s); Y = (G(np.where(b,X,0),s)+.001*G(np.where(w,X,0),s))/np.maximum(B+.001*W,1e-6)
    i = ni.distance_transform_edt(W<.2,return_distances=False,return_indices=True)
    return Y[i[0],i[1]]

def materials(A, ink, navy):
    s = G(A,.8); g = sum(cv2.Sobel(s[...,c],cv2.CV_32F,1,0)**2+cv2.Sobel(s[...,c],cv2.CV_32F,0,1)**2 for c in range(3))**.5
    near = nearest(s); group = np.zeros(len(NAMES),np.int32)
    keys = list(GROUP)
    for k,v in enumerate(keys):
        for n in GROUP[v]: group[NAMES.index(n)]=k
    for n in ('iris','irisL','irisD'): group[NAMES.index(n)]=keys.index('shirt')
    M = group[near]
    seed = (cv2.dilate((ink>.22).astype(np.uint8),np.ones((3,3),np.uint8))==0)&(g<9)
    hair = keys.index('hair'); seed |= (navy>.7)&(ink<.45)&(A[...,0]<34)
    M = np.where(seed,M,-1); M = grow(M)
    skin = keys.index('skin'); cloth = [keys.index(k) for k in ('coat','shirt','gold')]
    for k in range(len(keys)):
        c,l,st,_ = cv2.connectedComponentsWithStats((M==k).astype(np.uint8),connectivity=4)
        for i in range(1,c):
            if st[i,4]>(1500 if keys[k]=='bg' else 400): continue
            x,y,w,h,_a = st[i]; sl = np.s_[max(y-6,0):y+h+6,max(x-6,0):x+w+6]; m = l[sl]==i
            edge = (cv2.dilate(m.astype(np.uint8),disc(5))>0)&~m
            # Background enclosed by cloth is a pale shadow on the cloth.
            worn = keys[k]=='bg' and np.isin(M[sl][edge],cloth).mean()>.5
            if st[i,4]<40 or worn or (st[i,4]<=400 and k not in (skin,hair) and np.mean(M[sl][edge]==skin)>.6): q=M[sl]; q[m]=-1
    M = grow(M); hair = keys.index('hair')
    # A gap between two locks or a loose strand is too narrow for a seed of its own, but nothing that light can be hair and nothing else is that dark and blue.
    M = np.where((A[...,0]<60)&(A[...,2]<-2.5)&(ink<.5),hair,M)
    light = (A[...,0]>60)&(ink<.5); M = np.where((M==hair)&light,grow(np.where(M==hair,-1,M)),M)
    return whole(M,ink,keys,A), keys

def whole(M, ink, keys, A):
    """A line always runs between two materials, so a field between lines is made of one: small parts of another one take its side.
    In a small field the colour of the whole field tells the background, and other materials count little if they show nowhere around."""
    bg,hair = keys.index('bg'),keys.index('hair'); field = (M!=hair)&(ink<.35); n,l,st,_ = cv2.connectedComponentsWithStats(field.astype(np.uint8),connectivity=4); out = M.copy(); K = len(keys)
    votes = np.bincount(l[field]*K+M[field],minlength=n*K).reshape(n,K); turned = np.zeros(M.shape,bool)
    for i in range(1,n):
        x,y,w,h,area = st[i]; v = votes[i].astype(float); sl = np.s_[max(y-26,0):y+h+26,max(x-26,0):x+w+26]; m = l[sl]==i; here = M[sl]
        if area<3000:
            near = (cv2.dilate(m.astype(np.uint8),disc(24))>0)&~m&field[sl]; v *= np.where(np.bincount(here[near],minlength=K)>.04*near.sum(),1,.25)
            v[bg] = votes[i,bg]*np.clip(2-np.linalg.norm(np.median(A[sl][m],0)-LABS[0])/5,.3,1.8)
            if area<700 and near.any(): v[bg] += .05*area*(np.mean(here[near]==bg)>.3)
            to = v.argmax(); flip = m&(here!=to)
        elif 0<v[bg]<area:
            to = v.argmax(); lost = m&((here!=bg) if to==bg else (here==bg)); c,k,s,_ = cv2.connectedComponentsWithStats(lost.astype(np.uint8),connectivity=4); keep = s[:,4]<=min(8000,.25*area); keep[0] = False; flip = keep[k]
        else: continue
        if flip.any(): out[sl][flip] = to if area<3000 or to==bg else grow(np.where(m&(here!=bg),here,-1))[flip]; turned[sl] |= flip
    if not turned.any(): return M
    edge = (cv2.dilate(turned.astype(np.uint8),disc(9))>0)&(ink>=.35)&(M!=hair); return grow(np.where(edge,-1,out))

def drawing(im, zone=None):
    A = lab(im); ink,navy = inkness(A); M,keys = materials(A,ink,navy); zone = cv2.dilate(irises(A),disc(42))>0 if zone is None else zone
    if zone.any():
        white = keys.index('shirt')
        blue = (A[...,2]<10)&(A[...,1]<8)&(A[...,0]>40)
        E = np.where(zone&(ink<.45),np.where(blue,white,np.where(A[...,0]<40,keys.index('hair'),keys.index('skin'))),-2)
        E[M==keys.index('bg')]=-2; M = grow(np.where(zone&(ink>=.45),-1,np.where(E>=0,E,M)))
    L = A[...,0]; fills=[]
    P = {k:G(M==i,.8) for i,k in enumerate(keys)}
    for i,k in enumerate(keys):
        if k=='bg' or not (M==i).any(): continue
        rest = np.max([P[q] for q in keys if q!=k],0); f = P[k]-rest
        fills.append((k,hx(PAL[k]).tolist(),[sharpen(c,im) for c in curves(G(f,.6),-.06,area=14)]))
        clear = (M==i)&(ink<.3)
        if k=='hair': clear &= (L<58)&(A[...,2]<-5)
        if clear.sum()<30: continue
        # A loose strand has one flat colour.
        body = cv2.morphologyEx(((M==i)|(ink>.5)).astype(np.uint8),cv2.MORPH_OPEN,disc(5)) if k=='hair' else None
        T = G(inpaint(L,clear,1.0,clear&(cv2.dilate((ink>.3).astype(np.uint8),disc(2))==0)),.7)
        for name,lv,sgn in TONES.get(k,[]):
            q = (T-lv)*sgn*.08
            # Thin strokes and tips of shadow are washed out by the pixel grid: they are found by contrast, not by absolute darkness.
            if name=='hairD': D = G(np.minimum(L,28),.5); q = np.maximum(q,(cv2.morphologyEx(D,cv2.MORPH_CLOSE,disc(4))-D-3)*.08)
            q = np.minimum(q,f+.10)
            if k=='hair': q = np.minimum(q,G(body,.8)-.5)
            fills.append((name,hx(PAL[name]).tolist(),curves(q,0,area=40 if k=='hair' else 26,sig=1.0 if k=='hair' else 1.6)))
    iris = zone&(M==keys.index('shirt')) if zone.any() else np.zeros(M.shape,bool)
    if iris.any():
        # The iris keeps its soft shading: nested tone steps instead of one flat colour.
        B = cv2.morphologyEx((iris&(A[...,2]<-5.5)).astype(np.uint8),cv2.MORPH_OPEN,disc(1))
        B = cv2.morphologyEx(B,cv2.MORPH_CLOSE,disc(4))>0; B &= iris|(ink>.5)
        w = B&(ink<.35)
        if w.sum()>30:
            X = np.stack([inpaint(im[...,c].astype(np.float32),w,1.0) for c in range(3)],-1); T = G(lab(np.clip(X,0,255))[...,0],.9); mask = G(B,.8)-.45
            lo,hi = np.percentile(T[w],[4,96])
            for s in range(RAMP):
                a,b = lo+(hi-lo)*s/RAMP, lo+(hi-lo)*(s+1)/RAMP; q = w&(T>=(a if s else -9))&(T<(b if s<RAMP-1 else 999))
                if q.sum()<4: continue
                fills.append(('iris',np.median(X[q],axis=0).astype(int).tolist(),curves(mask if s==0 else np.minimum(mask,(T-a)*.12),0,area=8,sig=1.0)))
            spark = zone&(L>93)&(cv2.dilate(B.astype(np.uint8),disc(1))>0)
            fills.append(('spark',[250,252,252],curves(G(spark,.7)-.5,0,area=5,sig=.5)))
    I = G(ink,.45)
    skin = M==keys.index('skin'); near = cv2.blur(skin.astype(np.float32),(13,13)); out=[]
    for lv,dark,brown in ((.5,[40,29,27],[52,54,84]),(.72,[25,16,15],[30,28,44])):
        cs = curves(I,lv,sig=.6,area=4); size = [.5*np.sum(c[:,0]*np.roll(c[:,1],-1)-c[:,1]*np.roll(c[:,0],-1)) for c in cs]; way = np.sign(max(size,key=abs)) if cs else 1
        on = [0<a*way<420 and near[c[:,1].astype(int).clip(0,M.shape[0]-1),c[:,0].astype(int).clip(0,M.shape[1]-1)].mean()>.62 for c,a in zip(cs,size)]
        speck = [abs(a)<25 and near[c[:,1].astype(int).clip(0,M.shape[0]-1),c[:,0].astype(int).clip(0,M.shape[1]-1)].mean()<.1 for c,a in zip(cs,size)]
        out += [[dark,[c for c,q,p in zip(cs,on,speck) if not q and not p]],[brown,[c for c,q in zip(cs,on) if q]]]
    warm = np.isin(M,[keys.index(k) for k in ('skin','coat','gold')]).astype(np.float32); tint = G(warm,5)-.5*G((M==keys.index('hair')).astype(np.float32),5)-.15
    out.insert(2,[[30,42,64],curves(np.minimum(I,.5+tint),.5,sig=.6,area=20)]); out.append([[15,20,31],curves(np.minimum(I,.72+tint),.72,sig=.6,area=20)])
    # Hair-thin lines on skin (the middle of the lips, a lid fold) never get fully dark: they get their own light tone.
    faint = np.minimum(I,np.where((cv2.dilate(I,disc(3))<.66)&(near>.45),1,0))
    pleat = np.minimum(I,np.where(cv2.blur((M==keys.index('shirt')).astype(np.float32),(13,13))>.6,1,0)*(~zone))
    return fills,[[[82,98,150],curves(faint,.24,sig=.6,area=5)],[[122,116,118],curves(pleat,.2,sig=.8,area=12)]]+out+[[[16,17,27],curves(np.minimum(I,G(cv2.dilate(lashes(A),disc(5)),.7)),.72,sig=.6)]]

def raster(fills, inks, w, h, k=2):
    o=np.zeros((h*k,w*k,3),np.uint8); o[:]=hx(PAL['bg'])
    for col,cs in [(c,s) for _,c,s in fills]+inks:
        if not cs: continue
        q=[np.round((c+.5)*k*16-8).astype(np.int32) for c in cs]; p=np.vstack(q)//16; x0,y0=np.maximum(p.min(0)-2,0); x1,y1=p.max(0)+3
        m=np.zeros(o.shape[:2],np.uint8); cv2.fillPoly(m,q,255,cv2.LINE_AA,4); s=o[y0:y1,x0:x1]; a=m[y0:y1,x0:x1,None].astype(np.uint16); s[:]=((s*(255-a)+np.array(col,np.uint16)*a)//255).astype(np.uint8)
    return cv2.resize(o,(w,h),interpolation=cv2.INTER_AREA)
