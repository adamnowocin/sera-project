"""Sera in motion as curves, for the Drawn room tab. WORK is the folder filled by moves.cjs.
moves.py enlarge WORK realesr-animevideov3.pth [PART/PARTS] [NAME,K ...]   the drawings at one scale (700 pixels per metre), four times as large, with her mask: WORK/big
moves.py trace WORK [PART/PARTS] [NAME,K ...]                              each of them as shapes: WORK/done
moves.py pack WORK DATA WALK                                               DATA/moves.js (her ways), DATA/moves-1.js ... and DATA/rest.js (the drawings, in the order she needs them); WALK: the folder filled by walk.py
moves.py ways WORK DATA [READ]                                             only her ways, after passes.cjs WORK: the drawings of DATA in files again, in the order of the new ways; READ: the folder of bent.py with the drawings of pass.json
A drawing that is already there is left alone unless it is named."""
import sys, os, re, glob, json, time, hashlib, cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import sofa
METRE = 700.; PER = dict(walk=700.,desk=2.25*1600/4.52,write=2.70703*1600/4.52,sit=1.9*1600/5.15,lie=2.18*1600/5.15); UNIT = 16
NET = 12                                                                     # film pixels between the knots of the movement from drawing to drawing (keep.py)

# Colours of each film (the most frequent tone of a thing) and of standing Sera, so that nothing changes its tone when she starts to move.
BOOT,SOCK,NECK = (44,43,41),(77,62,56),(219,162,144)
TONE = dict(walk=[((56,53,51),BOOT),((80,68,63),SOCK),((219,172,150),NECK)],desk=[((53,52,47),BOOT),((81,66,52),SOCK),((215,170,152),NECK)],sit=[((53,52,51),BOOT),((84,69,62),SOCK),((221,171,148),NECK)],lie=[((53,52,51),BOOT),((89,69,61),SOCK)]); TONE['write'] = TONE['desk']

def toned(name, film):
    c = np.array([int(name[i:i+2],16) for i in (1,3,5)],float); a,b = [np.array(v,float) for v in zip(*TONE[film])]; w = np.exp(-((c-a)**2).sum(1)/12**2); c += (w[:,None]*(b-a)).sum(0)/max(1,w.sum()); return '#%02x%02x%02x'%tuple(int(v) for v in c.clip(0,255).round())

# The pen in her hand is slate in the film; here it has the blue of the one that lies on the desk. SLATE: where it can be, in the room of the page (1920 wide).
SLATE = (215,480,385,610); BLUES = [0,17,28,54,70],[(8,10,20),(26,42,84),(40,66,122),(96,132,186),(150,178,214)]

def inked(name, box):
    c = [int(name[i:i+2],16) for i in (1,3,5)]; L,a,b = cv2.cvtColor(np.uint8([[c]]).astype(np.float32)/255,cv2.COLOR_RGB2LAB)[0,0]; x,y = (box[0]+box[2])/2,(box[1]+box[3])/2
    return '#%02x%02x%02x'%tuple(round(float(np.interp(L,BLUES[0],v))) for v in zip(*BLUES[1])) if 6<L<64 and -18<b<-7.5 and abs(a)<5 and SLATE[0]<x<SLATE[2] and SLATE[1]<y<SLATE[3] else name

def todo(work, args):
    part = next((a for a in args if re.fullmatch(r'\d+/\d+',a)),'0/1'); i,n = map(int,part.split('/')); named = [a.split(',') for a in args if ',' in a]
    if named: return [(a,int(k)) for a,k in named][i::n],True
    w = json.load(open(f'{work}/ways.json')); ks = sorted({q[0] for r in w['ways'].values() for q in r}|{v[0] for v in w['stand'].values()})
    return ([('walk',k) for k in ks]+[(f,k) for f in ('desk','write','sit','lie') for k in range(len(w['films'][f]['hold']))])[i::n],False

def calm(src, name, box, limit=10.):
    """The drawings of a film with everything that stands still in one common state: where nothing has changed since the drawing before, both get the mean of the whole rest. Only drawings cut to the same box are compared. Otherwise the lines read from them would tremble."""
    out = [cv2.imread(f'{src}/{name}/{k}.webp',-1).astype(np.float32) for k in range(len(box))]; i = 0
    while i<len(box):
        e = i+1
        while e<len(box) and box[e]==box[i]: e += 1
        v = np.stack(out[i:e]); soft = np.stack([cv2.GaussianBlur(np.dstack([q[...,:3]*q[...,3:]/255,q[...,3]]),(0,0),1.2) for q in v]); first = np.zeros(v.shape[:3],int); last = np.zeros(v.shape[:3],int); mean,n = soft[0].copy(),np.ones(v.shape[1:3],np.float32)
        for t in range(1,e-i):
            new = cv2.dilate((np.abs(soft[t]-mean).max(2)>limit).astype(np.uint8),np.ones((5,5)))>0; n = np.where(new,1,n+1); mean += (soft[t]-mean)/n[...,None]; first[t] = np.where(new,t,first[t-1])
        last[-1] = e-i-1
        for t in range(e-i-2,-1,-1): last[t] = np.where(first[t+1]==t+1,t,last[t+1])
        C = np.concatenate([np.zeros_like(v[:1]),np.cumsum(v,0,dtype=np.float64)]); y,x = np.indices(v.shape[1:3])
        for t in range(e-i): a,b = first[t],last[t]+1; out[i+t] = ((C[b,y,x]-C[a,y,x])/(b-a)[...,None]).round().clip(0,255).astype(np.uint8)
        i = e
    return out

def enlarge(work, weights, *args):
    import torch, enlarge as e
    torch.set_num_threads(1); m = e.model(weights); os.makedirs(f'{work}/big',exist_ok=True); jobs,again = todo(work,args); still = None; J = {n:json.load(open(f'{work}/src/{n}.json')) for n in PER}
    for n,k in jobs:
        out = f'{work}/big/{n}_{k}'
        if os.path.exists(out+'.json') and not again: continue
        if n=='write' and not still: still = calm(f'{work}/src',n,J[n]['box'])
        a = still[k] if n=='write' else cv2.imread(f'{work}/src/{n}/{k}.webp',-1); al = (a[...,3]/255. if a.shape[2]==4 else np.ones(a.shape[:2])).astype(np.float32); c = a[...,:3].astype(np.float32); K = J[n]['scale']
        if n in sofa.FILMS: b = sofa.base(n,k,J[n]).astype(np.float32); her = sofa.her(n,k).astype(np.float32)
        else: b = np.full_like(c,(70,60,60)); her = al
        c = c*al[...,None]+b*(1-al[...,None]); q = METRE/(PER[n]*K); y,x = np.nonzero(her>.5); x0,y0,x1,y1 = max(0,x.min()-8),max(0,y.min()-8),min(c.shape[1],x.max()+9),min(c.shape[0],y.max()+9); size = (round((x1-x0)*q),round((y1-y0)*q)); f = lambda v: cv2.resize(v[y0:y1,x0:x1],size,interpolation=cv2.INTER_AREA if q<1 else cv2.INTER_LINEAR)
        c = cv2.copyMakeBorder(f(c).clip(0,255).round().astype(np.uint8),8,8,8,8,cv2.BORDER_REPLICATE); g = e.up(m,c); cv2.imwrite(out+'.jpg',g,[cv2.IMWRITE_JPEG_QUALITY,96]); cv2.imwrite(out+'_m.png',(cv2.copyMakeBorder(f(her),8,8,8,8,cv2.BORDER_CONSTANT)*255).round().astype(np.uint8))
        bx = J[n]['box'][k]; json.dump(dict(x=float(bx[0]+x0/K-8/(q*K)),y=float(bx[1]+y0/K-8/(q*K)),unit=1/(q*K),size=[g.shape[1],g.shape[0]]),open(out+'.json','w')); print(n,k,c.shape,flush=True)

def trace(work, *args):
    import trace as t, motion, paper
    cv2.setNumThreads(1); os.makedirs(f'{work}/done',exist_ok=True); jobs,again = todo(work,args)
    for n,k in jobs:
        out = f'{work}/done/{n}_{k}.json'
        if os.path.exists(out) and not again: continue
        T = time.time(); j = json.load(open(f'{work}/big/{n}_{k}.json')); a = cv2.imread(f'{work}/big/{n}_{k}.jpg'); m = cv2.resize(cv2.imread(f'{work}/big/{n}_{k}_m.png',0),a.shape[1::-1],interpolation=cv2.INTER_CUBIC)>127
        if n in sofa.FILMS: m = sofa.trim(a,sofa.under(n,k,j),m)|sofa.kept(n,k,m); m &= ~sofa.seams(n,k,m)
        words = []
        if paper.part(n,k): a,m,q = paper.cut(work,n,k); words = paper.written(q)
        elif n=='desk': c,l,st,_ = cv2.connectedComponentsWithStats(m.astype(np.uint8)); m = l==1+st[1:,4].argmax()   # loose paper lies on the desk of the room already
        s,l,o = motion.figure(a,m); json.dump(dict(at=[round(j['x'],2),round(j['y'],2)],k=round(j['unit'],5),unit=24,size=[a.shape[1]/4,a.shape[0]/4],shapes=t.pack(words+s+l+o,24)),open(out,'w'),separators=(',',':')); print(n,k,len(s),len(l),len(o),round(time.time()-T,1),'s',flush=True)

def tight(d, q):
    """The path in units q times as large, rounded so that the errors do not add up, without the signs a path can do without."""
    out = ''
    for part in re.findall(r'M[^z]*z',d):
        v = [int(x) for x in re.findall(r'-?\d+',part)]; X,Y = v[:2]; px,py = round(X/q),round(Y/q); out += f'M{px} {py}c'; row = []
        for i in range(2,len(v),6):
            for j in range(0,6,2): row += [round((X+v[i+j])/q)-px,round((Y+v[i+j+1])/q)-py]
            X += v[i+4]; Y += v[i+5]; px,py = round(X/q),round(Y/q)
        out += ' '.join(map(str,row)).replace(' -','-')+'z'
    return out

# Her boots left on the floor: from which drawing to which they stand alone, and the drawing they are always taken from.
BOOTS = [(32,46,36),(50,97,58)]

def boots(work, k, shapes):
    """The shapes of a sofa drawing, parted into the boots that stand beside her, with the loops at their tops, and the rest."""
    m = cv2.imread(f'{work}/big/lie_{k}_m.png',0)>127; s = cv2.connectedComponentsWithStats(m.astype(np.uint8))[2][1:]; s = np.delete(s,s[:,4].argmax(),0); at = [[v*24 for v in (x-3,y-26,x+w+3,y+h+3)] for x,y,w,h,n in s.tolist() if n>3000]
    own = [any(a<=q[2] and b<=q[3] and q[4]<=c and q[5]<=d for a,b,c,d in at) for q in shapes]; return [q for q,o in zip(shapes,own) if o],[q for q,o in zip(shapes,own) if not o]

def moved(shape, dx, dy):
    c,d,x0,y0,x1,y1 = shape; return [c if isinstance(c,str) else [c[0]+dx,c[1]+dy,c[2]+dx,c[3]+dy,*c[4:]],re.sub(r'M *(-?\d+)[ ,]*(-?\d+)',lambda m: f'M{int(m[1])+dx} {int(m[2])+dy}',d),x0+dx,y0+dy,x1+dx,y1+dy]

def settled(work, n, k):
    """A drawing as it was traced, with the boots of the drawing they are always taken from."""
    j = json.load(open(f'{work}/done/{n}_{k}.json')); of = next((r for a,b,r in BOOTS if n=='lie' and a<=k<=b and k!=r),None)
    if of is None: return j
    r = json.load(open(f'{work}/done/lie_{of}.json')); dx,dy = [round((a-b)/j['k']*24) for a,b in zip(r['at'],j['at'])]; j['shapes'] = [moved(q,dx,dy) for q in boots(work,of,r['shapes'])[0]]+boots(work,k,j['shapes'])[1]; return j

# Where the films lie in the room, as in set.js: film pixels to one of the page, and the corner.
FILMS = dict(sit=(1.9,695.49,275),lie=(2.18,760.38,362),desk=(2.25,64.03,290),write=(2.70703,64.03,385))

# The files of the page: a way (the drawings of the walk that no file before it has) or whole films.
FILES = ['home-desk',('desk','write'),'home-sofa',('sit','lie'),'desk-home','sofa-home','desk-sofa','sofa-desk']

def onward(way, one):
    """How a drawing moves to its neighbour: [corner and size of the net, its knots], in units; every knot as the step from the one before it."""
    if not way: return 0
    k = np.array(way['k']).reshape(-1,2); return [*[round((a-o)*UNIT) for a,o in zip(way['at'],one)],*way['n'],np.diff(k.T.ravel(),prepend=0).tolist()] if k.any() else 0

def fitted(entry, art):
    """A packed drawing with a box that holds all of it. A drawing carried to another pose reaches beyond the box it was made in, and the page paints only what is in the box."""
    x,y,k,_,_,shapes,*rest = entry; rows = []
    for _,d in shapes:
        for part in d.split('z'):
            v = [int(q) for q in re.findall(r'-?\d+',part)]
            if not v: continue
            x0,y0 = v[:2]; c = np.array(v[2:]).reshape(-1,3,2); ends = np.vstack([[x0,y0],[x0,y0]+np.cumsum(c[:,2],axis=0)]) if len(c) else np.array([[x0,y0]]); rows += [ends,*((ends[:-1,None]+c[:,:2]).reshape(-1,2),)*bool(len(c))]
    pts = np.vstack(rows); a,b = pts.min(0),pts.max(0)
    for name in (rest[0] if rest else []):
        X,Y,_,w,h = json.loads(art[name])[:5]; q = np.array([X-x,Y-y])*UNIT; a,b = np.minimum(a,q),np.maximum(b,q+np.array([w,h])*UNIT)
    dx,dy = [-int(np.floor(v)) for v in a]; w,h = [int(np.ceil(v/UNIT))+1 for v in b-a]; to = lambda d: re.sub(r'M *(-?\d+)[ ,]*(-?\d+)',lambda m: f'M{int(m[1])+dx} {int(m[2])+dy}',d)
    if len(rest)>1: rest = [rest[0],[q and [q[0]+dx,q[1]+dy,*q[2:]] for q in rest[1]]]
    return [x-dx/UNIT*k,y-dy/UNIT*k,k,w,h,[[c if isinstance(c,str) else [c[0]+dx,c[1]+dy,c[2]+dx,c[3]+dy,*c[4:]],to(d)] for c,d in shapes],*rest]

def pack(work, data, walk, bent=None):
    """Every drawing is kept as text and read when it is needed: [x, y, film pixels per unit, width, height, shapes, drawings that lie under it, how it goes on to the one before and the one after], a shape without its box."""
    import paper, boots as left
    standing = {n:[round(b[0]*UNIT)/UNIT,round(b[1]*UNIT)/UNIT,*b[2:]] for n,b in json.load(open(f'{bent}/made/standing.json')).items()} if bent else {}; w = json.load(open(f'{work}/ways.json')); jobs,_ = todo(work,[]); art = {}; js = lambda v: json.dumps(v,separators=(',',':'),ensure_ascii=False); place = json.load(open(f'{HERE}/walk.json'))
    own = lambda n: {int(re.search(r'_(\d+)\.json$',f)[1]):f for d in (bent,*[f'{bent}/{v}' for v in ('made','even','held','kept','lined')]) for f in glob.glob(f'{d}/{n}_*.json')} if bent else {}; new = {n:own(n) for n in ('desk','write','sit','lie')}
    for n,k in jobs:
        if n=='walk' or new[n]:
            if n=='walk': j = json.load(open(f'{walk}/{k}.json')); X,Y,q = place[str(k)]['film']
            else: j = json.load(open(new[n][min(new[n],key=lambda i: (abs(i-k),i))])); X,Y,q = j['film']          # a drawing that was not made again is so like its neighbour that the neighbour stands for it
            ways = j.get('drift'); j = left.without(j,[standing[b][:4] for b in left.stood(k)]) if n=='lie' and left.stood(k) else j; s = q/j['z']; t = j['unit']/(UNIT*s); one = [round(X+q*j['at'][0],2),round(Y+q*j['at'][1],2),1,*[round(v*s) for v in j['size']],[[c if isinstance(c,str) else [*[round(v/t) for v in c[:4]],*c[4:]],tight(d,t)] for c,d,*_ in j['shapes']]]
            one = left.added(one,left.stood(k),standing) if n=='lie' else one; art[f'{n}/{k}'] = js([*one,*[[]]*(7-len(one)),[onward(ways.get(d),one) for d in ('-1','1')]] if ways else one); continue
        j = settled(work,n,k); q = j['unit']/UNIT
        if n=='write' or n=='desk' and k>=paper.TAKEN:
            z,X,Y = paper.FILMS[n]; put = lambda v,i: (v/j['unit']*j['k']+j['at'][i%2])/z+(X,Y)[i%2]
            for p in j['shapes']: box = [put(v,i) for i,v in enumerate(p[2:])]; p[0] = inked(p[0],box) if isinstance(p[0],str) else [*p[0][:4],*[inked(v,box) for v in p[0][4:]]]
        art[f'{n}/{k}'] = js([*j['at'],j['k'],*[round(v) for v in j['size']],[[toned(c,n) if isinstance(c,str) else [*[round(v/q) for v in c[:4]],*[toned(v,n) for v in c[4:]]],tight(d,q)] for c,d,*_ in j['shapes']]])
    for n,b in standing.items(): art[f'lie/{n}'] = js([*b[:2],1,*[round(v)+1 for v in b[2:4]],b[4]])
    art = {k:js(fitted(json.loads(v),art)) for k,v in art.items()}
    same = {}; art = {k:same[v] if v in same else same.setdefault(v,k) and v for k,v in art.items()}; count = len(art)          # a drawing that repeats another is only its name
    share(data,art,w,dict(unit=UNIT,net=NET*UNIT,metre=METRE,count=0,pen=paper.TAKEN))

def share(data, art, w, known):
    """The drawings in the files of the page, in the order she needs them, and what is known about her ways."""
    js = lambda v: json.dumps(v,separators=(',',':')); count = len(art)
    names = []; stands = {v[0] for v in w['stand'].values()}
    for part in FILES:
        own = [f'walk/{k}' for k in dict.fromkeys([q[0] for q in w['ways'][part]]+(sorted(stands) if not names else []))] if isinstance(part,str) else [k for k in art if k.split('/')[0] in part]
        own = {k:art.pop(k) for k in own if k in art}; name = 'rest.js' if 'lie' in part else f'moves-{len(names)+1}.js'; text = 'window.ART='+js(own)+';\n'; open(f'{data}/{name}','w').write(text)
        names.append(f'{name}?v={hashlib.sha256(text.encode()).hexdigest()[:10]}'); print(name,len(own),'drawings',len(text)//1000,'kB')          # the server lets browsers keep a file for a year
    assert not art, list(art); open(f'{data}/moves.js','w').write('window.MOVES='+js({**known,'count':count,'files':names,**w})+';\n')

def carried(shapes, moved):
    """The shapes with every point of their curves taken where `moved` takes it; the points are in units."""
    def path(d):
        out = ''
        for part in d.split('z'):
            v = [int(i) for i in re.findall(r'-?\d+',part)]
            if not v: continue
            at = np.array(v[:2],float); pts = [at]
            for i in range(2,len(v),6): own = np.array(v[i:i+6],float).reshape(3,2)+at; pts += list(own); at = own[2]
            t = np.rint(moved(np.array(pts))).astype(int); row = []
            for i in range(1,len(t),3): row += (t[i:i+3]-t[i-1]).ravel().tolist()
            out += f'M{t[0][0]} {t[0][1]}c'+' '.join(map(str,row)).replace(' -','-')+'z'
        return out
    return [[c if isinstance(c,str) else [*np.rint(moved(np.array(c[:4],float).reshape(2,2))).astype(int).ravel().tolist(),*c[4:]],path(d)] for c,d in shapes]

def standing(j, f):
    """A drawing that has its place in a film (pass.json), as one of the walk: from the point of the floor on which she stands, 700 pixels to a metre. Her size there is corrected by `size`, the length of her skirt by `skirt` (metres)."""
    x,z = f['at']; s = 1600/(6.4-z); X,Y,q = j['film']; to = METRE/s*f.get('size',1); at = [((X+q*j['at'][0])-960-x*s)*to,((Y+q*j['at'][1])-190-2*s)*to]; k = q/j['z']*to; t = UNIT*k/j['unit']
    e = [round(at[0],2),round(at[1],2),1,*[round(v*k) for v in j['size']],[[c if isinstance(c,str) else [*[round(v*t) for v in c[:4]],*c[4:]],tight(d,1/t)] for c,d,*_ in j['shapes']]]
    return longer(e,f['skirt'],[at[0]+v*k for v in f['still']] if f.get('still') else None) if f.get('skirt') else e

def longer(e, by, still=None):
    """Her skirt `by` metres longer: from the hem of her jacket down it is drawn out, her hands and cuffs (and what is between the columns `still`) stay as they are, and her stockings give way as far as the knees."""
    x,y,_,w,h,shapes = e; tone = lambda c: [int(c[i:i+2],16) for i in (5,3,1)]; im = np.zeros((h+2,w+2,3),np.uint8)
    for c,d in shapes:
        rings = []
        for part in d.split('z'):
            v = [int(i) for i in re.findall(r'-?\d+',part)]
            if not v: continue
            at = np.array(v[:2],float); ring = [at[None]]; u = np.linspace(0,1,6)[1:,None]
            for i in range(2,len(v),6): p,q,r = np.array(v[i:i+6],float).reshape(3,2)+at; ring.append((1-u)**3*at+3*(1-u)**2*u*p+3*(1-u)*u*u*q+u**3*r); at = r
            rings.append(np.rint(np.vstack(ring)/UNIT).astype(np.int32))
        cv2.fillPoly(im,rings,tone(c if isinstance(c,str) else c[4]))
    of = lambda *names: np.any([(im==tone(c)).all(2) for c in names],0); low = lambda m: np.where(m.any(0),h+1-np.argmax(m[::-1],0),-1); rows,cols = np.arange(h+2)[:,None],np.arange(w+2)
    coat = of('#f9f1df','#d0bcab','#ceaa7b','#bb9a70','#a5825c')&(rows>-y-1.15*METRE); skirt = of('#363d50','#222838')&(rows>-y-.95*METRE); skirt = cv2.morphologyEx(skirt.astype(np.uint8),cv2.MORPH_OPEN,np.ones((9,9)))>0
    l,s = cv2.connectedComponentsWithStats(cv2.morphologyEx(skirt.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((21,21))))[1:3]; own = l==1+s[1:,4].argmax(); own &= skirt; hem = low(own); top = np.where(own.any(0),np.argmax(own,0),-1); on = np.nonzero((hem>0)&(hem-top>.03*METRE))[0]
    fit = lambda v,n: np.interp(cols,on,cv2.GaussianBlur(v[on].astype(np.float32)[:,None],(1,2*n+1),0,borderType=cv2.BORDER_REPLICATE)[:,0]); hem = fit(hem,20); top = np.minimum(fit(cv2.erode(np.where(top<0,h,top).astype(np.float32)[:,None],np.ones((41,1)))[:,0],30),hem-20); knee = -y-.4*METRE
    fixed = (of('#ffe1c7','#dda290','#eeb8a2','#b77a71')&(rows>-y-1.05*METRE))|((coat|of('#ffffff','#c5c5cf'))&(rows>top)); fixed = cv2.dilate(cv2.morphologyEx(fixed.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((9,9))),np.ones((13,13)))
    if still: fixed[:,max(0,int(still[0]-x)):max(0,int(still[1]-x))] = 1
    free = np.minimum(cv2.distanceTransform(1-fixed,cv2.DIST_L2,5)/(.02*METRE),1); free = free*free*(3-2*free)
    give = np.where(rows<hem,(rows-top)/(hem-top),(knee-rows)/np.maximum(knee-hem,1)).clip(0,1)*free*by*METRE; give = give.astype(np.float32)
    def moved(p): q = (p/UNIT).astype(np.float32); d = cv2.remap(give,q[None,:,0],q[None,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)[0]; return p+np.stack([0*d,d*UNIT],1)
    return [x,y,1,w,h,carried(shapes,moved)]

def patched(e, patches):
    """Hand work on a finished drawing, painted over it. patches: a colour, how (`area`, `button`, the width of a stroke, thin at its ends, or the colour to give to the areas of this colour that begin at the points) and its points in pixels of the page from the corner of the drawing; a third number 1 makes a corner."""
    import trace; from shapely import affinity; from shapely.geometry import MultiPoint, Point, Polygon; from shapely.ops import unary_union
    drawn = lambda g: [c/8 for c in trace.ink.drawn(affinity.scale(g,8,8,origin=(0,0)))]; out = []
    for colour,how,at in patches:
        if how in ('area','button') or not isinstance(how,str): pass
        else: near = lambda d: (lambda m: any(abs(int(m[1])/UNIT-x)<1.1 and abs(int(m[2])/UNIT-y)<1.1 for x,y in at))(re.match(r'M(-?\d+) (-?\d+)',d)); e[5] = [[how if c==colour and near(d) else c,d] for c,d in e[5]]; continue
        if how=='button':
            for x,y in at: out += [(c,drawn(affinity.scale(Point(x,y).buffer(r,64),.85,1))) for c,r in (('#432a1d',3.1),(colour,1.9))]
            continue
        runs = [[]]
        for i,q in enumerate(at): runs[-1].append(q[:2]); runs += [[q[:2]]] if len(q)>2 and 0<i<len(at)-1 else []
        if how=='area': runs[-1].append(at[0][:2])
        line = np.vstack([smooth(np.array(r,float)) for r in runs if len(r)>1])
        if how=='area': g = Polygon(line).buffer(0)
        else: far = np.r_[0,np.cumsum(np.hypot(*np.diff(line,axis=0).T))]; u = far/far[-1]; r = how/2*np.minimum(1,np.minimum(u,1-u)*6+.15); g = unary_union([MultiPoint([line[i],line[i+1]]).convex_hull.buffer((r[i]+r[i+1])/2) for i in range(len(line)-1)])
        out.append((colour,drawn(g)))
    rows = trace.pack([(np.array([int(c[i:i+2],16) for i in (5,3,1)]),[q*UNIT for q in g]) for c,g in out],1)
    return [*e[:5],e[5]+[[r[0],tight(r[1],1)] for r in rows],*e[6:]]

def smooth(p):
    """A curve through all the points."""
    if len(p)<3: return np.linspace(p[0],p[-1],12)
    q = np.vstack([2*p[0]-p[1],p,2*p[-1]-p[-2]]) if np.hypot(*(p[0]-p[-1]))>1e-6 else np.vstack([p[-2],p,p[1]]); u = np.linspace(0,1,12)[:,None]
    return np.vstack([(2*b+(c-a)*u+(2*a-5*b+4*c-d)*u**2+(3*b-a-3*c+d)*u**3)/2 for a,b,c,d in zip(q,q[1:],q[2:],q[3:])])

def leaning(f, art, films):
    """A drawing between two others, made of one that is already on the page (`of`): the points `pins` of the film (from, to) take the rest with them, and her head goes as a whole."""
    name = f['of']; q,X,Y = films[name.split('/')[0]]; x,y,k,w,h,shapes,*rest = json.loads(art[name]); assert not rest or not rest[0],name
    a,b = np.hsplit(np.array(f['head'],float),2); u,_,v = np.linalg.svd((a-a.mean(0)).T@(b-b.mean(0))); r = (u@np.diag([1,np.sign(np.linalg.det(u@v))])@v).T; g = np.array([[i,j] for i in np.linspace(a[:,0].min(),a[:,0].max(),4) for j in np.linspace(a[:,1].min(),a[:,1].max(),4)])
    p,to = np.hsplit(np.vstack([np.array(f['pins'],float),np.hstack([g,(g-a.mean(0))@r.T+b.mean(0)])]),2); bend = lambda d: (lambda s: s*np.log(s+1e-9))(((d[:,None]-p[None])**2).sum(-1)); n = len(p)
    full = np.zeros((n+3,n+3)); full[:n,:n] = bend(p)+np.eye(n)*.5; full[:n,n:] = np.hstack([np.ones((n,1)),p]); full[n:,:n] = full[:n,n:].T; c = np.linalg.solve(full,np.vstack([to-p,np.zeros((3,2))])); px,pz = f['at']; s = 1600/(6.4-pz)
    def moved(v): t = (v/UNIT*k+[x,y])/q+[X,Y]; t = t+bend(t)@c[:n]+np.hstack([np.ones((len(t),1)),t])@c[n:]; return (t-[960+px*s,190+2*s])*METRE/s*f.get('size',1)*UNIT
    return [0,0,1,0,0,carried(shapes,moved)]

def ways(work, data, read_from=None):
    """After passes.cjs: the drawings that are already in DATA, without those of no way, put in files again for the ways of WORK/ways.json."""
    read = lambda f: (lambda t: json.loads(t[t.index('{'):t.rindex('}')+1]))(open(f).read()); known = read(f'{data}/moves.js'); w = json.load(open(f'{work}/ways.json')); art = {}
    for f in known['files']: art.update(read(f"{data}/{f.split('?')[0]}"))
    for k,f in json.load(open(f'{HERE}/pass.json')).items() if read_from else ():
        art[f"walk/{f['k']}"] = json.dumps(patched(fitted(leaning(f,art,FILMS) if 'of' in f else standing(json.load(open(f'{read_from}/{k}.json')),f),art),f.get('over',[])),separators=(',',':'))
    used = {f'walk/{q[0]}' for r in w['ways'].values() for q in r}|{f'walk/{v[0]}' for v in w['stand'].values()}; assert used<=set(art), used-set(art)
    used |= {v for k,v in art.items() if v[0]!='[' and (k in used or not k.startswith('walk/'))}; art = {k:v for k,v in art.items() if k in used or not k.startswith('walk/')}
    share(data,art,w,known)

if __name__ == '__main__': sofa.SRC = f'{sys.argv[2]}/src'; dict(enlarge=enlarge,trace=trace,pack=pack,ways=ways)[sys.argv[1]](*sys.argv[2:])
