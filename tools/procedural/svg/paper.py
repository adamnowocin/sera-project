"""The sheet of paper on the desk belongs to the room, and so does the pen until she takes it: here both leave the drawings of the films. The shadow of her hand and what she has written stay, in the colour of the room's sheet."""
import functools, json
import cv2, numpy as np
from sofa import disc, lab, G
from shapely.geometry import Polygon
from shapely.ops import unary_union
import ink as curves
from furniture import SHEETS, PEN

FILMS = dict(desk=(2.25,64.03,290),write=(2.70703,64.03,385))   # as in set.js
ROOM = 4.25                                                     # pixels of the big room to one of the page
FIRST, TAKEN = 20, 24                                           # the drawing of the sitting down in which the sheet appears, and the one in which the pen is hers
TOP = 222,240,250                                               # the room's upper sheet
INKED = 96,58,44                                                # the ink of her pen
NIB = 12, (560,1310,680,1480)                                   # the writing drawing in which the whole metal end of the pen can be seen, and where
part = lambda n,k: n=='write' or n=='desk' and k>=FIRST
size = lambda q,r,how: cv2.morphologyEx(q.astype(np.uint8),how,disc(r))>0
grow = lambda q,r: size(q,r,cv2.MORPH_DILATE)
shrink = lambda q,r: size(q,r,cv2.MORPH_ERODE)
pieces = lambda q: cv2.connectedComponentsWithStats(q.astype(np.uint8),connectivity=4)

def load(work, n, k):
    a = cv2.imread(f'{work}/big/{n}_{k}.jpg'); return a,cv2.resize(cv2.imread(f'{work}/big/{n}_{k}_m.png',0),a.shape[1::-1],interpolation=cv2.INTER_CUBIC)>127,json.load(open(f'{work}/big/{n}_{k}.json'))

def placed(n, j, points):
    """Points of the big room in an enlarged drawing."""
    q,X,Y = FILMS[n]; return ((np.array(points,float)/ROOM-[X,Y])*q-[j['x'],j['y']])/j['unit']*4

def look(a):
    v = lab(G(a.astype(np.float32),1)); return v[...,0],(np.abs(v[...,1])<6)&(v[...,2]<4.5),v

@functools.lru_cache
def nib(work):
    """The metal end of the pen with its dark grip, and the metal alone."""
    a,m,_ = load(work,'write',NIB[0]); L,plain,v = look(a); grip = size(m&(L<46)&(L>16)&(np.abs(v[...,1])<6)&(v[...,2]<1),7,cv2.MORPH_OPEN); c,l,s,_ = pieces(size(plain&(L>66),3,cv2.MORPH_OPEN)); hit = np.bincount(l.ravel(),grow(grip,9).ravel(),c); x0,y0,x1,y1 = NIB[1]
    i = max((i for i in range(1,c) if hit[i]>12 and s[i,4]<2600 and x0<s[i,0] and s[i,0]+s[i,2]<x1 and y0<s[i,1] and s[i,1]+s[i,3]<y1),key=lambda i:s[i,4]); metal = grow(l==i,8); x,y,w,h = cv2.boundingRect(metal.astype(np.uint8)); box = slice(y-34,y+h+4),slice(x-4,x+w+30); own = metal|grow(grip,6)
    return a[box],own[box],metal[box]

def tip(work, a, near):
    """Where that metal end is in another drawing, turned as the pen is held there."""
    p,own,metal = nib(work); x,y,w,h = near; x = max(0,x); y = max(0,y); g = 14; P = [cv2.copyMakeBorder(q.astype(np.uint8),g,g,g,g,cv2.BORDER_CONSTANT) for q in (p,own,metal)]; best = None
    for turn in range(-20,21,4):
        M = cv2.getRotationMatrix2D((P[0].shape[1]/2,P[0].shape[0]/2),turn,1); q,o,e = [cv2.warpAffine(i,M,i.shape[1::-1],flags=f) for i,f in zip(P,(cv2.INTER_LINEAR,cv2.INTER_NEAREST,cv2.INTER_NEAREST))]; s = cv2.matchTemplate(a[y:y+h,x:x+w],q,cv2.TM_SQDIFF,mask=np.dstack([o]*3)); low,_,(u,v),_ = cv2.minMaxLoc(s); low = (low/o.sum()/3)**.5
        if best is None or low<best[0]: best = low,u,v,e>0
    low,u,v,e = best; out = np.zeros(a.shape[:2],bool); out[y+v:y+v+e.shape[0],x+u:x+u+e.shape[1]] = e; return out,low

def cut(work, n, k):
    """An enlarged drawing without the sheet: the picture, its mask and what she has written."""
    a,m,j = load(work,n,k); top = placed(n,j,[np.array(SHEETS,float)[:,i].mean(0) for i in range(4)]); inside = cv2.fillPoly(np.zeros(m.shape,np.uint8),[top.round().astype(np.int32)],1)>0; wide = grow(inside,16); L,plain,v = look(a); none = np.zeros(m.shape,bool)
    skin = m&(v[...,2]>9)&(L>45); x0,y0 = top.min(0).astype(int); x1,y1 = top.max(0).astype(int); metal,off = tip(work,a,(x0,y0-140,x1-x0,y1-y0+140)) if n=='write' or k>=30 else (none,0); off<42 or print('the pen is not found in',n,k,round(off),flush=True)
    pale = m&wide&plain&(L>66)&~metal; c,l,s,_ = pieces(pale); own,near = [np.bincount(l.ravel(),q.ravel(),c)/np.maximum(s[:,4],1) for q in (inside,shrink(wide,2))]; own[0] = near[0] = 0; sheet = (((own>.8)|(near>.97)&(own>.3))&(s[:,4]>40))[l]
    shadow = size(sheet&(L<=90),5,cv2.MORPH_OPEN); c,l,s,_ = pieces(shadow); shadow = ((s[:,4]>1500)&(np.arange(c)>0))[l]
    rest = m&~sheet; body = grow(size(rest,9,cv2.MORPH_OPEN),3)|metal; hat = cv2.morphologyEx(G(L,1),cv2.MORPH_BLACKHAT,disc(9)); ink = (hat>9)&shrink(inside,14)&~grow(body|skin,9)&m if n=='write' else none; c,l,s,_ = pieces(ink); ink = ((s[:,4]>30)&(np.arange(c)>0))[l]
    gone = sheet&~shadow; gone = grow(gone,3)&(gone|m&plain&(L>42)&~shadow); gone |= rest&~body&wide&~shrink(inside,18)&grow(sheet|~m,20)&(L<60)
    if n=='desk' and k<TAKEN:
        x0,y0 = placed(n,j,[(PEN[0][0]-30,PEN[1][1]-45)])[0].astype(int); x1,y1 = placed(n,j,[(PEN[1][0]+30,PEN[0][1]+45)])[0].astype(int); w = none.copy(); w[y0:y1,x0:x1] = True
        grey = w&rest&(L<64)&(v[...,2]<3); pen = grow(size(grey,7,cv2.MORPH_OPEN),12)&w&rest&~grow(skin,11)&(L<70); gone |= pen|grow(pen,5)&w&~skin&~grow(skin,11)
    m = m&~(gone&~metal); c,l,s,_ = cv2.connectedComponentsWithStats(m.astype(np.uint8)); edge = np.bincount(l.ravel(),(~shrink(inside,24)).ravel(),c); keep = (edge==0)&(s[:,4]>60); keep[1+s[1:,4].argmax()] = True; keep[0] = False; m &= keep[l]
    under = grow(inside,60); under[:,int(placed(n,j,[(1400,2500)])[0][0]):] = False; under |= wide; c,l,s,_ = pieces(m&plain&(L>80)&~shadow&~metal); crumb = (s[:,4]<(3000 if n=='desk' else 900))&(np.bincount(l.ravel(),under.ravel(),c)>.95*s[:,4]); crumb[0] = False; m &= ~(grow(crumb[l],2)&plain&(L>60)&~shadow&~metal)
    if ink.any(): a = cv2.inpaint(a,grow(ink,3).astype(np.uint8),5,cv2.INPAINT_TELEA)
    on = grow(shadow,3)&plain&~metal&~grow(skin,3)&(L>45); white = np.median(a[sheet&(L>90)],0) if (sheet&(L>90)).any() else np.full(3,250.); b = a.astype(np.float32); b[on] *= np.array(TOP)/white; return b.clip(0,255).astype(np.uint8),m,ink

def written(q, k=4):
    """What she has written, as thin strokes in the ink of the pen; q: where it is in the enlarged drawing."""
    y,x = np.nonzero(q)
    if not len(y): return []
    x0,y0 = x.min()-6,y.min()-6; c = cv2.resize(q[y0:y.max()+7,x0:x.max()+7].astype(np.float32),None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC); found,_ = cv2.findContours((G(c,3)>.42).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    lines = [Polygon((f[:,0]/4.+(x0,y0))/k).buffer(.12).simplify(.12) for f in found if len(f)>12]; q = curves.drawn(unary_union(lines)) if lines else []; return [(INKED,q)] if len(q) else []
