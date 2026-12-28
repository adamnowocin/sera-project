"""The sofa scene of the tab "Sofa": the film of 25 December as it is, nothing cut out. One whole picture, and for every drawing the part of it that differs.
Usage: python3 couch.py FILM OUT.js"""
import json, os, sys
from multiprocessing import get_context
import cv2, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from green import crisp, disc, webp, G

FILM,OUT = sys.argv[1:3]; K,SLOW = 1.25,14
WALL = np.float32([218,228,232]); HOLDS = [3]*49+[2,4,3,3,3,9]+[3]*50+[9]+[3]*7+[10]  # how many frames of the film every drawing stays
STARTS = np.cumsum([0]+HOLDS)

def read(j):
    c = cv2.VideoCapture(FILM); c.set(cv2.CAP_PROP_POS_FRAMES,int(STARTS[j]+HOLDS[j]//2)); ok,f = c.read(); assert ok,j; return clean(f.astype(np.float32))

def wall(f):
    """The empty wall and floor: the flat light colour as far as it goes on from the edge of the picture."""
    m = cv2.morphologyEx((np.abs(G(f,1.2)-WALL).max(-1)<14).astype(np.uint8),cv2.MORPH_CLOSE,disc(1)); m[[0,-1]] = 1; m[:,[0,-1]] = 1; n,l = cv2.connectedComponents(m,connectivity=4); return (l==l[0,0]).astype(np.uint8)

def clean(f):
    """One colour for all of it, so that it does not flicker and goes on beyond the picture."""
    w = np.clip(G(cv2.dilate(1-wall(f),disc(3)).astype(np.float32),1.5)*1.4-.2,0,1)[...,None]; return f*w+WALL*(1-w)

def task(q):
    cv2.setNumThreads(1); j,last = q; f = read(j); base = read(0); d = G(np.abs(f-base).max(-1),1.4); z = cv2.morphologyEx(cv2.morphologyEx((d>5).astype(np.uint8),cv2.MORPH_OPEN,disc(1)),cv2.MORPH_CLOSE,disc(12))
    n,l,s,_ = cv2.connectedComponentsWithStats(z); z = np.r_[False,s[1:,4]>500][l].astype(np.uint8)
    if not z.any(): z[500:520,900:920] = 1
    z = np.clip(G(cv2.dilate(z,disc(12)).astype(np.float32),4)*1.1-.05,0,1); y,x = np.where(z>.004); x0,y0,x1,y1 = [int(v)//4*4 for v in (x.min(),y.min(),x.max()+4,y.max()+4)]; x1,y1 = min(x1,1920),min(y1,1080)
    X0,Y0,X1,Y1 = max(x0-8,0),max(y0-8,0),min(x1+8,1920),min(y1+8,1080); big = crisp(f[Y0:Y1,X0:X1],K); a,b = round((y0-Y0)*K),round((x0-X0)*K); h,w = round((y1-y0)*K),round((x1-x0)*K)
    soft = cv2.resize(z[y0:y1,x0:x1],None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA); mask = np.zeros((*soft.shape,4),np.uint8); mask[...,3] = (soft*255).round()
    r = dict(box=[x0,y0,x1,y1],image=webp(big[a:a+h,b:b+w].round().clip(0,255).astype(np.uint8),84),rim=webp(mask,80))
    if last: m = np.zeros((h,w,4),np.uint8); m[...,3] = (cv2.resize(her(f)[y0:y1,x0:x1],(w,h),interpolation=cv2.INTER_LINEAR)*255).round(); r['her'] = webp(m,70)
    return r

def her(f):
    """Sera on the blue sofa: whatever is not the blue of the sofa, without its thin dark lines."""
    b,g,r = G(f,.8).transpose(2,0,1); m = (~((b-r>34)&(b>92)&(g>62))&(wall(f)<1)).astype(np.uint8); core = cv2.morphologyEx(m,cv2.MORPH_OPEN,disc(6)); n,l,s,_ = cv2.connectedComponentsWithStats(core); m &= cv2.dilate((l==1+np.argmax(s[1:,4])).astype(np.uint8),disc(6))
    n,l,s,_ = cv2.connectedComponentsWithStats(1-m); m |= np.r_[False,s[1:,4]<900][l].astype(np.uint8); return np.clip(G(cv2.dilate(m,disc(1)).astype(np.float32),.8),0,1)

if __name__=='__main__':
    N = len(HOLDS); only = [int(v) for v in os.environ['ONLY'].split(',')] if os.environ.get('ONLY') else range(N)
    with get_context('spawn').Pool(4) as p: R = p.map(task,[(j,j>=N-SLOW) for j in only],chunksize=2)
    base = read(0); head = dict(scale=K,size=[1920,1080],wall='#%02x%02x%02x'%tuple(int(v) for v in WALL[::-1]),frames=[HOLDS[j] for j in only],whole=webp(crisp(base,K).round().clip(0,255).astype(np.uint8),88),box=[r['box'] for r in R],image=[r['image'] for r in R],rim=[r['rim'] for r in R],her=[r.get('her',0) for r in R])
    open(OUT,'w').write('window.COUCH='+json.dumps(head,separators=(',',':'))); print(len(R),'patches',round(os.path.getsize(OUT)/1e6,2),'MB')
    if os.environ.get('LOOK'): cv2.imwrite(os.environ['LOOK'],np.vstack([cv2.resize(np.hstack([read(j),read(j)*her(read(j))[...,None]+np.float32([0,0,255])*(1-her(read(j))[...,None])]),(1600,450),interpolation=cv2.INTER_AREA) for j in (N-14,N-1)]).clip(0,255).astype(np.uint8))
