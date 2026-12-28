"""Takes the poses of a motion from a film on one flat colour and lays them out as guides for an image model to redraw.
python3 frames.py FILM.mp4 OUT_DIR --every 3 --per 5 [--start 0.5 --end 2.5] [--name walk] [--standing 820] [--size 3840x2160]
--every: every n-th frame. --per: figures on one sheet (4 to 6 stay sharp at 8K). --standing: pixels of the film the character is tall when standing straight; left out, the tallest frame.
Writes guide-1.png, guide-2.png ... and layout.json, by which sheet.py --layout puts every redrawn figure back where it was in the film, to a fraction of a pixel."""
import argparse, json, os, subprocess, sys
import cv2, numpy as np
sys.dont_write_bytecode = True

def keyed(a):
    """Which pixels are the figure: what is far from the colour at the edge of the picture."""
    back = np.median(np.vstack([a[2],a[:,2],a[:,-3]]),0); f = cv2.cvtColor(a,cv2.COLOR_BGR2LAB).astype(int); b = cv2.cvtColor(np.uint8([[back]]),cv2.COLOR_BGR2LAB)[0,0].astype(int); d = np.hypot(f[...,1]-b[1],f[...,2]-b[2])+.35*np.abs(f[...,0]-b[0]); m = (d>30).astype(np.uint8); m = cv2.erode(cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3),np.uint8)),np.ones((3,3),np.uint8)); n,l,s,_ = cv2.connectedComponentsWithStats(m)
    return np.isin(l,[i for i in range(1,n) if s[i,4]>.01*s[1:,4].max()]) if n>1 else m>0

if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument('film'); p.add_argument('out'); p.add_argument('--every',type=int,default=3); p.add_argument('--per',type=int,default=5); p.add_argument('--start',type=float,default=0); p.add_argument('--end',type=float,default=1e9); p.add_argument('--name',default='f'); p.add_argument('--standing',type=float); p.add_argument('--size',default='3840x2160'); o = p.parse_args(); os.makedirs(o.out,exist_ok=True); W,H = map(int,o.size.split('x')); v = cv2.VideoCapture(o.film); fps = v.get(cv2.CAP_PROP_FPS) or 24; got = []; n = 0
    while True:
        ok,a = v.read()
        if not ok: break
        t = n/fps
        if o.start<=t<=o.end and (n-round(o.start*fps))%o.every==0:
            m = keyed(a); y,x = np.nonzero(m)
            if len(y)>500: got.append((n,a,m,(x.min(),y.min(),x.max()+1,y.max()+1)))
        n += 1
    if not got: sys.exit('no figure found: the film needs one flat background colour')
    pad = 14; stand = o.standing or max(b[3]-b[1] for *_,b in got); sheets = [got[i:i+o.per] for i in range(0,len(got),o.per)]; k = min(min((H*.94)/max(b[3]-b[1]+2*pad for *_,b in s) for s in sheets),min((W*.95)/sum(b[2]-b[0]+2*pad+20 for *_,b in s) for s in sheets)); cells = []; g = got[0][3]; feet = np.nonzero(got[0][2][g[3]-int(.03*stand):g[3]].any(0))[0]; ground = [float((feet[0]+feet[-1])/2),float(max(b[3] for *_,b in got))]
    for i,s in enumerate(sheets,1):
        im = np.full((H,W,3),(236,236,236),np.uint8); room = (W-sum((b[2]-b[0]+2*pad)*k for *_,b in s))/(len(s)+1); x = room; low = max(b[3] for *_,b in s)
        for n,a,m,b in s:
            w,h = (b[2]-b[0]+2*pad)*k,(b[3]-b[1]+2*pad)*k; y = (H+(max(q[3][3]-q[3][1] for q in s)+2*pad)*k)/2-h; film = (b[0]-pad,b[1]-pad); M = np.float32([[1/k,0,film[0]-x/k],[0,1/k,film[1]-y/k]]); z = np.s_[int(y):int(y+h)+1,int(x):int(x+w)+1]; big = cv2.warpAffine(a,M,(W,H),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP)[z]; q = cv2.warpAffine(m.astype(np.float32),M,(W,H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)[z][...,None]; im[z] = (big*q+im[z]*(1-q)).round(); cells.append(dict(name=f'{o.name}-{n:03d}',sheet=i,frame=n,time=round(n/fps,3),x=x,y=y,w=w,h=h,k=k,pad=pad*k,film=[float(f) for f in film])); x += w+room
        cv2.imwrite(os.path.join(o.out,f'guide-{i}.png'),im)
    json.dump(dict(size=[W,H],standing=float(stand),ground=ground,fps=fps,every=o.every,cells=cells),open(os.path.join(o.out,'layout.json'),'w'),indent=1); print(f'{len(got)} poses on {len(sheets)} sheets, each figure {stand*k:.0f} pixels tall on a {W} x {H} guide ({stand*k*7680/W:.0f} at 8K)')
