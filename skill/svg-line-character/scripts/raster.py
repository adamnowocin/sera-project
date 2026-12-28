"""Paints a drawing (the JSON that draw.py writes) into a picture without a browser.
python3 raster.py DRAWING.json OUT.png [--height 1600] [--box x0 y0 x1 y1] [--state eyes=shut] [--back '#6f7d8c' | none]
--box is in pixels of the picture the drawing was made from, as look.py ruler shows them."""
import argparse, json, re
import cv2, numpy as np

NUM = re.compile(r'-?\d+'); T = np.linspace(0,1,17)[1:,None]
bgr = lambda c: np.array([int(c[i:i+2],16) for i in (5,3,1)],float)

def outlines(d):
    """A path of whole numbers (M, then relative c) as polygons."""
    out = []
    for part in re.findall(r'M[^M]*',d):
        v = np.array(NUM.findall(part),float); at = v[:2]; pts = [at[None]]
        for b,c,e in v[2:2+(len(v)-2)//6*6].reshape(-1,3,2): b,c,e = at+b,at+c,at+e; pts.append((1-T)**3*at+3*(1-T)**2*T*b+3*(1-T)*T*T*c+T**3*e); at = e
        out.append(np.vstack(pts))
    return out

def shown(drawing, states=None):
    """The groups that are seen in these states ({'eyes': 'shut'}), from back to front."""
    states = states or {}; return [g for g in drawing['groups'] if 'part' not in g or states.get(g['part'],'open')==g['state']]

def paint(drawing, k, box=None, back=(140,125,111), states=None, shift=None, over=2):
    """k: pixels of the picture to a pixel of the drawing. box: in pixels of the drawing. shift: {'iris': (x, y)} moves the groups of that name. back None: gives four channels."""
    x0,y0,x1,y1 = box or (0,0,*drawing['size']); u = drawing['unit']; W,H = max(1,round((x1-x0)*k)),max(1,round((y1-y0)*k)); s = k*over/u; im = np.zeros((H*over,W*over,4),np.float32); shift = shift or {}
    mask = lambda ds,d=(0,0): cv2.fillPoly(np.zeros(im.shape[:2],np.uint8),[np.rint(((q+np.array(d)*u)*s-np.array((x0,y0))*k*over)*16).astype(np.int32) for t in ds for q in outlines(t)],255,cv2.LINE_AA,4)
    for g in shown(drawing,states):
        clip = mask(g['clip']) if g.get('clip') else None; d = shift.get(g.get('moves'),(0,0))
        for fill,path,a,b,c,e in g['shapes']:
            if c+d[0]*u<x0*u or a+d[0]*u>x1*u or e+d[1]*u<y0*u or b+d[1]*u>y1*u: continue
            l,t,r,m = [int(v) for v in (max(0,(a+d[0]*u)*s-x0*k*over-2),max(0,(b+d[1]*u)*s-y0*k*over-2),(c+d[0]*u)*s-x0*k*over+3,(e+d[1]*u)*s-y0*k*over+3)]; z = np.s_[t:min(im.shape[0],m),l:min(im.shape[1],r)]
            if im[z].size==0: continue
            own = np.zeros(im[z].shape[:2],np.uint8); cv2.fillPoly(own,[np.rint(((q+np.array(d)*u)*s-np.array((x0,y0))*k*over-(l,t))*16).astype(np.int32) for q in outlines(path)],255,cv2.LINE_AA,4); w = own.astype(np.float32)/255
            if clip is not None: w *= clip[z]/np.float32(255)
            w = w[...,None]; im[z][...,:3] = im[z][...,:3]*(1-w)+bgr(fill)*w; im[z][...,3:] = im[z][...,3:]*(1-w)+255*w
    im = cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA)
    if back is None: a = im[...,3:]/255; return np.dstack([im[...,:3]/np.maximum(a,1e-3),im[...,3]]).round().clip(0,255).astype(np.uint8)
    return (im[...,:3]+np.array(back,np.float32)*(1-im[...,3:]/255)).round().clip(0,255).astype(np.uint8)

if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('drawing'); p.add_argument('out'); p.add_argument('--height',type=int,default=1600); p.add_argument('--box',type=float,nargs=4); p.add_argument('--state',action='append',default=[]); p.add_argument('--back',default='#6f7d8c'); o = p.parse_args()
    j = json.load(open(o.drawing)); at,k = j.get('at',(0,0)),j.get('scale',1); box = [(v-at[i%2])*k for i,v in enumerate(o.box)] if o.box else None
    h = box[3]-box[1] if box else j['size'][1]; cv2.imwrite(o.out,paint(j,o.height/h,box,None if o.back=='none' else bgr(o.back),dict(v.split('=') for v in o.state)))
