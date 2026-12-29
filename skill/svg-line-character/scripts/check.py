"""Checks drawings against the pictures they were made from. Run it after every draw.py: it finds what the eye passes over.
python3 check.py DRAWING.json PICTURE OUT.jpg        numbers, and the places that differ most, picture beside drawing
python3 check.py --clip OUT.jpg A.json B.json ...    the drawings of one motion in order: feet, height, colours, and what jumps from one to the next"""
import json, os, re, sys
import xml.etree.ElementTree as ET
import cv2, numpy as np
sys.dont_write_bytecode = True
import raster
from shapely.geometry import Polygon
from draw import pupil_in, pupil_off, read, TALL
from look import beside, save, load, BACK

def svg(path):
    """The file as others will open it."""
    if not os.path.exists(path): return ['no SVG beside the JSON']
    t = open(path).read(); bad = []
    try: ET.fromstring(t)
    except ET.ParseError as e: bad.append(f'the SVG does not parse: {e}')
    if '<image' in t or 'base64' in t: bad.append('the SVG holds a picture')
    if re.search(r'NaN|inf|undefined',t): bad.append('the SVG holds broken numbers')
    return bad

def pupils(j, c):
    """The pupils of the drawing against those of the picture, both found in the same way: a few pixels there change the look of a face and not the mean of the figure."""
    bad = []
    for e in j.get('eyes',[]):
        x,y,w,h,_ = e['iris']; b = [int(x-w)-4,int(y-h)-4,int(x+w)+5,int(y+h)+5]; find = lambda v,off: pupil_in(v,e['iris'],Polygon(e['seen']).buffer(0),e['ring'],off); seen,mine = find(c,(0,0)),find(raster.paint(j,1.,b)[...,:3],b[:2])
        if not seen: print(f'the pupil of the {e["name"]} eye cannot be told from the iris in the picture: compare it by eye'); continue
        wrong = pupil_off(e['name'],mine,seen,e['iris'],j['scale'],j['at']) if mine else f'the drawing shows no pupil in the {e["name"]} eye'
        if wrong: bad.append(wrong)
        else: print(f'pupil of the {e["name"]} eye: {np.hypot(mine[0]-seen[0],mine[1]-seen[1])/j["scale"]:.1f} px from its place in the picture')
    return bad

def one(path, picture, out):
    j = json.load(open(path)); k = .25; c,m,_,_ = read(picture,standing=TALL/j['scale']) if abs(TALL/j['scale']-1)>1e-9 else read(picture); H,W = j['size'][1],j['size'][0]
    if (abs(c.shape[0]-H)>9 or abs(c.shape[1]-W)>9): sys.exit(f'{picture} gives {c.shape[1]} x {c.shape[0]}, the drawing is {W} x {H}: is this the picture it was made from?')
    wrong = pupils(j,c)
    a = raster.paint(j,k,back=None); h,w = a.shape[:2]; c,m = cv2.resize(c,(w,h),interpolation=cv2.INTER_AREA),cv2.resize(m,(w,h),interpolation=cv2.INTER_AREA); mine = a[...,3].astype(np.float32)/255; soft = lambda v: cv2.GaussianBlur(v.astype(np.float32),(0,0),2.2); both = (m>.6)&(mine>.6)
    hole = cv2.morphologyEx(((m>.7)&(mine<.4)).astype(np.uint8),cv2.MORPH_OPEN,np.ones((2,2),np.uint8)); more = cv2.morphologyEx(((m<.3)&(mine>.6)).astype(np.uint8),cv2.MORPH_OPEN,np.ones((2,2),np.uint8)); L = lambda v: cv2.cvtColor(v,cv2.COLOR_BGR2LAB).astype(np.float32); d = np.linalg.norm(soft(L(c))-soft(L(a[...,:3])),axis=-1)*both+hole*90+more*60; n = sum(len(g['shapes']) for g in j['groups']); tiny = sum((q[4]-q[2])*(q[5]-q[3])<(9*j['unit'])**2 for g in j['groups'] for q in g['shapes'])
    print(f'{j["name"]}: {n} shapes, {len({q[0] for g in j["groups"] for q in g["shapes"]})} colours, {tiny} tiny ones; mean colour difference {d[both].mean():.1f} (good: under 9); missing inside the figure {hole.sum()/m.sum()*100:.2f} %, too much outside {more.sum()/m.sum()*100:.2f} % (good: under 0.3 each)'); bad = svg(os.path.splitext(path)[0]+'.svg')+wrong
    for b in bad: print('PROBLEM:',b)
    q = int(max(24,h/22)); s = cv2.blur(d,(q,q)); rows = []; src = load(picture); x,y = j['at']; f = 1/(k*j['scale'])
    for i in range(6):
        cy,cx = np.unravel_index(np.argmax(s),s.shape); worst = float(s[cy,cx])
        if worst<5: break
        z = (x+(cx-q)*f,y+(cy-q)*f,x+(cx+q)*f,y+(cy+q)*f); p = beside(j,src,z,420,420); cv2.putText(p,f'{i+1}',(8,34),cv2.FONT_HERSHEY_SIMPLEX,1.1,(255,255,255),5,cv2.LINE_AA); cv2.putText(p,f'{i+1}',(8,34),cv2.FONT_HERSHEY_SIMPLEX,1.1,(0,0,180),2,cv2.LINE_AA); rows.append(cv2.resize(p,(848,420))); print(f'  {i+1}. differs by {worst:.0f} at picture pixels {int((z[0]+z[2])/2)}, {int((z[1]+z[3])/2)}'); s[max(0,cy-q):cy+q,max(0,cx-q):cx+q] = 0
    if rows:
        if len(rows)%2: rows.append(np.zeros_like(rows[0]))
        save(out,np.vstack([np.hstack(rows[i:i+2]) for i in range(0,len(rows),2)]))
    return not bad

def clip(out, paths):
    some = [json.load(open(p)) for p in paths]; k = 700/TALL; box = lambda j: (j['anchor'][0]-.42*TALL,j['anchor'][1]-1.06*TALL,j['anchor'][0]+.42*TALL,j['anchor'][1]+.04*TALL); im = [raster.paint(j,k,box(j)) for j in some]; tiles = []; seen = set.intersection(*[{q[0] for g in j['groups'] for q in g['shapes']} for j in some]); lone = {j['name']:len({q[0] for g in j['groups'] for q in g['shapes']}-seen) for j in some}
    for i,(j,a) in enumerate(zip(some,im)):
        top = j['anchor'][1]; low = j['size'][1]-24*0-top; f = (a!=np.array(BACK,np.uint8)).any(-1).any(1).nonzero()[0]; d = np.zeros(a.shape[:2],np.float32) if i==0 else np.abs(cv2.GaussianBlur(a,(0,0),1.5).astype(np.float32)-cv2.GaussianBlur(im[i-1],(0,0),1.5)).max(-1); t = a.copy(); t[d>40] = (t[d>40]*.4+np.array((60,60,230))*.6).astype(np.uint8); cv2.putText(t,j['name'],(8,24),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),2,cv2.LINE_AA); tiles.append(np.vstack([cv2.copyMakeBorder(a,0,4,0,4,cv2.BORDER_CONSTANT),cv2.copyMakeBorder(t,0,4,0,4,cv2.BORDER_CONSTANT)])); print(f'{j["name"]}: {j["size"][1]/TALL*100:.0f} % of standing height, lowest point {low/TALL*100:+.1f} % below the ground point, {(d>40).mean()/max((a!=np.array(BACK,np.uint8)).any(-1).mean(),1e-6)*100:.0f} % of the figure changes, {lone[j["name"]]} colours that not every drawing has')
    save(out,np.hstack(tiles[:12]))

if __name__=='__main__':
    if len(sys.argv)<4: sys.exit(__doc__)
    if sys.argv[1]=='--clip': clip(sys.argv[2],sys.argv[3:])
    else: sys.exit(0 if one(*sys.argv[1:4]) else 1)
