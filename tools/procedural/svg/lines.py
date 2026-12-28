"""Standing Sera and her room as curves, from the large drawings (NB3, 8K; hers on a transparent background), for the page's tab "Lines".
Usage: python3 lines.py sera SERA.png WORK_DIR   |   python3 lines.py room ROOM.png WORK_DIR   |   python3 lines.py page SERA.png ROOM.png WORK_DIR lines.js"""
import os, sys, json, base64
import cv2, numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import brows, eyes, furniture, hands, knot, laces, trace as t

WORK = 4992                                     # the width her drawing is read at: at this one the steps along its edges are gone
BOX = 1430,80,2140,7330                         # her place in it
FEET = 1068,7284; METRE = 4496                  # the point between her boots on the floor, and a metre, in her box
ROOM = 8160                                     # the width the room is read at
PICTURE = 3840                                  # the width of the room's picture on the page
EARS = ((640,755,664,800),(1452,755,1486,800))  # an ear is one round line, and the outline of her hair ends at it
LOOSE = (EARS[0],(-.2,-1),((666,770.5),(661,771.5),(655.5,776.5),(651,784),(647.5,794),(646.3,799))),(EARS[1],(.6,-1),((1448,764),(1453,764.3),(1460,767.5),(1466.5,774.5),(1471.5,783),(1475,793),(1475.7,799)))
TONES = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'sera_tones.json')))  # her palette (trace.palette), kept: found anew after a repair it would move lines all over her
AT = .42,2.15                                  # where she stands: metres to the right of the middle, and from the back wall
crop = lambda v: [int(n) for n in os.environ['BOX'].split(',')] if 'BOX' in os.environ else v

def keep(out, name, shapes, w, h, unit, **more):
    p = t.pack(shapes,unit); json.dump(dict(size=[w,h],unit=unit,shapes=p,**more),open(os.path.join(out,name+'.json'),'w'),separators=(',',':')); return p

CHEEK = 900,930                                 # a place in her box where only skin is

def skin(shapes, a):
    """The colour of the traced skin, for the lids when they shut."""
    q = np.array(CHEEK,float); near = lambda c: c if len(c)==3 else c[4]+(np.array(c[5])-c[4])*np.clip(((q-c[:2])@(np.array(c[2:4])-c[:2]))/((np.array(c[2:4])-c[:2])**2).sum(),0,1)
    c = min((np.array(near(rgb),float) for rgb,_ in shapes),key=lambda c: np.abs(c-a[CHEEK[1],CHEEK[0],:3]).sum()); return '#%02x%02x%02x'%tuple(int(round(v)) for v in c[::-1])

def sera(path, out):
    """Her drawing as a cel: colours, then shadows and lights, then the lines, and what is drawn by hand on top."""
    full = cv2.imread(path,-1); pair = eyes.eyes(full); k = WORK/full.shape[1]; a = cv2.resize(eyes.bare(full,pair),(WORK,WORK*3//2),interpolation=cv2.INTER_AREA); x,y,w,h = BOX; a = a[y:y+h,x:x+w]; extra = brows.shapes(a)+knot.shapes(a)+laces.shapes(); a = laces.bare(brows.bare(hands.bare(a)))
    alpha = cv2.GaussianBlur(a[...,3].astype(np.float32)/255,(0,0),1.5); base,shade,line = t.cel(t.nearest(a[...,:3],a[...,3]<248),alpha<.5,hands.ROUND+EARS,LOOSE,TONES); shade = shade+hands.shadows(a); extra = hands.shapes(a)+extra; s = base+shade+line+extra
    name = lambda p: dict({q:p[q] for q in ('d','e','shut') if q in p},name=p['name'],fill='#%02x%02x%02x'%tuple(int(round(v)) for v in p['rgb'][::-1])); looks = [dict(edge=e['edge'],outer=e['outer'],bottom=e['bottom'],at=[e['at'][0]*k-x,e['at'][1]*k-y],k=k/eyes.SIXTH,**{w_:[name(p) for p in e[w_]] for w_ in ('below','iris','above')}) for e in pair]
    p = keep(out,'sera',s,w,h,8,eyes=looks,skin=skin(base,a),hands=len(extra),layers=[len(base),len(shade),len(line)]); t.write(p,w,h,os.path.join(out,'sera.svg'),8,eyes.svg(pair,k,x,y)); cv2.imwrite(os.path.join(out,'sera.png'),cv2.resize(full,(WORK,WORK*3//2),interpolation=cv2.INTER_AREA)[y:y+h,x:x+w])

def room(path, out):
    a = cv2.imread(path); k = a.shape[1]/ROOM; x,y,w,h = crop((0,0,ROOM,ROOM*9//16)); a = a[round(y*k):round((y+h)*k),round(x*k):round((x+w)*k)].copy()
    new,known,below,extra,solid,front = furniture.draw(a,k) if 'BOX' not in os.environ else (a,{},[],[],None,None); s,line = t.scene(new,k,**known); near = []
    if solid: s = furniture.seen(s,solid); line,near = furniture.split(line,front)
    p = keep(out,'room',s+line+below+near+extra,w,h,4,layers=[len(s),len(line)],hands=len(below)+len(extra)); t.write(p,w,h,os.path.join(out,'room.svg'),4)

def page(sera_png, room_png, work, js):
    """Both drawings, with pictures of them as large as the page's other pictures to compare with."""
    code = lambda im,q: base64.b64encode(cv2.imencode('.webp',im,[cv2.IMWRITE_WEBP_QUALITY,q])[1]).decode(); d = {n:json.load(open(os.path.join(work,n+'.json'))) for n in ('sera','room')}; big = cv2.imread(room_png); d['room']['picture'] = code(cv2.resize(big,(PICTURE,PICTURE*9//16),interpolation=cv2.INTER_AREA),88)
    a = cv2.imread(sera_png,-1).astype(np.float32); a = cv2.resize(a,(WORK,WORK*3//2),interpolation=cv2.INTER_AREA)[BOX[1]:BOX[1]+BOX[3],BOX[0]:BOX[0]+BOX[2]]; a = hands.draw(a,d['sera']['shapes'][-d['sera'].pop('hands'):],8); k = 1600/(6.4-AT[1])*PICTURE/1920/METRE; a[...,:3] *= a[...,3:]/255; a = cv2.resize(a,(round(BOX[2]*k),round(BOX[3]*k)),interpolation=cv2.INTER_AREA); a[...,:3] /= np.maximum(a[...,3:],1)/255; d['sera']['picture'] = code(a.round().clip(0,255).astype(np.uint8),92)
    d['sera'].update(feet=FEET,metre=METRE,at=AT); open(js,'w').write('window.LINES='+json.dumps(d,separators=(',',':'))+';\n'); print({n:len(json.dumps(d[n]['shapes'])) for n in d},os.path.getsize(js))

if __name__=='__main__': dict(sera=sera,room=room,page=page)[sys.argv[1]](*sys.argv[2:])
