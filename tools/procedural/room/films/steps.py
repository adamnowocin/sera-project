"""Plan of the drawings Sera walks and turns with: the films of the walk round a square and round a square standing on its corner, and from an older film the turn in small steps.
Usage: python3 steps.py ROUND.json SLANT.json OUT/plan.json   (from the klasa-f directory; both come from round.py)
In all of them a double step is ten drawings, so a drawing is a tenth of it. Angles: 0 to the viewer, 90 to the left of the picture, 180 away. Phase: 0 her left heel strikes, 5 her right one."""
import json, sys
FAST, STEPS = 'films/room_films/walk.mp4','films/room_walk/turn.mp4'
# Two drawings straight to the viewer from the faster film in place: [first frame, way, first tenth, drawings].
HELD = [(33,0,1,2)]
# The turn in small steps: both boots flat at 0, 45, 90, 135 and 180 degrees.
RING = {0:0,1:3,2:10,3:18,4:27,5:35,6:41,7:43,8:44,9:45,11:47,12:51,13:58,14:68,15:77,16:82,17:86,18:88,19:90,20:90,22:93,23:99,24:112,25:121,26:128,27:132,28:134,29:135,30:135,31:137,32:142,33:151,34:162,35:171,36:176,37:179,38:180,39:180}

R = dict(round=json.load(open(sys.argv[1])),slant=json.load(open(sys.argv[2]))); draw,walk,turn = [],[],[]
def add(clip,frame,x,y,metre,a,p,way,go=0): walk.append([len(draw),round(a,1),round(p*10)%10,way,round(go,3)]); draw.append(dict(clip=clip,frame=frame,x=x,y=y,metre=metre))
for clip,r in R.items():
    for i,d in enumerate(r['drawings']): add(clip,d['frame'],d['x'],d['y'],d['metre'],d['a'],d['p'],(180 if abs(d['a'])==180 else int(d['a'])) if d['a']%90==(0 if clip=='round' else 45) and i>7 else None,d['go'])
for f,a,p,n in HELD:
    for i in range(n): add('fast',f+3*i,627,1608,953,a,(p+i)/10,a)
for k,a in RING.items(): turn.append([len(draw),a]); draw.append(dict(clip='steps',frame=3*k,x=627,y=1632,metre=953))
# The gaps by her arms that walk.py has to open (see gaps there), with what is her own in them, and four pale scraps.
OPEN = [(0,5),(19,30),(48,59),(77,84),(101,112),(120,122),(242,254),(266,279)]
OWN = {19:[[115,-600,75,1]],58:[[-111,-582,24,1]],101:[[92,-699,8,1]],269:[[30,-790,45]],**{n:[[-70,-700,130]] for n in (252,253,254)}}
# Lines of white between two outlines, too narrow for walk.py to tell from her buttons and flaps: from, radius, to.
WHITE = {0:[[118.7,-520,2.5,120.5,-508],[120.5,-508,2.5,123.3,-496]],2:[[113.4,-546,1.5,114.6,-540],[116.5,-537,3,117,-520],[117,-520,2.5,119,-509]],3:[[-124.5,-538,3,-129,-520]],4:[[104.2,-642,2,106.7,-629]],20:[[86,-668,2.5,101,-614]],22:[[-77.5,-681,2.5,-81,-668]],30:[[111.4,-558,2.5,113,-545],[113,-545,2.5,115,-532]],51:[[-103.5,-641,2.6,-108,-619]],53:[[-108.5,-607,2.5,-111,-594]],54:[[-90,-675,2.5,-96,-654]],
    55:[[85,-744,3,85.6,-728],[85.6,-728,3,90,-702]],57:[[88,-724,2.2,89.5,-715],[91.5,-701,2.2,93.5,-692]],58:[[-75.5,-723,3,-76.5,-711],[-76.5,-711,3,-80,-697],[-80,-697,3,-84,-683]],78:[[115.4,-609.5,2.5,117.3,-602]],81:[[-79.7,-741,3,-79,-730],[-79,-730,3.5,-81,-721],[-81,-721,3,-81.5,-709]],
    105:[[130.7,-544,2.5,132,-524]],106:[[-107,-630,2.5,-108,-619]],108:[[103.6,-603,2.5,107,-582]],110:[[82,-739,2.5,84,-722],[84,-722,2.5,85.5,-706],[120,-567,3,121.5,-555],[121.5,-555,3,124,-535]],122:[[80,-732,3,83,-715],[83,-715,4.5,86,-696]],243:[[87.5,-677,2,89,-667]],245:[[-135,-506,3]],246:[[94,-655,2.5,98,-641],[101.5,-609.5,1.8,103.8,-613]],254:[[79.7,-728,2.5,80.5,-721]],
    276:[[125.3,-540,2,125.6,-534]],275:[[135.3,-528,2,136,-520],[136,-520,2.5,133.2,-511]],277:[[142,-522,2.8,143.5,-506],[125,-511,2,128,-499]]}
for u,v in OPEN:
    for n in range(u,v+1): draw[n]['open'] = OWN.get(n,[])+[[x,y,q,-1,*to] for x,y,q,*to in WHITE.get(n,[])]
for n,q in {50:[126,-548,134,-528,100,1],107:[-117,-613,-103,-586,400,1],108:[-117,-605,-103,-572,300,1],242:[-128,-535,-116,-508,80,1]}.items(): draw[n]['scraps'] = [q]
json.dump(dict(clips=dict(round=R['round']['film'],slant=R['slant']['film'],fast=FAST,steps=STEPS),drawings=draw,head=dict(walk=walk,turn=turn)),open(sys.argv[3],'w')); print(len(draw),'drawings, the front one is',turn[0][0])
