"""Plan of the drawings Sera walks and turns with: which frames of the films make a drawing, the way she faces and the moment of the step.
Usage: python3 -I gait.py OUT/plan.json   (from the klasa-f directory)
Angles: 0 to the viewer, 90 to the left of the picture, 180 away. Phase: 0 and 0.5 are the two heel strikes."""
import json, sys
import numpy as np
SLOW, OLD = 'films/room_walk', 'films/room_films'
# The slow walk: every third frame is a new drawing. Read from the film: the drawings with a heel strike and the way she faces while she turns.
STRIKES = [0,11,22,32.7,44.5,56,68,80.3,92,104.3,116.3]
HOLD = [(0,19,0),(24,49,45),(54,74,90),(79,96,135),(103,120,180)]
TURNING = {19:6,20:16,21:26,22:35,23:41,49:54,50:66,51:75,52:82,53:87,74:100,75:112,76:122,77:128,78:132,96:140,97:148,98:156,99:162,100:168,101:172,102:176}
# The stepping turn: both boots flat at 0, 45, 90, 135 and 180 degrees. Drawings 10 and 21 repeat the ones before them.
STEPS = {0:0,1:3,2:10,3:18,4:27,5:35,6:41,7:43,8:44,9:45,11:47,12:51,13:58,14:68,15:77,16:82,17:86,18:88,19:90,20:90,22:93,23:99,24:112,25:121,26:128,27:132,28:134,29:135,30:135,31:137,32:142,33:151,34:162,35:171,36:176,37:179,38:180,39:180}
# The drawings of one full double step for each way she walks; the rest is used only while she turns.
LOOP = {0:range(0,20),45:range(24,47),90:range(53,74),135:range(77,96),180:range(101,120)}
# From the first, faster film, [frame, angle, tenth of the double step]: the moments the slow one lacks, and more drawings of her turning.
FILL = {0:[(57,0,9)],90:[(189,90,3)],135:[(246,135,2),(249,135,3)],180:[(336,180,2),(339,180,3)]}
MORE = [(63+3*i,a,p) for i,(a,p) in enumerate([(9,1),(15.8,2),(22.5,3),(29.2,4),(36,5),(42.8,6)])]+[(141+3*i,a,p) for i,(a,p) in enumerate([(49.7,7),(54.3,8),(59,9),(63.6,0),(68.3,1),(72.9,2),(77.6,3),(82.2,4),(86.9,5)])]+[(300+3*i,a,p) for i,(a,p) in enumerate([(143.6,0),(150,1),(156.4,2),(162.9,3),(169.3,4),(175.7,5)])]

phase = lambda k: round(float(np.interp(k,STRIKES,np.arange(len(STRIKES))/2) if k<=STRIKES[-1] else (len(STRIKES)-1)/2+(k-STRIKES[-1])/24)%1,3)
way = lambda k: next((a for a,r in LOOP.items() if k in r),-1)
draw, walk, turn = [], [], []
for k in range(120): walk.append([len(draw),TURNING.get(k) or next(a for i,j,a in HOLD if i<=k<j),phase(k),way(k)]); draw.append(['slow',3*k,3])
for k,a in STEPS.items(): turn.append([len(draw),a]); draw.append(['steps',3*k,3])
for a,q in FILL.items():
    for f,_,p in q: walk.append([len(draw),a,p/10,a]); draw.append(['fast',f,3])
for f,a,p in MORE: walk.append([len(draw),a,p/10,-1]); draw.append(['fast',f,3])
runs = [[0,24],[24,54],[54,79],[79,103],[103,120],[120,139],[139,158],[158,len(draw)]]
json.dump(dict(clips=dict(slow=SLOW+'/walk.mp4',steps=SLOW+'/turn.mp4',fast=OLD+'/walk.mp4'),drawings=draw,still=None,runs=runs,head=dict(walk=walk,turn=turn)),open(sys.argv[1],'w'))
print(len(draw),'drawings, the front one is',turn[0][0])
