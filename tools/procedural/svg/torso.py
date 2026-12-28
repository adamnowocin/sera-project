"""The body that stands still under the turning head: the torso of one drawing of head.py, with what her hair hid there drawn by hand.
torso.py OUT BODY.json     OUT/427.json must have its parts"""
import json, os, re, sys
import cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE]; sys.dont_write_bytecode = True
import head, trace
from scipy.interpolate import splev, splprep

FROM,STEP,Z = 427,(6,20),1.25                      # the drawing whose locks hide least of it; from there to where the resting drawing has it
COAT,DIM,GREY,INK,DARK = '#f9f1df','#d0bcab','#c7c6cc','#331f17','#15161b'

def through(pts, n=60):
    pts = np.array(pts,float); k = min(3,len(pts)-1); return np.stack(splev(np.linspace(0,1,n),splprep(pts.T,s=0,k=k)[0]),1)

def stroke(pts, w, ends=(1,1)):
    """A line of even width; an end of 0 runs out to a point."""
    q = through(pts); d = np.gradient(q,axis=0); d = d[:,::-1]*(-1,1)/np.linalg.norm(d,axis=1,keepdims=True); t = np.linspace(0,1,len(q)); r = w/2*np.minimum(1,np.minimum(ends[0]+t*6,ends[1]+(1-t)*6))[:,None]
    return np.vstack([q+d*r,(q-d*r)[::-1]])

def path(q): return 'M'+' '.join(map(str,np.rint(q[0]*8).astype(int)))+'c'+' '.join(','.join(map(str,np.r_[(b-a)/3,(b-a)*2/3,b-a].round().astype(int))) for a,b in zip(np.rint(q*8),np.rint(np.roll(q,-1,0)*8)))+'z'

# All in pixels of the frame. The collar is a ring: its far side is behind her neck, the near side before it.
LEFT = [(409,1112),(420,1107),(437,1099),(456,1086),(476,1071),(500,1049),(525,1028),(544,1011),(555,1003),(558.5,990),(562.5,976),(567,967),(573,962)]          # the edge from the shoulder up to the tip of the collar
RIGHT = [(1062,1112),(1040,1104),(1019,1094),(999,1081),(978,1062),(952,1037),(926,1013),(907,997),(895,990),(891,978),(886,968),(880,962),(874,960)]
FOLDS = [[(573,962),(576,974),(579,985),(584,997),(592,1008),(601,1018)],[(874,960),(875,972),(871,983),(864,993),(854,1003)]]          # from the tip down to where the drawing goes on
BACK = [(GREY,[(568,968),(600,958),(660,953),(725,951),(790,952),(850,955),(880,964),(884,1000),(840,1070),(725,1135),(620,1070),(566,1004)]),(DARK,stroke([(570,966),(600,958),(660,953),(725,951),(790,952),(850,954),(877,962)],5.5))]
BASE = [(COAT,[(417,1114),(554,1000),(560,1114)]),(DIM,[(1040,1114),(890,985),(885,1114)]),(GREY,[(538,1114),(556,990),(566,965),(576,965),(600,1020),(600,1104)]),(GREY,[(850,1000),(872,960),(888,968),(905,1104),(850,1104)])]
MEND = [(COAT,[(486,1068),(510,1046),(532,1027),(553,1009),(551,1030),(541,1068),(520,1092),(500,1088)]),(GREY,[(562,992),(566,972),(570,965),(574.5,964),(576.3,972),(577.5,983),(567,997)]),(DIM,[(900,1010),(908,1005),(945,1042),(960,1060),(930,1074),(910,1072)]),(GREY,[(901,1112),(908,1112),(908,1136),(901.5,1129)]),('#cca877',[(447,1111),(459,1111),(431,1158),(426,1157)]),(COAT,[(457,1112),(463,1112),(447,1141),(433,1160),(428,1157)]),('#42291d',stroke([(463,1101),(458.5,1109),(443,1133),(427.5,1157),(423.5,1163)],4.6)),(DIM,[(519.8,1107),(526,1074),(538,1042),(551,1012),(556,1010),(549,1040),(541,1072),(536,1106)]),
    (INK,stroke([(411,1115),(421,1110),(438,1102),(458,1089),(478,1073),(502,1051),(526,1030),(545,1014),(558,1005)],6.5,(.5,1))),(DARK,stroke([(533.5,1112),(538,1078),(547,1044),(553,1018),(558,995),(563,978),(568,968),(574,964)],5.5)),
    (INK,stroke([(1060,1115),(1039,1107),(1018,1097.5),(997,1084.5),(976,1065.5),(950,1040.5),(924,1016.5),(905,1000.5),(892,993)],6.5,(.5,1))),(INK,stroke([(905.8,1152),(907,1135),(907.8,1118),(908,1098),(907,1072),(902,1042),(896,1008),(891,988),(886,973),(880,965),(874,962)],5.5))]

if __name__=='__main__':
    out,name = sys.argv[1:]; j = json.load(open(f'{out}/{FROM}.json')); own = np.load(f'{out}/{FROM}_own.npz')['own']; top = j['top']; local = lambda q: np.array(q,float)*Z-(STEP[0],STEP[1]+top)
    mask = own==head.TORSO; l,s = cv2.connectedComponentsWithStats(mask.astype(np.uint8),connectivity=4)[1:3]; mask = l==1+int(s[1:,4].argmax()); mask = cv2.erode(mask.astype(np.uint8),np.ones((3,3),np.uint8))>0; mask |= (cv2.dilate(mask.astype(np.uint8),head.disc(8))>0)&(own==0); hand = []
    for x0,x1,y in ((560,616,1012),(836,890,998)): (a,b),(c,_) = local([(x0,y),(x1,y)]).astype(int); mask[:b,a:c] = False          # what stands beside her neck there is the neck's own line
    for edge,fold,x in zip((LEFT,RIGHT),FOLDS,(601,854)):          # what is drawn by hand is cut by smooth lines of its own
        a,b = sorted((x,edge[0][0])); (x0,_),(x1,y1) = local([(a,0),(b,1112)]).astype(int); mask[:y1-6,x0+(6 if x==a else 0):x1-(6 if x==b else 0)] = False; q = np.vstack([through(edge),through(fold),[(x,1114),(edge[0][0],1114)]]); hand.append(path(local(q)))
    keep = trace.pack([((0,0,0),[v+.5 for v in head.shapes(cv2.GaussianBlur(mask.astype(np.float32),(0,0),1.5),2)])],8)[0][1]; pack = lambda v: [[c,path(local(q))] for c,q in v]
    json.dump(dict(of=FROM,step=[STEP[0],STEP[1]+top],cut=keep,hand=''.join(hand),back=pack(BACK),base=pack(BASE),mend=pack(MEND)),open(name,'w')); print(name)
