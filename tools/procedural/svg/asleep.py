"""Sera's hands while she sleeps, built from plain curves over the close-ups drawn for them (NB3, 4K): the one on her jacket and the one over her eyes. Each is drawn once and laid into every drawing in which she holds it so, moved and turned with her arm.
asleep.py OUT     OUT/even/lie_*.json (steady.py) -> OUT/held/lie_*.json with these hands"""
import json, os, sys
import cv2, numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points, unary_union

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE); sys.dont_write_bytecode = True
import fit, keys, steady, trace

SKIN,SHADE,SOFT,FADE = '#ffe1c7','#dda290','#eeb8a2','#d0bcab'; RIM,FINE = keys.INK['skin'],keys.INK['fine']
# Points in pixels of drawing 94, from the corner at. edge: her outline, from one side of the cuff to the other; cuff: along it; lines: width, how much of each end tapers, points. fields: colour and outline, over the plain skin. old: where the hand was that it takes the place of.
LAP = dict(at=(2330,1160), width=8.4, dim=((264,480),(290,502),(300,478)), edge=((147,384),(175,351),(205,318),(235,283),(262,257),(300,227),(336,199),(360,177),(378,166),(400,160.5),(425,155.5),(455,147),(485,138),(503,135.5),(518,139.5),(536,151),(557,165.5),(570,167),(582,172),(600,182.5),(620,194),(636,204),(650,218),(661,229.5),(674,236),(685,245),(688.5,251),(686.5,258),(681,263.5),(692,269.5),(701,276),(703,282.5),(700.5,289),(694.5,295.5),(687,298.5),(690,304),(690.5,310.5),(687.5,317.5),(682,323),(673,328),(660,331),(646,331.5),(630,330),(610,330),(594,331),(576,337),(555,345),(540,351.5),(525,359),(512,369),(495,383),(470,401),(445,418.5),(415,437.5),(385,455),(355,469),(330,477),(312,483.5),(302,490),(290,502)),
    sharp=((557,165.5),(661,229.5),(681,263.5),(687,298.5)), cuff=((290,502),(270,473),(240,442),(200,412),(165,392),(147,384)),
    lines=((4.4,(.22,0),((427,183.5),(445,186),(462,185),(490,179),(520,173),(545,168.5),(557,165.5))), (4.6,(.12,0),((472,230.5),(484,233),(496,232),(520,226),(550,218.5),(572,213.7),(585,212.7),(598,216.5),(620,228.5),(648,241.5),(662,251),(672,259),(681,263.5))),
        (4.4,(0,0),((519,289.5),(535,282),(555,275.5),(575,269),(586,267.5),(598,271),(616,277.5),(634,282.5),(648,289),(662,294),(675,297),(687,298.5))), (4.4,(.15,.3),((503,292),(513,293),(527,290.5),(550,285),(573,279.2),(588,277.7),(604,280),(624,284),(642,287.5),(655,292))), (2.6,(.5,.5),((383,223),(394,210.5),(406,202.5),(423,197.5))),
        (2.,(.1,.5),((659.5,229),(660.3,234),(661.5,241))),(2.,(.5,.1),((663,243),(672,250),(685,255))),(2.,(.4,.4),((674,264.5),(675.6,270),(675.5,276))),(2.,(.5,.1),((678,281.5),(688,286.5),(700,288.5))),(2.,(.2,.5),((660,299),(659.6,305),(661.5,312.5))),(2.,(.5,.1),((663,315),(673,317.7),(686,317.5)))),
    fields=((SOFT,((517,138),(523,150),(522.5,163),(511,175),(540,169.5),(557,165.5),(536,151))),(SOFT,((577,170),(585,186),(588,201),(585,208),(572,213.7),(585,212.7),(598,216.5),(620,228.5),(648,241.5),(662,251),(681,263.5),(688.5,251),(685,245),(661,229.5),(650,218),(636,204),(600,182.5))),(SOFT,((471,231),(471,225.5),(480,223),(510,221.5),(540,217),(570,214),(550,218.5),(520,226),(496,232))),
        (SOFT,((590,214),(597,232),(598,245),(594,254),(575,261),(550,267),(525,275),(505,284),(500,289),(504,293),(519,289.5),(555,275.5),(586,267.5),(616,277.5),(648,289),(687,298.5),(700.5,289),(703,282.5),(692,269.5),(662,251),(620,228.5))),(SHADE,((589,278),(596,292),(597,305),(592,314),(578,322),(560,329.5),(530,337),(508,344),(490,355),(470,371),(440,392),(400,416),(360,434),(320,447),(290,458),(275,470),(264,482),(290,502),(312,483.5),(385,455),(470,401),(525,359),(594,331),(646,331.5),(682,323),(690.5,310.5),(687,298.5),(655,292),(624,284))),
        (FADE,((542,284.5),(560,276.5),(586,269),(610,276.5),(630,282),(642,287),(604,280),(588,277.7),(565,281)))),
    old=((132,372),(262,244),(380,140),(500,118),(610,150),(722,262),(722,340),(560,372),(420,460),(302,515)))
BROW = dict(at=(520,500), width=7.4, dim=((474,60),(590,213)), edge=((474,60),(462,71),(446,83.5),(430,94),(413,104.5),(395,112),(370,120),(345,129),(322,139.5),(297,152),(270,167.5),(240,187.5),(210,209.5),(180,233.5),(160,247.5),(144,257),(127,268),(113,280.5),(106,292),(104.5,304),(107,317.5),(113,330),(121,338.5),(129,342),(117,349),(107,358),(100,369),(98,382),(99.5,395),(105,406.5),(113,415.5),(120,420),(113,428),(109,438),(108,450),(111,462.5),(117.5,473.5),(127,482),(136,487),(145,490.5),(138,499),(134.5,511),(135,524),(139,535),(147,544),(158,550),(170,553),(183,552.5),(197,549.8),(211,547),(213,554),(219,557.8),(228,555),(242,548.7),(255,542.5),(270,537.5),(290,533.7),(306,531.3),(320,528),(334,520.5),(350,510),(372,495),(395,480),(414,467),(430,454),(445,438),(458,419),(470,396),(480,373),(490,349),(500,324.5),(509,302),(518,285),(529,271),(545,255),(560,240.5),(575,227),(590,213)),
    sharp=((129,342),(120,420),(145,490.5),(211,547)), cuff=((590,213),(588,205),(577,176),(562,148),(545,121),(525,97),(508,80),(490,69),(474,60)),
    lines=((4.2,(.25,0),((136,285.5),(150,282.5),(165,280.5),(181,279.3),(198,279),(212,280.3),(224,284),(232,290),(236.5,298),(237,305),(233.5,312.5))), (4.2,(0,0),((129,342),(145,336),(165,329),(185,322.8),(205,318),(220,314.8),(233.5,312.5),(244,313.2),(252.5,317.5),(258,325),(259.7,333.5),(257,341.5),(250,349),(240,355.3),(225,362),(205,371),(185,380.5),(165,391),(145,402.3),(120,420))),
        (4.2,(0,0),((240,355.3),(248,356.2),(256,360.5),(261.5,368),(263.3,377),(260.5,387.5),(252,398.5),(240,409.3),(225,420),(210,430),(195,441),(180,453.5),(165,468),(153,481.5),(145,490.5))), (4.2,(0,.35),((195,441),(207,435.3),(217,434.2),(227,436.5),(235.5,443),(240,452),(240,462),(235.5,474),(227,487.5),(216,501),(204,513),(194,524.5),(184.5,535.5))),
        (4.,(.12,0),((353,411),(343,421.5),(330,435),(315,451),(306,461),(299,467),(289,470),(275,473.8),(262,479),(250,486),(238,496),(228,507.5),(219,522),(213,536),(211,547))), (1.8,(.1,.6),((218.5,555.5),(226,548.5),(236,541),(246,536.7),(257,535))), (3.2,(.35,.3),((398,241),(388,250),(376,262.5),(364,278),(354,294.5),(347.5,312),(344,332),(342.3,352),(341.5,372),(341.2,392),(341.7,420))), (2.,(.4,.5),((267.5,341),(274,353),(280,366.5),(287,382),(294.5,395.5),(304,411))), (2.4,(.6,0),((167,257.5),(172,264.5),(175.3,272),(177,279.5))),
        (1.7,(.1,.1),((226,285.5),(210,287),(198,290),(191.5,295.5),(189.7,304),(192,311.5),(198,316.2),(208,315.8),(221,313.5))),(1.7,(.1,.1),((246,316),(230,320.5),(217,326),(209.3,332),(207.3,339.5),(210,347.5),(216,353),(223,354),(235,350.5),(246,345),(255.5,338.5))),(1.7,(.1,.1),((250,357.8),(237,363),(225,370.5),(215.5,378.5),(211.3,386),(211.7,393.5),(216,400),(223,402.8),(234,399),(247,391.5),(259,382.5))),(1.7,(.1,.1),((222,437),(212,442.5),(203,450.5),(194.5,460.5),(190.7,468),(190.8,475.5),(195,482.3),(202,486),(208.5,484.7),(218,477),(228,466),(235,456.5),(238,449)))),
    fields=((SHADE,((408,232),(390,237),(360,241),(330,246),(300,252),(281,259),(272.5,269),(273,282),(276,300),(279,322),(284,338),(291,356),(281,336),(270,316),(257,300.5),(240,287),(225,279.5),(210,276.5),(212,280.3),(232,290),(237,305),(233.5,312.5),(252.5,317.5),(259.7,333.5),(250,349),(240,355.3),(256,360.5),(263.3,377),(252,398.5),(225,420),(195,441),(217,434.2),(235.5,443),(233,462),(222,479),(210,494),(196,507),(185,524),(179.5,534),(181,546),(197,549.8),(211,547),(219,522),(238,496),(262,479),(299,467),(315,451),(343,421.5),(353,411),(350,387),(346,362),(346.5,340),(351,318),(358,298),(370,278),(385,259))),
        (SHADE,((121,335),(129,336),(141,331.5),(160,322.5),(180,314.5),(200,309.8),(220,306.3),(234.5,302),(237,305),(233.5,312.5),(205,318),(165,329),(129,342))),(SHADE,((104,403),(112,407.5),(122,410),(132,405),(150,393),(170,380.5),(190,371),(210,362),(230,352.5),(245,343.5),(257,335),(257,341.5),(240,355.3),(205,371),(165,391),(120,420),(113,415.5))),(SHADE,((116,468),(125,473.5),(137,477),(147,472.5),(160,459),(175,445),(192,430.5),(210,416.5),(230,404.5),(245,394),(260,379),(260.5,387.5),(240,409.3),(195,441),(165,468),(145,490.5),(127,482))),
        (SHADE,((139,534),(147,541),(160,546),(172,547),(182,543.5),(200,548),(183,552.5),(158,550),(147,544))),(SHADE,((218.5,555.5),(230,543.5),(245,535),(262,530),(285,527.3),(305,525),(316,520.5),(335,505.5),(360,485),(390,464),(415,446.5),(430,433),(442,415),(455,385),(465,358),(474,330),(482,300),(490,275),(500,257),(515,238.5),(528,222),(532,205),(529,188),(520,165),(508,142),(495,120),(480,99.5),(469,85),(462,80.5),(446,83.5),(462,71),(474,60),(508,80),(545,121),(577,176),(590,213),(545,255),(509,302),(480,373),(445,438),(395,480),(334,520.5),(290,533.7),(242,548.7)))),
    old=((478,40),(440,68),(395,95),(300,132),(180,212),(110,262),(82,310),(80,390),(95,450),(110,500),(118,545),(160,575),(240,572),(330,545),(440,465),(520,300),(605,215)))
# Where each hand is looked for in a drawing: moved in pixels of the film, turned in degrees.
HANDS = {'lap':(LAP,{85:(0,0,-20),86:(0,0,-12),87:(0,0,-5),90:(0,0,0),94:(0,0,0)}),'brow':(BROW,{87:(15,-22,12),90:(0,0,0),94:(0,0,0)})}
# What else is put right there, in pixels of the film. fill: tone and outline of a patch under everything; drop: inks whose strokes within a box go; clear: a thing whose tones go within so many pixels of a line, and the tone put there instead; paint: colour, outline and corners of what goes over the shades; dots: colour, middle and radii; lines: ink, width, how the ends taper, points.
DART = ((695,475),(705.7,482.1),(718.6,492.1),(728,496.5),(737.5,500.4)),((700,504.6),(711.4,497.9),(718.6,492.4))
FLAP = ((808.5,514.6),(812.4,515.4),(819,518.8),(823.3,522.4),(823.8,526),(820,535.5),(810,557),(804,567.8),(801.6,569.8),(798.5,569.3),(790,566),(786.6,562.4),(786.6,558.5),(791,546),(799,527),(805,516.6))      # the pocket: its outline, and the inner edge of its trim
EDGE = ((810,517.8),(815.4,520.6),(818.2,523.6),(817.8,527.6),(814,537),(806,553.6),(801.6,562.6),(799.4,564.8),(796.6,564.6),(791,562.6),(787,559.6))
HEM = ((834.6,464.4),(841,468.6),(849,474.2),(860,482.4),(872,492.2),(880.6,499.8),(885.2,505.6),(886.6,511),(886,519),(883,528),(876.4,546),(868.6,562),(861.4,576),(856,588),(853,598),(852.2,606.6))
MEND = {94:dict(paint=(('#f9f1df',(*HEM[1:12],(858.4,583.2),(855,583.2),(858,572),(864,560),(871,546),(878,530),(880.5,519),(880,510),(876,501),(868,493.6),(856,484.4),(846,477.4),(837,471)),(HEM[1],HEM[11],(858.4,583.2),(855,583.2),(837,471))),('#d0bcab',((858.6,582.6),(856,588),(853,598),(850.4,597),(849.6,582),(854,582.8)),((858.6,582.6),(853,598),(850.4,597),(849.6,582))),('#ceaa7b',(*HEM[1:9],(890,509),(888,502),(881,493),(868,482),(853,471.5)),(HEM[1],HEM[8],(890,509),(853,471.5))),('#ceaa7b',(*HEM[7:12],(859.4,580),(864.3,582.4),(872,566),(881,546),(887,530),(890.6,516)),(HEM[7],HEM[11],(859.4,580),(864.3,582.4),(890.6,516))),('#ceaa7b',((570.5,457),(580,458.7),(588,460.2),(591,464),(580,461.3),(570.5,459.6)),((570.5,457),(591,464),(570.5,459.6))),
        ('#ceaa7b',((833.4,462.8),(838.6,463.4),(850,469.4),(852,476),(841,468.6)),((833.4,462.8),(850,469.4),(852,476))),('#a5825c',((859.4,580),(864.3,582.4),(861,593),(859,607),(852.4,607),(853,598),(856,588)),((859.4,580),(864.3,582.4),(859,607),(852.4,607))),('#f9f1df',FLAP,()),('#d0bcab',((807,515),(808.6,517.6),(803.4,527),(800.8,540),(801,551),(804,557.6),(799.4,564.8),(791,562.6),(786.6,559.6),(791,546),(799,527)),((799.4,564.8),(786.6,559.6))),('#ceaa7b',(*FLAP[:13],*EDGE[::-1]),(FLAP[0],FLAP[12],EDGE[0],EDGE[-1])),('#a5825c',((805.4,554.8),(810.6,556),(804,567.8),(801.6,569.8),(798.5,569.3),(790,566),(786.6,562.4),(787,559.6),(791,562.6),(796.6,564.6),(799.4,564.8),(801.6,562.6)),((805.4,554.8),(810.6,556)))),
        drop=(('gold',(783,511,827,573)),('coat',(783,511,827,573)),('gold',(858,524,887,580)),('gold',(850,592,855,609)),('coat',(850,592,855,609)),('coat',(618,372,629,404)),('coat',(622,394,632,407.5)),('line',(855,464,891,484)),('gold',(852,468,861,475))),clear=(('gold',3.,((621,394.6),(624.4,393.4)),'#d0bcab'),('skirt',4.5,((863,474),(872,473)),'#222838'),('coat',1.3,((714.3,423.4),(726.6,431.6)),'#c7c6cc'),('shirt',3.,((705.5,409.5),(710,416),(712.4,422),(712.6,427),(712,431)),'#c7c6cc'),('shirt',3.,((700.5,412.9),(704.2,418.3),(706.3,423.5),(706.5,427),(706,430.5)),'#f8f8f4'),('gold',3.,HEM[2:-3],'#ceaa7b'),('gold',2.8,((871,466.4),(878,464.6)),'#bb9a70'),('gold',3.,((697,533),(701,536)),'#d0bcab'),('shirt',3.,((538.6,299),(541.6,307)),'#eeb8a2')),
        lines=(('gold',1.2,(0,0),EDGE),('gold',1.5,(0,0),(*FLAP,FLAP[0])),('gold',1.2,(0,0),HEM),('line',1.2,(.1,0),((621.2,373.6),(622.4,380),(624.2,387.6),(626,395),(627.8,403))),('gold',1.3,(0,0),((597.6,273),(603.4,276.2),(608,279.7),(612,283.6),(615.6,287.8),(618.3,292.2),(620.6,297),(622.4,302),(623.9,308),(624.9,316))),('coat',1.7,(.1,.1),((686,254),(687.7,264),(688.9,276),(690.7,288),(692.4,300))),('gold',2.,(0,0),((852.5,469),(857.2,472.2),(863.9,477.2),(871.7,482.8),(874.5,485))),('gold',1.8,(0,.1),((857.5,472.4),(864,471),(871.7,469),(881.7,466.7),(891,465.2),(898,463))),('line',1.5,(.3,0),((880,468),(886,468),(893,468.8))))),
    87:dict(fill=(('#f9f1df',((596.5,277),(609,273),(619,275),(619,281),(605,286),(597.5,283))),),drop=(('coat',(594,270,622,287)),('gold',(594,270,622,287))),clear=(('gold',2.,((722,498),(727,500)),'#d0bcab'),('gold',6.,((599,282),(609,276),(614,273)),'#f9f1df')),lines=(('coat',1.,(.05,.12),((720.5,497.2),(728,499.8),(737.5,503))),)),
    90:dict(lines=tuple(('coat',1.,(.25,.12),[(x+.7,y+5.6) for x,y in p]) for p in DART)),
    85:dict(lines=tuple(('coat',1.,(.25,.12),[(x,y+1) for x,y in p]) for p in DART),fill=(('#f9f1df',((850,444),(861.5,444.8),(868,445.3),(868,460),(850,460))),('#d0bcab',((822,467),(833,467),(833,481),(822,481)))),drop=(('gold',(824,469,839,482)),('coat',(700,478,722,498))),dots=(('#bb9a70',(832.6,475.6),(4.3,4.4)),)),
    86:dict(fill=(('#c7c6cc',((611,403),(637,403),(629,434.5),(615,434.5))),('#f9f1df',((622,434.5),(634,434.5),(642,449),(630,449))),('#222838',((846,467),(872,466),(925,464),(930,492),(876,492))),),drop=(('line',(850,462,924,490)),('coat',(862,462,898,488)),('gold',(845,468,861,476)),('coat',(625,259,652,271)),('gold',(625,259,652,271))),
        lines=(('gold',2.,(0,0),((847.5,470),(852.5,472.8),(857.5,475.7),(864,479.4),(869,482),(873.5,484.4),(878,488.4),(882,493))),('gold',1.8,(0,.1),((855.5,474),(866,472),(874,470),(884,467.4),(896,464.4))),('line',1.2,(.2,.2),((879,480),(890,480.6),(905,482.6),(922,487)))))}

# The two buttons of each cuff, on her jacket and over her eyes: middles in pixels of the film.
CUFF = {85:((792.7,515.2),(782.8,525.5)),86:((795,512.5),(785.7,523.3)),87:((796.2,509.5),(787,520.5)),90:((797.5,510.2),(789.5,520.8)),94:((796.7,507),(788.7,517.8))}
OVER = {86:((632.6,265.2),(645.3,265.2)),87:((602.8,279.4),(613.3,273.6)),90:((588.5,284.2),(578.7,291.8)),94:((588.8,283.8),(578.7,292))}

def through(p, closed=False, sharp=()):
    """A soft curve through points, as cubics; at the points in sharp it has a corner."""
    p = np.array(p,float); n = len(p); hard = [i for i in range(n) if any(np.hypot(*(p[i]-s))<.01 for s in sharp)]; q = lambda i: p[i%n] if closed or 0<=i<n else 2*p[0]-p[1] if i<0 else 2*p[-1]-p[-2]
    t = lambda i,side: (q(i+1)-q(i) if side>0 else q(i)-q(i-1))*.8 if i%n in hard else (q(i+1)-q(i-1))/2
    return np.array([[q(i),q(i)+t(i,1)/3,q(i+1)-t(i+1,-1)/3,q(i+1)] for i in range(n if closed else n-1)])

def area(p, sharp=()): return Polygon(fit.points(through(p,True,sharp),8)).buffer(0)

def stroke(p, width, ends, sharp=()):
    c = fit.points(through(p,sharp=sharp),8); c = c[np.r_[True,np.hypot(*np.diff(c,axis=0).T)>1e-6]]; d = np.r_[0,np.cumsum(np.hypot(*np.diff(c,axis=0).T))]; s = np.arange(0,d[-1],1.); c = np.stack([np.interp(s,d,c[:,i]) for i in (0,1)],1); u = s/d[-1]; w = np.full(len(s),width/2)
    for f,v in zip(ends,(u,1-u)): w *= np.clip(v/f,0,1)**.7*.92+.08 if f else 1
    t = np.gradient(c,axis=0); m = np.stack([-t[:,1],t[:,0]],1)/np.maximum(np.hypot(*t.T),1e-6)[:,None]*w[:,None]; body = Polygon(np.vstack([c-m,(c+m)[::-1]])).buffer(0)
    return unary_union([body]+[LineString([q,q+.01]).buffer(r) for q,r in ((c[0],w[0]),(c[-1],w[-1]))])

def made(h, on=30.):
    """A hand as areas: its body as far as the cuff, the wrist going on under it, the fields, the outline and the lines."""
    e = np.array(h['edge'],float); far = [a+(a-b)/np.hypot(*(a-b))*on for a,b in ((e[0],e[2]),(e[-1],e[-3]))]; body = area((*h['edge'],*h['cuff'][1:-1]),(*h['sharp'],h['edge'][0],h['edge'][-1])); wrist = Polygon([e[0],far[0],far[1],e[-1],*h['cuff'][1:-1]]).buffer(1); away = (far[0]-e[0]+far[1]-e[-1])/2; dim = Polygon([h['dim'][0],h['dim'][0]+away,far[1],*h['dim'][1:]]).union(wrist if h['dim'][0]==h['edge'][0] else Polygon()).buffer(1)
    cuts = [i for i,p in enumerate(h['edge']) if p in h['sharp']]; parts = [h['edge'][a:b+1] for a,b in zip([0]+cuts,cuts+[len(e)-1])]; rim = unary_union([stroke(p,h['width'],(0,0)) for p in (*parts,(far[0],(far[0]+e[0])/2,e[0]),(e[-1],(far[1]+e[-1])/2,far[1]))])
    return dict(body=body,wrist=wrist,dim=dim,rim=rim,fields=[(c,area(p).intersection(body)) for c,p in h['fields']],lines=[(w,stroke(p,w,t)) for w,t,p in h['lines']],old=Polygon(h['old']))

HOME = (411.3752,227.2490),.15064091             # where drawing 94 lies in the film and how large
SKINS,SHIRTS = [set(keys.STUFF[k]) for k in ('skin','shirt')]
def areas(j): return [trace.ink.solid(steady.cubics_(q[1])).buffer(0) for q in j['shapes']]
def cells(g): return [q for q in getattr(g,'geoms',[g]) if q.geom_type=='Polygon' and not q.is_empty]
def share(a, b): return a.intersection(b).area/max(a.area,1e-9)

def hold(old, new, start):
    """The move, turn and size that lay the new hand on the old one: x, y, degrees about the hand's middle, how much larger."""
    from scipy.optimize import minimize
    c = new.centroid; at = lambda v: affinity.translate(affinity.scale(affinity.rotate(new,v[2],origin=c),v[3],v[3],origin=c),v[0],v[1]); return minimize(lambda v: at(v).symmetric_difference(old).area/old.area+max(0,abs(v[3]-1.02)-.02)*9,(*start,1.),method='Nelder-Mead',options=dict(initial_simplex=np.array([*start,1.])+[[0,0,0,0],[4,0,0,0],[0,4,0,0],[0,0,8,0],[0,0,0,.03]],xatol=.005,fatol=1e-5)).x

def found(j, h, start, v=None):
    """In the film: the shapes of her old hand and what they cover, the new hand laid there, and the shapes of the whole drawing."""
    s,o = steady.frame(j); s,o = s/steady.R,o/steady.R; g = [affinity.affine_transform(q,[s,0,0,s,*o]) for q in areas(j)]; m = made(h); (X,Y),k = HOME; H = lambda q: affinity.affine_transform(q,[k,0,0,k,X+k*h['at'][0],Y+k*h['at'][1]]); n = np.cumsum(j['layers']); body = H(m['body']); c = body.centroid
    turn = lambda q,v: affinity.translate(affinity.scale(affinity.rotate(q,v[2],origin=c),v[3],v[3],origin=c),v[0],v[1]); zone = turn(H(m['old']),(*start,1)).buffer(1.5); own = [i for i in range(n[1]) if j['shapes'][i][0] in SKINS and share(g[i],zone)>.86]; old = max(cells(unary_union([g[i] for i in own]).buffer(1).buffer(-1)),key=lambda q: q.area); v = hold(old,body,start) if v is None else v
    return g,own,old,{a:turn(H(b),v) if hasattr(b,'area') else [(x,turn(H(q),v)) for x,q in b] for a,b in m.items()},v

def ground(j, g, own, gone, seen=8, gaps=False):
    """What lies round a place that is taken away, carried on into it: (index of a shape or -1 for nothing, area)."""
    x,y,X,Y = gone.buffer(4).bounds; w,h = int((X-x)*seen),int((Y-y)*seen); a = np.full((h,w),-1,np.int32); fill = lambda m,q,c: [cv2.fillPoly(m,[np.rint((np.array(r.coords)-(x,y))*seen*16).astype(np.int32) for r in (p.exterior,*p.interiors)],c,shift=4) for p in cells(q)]
    for i in range(sum(j['layers'][:2])):
        if g[i].intersects(gone): fill(a,g[i],i)
    hole = np.zeros((h,w),np.uint8); fill(hole,gone,1); hole = (hole>0)|np.isin(a,own)|(a==0)
    if gaps: hole = np.isin(a,own)|(a==0)        # only what no colour covers
    _,l = cv2.distanceTransformWithLabels(hole.astype(np.uint8),cv2.DIST_L2,3,labelType=cv2.DIST_LABEL_PIXEL); of = np.full(l.max()+1,-1); of[l[~hole]] = a[~hole]; b = of[l]; out = []
    for i in np.unique(b[hole]):
        q = steady.pools(cv2.GaussianBlur(np.where((b==i)&hole,-1.,1.).astype(np.float32),(0,0),1.5),4)
        if not q.is_empty: out.append((int(i),affinity.translate(affinity.scale(q,1/seen,1/seen,origin=(0,0)),x+.5/seen,y+.5/seen).buffer(.12).intersection(gone)))
    return out

def on(q, to, most=7.):
    """A line that ended at the old hand, drawn on to the new one."""
    p = nearest_points(q,to)[0]; d = q.distance(to)
    if not .05<d<most: return q
    a,b = [q.intersection(w) for w in (p.buffer(1.6),p.buffer(6).difference(p.buffer(3.5)))]
    if a.is_empty or b.is_empty: return q
    a,b = [np.array(v.centroid.coords[0]) for v in (a,b)]
    if np.hypot(*(a-b))<2.5: return q
    t = (a-b)/np.hypot(*(a-b)); ray = LineString([a,a+t*(d*1.6+3)])
    if not ray.intersects(to): return q
    w = q.intersection(p.buffer(6).difference(p.buffer(2))).area/4; return q.union(LineString([a,ray.intersection(to).centroid]).buffer(min(w,2.2)/2))

def laid(j, h, start=(0,0,0), v=None):
    """The drawing with the hand h in place of its own."""
    g,own,old,m,v = found(j,h,start,v); s,o = steady.frame(j); s,o = s*j['unit']/steady.R,o/steady.R; back = lambda q: trace.ink.drawn(affinity.affine_transform(q,[1/s,0,0,1/s,*(-o/s)])); n = np.cumsum(j['layers']); kind = [q[0] if isinstance(q[0],str) else '' for q in j['shapes']]
    reach = 1.7; gone = old.buffer(reach); near = gone.union(m['body']).buffer(12); shirt = unary_union([g[i] for i in range(n[1]) if kind[i] in SHIRTS and g[i].intersects(near)]).buffer(.05); body = m['body'].union(m['wrist'].intersection(gone)).difference(shirt.buffer(.3)); whole = body.union(m['rim'].difference(shirt.buffer(.3)))
    fills = ground(j,g,own,gone)
    out = []; dropped = []
    def add(c, q):
        rows = back(q) if q.area>.02 else []
        if rows: out.extend(trace.pack([[keys.bgr(c),rows]],j['unit']))
    for i,q in enumerate(j['shapes']):
        if i==n[0]: counts = [len(out)]
        if i==n[1]:
            colours = [(SKIN,body),(SHADE,m['dim'].intersection(body))]+[(c,q_.intersection(body)) for c,q_ in m['fields']]; [add(c,a) for c,a in colours]; counts.append(len(out)-counts[0])
        if i<n[1]:
            if i in own: continue
            if not g[i].intersects(gone.union(whole)): out.append(q); continue
            a = g[i].difference(gone); a = unary_union([a]+[f for k,f in fills if k==i or i==0 and k>0])
            if i==0: a = a.union(whole)
            add(kind[i],a)
        elif not g[i].intersects(gone.union(whole)): out.append(q)
        else:
            cuff = share(g[i],shirt.buffer(1.8)); mine = share(g[i],gone.union(body))
            if cuff<.55 and mine>.6: dropped.append(i); continue
            a = g[i] if cuff>=.55 else (on(g[i],whole) if g[i].intersects(gone.buffer(.5)) else g[i]).difference(body)
            add(keys.INK['coat'] if cuff>=.55 and share(g[i],body.buffer(2))>.5 else kind[i],a)
    for _,q in m['lines']: add(FINE,q.intersection(body.buffer(.3)))
    add(keys.INK['coat'],body.boundary.intersection(shirt.buffer(.9)).buffer(.72)); add(RIM,m['rim'].difference(shirt.buffer(.3))); e = j['layers'][2] if len(j['layers'])>3 else 0
    return dict(j,layers=[*counts,e,len(out)-sum(counts)-e],shapes=out),v,dropped

def mended(j, drop=(), clear=(), fill=(), paint=(), dots=(), lines=()):
    s,o = steady.frame(j); s,o = s*j['unit']/steady.R,o/steady.R; n = np.cumsum(j['layers']); u = s/j['unit']; out = []; counts = list(j['layers']); extra = []; own = lambda q: affinity.affine_transform(q,[1/s,0,0,1/s,*(-o/s)]); pack = lambda c,q: trace.pack([[keys.bgr(c),rows] for rows in [trace.ink.drawn(q)] if rows],j['unit'])
    for i,q in enumerate(j['shapes']):
        b = np.array(q[2:6],float)*u+[*o,*o]; at = int(np.searchsorted(n,i,side='right')); cut = False
        if at>1 and any(q[0] in (keys.INK[k],'#222838' if k=='line' else '') and b[0]>x and b[1]>y and b[2]<X and b[3]<Y for k,(x,y,X,Y) in drop): counts[at] -= 1; continue
        if at<2 and i:
            g = None
            for k,w,p,tone in clear:
                if q[0] not in keys.STUFF[k]: continue
                if g is None: g = affinity.affine_transform(trace.ink.solid(steady.cubics_(q[1])),[u/s,0,0,u/s,0,0]).buffer(0)
                hole = own(LineString(p).buffer(w))
                if hole.intersects(g): extra += pack(tone,g.intersection(hole.buffer(.3/s))); g = g.difference(hole); cut = True
        if cut: q = pack(q[0],g); counts[at] += len(q)-1; out += q
        else: out.append(q)
    extra += [v for c,p,hard in paint for v in pack(c,own(affinity.scale(area([(8*a,8*b) for a,b in p],[(8*a,8*b) for a,b in hard]),1/8,1/8,origin=(0,0))))]; m = sum(counts[:2]); out[m:m] = extra; counts[1] += len(extra); extra = [v for c,p in fill for v in pack(c,own(Polygon(p)))]; out[1:1] = extra; counts[0] += len(extra); new = []
    for c,m,r in dots: d = own(affinity.scale(Point(m).buffer(1,32),*r)); new += pack(c,d)+pack(keys.INK['gold'],d.buffer(.7/s).difference(d.buffer(-.7/s)))
    for k,w,t,p in lines: new += pack(keys.INK[k],stroke([(np.array(a)-o)/s for a in p],w/s,t))
    counts[-1] += len(new); return dict(j,layers=counts,shapes=out+new)

# Her ribbon and what shows of the collar, in pixels of the film in drawing 94. The parts from the back to the front: outline, its corners, shades (colour, outline). under: colour and outline of what lies behind; lines: as in MEND.
TIE,DEEP,GREY,WHITE,PLAIN = '#3b4051','#222838','#c7c6cc','#f8f8f4','#f9f1df'
BOW = dict(width=1.1, parts=(
        (((634,414.6),(645,412.7),(655,410.9),(663,409.2),(672,408.4),(683.6,407.8),(685.4,412.8),(687.2,418.2),(675,417.7),(660,417),(645,416.3),(635,415.9)),((683.6,407.8),(687.2,418.2)),((DEEP,((633,413),(650,410),(664,408),(659,411.6),(655,414.2),(652,418),(633,417))),)),
        (((634,418.6),(638.4,422.8),(644,428),(650,433.4),(656,438.2),(662,442.8),(668.3,447.6),(674,444),(679.5,440.9),(676.4,437.2),(670.5,433.1),(663,429.3),(655,426.3),(647,423.6),(640,421.2)),((668.3,447.6),(679.5,440.9)),((DEEP,((632,417),(641,420),(651,424.4),(649,427),(648.6,430),(650.5,435),(640,428))),)),
        (((628.6,406.2),(633,403.8),(640,401.2),(647.5,399.1),(653.6,398.3),(656.6,399.7),(659.8,402.9),(662.4,406),(662.6,408.2),(660.8,409.8),(655,410.9),(645,412.8),(636,414.6),(632,413.6),(628.4,410)),((662.4,406),),((DEEP,((663.5,405.4),(655,406.9),(646,409),(638.6,411.6),(633,414.5),(640,416),(664,411))),(DEEP,((630.6,410.2),(633.2,407.7),(637.4,406.2),(635.2,408.4),(632.4,411))))),
        (((621.6,415.4),(620.4,418.6),(620.8,422.4),(623.2,427.8),(626.6,434.2),(630,440.6),(633,445.4),(636,447),(638.8,446),(641.6,443.4),(645.2,441.8),(649,440.4),(650,438.4),(649.4,435.6),(647.8,433),(644,428.8),(638,423.4),(632,418.6),(627,416)),(),((DEEP,((619,417),(622.6,421.6),(625.8,428.4),(629.8,435.8),(633.6,441.8),(637,443.4),(640,441),(644,439.4),(651,437.4),(651,442),(636,449),(630,444),(619,424))),(DEEP,((626.6,417.4),(629.6,420),(631.8,423.6),(632.8,427.8),(630.2,424.8),(628,421))))),
        (((621.8,410.6),(623.8,409),(626.4,409.2),(630,410.6),(633,412.2),(634.4,414),(633.8,417),(632.2,419.2),(629.8,419),(626,417),(622.2,415.6),(620.8,414)),(),((DEEP,((620,413),(625,413.8),(630,415.8),(633,418.4),(632,420.5),(626,418.6),(620,416.5))),))),
    under=((WHITE,((632,415),(660,416),(692,417),(694,424),(692,428.6),(660,430.4),(652,427),(636,420))),(GREY,((634,415),(650,416),(664,417.4),(657.6,420.6),(652.6,424),(650,426),(640,422),(632,418))),(GREY,((661.4,405.6),(684,406.2),(684,408.6),(660,410))),
        (PLAIN,((646,430),(656,437),(668.3,446.6),(667,450),(640,451),(634,448),(640,444),(650,441))),(FADE,((636,446.6),(641,447.4),(645,445.4),(650,444),(653,441.6),(653.4,438),(650,434),(646,440))),(PLAIN,((629.4,399),(636.4,399.4),(641,398),(646,395.8),(650,399),(640,402.6),(631,406),(628.6,404.6))),(PLAIN,((650.6,398.8),(655.6,396.4),(660.5,393.3),(664,393.4),(660,400))),(PLAIN,((664,430.8),(677,430.8),(677,434.6),(672,434.6))),(WHITE,((605.4,411.6),(610.4,418.4),(613.4,425.4),(616.8,433.6),(605,433.6))),
        (GREY,((607.8,398.4),(613,399.6),(620,401.7),(628,404.4),(630,410),(624,416),(610.6,418.6),(606.8,411),(605,410.4),(603.4,407),(602.6,404),(604.4,401.2))),(GREY,((613.6,425.6),(621,422),(627,433),(617,434))),(DEEP,((610.4,418.2),(615,417.2),(622,414.6),(622,422.4),(618,423.7),(613.6,425.8)))),
    clear=((606.4,399.6),(607.6,396.8),(616,398),(631,402.4),(631,410),(624,416),(627,435.6),(616.4,435.6),(611,426.6),(608.4,419),(605.4,412.4),(604.4,410.8),(603,407),(602.6,404),(603.6,402)),
    lines=(('line',1.2,(0,0),((607.4,398.3),(613,399.6),(620,401.7),(629,404.6))),('line',1.2,(0,0),((607.4,398.3),(604.4,401.2),(602.7,404),(603.4,407),(605,410.4))),('line',1.1,(0,.1),((604.8,410.4),(607,409),(609.4,408.4),(612.4,409.6),(616.2,411.6))),('line',1.1,(0,.5),((616.2,411.6),(615.2,408),(614.4,404.4),(617.4,404.6),(621,406),(625.4,408.4))),
        ('line',1.2,(.1,0),((606.6,411),(608,414.2),(610.4,418.4),(613.4,425.4),(617,434))),('line',1.1,(0,0),((610.4,418.3),(615,417.2),(622,414.8))),('line',1.1,(0,0),((613.5,425.7),(617.6,423.8),(622,422.3))),('coat',1.3,(.1,0),((613.4,434.05),(620,433.75),(628,433.35))),('coat',1.3,(0,0),((660,430.5),(668,430.5),(674,430.3)))))
STRAND = Polygon([(608,330),(640,330),(640,392),(630.5,403.2),(626,403.6),(621.5,397),(616,380)])      # hair hanging over it
BAND = Polygon([(598,404),(620,404),(620,421),(622.4,427),(626,434),(598,434)])       # the collar and the end of the ribbon that goes round under it
TIED = {85:(0,0,0),86:(0,0,0),87:(0,0,0),90:(0,0,0),94:None}

def tied(j, h, start, v=None):
    """The drawing with the ribbon h in place of its own; where it lies exactly as in drawing 94 (v = 0) also the collar behind it."""
    from scipy.optimize import minimize
    s,o = steady.frame(j); u,o = s/steady.R,o/steady.R; s = u*j['unit']; g = [affinity.affine_transform(q,[u,0,0,u,*o]) for q in areas(j)]; n = np.cumsum(j['layers']); kind = [q[0] if isinstance(q[0],str) else '' for q in j['shapes']]; hair = {*keys.STUFF['hair'],'#15161b'}
    parts = [area(p,c) for p,c,_ in h['parts']]; whole = unary_union(parts); c = whole.centroid; turn = lambda q,v: affinity.translate(affinity.rotate(q,v[2],origin=c),v[0],v[1]); near = turn(whole,start).buffer(6).difference(STRAND)
    if v is None or any(v): near = near.difference(turn(BAND,start))
    mine = [i for i in range(1,n[1]) if kind[i] in hair and g[i].intersects(near)]; old = unary_union([g[i] for i in mine]).buffer(.7).intersection(near)
    if v is None: v = minimize(lambda v: turn(whole,v).buffer(.6).symmetric_difference(old).area/old.area,start,method='Nelder-Mead',options=dict(initial_simplex=np.array([start]*4,float)+[[0,0,0],[4,0,0],[0,4,0],[0,0,6]],xatol=.005,fatol=1e-5)).x
    T = lambda q: turn(q,v); P = [T(q) for q in parts]; body = unary_union(P); all_ = v is not None and not any(v); gone = body.union(old.buffer(.8).intersection(body.buffer(4))).difference(STRAND if all_ else STRAND.union(T(BAND).difference(body))); own = [i for i in range(1,n[1]) if kind[i] in hair]; fills = [(k,f) for k,f in ground(j,g,own,gone)]; hole = body.union(Polygon(h['clear'])) if all_ else body; gaps = [(k,f) for k,f in ground(j,g,own,hole.buffer(5).difference(Polygon([(500,300),(800,300),(800,412),(500,412)]) if all_ else STRAND.union(T(BAND))),gaps=True) if k>0]; own_ = lambda q: affinity.affine_transform(q,[1/s,0,0,1/s,*(-o/s)]); out = []; counts = []
    def add(c, q):
        rows = trace.ink.drawn(own_(q)) if q.area>.02 else []
        if rows: out.extend(trace.pack([[keys.bgr(c),rows]],j['unit']))
    for i,q in enumerate(j['shapes']):
        if i==1: [add(kind[k],f) for k,f in gaps]
        if i==n[0]: counts.append(len(out))
        if i==n[1]:
            for k,f in fills: add(kind[k],f) if k else None
            for c_,p in h['under'] if all_ else (): add(c_,T(area(p) if c_==FADE else Polygon(p)))
            for (p,_,shades),b in zip(h['parts'],P): add(TIE,b); [add(c_,T(area(a)).intersection(b)) for c_,a in shades]
            counts.append(len(out)-sum(counts))
        if i<n[1]:
            if i and kind[i] in hair and g[i].intersects(gone): add(kind[i],g[i].difference(gone))
            else: out.append(q)
        elif kind[i] in (keys.INK['line'],keys.INK['coat']) and g[i].intersects(hole) and share(g[i],STRAND)<.7:
            if share(g[i],hole.buffer(1.6 if all_ else 1.2))>.7: continue
            left = [w for w in cells((g[i] if all_ else on(g[i],body)).difference(hole)) if not hole.buffer(3.4 if w.area<6 else 2.4).contains(w)]; add(kind[i],unary_union(left))
        else: out.append(q)
    for k,w,t,p in h['lines'] if all_ else (): add(keys.INK[k],affinity.scale(stroke([(a*8,b*8) for a,b in p],w*8,t),1/8,1/8,origin=(0,0)).difference(body))
    for i,b in enumerate(P):
        rim = b.buffer(h['width']/2,join_style=2,mitre_limit=3).difference(b.buffer(-h['width']/2,join_style=2,mitre_limit=3)); add(keys.INK['line'],rim.difference(unary_union(P[i+1:])) if P[i+1:] else rim)
    e = j['layers'][2] if len(j['layers'])>3 else 0
    return dict(j,layers=[*counts,e,len(out)-sum(counts)-e],shapes=out),v

if __name__=='__main__':
    out = sys.argv[1]; os.makedirs(f'{out}/held',exist_ok=True)
    for k in sorted({k for _,at in HANDS.values() for k in at}):
        j = steady.load(f'{out}/even',f'lie_{k}')
        m = dict(MEND.get(k,{})); m['dots'] = (*m.get('dots',()),*(('#a5825c',p,(3.4,4.1)) for p in CUFF[k]),*(('#bb9a70',p,(4.2,3.1)) for p in OVER.get(k,())))
        j = mended(j,**m)
        for name,(h,at) in HANDS.items():
            if k in at: j,v,_ = laid(j,h,at[k]); print(k,name,np.round(v,2),flush=True)
        if k in TIED: j,v = tied(j,BOW,TIED[k] or (0,0,0),None if TIED[k] else (0,0,0)); print(k,'bow',np.round(v,2),flush=True)
        json.dump(j,open(f'{out}/held/lie_{k}.json','w'))
