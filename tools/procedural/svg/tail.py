"""tail.py OUT: the hair of sleeping Sera from the band to the shoulder, drawn from curves: ponytail, nape and the locks at her neck. Points are pixels of the film in drawing 94. -> OUT/held/lie_94.json"""
import json, os, sys
import numpy as np
from shapely import affinity
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); sys.dont_write_bytecode = True
import keys, steady, trace
from asleep import area, areas, cells, ground, stroke

BASE,DEEP = '#3b4051','#222838'
# The edge of the sleeve that lies on her hair, and the edge of her head in front of the ponytail.
SLEEVE = ((550.3,437.6),(552,445.6),(552.9,455),(552,463.4),(549.6,471.4),(546.4,479.4),(543.8,487.6),(542.7,497),(543.7,506),(547,515),(552,522.8),(558.4,530),(566,537.4),(570.4,541.4))
HEAD = ((464.4,295.6),(462.2,299),(456.6,307),(452.6,317.4),(451.8,329),(453.6,341),(457.8,354),(464,367.4),(472.4,380.6),(483,392.8),(495,402),(507,408.4),(520.6,412.4))
OUTER = ((462.9,298),(456.4,295.9),(450,295.2),(444.2,296.6),(438.8,299.8),(433.2,304),(428.2,310),(424.2,318.4),(421.8,328),(420.9,338),(421,348),(421,357),(420.3,367),(419.4,377),(419,386),(420,393.4),(422.8,400.2),(427.4,406),(433.4,410),(441.4,413),(451,415.4),(461,418),(470.6,421.6),(479,426.4),(486.4,432.6),(493,440.4),(498.4,449),(502,458),(503.5,467),(502.8,476.6),(499.8,485),(495,491.6),(489,496.4),(481.2,499.8))
UNDER = ((481.2,499.8),(489.4,499),(496.6,495),(502.6,489.4),(506.8,482.6))
LOCK = ((506.8,482.6),(506.6,492),(506.8,502),(508.4,512),(511.8,521.4),(517,529),(524,534.4))
BACK = ((524,534.4),(519.8,527.4),(516.8,520),(515.2,511.6))
MAIN = ((515.2,511.6),(519.4,518.8),(526,525.4),(533.6,530.4),(541.6,533.8),(551,535.6))
LAST = ((551,535.6),(546.4,529.6)),((546.4,529.6),(552,531.2),(560,531.6))
HOLES = (((426.2,371),(424,378),(422.6,386),(424.2,394),(428,401),(434,405.6),(441,408),(448.4,409),(443.6,401.6),(437.6,393),(432,383.4),(428.6,376)),)
SHADES = (                       # under the ponytail along her head and as far as the sleeve, on its lower side, under its end
        ((451.6,322),(445.6,330),(441.6,341),(440.6,353),(442.6,366),(447.4,378.6),(454.6,390),(464,399.6),(475,407.6),(487.6,415.6),(500,424.6),(510.4,435.6),(517.8,447.6),(522,459),(523.8,470),(522.8,480),(524,491),(528,502.6),(533.6,513),(540.4,522.6),(547,531),(562,538),(570,500),(556,440),(530,410),(480,380),(456,340)),
        ((433,381.6),(443.6,390),(455.4,400.4),(467.6,411),(478.4,421),(487.6,431),(484,437),(470,426),(445,417),(440,408),(440,396)),
        ((513,493),(516.4,498.6),(521,506),(527,514.4),(534,523),(541.6,530.4),(549,535),(544,540),(522,527),(511,514),(510.6,502)))
STRIP = ((527.8,436),(533.6,450),(538,465),(540.6,480),(541,496),(542.4,507),(546,517),(552,526),(551,531),(545.4,524.6),(540,513),(536.6,500),(535.4,486),(535.4,471),(532.8,457),(528.4,444.6)) # a lock that is lit again between the dark ones
PONY = (('line',1.3,(.55,0),((487,416.6),(493,424),(497.6,433.6),(501.2,444),(504,455),(505.8,465),(506.8,474),(506.8,483))),('line',1.2,(.9,0),((511.6,492),(511.4,499),(512.6,505.4),(515.3,512))),('line',1.2,(.7,0),((522.8,482),(524.4,492),(528.4,503),(534,513.4),(540.6,522.8),(546.6,529.8))),
        ('line',1.2,(.4,.3),((521.4,428),(527.6,443),(532.4,457),(535.2,471),(535.3,486),(536.5,500),(540,513),(545.4,524.4),(549.6,529.6))),('line',1.2,(.4,.5),((526,430.6),(533.4,449),(538,464.6),(540.6,480),(541,493))),('line',1.2,(.5,.7),((506,417.6),(513.4,427),(519,438),(523,450),(525,461))),
        ('line',1.2,(.4,.8),((445.8,328),(441.6,337),(440,348),(440.8,360),(444.4,376))),('line',1.2,(.5,.6),((447,363.4),(451.2,374),(457.2,384.8),(464.6,394.6))),('line',1.1,(.6,.6),((436,317.4),(441.6,313.4),(450.4,311))),('line',1.2,(0,.9),((438.8,299.9),(444.6,299),(451.4,300.4))),('line',1.2,(.9,0),((428.4,357.6),(427,364.4),(426.2,371.4))))
NAPE = ((455.4,344),(462,350.8),(471,356.4),(481,359.4),(491.6,360.6),(497,369),(501.4,379),(511,395),(520.6,412.4))
STRANDS = (('line',1.3,(0,.9),((455,344.4),(460.4,351.6),(467.6,358.6),(478.4,365.6))),('line',1.1,(.6,.8),((465,369.6),(473,376.6),(481.6,381.4),(491,384.6))),('line',1.1,(.6,.8),((474,379),(481,385.2),(488.4,389),(495.6,391.4))),('line',1.1,(.6,.8),((466.4,384.6),(473.8,393.6),(482.6,402.4))))
SECOND = ((515.8,402.6),(522.6,413.4),(530.6,424.6),(539.6,434.6),(551.2,444.8),(545.4,435.6),(540,426.4),(536,416),(528,408)),((551.2,444.8),(515.8,402.6))
BEHIND = ((538,402),(543.6,407.4),(549,413),(553.4,419.4),(557.2,427.4),(556,431),(548,424)),((557.2,427.4),(538,402))
CHIN = ((528,381),(533.4,386.6),(540,391.4),(547,395),(553.8,397.4),(545.6,396.4),(538.6,394),(532.6,391),(525,387)),((553.8,397.4),(528,381),(525,387))
FRONT = ((496.4,367.6),(504.2,383),(512,397.4),(521.4,412.8),(530.8,423.8),(541.4,432.6),(553,440.4),(566,446.4),(580.6,449.8),(570.4,442.4),(562,434.4),(554.8,425.2),(547.8,414.8),(541.2,404),(535.2,393.4),(530,383),(520,367.6)),((580.6,449.8),(530,383),(496.4,367.6),(520,367.6))
RIMS = {'chin':(('line',1.2,(0,.2),CHIN[0][:5]),('line',1.1,(.2,0),CHIN[0][4:9])),'second':(('line',1.2,(0,.1),SECOND[0][:5]),('line',1.1,(0,.1),SECOND[0][4:7])),'behind':(('line',1.2,(.2,0),BEHIND[0][:5]),),'front':(('line',1.6,(.03,.12),((490.4,353),(493.2,360.4),*FRONT[0][:9])),('line',1.6,(.12,0),FRONT[0][8:16]),('line',1.,(.8,.9),((519.6,403),(527,415),(536,426))))}
JAW = ('skin',1.,(0,.7),((541.4,404.2),(546,406.6),(550,407.9),(555,408.4)))

def fine(*q): k,w,t,p = q; return affinity.scale(stroke([(a*8,b*8) for a,b in p],w*8,t),1/8,1/8,origin=(0,0))
def soft(p, sharp=()): return affinity.scale(area([(8*a,8*b) for a,b in p],[(8*a,8*b) for a,b in sharp]),1/8,1/8,origin=(0,0))
def curve(p):
    from asleep import through
    import fit
    return [tuple(q) for q in fit.points(through(p),8)]

def tailed(j):
    s,o = steady.frame(j); u,o = s/steady.R,o/steady.R; s = u*j['unit']; g = [affinity.affine_transform(q,[u,0,0,u,*o]) for q in areas(j)]; n = np.cumsum(j['layers']); kind = [q[0] if isinstance(q[0],str) else '' for q in j['shapes']]; hair = {*keys.STUFF['hair'],'#15161b'}; ink = {keys.INK[k] for k in ('line','coat','fine','skin')}
    sleeve,head = curve(SLEEVE),curve(HEAD); rim = [p for part in (OUTER,UNDER,LOCK,BACK,MAIN,*LAST) for p in curve(part)]; pony = Polygon([*rim,*[p for p in sleeve[::-1] if p[1]<531.6],(546,430),(530,414),*head[::-1]]).buffer(0).difference(unary_union([soft(h,(h[0],h[4] if len(h)<9 else h[7])) for h in HOLES])); nape = Polygon([*curve(NAPE),*head[::-1]][:-28]).buffer(0)
    ear = max((g[i] for i in range(n[0]) if kind[i] in keys.STUFF['skin'] and Point(503,393).within(g[i].buffer(1))),key=lambda q: q.area); hand = max((g[i] for i in range(n[1]) if kind[i] in keys.STUFF['skin'] and Point(530,350).within(g[i])),key=lambda q: q.area); second,behind,front,chin = [soft(*q).difference(hand) for q in (SECOND,BEHIND,FRONT,CHIN)]; nape = nape.difference(ear.buffer(.3))
    layers = [([(BASE,pony),*[(DEEP,soft(p).intersection(pony)) for p in SHADES],(BASE,soft(STRIP).intersection(pony))],[fine('line',1.5,t,p) for t,p in (((0,.12),OUTER),((.7,0),UNDER),((0,.35),LOCK),((.5,0),BACK),((0,.3),MAIN),((.6,0),LAST[0]),((0,0),LAST[1]))]+[fine('line',1.2,(0,0),(*h,h[0])).intersection(pony.buffer(.7)) for h in HOLES]+[fine(*q) for q in PONY]),
        ([(DEEP,nape)],[fine('line',2.4,(.12,.5),HEAD)]+[fine(*q) for q in STRANDS]),([(BASE,second),(DEEP,soft(((515,402),(524,415),(533,427),(545,441),(552,446),(538,424),(528,408))).intersection(second))],[fine(*q) for q in RIMS['second']]),([(DEEP,behind)],[fine(*q) for q in RIMS['behind']]),([(BASE,front),(DEEP,soft(((509,382),(534,382),(533,391.4),(527,395.6),(519.6,395.6),(513.6,391.6))).intersection(front))],[fine(*q).difference(hand) for q in RIMS['front']]),([(DEEP,chin)],[fine(*q).difference(hand) for q in RIMS['chin']])]
    new = unary_union([q for parts,_ in layers for _,q in parts[:1]]); edge = Polygon([*sleeve,*[(x+3,y) for x,y in sleeve[::-1]]]).buffer(0); jaw = unary_union([Polygon(q) for q in ([(541,402.6),(556,406.4),(556,410),(541,407.4)],[(555,424),(566,421.5),(566,429),(555,431)],[(556,435),(573,434),(573,439.5),(556,440)])]); wide = Polygon([(405,290),(459,290),*head,(534,426),*sleeve,(566,545),(405,545)]).buffer(0); zone = unary_union([wide,nape,second.buffer(1.6),behind.buffer(1.4),front.buffer(2.2).intersection(Polygon([(480,367.8),(600,367.8),(600,429),(480,429)])),front.buffer(.9),chin.buffer(1.2)]).difference(ear.buffer(.2)).difference(hand); keep = ear.buffer(1.7).difference(front.buffer(.6)).difference(fine('line',2.4,(.12,.5),HEAD)); own = [i for i in range(1,n[1]) if kind[i] in hair]
    zone = zone.difference(Polygon([(480,360),(600,360),(600,367.6),(496.4,367.6),(480,367.6)]).difference(nape)); away = unary_union([zone,edge]); fills = [(k,q) for k,q in ground(j,g,own,away.difference(new).difference(wide)) if k>0]; back = lambda q: affinity.affine_transform(q,[1/s,0,0,1/s,*(-o/s)]); out = []; counts = []
    def add(c, q, least=.02):
        q = unary_union([w for w in cells(q) if w.area>least]); rows = trace.ink.drawn(back(q)) if not q.is_empty else []
        if rows: out.extend(trace.pack([[keys.bgr(c),rows]],j['unit']))
    for i,q in enumerate(j['shapes']):
        if i==n[0]: counts.append(len(out))
        if i==n[1]:
            for k,f in fills: add(kind[k],f)
            for parts,_ in layers: [add(c,p) for c,p in parts]
            add('#d0bcab',soft(((542.9,493),(543.4,500),(545.4,507.6),(549.6,516),(555,522),(560,522),(556,513.4),(549.6,509.4),(545.4,503.6)))); counts.append(len(out)-sum(counts))
        if not g[i].intersects(away.buffer(1.4)): out.append(q)
        elif i==0: add(kind[0],g[0].difference(wide.difference(new)).union(new.buffer(.4)))
        elif i<n[1]: out.append(q) if kind[i] not in hair else add(kind[i],g[i].difference(away),.5)
        elif kind[i] in ink: gone = unary_union([away.buffer(1.),jaw]).difference(hand.buffer(1.2) if kind[i] in (keys.INK['skin'],keys.INK['fine']) else keep); add(kind[i],g[i].difference(gone),1.) if g[i].intersects(gone) else out.append(q)
        else: out.append(q)
    for at,(_,lines) in enumerate(layers):
        over = unary_union([parts[0][1] for parts,_ in layers[at+1:]]+([ear.buffer(.8)] if at<2 else [])+([Polygon([*sleeve,(640,537),(640,430)]).buffer(0)] if at<1 else [])); add(keys.INK['line'],unary_union(lines).difference(over))
    add(keys.INK['coat'],fine('coat',1.35,(0,0),SLEEVE).difference(front)); add(keys.INK['skin'],fine(*JAW).difference(front)); add(keys.INK['line'],fine('line',1.3,(0,0),((556.9,428.2),(561,427.3),(566.6,425.8)))); add(keys.INK['coat'],fine('coat',1.2,(0,0),((557,438),(564,437.3),(573.4,436.4))).difference(front)); e = j['layers'][2]; return dict(j,layers=[*counts,e,len(out)-sum(counts)-e],shapes=out)

if __name__=='__main__':
    out = sys.argv[1]; path = f'{out}/held/lie_94.json'; j = tailed(json.load(open(path))); json.dump(j,open(sys.argv[2] if len(sys.argv)>2 else path,'w')); print(j['layers'])
