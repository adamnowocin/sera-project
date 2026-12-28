"""last.py DIR [KEYS]: the last pass over finished drawings, in place: the colour that lies under all of her comes first, or it shines through along the seams, and small pieces that hang in the air go."""
import glob, json, os, re, sys
import cv2, numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); sys.dont_write_bytecode = True
import steady as st

BASE,LEAST,K = '#15161b',300,3
# the ponytail as it falls, left of these pixels of the film: only the two tones it has when she lies
TAIL = {'lie_73':585,'lie_74':545,'lie_75':545,'lie_76':520}; TONES = {'#5c647a':'#3b4051','#6b7188':'#3b4051','#2c3140':'#222838'}
WRONG = {'lie_74':[((546,389,564,423),'#301d16','#121319')]}          # a lock inked like the jacket behind it
split = lambda q: re.findall(r'M[^z]*z',q[1])
def inked(q, W, s, o):
    for (a,b,c,d),was,now in W:
        if q[0]==was: p = np.concatenate(st.curves(q[1]))*s+o; q = [now,*q[1:]] if (p.min(0)>(a,b)).all() and (p.max(0)<(c,d)).all() else q
    return q
def toned(q, edge, s, o):
    if not edge or q[0] not in TONES: return [q]
    left = [(c*s+o)[:,0].min()<edge for c in st.curves(q[1])]; sides = [(c,''.join(d for d,v in zip(split(q),left) if v==want)) for c,want in ((TONES[q[0]],True),(q[0],False))]
    return [[c,d,*q[2:]] for c,d in sides if d]
def one(p):
    j = json.load(open(p)); key = os.path.basename(p)[:-5]; s,o = st.frame(j); s,o = s/st.R,o/st.R; at = o-4; w,h = np.array(j['size'])*j['unit']*s+8; m = np.zeros((int(h*K),int(w*K)),np.uint8); L = np.searchsorted(np.cumsum(j['layers']),np.arange(len(j['shapes'])),side='right')
    S = [(i,v) for i,q in zip(L,j['shapes']) for v in toned(inked(q,WRONG.get(key,()),s,o),TAIL.get(key),s,o)]; S.sort(key=lambda v: (v[0],v[0]==0 and v[1][0]!=BASE)); C = [[np.rint((c*s+o-at)*K).astype(np.int32) for c in st.curves(q[1])] for _,q in S]
    for c in C: cv2.fillPoly(m,c,1)
    n,l,b,_ = cv2.connectedComponentsWithStats(m); lone = [i for i in range(1,n) if b[i,4]<LEAST*K*K]; out = []; counts = [0]*len(j['layers']); gone = 0
    for (i,q),c in zip(S,C):
        kept = [d for d,v in zip(split(q),c) if l[tuple(np.clip(v[0],0,np.array(m.shape[::-1])-1)[::-1])] not in lone]; gone += len(c)-len(kept)
        if kept: out.append(q if len(kept)==len(c) else [q[0],''.join(kept),*q[2:]]); counts[i] += 1
    json.dump(dict(j,layers=counts,shapes=out),open(p,'w'),separators=(',',':')); return key,gone
if __name__=='__main__':
    d,*ks = sys.argv[1:]
    with ProcessPoolExecutor(3) as e: print(*[f'{k} {n}' for k,n in e.map(one,[f'{d}/{k}.json' for k in ks] or sorted(glob.glob(d+'/*.json')),chunksize=4) if n],sep=' | ')
