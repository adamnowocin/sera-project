"""Builds the key drawings from a reference clip.
Usage: python3 build.py CLIP.mp4 WORK_DIR [split|read|move|keys]
Steps: find the drawings, turn them into curves, measure motion, write keys.bin/json and sheet.json (default: all).
Then fit.cjs sets how far along each computed drawing stands."""
import json, os, subprocess, sys
from multiprocessing import get_context
import cv2, numpy as np
import pickle
import motion, vector
from plan import COMPUTED

W = sys.argv[2] if len(sys.argv)>2 else '.'
P = lambda *a: os.path.join(W,*a)
draw = lambda j: cv2.imread(P('drawings',f'{j:03d}.png'))
curves = lambda j: pickle.load(open(P('curves',f'{j:03d}.pkl'),'rb'))

def unique(clip):
    """A TV-style clip holds every drawing for a few frames: finds where the picture really changes and averages each hold."""
    os.makedirs(P('frames'),exist_ok=True); os.makedirs(P('drawings'),exist_ok=True)
    subprocess.run(['ffmpeg','-v','error','-y','-i',clip,P('frames','%04d.png')],check=True)
    n = len(os.listdir(P('frames'))); get = lambda i: cv2.imread(P('frames',f'{i+1:04d}.png')); last = None; d = np.zeros(n)
    for i in range(n):
        a = cv2.cvtColor(cv2.resize(get(i),(720,720),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY).astype(np.float32)
        if last is not None: d[i] = np.abs(a-last).mean()
        last = a
    st = [0]+[i for i in range(1,n) if d[i]>.75 and d[i]==d[max(0,i-1):i+2].max()]
    for j,(a,b) in enumerate(zip(st,st[1:]+[n])):
        cv2.imwrite(P('drawings',f'{j:03d}.png'),np.mean([get(i).astype(np.float32) for i in range(a+(b-a>1),min(b,a+6))],0).round().astype(np.uint8))
    json.dump({'start':st,'frames':n},open(P('holds.json'),'w')); return len(st)

def read(j):
    cv2.setNumThreads(1); os.makedirs(P('curves'),exist_ok=True); f,ink = vector.drawing(draw(j)); q = lambda c: cv2.approxPolyDP(c[:,None].astype(np.float32),.22,True)[:,0]
    out = [(n,c,[q(p) for p in s]) for n,c,s in f]+[('ink%d'%k,c,[q(p) for p in s]) for k,(c,s) in enumerate(ink)]
    pickle.dump([(n,c,[p for p in s if len(p)>2]) for n,c,s in out],open(P('curves',f'{j:03d}.pkl'),'wb'))

def move(j):
    cv2.setNumThreads(1); os.makedirs(P('flow'),exist_ok=True); a,b = draw(j),draw(j+1); f,g = motion.flows(a,b)
    np.save(P('flow',f'{j:03d}f.npy'),motion.clean(f,g,a).astype(np.float16)); np.save(P('flow',f'{j:03d}b.npy'),motion.clean(g,f,b).astype(np.float16))

def fields(a, b): return [np.load(P('flow',f'{j:03d}{"f" if b>a else "b"}.npy')).astype(np.float32) for j in (range(a,b) if b>a else range(a-1,b-1,-1))]

def key(args):
    j,prev,nxt = args; cv2.setNumThreads(1); D = curves(j); to = [motion.Move(fields(j,q),curves(q)) if q is not None else None for q in (nxt,prev)]; layers=[]; data=[]
    for n,c,s in D:
        if not s: continue
        layers.append(['#%02x%02x%02x'%tuple(c[::-1]),[len(p) for p in s]])
        for p in s: data.append(np.hstack([p]+[m.shift(n,p) if m else np.zeros_like(p) for m in to]))
    return layers,(np.vstack(data)*16).round().clip(-32768,32767).astype('<i2')

if __name__ == '__main__':
    step = sys.argv[3] if len(sys.argv)>3 else 'all'
    if step in ('all','split'): unique(sys.argv[1])
    H = json.load(open(P('holds.json'))); n = len(H['start'])
    with get_context('spawn').Pool(4) as pool:
        if step in ('all','read'): pool.map(read,range(n),chunksize=1)
        if step in ('all','move'): pool.map(move,range(n-1),chunksize=1)
        if step in ('all','keys'):
            K = [j for j in range(n) if j not in COMPUTED]; R = pool.map(key,[(j,K[i-1] if i else None,K[i+1] if i+1<len(K) else None) for i,j in enumerate(K)],chunksize=1)
            at = 0; meta = []
            for (layers,d) in R: meta.append({'at':at,'layers':layers}); at += d.size
            np.concatenate([d.ravel() for _,d in R]).tofile(P('keys.bin')); json.dump({'keys':meta},open(P('keys.json'),'w'),separators=(',',':'))
            sheet = [[f,K.index(j),0] if j in K else [f,K.index(j-1),.5] for j,f in enumerate(H['start'])]
            json.dump({'frames':H['frames'],'sheet':sheet},open(P('sheet.json'),'w'))
            print(f'{len(K)} drawings read, {len(COMPUTED)} computed, {at//6} points, {at*2/1e6:.1f} MB')
