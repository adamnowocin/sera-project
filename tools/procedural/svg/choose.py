"""choose.py FILM [PENALTY]: which drawings are kept and carried, and over which steps -> out/masters_FILM.json"""
import sys,json,glob,re,numpy as np
name=sys.argv[1]; pen=float(sys.argv[2]) if len(sys.argv)>2 else 9000.
E={}
for p in glob.glob(f'fl/k/{name}_*.npz'):
    k=int(re.findall(r'_(\d+)\.npz',p)[0]); z=np.load(p); E[k]={int(b):float(e) for b,e in zip(z['ks'],z['e'])}; E[k][k]=0.
keys=sorted(E); steps=sorted({b for v in E.values() for b in v}); own=set(keys)
def cost(k,b):
    if b not in E[k]: return 1e9
    e=E[k][b]; return e if e>=0 else np.interp(b,[q for q in sorted(E[k]) if E[k][q]>=0],[E[k][q] for q in sorted(E[k]) if E[k][q]>=0])
best={}; back={}
for n,b in enumerate(steps):
    for k in keys:
        c=cost(k,b)
        if n==0: best[b,k]=c; continue
        a=steps[n-1]; q=min(keys,key=lambda m: best[a,m]+(pen if m!=k else 0)); best[b,k]=best[a,q]+(pen if q!=k else 0)+c; back[b,k]=q
b=steps[-1]; k=min(keys,key=lambda m: best[b,m]); run=[]
for n in range(len(steps)-1,-1,-1): run.append((steps[n],k)); k=back.get((steps[n],k),k)
run=run[::-1]; out=[]
for b,k in run:
    if out and out[-1][0]==k: out[-1][2]=b
    else: out.append([k,b,b])
for k,a,b in out: print(k,f'{a}-{b}','worst',int(max(cost(k,q) for q in range(a,b+1) if q in E[k])))
print(len(out),'drawings kept'); json.dump(out,open(f'out/masters_{name}.json','w'))
