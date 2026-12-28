"""Sera walking, read from the 8K sheets (NB3) the way the standing Sera is; walk.json says where each drawing is on its sheet, where it stands in the film and where her irises are.
walk.py read OUT [K ...]     the layers of the drawings K (all without K): OUT/K.pkl, about a minute each
walk.py colour OUT [K ...]   from these the shapes in her colours: OUT/K.json, for moves.py pack; some 5 s each"""
import json, os, pickle, sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE); sys.dont_write_bytecode = True
import keys, trace

SHEETS = f'{HERE}/../../../assets/characters/sera_body/room/walk'
FIGURES = json.load(open(f'{HERE}/walk.json'))

def read(job):
    out,k = job; f = FIGURES[k]; z = keys.METRE/f['metre']; c,m,at = keys.read(f'{SHEETS}/{f["sheet"]}.webp',f['metre'],(f['box'][0],0,f['box'][1],1)); rings = [[(x-at[0])*z,(y-at[1])*z,w,h,t] for x,y,w,h,t in f['eyes']]
    pickle.dump((keys.layers(c,m,rings),c.shape,at),open(f'{out}/{k}.pkl','wb')); print(k,flush=True)

def colour(job):
    out,k = job; raw,(h,w,_),at = pickle.load(open(f'{out}/{k}.pkl','rb')); d = keys.light(keys.coloured(*raw,h))
    json.dump(dict(unit=8,size=[w,h],at=at,z=keys.METRE/FIGURES[k]['metre'],layers=[len(l) for l in d],shapes=trace.pack(sum(d,[]),8)),open(f'{out}/{k}.json','w'))

if __name__=='__main__':
    what,out,ks = sys.argv[1],sys.argv[2],sys.argv[3:] or list(FIGURES); os.makedirs(out,exist_ok=True)
    with ProcessPoolExecutor(3) as p: list(p.map(dict(read=read,colour=colour)[what],[(out,k) for k in ks]))
