"""flow.py film NAME x0 y0 x1 y1: the frames of a film, cut to a box, and how everything moves from each frame to the next and back -> /dev/shm/fl/NAME"""
import sys,os,subprocess,json,cv2,numpy as np
from concurrent.futures import ProcessPoolExecutor
W='/dev/shm/fl'
def frames(n): j=json.load(open(f'{W}/{n}.json')); return np.memmap(f'{W}/{n}.raw',np.uint8,'r',shape=tuple(j['shape'])),np.array(j['at'],float)
def grey(c):
    v=cv2.cvtColor(c,cv2.COLOR_BGR2LAB); return cv2.addWeighted(v[...,0],.8,v[...,2],.45,-10)          # lightness and how yellow: blue on blue stays blue, cream on wood parts
def dis(): f=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); f.setFinestScale(1); f.setVariationalRefinementIterations(6); f.setUseSpatialPropagation(True); return f
def one(a):
    n,t=a; cv2.setNumThreads(1); v,_=frames(n); p,q=grey(v[t]),grey(v[t+1]); f=dis(); np.save(f'{W}/{n}_f{t}.npy',f.calc(p,q,None).astype(np.float16)); np.save(f'{W}/{n}_b{t}.npy',dis().calc(q,p,None).astype(np.float16)); return t
if __name__=='__main__':
    n,path,*b=sys.argv[1:]; x0,y0,x1,y1=map(int,b); w,h=x1-x0,y1-y0
    raw=subprocess.run(['ffmpeg','-v','error','-i',path,'-vf',f'crop={w}:{h}:{x0}:{y0}','-f','rawvideo','-pix_fmt','bgr24','-'],stdout=open(f'{W}/{n}.raw','wb'),check=True); N=os.path.getsize(f'{W}/{n}.raw')//(w*h*3); json.dump(dict(shape=[N,h,w,3],at=[x0,y0]),open(f'{W}/{n}.json','w')); print(N,'frames',flush=True)
    with ProcessPoolExecutor(4) as p: print(len(list(p.map(one,[(n,t) for t in range(N-1)],chunksize=8))))
