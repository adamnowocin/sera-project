# seams.py HEAD.js [N]: how far the lines of a side lock and those of the head above it miss each other on the way from one drawing to the next, px at the end of the way, and the N worst places
import os,sys; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import numpy as np, jaw
D,G=jaw.load(sys.argv[1]); N=D['grid']; SIZE=1440
def shifts(o):
    v=[]; i=o
    for _ in range(2*(N+1)**2):
        r=s=0
        while True:
            b=G[i]; i+=1; r|=(b&127)<<s; s+=7
            if b<128: break
        v.append((r>>1)^-(r&1))
    f=np.cumsum(np.array(v,float).reshape(N+1,N+1,2),1)/4; f[:,[0,-1],0]=0; f[[0,-1],:,1]=0; return f
def at(f,x,y):
    x,y=x*N/SIZE,y*N/SIZE; i,j=int(x),int(y); a,b=x-i,y-j; return (f[j,i]*(1-a)+f[j,i+1]*a)*(1-b)+(f[j+1,i]*(1-a)+f[j+1,i+1]*a)*b
NAMES=('out','mid','in')
def lines(n,r):
    d=D['drawings'][str(n)]; v=d['locks'][r]; x=lambda k: v[5+10*k] if r else SIZE-v[5+10*k]; q=1 if r else -1; c=v[75:]; w=[c[4],c[5],c[6]]
    oo,oi,mo,mi,ii,io=(x(k) for k in range(6)); f=min(ii,mi) if r else max(ii,mi); s=[(v[6+10*k]-v[5+10*k])*q/(v[h]*.1) for k,h in ((0,1),(1,1),(3,2))]
    return v[0]-(9 if d['over'][r] else 0),np.array([oo+q*(c[0]-w[0]/2),(oi+mo)/2+q*c[1],f+q*(c[2]+min(w[2],7)/2)]),v,w,s
if __name__=='__main__':
    R=[]
    for e in D['edges']:
        for a,b,o in ((e[0],e[1],e[4]),(e[1],e[0],e[5])):
            f=shifts(o)
            for r in (0,1):
                ya,xa,va,wa,_=lines(a,r); yb,xb,vb,wb,sb=lines(b,r)
                for k in range(3):
                    if k==1 and (wa[1]==0 or wb[1]==0): continue
                    m=at(f,xa[k],ya-3); d=xb[k]+sb[k]*(ya+m[1]-yb)-xa[k]-m[0]; R.append((abs(d),d,a,b,r,NAMES[k],round(m[1]-(yb-ya),1)))
    d=np.array([x[0] for x in R])
    for k in NAMES: q=np.array([x[0] for x in R if x[5]==k]); print(k,'median %.1f 90%% %.1f max %.1f, over 3 px: %d, over 6 px: %d of %d'%(np.median(q),np.percentile(q,90),q.max(),(q>3).sum(),(q>6).sum(),len(q)))
    q=np.array([abs(x[6]) for x in R]); print('rows: median %.1f 90%% %.1f'%(np.median(q),np.percentile(q,90)))
    for x in sorted(R,reverse=True)[:int((sys.argv+["0"])[2])]: print('%.1f'%x[1],*x[2:],end=' | ')
