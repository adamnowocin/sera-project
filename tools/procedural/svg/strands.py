"""The front hair of the head that looks at the cursor as three locks of its own on either side, so that it never drags a bit of her clothes along.
Where the locks lie is read from all drawings at once: twelve sides read by eye give the shape, every other side bends it until the curves lie on its own lines, and
neighbours agree with each other, so that a ragged edge in one drawing counts for nothing. The page draws the locks from these curves; here the old ones are taken out of
the heads and what they covered is filled in from beside them.
strands.py HEAD.js GAZE.js OUT.js WORK [fit|cut|pack ...]    head.js of settle.py in and out, a minute and a half on four cores"""
import base64, gzip, json, os, re, sys
from concurrent.futures import ProcessPoolExecutor
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ.setdefault(k,'1')
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE]; sys.dont_write_bytecode = True
from scipy.signal import savgol_filter
from scipy import ndimage
from scipy.interpolate import PchipInterpolator
from shapely.affinity import scale, translate
from shapely.ops import unary_union
from shapely.geometry import LineString, Point, Polygon
from shapely.prepared import prep
import head as head_, jaw, settle
from settle import SIZE, UNIT, cut, grow, path, picture, tones

# Every side is read as if it were her left one, on the right of the picture. o: the thin lock at the back, m: the main one, i: the short one beside her cheek; the second letter: its outer or inner edge.
KEYS = {
    (437,1):dict(oo='1032,620 1033,700 1034,780 1032,824 1029,862 1022,900 1010,936 996,960',oi='1015,620 1015,684 1015,786 1017,824 1016,862 1012,900 1005,932 996,960',mo='1015,620 1015,684 1014,786 1010,820 1004,860 998,900 987,940 971,980 949,1020 921,1046',mi='968,662 964,747 961,807 959,849 956,880 955,900 952,940 945,980 932,1020 921,1046',ii='948,620 946,705 944,769 943,840 940,860 934,900 928,920 922,940 916,972',io='968,662 964,747 961,807 959,849 955,880 950,900 942,920 933,940 922,960 916,972'),
    (452,1):dict(oo='1108,720 1108,762 1107,801 1106,847 1105,890 1101,932 1095,962 1088,992 1075,1030 1063,1050',oi='1088,720 1087,779 1086,801 1086,847 1086,883 1088,920 1088,958 1084,992 1077,1021 1063,1050',mo='1088,720 1087,779 1086,801 1086,847 1085,883 1080,920 1073,958 1063,996 1049,1034 1032,1070 1011,1102 986,1138',mi='1037,720 1037,805 1033,881 1032,920 1027,962 1027,983 1025,1017 1020,1047 1013,1072 1003,1098 986,1138',ii='1021,720 1020,784 1018,833 1018,847 1017,890 1014,932 1010,962 1005,992 996,1021 981,1053',io='1037,720 1037,805 1033,881 1032,920 1027,962 1022,979 1013,1000 1003,1024 992,1041 981,1053'),
    (605,1):dict(oo='1129,780 1129,861 1128,907 1127,950 1124,988 1118,1022 1108,1048 1086,1081',oi='1115,780 1113,822 1111,865 1109,907 1107,926 1110,958 1110,992 1108,1022 1103,1048 1095,1065 1086,1081',mo='1115,780 1113,822 1111,865 1109,907 1107,926 1104,958 1099,992 1091,1026 1081,1060 1067,1094 1051,1124 1025,1154',mi='1055,780 1052,907 1051,941 1048,977 1048,1001 1046,1035 1042,1069 1037,1103 1030,1132 1025,1154',ii='1036,780 1034,844 1033,897 1032,929 1031,958 1029,988 1025,1018 1019,1043 1006,1077',io='1055,780 1052,907 1051,941 1048,977 1042,1001 1034,1024 1023,1048 1006,1077'),
    (615,1):dict(oo='1170,840 1168,882 1167,925 1166,967 1164,1010 1160,1052 1153,1086 1145,1116 1119,1158',oi='1149,840 1147,912 1145,967 1142,1008 1145,1035 1145,1069 1142,1099 1135,1125 1119,1158',mo='1149,840 1147,912 1145,967 1142,1008 1138,1040 1132,1074 1121,1108 1108,1141 1089,1175 1059,1216',mi='1096,840 1094,959 1092,1001 1089,1044 1088,1069 1085,1103 1080,1137 1074,1167 1066,1197 1059,1216',ii='1077,840 1075,893 1074,925 1074,967 1071,1010 1068,1048 1064,1078 1057,1103 1036,1154',io='1096,840 1094,959 1092,1001 1089,1044 1085,1065 1077,1091 1064,1114 1036,1154'),
    (427,0):dict(oo='1051,580 1050,622 1050,665 1051,707 1051,750 1050,784 1047,818 1043,852 1036,886 1025,920 1015,945 996,969',oi='1032,580 1031,644 1029,686 1029,729 1029,788 1032,818 1031,852 1027,886 1021,920 996,969',mo='1032,580 1031,644 1029,686 1029,729 1029,788 1025,818 1021,852 1015,886 1005,920 991,954 972,988 921,1036',mi='981,580 979,792 977,835 970,879 969,911 963,945 953,979 940,1009 921,1036',ii='976,580 974,622 974,665 973,707 972,741 971,784 968,818 964,852 957,881 947,911 928,945',io='981,580 979,792 977,835 970,879 964,898 953,920 928,945'),
    (462,1):dict(oo='1019,720 1018,762 1016,805 1013,847 1009,890 1002,928 994,962 983,996 960,1046',oi='1000,720 999,758 996,805 993,847 988,890 991,907 987,941 984,971 977,1000 960,1046',mo='1000,720 999,758 996,805 993,847 987,892 981,928 973,962 962,996 947,1030 928,1064 898,1112',mi='956,720 956,762 953,805 948,847 943,881 938,907 934,932 929,966 924,1000 919,1034 911,1072 898,1112'),
    (620,1):dict(oo='1044,840 1043,882 1042,925 1040,967 1038,1001 1034,1040 1027,1074 1019,1099 993,1137',oi='1024,840 1023,882 1021,925 1017,976 1013,1010 1014,1040 1012,1078 1006,1103 993,1137',mo='1024,840 1023,882 1021,925 1017,976 1013,1010 1008,1040 1002,1074 993,1108 979,1141 959,1171 925,1209',mi='970,840 970,882 967,925 964,967 960,1010 955,1052 953,1084 950,1112 945,1146 936,1180 925,1209'),
    (436,0):dict(oo='980,600 977,642 974,685 971,727 969,770 965,817 962,842 956,876 948,910 937,935 919,962',oi='948,600 948,685 947,732 946,770 944,829 945,838 942,863 939,897 932,927 919,962',mo='948,600 948,685 947,732 944,770 939,812 933,838 929,872 922,893 912,923 899,948 880,982 850,1020',mi='905,600 902,706 899,770 886,829 880,855 878,876 876,901 871,931 867,952 861,982 850,1020',ii='883,600 882,642 881,685 879,727 877,770 871,812 864,846 855,880 843,914 829,945',io='905,600 902,706 899,770 886,829 880,855 874,872 861,901 846,927 829,945'),
    (453,0):dict(oo='901,720 899,762 896,805 892,847 886,890 879,928 871,958 860,992 848,1026 828,1055',oi='877,720 876,762 874,805 872,847 867,877 866,924 862,958 856,992 845,1024 828,1055',mo='877,720 876,762 874,805 872,847 867,877 862,920 854,954 841,985 826,1021 807,1060 761,1120',mi='818,720 818,762 818,805 816,847 814,881 809,920 803,958 798,996 792,1034 782,1072 761,1120'),
    (604,0):dict(oo='809,740 808,782 805,825 801,867 798,910 794,944 786,978 776,1012 763,1041 748,1071',oi='780,740 779,804 778,867 776,910 778,940 776,974 769,1008 761,1037 748,1071',mo='780,740 779,804 778,867 776,910 769,940 761,974 750,1008 735,1041 716,1080 672,1150',mi='720,740 720,825 719,867 718,910 714,944 710,978 706,1012 701,1050 695,1088 672,1150'),
    (614,0):dict(oo='777,840 776,882 773,925 768,967 763,1001 758,1044 749,1078 741,1099 732,1116 720,1143',oi='749,840 749,925 748,967 745,1008 745,1040 743,1074 734,1103 720,1143',mo='749,840 749,925 748,967 745,1008 732,1044 724,1078 713,1112 698,1146 679,1180 650,1215',mi='693,840 693,882 693,925 693,976 691,1010 688,1044 683,1078 678,1112 673,1146 664,1180 650,1215'),
}
KNOTS = np.array([0,.1,.22,.35,.48,.6,.72,.83,.92,1]); K = len(KNOTS); L = 2*K+1          # where an edge has its points, from the row where the locks begin down to the tip
EDGES = (('oo','oi'),('mo','mi'),('ii','io')); BESIDE = np.tile(np.r_[np.ones(2*K),0],3); TOPS = np.tile(np.r_[np.exp(-(KNOTS/.45)**2),np.exp(-(KNOTS/.45)**2),0],3)
D1 = np.diff(np.eye(K),axis=0)/np.diff(KNOTS)[:,None]*.12; D2 = np.diff(np.eye(K),2,axis=0); D3 = np.diff(np.eye(K),3,axis=0); STIFF = D2.T@D2+3*D1.T@D1

def basis(u):
    """The points of a smooth curve as sums of its values at the knots."""
    u = np.asarray(u,float); s = np.minimum(u,0); u = np.clip(u,0,1); T = np.zeros((K,K))
    for k in range(K):
        a,b = max(k-1,0),min(k+1,K-1)
        if a==k or b==k: T[k,b] += 1/(KNOTS[b]-KNOTS[a]); T[k,a] -= 1/(KNOTS[b]-KNOTS[a])
        else: p,q = KNOTS[k]-KNOTS[a],KNOTS[b]-KNOTS[k]; v,w = q/(p+q),p/(p+q); T[k,k] += v/p-w/q; T[k,a] -= v/p; T[k,b] += w/q
    i = np.clip(np.searchsorted(KNOTS,u,'right')-1,0,K-2); h = KNOTS[i+1]-KNOTS[i]; t = (u-KNOTS[i])/h; r = np.arange(len(u)); B = np.zeros((len(u),K)); B[r,i] += 2*t**3-3*t**2+1; B[r,i+1] += -2*t**3+3*t**2
    return B+((t**3-2*t**2+t)*h)[:,None]*T[i]+((t**3-t**2)*h)[:,None]*T[i+1]+s[:,None]*T[0]

def parts(v): return [(v[s*L:s*L+K],v[s*L+K:s*L+2*K],v[s*L+2*K]) for s in range(3)]

# ---- reading

def begin(src, gaze, work):
    global D,AIM,SIDES,AT,TOP,ASIDE,SIDE
    settle.setup(src,work); D = settle.D; s = open(gaze).read(); s = s[s.index('const AIM'):s.index('let canvas')]; AIM = {int(a):(float(b),float(c)) for a,b,c in re.findall(r'(\d+): ?\[(-?[\d.]+), ?(-?[\d.]+)\]',s)}; ASIDE = [float(v) for v in re.search(r'ASIDE = \[([^\]]+)\]',s)[1].split(',')]; SIDE = float(re.search(r'SIDE = (\d+)',s)[1])
    SIDES = [(n,r) for n in sorted(AIM) for r in (0,1)]; AT = np.array([(AIM[n][0] if r else -AIM[n][0],AIM[n][1]) for n,r in SIDES]); E = np.array([np.mean([e['cy'] for e in D[str(n)]['eyes']]) for n,_ in SIDES]); TOP = []
    for p in AT: w = np.exp(-(((AT-p)/(6,5))**2).sum(1)/4)[:,None]; TOP.append(np.linalg.lstsq(np.c_[np.ones(len(AT)),AT-p]*w,E*w[:,0],rcond=None)[0][0]+92+2.4*max(0,-p[1]))          # a little below her ears, further down when she looks up
    TOP = np.array(TOP)

def look(k):
    """One side of a drawing: 1 line, 2 hair, 5 pony tail, 6 other dark, 7 skin of the head, 3 skin and cloth beside it, 0 nothing."""
    n,r = k; f = f'{settle.WORK}/side_{n}_{r}.npy'
    if os.path.exists(f): return np.load(f)
    t = tones(n); h = cut(n,'head'); own = cut(n,'tail')&~h&~cut(n,'neck'); dark = (t==1)|(t==2); q = np.where(dark&h,t,np.where(own,5,np.where(dark,6,np.where(t==0,0,np.where((t==3)&h,7,3))))).astype(np.uint8); q = q if r else q[:,::-1]; np.save(f,q); return q

def first():
    """The sides read by eye, and from them a first guess for all the others."""
    known = {}
    for k,edges in KEYS.items():
        i = SIDES.index(k); e = {a:np.array([p.split(',') for p in v.split()],float) for a,v in edges.items()}; near = AT[i,0]<-15; out = {}
        for a,b in EDGES:
            if a not in e: continue
            t = e[a][-1]; h = t[1]-TOP[i]; ys = TOP[i]+KNOTS*h
            for c in (a,b): v = e[c]; x = np.interp(ys,v[:,1],v[:,0]); up = ys<v[0,1]; x[up] = v[0,0]+(v[1,0]-v[0,0])/(v[1,1]-v[0,1])*(ys[up]-v[0,1]); x[-1] = t[0]; out[c] = x
            out[a[0]] = h
        if 'ii' not in e:              # there the short lock hides in the main one, or only its tip looks out
            out['i'] = (.62 if near else .66)*out['m']; m = basis(KNOTS*out['i']/out['m'])@out['mi']; g = np.zeros(K) if near else np.array([0,0,0,0,0,-1,-4,-8,-12,-16.]); out['ii'] = m+(5 if near else g); out['io'] = m+(15 if near else 16+g*np.linspace(0,1,K)); out['ii'][-1] = out['io'][-1] = m[-1]+(10 if near else -16)
        known[i] = np.concatenate([np.r_[out[a],out[b],out[a[0]]] for a,b in EDGES])
    Q = AT[list(known)]/(12,10); V = np.array(list(known.values())); n = len(Q); X = AT/(12,10); f = lambda a,b: -np.hypot(*(a[:,None]-b[None]).transpose(2,0,1)); A = np.block([[f(Q,Q)-.05*np.eye(n),np.c_[np.ones(n),Q]],[np.r_[np.ones((1,n)),Q.T],np.zeros((3,3))]])
    return np.c_[f(X,Q),np.ones(len(X)),X]@np.linalg.solve(A,np.r_[V,np.zeros((3,V.shape[1]))])

# ---- fitting

def see(job):
    """How far the lines of one side lie from the curves, as a change of the knots, and how sure that is. R: how far it looks."""
    i,v,R = job; far = AT[i,0]>6; q = look(SIDES[i]); y0 = TOP[i]; P = parts(v); dark = (q==1)|(q==2); out,sure = np.zeros_like(v),np.zeros_like(v); ys = np.arange(int(y0),int(y0+max(p[2] for p in P))+1,3); X = []
    for a,b,h in P: B = basis((ys-y0)/h); on = ys-y0<=h; X.append((np.where(on,B@a,np.nan),np.where(on,B@b,np.nan)))
    for s,(a,b,h) in enumerate(P):
        on = ys-y0<=h; B = basis((ys[on]-y0)/h)
        for e in (0,1):
            outer = (e==0)==(s<2); dx,w = np.zeros(on.sum()),np.zeros(on.sum())
            for j,y in enumerate(ys[on]):
                x = X[s][e][j]; hid = line = False
                if not 5<x<SIZE-6: continue
                for o in range(3):
                    if o==s or np.isnan(X[o][0][j]): continue
                    lo,hi = sorted((X[o][0][j],X[o][1][j]))
                    if lo-4<x<hi+4: hid = True; line |= min(abs(x-lo),abs(x-hi))<5
                a0,a1 = int(max(0,x-R)),int(min(SIZE-1,x+R)); row = dark[y,a0:a1+1]; c = np.flatnonzero(row[:-1]!=row[1:]); c = c[row[c]==outer]
                if not hid and len(c): k = c[np.argmin(abs(a0+c+1-x))]; o = q[y,a0+k+1 if outer else a0+k]; dx[j] = a0+k+1-x; w[j] = 0. if o==7 and far and s==2 and e==0 else 1. if o in (0,3,7) else .15          # the edge of her cheek is no edge of the lock behind it
                elif hid and line:
                    m = q[y,a0:a1+1]==1; c = np.flatnonzero(np.diff(np.r_[0,m.astype(np.int8),0])); c = [((g+f-1)/2,f-g) for g,f in zip(c[::2],c[1::2]) if 2<f-g<13 and g>0 and f<len(m) and q[y,a0+g-1]==2 and q[y,a0+f]==2]
                    if c: g = min(c,key=lambda g:abs(a0+g[0]-x)); dx[j] = a0+g[0]-x; w[j] = .35
            w = w/(1+(dx/(R*.5))**2)**1.5; N = B.T@(w[:,None]*B); g = s*L+e*K; out[g:g+K] = np.linalg.solve(N+.6*np.eye(K)+.4*STIFF,B.T@(w*dx)); sure[g:g+K] = np.diag(N)/(np.diag(N)+3)
        c = np.interp(.8,KNOTS,(a+b)/2); y = int(y0+.8*h); end = None; W = max(8,R*.7)
        while y<min(SIZE-10,y0+h+R*2.2):          # down the lock to its tip
            x0 = int(c-W); z = np.flatnonzero(np.diff(np.r_[0,dark[y,max(0,x0):int(c+W)+1].astype(np.int8),0]))
            if not len(z): break
            g = min(((max(0,x0)+g,max(0,x0)+f) for g,f in zip(z[::2],z[1::2])),key=lambda g:abs((g[0]+g[1])/2-c) if g[1]-g[0]<40 else 99); n = (g[0]+g[1]-1)/2; end = (y,g[1]-g[0]); W = max(6,W*.9); c = .5*c+.5*n+.5*(n-c if abs(n-c)<3 else 0); y += 1
        if end and end[1]<9: g = s*L+2*K; out[g] = np.clip(end[0]+1-(y0+h),-R*1.5,R*1.5); sure[g] = .6/(1+(out[g]/R)**2)
    return out,sure

def agree(V, C, sy=7., sp=6., rob=6.):
    """Every number as a smooth function of where the head points, without the drawings that stand out."""
    out = V.copy(); G = np.exp(-(((AT[:,None]-AT[None])/(sy,sp))**2).sum(-1)/2)
    for i in range(len(V)):
        near = np.flatnonzero(G[i]>.01); d = AT[near]-AT[i]; A = np.c_[np.ones(len(near)),d,d**2/60]; w = G[i,near][:,None]*(C[near]+.02); T = V[near]; ridge = np.diag([5e-7,.01,.01,.3,.3])[None]
        for _ in range(4): f = np.linalg.solve(np.einsum('nk,nc,nl->ckl',A,w,A)+ridge,np.einsum('nk,nc->ck',A,w*T)[...,None])[...,0]; w = G[i,near][:,None]*(C[near]+.02)/(1+((T-A@f.T)/rob)**2)
        out[i] = f[:,0]
    return out

def aside(d, c, rob=4.):
    """How far a whole side lies beside its place."""
    w = c*TOPS; o = np.zeros(len(d))
    for _ in range(6): q = w/(1+((d-o[:,None])/rob)**2)+1e-9; o = (q*d).sum(1)/q.sum(1)
    return o

LOOK = np.linspace(0,.93,22)
def shade(job):
    """How much of the main lock lies in shadow, from its inner edge on."""
    i,v = job; n,r = SIDES[i]; p = picture(n).astype(float)@[.11,.59,.3]; q = look(SIDES[i]); p = p if r else p[:,::-1]; mo,mi,h = parts(v)[1]; B = basis(LOOK); val,sure = [],[]
    for u,x0,x1 in zip(LOOK,B@mi,B@mo):
        y = int(TOP[i]+u*h); s = np.zeros(2)
        for z in range(y-4,min(y+5,SIZE-1)):
            x = np.arange(int(x0+6),int(x1-6)); x = x[(x>0)&(x<SIZE)]
            if len(x)<4: continue
            k = q[z,x]==2; d,l = (k&(p[z,x]<48)).astype(float),(k&(p[z,x]>=52)).astype(float)
            if d.sum()+l.sum()<.4*len(x): continue
            c = np.r_[0,np.cumsum(d-l)]; m = np.flatnonzero(c==c.max()).mean(); f = (x[0]+m-x0)/(x1-x0) if 0<m<len(x) else float(m>0); w = max(0,1-2.5*(d[int(m):].sum()+l[:int(m)].sum())/len(x)); s += (f*w,w)
        val.append(s[0]/max(s[1],1e-6)); sure.append(s[1]/9)
    w = np.array(sure); N = B.T@(w[:,None]*B); return np.linalg.solve(N+.02*np.eye(K)+.05*STIFF,B.T@(w*np.array(val))),np.diag(N)

def meet(i, x, outer):
    """How far the line of her head lies from the top of a lock."""
    q = look(SIDES[i]); y = int(TOP[i]); r = []; W = 27; a = int(x-W); near = 26 if outer or AT[i,0]<6 else 12
    for z in range(y-6,y+7,2):
        row = np.isin(q[z,a:a+2*W+1],(1,2)); c = np.flatnonzero(row[:-1]!=row[1:]); c = c[row[c]==outer]
        if len(c): k = c[np.argmin(abs(a+c+1-x))]; r += [a+k+1-x]*(q[z,a+k+1 if outer else a+k] in (0,3,7))
    m = float(np.median(r)) if len(r)>2 else 99; return m if abs(m)<near else 0.

def lit(i, v):
    """Where shadow turns into light in the real hair right above the main lock."""
    n,r = SIDES[i]; mo,mi,_ = parts(v)[1]; y = int(TOP[i]); p = picture(n).astype(float)@[.11,.59,.3]; p = p if r else p[:,::-1]; x = np.arange(int(mi[0])+7,int(mo[0])+12); q = look(SIDES[i])[y-5:y,x]==2; q = np.where(q,p[y-5:y,x],np.nan)
    d,l = (q<48).sum(0),(q>=52).sum(0); c = np.r_[0,np.cumsum(d-l)]; m = np.flatnonzero(c==c.max()).mean(); return None if (d+l).sum()<30 or d[int(m):].sum()+l[:int(m)].sum()>.2*(d+l).sum() else 0. if m<2 else (x[0]+m-mi[0]+2)/(mo[0]-mi[0])

# ---- the neck: two smooth sides, read in the same way

NECK = np.array([740,850,960,1060.]); ROW = np.arange(740,1061,6)

def skins(n):
    """Her face as one piece of skin, and all the rest of the skin of her head and neck."""
    d = D[str(n)]; mine = (cut(n,'head')|cut(n,'neck'))&~cut(n,'gone'); x,y = (int(np.mean([e[k] for e in d['eyes']])) for k in ('cx','cy')); s = (tones(n)==3)&mine; l = cv2.connectedComponents(s.astype(np.uint8),connectivity=4)[1]; q = l[y+60:y+150,x-50:x+50]; f = l==np.bincount(q[q>0]).argmax(); return f,s&~f

def hidden(v, i, rows):
    """Where the locks of one side lie on these rows."""
    for a,b,h in parts(v): e = [np.interp(rows,TOP[i]+KNOTS*h,x,left=np.nan,right=np.nan) for x in (a,b)]; yield np.minimum(*e),np.maximum(*e)

def edge(job):
    """The last skin of her neck on every row, with a line behind it that is no lock."""
    n,V = job; t = tones(n); face,rest = skins(n); s = (rest|((t==3)&cut(n,'neck')&~cut(n,'head')))[ROW]; t = t[ROW]; out = []
    for r in (0,1):
        i = SIDES.index((n,r)); T,M = (t,s) if r else (t[:,::-1],s[:,::-1]); b = np.zeros(len(ROW)); lie = [*hidden(V[i],i,ROW),*((SIZE-q,SIZE-p) for p,q in hidden(V[i^1],i^1,ROW))]
        for j in range(len(ROW)):
            e = np.flatnonzero(np.diff(np.r_[0,M[j].astype(np.int8),0]))
            for p,q in list(zip(e[::2],e[1::2]))[::-1]:
                if q-p<6 or not 690<q<920: continue
                w = int(np.argmax(np.r_[T[j,q:q+40]!=1,True]))
                if 3<=w<=18 and T[j,q+w]!=3 and not any(lo[j]-11<q<hi[j]+3 for lo,hi in lie): b[j] = q; break
        out.append(b)
    return out

def necks(V, pool):
    seen = np.array([b for p in pool.map(edge,[(n,V) for n in sorted(AIM)],chunksize=4) for b in p]); B = np.array([np.interp(ROW,NECK,e) for e in np.eye(4)]).T; ok = np.zeros(seen.shape,bool); S = np.diff(np.eye(4),2,axis=0); S = S.T@S
    for b,o in zip(seen,ok):           # only stretches that run evenly
        for j in range(len(b)-2): o[j:j+3] |= (b[j:j+3]>0).all() and np.abs(np.diff(b[j:j+3])).max()<4.5
    a,p = AT.T/[[30],[25]]; F = np.stack([a**0,a,p,a*a,a*p,p*p,a**3,a*a*p,a*p*p],-1); I,J = np.nonzero(ok); G = (B[J][:,:,None]*F[I][:,None]).reshape(len(I),-1); x = seen[I,J]-830; w = np.ones(len(I)); P = np.kron(np.eye(4),np.diag([.1,.5,.5,3,3,3,30,30,30]))+30*np.kron(S,np.eye(9))
    for q in (30,20,15,12,10,8)*3: c = np.linalg.solve(G.T@(w[:,None]*G)+P,G.T@(w*x)); w = 1/(1+((x-G@c)/q)**2)**2
    N = 830+np.einsum('nf,kf->nk',F,c.reshape(4,9))
    for R in (14,11,9,7,6,6):
        d,sure = np.zeros_like(N),np.zeros_like(N)
        for i in range(len(N)): e = np.where(ok[i],seen[i]-B@N[i],0); w = ok[i]/(1+(e/R)**2)**2; M = B.T@(w[:,None]*B); d[i] = np.linalg.solve(M+.3*np.eye(4)+2*S,B.T@(w*e)); sure[i] = np.diag(M)/(np.diag(M)+2)
        N = agree(N+d,sure,8,7,4)
    e = np.abs(seen-N@B.T)[ok]; print('neck',round(float(np.median(e)),2),len(e),flush=True); return N

def closed(v):
    """The short lock parts from the main one only towards its tip."""
    v = v.copy(); _,(_,mi,big),(_,io,small) = parts(v); io[:5] = np.maximum(io,basis(KNOTS*small/big)@mi+1)[:5]; return v

LAST = {(609,0):-16.}          # with no head beyond it, this one leans too much on the ones before: its locks hang where the film has them
def fit():
    V = first(); off = np.zeros(len(V)); even = lambda x: np.linalg.solve(np.eye(K)+.6*D3.T@D3,x.T).T; fade = np.exp(-(KNOTS/.22)**2)
    with ProcessPoolExecutor(min(4,os.cpu_count())) as pool:
        list(pool.map(look,SIDES,chunksize=6))
        for R in (26,22,18,14,11,9,7,6):
            d,c = (np.array(q) for q in zip(*pool.map(see,[(i,v,R) for i,v in enumerate(V)],chunksize=8))); off += aside(d,c); W = off[:,None]*BESIDE; new = agree(V+d-W,c,rob=max(3,R/3))+W; print(R,round(float(np.abs(new-V).mean()),2),round(float(np.average(np.abs(V+d-new),weights=c)),2),flush=True); V = new
        F,C = (np.array(q) for q in zip(*pool.map(shade,list(enumerate(V)),chunksize=8)))
    G = np.clip(even(agree(F,C,8,7,.12)),0,1.05); G += ((F[:,0]-G[:,0])*np.clip(C[:,0]/C[:,0].max()*2,0,1))[:,None]*np.exp(-(KNOTS/.2)**2); G = np.clip((G-.09)/.91,0,1)
    for i,v in enumerate(V):
        (oo,oi,_),(mo,mi,_),(ii,io,_) = P = [(even(a),even(b),h) for a,b,h in parts(v)]; far = AT[i,0]>6
        if far:                        # behind her cheek the short lock goes straight on
            for j in range(3,-1,-1): ii[j] = min(ii[j],ii[j+1]+1.5)
            io[:5] = np.maximum(io[:5],mi[:5]+1)
        for (hi,lo),big in (((oo,oi),0),((mo,mi),1),((io,ii),0)):          # every lock runs out in a point
            w,c = hi-lo,(hi+lo)/2; w[6:9] = np.maximum(w[6:9],(22,16,9) if big else (11,9,5.5)); w[-1] = 0; hi[:],lo[:] = c+w/2,c-w/2
        oi[KNOTS<.3] = np.minimum(oi,mo-1)[KNOTS<.3]; oo += meet(i,oo[0],True)*fade
        if AT[i,0]<22: s = meet(i,min(ii[0],mi[0]),False)*fade; ii += s; mi += s
        V[i] = np.concatenate([np.r_[a,b,h] for a,b,h in P])
    for i,v in enumerate(V):
        f = lit(i,v)
        if f is not None: G[i] = np.clip(G[i]+(f-G[i,0])*np.exp(-(KNOTS/.25)**2),0,1.1)
    with ProcessPoolExecutor(min(4,os.cpu_count())) as pool: N = necks(V,pool)
    for k,x in LAST.items(): i = SIDES.index(k); V[i] = np.concatenate([np.r_[a+x*(1-fade),b+x*(1-fade),h] for a,b,h in parts(V[i])])
    np.savez(f'{settle.WORK}/strands.npz',V=np.array([closed(v) for v in V]),F=G,N=N)

# ---- taking the old locks out

def rows(i, v):
    """All three locks of one side as one area without gaps, and as they are."""
    n,r = SIDES[i]; whole,own = np.zeros((SIZE,SIZE),np.uint8),np.zeros((SIZE,SIZE),np.uint8); P = parts(v); u = np.linspace(-.02,1,60); lo,hi = np.full(SIZE,1e9),np.full(SIZE,-1e9)
    for a,b,h in P:
        B = basis(u); y = TOP[i]+u*h; e = [B@a,B@b]; e = e if r else [SIZE-x for x in e]; cv2.fillPoly(own,[np.rint((np.vstack([np.c_[e[0],y],np.c_[e[1],y][::-1]])-.5)*16).astype(np.int32)],1,shift=4); z = np.arange(int(TOP[i])-4,int(TOP[i]+h)+1); x = [np.interp(z,y,q) for q in e]; lo[z] = np.minimum(lo[z],np.minimum(*x)); hi[z] = np.maximum(hi[z],np.maximum(*x))
    for y in np.flatnonzero(hi>lo): whole[y,int(max(0,round(lo[y]))):int(round(hi[y]))] = 1
    return whole>0,own>0

ball = lambda r: cv2.getStructuringElement(2,(2*r+1,2*r+1))
opened = lambda m,r: cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_OPEN,ball(r))>0
def bits(m): c,l,s,_ = cv2.connectedComponentsWithStats(m.astype(np.uint8),connectivity=8); return l,s
def nearest(known, *what): u,v = ndimage.distance_transform_edt(~known,return_distances=False,return_indices=True); return [w[u,v] for w in what]

def smooth(v): c = np.polyfit(NECK/100,v,3); return lambda y: np.polyval(c,np.minimum(y,1050)/100)
def text(p): q = np.rint(np.asarray(p)*UNIT).astype(int); return 'M'+' '.join(map(str,q[0]))+'l'+' '.join(f'{x},{y}' for x,y in np.diff(q,axis=0))+'z'

def layers(col, names, where, top, known=None):
    """What a part of a drawing is made of, as shapes from the back to the front; every one goes on under the ones on top of it, but not at the rim of a patch on a drawing whose colours are known."""
    c = np.bincount(col[where],minlength=len(names)); left = [int(k) for k in np.argsort(-c) if c[k]]; wide = grow(where,1); full = nearest(where if known is None else where|known,col)[0] if len(left) else col
    deep = wide if known is None else cv2.erode(np.pad(wide,1).astype(np.uint8),ball(4))[1:-1,1:-1]>0
    return [p for p in ([names[k],outline(wide&grow(full==k,2)&np.isin(full,left[j:])&(deep|(full==k)),top)] for j,k in enumerate(left)) if p[1]]

def beside(dark, x, way, far=8, wide=16, least=14, top=-99):
    """Old lines that run along something on one side of it; x is where it ends on every row. What goes, and what stays as ink so that nothing ends bluntly. An outline that crosses is not one of them."""
    a,w,v = (np.zeros(SIZE,int) for _ in range(3)); drop,ink = np.zeros_like(dark),np.zeros_like(dark); at = lambda y,i,j: np.s_[y,max(0,x[y]+i):x[y]+j] if way>0 else np.s_[y,max(0,x[y]-j+1):x[y]-i+1]
    for y in np.flatnonzero(x>0):
        q = dark[at(y,0,far+wide+2)]; q = q if way>0 else q[::-1]
        if q[:far].any(): i = int(q.argmax()); j = i+int(np.argmin(np.r_[q[i:],False])); a[y],w[y] = (i,j) if j-i<=wide and j<len(q) else (0,0)
    for y in np.flatnonzero(w): z = np.arange(max(0,y-5),min(SIZE,y+6)); z = z[w[z]>0]; v[y] = len(z)>5 and abs(np.polyfit(z,w[z],1)[0])<.3
    e = np.flatnonzero(np.diff(np.r_[0,v.astype(np.int8),0])); keep = w.astype(float); hit = np.zeros(SIZE,bool)
    for p,q in zip(e[::2],e[1::2]):
        if q-p<least: continue
        y = np.arange(p,q); f = np.maximum(1-(y-p)/((2.5*w[p]+6) if p<top+15 else 12),1-(q-1-y)/12).clip(0,1); keep[p:q] = cv2.GaussianBlur((w[p:q]*f*f*(3-2*f)).astype(np.float32)[None],(0,0),2)[0]; hit[p:q] = True
    for y in np.flatnonzero(w):
        if hit[y]: k = int(round(keep[y])); drop[at(y,k,w[y]+1)] = True; ink[at(y,-4,k)] = k>0
        elif a[y]<5: ink[at(y,-4,a[y])] = True
    return drop,ink

def slide(p, wide, step):
    """A closed outline evened out along its own length."""
    n = int(3*wide/step)+1; w = np.exp(-(np.arange(-n,n+1)*step/wide)**2/2); return np.stack([np.convolve(np.pad(v,n,mode='wrap'),w/w.sum(),'valid') for v in p.T],1) if len(p)>2*n else p

def outline(m, top, wide=2.):
    """A shape as smooth curves, with no trace of the pixels it was made on."""
    big = cv2.GaussianBlur(cv2.resize(m.astype(np.float32),None,fx=4,fy=4,interpolation=cv2.INTER_LINEAR),(0,0),2)>.5; out = ''
    for c in cv2.findContours(big.astype(np.uint8),cv2.RETR_CCOMP,cv2.CHAIN_APPROX_NONE)[0]:
        if len(c)<24: continue
        q = np.rint((cv2.approxPolyDP(slide((c[:,0]+.5)/4,wide,.27).astype(np.float32)[:,None],.12,True)[:,0]-(0,top))*UNIT).astype(int)
        if len(q)>3: out += 'M'+' '.join(map(str,q[0]))+'l'+' '.join(f'{x},{y}' for x,y in np.diff(q,axis=0))+'z'
    return out

def ironed(m, where, wide=5.):
    """A shape with its outline evened out there where it is asked for; thin strokes stay as thin as they are."""
    y0,y1 = (lambda v: (max(0,v[0]-20),v[-1]+20))(np.flatnonzero(where.any(1))) if where.any() else (0,0)
    if y1<=y0: return m
    part = m[y0:y1]; Z = 4; big = np.zeros((part.shape[0]*Z,SIZE*Z),np.uint8); much = cv2.GaussianBlur(where[y0:y1].astype(np.float32),(0,0),3); rings = []
    for c in cv2.findContours(cv2.resize(part.astype(np.uint8),None,fx=Z,fy=Z,interpolation=cv2.INTER_NEAREST),cv2.RETR_CCOMP,cv2.CHAIN_APPROX_NONE)[0]:
        p = (c[:,0]+.5)/Z; at = much[p[:,1].astype(int).clip(0,len(part)-1),p[:,0].astype(int)]
        if len(p)<140 and at.min()>.5: continue
        rings.append(np.rint((p+(slide(p,wide,1/Z)-p)*np.clip(at*1.3,0,1)[:,None])*Z-.5).astype(np.int32) if at.max()>.02 else c[:,0])
    if rings: cv2.fillPoly(big,rings,1)
    out = m.copy(); out[y0:y1] = cv2.resize(big.astype(np.float32),(SIZE,len(part)),interpolation=cv2.INTER_AREA)>.5; l,s = bits(out!=m); firm = opened(out!=m,1); return np.where(np.isin(l,np.unique(l[firm]))&(l>0),out,m)

RIM = 7.2          # how thick the outline of her face is
def tidy(head, want, face, ears, lines, inky, line, locks, ear):
    """Next to the locks her cheek and her ears get one even outline that runs on under the lock, and nothing dark stays there but that, thick hair, and what lies on her skin."""
    row = np.arange(SIZE)[:,None]; dark = head&np.isin(want,inky); flesh = head&~dark; by = np.zeros_like(head); over = by.copy()
    for m,t,front in locks: by |= grow(m,40)&(row>t-4); over |= m
    low = (row>ear+45); mass = opened(dark&~over,11); firm = opened(dark&~over,15); mass = (grow(mass,3)&dark)|mass; even = lambda m,q: cv2.GaussianBlur((m|(over&grow(m,12))).astype(np.float32),(0,0),q)>.5; mass = np.where(by,even(mass,4),even(np.where(low,firm,dark),6)|(grow(even(np.where(low,firm,dark),6),2)&dark&~low))&(dark|~over); skin,rim = np.zeros_like(head),np.zeros_like(head)
    l,s = bits(flesh); parts_ = [flesh&np.isin(l,np.unique(l[q&(l>0)])[[s[j,4]>250 for j in np.unique(l[q&(l>0)])]]) if (q&flesh).any() else np.zeros_like(head) for q in (face,ears)]
    for p in parts_:
        if not p.any(): continue
        p = np.pad(p,30); p = cv2.morphologyEx(p.astype(np.uint8),cv2.MORPH_CLOSE,ball(13))[30:-30,30:-30]>0; p = (cv2.GaussianBlur(p.astype(np.float32),(0,0),3)>.5)|(p&~by); p &= ~rim; skin |= p; rim |= (cv2.distanceTransform((~p).astype(np.uint8),2,5)<=RIM)&~skin&grow(lines,8)
    deep = cv2.distanceTransform(skin.astype(np.uint8),2,5); l,s = bits(dark&skin); lies = dark&skin&np.isin(l,np.unique(l[dark&(deep>7)])); q,s = bits(parts_[1]&~over); lies &= ~grow(np.isin(q,[j for j in range(1,len(s)) if s[j,4]<2600]),16)|grow(parts_[0],3); keep = np.where(by,rim|lies|(mass&~skin),dark&(mass|~low|skin|grow(rim,1))); out = np.where(by|low,keep|(flesh&(skin|~by))|(by&skin&(head|grow(flesh,14))),head); w = want.copy(); light = nearest(flesh,want)[0]; w[by&skin&~keep] = light[by&skin&~keep]; w[by&keep&rim] = line; w[by&keep&~rim&~dark] = nearest(dark,want)[0][by&keep&~rim&~dark]
    rest = mass&low&~grow(skin,2); w[rest&(cv2.distanceTransform((out|over|~low).astype(np.uint8),2,5)<RIM)] = line
    slit = by&~out&~over&(cv2.morphologyEx((rim|over|mass).astype(np.uint8),cv2.MORPH_CLOSE,ball(3))>0)&grow(rim,4); out |= slit; w[slit] = line; return out,w

SKIN,DIM = '#ffe1c7','#dda290'; LINE,DARK = settle.LINE,settle.DARK; WIDE,EDGE = 8,7.4          # the line at the side of the neck where the old one is looked for, and as it is drawn
def drifted(yaw,pitch): k = np.clip((pitch-ASIDE[2])/(ASIDE[3]-ASIDE[2]),0,1); return yaw*(ASIDE[0]+(ASIDE[1]-ASIDE[0])*k*k*(3-2*k))          # as in gaze.js: how far the clothes go to the side
HOME,SEAT = (587.,853.),985          # where the neck stands in the collar of the one set of clothes, and from which row down it always does: above it goes with her head
def big(m, least): l,s = bits(m); return np.isin(l,[j for j in range(1,len(s)) if s[j,4]>=least])
def pointed(m, body, rows):
    """Wisps on the outside that end as if cut with scissors run out in a point. m: her hair, body: all that is not background."""
    out = m.copy(); run = lambda r,q: (q-m[r,:q+1][::-1].argmin()+1,q+m[r,q:].argmin()-1)
    for y in range(*rows):
        lab,k = ndimage.label(m[y]&~body[y+1])
        for j in range(1,k+1):
            q = np.flatnonzero(lab==j); a,b = q[0],q[-1]; r,c = y,(a+b)/2; side = []
            if b-a>34 or body[y+1:y+9,a-4:b+5].any() or body[y,a-7:a].any() or body[y,b+1:b+8].any(): continue
            while r>rows[0]-90 and len(side)<110 and m[r,int(round(c))]:
                u,v = run(r,int(round(c)))
                if v-u>46: break
                side.append((r,u,v)); c = (u+v)/2; r -= 1
            wide = max(v-u+1 for _,u,v in side[4:15]) if len(side)>=24 else 0
            if wide<8: continue
            long = min(len(side)-4,int(4.5*wide))
            for i,(r,u,v) in enumerate(side[:long]): out[r,u:v+1] &= np.abs(np.arange(u,v+1)-(u+v)/2)<=max((v-u+1)/2*(i/long)**.75,.6)
    return out
CLOTH = ('#f8f8f4','#d0bcab','#c7c6cc','#f9f1df','#a5825c','#ceaa7b')
ROUGH = (70,71,72,73)          # their locks hang so differently that a good part of them lies beside the new ones
def lead(line, lock, way):
    """The jaw line led on under the lock before it, as wide as it was a little earlier: an outline that begins inside the line itself."""
    v,u = np.nonzero(line); k = int((u*way).argmax()); tip = np.array([u[k],v[k]],float); p = np.c_[u,v]-tip; p = p[np.hypot(*p.T)<95]; e = np.linalg.svd(p-p.mean(0),full_matrices=False)[2][0]; e = e if e@(p[np.hypot(*p.T)<20].mean(0)-p.mean(0))>0 else -e; o = np.array([-e[1],e[0]])
    s,h = p@e,p@o; at = np.arange(-86,1); c,w = (np.array([f(h[np.abs(s-a)<.6]) if (np.abs(s-a)<.6).any() else np.nan for a in at]) for f in (np.mean,lambda q: q.max()-q.min()+1)); ok = np.isfinite(c); fit = ok&(at<-16)
    if fit.sum()<40 or abs(e[1])>1.7*abs(e[0]): return          # up along the cheek it meets the hair by itself
    q = np.polyfit(at[fit],c[fit],2); half = float(np.clip(np.median(w[ok&(at<-45)]),4.5,WIDE+1))/2; run = np.arange(-60,80); mid = np.where(run<-6,np.polyval(q,run),np.polyval(q,-6)+np.polyval(np.polyder(q),-6)*(run+6)); e_ = np.clip((run+60)/34,0,1); e_ = e_*e_*(3-2*e_); own = lambda v: np.convolve(np.pad(np.interp(run,at[ok],v[ok]),8,mode='edge'),np.ones(17)/17,'valid'); mid = own(c)*(1-e_)+mid*e_; half = np.maximum(own(w)/2-1,.5)*(1-e_)+half*e_; xy = tip+run[:,None]*e+mid[:,None]*o
    deep = cv2.distanceTransform(lock.astype(np.uint8),2,5); i,j = np.rint(xy).astype(int).clip(0,SIZE-1).T; under = np.flatnonzero(deep[j,i]>11)
    return np.vstack([xy+half[:,None]*o,(xy-half[:,None]*o)[::-1]])[np.r_[:under[0]+1,2*len(xy)-1-under[0]:2*len(xy)]]+.5 if len(under) and under[0]>8 else None

def tapered(line, way):
    """What to take off the blunt upper end of a steep jaw line, on its outer side, so that it runs into the line of her cheek."""
    v,u = np.nonzero(line); k = int((u*way).argmax()); tip = np.array([u[k],v[k]],float); p = np.c_[u,v]-tip; p = p[np.hypot(*p.T)<45]; c = p.mean(0); e = np.linalg.svd(p-c,full_matrices=False)[2][0]; e = e if e[1]<0 else -e; o = np.array([-e[1],e[0]]); o = o if o[0]*way>0 else -o
    s,h = (p-c)@e,(p-c)@o; end = s.max(); at = np.arange(end-17,end+1); edge_ = np.array([h[np.abs(s-a)<1.2].max() for a in at]); edge_ = np.polyval(np.polyfit(at[:12],edge_[:12],1),at)+.8; inner = edge_-5*((at-at[0])/17)**1.5
    return np.vstack([tip+c+a*e+b*o for a,b in zip(at,inner)]+[tip+c+(end+4)*e+inner[-1]*o,tip+c+(end+4)*e+(edge_[-1]+6)*o,tip+c+at[0]*e+(edge_[0]+6)*o])+.5

LEAD = 14          # how far from the pony tail the line under the hair behind her ear begins
HEM = {(420,1): [(1020,755),(1000,775),(981,790),(962,803),(950,810)], (421,1): [(1031,733),(1001,760),(972,787),(958,798)],          # where too little of it is seen in the film to be led on by itself
       (435,0): [(400,745),(412,760),(425,774),(436,784),(450,795),(466,806),(478,813)], (436,0): [(390,748),(410,766),(426,783),(450,803),(473,818),(488,827)]}
def through(p, step=2.):
    """An even, smooth curve through points."""
    p = np.array(p,float); s = np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))]; u = np.arange(0,s[-1],step); return np.c_[PchipInterpolator(s,p[:,0])(u),PchipInterpolator(s,p[:,1])(u)],u

def hem(n, r):
    """The lower edge of the hair behind her ear in the film, from the pony tail down to where a lock or a loose wisp hides it, as a smooth curve that can be led on: its points for lengths along it, and the way out of the hair there. Nothing where it is not seen."""
    if AIM[n][0]*(1-2*r)<12: return
    if (n,r) in HEM: p,s = through(HEM[n,r]); g = np.gradient(p,axis=0); g /= np.hypot(*g.T)[:,None]; return p,np.c_[-g[:,1],g[:,0]]*np.sign(g[:,:1]),s-s[-1]+60
    f = (lambda m: m) if r else (lambda m: m[:,::-1]); t = f(tones(n)); i = SIDES.index((n,r)); y0 = int(TOP[i]); x0 = int(parts(np.load(f'{settle.WORK}/strands.npz')['V'][i])[0][0][:4].max()); v,u = np.mgrid[0:SIZE,0:SIZE]; bg = t==0
    ear = (t==3)&(u>=x0-30)&(v>=y0-190)&(v<y0+20); far = cv2.distanceTransform((~big(ear,250)).astype(np.uint8),2,5); b = cv2.GaussianBlur(bg.astype(np.float32),(0,0),3.5); way = np.degrees(np.arctan2(cv2.Sobel(b,cv2.CV_32F,0,1),cv2.Sobel(b,cv2.CV_32F,1,0)))
    m = bg&grow(~bg,1)&(way>18)&(way<80)&(far<150)&(u>=x0-12)&(v>=y0-120)&(v<y0+230); l,s = bits(grow(m,1))
    if len(s)<2: return
    j = max(range(1,len(s)),key=lambda j: np.hypot(s[j,2],s[j,3])-.3*far[(l==j)&m].min()); p = np.argwhere(m&(l==j))[:,::-1].astype(float); e = np.array([-s[j,2],s[j,3]],float); long = np.hypot(*e)
    if long<24: return
    e /= long; o = np.array([e[1],-e[0]]); c = p.mean(0); a,h = (p-c)@e,(p-c)@o; ok = (a>a.min()+4)&(a<a.max()-7)
    for _ in range(4): q = np.polyfit(a[ok],h[ok],2 if long>50 else 1); d = np.abs(h-np.polyval(q,a)); ok = (a>a.min()+4)&(a<a.max()-7)&(d<max(1.5,2.5*np.median(d[ok])))
    q0,q1 = a[ok].min(),a[ok].max(); s = np.arange(q0-6,q1+112,2.); bend = np.polyval(np.polyder(q),np.clip(s,q0,q1)); h = np.where(s<q1,np.polyval(q,s),np.polyval(q,q1)+np.polyval(np.polyder(q),q1)*(s-q1))-1
    at,out = c+s[:,None]*e+h[:,None]*o+.5,o-bend[:,None]*e; out /= np.hypot(*out.T)[:,None]
    if not r: at,out = np.c_[SIZE-at[:,0],at[:,1]],out*(-1,1)
    return at,out,s-q1

def nape(n, r, head, neck, lock, skin):
    """The hair behind her ear led on to her neck or in under the lock beside it, given the areas of the head as it is, of the neck, of the lock and of the skin above: colours to lay over her head, what of the head goes, and the same hair as it is under her neck."""
    e = hem(n,r)
    if e is None: return
    p,o,s = e; i,j = np.rint(p).astype(int).clip(0,SIZE-1).T; deep = lambda m: cv2.distanceTransform(m.astype(np.uint8),2,5)[j,i]; stop = np.flatnonzero((s>0)&((deep(neck)>14)|(deep(lock)>20))); k = int(stop[0])+1 if len(stop) else len(s); p,o,s = p[:k],o[:k],s[:k]
    strip = lambda a,b,k=slice(None): Polygon(np.r_[p[k]+a*o[k],(p[k]+b*o[k])[::-1]]).buffer(0); body,face = (scale(jaw.solid(head_.curves(outline(m,0))),1/UNIT,1/UNIT,origin=(0,0)) if m.any() else Polygon() for m in (neck,grow(skin,7)))
    hair,line = strip(-130,0).difference(head.buffer(-2)).union(strip(-45,0,(s>-42)&(s>s[0]+LEAD+1))).difference(face),strip(-7,0,s>s[0]+LEAD)
    return [[DARK,hair.difference(body)],[LINE,line.difference(body)]],strip(0,26),[[DARK,hair],[LINE,line]]

JOIN = {(419,1): (705,8.5), (420,1): (702,8), (421,1): (781,9), (422,1): (750,12), (423,1): (748,10), (424,1): (755,8), (425,1): (776,7), (430,0): (780,-4), (431,0): (770,-7), (432,0): (760,-9), (433,0): (740,-5), (435,0): (745,-4), (436,0): (713,-7), (437,0): (720,-8.5)}  # (drawing, side): (row where the line comes out from under her jaw, how far it moves there); the shift fades out over the next 110 px

def clear(n):
    """What one head is without its locks: colours to lay over them, and what of the drawing is head and neck then. over: on which side they fall before her face."""
    z = np.load(f'{settle.WORK}/strands.npz'); V,Q = z['V'],z['N']; d = D[str(n)]; top = d['top']; t = tones(n); away = cut(n,'gone'); h = cut(n,'head')&~away; k = cut(n,'neck')&~h&~away; whose = k.copy(); line = np.arange(SIZE)[:,None]; dark = ((t==1)|(t==2))&(h|k); ear = int(np.mean([e['cy'] for e in d['eyes']]))
    h |= k&(line<np.r_[[np.where(np.arange(SIZE)<SIZE//2,*(TOP[SIDES.index((n,r))]-20 for r in (0,1)))]]); k &= ~h
    names = sorted({settle.name(c) for c,_ in d['shapes']}|{LINE,DARK,SKIN,DIM}); code = {c:j for j,c in enumerate(names)}; col = np.array([0,*(code[settle.name(c)] for c,_ in d['shapes'])])[settle.area([p for _,p in d['shapes']],n)]; face,rest = skins(n); up = (k&face)[:ear+230].sum()>400; sides = [SIDES.index((n,r)) for r in (0,1)]
    # where the locks were
    top_ = {}; corner = set(); gone,void,near,bare,inks,above = (np.zeros_like(h) for _ in range(6)); over = []; low = 0
    for i in sides:
        whole = rows(i,V[i])[0]; below = line>=int(round(TOP[i])); meets = whole&face&below; behind = AT[i,0]>0 and meets.sum()>60; over.append(int(not behind)); hide = grow(whole,3)&below; near |= grow(whole,16)&below; above |= whole|np.roll(whole,-34,0)
        if behind: hide &= ~(grow(face,8)&(face|dark)); void |= hide&whole; low = max(low,int(np.flatnonzero(meets.any(1)).max())+25)
        else: deep = cv2.distanceTransform(whole.astype(np.uint8),2,5)*(line>TOP[i]+14); void |= hide&(deep>24); bare |= hide&(deep>9)
        edge_ = grow(whole,3)&below; has = edge_.any(1); lo,hi = np.where(has,edge_.argmax(1),0),np.where(has,SIZE-1-edge_[:,::-1].argmax(1),0)
        for m,q in ((hi+1,1),(lo-1,-1)) if not behind else (): drop,ink = beside(dark&~hide,m,q,least=45 if n in ROUGH else 14,top=int(TOP[i])); hide |= drop&below
        gone |= hide
    gone0 = gone.copy(); y = np.arange(700,1112); curve = [smooth(Q[i]) for i in sides]; x = [SIZE-curve[0](y),curve[1](y)]; disc = lambda p: (lambda m: (cv2.fillPoly(m,[np.rint((np.asarray(p)-.5)*16).astype(np.int32)],1,shift=4),m>0)[1])(np.zeros(h.shape,np.uint8)); inside = disc(np.vstack([np.c_[x[0],y],np.c_[x[1],y][::-1]]))
    # skin of the neck that belonged to the head, and crumbs of hair and skin that hang on nothing
    l,s = bits(rest&h&~gone); loose = np.zeros_like(h); ears = np.zeros_like(h); by = grow(rest&k,4)
    for j in range(1,len(s)):
        m = l==j
        if s[j,1]>ear+45 and ((by&m).any() or (m&inside).sum()>.8*s[j,4]): loose |= m
        elif s[j,4]>300 or s[j,1]+s[j,3]<ear+50: ears |= m
        else: gone |= m
    h &= ~(grow(loose,10)&(loose|dark)&~grow(face,9)&~grow(ears,9)&grow(inside,WIDE+4)&~above)
    if up:
        l,s = bits(((t==1)|(t==4))&(h|k)&~gone&cv2.erode(inside.astype(np.uint8),ball(14)).astype(bool)); q = [s[j,1]+s[j,3] for j in range(1,len(s)) if s[j,4]>60 and s[j,1]>ear+100]; low = min(960,max([low,*(v+12 for v in q)])); full = ndimage.binary_fill_holes(face|(dark&grow(face,9))); turn,edges,sure = [],[],{}
        for e,q in zip(x,(-1,1)):          # from which row on the outline of her chin has become the side of her neck
            u = np.array([(face[v].argmax() if q<0 else SIZE-1-face[v,::-1].argmax()) if face[v].any() else -99 for v in y],float); calm = (np.abs(np.r_[u[12:],[-99]*12]-u)<6)&(np.abs(u-e)<30); turn.append(int(y[0])+next((j for j in range(ear+110-int(y[0]) if ear+110>y[0] else 0,len(y)-30) if calm[j:j+18].all()),len(y))); edges.append(u+(q>0))
        h |= k&full&~gone&((line<low)|(grow(opened(k&full&~inside,3),4)&((line<np.where(np.arange(SIZE)<SIZE//2,*turn))|np.logical_or.reduce([q*(np.arange(SIZE)-u[v-700])>np.where(line<v+8,WIDE-4,WIDE+3) for u,v,q in zip(edges,turn,(-1,1)) if v-700<len(y)]))))
    l,s = bits(dark&(h|k)&~gone&~grow(opened(dark,5),2)&~grow(face,12)&grow(inside,12)&(line>ear+20)&~above); gone |= np.isin(l,[j for j in range(1,len(s)) if s[j,4]<130]); l,s = bits(dark&h&~gone); gone |= (l>0)&~np.isin(l,np.unique(l[~near]))
    lock = opened(dark&(h|k)&~gone,8); zone = grow(lock,12)&grow(rest&(k|loose),14)&~grow(face,10)&~grow(ears,3)&(line>ear+20)&~above; hair = cv2.GaussianBlur((dark&(h|k)).astype(np.float32),(0,0),4)>.5; h |= zone&hair&k; h &= ~(zone&~hair); brink = zone&hair&(cv2.distanceTransform(hair.astype(np.uint8),2,5)<8)
    l,s = bits((t==1)&k&~gone); q = np.unique(l[grow(h&(t==1)&(line>ear),2)&(l>0)]); q = [j for j in q if s[j,2]<90 and s[j,4]<900 and not any((np.abs(np.nonzero(l==j)[1]-e[(np.nonzero(l==j)[0]-700).clip(0,411)])<16).mean()>.3 for e in x)]; h |= np.isin(l,q)&(l>0)
    if up:
        for r,e,q in zip((0,1),x,(-1,1)):
            g_ = np.zeros(SIZE,int); g_[y] = (e-q*14).astype(int); g_[:ear+110] = 0; g_[low+20:] = 0; at = np.flatnonzero(beside((t==1)&(h|k),g_,q,24,13,20)[0].any(1))
            if not len(at) and (d['cut'].get('shade') or not low-40<turn[r]<low+20): continue
            top_[r] = at[0] if len(at) else turn[r]; corner |= set() if len(at) else {r}; own = (edges[r]-e)[top_[r]-700+2:top_[r]-700+18]; own = own[np.abs(own)<15]; far = 26 if len(at) else WIDE+3
            sure[r] = len(own)>8
            if len(own)>8 and (not len(at) or np.median(own)*q>0): e = x[r] = e+float(np.median(own))*np.exp(-(np.maximum(y-top_[r],0)/110)**2)
            for v in range(top_[r],low+20): b,wide = (far,WIDE) if len(at) or v>=turn[r]+8 else (WIDE-2,WIDE-4); j = int(e[v-700]-3*q); w = np.s_[v,max(0,j-b):j+1] if q<0 else np.s_[v,j:j+b+1]; h[w] &= t[w]==2; j += 3*q; h[np.s_[v,j-wide:j+1] if q<0 else np.s_[v,j:j+wide+1]] = False
        inside = disc(np.vstack([np.c_[x[0],y],np.c_[x[1],y][::-1]]))
    held = grow(face,9)|grow(ears,9)|ndimage.binary_fill_holes(face); under = line>np.where(np.arange(SIZE)<SIZE//2,*(TOP[i]-60 for i in sides)); crumb = h&~gone&~grow(opened(dark&h&~gone,9),4)&~held&under; crumb |= dark&h&~held&under&np.roll(under,60,0) if n in ROUGH else False; crumb &= ~above; gone |= crumb; l,s = bits(h&~gone)
    for j in range(1,len(s)):
        if s[j,1]>ear+60 and s[j,4]<900 and not (held&(l==j)).any(): gone |= l==j
    gone &= h|k; h &= ~gone; lay = np.where(h,1,0); lay,new = nearest(~gone,lay,col); void |= crumb|(bare&np.isin(nearest(~gone,t)[0],(0,1,2))); head = h|(gone&(lay==1)&~void)
    l,s = bits(~head); hole = np.isin(l,[j for j in range(1,len(s)) if s[j,4]<500]); want = np.where(gone,new,col); want[hole] = nearest(head,want)[0][hole]; head |= hole; gone |= hole
    want[brink&head] = code[LINE]; want[inks] = code[LINE]; head |= inks; gone |= inks
    if d.get('tail'): want[grow(away,7)&head&dark&~near] = code[LINE]
    inky = [j for c,j in code.items() if c in (LINE,DARK) or sum(int(c[k:k+2],16) for k in (1,3,5))<300]; ink = head&np.isin(want,inky); spot = (near|zone)&(line>np.where(np.arange(SIZE)<SIZE//2,*(TOP[i]-6 for i in sides)))&~grow(ears&(line<ear+20),6); l,s = bits(ink&spot&~opened(ink|above,2)); even = ironed(ink&(opened(ink|above,2)|~spot|np.isin(l,np.unique(l[grow(ink&~spot,1)&(l>0)]))),spot)
    more,less = even&~ink&grow(spot,8),ink&~even&grow(spot,8); base,lay = nearest(~less&~more&~gone&~(head&np.isin(want,inky)),want,head.astype(int)); want[more] = code[LINE]; want[less] = base[less]; head = (head|more)&~(less&(lay==0)); gone |= more|less
    fresh = head.copy(); old = want.copy(); head,want = tidy(head,want,face,ears,dark&~gone0,inky,code[LINE],[(rows(i,V[i])[0],int(TOP[i]),o) for i,o in zip(sides,over)],ear); hair = grow(above,8)&(line<np.where(np.arange(SIZE)<SIZE//2,*(TOP[i]-1 for i in sides)))&~head|np.logical_or.reduce([rows(i,V[i])[0]&(line<=TOP[i]) for i in sides]); hair &= fresh; head |= hair; want[hair] = old[hair]; gone |= (head!=fresh)|(want!=old)
    ring = gone&head; kinds = np.unique(want[ring]) if ring.any() else []
    if len(kinds): votes = np.array([cv2.GaussianBlur(((want==c)&head).astype(np.float32),(0,0),1.6) for c in kinds]); want[ring] = np.asarray(kinds)[votes[:,ring].argmax(0)]
    flesh = head&~np.isin(want,inky); l,s = bits(head); head &= ~np.isin(l,[j for j in range(1,len(s)) if s[j,1]>ear+40 and s[j,4]<3000 and not (ears&(l==j)).any()])
    l,s = bits(head&np.isin(want,inky)&~grow(opened(head&np.isin(want,inky),6),3)); far_ = [j for j in range(1,len(s)) if s[j,1]>ear+40 and s[j,4]<900 and not (grow(l==j,3)&(flesh|opened(head&np.isin(want,inky),6))).any()]; head &= ~np.isin(l,far_)
    # cloth that hung on the hair, and the thorns of line it leaves on the outside
    cloth = head&np.isin(want,[code[c] for c in CLOTH if c in code]); full = np.logical_or.reduce([rows(i,V[i])[0] for i in sides]); held_,seen = head.copy(),want.copy(); air = (t==0)&cut(n,'head')&~gone; l,s = bits(cloth); flesh = head&np.isin(want,(code[SKIN],code[DIM]))
    for j in range(1,len(s)):
        m = l==j; ring = grow(m,2)&~m
        if (ring&flesh).sum()>.06*ring.sum(): want[m] = nearest(flesh,want)[0][m]
        else: head &= ~m
    # up to the locks without a gap, and no dots on her cheek beside them
    solid = np.isin(want,inky); cap = np.roll(full,-6,0)&~full&grow(head&~air&solid,7); gap = cap&(~head|air); want[gap] = nearest(head&~air&solid,want)[0][gap]; head |= gap; air &= ~gap; l,s = bits(head&~air&np.isin(want,inky)&(line>ear+30)); by = grow(full,30)
    for j in range(1,len(s)):
        if s[j,4]<130 and (by&(l==j)).any():
            m = l==j; ring = grow(m,2)&~m
            if (ring&head&~np.isin(want,inky)).sum()>.85*ring.sum(): want[m] = nearest(flesh,want)[0][m]; gone |= grow(m,2)&head
    firm = head&~air; tip = pointed(firm&np.isin(want,inky),firm|full,(ear-40,int(max(TOP[i] for i in sides)))); cutoff = firm&np.isin(want,inky)&~tip; head &= ~cutoff&~(air&grow(cutoff,6)); firm &= head; rim = firm&grow(~(firm|full),5)&grow(cutoff,8)&np.isin(want,inky); want[rim] = code[LINE]
    hung = held_&~head&~grow(cutoff,9); body_ = head&~air|full; out_ = grow(~body_,2); l,s = bits(head&~air&np.isin(want,inky)&~opened(body_,5)&(grow(hung,40)|(grow(full|np.roll(full,-50,0),24)&(line>ear-40)&~grow(cutoff,9)))); thorn = np.isin(l,[j for j in range(1,len(s)) if s[j,4]<(400 if (grow(hung,40)&(l==j)).any() else 220) and (out_&(l==j)).any()]); head &= ~thorn&~(grow(thorn,9)&~opened(body_&~thorn,14)&np.isin(want,inky))
    rim = head&~air&grow(~(head&~air|full),5)&grow(hung,7)&np.isin(want,inky); want[rim] = code[LINE]; hung = (held_!=head)|(want!=seen)
    seen_ = np.logical_or.reduce([rows(i,V[i])[1] for i in sides]); l,s = bits(~(head&~air|seen_|inside)); pin = np.isin(l,[j for j in range(1,len(s)) if s[j,4]<120])&grow(full,12); pin = grow(pin,2)&(pin|full)&~(head&~air); want[pin] = nearest(head&~air,want)[0][pin]; head |= pin; air &= ~pin; gap |= pin
    # what is left of the old lock on the outer side of her jaw
    if up:
        pale = head&np.isin(want,[j for c,j in code.items() if c not in (SKIN,DIM) and int(c[1:3],16)>200 and int(c[1:3],16)>int(c[5:7],16)+40])&grow(inside,16)&(line>ear+100); want[pale] = code[DIM]
        want[head&np.isin(want,[j for c,j in code.items() if int(c[1:3],16)<80 and int(c[1:3],16)>int(c[5:7],16)])&grow(inside,16)&(line>ear+100)] = code[LINE]
    for r in top_:          # nor an outline of its own round that bit of neck which came with her head
        q = -1 if r==0 else 1
        for v in range(top_[r]+2,low+34): b = WIDE-4 if r in corner and v<top_[r]+8 else WIDE+2; j = int(x[r][v-700]); w = np.s_[v,j-b:j+4] if q<0 else np.s_[v,j-3:j+b+1]; head[w] &= ~np.isin(want[w],inky)
    dirt = head&~air&np.isin(want,inky)&~grow(opened(head&~air&~np.isin(want,inky),2),7)&~grow(ears,12)&(line>ear+30)&~inside
    for i,o in zip(sides,over):
        if o: head &= ~(dirt&grow(rows(i,V[i])[0],16)&(line>TOP[i]+2))
    # below the jaw line there is nothing but the neck, and the line itself runs on under the lock
    extra,blunt = [],[]
    if d['cut'].get('shade'):
        jaw_ = settle.area([d['shapes'][-1][1]],n)>0; band = np.zeros_like(h); hairy = grow(opened(head&~air&np.isin(want,[j for c,j in code.items() if j in inky and c!=LINE and int(c[1:3],16)<=int(c[5:7],16)]),4),9)
        for i,o,q in zip(sides,over,(-1,1)):
            if o: v,u = np.nonzero(jaw_); under_ = np.where(jaw_.any(0),SIZE-1-jaw_[::-1].argmax(0),0); head &= ~grow(head&~air&np.isin(want,inky)&~hairy&~grow(jaw_,3)&grow(inside,12)&grow(rows(i,V[i])[0],40)&(line>np.maximum(v[(u*q).argmax()]+12,under_)),2)
            got = lead(jaw_,rows(i,V[i])[0],q) if o else None
            if got is None:
                if o and AT[i,0]>5: got = tapered(jaw_,q); blunt.append(text(got-(0,top))); jaw_ = jaw_&~disc(got)
                continue
            extra.append(text(got-(0,top))); band |= disc(got)
        whole = jaw_|band; cols = whole.any(0); upto,down = np.where(cols,whole.argmax(0),SIZE),np.where(cols,SIZE-1-whole[::-1].argmax(0),SIZE); by = grow(band,11); low_ = (line>down)&(line<down+130)&grow(inside,16)&~hairy; fix = by&(line<upto)&head&np.isin(want,inky)&~hairy
        for i,o,q in zip(sides,over,(-1,1)):          # her cheek on the far side ends at the same line
            half = whole[:,::q].copy(); half[:,:(int(np.argmax(np.where(cols,down,-1)))*q)%SIZE] = False; has = half.any(1); end_ = np.where(has,SIZE-1-half[:,::-1].argmax(1),SIZE)[:,None]
            if AT[i,0]>5: head &= ~((np.arange(SIZE)>end_)[:,::q]&grow(rows(i,V[i])[0],16))
        head &= ~(low_|(by&(line>down)&~hairy)); want[fix] = nearest(head&~air&~by&np.isin(want,(code[SKIN],code[DIM])),want)[0][fix]; core = cv2.erode(whole.astype(np.uint8),ball(1))>0; want[core] = code[LINE]; band &= core; head |= band; air &= ~band
        full_ = head&~air|seen_|inside; shut = cv2.morphologyEx(np.pad(full_,9).astype(np.uint8),cv2.MORPH_CLOSE,ball(2))[9:-9,9:-9]>0; l,s = bits(~shut); shut |= np.isin(l,[j for j in range(1,len(s)) if s[j,4]<60]); nook = shut&~full_&grow(whole,7)&grow(full,7)&(line>ear+60); nook = grow(nook,2)&(nook|full)&~(head&~air); want[nook] = code[LINE]; head |= nook; air &= ~nook
    # on the outside all above the locks stays as it was drawn, the line of her hair and the short locks that come to a point there; only cloth seen between them turns into hair, never a part of her ear
    was = cut(n,'head'); kept = np.zeros_like(h); hairs = np.isin(col,[j for c,j in code.items() if j in inky or int(c[1:3],16)<int(c[5:7],16)-12 and int(c[1:3],16)<140])
    for i,q in zip(sides,(-1,1)):
        r = int(round(TOP[i])); w = rows(i,V[i])[0][r+2:r+42]; e = np.polyval(np.polyfit(np.arange(r+2,r+42),w.argmax(1) if q<0 else SIZE-1-w[:,::-1].argmax(1),1),np.arange(r-150,r))[:,None]; far = q*(np.arange(SIZE)-e); beyond = (far>14)&(far<60)
        if ((far>0)&(far<60)&(face|ears)[r-150:r])[90:].sum()<40 and ((t[r-150:r]==0)&beyond)[90:].sum()>.35*beyond[90:].sum(): kept[r-150:r] = far>-9
    l,s = bits(was&~hairs&(t>0)); crumb = np.isin(l,[j for j in range(1,len(s)) if s[j,4]<100 or not (ears|face)[l==j].mean()>.5]); tips = kept&whose&hairs; cloths = grow(kept&crumb,2)&kept&was; head = np.where(kept,was|tips,head); want = np.where(kept,col,want); want[cloths] = nearest(was&hairs&(t>0)&~cloths&(col!=code[LINE]),col)[0][cloths]; air &= ~kept; hung &= ~kept; gap &= ~kept
    # small holes in the hair and slits beside it, which nothing behind would ever fill
    shown = np.where(kept,was&(t>0)|tips|cloths,head&~air); tress = shown&np.isin(want,inky)|shown&hairs; l,s = bits(~(shown|seen_|inside)); pits = np.zeros_like(h); zone = (line>np.where(np.arange(SIZE)<SIZE//2,*(TOP[i]-150 for i in sides)))&(line<np.where(np.arange(SIZE)<SIZE//2,*(TOP[i]+10 for i in sides)))
    for j in range(1,len(s)):
        if s[j,4]<240 and (zone&(l==j)).any(): m = l==j; ring = grow(m,3)&shown; pits |= m if s[j,4]<60 or (ring&tress).sum()>.9*ring.sum() else False
    want[pits] = nearest(tress&(want!=code[LINE]),want)[0][pits]; head |= pits; air &= ~pits
    new = gone&(was|head)|(want!=col)&head|(head!=was); throat = cv2.erode(inside.astype(np.uint8),ball(10)).astype(bool)&~near
    if not d['cut'].get('shade'): new &= ~throat|grow(opened(new,3),3)          # single pixels along her chin
    new = grow(new,3); new = cv2.morphologyEx(np.pad(new,20).astype(np.uint8),cv2.MORPH_CLOSE,ball(9))[20:-20,20:-20]>0; new &= ~(grow(above,8)&(line<np.where(np.arange(SIZE)<SIZE//2,*(TOP[i]-1 for i in sides)))&~grow(big(head&~was,60),4)&~grow(hung,5)); l,s = bits(~new); new |= np.isin(l,[j for j in range(1,len(s)) if s[j,4]<400])|grow(gap,1); new = new&~kept|grow(cloths,1)|grow(tips,3)|grow(pits,2); patch = layers(want,names,new&head&~((t==0)&was&~gone&(want==col)),top,head&~air); shape = lambda m: jaw.solid(head_.curves(outline(m,top))) if m.any() and outline(m,top) else None; E = shape(new); W = shape(head&grow(new,8)); W = W.intersection(E) if W is not None and E is not None else None
    out = dict(patch=patch,over=over,jaw=extra,blunt=blunt,head=jaw.turn(d['cut']['head'],lambda g: (lambda g: g.union(W) if W is not None else g)(g.difference(E) if E is not None else g)))
    # the neck: skin all over between two lines, from under her head down to where the blouse closes; where the head brings the first bit of such a line, the rest goes on from there
    wide_ = [np.full(len(y),EDGE+1.),np.full(len(y),EDGE+1.)]
    if up:
        mark = head&~air&(want==code[LINE])
        for r,q in ((0,-1),(1,1)):
            found = []
            for v in range(ear+110,low+30) if top_.get(r,turn[r])!=turn[r] else ():
                c = int(x[r][v-700]); w = np.flatnonzero(mark[v,c-22:c+23])+c-22
                if not len(w): continue
                e = w[::-q]; n_ = int(np.argmax(np.r_[np.abs(np.diff(e))>1,True]))+1
                if n_<14: found.append((v,e[0]+(q>0),n_))
            if len(found)>6: v,u,n_ = np.array(found[-8:-3]).mean(0); fade = np.exp(-(np.maximum(y-v,0)/110)**2); n_ = np.clip(n_,6,11); wide_[r] = (EDGE+1)+(n_-EDGE-1)*fade; x[r] = x[r]+float(np.clip(u-(x[r][int(v)-700]+q*EDGE),*((-3,3) if sure.get(r) else (-14,14))))*fade
        inside = disc(np.vstack([np.c_[x[0],y],np.c_[x[1],y][::-1]]))
    known = inside&(t==3)&(k|loose|whose)&~gone&np.isin(col,(code[SKIN],code[DIM])); vote = lambda q: [cv2.GaussianBlur((known&(col==code[c])).astype(np.float32),(0,0),q) for c in (SKIN,DIM)]; pick = lambda v,least,other: np.where(v[0]+v[1]>least,np.where(v[0]>v[1],code[SKIN],code[DIM]),other); tone = pick(vote(5),.4,pick(vote(12),.01,nearest(known,col)[0])); skin = np.zeros_like(h); mid = int(x[0][0]+x[1][0])//2; strips = []
    film,seat,start = [e.copy() for e in x],[],[]
    for r,e,q in zip((0,1),x,(-1,1)):
        c = (e+q*EDGE/2).astype(int); r0 = next((j for j in range(int(930-y[0]),-1,-1) if head[y[j],c[j]-3:c[j]+4].all()),60); r0 = max(0,(top_[r]-int(y[0]) if r in top_ else r0)-(2 if r in corner else 14)); r0 = r0 if r in corner else next((j for j in range(r0,min(r0+15,len(y))) if head[y[j],int(e[j]+q*EDGE)]),r0); start.append(r0); seat.append(int(y[r0])+12)
    turned = np.clip(AIM[n][0]/SIDE,-1,1); seat += [max(int(SEAT-35*max(0,turned*(1-2*r))),seat[r]+80) for r in (0,1)]          # sooner on the near side, where the collar comes up
    for r,e in enumerate(film): w = np.clip((y-seat[r])/(seat[2+r]-seat[r]),0,1); home = HOME[r]+drifted(*AIM[n]); x[r] = e+w*w*(3-2*w)*(home+np.clip(.15*(e[-50]-home),-6,6)-e)
    for r,e,q in zip((0,1),x,(-1,1)):          # every line comes out from under something
        if (n,r) in JOIN: v,off_ = JOIN[n,r]; w = np.clip((y-v)/110,0,1); x[r] = e = e+off_*(1-w*w*(3-2*w))
        c = (e+q*EDGE/2).astype(int); start[r] = next((j for j in range(start[r],max(start[r]-130,-1),-1) if (head|seen_)[y[j],c[j]-4:c[j]+5].all()),start[r]) if r not in corner else start[r]
    inside = disc(np.vstack([np.c_[x[0],y],np.c_[x[1],y][::-1]])); u = film[0][:,None]+(np.arange(SIZE)-x[0][:,None])*((film[1]-film[0])/(x[1]-x[0]))[:,None]; under = np.where(head.any(0),SIZE-1-head[::-1].argmax(0),y[0]); w = np.clip((y[:,None]-under)/90,0,1); u = np.arange(SIZE)+(u-np.arange(SIZE))*w*w*(3-2*w); tone[y] = np.take_along_axis(tone[y],np.rint(u).astype(int).clip(0,SIZE-1),1)          # her shadow goes along
    for r,e,q in zip((0,1),x,(-1,1)):
        r0 = start[r]; bar = np.vstack([np.c_[e+q*(EDGE-wide_[r]),y][r0:],np.c_[e+q*EDGE,y][r0:][::-1]]); both = disc(bar)|seen_; web = (cv2.morphologyEx(np.pad(both,9).astype(np.uint8),cv2.MORPH_CLOSE,ball(1))[9:-9,9:-9]>0)&~both&grow(disc(bar),3); strips.append([LINE,text(bar-(0,top))])          # no slit of light where a lock falls close by
        l,s = bits(cv2.dilate(web.astype(np.uint8),np.ones((7,3)))); web &= np.isin(l,[j for j in range(1,len(s)) if s[j,3]>24]); web = grow(web,1)&~inside; strips += [[LINE,p] for p in [outline(web,top)] if p]
        half = np.s_[y[r0]:,:mid] if q<0 else np.s_[y[r0]:,mid:]; skin[half] = grow(inside,1)[half]
    skin |= (grow(opened(inside&k&(t==3),2),2)|((line>=y[min(start)])&~grow(t==0,12)))&grow(inside,1)          # under a lock too: her neck can move behind it
    for a,b in ((SKIN,DIM),(DIM,SKIN)):
        l,s = bits(skin&(tone==code[a])); tied = np.unique(l[grow(head&(want==code[a]),3)]); tone[np.isin(l,[j for j in range(1,len(s)) if s[j,4]<1500 and j not in tied])] = code[b]
    b = lambda m: cv2.GaussianBlur(m.astype(np.float32),(0,0),5); tone = np.where(b(skin&(tone==code[SKIN]))>=.5*b(skin),code[SKIN],code[DIM])
    if not d['cut'].get('shade'):          # no jaw line of its own: cut a little below the chin, through skin that is the same on both sides
        low = grow(head,6)&~head&throat&(((t==3)&(col==tone)&skin)|((t==1)&grow(head,3))); G = shape(low|(head&grow(low,6)&~grow(new,2)))
        if low.sum()>40 and G is not None: out['head'] = jaw.turn(out['head'],lambda g: g.union(G))
    line = np.arange(SIZE)[:,None]; under = []
    for r in (0,1):
        w = nape(n,r,translate(scale(jaw.solid(head_.curves(out['head'])),1/UNIT,1/UNIT,origin=(0,0)),0,top),(inside|disc(np.vstack([np.c_[x[r],y],np.c_[x[r]+(2*r-1)*EDGE,y][::-1]])))&(line>=y[start[r]]),rows(sides[r],V[sides[r]])[1],(t==3)&h)
        if w is None: continue
        put = lambda c,g: [c,''.join(text(np.array(q.exterior.coords)-(0,top)) for q in getattr(g,'geoms',[g]) if q.area>4)]; own = lambda g: scale(translate(g,0,-top),UNIT,UNIT,origin=(0,0)); plus,minus = own(unary_union([g for _,g in w[0]])),own(w[1])
        out['patch'] = out['patch']+[put(c,g) for c,g in w[0] if g.area>4]; out['head'] = jaw.turn(out['head'],lambda g: g.difference(minus).union(plus)); under += [put(c,g) for c,g in w[2]]
    out.update(neck=under+layers(tone,names,skin,top)+strips,seat=seat); out.update(pony(n,col,names) if not d.get('tail') else {}); return out

# ---- the pony tail: its sides and the gaps in it run in one sweep, and its ends go on behind the shoulder as they come

def sweep(x, good, wide=20):
    """One side of something that hangs, row by row: evened out where it is seen, straight on where it is not."""
    j = np.flatnonzero(good)
    if len(j)<25: return None
    w = np.exp(-(np.arange(-3*wide,3*wide+1)/wide)**2/2); y = np.arange(len(x)); a,b = j[0],j[-1]; run = lambda i: np.polyfit(i,x[i],1)[0]; up,down = np.clip([run(j[j<a+60]),run(j[j>b-60])],-.4,.4); v = np.interp(y,j,x[j]); v[:a] = x[a]+up*(y[:a]-a); v[b:] = x[j[-6:]].mean()+down*(y[b:]-j[-6:].mean())
    p = np.pad(v,3*wide,mode='reflect',reflect_type='odd'); return np.convolve(p,w/w.sum(),'valid')

def slope(v): return float(np.clip((v[-1]-v[-46])/45,-.4,.4))
def tip(a, da, b, db, y):
    """The end of a lock whose sides come down to the row y at a and b."""
    w = b-a; T = np.clip(2.1*w,50,150); u = np.linspace(0,1,26); c = (a+b)/2+(da+db)/2*T*u*(1-.35*u); h = w/2*(1-u**1.8); return Polygon(np.vstack([np.c_[c-h,y+T*u],np.c_[c+h,y+T*u][:-1][::-1]])).buffer(0)
def pony(n, col, names):
    d = D[str(n)]; top = d['top']; t = tones(n); g = cut(n,'gone')&(settle.area(d['rim'],n)>0); m = opened(g|grow(cut(n,'gone'),1)|(settle.area([p for _,p in d['behind']],n)>0 if d['behind'] else False),12); l,s = bits(m); m = np.isin(l,[j for j in range(1,len(s)) if s[j,4]>3000])
    cover = cut(n,'head')|cut(n,'neck'); m |= (cv2.morphologyEx(np.pad(m.astype(np.uint8),60),cv2.MORPH_CLOSE,ball(36))[60:-60,60:-60]>0)&cover; m = opened(m,12); l,s = bits(m); m = l==1+s[1:,4].argmax()
    cloth = t==4; cloth[:900] = False; l,s = bits(cloth); cloth = l==1+s[1:,4].argmax(); own = np.where(cloth.any(0),cloth.argmax(0),SIZE); own = cv2.erode(own.astype(np.float32)[None],np.ones((1,15)))[0]-12
    y0 = int(np.flatnonzero(m.any(1))[0]); END = 1200; Y = np.arange(y0,END); seen = lambda x,ok: ok&(Y<own[np.clip(x,0,SIZE-1).astype(int)]-0)
    row = m[y0:END]; ok = row.any(1); L,R = row.argmax(1),SIZE-row[:,::-1].argmax(1); sides = [sweep(L.astype(float),seen(L,ok)),sweep(R.astype(float),seen(R-1,ok))]; full = (np.arange(SIZE)>=L[:,None])&(np.arange(SIZE)<R[:,None])&ok[:,None]; low = np.maximum.accumulate(own<Y[:,None],0); holes = full&~row&~low; l,s = bits(holes); gaps = []
    for j in range(1,len(s)):
        if s[j,4]<700 or s[j,3]<70 or s[j,3]<2*s[j,2]: continue
        q = l==j; at = q.any(1); a,b = q.argmax(1),SIZE-q[:,::-1].argmax(1); a,b = sweep(a.astype(float),at,14),sweep(b.astype(float),at,14); first = int(np.flatnonzero(at)[0]); open_ = s[j,1]+s[j,3]>(own[s[j,0]:s[j,0]+s[j,2]].min()-y0-25)
        if a is None or b is None: continue
        a,b = a.copy(),b.copy(); k = np.arange(len(Y)); pinch = np.clip((k-first)/90,0,1)**.7*(1 if open_ else np.clip((s[j,1]+s[j,3]-k)/90,0,1)**.7); c,w = (a+b)/2,np.maximum(b-a,0)/2*pinch; on = np.flatnonzero((w>.6)&(k>=first)&(open_|(k<s[j,1]+s[j,3]))); gaps.append((c-w,c+w,on))
    ring = lambda a,b,on: np.vstack([np.c_[a,Y+.5][on],np.c_[b,Y+.5][on][::-1]]); rings = [ring(*sides,np.arange(len(Y)))]+[ring(a,b,on) for a,b,on in gaps if len(on)>20]; thin = lambda p: p[np.unique(np.r_[np.arange(0,len(p),4),len(p)//2-1,len(p)//2,len(p)-1])]; body = Polygon(thin(rings[0])).buffer(0).difference(unary_union([Polygon(thin(p)).buffer(0) for p in rings[1:]]))
    at = [(sides[0][-1],slope(sides[0])),*(q for a,b,on in sorted((q for q in gaps if len(q[2])>20 and q[2][-1]==len(Y)-1),key=lambda q:q[0][-1]) for q in ((a[-1],slope(a)),(b[-1],slope(b)))),(sides[1][-1],slope(sides[1]))]
    body = unary_union([body,*(tip(*p,*q,END-.5) for p,q in zip(at[::2],at[1::2]) if q[0]-p[0]>5)]); rings = [np.array(r.coords) for q in getattr(body,'geoms',[body]) if q.area>40 for r in (q.exterior,*q.interiors)]; gone = ''.join(text(p-(0,top)) for p in rings)
    out = np.zeros((SIZE,SIZE),np.uint8); cv2.fillPoly(out,[np.rint((p-.5)*16).astype(np.int32) for p in rings],1,shift=4); out = out>0; END = int(np.flatnonzero(out.any(1))[-1])+1
    # inside: no blots and no ragged rim, and down behind the shoulder what lies above it
    l,s = bits(~g); g2 = g|np.isin(l,[j for j in range(1,len(s)) if s[j,4]<80]); inner = cv2.distanceTransform(g2.astype(np.uint8),2,5)
    ink = names.index(LINE); sound = m&g&(np.arange(SIZE)[:,None]<own); black = sound&(col==ink); deep = cv2.distanceTransform(np.pad(out,1).astype(np.uint8),2,5)[1:-1,1:-1]; l,s = bits(black&(deep<17)); rag = np.isin(l,np.unique(l[black&(deep<6)]))&(l>0); rag |= black&(inner<13); sound &= ~rag&~grow(opened(black,4),2); label = np.where(sound,col,-1)
    for c in np.unique(label[sound]):
        l,s = bits(label==c); sound &= ~np.isin(l,[j for j in range(1,len(s)) if s[j,4]<(150 if c==ink else 260)])
    label = nearest(sound,col)[0]; label = np.where(sound|(grow(sound,9)&(label!=ink)),label,names.index(DARK)); start = own.astype(int)-1
    for v in range(860,END):
        e = np.flatnonzero(np.diff(np.r_[0,out[v].astype(np.int8),0]))
        for a,b in zip(e[::2],e[1::2]):
            u = np.arange(a,b); u = u[v>start[u]]
            if len(u):          # the same share of the way across the lock as four rows higher up
                q = np.flatnonzero(np.diff(np.r_[0,out[v-1].astype(np.int8),0])); q = [(p,r) for p,r in zip(q[::2],q[1::2]) if p<b and r>a]; p,r = max(q,key=lambda k:min(k[1],b)-max(k[0],a)) if q else (a,b); p,r = (p,r) if abs(p-a)<4 and abs(r-b)<4 else (a,b); label[v,u] = label[v-1,(p+(u-a+.5)/(b-a)*(r-p)).astype(int).clip(0,SIZE-1)] if v>860 else label[v,u]
    share = np.stack([cv2.blur(((label==c)&out).astype(np.float32),(1,15)) for c in range(len(names))]); even = share.argmax(0); low = out&(np.arange(SIZE)[:,None]>start-12)&(share.max(0)>0); label = np.where(low,even,label)          # no comb where the rows were carried on unevenly
    return dict(gone=gone,behind=layers(label,names,grow(out,3)&(~g|rag|(label!=col)),top))

def cuts():
    with ProcessPoolExecutor(min(4,os.cpu_count())) as p: json.dump(dict(zip(D,p.map(clear,map(int,D),chunksize=4))),open(f'{settle.WORK}/cuts.json','w'))

def lean(d, keep):
    """The shapes of a drawing without what no layer ever shows."""
    keep = prep(keep); out = []
    for c,p in d['shapes']:
        p = [q for q in re.findall('M[^M]*',p) if keep.intersects(Polygon(np.vstack(head_.curves(q)[0])).buffer(0) if len(head_.curves(q)[0])>2 else Point(head_.curves(q)[0][0]))]
        if p: out.append([c,''.join(p)])
    return out

def chin(d, c):
    """The head ends along the outer edge of the jaw line that jaw.py has drawn, not along the pixels it was cut by."""
    if not d['cut'].get('shade'): return
    own = jaw.solid(head_.curves(d['shapes'][-1][1])); off = unary_union([jaw.solid(head_.curves(p)) for p in c.get('blunt',[])]); pen = jaw.turn(d['shapes'][-1][1],lambda g: g.difference(off)) if c.get('blunt') else d['shapes'][-1][1]
    line = unary_union([jaw.solid(head_.curves(p)) for p in (pen,*c.get('jaw',[]))]); under = jaw.solid(head_.curves(d['cut']['shade'])); under = under.intersection(translate(under,0,8*UNIT)).difference(line)
    def trim(g): low = g.intersection(under); return g.difference(low.difference(low.buffer(-1.7*UNIT).buffer(2*UNIT))).union(line)
    c['head'] = jaw.turn(c['head'],trim); c['patch'] = c['patch']+[[LINE,p] for p in (pen,*c.get('jaw',[]))]

# Where a short lock of the fringe meets the long one beside her cheek some pictures were torn: there the short lock, the skin behind it and the line of her cheek are drawn by hand.
# bare: nothing of the head is left; skin: skin in the shade; line: her cheek; wisp: a lock between its outer and its inner edge, from the root down to the tip; a colour: a crumb or a hole gone over with it; pen: a finer line.
LIGHT = '#ffe1c7'
HAND = {72: [(LINE,[(880.5,680),(885,669),(892.4,669),(892.4,680)]), (LINE,[(872.8,794),(871.2,802),(869,808),(867.5,811.5),(866.9,816),(872,816),(874.5,800)]), ('bare',[(789,872),(800,864),(835,838),(860,815),(880,803),(895,803),(895,965),(780,965)]), ('#ffe1c7',[(602,698),(615,698),(615,708),(602,708)]), ('skin',[(881,684),(878.1,693.1),(863.8,716.6),(860,725),(866.9,733.8),(876.2,733.8),(877.8,702.5)]), ('wisp',[(874.4,677.5),(870.6,687.5),(866.6,698.1),(857.5,715),(840.6,742.5)],[(884.4,677.5),(881.2,686.9),(877.2,695.6),(863.8,716.6),(840.6,742.5)])],
    73: [('bare',[(783,876),(800,862),(830,838),(856,812),(875,803),(890,803),(890,970),(775,970)])],
    422: [(DIM,[(881,767.5),(891.8,767.5),(893.9,759),(895.6,751.5),(894.5,747.5),(891,745),(881,762)])],
    423: [(DIM,[(878,770),(887.1,770),(889.6,762),(891.2,756),(892.3,751.2),(886,757),(880,762.3),(878.5,764)])],
    421: [(DIM,[(872,783),(886.5,783),(884,798),(872,798)])],
    420: [('#ffe1c7',[(965,650),(984,650),(987,687),(960,687)])],
    425: [(DIM,[(872.3,792),(875.8,792),(876.2,790.5),(877.4,783.6),(876.5,782.3),(873,784)]), ('#3b4051',[(1034,612),(1060,606),(1052,626),(1042,645),(1038,643),(1034,623)]), ('pen',[(1062.5,596),(1058,611),(1051,628),(1042,646),(1037.5,660)])],
    427: [('bare',[(376,474),(381.4,474),(381.6,488),(376,488)]), ('bare',[(378,522),(382.6,522),(383,533),(378,533)]), ('bare',[(384,560),(387.5,560),(387.8,570),(384,570)])],
    614: [('bare',[(600,812),(624,812),(622.5,830),(618,851),(600,851)]), ('line',[(612,817),(612.6,810),(613.2,806)])],
    428: [('bare',[(364.6,538),(366.8,548),(369.6,560),(373.6,573),(378,585),(383,597),(388,608),(393,618),(370,618),(355,560),(355,538)]), ('#ffe1c7',[(932,646),(937.4,646),(937.4,652.4),(932,652.4)])],
    71: [('hem',[(921,783),(905,797),(890,813),(876,829),(871,834.5)])],
    424: [(DIM,[(880.4,763),(880.2,764.5),(885,767),(889.3,767),(890.9,759.8),(892.6,753),(887,757.5)]), (DIM,[(874.5,778),(877,778),(877,782),(874.5,782)]), ('hem',[(923,802),(897,820),(871.5,838)])],
    430: [(DIM,[(563.2,802),(568,802),(567.5,799),(565,788),(562,779),(561.5,778.6),(560.2,780.5),(561.2,791)])],
    432: [(DIM,[(523.4,617),(526,618),(529,628),(529,689),(518,689),(519,650),(521.5,630)]), (DIM,[(553,785),(562.5,785),(561.5,781),(558,775),(554,769),(549.8,757),(548.4,759.5),(549.5,768),(551.7,778.7)])],
    431: [(DIM,[(556.4,793),(564,793),(563.5,788),(562,782),(560,775),(557.8,768.4),(555.5,767),(553.3,767.8),(554,778),(555.3,788)]), ('hem',[(513,803),(537,815),(552,827),(558,832)])],
    433: [(DIM,[(566.6,806),(580,806),(580,817),(570.3,817)]), (DIM,[(546.3,749.2),(548.5,747.6),(553,752),(553,755),(547.7,755)]), ('hem',[(420,747),(433,759),(446,770),(456,778)])],
    434: [(DARK,[(544,776),(547.7,776),(551.2,790),(554,801),(554,806),(546,806)]), (LINE,[(543,748),(548,748.5),(551,758),(553.8,767),(556.6,777),(559.6,786),(555,786),(546,768)]), (DARK,[(532,830),(539,830),(543,850),(534,850)]), ('hem',[(428,761),(439,770),(455,785),(463,791)])],
    429: [(DARK,[(486.5,874),(491,874),(493.5,887),(488.5,887)])],
    468: [(DARK,[(899,879),(903,879),(901,900),(897,900)])],
    470: [(LINE,[(867,896),(871,896),(870.5,915),(869,930),(862.5,930),(863,915)]), (LINE,[(882,922),(886,922),(891,934),(890,942),(881.5,938)]), ('bare',[(869,876),(874,876),(873,887),(868.5,887)])],
    646: [('#3b4051',[(908,749),(953,696),(957.8,696),(956.6,720),(955.6,735),(955.2,757.5),(908,757.5)]), (LINE,[(885.2,643),(888,643),(887.5,654),(887,670),(885.7,682),(882.9,700),(879.5,720),(877.6,720),(880.6,700),(883.4,682),(884.6,668)])],
    436: [('bare',[(548,815),(555,815),(560,836),(550,836)])],
    437: [('bare',[(556,812),(561,812),(565,830),(558,830)])],
    438: [('bare',[(564,811),(570,811),(576,843),(567,843)])],
    435: [(LINE,[(552,750),(554.9,751),(555.3,758),(556.2,770),(558.2,778),(561,787),(555,787)]), ('#ffe1c7',[(449,654),(464,654),(466,704),(443,704),(443,680),(449,678)])],
    446: [(LINE,[(568,878),(569.5,878),(573.1,897),(573.1,900),(567,900)])],
    456: [(DARK,[(565.5,824),(573,834),(574.6,880),(577.6,944),(576,949),(568,900)])],
    467: [(DARK,[(870,825),(868,860),(863.5,941),(861.8,939),(863.6,880),(865.5,830)])],
    461: [('bare',[(386.4,664),(390,676),(395,688),(401,699),(408,709),(413.6,716),(414.4,737),(405,737),(380,700),(378,664)]), ('#3b4051',[(1037.2,604.8),(1041.2,616),(1042.8,636),(1042.4,660),(1040,680),(1036.4,696),(1035.6,672),(1035.6,640),(1036.4,616)]), ('bare',[(950.6,752.5),(956.9,752.5),(958.1,782.2),(944.1,782.2)]), ('skin',[(956.2,743.8),(949.4,758.8),(938.8,774.4),(936.2,780.6),(941.6,788.4),(947.5,771.2),(951.2,752.5)]), ('line',[(922.2,830),(931.6,808.8),(940.9,790),(947.5,771.2),(951.2,752.5)]), ('wisp',[(950,727.5),(946.9,743.1),(941.2,758.8),(933.1,772.8),(921.2,789.1)],[(961.9,727.5),(956.2,743.8),(949.4,758.8),(938.8,774.4),(921.2,789.1)])],
    462: [('bare',[(936.2,770.6),(946.9,770.6),(946.9,810),(922.5,810),(927.5,795.3)]), ('skin',[(946.9,726.6),(940,743.8),(929.1,764.1),(926.2,769.4),(929.1,780.6),(931.9,782.5),(937.8,767.2),(942.2,750)]), ('line',[(915.9,817.2),(924.4,798.4),(931.6,782.8),(937.8,767.2),(942.2,750)]), ('wisp',[(940.9,709.4),(936.6,728.8),(929.4,750.6),(920.3,771.9),(904.7,794.4)],[(954.1,709.4),(946.9,726.6),(940,743.8),(929.1,764.1),(905,793.8)])],
    464: [('bare',[(463.8,745.6),(466.9,748.8),(479.4,789.4),(486.9,811.9),(463.8,811.9)]), ('line',[(503.8,847.2),(490,820.6),(479.4,794.1),(470.6,767.5),(462.5,745)])],
    602: [(LINE,[(583,775),(590.5,775),(591,798),(586,800)])],
    603: [('#222838',[(1125,690),(1136,688),(1134,710),(1124,711)])],
    606: [('pen',[(1168,742),(1160,754),(1154.5,762),(1149.5,769.5),(1145.3,780)])],
    410: [(LINE,[(880,826),(883.5,826),(883,845),(881,869),(874,869),(874,852),(877,838)])],
    411: [(LINE,[(835.4,650),(842.5,650),(841.6,665),(832.2,665)])],
    412: [(LINE,[(840,646),(849,646),(847.6,660),(839.2,660)])],
    607: [('pen',[(1201,741),(1188,760),(1175.5,776.5),(1165,786),(1159,796)])],
    608: [('#3b4051',[(735,803.5),(743.6,803.5),(743.6,819),(735,819)]), (LINE,[(738.2,799),(742.6,799),(742,819),(738.4,819)])],
    609: [(DIM,[(650.5,792.3),(646,795.8),(641,800.8),(635,805.5),(630,811.5),(625.5,818.5),(622.3,826),(621,833),(632,833),(642,815),(653,800)])],
    612: [(DIM,[(618,858),(620,845),(622,835),(627,825),(633,814),(638.5,805.5),(641,803.7),(641,818),(634,828),(626,845),(622,858)]), (LINE,[(617.8,858),(619.8,845),(622.5,835),(627,825),(633,814),(639.5,804.5),(634,800),(625,811),(617.5,823),(613.5,838),(610.5,857)])],
    613: [(DIM,[(635,809.3),(629.7,815.3),(625.8,821.5),(622.8,828.5),(620.9,835),(632,835),(636,815)])],
    626: [(LIGHT,[(809.6,856),(810.4,840),(811.3,826),(824,826),(824,829),(820.5,834),(817,841),(813.5,848),(810.5,856)]), (DIM,[(829.5,840),(829.5,832),(826,836),(822,842),(818,850),(814,857),(811,863),(811,866),(829.5,866)]), (LINE,[(850,821.4),(842,823.3),(834,824.3),(828,825.5),(823.5,828),(820.5,832.5),(817,839.5),(813.5,846.5),(809,854),(807,862),(811,864),(814.5,856.5),(818.5,849.5),(822.5,842),(826.5,836.5),(830.5,833.5),(838,831.5),(850,828.5)])],
    627: [(LIGHT,[(811.8,844),(812.2,836),(813,822),(822,822),(821,825),(818,831),(815,837),(812,844)]), (DIM,[(829.6,829),(826,830),(823,833),(819,839),(815.5,845),(812.5,851),(829.6,851)]), (LINE,[(836,818.6),(828,820),(824,821.6),(820.5,826),(817.5,832),(814.5,837.5),(810.5,843),(808,850),(812.5,852),(815.5,845.5),(819.3,839),(823,833.5),(826.3,830),(830.5,828.3),(836,827)])],
    628: [(LIGHT,[(814.8,835),(815.3,828),(816,818),(822.5,818.5),(819.5,823),(817,828),(814.8,835)]), (DIM,[(829.6,824),(826,826),(823,829),(820,833.5),(817.5,839),(829.6,839)]), (LINE,[(838,812.6),(831,813.2),(826,815.2),(822.3,818.8),(819,823.6),(816.3,829),(813.5,834),(812,840),(817.3,840),(820,833),(823,828.3),(826,825.4),(830.3,823.4),(838,821)])],
    629: [(LIGHT,[(820.3,809),(825.5,809),(822.5,812.5),(820.4,816.5)]), (DIM,[(832.4,815),(830,815.6),(827,817.5),(824.6,820.5),(824,824),(832,824)]), (LINE,[(842,805.8),(834,806.2),(829,807.3),(825,809.6),(822.3,812.8),(819.5,817),(819,822),(824.3,821.5),(826.5,817.7),(830,815.2),(833.5,814.3),(842,813.5)])],
    615: [('#3b4051',[(629.4,806),(639,806),(639,836.5),(629.4,836.5)]), ('pen',[(628,793),(628,812),(628.3,836),(628.7,862)])],
    616: [('#222838',[(558,838),(582,838),(582,873),(558,873)])],
    620: [(LINE,[(421,757),(431.5,762.5),(431.5,815),(427,805),(423,783)]), ('wisp',[(515,833.1),(519.1,851.9),(523.8,869.1),(532.8,886.2),(545.3,903.4)],[(496.9,833.1),(506.2,849.4),(516.2,867.5),(528.8,886.2),(545.3,903.4)])],
    621: [('bare',[(388,800),(396.9,800),(396.9,832),(388,832)]), ('skin',[(931.9,842.5),(920,863.8),(904.1,888.8),(896.2,901.9),(898.8,916.2),(911.9,900.6),(923.1,882.5),(930.6,863.8)]), ('line',[(887.5,936.2),(897.8,917.5),(911.9,900.6),(923.1,882.5),(929.4,863.8)]), ('wisp',[(918.8,826.2),(915,843.4),(909.7,862.2),(899.4,885.6),(876.6,921.6)],[(938.4,826.2),(931.2,843.4),(920,863.8),(904.1,888.8),(876.6,921.6)])],
    622: [('bare',[(1002.5,760),(996,771),(985.5,787.5),(966.5,814.5),(985,816),(1012,790),(1012,760)]), ('pen',[(1001.5,755),(996.5,765),(982,787),(964.5,812.5)])],
    625: [('bare',[(382.6,868.1),(384.5,869.7),(390.4,888.4),(399.8,909.4),(415.1,931.9),(404.5,933.8),(384.5,915)]), ('line',[(437.6,956.2),(416.4,933.8),(399.8,909.4),(390.4,888.4),(383.6,866.6)])],
    631: [(LINE,[(743.4,753),(750.4,753),(750.2,779),(742.4,779)]), ('skin',[(744.4,757.2),(743.9,756.2),(738.2,772.5),(727,800.6),(720.8,816.2),(723.9,838.1),(740,838.1),(744,781.9),(743.2,779.5)]), ('wisp',[(724.5,753.8),(720.1,778.8),(712,808.4),(703.6,833.4),(693.2,855.3)],[(743.9,753.8),(738.2,772.5),(727,800.6),(713.9,828.8),(693.2,855.3)])],
    648: [(LINE,[(400,687),(411,710.5),(411,728),(407,722),(403,706)]), ('bare',[(941.9,783.1),(948.8,783.1),(951.9,833.8),(926.2,833.8),(931.2,822.2)]), ('bare',[(479.4,760),(483.8,760),(502.5,811.2),(486.9,820.6),(480,792.5)]), ('skin',[(950.9,758.1),(942.2,773.8),(930.6,794.1),(926.2,802.5),(930,811.9),(935,811.9),(940,794.1),(942.5,776.9)]), ('skin',[(485.6,749.4),(496.9,767.5),(510,787.8),(514.4,797.2),(511.2,811.9),(505.6,808.1),(491.9,778.4),(483.8,756.6)]), ('line',[(918.8,847.2),(927.5,829.4),(935,811.9),(940,794.1),(942.5,776.9)]), ('line',[(522.5,847.2),(509.7,823.8),(500.3,800.3),(491.6,778.4),(483.8,756.6)]), ('wisp',[(941.9,757.5),(939.4,765.9),(935.6,775.3),(925.9,795.6),(907.8,823.1)],[(951.2,757.5),(947.2,765.9),(942.2,774.4),(930.6,794.1),(907.8,823.1)]), ('wisp',[(493.8,733.1),(498.1,748.8),(504.4,767.5),(515,789.4),(529.7,810.6)],[(476.9,733.1),(485.6,749.4),(496.9,767.5),(510,787.8),(529.7,810.6)])],
    650: [('bare',[(988.8,771.9),(993.1,771.9),(993.8,828.1),(971.9,828.1),(981.2,803.1)]), ('line',[(945.9,866.2),(959.1,840.6),(972.5,814.1),(983.1,789.1),(991.2,768.1)]), ('wisp',[(990,765.6),(984.4,776.6),(977.5,783.8),(969.1,790.6)],[(992.5,771.9),(986.9,780.6),(979.4,786.9),(969.1,790.6)])],
    651: [(DARK,[(569,842),(584,855),(584.6,885),(582,943),(578,951)]), ('bare',[(1002.5,765),(1006.2,768.1),(1006.2,821.9),(987.5,821.9)]), ('line',[(966.9,856.2),(981.6,829.1),(992.5,802.5),(1000.6,775.9),(1005.9,755)])]}
# The strand on its own beside a front lock, from her inner line to her outer one: from which row on it is filled, how far what was there before is cleared towards the lock, down to which row it shines and how wide.
STRAND = {(70,0): ([(354.5,470),(350.5,487),(346.5,503),(343.8,522),(342.4,542),(342,562),(344.5,582),(356,615)],[(334.6,475),(333,495),(332.8,520),(334,542),(337,564),(342.5,585),(356,615)],479,7,503,7.5,4),
    (71,0): ([(343.5,480),(339.3,498),(336.4,518),(334.3,540),(333.3,562),(335,585),(347.7,622)],[(324.5,478),(322.6,500),(322.3,520),(323,542),(325.5,564),(330.5,586),(347.7,622)],493,7,510,5.5,3),
    (421,0): ([(368.5,420),(360.5,440),(353,460),(349,480),(347.3,500),(347.3,516),(348.8,532)],[(347,420),(344.3,438),(343,460),(343,485),(344.8,508),(348.8,532)],455,3),
    (422,0): ([(368,420),(359.5,440),(352,460),(346.5,480),(344,500),(343.8,518),(345.6,537)],[(347,420),(343.5,440),(340.6,460),(339.4,482),(340.4,505),(345.6,537)],450,3),
    (423,0): ([(372,420),(363.5,440),(356.5,460),(351,480),(348.8,500),(348.5,522),(351,550)],[(349,420),(345.5,440),(343,460),(342,482),(343,505),(346,528),(351,550)],445,3),
    (424,0): ([(370.5,430),(362.5,450),(356.5,475),(353.5,500),(353.5,530),(358.8,568)],[(353.5,430),(347.8,455),(345.5,480),(346.5,510),(351,540),(358.8,568)],440,6,450,4.5,3),
    (425,0): ([(377.5,425),(371.5,442),(364.5,462),(359.5,482),(356.5,505),(355.5,535),(361,572)],[(357,420),(353,440),(349.7,460),(348.3,482),(348.8,508),(352.5,540),(361,572)],435,6,461,6.3,4),
    (426,0): ([(385,415),(376.5,440),(368.5,462),(363,484),(359.8,508),(358.5,540),(363.5,573)],[(360,420),(355.5,440),(352.2,460),(350.8,484),(351.6,512),(355.5,542),(363.5,573)],436,3,465,6.5,4),
    (427,0): ([(385,430),(376,456),(369.3,480),(365.3,505),(363.3,538),(367.5,574)],[(360,430),(355.8,458),(354.4,485),(355.2,512),(359,542),(367.5,574)],450,3,464,5,3),
    (430,1): ([(1051,436),(1057,462),(1061.5,485),(1063.5,510),(1063,538),(1061.5,562)],[(1068,425),(1071.5,450),(1073,478),(1072,505),(1068.5,535),(1061.5,562)],452,2),
    (431,1): ([(1054,425),(1061,447),(1068,468),(1072.5,490),(1075,515),(1075.3,538),(1073,559)],[(1075,420),(1080,450),(1081.2,480),(1081.3,505),(1079,532),(1073,559)],440,3),
    (432,1): ([(1063,420),(1070,440),(1077,462),(1082.5,485),(1085.5,508),(1086.5,530),(1085,548)],[(1082,420),(1088.5,445),(1091.5,475),(1092,500),(1090,525),(1085,548)],436,3),
    (433,1): ([(1060.5,418),(1069,438),(1076.5,460),(1081.5,482),(1084,503),(1085,520),(1084,538)],[(1079,420),(1084.5,440),(1088.5,462),(1089.7,485),(1088.5,510),(1084,538)],446,3),
    (434,1): ([(1062.5,420),(1070.8,440),(1077,460),(1080.7,480),(1081.6,502),(1081,520),(1080,536)],[(1078.8,420),(1082.7,440),(1085.2,460),(1085.8,482),(1084.8,503),(1080,536)],446,5),
    (435,1): ([(1062.5,420),(1069.2,440),(1074.6,460),(1077.8,480),(1078.6,500),(1078,516),(1076.8,532)],[(1077.8,420),(1080.8,440),(1082.8,460),(1082.6,480),(1081,502),(1076.8,532)],450,5),
    (619,1): ([(1084,655),(1085.5,690),(1083.5,735),(1079,770),(1073,800),(1064,828)],[(1090,626),(1095,652),(1099,690),(1098.5,730),(1092.5,768),(1081,802),(1064,828)],643,None,715,5,3),
    (620,0): ([(421,705),(419.5,735),(420.5,760),(423.5,787),(429,814)],[(403.4,700),(405.8,740),(410,765),(418,791),(429,814)],745,0),
    (621,0): ([(381.5,700),(378.8,725),(378,750),(379.8,780),(387,815)],[(362.6,700),(364.5,730),(368.5,757),(375.5,785),(387,815)],702,5),
    (622,0): ([(342.5,700),(339.5,725),(338.8,750),(339.6,780),(345,818)],[(322.4,700),(324,725),(328,752),(334.5,780),(345,818)],735,4),
    (648,0): ([(398.5,640),(398.5,665),(400.5,688),(403.5,708),(408,727)],[(383.3,640),(385.5,662),(390,685),(397,706),(408,727)],680,0),
    (648,1): ([(1037,600),(1042.5,622),(1045,650),(1044.5,675),(1039.5,700),(1033,720),(1030,745)],[(1042,608),(1049,625),(1055,652),(1054.5,680),(1048.5,705),(1040,726),(1030,745)],616,None)}
# Where dark hair fills the gap between her neck and a lock: down to which row it goes on behind the lock together with her neck, so that no gap opens when the two move apart.
BACK = {(456,0): 949, (457,0): 951, (651,0): 953, (650,0): 950, (645,1): 940, (646,1): 940, (466,1): 938, (467,1): 938, (622,1): 946, (623,1): 956}
def backed(d, c, r, low):
    v = max((np.asarray(v,float)/UNIT+(0,d['top']) for k,p in c['neck'] if settle.name(k)==LINE for v in head_.curves(p) if (np.mean(np.asarray(v,float)[:,0])/UNIT>720)==r),key=lambda v: np.ptp(v[:,1])); h = len(v)//2; a,b = v[:h],v[h:][::-1]
    y = np.arange(min(max(a[0,1],b[0,1])+2,low-44),low,4.); x = (np.interp(y,a[:,1],a[:,0])+np.interp(y,b[:,1],b[:,0]))/2; return [['#222838',text(np.r_[np.c_[x,y],np.c_[x+(34 if r else -34),y][::-1]]-(8*(2*r-1),d['top']))]]
def stroke(p, *half):          # a line as wide as told at its start, in the middle and at its end
    u = np.linspace(0,1,len(p)); w = np.interp(u,(0,.3,.7,1),(half[0],half[1],half[1],half[2])); return unary_union([Polygon(np.r_[Point(p[i]).buffer(w[i]).exterior.coords,Point(p[i+1]).buffer(w[i+1]).exterior.coords]).convex_hull for i in range(len(p)-1)])
def by_hand(n, d, c):
    for r in (0,1):
        if (n,r) in BACK: c['neck'] = backed(d,c,r,BACK[n,r])+c['neck']
    top,out,add,off = d['top'],[],[],[]
    def curve(p): p = np.array(p,float); s = np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))]; u = np.linspace(0,s[-1],40); return np.c_[PchipInterpolator(s,p[:,0])(u),PchipInterpolator(s,p[:,1])(u)]
    def put(color, g): out.append([color,''.join(text(np.array(q.exterior.coords)-(0,top)) for q in getattr(g,'geoms',[g]) if q.area>1)]); add.append(g)
    for what,*p in sorted(HAND.get(n,[]),key=lambda e: ['bare','#','skin','line','pen','hem','wisp'].index('#' if e[0][0]=='#' else e[0])):
        if what[0]=='#': put(what,Polygon(p[0]).buffer(0))
        if what=='bare': off.append(Polygon(p[0]))
        if what=='skin': put(DIM,Polygon(p[0]).buffer(0))
        if what in ('line','pen','hem'): put(LINE,LineString(curve(p[0])).buffer({'line':3.1,'pen':2.5,'hem':3.9}[what]))
        if what=='wisp':
            a,b = map(curve,p); up = lambda q: q[:1]+(q[:1]-q[3:4])*(12/np.hypot(*(q[0]-q[3]))); g = Polygon(np.r_[a,b[::-1]]).buffer(0); put(LINE,g); put('#3b4051',Polygon(np.r_[up(a),a,b[::-1],up(b)]).buffer(0).buffer(-2.7).intersection(Polygon([(0,a[0,1]-2),(1440,b[0,1]-2),(1440,2000),(0,2000)])))
    for r in (0,1):
        if (n,r) not in STRAND: continue
        a,b,y,room,*lit = STRAND[n,r]; a,b = curve(a),curve(b); side = 2*r-1; k = [np.interp(y+7,a[:,1],a[:,0]),np.interp(y-7,b[:,1],b[:,0])]; low = Polygon([(k[0]-side*40,y+7),(k[0],y+7),(k[1],y-7),(k[1]+side*40,y-7),(k[1]+side*40,SIZE),(k[0]-side*40,SIZE)])
        put('#3b4051',Polygon(np.r_[a,b[::-1]]).buffer(0).intersection(low))
        if lit: k = np.array([(np.interp(v,b[:,1],b[:,0]),v) for v in np.linspace(y-9,lit[0],24)]); w = np.interp(np.linspace(0,1,24),(0,.85,1),(*lit[1:],.4)); put('#6b7188',Polygon(np.r_[k-(2*side,0),(k-np.c_[side*(2.6+w),0*w])[::-1]]).buffer(0))
        put(LINE,stroke(a,.4,2.3,1.1)); put(LINE,stroke(b,1,2.6,1.1))
        if room is not None: off.append(Polygon(np.r_[a-(side*room,0),b[-1:]+(0,14),(b+(side*18,0))[::-1]]).buffer(0).intersection(low))
    if not out and not off: return
    own = lambda g: scale(translate(g,0,-top),UNIT,UNIT,origin=(0,0)); plus,minus = own(unary_union(add)),own(unary_union(off))
    c['head'] = jaw.turn(c['head'],lambda g: g.difference(minus).union(plus)); c['patch'] = c['patch']+out

def slim(job):
    k,d,c = job; chin(d,c); by_hand(int(k),d,c)
    c['head'] = jaw.turn(c['head'],lambda g: unary_union([g,*(q for e in getattr(g,'geoms',[g]) for q in map(Polygon,e.interiors) if q.area<60*UNIT**2)]))          # slits too thin to be seen in the pixels the head was cut by
    d['shapes'] = lean(d,jaw.solid([v for q in (c['head'],c.get('gone','')) if q for v in head_.curves(q)]).buffer(6*UNIT)) if k!=str(settle.DATA['body']['of']) else d['shapes']; return d['shapes'],c

# The clothes are the same in every picture now, so what shows where their hand-drawn and their traced part meet is gone over once: the cloth beside a line, then the line itself.
# Colour, width, centre line; then the strips of cloth: colour, line, from and to which row, how far to its left and right.
SEWN = [('#121319',6.6,[(700,951.4),(665,952.7),(635,954.1),(605,957),(590,959.7),(578,963),(569,967),(563,973),(559,984),(556,996),(551.5,1013),(546,1036),(539,1062),(535,1082),(533.1,1102),(531.5,1120),(529.7,1140),(528.8,1160),(528.6,1180),(529,1197)]),
    ('#301d16',7.1,[(891.5,989.3),(908,1000.5),(924,1014),(940,1028.5),(960,1047),(980,1066.5),(1000,1083),(1020,1096),(1040,1105.8),(1060,1114),(1080,1122.8),(1100,1131.8),(1124,1141.5),(1140,1148)]),
    ('#301d16',6.6,[(700,951.4),(740,951.1),(785,952),(830,952),(845,953.2),(860,956.1),(870,959),(878,963.2),(885.3,970.3),(890.2,983),(894,998),(898,1016),(901.2,1036),(904.6,1058),(907,1080),(907.8,1100),(907,1120),(905.4,1140),(902.4,1160),(899,1181),(896.3,1200)]),
    ('#281210',4.8,[(577.5,986.0),(579.1,990.7),(580.9,995.1),(583.8,1001.8),(588.1,1009.2),(593.7,1016.2),(600.2,1022.8),(607.3,1029.1),(614.7,1034.9),(622.1,1040.4),(629.5,1045.6),(637.0,1050.5),(644.7,1055.2),(652.6,1059.6),(660.9,1064.0),(669.2,1068.6),(677.3,1073.5),(685.0,1079.1),(691.8,1085.6),(697.2,1093.1),(701.7,1101.3),(705.3,1110.0),(707.9,1119.0)]),
    ('#281210',4.8,[(872.3,975.5),(870.4,980.1),(868.3,984.3),(864.6,990.8),(858.3,999.1),(850.7,1006.9),(842.7,1014.1),(834.6,1020.8),(826.3,1027.1),(817.8,1033.1),(809.0,1038.8),(799.9,1044.4),(790.5,1049.9),(781.0,1055.3),(771.4,1060.5),(762.0,1065.4),(752.6,1070.3),(743.6,1075.9),(735.1,1082.7),(727.9,1091.2),(722.7,1100.7),(719.4,1110.7),(715.1,1121.0)])]
CLOTHS = [('#c7c6cc',0,960,990,-20,0),('#c7c6cc',0,985,1117,-10,0),('#d0bcab',1,993,1069,0,8),('#c7c6cc',2,962.5,1056,0,7),('#d0bcab',2,1010,1164,-5.4,0),
    ('#c7c6cc',3,980,1003,0,5.4),('#f8f8f4',3,999,1111,0,5.4),('#c7c6cc',3,1107.2,1121,0,5.4),('#c7c6cc',4,970,1008,-5.4,0),('#f8f8f4',4,1004,1112,-5.4,0),('#c7c6cc',4,1108.6,1123,-5.4,0)]
SHADE = ('#d0bcab',[(527.6,1068),(532,1068),(526,1128),(520.6,1128),(520,1107),(521.2,1097)])
TUCKED = {0:(571,-1),2:(876,1)}          # from its end to here the edge of the collar runs behind her neck
curve = lambda p: (lambda s: (lambda u: np.c_[PchipInterpolator(s,p[:,0])(u),PchipInterpolator(s,p[:,1])(u)])(np.linspace(0,s[-1],150)))(np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))])
LINES = [curve(np.array(p,float)) for _,_,p in SEWN]; LINES[3:] = [savgol_filter(p,31,3,axis=0) for p in LINES[3:]]
def beyond(k, a, b): p = LINES[k]; w = SEWN[k][1]/2; p = p[(p[:,0]>a)&(p[:,1]<b)]; d = np.gradient(p,axis=0); n = np.c_[d[:,1],-d[:,0]]/np.hypot(*d.T)[:,None]; return Polygon(np.r_[p+n*(w-1),(p+n*(w+4))[::-1]]).buffer(0)
def leaf(k, top, q): p = LINES[k]; return unary_union([Polygon(np.r_[top,p[:12]]).buffer(0),Polygon(np.r_[p,p[::-1]+[q,-6]]).buffer(0),LineString(p[:-6]).buffer(2.2,cap_style=2)])
AWAY = unary_union([leaf(3,[(604,1003),(604,950),(561,950),(561,969),(565,967),(569.3,966),(571,977)],6.5),leaf(4,[(845,988),(845,944),(876.5,944),(876.5,967),(874,972)],-6.5),beyond(2,845,991),beyond(1,892,1110)])          # what a drawn line takes the place of: the tips of the collar down to its opening, and the dark rim of the hair that hung there
def sewn(body):
    lines = LINES; out = [[SHADE[0],text(np.array(SHADE[1])-body['step'])]]; behind = []; tucked = lambda k,p: (p[:,0]-TUCKED[k][0])*TUCKED[k][1]<0
    for c,k,a,b,l,r in CLOTHS:
        p = lines[k]; d = np.gradient(p,axis=0); n = np.c_[-d[:,1],d[:,0]]/np.hypot(*d.T)[:,None]; w = (p[:,1]>=a)&(p[:,1]<=b)
        t = tucked(k,p) if k in TUCKED else np.zeros(len(p),bool)
        for u,to in ((w&t,behind),(w&~t,out)):
            if u.sum()>1: e = [c,text(np.r_[(p+n*l)[u],(p+n*r)[u][::-1]]-body['step'])]; to.append(trimmed(e,body['step']) if k==0 and to is out else e)
    ink = lambda c,w,p: [c,text(np.array(LineString(p).buffer(w/2,cap_style=2).exterior.coords)-body['step'])]
    for k,(c,w,_) in enumerate(SEWN):
        p = lines[k]
        if k>2: d = np.gradient(p,axis=0); s = np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))]; n = (np.c_[-d[:,1],d[:,0]]/np.hypot(*d.T)[:,None])*(w/2*np.minimum(np.clip((s+.6)/13,0,1),np.clip((s[-1]+.6-s)/40,0,1))**.7)[:,None]; out.append([c,text(np.r_[p+n,(p-n)[::-1]]-body['step'])]); continue          # these start in a point
        if k in TUCKED: j = int(np.flatnonzero(~tucked(k,p))[0]); behind.append(ink(c,w,p)); p = p[j:]
        out.append(ink(c,w,p))
    return out,behind

def area(path, step):
    g = Polygon()
    for q in head_.curves(path):
        if len(q)>3: g = g.symmetric_difference(Polygon(q/UNIT+step).buffer(0))
    return g
def ways(g, step, least=4): return ''.join(text(np.array(r.coords)-step) for q in getattr(g,'geoms',[g]) if q.geom_type=='Polygon' and q.area>least for r in (q.exterior,*q.interiors))
def trimmed(e, step): g = area(e[1],step); return [e[0],ways(g.difference(AWAY),step),*e[2:]] if g.intersects(AWAY) else e

# The page draws a lock from its own curves, right below the head it grows out of. So that its lines go on from the lines of the head, it is told where those end: how far the outer line, the line
# between two locks and the inner line lie beside its own, how far its shadow does, and how thick the three lines are there. Within a few rows it takes over from there.
BROAD,ROWS,SEAM = 7.4,np.arange(-25,-10),-9
GUIDE = (44,67)
INKS = {'#121319':1,'#15161b':1,'#1b1b1c':1,'#281210':1,'#301d16':1,'#222838':2,'#2c3140':2,'#3b4051':3,'#3c4050':3,'#3b404a':3,'#5c647a':3,'#6b7188':3}
def crown(job):
    i,v,lit,front,d = job; n,r = SIDES[i]; Z = 4; low = 0 if front else 9; rows,seam = ROWS+low,SEAM+low; y0 = TOP[i]; E = [v[s*L+e*K:s*L+e*K+K] for s in range(3) for e in (0,1)]; P = d['shapes']+d['patch']; B = lambda c,h: float((basis([seam/h])@c)[0])
    ho,hm,hi = (v[s*L+2*K] for s in range(3)); oo,oi,mo,mi,ii = (B(E[k],h) for k,h in zip(range(5),(ho,ho,hm,hm,hi))); x0,x1 = int(min(e[0] for e in E))-40,int(max(e[0] for e in E))+40; X = x0 if r else SIZE-x1
    m,w = np.zeros((len(rows)*Z,(x1-x0)*Z),np.uint8),np.zeros((len(rows)*Z,(x1-x0)*Z),np.uint8); to = lambda p: [np.rint(((q/UNIT+(0,d['top'])-(X,y0+rows[0]))*Z-.5)*16).astype(np.int32) for q in head_.curves(p)]
    for c,p in P: cv2.fillPoly(m,to(p),INKS.get(settle.name(c),9),shift=4)
    cv2.fillPoly(w,to(d['cut']['head']),1,shift=4); m[w==0] = 0; m = m if r else m[:,::-1]; m = m[Z//2::Z]
    def runs(row,k): e = np.flatnonzero(np.diff(np.r_[0,(row==k).astype(np.int8),0])); slit = np.flatnonzero(e[2::2]-e[1:-1:2]<6)*2+1 if k==1 and AT[i,0]>6 else []; e = np.delete(e,np.r_[slit,np.add(slit,1)].astype(int)); return [(x0+a/Z,x0+b/Z) for a,b in zip(e[::2],e[1::2]) if b-a>4]
    T = [[(rows[-1],*q)] for q in runs(m[-1],1)]
    for y,row in zip(rows[-2::-1],m[-2::-1]):
        q = runs(row,1)
        for t in T:
            c = min(q,key=lambda p: abs(p[0]-t[-1][1])+abs(p[1]-t[-1][2]),default=None)
            if c and abs(c[0]-t[-1][1])<2 and abs(c[1]-t[-1][2])<2: t.append((y,*c))
    def end(t): t = np.array(t[:12]); return [float(np.polyval(np.polyfit(t[:,0],t[:,k],1),seam)) for k in (1,2)] if len(t)>5 else [t[0,1],t[0,2]]
    hair = lambda x: np.median([row[int(np.clip((x-x0)*Z,0,len(row)-1))] for row in m[-6:]]) in (2,3)
    edged = lambda x: np.median([row[int(np.clip((x+1-x0)*Z,0,len(row)-1))] for row in m[-6:]])==0
    T = [(*end(t),hair(np.median([q[1] for q in t[:6]])-1),hair(np.median([q[2] for q in t[:6]])+1)) for t in T]; first = min(ii,mi); pick = lambda f,least,q: min((t for t in q if abs(f(t))<least),key=lambda t: abs(f(t)),default=None)
    o = pick(lambda t: t[0]+4.8-oo,14,[t for t in T if t[2]]); beside = [t for t in T if t is not o]; a = pick(lambda t: t[0]-first,12,[t for t in beside if t[3]]) or pick(lambda t: t[0]-first,6,beside); c = pick(lambda t: (t[0]+t[1])/2-(oi+mo)/2,18,[t for t in T if t[2] and t[3] and t is not o and t is not a])
    ow = (6.4 if not front else 5.8 if edged(o[1]) else np.clip(o[1]-o[0],2.5,5.6)) if o else BROAD; out = [o[0]+ow-oo if o else 0,(c[0]+c[1])/2-(oi+mo)/2 if c else 0,a[0]-first if a else 0]; wide = [ow,np.clip(c[1]-c[0],1.5,9)+1 if c else 0,np.clip(a[1]-a[0],2.5,14) if a else BROAD]
    s = []; at = first+out[2]+wide[2]; edge = mi-2+(mo-mi)*float((basis([seam/hm])@lit)[0])
    for row in m[-4:]: q = [b for g,b in runs(row,2) if b>at and g<oo and b-g>5]; s.append(min(q,key=lambda b: abs(b-edge)) if q else at-2)
    return num_(np.r_[out[0],out[1],out[2],np.median(s)-edge,wide])
# On some ways a lock changes from behind her cheek to before it. The edge that is hidden there then runs along the outline of the cheek, or half way it would come out over her face.
def switched(C): O = lambda n,r: C[str(n)]['over'][r]; return {(e[1] if O(e[0],r) else e[0],r) for e in settle.DATA['edges'] for r in (0,1) if O(e[0],r)!=O(e[1],r)}
def tucked(i, d, V, TOP):
    n,r = SIDES[i]; v = V[i].copy(); g = area(d['cut']['head'],np.array([0,d['top']])); ys = np.arange(3,.6*v[L+2*K],3); near = v[2*L]
    def end(y): q = g.intersection(LineString([(0,TOP[i]+y),(SIZE,TOP[i]+y)])); x = [b if r else SIZE-a for p in getattr(q,'geoms',[q]) if not p.is_empty for a,_,b,_ in [p.bounds]]; return min((b for b in x if abs(b-near)<60),key=lambda b: abs(b-near),default=np.nan)
    x = np.array([end(y) for y in ys])-8; own = basis(ys/v[2*L+2*K])@v[2*L:2*L+K]; ends = np.flatnonzero(~(x>own-4)|(np.abs(np.diff(x,prepend=x[0]))>4)); k = ends[0] if len(ends) else len(ys)
    if k<4: return v
    ys,x = ys[:k],x[:k]
    for s,e in ((1,1),(2,0),(2,1)):
        u = KNOTS*v[s*L+2*K]; c = v[s*L+e*K:s*L+e*K+K]; q = u<=ys[-1]; c[q] = np.maximum(c[q],np.interp(u[q],ys,x))
    return v
num_ = lambda v: [int(q) if q==int(q) else q for q in (round(float(q),1) for q in v)]

# Between two drawings the head is bent by a mesh, a lock is drawn from curves half way between theirs. Where a lock begins, the mesh is led so that the lines above it arrive where the lines of the
# lock do; around that place this fades out.
# The outer edge of her hair beside her face: row by row, how far out it lies on a side of the picture; a loose lock belongs to it.
DOWN = np.arange(400,900,4)
MEET = {(618,619),(619,620),(647,648),(648,649),(462,648),(648,620),(456,457),(466,467),(427,428),(460,461)}          # where a loose lock would jump aside halfway
def outer(d):
    m = np.zeros((SIZE,SIZE),np.uint8); cv2.fillPoly(m,[np.rint(np.asarray(v)/UNIT+(0,d['top'])).astype(np.int32) for v in head_.curves(d['cut']['head'])],1); m = m[DOWN]>0; some = m.any(1)
    return [np.where(some&(DOWN<d['locks'][r][0]-12),x,np.nan) for r,x in ((0,m.argmax(1)),(1,SIZE-1-m[:,::-1].argmax(1)))]
def met(f, A, B):
    N = settle.N; H = SIZE/N; x,y = np.meshgrid(np.arange(N+1)*H,np.arange(N+1)*H); add = np.zeros_like(f[...,0]); most = 0
    for r in (0,1):
        ok = np.isfinite(A[r]); px,py = np.float32(A[r][ok]),np.float32(DOWN[ok])
        if len(px)<12: continue
        mx,my = [cv2.remap(np.float32(f[...,k]),px[:,None]/np.float32(H),py[:,None]/np.float32(H),cv2.INTER_LINEAR)[:,0] for k in (0,1)]; ok = np.isfinite(B[r]); to = np.interp(py+my,DOWN[ok],B[r][ok],np.nan,np.nan) if ok.sum()>12 else np.full(len(px),np.nan)
        d = to-px-mx; d = np.where(np.abs(d)<34,d,0); d = np.where(np.isfinite(d),d,0); d = ndimage.gaussian_filter1d(ndimage.median_filter(d,9),2.5); d = np.sign(d)*np.maximum(np.abs(d)-1.5,0)
        if np.abs(d).max()<4: continue
        most = max(most,np.abs(d).max()); row = lambda v,out: np.interp(y[:,0],py,v,out,out)[:,None]; at = np.interp(y[:,0],py,px)[:,None]; far = (x-at)*(1 if r else -1); add += row(d,0)*np.where(far>0,1,np.exp(-(far/24)**2/2))
    return add,most
CHIN = {(645,623),(609,612)}; ALONG = np.arange(560,900,4)          # where her chin would jump halfway
def lowest(d):
    m = np.zeros((SIZE,SIZE),np.uint8); cv2.fillPoly(m,[np.rint((np.asarray(v)/UNIT+(0,d['top']))*16).astype(np.int32) for v in head_.curves(d['cut']['head'])],1,shift=4); y = SIZE-1-m[::-1,ALONG].argmax(0).astype(float); return np.where((y>860)&(y<1070)&(np.abs(np.gradient(y,4))<1.2),y,np.nan)
def dropped(f, g, a, b):
    N = settle.N; H = SIZE/N; x,y = np.meshgrid(np.arange(N+1)*H,np.arange(N+1)*H); half = []
    for n,m in ((a,f),(b,g)):
        l = lowest(settle.DATA['drawings'][str(n)]); ok = np.isfinite(l); px,py = np.float32(ALONG[ok]),np.float32(l[ok]); q = [cv2.remap(np.float32(m[...,k]),px[:,None]/np.float32(H),py[:,None]/np.float32(H),cv2.INTER_LINEAR)[:,0]/2 for k in (0,1)]; half.append((px,py,px+q[0],py+q[1]))
    (px,py,hx,hy),(_,_,kx,ky) = half; d = np.interp(hx,kx,ky,np.nan,np.nan)-hy; d = np.where(np.abs(d)<60,d,0); d = ndimage.gaussian_filter1d(ndimage.median_filter(d,5),1.5); col = lambda v,out: np.interp(x[0],px,v,out,out)[None]; far = y-np.interp(x[0],px,py)[None]; return col(d,0)*np.where(far>0,np.exp(-(far/90)**2/2),np.exp(-(far/45)**2/2))
def led(data, tuck):
    N = settle.N; H = SIZE/N; x,y = np.meshgrid(np.arange(N+1)*H,np.arange(N+1)*H); ends = {}; mark = sorted({o for e in settle.DATA['edges'] for o in (*e[4:6],*e[6:])})+[len(data)]; parts = {o:data[o:mark[k+1]] for k,o in enumerate(mark[:-1])}
    SIDE_ = {n: outer(settle.DATA['drawings'][str(n)]) for n in AIM}
    for i,(n,r) in enumerate(SIDES):
        d = settle.DATA['drawings'][str(n)]; v = d['locks'][r]; c = v[-7:]; e = [v[5+K*k] for k in range(6)]; s = [(v[6+K*k]-v[5+K*k])/(v[h]*KNOTS[1]) for k,h in ((0,1),(1,1),(3,2))]
        ends[n,r] = v[0]-(9 if d['over'][r] else 0),[(e[0]+c[0]-c[4]/2,s[0]),((e[1]+e[2])/2+c[1],s[1]) if c[5] else None,(min(e[3],e[4])+c[2]+min(c[6],7)/2,s[2]) if d['over'][r] or (n,r) in tuck else None]
    for e in settle.DATA['edges']:
        for a,b,o in ((e[0],e[1],e[4]),(e[1],e[0],e[5])):
            f = settle.shifts(o).astype(float); add,most = met(f,SIDE_[a],SIDE_[b]) if tuple(e[:2]) in MEET else (0,0); f[...,0] += add; low = tuple(e[:2]) in CHIN; f[...,1] += dropped(f,settle.shifts(e[5] if o==e[4] else e[4]).astype(float),a,b) if low else 0; parts[o] = coded(settle.pin(f)) if most or low else parts[o]; add = np.zeros_like(f[...,0])
            look = lambda px,py: [float(cv2.remap(f[...,k].astype(np.float32),np.float32([[px/H]]),np.float32([[py/H]]),cv2.INTER_LINEAR)[0,0]) for k in (0,1)]
            for r in (0,1):
                (ya,A),(yb,B) = ends[a,r],ends[b,r]; P = []
                for p,q in zip(A,B):
                    if p and q: px = p[0] if r else SIZE-p[0]; mx,my = look(px,ya-3); d = (q[0]+q[1]*(ya+my-yb)-p[0])*(1 if r else -1)-mx; P.append((px,d if abs(d)<24 else 0))
                if not P or max(abs(d) for _,d in P)<.8: continue
                X = np.array([p[0] for p in P]); G = np.exp(-((X[:,None]-X)/26)**2/2)+np.eye(len(X))*.05; W = np.linalg.solve(G,np.array([p[1] for p in P]))
                add += (np.exp(-((x[...,None]-X)/26)**2/2)@W)*np.exp(-((y-ya+3)/48)**2/2)
            if add.any(): f[...,0] += add; parts[o] = coded(settle.pin(f))
    out = bytearray(); at = {}
    for o in mark[:-1]: at[o] = len(out); out += parts[o]
    for e in settle.DATA['edges']: e[4:] = [at[o] for o in e[4:]]
    return bytes(out)
def guided(data):
    """Her neck hardly moves while her face goes a long way, above all when she looks down: halfway between two drawings the sides of the two necks are led to one place.
    For both drawings of a way and both sides, how far that is from the way of the face, on the rows of the grid from GUIDE on."""
    N = settle.N; H = SIZE/N; rows_ = np.arange(*GUIDE)*H; Y = np.arange(rows_[0],1080,4.); soft = lambda k: (lambda k: k*k*(3-2*k))(np.clip(k,0,1)); SIDE_ = {}
    for n in AIM:
        d = settle.DATA['drawings'][str(n)]
        for c,p in d['neck']:
            for v in head_.curves(p) if settle.name(c)==LINE else ():
                v = np.asarray(v,float)/UNIT+(0,d['top'])
                if np.ptp(v[:,1])<120: continue
                h = len(v)//2; a,b = v[:h],v[h:][::-1]; ok = (Y>=max(a[0,1],b[0,1]))&(Y<=min(a[-1,1],b[-1,1])); x = np.where(ok,(np.interp(Y,a[:,1],a[:,0])+np.interp(Y,b[:,1],b[:,0]))/2,np.nan); k = (n,int(np.nanmean(x)>720))
                if k not in SIDE_ or ok.sum()>np.isfinite(SIDE_[k]).sum(): SIDE_[k] = x
    out = []
    for e in settle.DATA['edges']:
        a,b = e[:2]; sway = drifted(*(np.add(AIM[a],AIM[b])/2)); at = {}
        for n,o in ((a,e[4]),(b,e[5])):
            GRID,settle.GRID = settle.GRID,data; f = settle.shifts(o); settle.GRID = GRID; s = settle.DATA['drawings'][str(n)]['seat']
            for r in (0,1):
                x = SIDE_[n,r]; ok = np.isfinite(x); x,y = x[ok],Y[ok]; m = soft((x-650)/140); low = soft((y-(s[0]+(s[1]-s[0])*m))/((s[2]+(s[3]-s[2])*m)-(s[0]+(s[1]-s[0])*m)))
                go = [cv2.remap(f[...,k],np.float32(x/H)[:,None],np.float32(y/H)[:,None],cv2.INTER_LINEAR)[:,0]/2*(1-low) for k in (0,1)]
                at[n,r] = y,m,x+go[0]+(sway-drifted(*AIM[n]))*(1-((x-720)/660)**2)*low,y+go[1]
        off = {}
        for r in (0,1):
            (_,_,xa,ya),(_,_,xb,yb) = at[a,r],at[b,r]; z = np.arange(max(ya[0],yb[0]),min(ya[-1],yb[-1]),2.); half = (np.interp(z,yb,xb)-np.interp(z,ya,xa))/2
            for n,q in ((a,1),(b,-1)): y,m,_,yy = at[n,r]; off[n,r] = np.interp(rows_,y,q*2*np.interp(yy,z,half)),np.interp(rows_,y,m)
        both = lambda u,mu,v,mv: [int(t) for t in np.rint(np.r_[(u*mv-v*mu)/(mv-mu),(v*(1-mu)-u*(1-mv))/(mv-mu)]*10)]          # what one side gets shows a little on the other as well
        out.append([both(*off[n,0],*off[n,1]) for n in (a,b)])
    return dict(row=GUIDE[0],ways=out)

def coded(f):
    out = bytearray()
    for v in np.diff(np.rint(f*4).astype(int),axis=1,prepend=0).ravel():
        v = int(v); v = v<<1 if v>=0 else (-v<<1)-1
        while v>127: out.append(v&127|128); v >>= 7
        out.append(v)
    return out

def relit(shapes):          # a broad highlight that was read as plain hair because it is dim in the film
    loop = lambda q: abs(np.dot(q[:,0],np.roll(q[:,1],1))-np.dot(q[:,1],np.roll(q[:,0],1)))/2/UNIT**2
    for e in shapes:
        if settle.name(e[0])==settle.LIGHT and sum(loop(np.asarray(v,float)) for v in head_.curves(e[1]))>1000: e[0] = '#6b7188'
# A highlight along the edge of her hair that one drawing has and the next one lacks gets thinner step by step: from which drawing it goes on to which.
FADES = [(622,621),(621,620),(618,619),(619,620),(620,621),(650,649),(649,648),(462,648),(648,649),(649,650),(648,620),(460,459),(459,458),(463,70)]
def faded(a, b):
    e,o = next((e,o) for e in settle.DATA['edges'] for x,y,o in ((e[0],e[1],e[4]),(e[1],e[0],e[5])) if (x,y)==(a,b)); f = settle.shifts(o); H = SIZE/settle.N; P,Q = D[str(a)],D[str(b)]; UP,DOWN = (0,P['top']),(0,Q['top'])
    lit = lambda d,step: unary_union([area(e[1],step) for e in d['shapes'] if settle.name(e[0]) in ('#6b7188','#5c647a')]); inks = [settle.name(e[0]) for e in Q['shapes']]
    if '#6b7188' not in inks: return
    at = len(inks)-inks[::-1].index('#6b7188'); hair = unary_union([area(e[1],DOWN) for e,c in zip(Q['shapes'][:at],inks) if c in jaw.LOCKS and c!='#222838'])
    move = lambda c: c+np.stack([cv2.remap(f[...,k],np.float32(c[:,:1]/H),np.float32(c[:,1:]/H),cv2.INTER_LINEAR)[:,0] for k in (0,1)],1)
    there = [Polygon(move(np.array(LineString(g.exterior.coords).segmentize(8).coords))).buffer(0) for g in getattr(lit(P,UP),'geoms',[lit(P,UP)])]; own = lit(Q,DOWN); head = area(Q['cut']['head'],DOWN); rim = head.difference(head.buffer(-19)).intersection(Polygon([(0,0),(SIZE,0),(SIZE,430),(0,430)]))
    left = [g.buffer(-1.3).buffer(-.7).buffer(.7) for t in there for q in [t.intersection(rim).difference(own.buffer(7))] for g in getattr(q,'geoms',[q]) if g.area>380]
    g = unary_union(left).intersection(hair.buffer(-.4)).simplify(.15) if left else Polygon(); g = [q for q in getattr(g,'geoms',[g]) if q.area>100]
    Q['shapes'][at:at] = [['#6b7188',''.join(ways(q,DOWN) for q in g)]] if g else []
def pack(src, out):
    z = np.load(f'{settle.WORK}/strands.npz'); V,F = z['V'],z['F']; C = json.load(open(f'{settle.WORK}/cuts.json')); num = lambda v,k: [int(q) if q==int(q) else q for q in (round(float(q),k) for q in v)]
    box = lambda top,*p: [round(float(v),1) for v in (lambda q: (q[:,0].min(),q[:,1].min()+top,q[:,0].max(),q[:,1].max()+top))(np.vstack([v for q in p for v in head_.curves(q)] or [np.zeros((2,2))])/UNIT)]
    with ProcessPoolExecutor(min(4,os.cpu_count())) as p: thin = dict(zip(D,p.map(slim,[(k,D[k],C[k]) for k in D],chunksize=4)))
    for k in D: D[k]['shapes'],D[k]['patch'] = thin[k][0],thin[k][1]['patch']; D[k]['cut']['head'] = thin[k][1]['head']
    for d in D.values(): relit(d['shapes'])
    for k,m in FADES: faded(k,m)
    tuck = switched(C)
    for i,(n,r) in enumerate(SIDES):
        if (n,r) in tuck: V[i] = tucked(i,D[str(n)],V,TOP)
    with ProcessPoolExecutor(min(4,os.cpu_count())) as p: top = list(p.map(crown,[(i,V[i],F[i],C[str(n)]['over'][SIDES[i][1]],{q:D[str(n)][q] for q in ('shapes','patch','cut','top')}) for i,(n,_) in enumerate(SIDES)],chunksize=8))
    b = settle.DATA['body']; front,behind = sewn(b)
    for part in ('base','mend'): b[part] = [e for e in (trimmed(e,b['step']) for e in b[part]) if e[1]]
    b['mend'] += front; b['back'] += behind
    b['cut'] += ways(area(b['cut'],b['step']).intersection(AWAY),b['step'])
    wide = AWAY.buffer(4,join_style=2); b['hand'] = ''.join((lambda g: ways(g.difference(wide),b['step'],0) if g.intersects(wide) else 'M'+q)(area('M'+q,b['step'])) for q in b['hand'].split('M')[1:])          # this one is drawn with an edge as well
    for n,d in D.items():
        d['shapes'],c = thin[n]; d['patch'] = c['patch']; d['neck'] = c['neck']; d['seat'] = c['seat']; d['over'] = c['over']; d['locks'] = []; d.pop('under',None); d.pop('lay',None)
        d['cut']['head'] = c['head']; d['cut'].pop('neck',None); d['box']['head'] = box(d['top'],c['head']); d['box']['neck'] = box(d['top'],*(p for _,p in c['neck']))
        if 'gone' in c: d['cut']['gone'] = c['gone']; d['behind'] = c['behind']; d['box']['tail'] = box(d['top'],c['gone'])
        else: d['cut'].pop('gone',None)
        d['cut'].pop('tail',None)
        for r in (0,1): i = SIDES.index((int(n),r)); v = V[i]; d['locks'].append(num([TOP[i],v[2*K],v[L+2*K],v[2*L+2*K]],1)+num([np.clip((4-AT[i,0])/20,0,1)],2)+num(np.r_[v[:2*K],v[L:L+2*K],v[2*L:2*L+2*K]],1)+num(F[i],2)+top[i])
    raw = gzip.decompress(base64.b64decode(open(src).read().split('"')[1])); data = led(raw[raw.index(b'\n')+1:],tuck); settle.DATA['neck'] = guided(data); z = gzip.compress(json.dumps(settle.DATA,separators=(',',':')).encode()+b'\n'+data,9); open(out,'w').write('window.HEAD="'+base64.b64encode(z).decode()+'";\n'); print(len(z))

if __name__=='__main__':
    src,gaze,out,work = sys.argv[1:5]; os.makedirs(work,exist_ok=True); begin(src,gaze,work)
    if 'locks' in next(iter(D.values())): sys.exit('the locks are out already')
    for what in sys.argv[5:] or ['fit','cut','pack']: {'fit':fit,'cut':cuts,'pack':lambda: pack(src,out)}[what](); print(what,flush=True)
