"""The desk of the films had drawers which hid Sera's knee and the toe of her boot. The room's desk is open, so both are drawn in.
The toe goes from drawing to drawing: from the one that shows the whole boot to the next, fitted by what both show. The knee is the visible outline carried on.
Usage: python3 legs.py DESK_DIR WRITE_DIR   changes drawings/*.png in both (the films' own ones are kept in whole/)"""
import os, shutil, sys
import cv2, numpy as np

FIRST = 13                          # the first desk drawing with the knee behind the drawers
FROM = {15:14,16:15,17:15}          # whose boot completes which one; the later ones take it from 17, which shows the whole bow
CUT = dict(desk=594,write=716)      # where the drawers end
GREEN,MAGENTA,INK = (102,194,88),(160,20,222),(22,18,22)
OTHER = {14:[[600,1160],[655,1158],[668,1150],[671,1160],[672,1178],[671,1204],[665,1212],[620,1212]],15:[[600,1155],[640,1158],[650,1168],[643,1185],[634,1201],[628,1206],[600,1208]]}   # the other boot behind it
# The front boot itself in the drawings that complete others.
FRONT = {14:[[614,1285],[612,1267],[623,1253],[646,1243],[661,1225],[669,1206],[672,1178],[672,1152],[669,1132],[690,1136],[733,1119],[741,1160],[748,1178],[762,1218],[766,1243],[733,1257],[722,1252],[700,1272],[650,1286]],
         15:[[596,1264],[596,1231],[624,1214],[634,1200],[645,1177],[649,1140],[647,1120],[668,1124],[711,1113],[715,1160],[732,1195],[735,1220],[729,1244],[697,1250],[682,1240],[660,1256],[625,1266]],
         17:[[596,1243],[596,1174],[604,1160],[611,1140],[613,1106],[630,1110],[676,1104],[679,1160],[687,1202],[686,1231],[648,1238],[638,1227],[614,1237]]}
TURN = {15:.36,16:.72,17:.95}       # how far the boot has turned since 14, as a part of the whole turn
MARKS = np.float32([[[670,1131.7],[610,1106.7]],[[731.7,1119.3],[671.7,1105]],[[678.3,1151.7],[618.3,1128.3]],[[703.3,1188.3],[628.3,1168.3]],[[766,1243.3],[681.7,1235]],[[733.3,1257.7],[640,1243.3]],[[761.7,1218.3],[682.7,1215]],[[721.7,1241.7],[628.3,1223.3]]])
K = 2.70703/2.25; TO_WRITE = np.float64([[K,0,0],[0,K,(290-385)*2.70703],[0,0,1]])

def screen(im):
    f = im.astype(int); return ((f[...,1]-f[...,2]>45)&(f[...,1]-f[...,0]>45))|((f[...,2]-f[...,1]>60)&(f[...,0]-f[...,1]>35))

full = lambda M: np.vstack([M,[0,0,1]])
gray = lambda im: cv2.GaussianBlur(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(0,0),1.5)

def toe(im, source, front, M, cut, box):
    """Fits the boot of another drawing to this one, inside box, and gives it on green."""
    x0,y0,x1,y1 = box; h,w = y1-y0,x1-x0; t = im[y0:y1,x0:x1]; T = np.float64([[1,0,-x0],[0,1,-y0],[0,0,1]]); c = cut-x0
    warp = lambda M: cv2.warpAffine(source,(T@full(M))[:2],(w,h),flags=cv2.INTER_CUBIC,borderValue=GREEN)
    a = warp(M); m = np.zeros((h,w),np.uint8); cv2.fillPoly(m,[(np.float32(front)@(T@full(M))[:2,:2].T+(T@full(M))[:2,2]).round().astype(np.int32)],255); m[:,:c+4] = 0; k = .5; S = np.diag([k,k,1.])
    small = lambda q: cv2.resize(q,None,fx=k,fy=k,interpolation=cv2.INTER_AREA)
    r,D = cv2.findTransformECC(small(gray(t)),small(gray(a)),np.eye(2,3,dtype=np.float32),cv2.MOTION_AFFINE,(3,120,1e-6),small(m),5)
    M = (np.linalg.inv(T)@np.linalg.inv(np.linalg.inv(S)@full(D)@S)@T@full(M))[:2]; a = warp(M)
    # What is still a few pixels off at the cut is levelled out along the rows, less and less towards the toe.
    flow = cv2.DISOpticalFlow_create(2); flow.setFinestScale(0); f = flow.calc(cv2.cvtColor(t,cv2.COLOR_BGR2GRAY),cv2.cvtColor(a,cv2.COLOR_BGR2GRAY),None)
    f = f.clip(-6,6); rows = np.stack([cv2.GaussianBlur(np.median(f[:,c+5:c+15,i],1)[:,None],(1,0),0,sigmaY=5)[:,0] for i in (0,1)],1).astype(np.float32); y,x = np.mgrid[:h,:w].astype(np.float32); k = np.clip(1-(c+5-x)/45,0,1)
    a = cv2.remap(a,x+rows[:,:1]*k,y+rows[:,1:]*k,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE); near = np.clip((c+7-x)/4,0,1)[...,None]
    out = im.copy(); out[y0:y1,x0:x1] = (t*(1-near)+a*near).round().clip(0,255).astype(np.uint8); return out,M,round(float(r),3),round(float(np.abs(rows[m[:,c+8]>0]).max(initial=0)),1)

def knee(im, cut, top, scale):
    """Carries the outline on from the upper edge of the thigh round to the shin."""
    free = screen(im); h,w = im.shape[:2]; y0 = top+int(np.argmax(~free[top:,cut+3])); y1 = y0+int(np.argmax(free[y0:,cut+3]))
    if y1-y0<30*scale: return im,0
    edge = lambda x: y0-40+int(np.argmax(~free[y0-40:y0+60,x])); side = lambda y: cut+3+int(np.argmax(~free[y,cut+3:]))
    a = np.array([cut+3,y0+1.2*scale]); u = np.array([-10.,edge(cut+6)-edge(cut+16)]); u /= np.linalg.norm(u)
    b = np.array([cut+4.,y1-.5]); q = [(side(y)-side(y1+4))/(y-y1-4) for y in (y1+int(18*scale),y1+int(30*scale))]; v = np.array([-np.mean(q),-1.]); v /= np.linalg.norm(v)
    d = y1-y0; t = np.linspace(0,1,80)[:,None]; p = [a,a+u*d*.2,b+v*d*.55,b]; line = (1-t)**3*p[0]+3*(1-t)**2*t*p[1]+3*(1-t)*t*t*p[2]+t**3*p[3]
    x0,y2 = cut-60,y0-10; box = np.s_[y2:y1+10,x0:cut+80]; c = im[box].astype(np.float32); H,W = c.shape[:2]; y,x = np.mgrid[:H,:W].astype(np.float32); line = line-[x0,y2]; cx = cut-x0; draw = lambda q: np.round((q+.5)*16).astype(np.int32)
    shape = np.zeros((H,W),np.uint8); cv2.fillPoly(shape,[draw(np.vstack([line,[[cx+5,y1-y2],[cx+5,y0-y2]]]))],255,cv2.LINE_AA,4); s = shape[...,None]/255.
    # The shading beside the cut is stretched out to the new outline, and the flat line of the cut goes.
    left = np.interp(np.arange(H),*line[np.argsort(line[:,1])][:,::-1].T).astype(np.float32)[:,None]; L = 46*scale; far = np.clip((x-left)/(cx+L-left),0,1); src = np.where(x<cx+L,far*(L-6)+cx+6,x).astype(np.float32)
    move = np.interp(np.arange(H),[y0-y2,y0-y2+8*scale,y1-y2-8*scale,y1-y2],[0,1,1,0])[:,None]; src = np.where(x>=cx+5,x+(src-x)*move,src).astype(np.float32); skin = cv2.remap(c,src,y,cv2.INTER_CUBIC)
    c = np.where((x>=cx+5)[...,None],skin,np.where((x<cx+3)[...,None],np.float32(MAGENTA),c)*(1-s)+skin*s)
    ink = np.zeros((H,W),np.uint8); cv2.polylines(ink,[draw(line)],False,255,round(2*scale),cv2.LINE_AA,4); s = cv2.GaussianBlur(ink,(0,0),.7)[...,None]/255.
    out = im.copy(); out[box] = (c*(1-s)+np.array(INK)*s).round().clip(0,255).astype(np.uint8); return out,round(float(cx-line[:,0].min()),1)

def flat(im, j):
    f = im.astype(int); out = im.copy(); out[cv2.dilate(((f[...,2]-f[...,1]>60)&(f[...,0]-f[...,1]>35)&(f.max(-1)>135)).astype(np.uint8),np.ones((7,7)))>0] = GREEN
    if j in OTHER: cv2.fillPoly(out,[np.int32(OTHER[j])],GREEN)
    return out

if __name__=='__main__':
    desk,write = sys.argv[1:3]; done = {}; M0 = cv2.estimateAffinePartial2D(MARKS[:,0].copy(),MARKS[:,1].copy())[0]; part = lambda t: full(np.eye(2,3)*(1-t)+M0*t)
    for d in (desk,write):
        if not os.path.isdir(f'{d}/whole'): shutil.copytree(f'{d}/drawings',f'{d}/whole')
    read = lambda d,j: cv2.imread(f'{d}/whole/{j:03d}.png'); boots = {14:flat(read(desk,14),14)}; M = np.eye(2,3); n = len(os.listdir(f'{desk}/whole'))
    for j in range(FIRST,n):
        im,bend = knee(read(desk,j),CUT['desk'],780,1.); info = [bend]
        if j>14:
            k = FROM.get(j,17); start = (part(TURN[j])@np.linalg.inv(part(TURN.get(k,0))))[:2] if j<18 else M; im,M,*fit = toe(im,boots[k],FRONT[k],start,CUT['desk'],(480,1085,760,1290)); info += fit
            if j<18: boots[j] = flat(im,j)
            if j==17: M = np.eye(2,3)
        done[j] = info; cv2.imwrite(f'{desk}/drawings/{j:03d}.png',im)
    print('desk: knee, fit, off',done)
    # At the paper the legs stand still, so one completed leg serves the whole loop.
    x0,x1,y0,y1 = 560,CUT['write']+64,690,1300; im,bend = knee(read(write,0),CUT['write'],y0,K); front = np.float32(FRONT[17])@M[:2,:2].T+M[:2,2]; im,M,*fit = toe(im,flat(cv2.imread(f'{desk}/drawings/{n-1:03d}.png'),n-1),front,TO_WRITE[:2],CUT['write'],(570,1050,915,1300)); print('write',bend,*fit)
    side = np.clip((x1-np.arange(x0,x1))/12,0,1)[None,:,None]
    for j in range(len(os.listdir(f'{write}/whole'))):
        out = read(write,j); out[y0:y1,x0:x1] = (out[y0:y1,x0:x1]*(1-side)+im[y0:y1,x0:x1]*side).round().astype(np.uint8); cv2.imwrite(f'{write}/drawings/{j:03d}.png',out)
