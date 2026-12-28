"""Eyes of a whole-body drawing: the irises come out of the picture and become data, the same way as in the head drawings (film/gaze.py)."""
import sys, os
import cv2, numpy as np
from scipy import ndimage as ni
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'film'))
import vector, gaze
from vector import G, disc, inpaint, lab, curves

# Face frame: centre between the eyes in the drawing, enlargement, tilt of the face in degrees, size of the frame.
FACE = {'stand': (795,358,2.55,0,560,270), 'sit': (922,428,2.55,0,560,270), 'lie': (632,500,2.45,-33,560,270), 'rig': (838,332,2.6,0,560,270)}

def frame(name):
    x,y,k,a,w,h = FACE[name]; M = cv2.getRotationMatrix2D((x,y),a,k); M[0,2] += w/2-x; M[1,2] += h/2-y
    return M,(w,h)

def split(name, im, closed):
    """The eye opening becomes a smooth shape filled with a clean eye white; the browser draws the iris inside it."""
    M,size = frame(name); F,C = [cv2.warpAffine(i,M,size,flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE) for i in (im,closed)]; A = lab(F); I = vector.irises(A); L,a,b = A[...,0],A[...,1],A[...,2]
    n,l,_,_ = cv2.connectedComponentsWithStats(cv2.dilate(I,disc(6))); eyes,base = [],F.astype(np.float32)
    for i in range(1,n):
        e = gaze.eye(A,((l==i)&(I>0)).astype(np.uint8))
        if e is None: continue
        d,q = e[:2]; Q = q.astype(np.uint8); near = cv2.dilate(Q,disc(62))>0
        o = ((L>60)&(((b<11.5)&(a<7))|((L<82)&(b<15)&(a<9)))&near)|q|((I>0)&near); o = cv2.morphologyEx(cv2.morphologyEx(o.astype(np.uint8),cv2.MORPH_OPEN,disc(3)),cv2.MORPH_CLOSE,disc(9))
        n2,l2,_,_ = cv2.connectedComponentsWithStats(o); o = ni.binary_fill_holes(l2==np.bincount(l2[q&(l2>0)]).argmax()); s = np.clip(G(o,3)*4-1.5,0,1)
        low = np.zeros_like(s); low[13:] = s[:-13]; shade = np.clip(s-G(low,.8),0,1)[...,None]*(np.arange(s.shape[0])[:,None,None]<d['cy']+6)
        white = np.array([246,250,250],np.float32)*(1-shade)+np.array([188,196,206],np.float32)*shade; base = base*(1-s[...,None])+white*s[...,None]
        d['open'] = [max(curves(s-.5,0,sig=1.2),key=len).round(1).ravel().tolist()]; eyes.append({k:(round(v,1) if isinstance(v,float) else v) for k,v in d.items()})
    return dict(M=M,size=size,eyes=sorted(eyes,key=lambda e:e['cx']),base=base.round().clip(0,255).astype(np.uint8),closed=C)

if __name__=='__main__':
    D = os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','..','assets','characters','sera_body'); o=[]
    for n in FACE:
        r = split(n,cv2.imread(f'{D}/{n}.png'),cv2.imread(f'{D}/{n}_closed.png')); print(n,[(e['cx'],e['cy'],e['rx'],e['side'],len(e['open'][0])) for e in r['eyes']])
        b = r['base'].copy()
        for e in r['eyes']: cv2.polylines(b,[np.array(e['open'][0]).reshape(-1,2).round().astype(int)],True,(0,0,255),1)
        o.append(np.hstack([cv2.warpAffine(cv2.imread(f'{D}/{n}.png'),r['M'],r['size'],flags=cv2.INTER_CUBIC),r['base'],b,r['closed']]))
    cv2.imwrite(sys.argv[1],np.vstack(o))
