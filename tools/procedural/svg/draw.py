"""draw.py OUT PX  n,k ... : heads of the traced drawings (from done/), each at the same scale: PX pixels per film pixel, around the head."""
import sys,json,re,cv2,numpy as np
sys.dont_write_bytecode=True
D=sys.argv[4] if len(sys.argv)>4 and sys.argv[4].startswith('/') else None
def render(j,s,box=None,bg=(110,84,72)):
    """shapes -> picture, s pixels per film pixel, box in film pixels"""
    x0,y0,x1,y1=box or (0,0,*j['size']); W,H=int((x1-x0)*s*2),int((y1-y0)*s*2); im=np.full((H,W,3),bg,np.uint8); q=s*2/j['unit']; hexa=lambda c: tuple(int(c[i:i+2],16) for i in (5,3,1))
    for c,d,X0,Y0,X1,Y1 in j['shapes']:
        if X1<x0*j['unit'] or X0>x1*j['unit'] or Y1<y0*j['unit'] or Y0>y1*j['unit']: continue
        P=[]
        for part in re.findall(r'M[^z]*z',d):
            v=[int(x) for x in re.findall(r'-?\d+',part)]; X,Y=v[:2]; pts=[(X,Y)]; t=np.linspace(0,1,9)[1:,None]
            for i in range(2,len(v),6):
                a=np.array([X,Y]); b,c_,e=[a+np.array(v[i+k:i+k+2]) for k in (0,2,4)]; pts+=list((1-t)**3*a+3*(1-t)**2*t*b+3*(1-t)*t*t*c_+t**3*e); X,Y=e
            P.append(np.int32((np.array(pts)*q-np.array([x0,y0])*s*2)*16))
        if isinstance(c,str): cv2.fillPoly(im,P,hexa(c),cv2.LINE_AA,4)
        else:
            m=np.zeros((H,W),np.uint8); cv2.fillPoly(m,P,255,cv2.LINE_AA,4); a,b=np.array(c[:2])*q-np.array([x0,y0])*s*2,np.array(c[2:4])*q-np.array([x0,y0])*s*2; u=b-a; ys,xs=np.nonzero(m); f=(((xs-a[0])*u[0]+(ys-a[1])*u[1])/max((u*u).sum(),1e-6)).clip(0,1)[:,None]; col=np.array(hexa(c[4]))*(1-f)+np.array(hexa(c[5]))*f; w=m[ys,xs][:,None]/255.; im[ys,xs]=(im[ys,xs]*(1-w)+col*w).astype(np.uint8)
    return cv2.resize(im,(W//2,H//2),interpolation=cv2.INTER_AREA)
