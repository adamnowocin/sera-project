"""Pictures for the page straight from a film. key takes a green screen away. A film keeps colours at half the resolution of the lines, so the edge comes from how dark a pixel is, and the colour of a thin dark line or strand from the dark places beside it."""
import base64
import cv2, numpy as np

G = lambda a,s: cv2.GaussianBlur(a,(0,0),s)
grey = lambda f: f@np.float32([.114,.587,.299])
step = lambda a,b,x: (lambda t: t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
disc = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
webp = lambda a,q: base64.b64encode(cv2.imencode('.webp',a,[cv2.IMWRITE_WEBP_QUALITY,q])[1].tobytes()).decode()
INK = np.float32([42,34,30])

def key(im, screen=None):
    """How much of every pixel is not screen, and the colour of that part. screen: one colour or a picture of the empty screen."""
    f = im.astype(np.float32); s = np.broadcast_to(np.median(f[:40].reshape(-1,3),0) if screen is None else np.float32(screen),f.shape)
    over = lambda q: q[...,1]-np.maximum(q[...,0],q[...,2])
    far = 1-np.clip((G(over(f),.8)-5)/(over(s)*.94-5),0,1); d = s-INK; dark = np.clip((((s-f)*d).sum(-1)/(d*d).sum(-1)-.06)/.88,0,1)
    a = np.maximum(dark*step(.04,.2,far),step(.62,.97,far)); y = grey(f)
    # True colours: away from the screen, and there the dark ones.
    inside = (cv2.erode((a>.96).astype(np.uint8),np.ones((3,3),np.uint8),iterations=2)>0)&(over(f)<14); low = (inside&(y<92)).astype(np.float32)
    ref = np.dstack([G(f[...,i]*low,5) for i in range(3)])+INK*.004; w = G(low,5)[...,None]+.004; ref = ref/w; tone = ref/np.maximum(grey(ref),1)[...,None]
    rim = 1-step(.985,1,cv2.erode(a,np.ones((5,5),np.uint8))); thin = rim*(y<105); own = y if screen is None else y
    ink = np.where(a<.97,np.minimum((y-(1-a)*grey(s))/np.maximum(a,.25),grey(ref)*1.05),own).clip(12,None)
    c = f.copy(); c[...,1] = np.minimum(c[...,1],np.maximum(c[...,0],c[...,2])+4*(1-rim)); m = np.maximum(thin,(a<.9)*1.)[...,None]; c = c*(1-m)+tone*ink[...,None]*m
    return a,c.clip(0,255)

def crisp(im, size, k=3, depth=1.3):
    """Enlarged size times; soft edges are drawn together, so lines stay thin and dark."""
    b = cv2.resize(im,None,fx=k,fy=k,interpolation=cv2.INTER_LANCZOS4).astype(np.float32); yy,xx = np.mgrid[:b.shape[0],:b.shape[1]].astype(np.float32); D = lambda m,x: cv2.Sobel(m,cv2.CV_32F,x,1-x,scale=1/8)
    for _ in range(2):
        g = cv2.cvtColor(b[...,:3].clip(0,255).astype(np.uint8),cv2.COLOR_BGR2GRAY).astype(np.float32); m = G(np.minimum(np.hypot(D(g,1),D(g,0)),24),.5*k); dx,dy = D(m,1),D(m,0); n = np.maximum(np.hypot(dx,dy)/1.2,1)
        b = cv2.remap(b,xx-dx/n*depth/1.2,yy-dy/n*depth/1.2,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    return cv2.resize(b.clip(0,255),None,fx=size/k,fy=size/k,interpolation=cv2.INTER_AREA)
