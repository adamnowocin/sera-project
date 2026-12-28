"""The painted room for the page: the picture fitted to the room's coordinates and the chair cut out of it, because Sera walks behind it.
Usage: python3 -I picture.py fit PICTURE ROOM.png   then reel.py with ROOM.png, then python3 -I picture.py pack REEL_DIR OUT.js
The sofa in the room is the empty sofa of the film, so that Sera never has to be cut out of it."""
import base64, json, sys
import cv2, numpy as np

W,H,Q = 1920,1080,2   # the room's picture, and how many pixels the page gets for each of its pixels
GUIDE = 2752,1536     # the layout the picture was painted over: the room's height fills it, a strip is left on both sides
BOX = 360,470,620,870 # the chair, in the room's pixels; its outline by hand, in the page's pixels from the corner of this box
CHAIR = [[(63,478),(156,398),(312,399),(352,400),(383,412),(383,440),(369,452),(366,480),(342,498),(305,527),(98,527),(98,496),(66,491)],
         [(71,494),(128,494),(128,527),(102,527),(99,759),(94,763),(74,763),(69,758)],
         [(150,527),(182,527),(180,664),(174,670),(154,670),(149,664)],
         [(328,166),(341,158),(354,164),(350,215),(346,300),(341,400),(338,470),(338,600),(343,757),(334,767),(310,763),(303,520),(304,430),(313,330)],
         [(395,117),(407,112),(417,119),(414,170),(407,270),(398,400),(397,480),(402,664),(392,674),(375,670),(369,560),(366,470),(368,440),(369,405),(374,300),(378,250)],
         [(352,164),(394,118),(400,150),(394,236),(350,287)]]

DUST = 890,400,1480,640  # bright specks of dust in the air over the sofa: on a still picture they look like holes

def webp(a, q): return base64.b64encode(cv2.imencode('.webp',a,[cv2.IMWRITE_WEBP_QUALITY,q])[1]).decode()

def fit():
    a = cv2.imread(sys.argv[2]); h,w = a.shape[:2]; k = GUIDE[1]/H; sx,sy = w/GUIDE[0]*k,h/H
    M = np.float32([[sx/Q,0,(GUIDE[0]-W*k)/2*w/GUIDE[0]+sx/Q/2-.5],[0,sy/Q,sy/Q/2-.5]])
    a = cv2.warpAffine(cv2.GaussianBlur(a,(0,0),.45),M,(W*Q,H*Q),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
    x0,y0,x1,y1 = [v*Q for v in DUST]; c = a[y0:y1,x0:x1]; d = c.max(-1).astype(int)-cv2.medianBlur(c,11).max(-1); _,l,s,_ = cv2.connectedComponentsWithStats((d>14).astype(np.uint8))
    spot = np.r_[False,(s[1:,4]<70)&(s[1:,2]<11)&(s[1:,3]<11)&(s[1:,2]>1)&(s[1:,3]>1)][l]; a[y0:y1,x0:x1] = cv2.inpaint(c,cv2.dilate(spot.astype(np.uint8),np.ones((5,5),np.uint8)),4,cv2.INPAINT_TELEA)
    cv2.imwrite(sys.argv[3],a)

def pack():
    a = cv2.imread(sys.argv[2]+'/sofa.png'); bare = cv2.imread(sys.argv[2]+'/bare.png'); d = np.abs(a.astype(int)-bare).max(-1)>0; y,x = np.where(d); X0,Y0,X1,Y1 = [int(v)//Q for v in (x.min()-24,y.min()-24,x.max()+26,y.max()+26)]
    x0,y0,x1,y1 = BOX; c = a[y0*Q:y1*Q,x0*Q:x1*Q]; m = np.zeros(c.shape[:2],np.uint8)
    for q in CHAIR: cv2.fillPoly(m,[np.array(q)*16],255,cv2.LINE_AA,4)
    piece = lambda im,x0,y0,x1,y1,q: dict(at=[x0,y0],size=[x1-x0,y1-y0],image=webp(im,q))
    open(sys.argv[3],'w').write('window.SET='+json.dumps(dict(room=webp(a,88),bare=piece(bare[Y0*Q:Y1*Q,X0*Q:X1*Q],X0,Y0,X1,Y1,88),chair=piece(np.dstack([c,m]),*BOX,92))))

{'fit':fit,'pack':pack}[sys.argv[1]]()
