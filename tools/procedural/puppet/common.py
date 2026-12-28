"""Shared by the builders of the whole-body views: pictures as data, the face with separate eyes, the neck without hatching."""
import base64, os, sys
import cv2, numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import eyes

DRAW,OUT = os.path.join(HERE,'../../../assets/characters/sera_body'),os.path.join(HERE,'../../../web/sera/data')
def png64(im, q=90): return 'data:image/webp;base64,'+base64.b64encode(cv2.imencode('.webp',im,[cv2.IMWRITE_WEBP_QUALITY,q])[1]).decode()

def face(name, im, closed):
    e = eyes.split(name,im,closed); w,h = e['size']; fade = cv2.GaussianBlur(cv2.rectangle(np.zeros((h,w),np.float32),(34,34),(w-34,h-34),1,-1),(0,0),9)*255
    I = cv2.invertAffineTransform(e['M']); pack = lambda x: png64(np.dstack([x,fade.round().astype(np.uint8)]),92)
    return dict(size=[w,h],back=[round(float(v),5) for v in I.ravel()],eyes=e['eyes'],open=pack(e['base']),closed=pack(e['closed']))

# Hatching under the chin that the author does not want: outline of the place and the colour that covers it.
NECK = {
    'stand': [([(808,501),(825,493),(840,486),(850,479),(850,484),(840,492),(825,503),(811,510),(809,508)],(840,505))],
    'sit': [([(948,581),(967,573),(980,566),(997,553),(998,558),(983,571),(967,582),(951,589),(949,587)],(982,585))],
    'lie': [([(655,627),(680,623),(700,616),(704,620),(700,624),(680,628),(655,629)],(672,635))],
    'rig': [([(850,466),(867,457),(880,449),(892,440),(892,445),(880,456),(865,467),(853,474),(851,472)],(885,465))],
}
def clean_neck(name, im):
    for poly,(x,y) in NECK[name]:
        m = cv2.GaussianBlur(cv2.fillPoly(np.zeros(im.shape[:2],np.float32),[np.array(poly,np.int32)],1),(0,0),.8)[...,None]; im = (im*(1-m)+im[y,x].astype(np.float32)*m).round().astype(np.uint8)
    return im
