"""Reads a film of Sera walking round a path drawn on the floor: where she stands in every drawing, which way she goes and the moment of the step.
Usage: python3 round.py OUT.json [slant]   (from the klasa-f directory): the square, or with slant the square standing on its corner. Angles: 0 to the viewer, 90 to the left of the picture, 180 away. Phase: 0 her left heel strikes, 0.5 her right one."""
import json, sys
import cv2, numpy as np
SLANT = sys.argv[2:]==['slant']
FILM = 'films/room_slant/film.mp4' if SLANT else 'films/room_round/film.mp4'
F,TOP,EYE,TALL = 2200,-55,2.,1.62          # the camera the first picture was drawn with, and her height
START = [0,0,12,35,55,70,80,88]            # she stands with her face to the viewer first and turns with the first step
# The drawings with a heel strike: from the film. In the corner towards the viewer the film changes her legs over, so the count starts again there.
STRIKES = [(2,0),(7,.5),(12,1),(17,1.5),(22,2),(27,2.5),(32,3),(37,3.5),(42,4),(46.9,4.49),(47,4),(52,4.5),(57,5),(62,5.5),(67,6),(72,6.5),(77,7),(82,7.5),(87,8),(92,8.5),(97,9),(101.9,9.49),(102,9),(107,9.5),(112,10),(117,10.5),(122,11)]
if SLANT:
    START = [0,0,10,20,29,36,41,45]
    STRIKES = [(7,0),(12,.5),(17,1),(22,1.5),(27,2),(32,2.5),(37,3),(42,3.5),(47,4),(52,4.5),(57,5),(62,5.5),(67.8,6),(72.8,6.5),(78,7),(83,7.5),(88,8),(93,8.5),(98,9),(103,9.5),(108,10),(113,10.5),(118.8,11)]

def boxes():
    c = cv2.VideoCapture(FILM); o = []; i = 0
    while True:
        ok,f = c.read()
        if not ok: break
        if i%3==1:
            b = f.astype(np.int16); m = cv2.morphologyEx((b[...,1]-np.maximum(b[...,0],b[...,2])<18).astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8)); n,l,s,_ = cv2.connectedComponentsWithStats(m); k = 1+np.argmax(s[1:,4]); x,y,w,h = s[k][:4]
            row = lambda t: (lambda q:(q[0]+q[-1])/2)(np.where(l[y+int(h*t)]==k)[0]); o.append((np.mean([row(t) for t in (.5,.53,.56)]),y,h))
        i += 1
    return np.array(o,float)

soft = lambda v,s: (lambda r,w: np.array([(v[np.clip(np.arange(i-r,i+r+1),0,len(v)-1)]*w).sum()/w.sum() for i in range(len(v))]))(int(3*s),np.exp(-np.arange(-int(3*s),int(3*s)+1)**2/2/s**2))

def main():
    o = boxes(); n = len(o); depth = F*TALL/soft(o[:,2],1.5); x = soft((o[:,0]-960)*depth/F,1); p = np.stack([x,depth],1); t = np.gradient(p,axis=0); t = np.stack([soft(t[:,0],1),soft(t[:,1],1)],1)
    a = np.degrees(np.arctan2(-t[:,0],-t[:,1])); go = np.r_[np.hypot(*np.diff(p,axis=0).T),.12]; k = np.arange(n); ph = np.interp(k,*np.array(STRIKES).T)
    # Before her first heel strike she comes out of standing: half a step.
    if SLANT: ph[:7] = np.interp(k[:7],[2,7],[-.5,0])
    ph %= 1
    # The slanting path is straight for the eye, not on the floor, so its directions are taken as the eye sees them.
    if SLANT: t = np.stack([np.gradient(p[:,0]/depth),np.gradient(np.log(depth))],1); t = np.stack([soft(t[:,0],1),soft(t[:,1],1)],1); a = np.degrees(np.arctan2(-t[:,0],-t[:,1]))
    a[:len(START)] = START; near = np.round((a-45*SLANT)/90)*90+45*SLANT; a = np.where(np.abs(a-near)<9,near,a)
    D = [dict(frame=int(3*i+1),x=round(float(960+p[i,0]*F/p[i,1]),2),y=round(float(TOP+EYE*F/p[i,1]),2),metre=round(float(F/p[i,1]),2),a=round(float((a[i]+180)%360-180),1),p=round(float(ph[i]),3),go=round(float(go[i]),3)) for i in k]
    json.dump(dict(film=FILM,drawings=D),open(sys.argv[1],'w')); print(' '.join(f"{i}:{q['a']:.0f}/{q['p']:.1f}/{q['go']:.2f}" for i,q in enumerate(D)))

main()
