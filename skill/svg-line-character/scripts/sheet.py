"""Cuts a sheet of poses with a transparent background into figures and writes the list that draw.py takes.
python3 sheet.py SHEET.png OUT_DIR --names front,side,back --palette DIR/palette.json --standing 3900
python3 sheet.py SHEET.png OUT_DIR --layout layout.json --number 1 --palette DIR/palette.json      for a sheet drawn over a guide of frames.py
--standing: how many pixels of this sheet the character is tall when standing straight; all its figures are read at that one scale.
Writes OUT_DIR/NAME.png for every figure, OUT_DIR/poses-SHEET.json and a numbered OUT_DIR/seen-SHEET.jpg."""
import argparse, json, os, sys
import cv2, numpy as np
sys.dont_write_bytecode = True
from draw import picture
from look import save, BACK

def figures(a, least=.02):
    """The figures of a sheet from left to right, row after row: which pixels are theirs. Small loose pieces go to the figure they are nearest to."""
    n,l,s,mid = cv2.connectedComponentsWithStats((a>127).astype(np.uint8)); big = [i for i in range(1,n) if s[i,4]>least*s[1:,4].max()]; rows = []
    for i in sorted(big,key=lambda i: s[i,1]+s[i,3]):
        row = next((r for r in rows if abs(s[r[0],1]+s[r[0],3]-s[i,1]-s[i,3])<.3*s[r[0],3]),None); row.append(i) if row else rows.append([i])
    order = [i for r in rows for i in sorted(r,key=lambda i: s[i,0])]; to = {i:[i] for i in order}
    for i in range(1,n):
        if i in to or s[i,4]<12: continue
        far = lambda b: max(0,s[b,0]-s[i,0]-s[i,2],s[i,0]-s[b,0]-s[b,2])+max(0,s[b,1]-s[i,1]-s[i,3],s[i,1]-s[b,1]-s[b,3]); b = min(order,key=far)
        if far(b)<.03*s[b,3]: to[b].append(i)
    return [(i,l,to[i]) for i in order]

if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument('sheet'); p.add_argument('out'); p.add_argument('--names'); p.add_argument('--palette'); p.add_argument('--standing',type=float); p.add_argument('--layout'); p.add_argument('--number',type=int,default=1); o = p.parse_args(); os.makedirs(o.out,exist_ok=True)
    c,a = picture(o.sheet); H,W = a.shape; found = figures(a); stem = os.path.splitext(os.path.basename(o.sheet))[0]; poses = []; see = c.copy(); see[a<128] = BACK
    if o.layout:
        L = json.load(open(o.layout)); cells = [q for q in L['cells'] if q['sheet']==o.number]; r = W/L['size'][0]
        if abs(H/L['size'][1]/r-1)>.02: sys.exit(f'the sheet is {W} x {H}, the guide was {L["size"][0]} x {L["size"][1]}: another shape, so nothing can be placed by it')
        if len(found)!=len(cells): print(f'{len(found)} figures found, {len(cells)} were laid out: two may touch, or one is missing. Look at the picture.',flush=True)
    names = o.names.split(',') if o.names else []
    for n,(i,l,own) in enumerate(found):
        m = np.isin(l,own); y,x = np.nonzero(m); d = 12; x0,y0,x1,y1 = max(0,x.min()-d),max(0,y.min()-d),min(W,x.max()+d+1),min(H,y.max()+d+1); near = cv2.dilate(m[y0:y1,x0:x1].astype(np.uint8),np.ones((5,5),np.uint8)); more = dict(standing=o.standing) if o.standing else {}; name = names[n] if n<len(names) else f'{stem}-{n+1}'
        if o.layout:
            q = min(cells,key=lambda q: abs((x0+x1)/2/r-q['x']-q['w']/2)+abs((y0+y1)/2/r-q['y']-q['h']/2)); name = q['name']; k = q['k']*r; off = [((x0+d)/r-q['x']-q['pad'])/q['k'],((y1-d)/r-q['y']-q['h']+q['pad'])/q['k']]; more = dict(standing=L['standing']*k,anchor=[float(q['x']*r+(L['ground'][0]-q['film'][0])*k-x0),float(q['y']*r+(L['ground'][1]-q['film'][1])*k-y0)]); print(f'{name}: left edge {off[0]:+.1f}, feet {off[1]:+.1f} pixels of the film from where the guide has them'+('   LOOK AT THIS ONE' if max(map(abs,off))>.02*L['standing'] else ''),flush=True)
        cv2.imwrite(os.path.join(o.out,name+'.png'),np.dstack([c[y0:y1,x0:x1],a[y0:y1,x0:x1]*near])); poses.append(dict(name=name,picture=name+'.png',**more,**({'palette':os.path.relpath(os.path.abspath(o.palette),os.path.abspath(o.out))} if o.palette else {}))); cv2.rectangle(see,(int(x0),int(y0)),(int(x1),int(y1)),(60,60,230),max(2,W//900)); cv2.putText(see,name,(int(x0)+10,int(y0)+int(H*.03)),cv2.FONT_HERSHEY_SIMPLEX,H/1400,(255,255,255),max(2,W//900),cv2.LINE_AA)
    json.dump(poses,open(os.path.join(o.out,f'poses-{stem}.json'),'w'),indent=1); save(os.path.join(o.out,f'seen-{stem}.jpg'),cv2.resize(see,(1800,round(H*1800/W)),interpolation=cv2.INTER_AREA)); print(f'{len(poses)} figures: {", ".join(q["name"] for q in poses)}')
    tall = {q['name']:cv2.imread(os.path.join(o.out,q['picture']),-1).shape[0]-24 for q in poses}; big = max(tall.values()); stand = o.standing or (poses[0].get('standing') if o.layout and poses else None)
    if stand and big>1.12*stand: sys.exit(f'--standing {stand:.0f} is too small: a figure of this sheet is {big} pixels tall. Heights: {tall}')
    print('heights in pixels:',tall)
    if not o.standing and not o.layout: print('no --standing: each figure is read as if it stood straight. Right for one standing figure, wrong for a sheet with sitting or bending ones.')
