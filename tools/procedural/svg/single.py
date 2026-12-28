"""Sera from the page as SVG files for a vector editor: single.py OUT [NAME/K[=FILE] ...], for example single.py OUT stand room walk/12=walk lie/97=sleep. Every file of her is at the same scale, 2000 pixels to a metre."""
import json, os, re, sys

DATA = f'{os.path.dirname(os.path.abspath(__file__))}/../../../web/sera/data'
PER = dict(walk=700,desk=2.25*1600/4.52,write=2.70703*1600/4.52,sit=1.9*1600/5.15,lie=2.18*1600/5.15)     # film pixels to a metre, as in bent.py
PAPER = {'#2c3a60','#dccdb8'}                       # the words and the shadow on the page she writes on
read = lambda f: (lambda t: json.loads(t[t.index('{'):t.rindex('}')+1]))(open(f'{DATA}/{f}').read())
layer = lambda name,body,more='': f'<g id="{name}" inkscape:groupmode="layer" inkscape:label="{name}"{more}>\n{body}\n</g>'

def shapes(rows, ramps):
    out = []
    for fill,d,*_ in rows:
        if not isinstance(fill,str): ramps.append('<linearGradient id="r%d" gradientUnits="userSpaceOnUse" x1="%s" y1="%s" x2="%s" y2="%s"><stop stop-color="%s"/><stop offset="1" stop-color="%s"/></linearGradient>'%(len(ramps),*fill)); fill = f'url(#r{len(ramps)-1})'
        out.append(f'<path fill="{fill}" d="{d}"/>')
    return '\n'.join(out)

def ends(d):
    """The box around the knots and handles of a path (M, then relative c)."""
    X,Y = [],[]
    for part in re.findall(r'M[^M]*',d):
        v = [int(q) for q in re.findall(r'-?\d+',part)]; x,y = v[:2]; X.append(x); Y.append(y)
        for i in range(2,len(v)-5,6): X += [x+v[i+j] for j in (0,2,4)]; Y += [y+v[i+j] for j in (1,3,5)]; x,y = x+v[i+4],y+v[i+5]
    return min(X),min(Y),max(X),max(Y)

def file(path, box, metre, ramps, body):
    x,y,w,h = box; k = 2000/metre
    open(path,'w').write(f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" width="{w*k:.0f}" height="{h*k:.0f}" viewBox="{x} {y} {w} {h}" fill-rule="evenodd">\n'+(f'<defs>{"".join(ramps)}</defs>\n' if ramps else '')+'\n'.join(body)+'\n</svg>\n'); print(path,os.path.getsize(path)//1000,'kB')

def tag(p, d='d'):
    if d in p: return f'<path fill="{p["fill"]}" d="{p[d]}"/>'
    x,y,w,h,t = p['e']; return f'<ellipse fill="{p["fill"]}" cx="{x}" cy="{y}" rx="{w}" ry="{h}"'+(f' transform="rotate({t} {x} {y})"' if t else '')+'/>'

def stand(path):
    """She stands: colours, shadows, lines, what is drawn by hand, and the eyes open and (hidden) shut."""
    s = read('lines.js')['sera']; u = s['unit']; a,b,c = s['layers']; ramps,at = [],[0,a,a+b,a+b+c,len(s['shapes'])]; body = [layer(n,shapes(s['shapes'][i:j],ramps)) for n,i,j in zip(('colours','shadows','lines','details'),at,at[1:])]; opened,shut = [],[]
    for i,e in enumerate(s['eyes']):
        by = {p['name']:p for w in ('below','iris','above') for p in e[w]}; place = f' transform="scale({u}) translate({e["at"][0]} {e["at"][1]}) scale({e["k"]})"'; put = lambda w,d='d': '\n'.join(tag(p,d) for p in w); inner = lambda p: f'<g clip-path="url(#round{i})">{tag(p)}</g>' if p['name'] in ('dim','light','glow') else tag(p)
        opened.append(f'<g id="eye{i}"{place}>\n<clipPath id="open{i}">{tag(by["white"])}</clipPath><clipPath id="round{i}">{tag(by["iris"])}</clipPath>\n{put(e["below"])}\n<g clip-path="url(#open{i})"><g id="iris{i}">\n'+'\n'.join(map(inner,e['iris']))+f'\n</g></g>\n{put(e["above"])}\n</g>')
        shut.append(f'<g id="lid{i}"{place}>\n'+put([p for p in e['above'] if 'shut' in p],'shut')+'\n</g>')
    file(path,(0,0,s['size'][0]*u,s['size'][1]*u),s['metre']*u,ramps,[*body,layer('eyes_open','\n'.join(opened)),layer('eyes_shut','\n'.join(shut),' style="display:none"')])

def room(path):
    """Her room without her: colours and lines, the furniture drawn on top."""
    s = read('lines.js')['room']; u = s['unit']; a,b = s['layers']; ramps,at = [],[0,a,a+b,len(s['shapes'])]
    body = [layer(n,shapes(s['shapes'][i:j],ramps)) for n,i,j in zip(('colours','lines','furniture'),at,at[1:]) if j>i]; w,h = s['size']
    file(path,(0,0,w*u,h*u),2000*u*w/3840,ramps,body)

def moving(path, key, art, unit):
    """A drawing of her in motion, one shape over the other as the page paints them."""
    while art[key][0]!='[': key = art[key]
    x,y,k,w,h,rows,*more = json.loads(art[key]); rows = [r for r in rows if not (key.startswith('write/') and r[0] in PAPER)]; ramps = []; under = []
    for name in (more[0] if more else []):
        a,b,_,_,_,own = json.loads(art[name])[:6]; dx,dy = round((a-x)*unit),round((b-y)*unit); under += [[c,re.sub(r'M(-?\d+) (-?\d+)',lambda m: f'M{int(m[1])+dx} {int(m[2])+dy}',d)] for c,d,*_ in own]
    x0,y0,x1,y1 = zip(*(ends(r[1]) for r in under+rows)); box = min(x0)-8,min(y0)-8,max(x1)-min(x0)+16,max(y1)-min(y0)+16
    file(path,box,PER[key.split('/')[0]]/k*unit,ramps,[*([layer('boots_on_floor',shapes(under,ramps))] if under else []),layer('sera',shapes(rows,ramps))])

if __name__ == '__main__':
    out,*keys = sys.argv[1:]; keys = keys or ['stand']; os.makedirs(out,exist_ok=True); known = read('moves.js'); art = {}
    if set(keys)-{'stand','room'}:
        for f in known['files']: art.update(read(f.split('?')[0]))
    for key in keys: key,_,name = key.partition('='); path = f'{out}/sera_{name or key.replace("/","_")}.svg'; stand(path) if key=='stand' else room(f'{out}/room.svg') if key=='room' else moving(path,key,art,known['unit'])
