"""Sera's eyes drawn by hand from simple shapes laid on each other: ellipses for the iris, and a few smooth curves for the lashes and the lids.
shut: the upper lashes and the fold of the shut eye, after the picture of her with her eyes closed. They have as many curves as the open ones, so a blink moves each point from one to the other. edge: which of those curves are the lower edge of the lashes; outer: the side away from the nose.
Coordinates: sixths of a pixel of her drawing, from the corner given for each eye."""
import re
import cv2, numpy as np
import fit

SIXTH = 6
LEFT = dict(at=(2905,1060), tilt=-3, edge=(5,9), outer=-1,
    lid='M865 253C960 180 1090 125 1260 118C1450 112 1640 130 1740 165C1850 205 1900 280 1870 350C1855 420 1800 465 1750 450C1715 440 1700 425 1692 418C1640 350 1590 300 1530 262C1380 240 1180 240 1015 243Z',
    white='M392 605C385 700 400 800 480 912C540 990 640 1080 780 1137C900 1180 1230 1200 1490 1130C1600 1090 1680 930 1678 755L1465 580C1200 440 700 420 392 605Z',
    shade='M412 765C500 722 620 688 760 665L1440 738C1530 745 1620 775 1674 805C1677 790 1678 772 1678 755L1465 580C1200 440 700 420 392 605C386 660 395 715 412 765Z',
    ring=(1094,622,376,461), iris=(1092,630,312,400), dim=(1130,1010,430,300), light=(1140,1010,300,268), glow=(1130,990,150,132), pupil=(1112,708,105,108), spark=(912,618,104,58),
    lash='M540 358C720 340 900 338 1060 350C1230 368 1390 408 1510 462C1620 515 1690 590 1752 664C1690 622 1640 585 1592 566C1650 640 1710 730 1764 825C1690 755 1570 645 1462 590C1320 525 1120 484 960 486C810 490 560 530 395 612C380 700 400 805 480 912C375 855 290 735 210 630C160 602 120 585 78 567C145 562 210 553 260 530C210 520 150 500 108 475C170 480 240 478 303 464C275 450 240 435 215 417C290 426 385 422 444 396C405 383 375 360 362 328C405 354 470 362 540 358Z',
    fold='M1015 242C1180 236 1380 240 1530 262C1590 310 1650 360 1692 418C1630 380 1570 330 1500 308C1350 280 1200 262 1015 242Z',
    low='M775 1135C950 1180 1250 1200 1495 1127C1400 1190 1250 1216 1110 1216C1000 1214 890 1196 815 1174L797 1189Z M537 983L571 1018C540 1025 510 1045 481 1067C500 1035 522 1010 537 983Z M630 1070L702 1105C675 1115 650 1130 623 1146C632 1120 636 1095 630 1070Z',
    shut=dict(lash='M540 848C700 895 850 935 1060 935C1220 933 1370 915 1490 890C1560 875 1640 845 1708 878C1675 878 1645 880 1632 900C1660 930 1715 955 1752 983C1660 984 1620 976 1480 1022C1330 1070 1170 1106 1010 1106C965 1108 920 1108 875 1107C840 1115 805 1128 765 1139C795 1118 840 1100 770 1096C710 1112 650 1132 598 1145C625 1118 655 1092 692 1074C610 1046 560 1030 388 1066C430 1048 470 1030 507 1008C430 965 400 955 203 945C290 935 350 900 427 842C415 828 398 815 380 803C430 820 490 834 540 848Z',
        fold='M1120 790C1250 780 1420 754 1560 751C1610 751 1655 762 1690 780C1640 784 1590 780 1540 783C1400 788 1260 798 1120 790Z'),
    see=dict(lid=(1300,190),white=(1560,900),shade=(500,650),ring=(748,700),iris=(1290,660),dim=(860,800),light=(1240,820),glow=(1130,940),pupil=(1112,720),spark=(900,620),lash=(700,420)))
RIGHT = dict(at=(3420,1060), tilt=-5, edge=(14,19), outer=1,
    lid='M850 186C600 140 350 115 180 138C80 150 50 170 10 215C-40 270 -80 340 -98 400C-105 450 -70 468 -20 465C100 460 250 390 400 325C480 290 560 260 640 240C720 225 800 205 850 186Z',
    white='M220 705C210 780 210 850 240 930C290 1040 350 1085 420 1120C560 1170 800 1187 1090 1142C1200 1112 1330 1030 1420 930C1470 850 1500 740 1522 590C1300 480 1000 460 640 500C480 540 330 640 220 705Z',
    shade='M215 828C290 795 360 770 430 758L1170 692C1290 698 1400 715 1486 744C1502 700 1515 650 1522 590C1300 480 1000 460 640 500C480 540 330 640 220 705C213 750 212 790 215 828Z',
    ring=(799,659,374,416), iris=(794,655,311,370), dim=None, light=(800,1000,345,250), glow='M657 878C700 955 880 955 922 878C955 920 966 950 950 988C880 1025 710 1025 640 992C620 950 630 915 657 878Z', rim=(788,712,108,123), pupil=(788,693,110,117), spark=(615,640,94,57),
    lash='M130 617C290 480 420 405 600 370C800 330 1000 330 1190 336C1270 345 1340 358 1400 370C1470 372 1530 355 1583 326C1552 360 1500 385 1452 398C1490 428 1540 447 1590 456C1645 455 1695 440 1736 407C1700 442 1655 462 1612 470C1640 484 1660 502 1685 513C1720 518 1755 518 1790 516L1795 550C1745 582 1705 625 1672 680C1620 775 1560 840 1500 872C1465 893 1435 918 1399 949C1440 900 1478 840 1487 750C1505 690 1518 645 1523 598C1400 540 1260 502 1150 500C900 488 690 508 500 563C380 615 230 690 131 768C180 690 245 620 287 547C230 562 180 588 130 617Z',
    fold='M1226 209C1050 188 800 185 560 215C420 235 330 265 255 295C210 330 165 365 134 398C230 345 320 300 420 270C650 226 950 215 1226 209Z',
    low='M415 1119C560 1165 850 1190 1096 1140L1122 1168C1020 1195 900 1207 800 1207C650 1200 520 1168 415 1119Z M1385 975C1415 968 1440 980 1463 996C1430 996 1405 990 1385 975Z M1312 1043C1325 1030 1335 1025 1345 1022C1380 1040 1400 1060 1416 1084C1380 1068 1345 1057 1312 1043Z M1182 1109C1200 1095 1210 1090 1222 1087C1245 1105 1260 1130 1272 1154C1240 1138 1210 1127 1182 1109Z',
    shut=dict(lash='M140 880C230 850 330 880 560 912C700 930 870 933 1000 915C1120 898 1240 868 1350 835C1400 820 1450 807 1497 797C1475 812 1455 826 1438 840C1480 870 1520 900 1560 915C1590 926 1625 932 1658 937C1590 955 1440 945 1412 965C1435 976 1460 984 1485 996C1440 1000 1370 990 1330 1016C1380 1042 1430 1054 1478 1062C1400 1070 1330 1062 1278 1042C1230 1056 1180 1068 1128 1077C1155 1098 1180 1118 1205 1139C1150 1118 1095 1096 1055 1093C1025 1094 1000 1100 970 1103C915 1105 855 1105 800 1100C650 1088 520 1062 400 1030C310 1004 230 970 112 990C160 960 220 930 247 893C215 880 175 880 140 880Z',
        fold='M820 790C740 784 650 774 560 765C480 757 400 749 320 750C265 752 210 762 178 780C250 786 320 780 400 782C540 788 680 800 820 790Z'),
    see=dict(lid=(60,330),white=(420,1000),shade=(300,740),ring=(1135,700),iris=(1000,650),light=(680,840),glow=(800,980),rim=(790,824),pupil=(780,700),spark=(610,640),lash=(900,420)))

def path(d):
    """M, L, C and Z with absolute numbers -> closed rows of cubics."""
    out = []
    for piece in re.findall(r'M[^M]+',d):
        row = []; at = None
        for k,nums in re.findall(r'([MLC])([^MLCZ]*)',piece):
            v = np.array(nums.replace(',',' ').split(),float).reshape(-1,2)
            if k=='M': at = first = v[0]
            elif k=='L': row += [np.array([a,a+(b-a)/3,b-(b-a)/3,b]) for a,b in zip(np.vstack([at[None],v[:-1]]),v)]; at = v[-1]
            else:
                for q in v.reshape(-1,3,2): row.append(np.vstack([at,q])); at = q[-1]
        if np.abs(at-first).max()>1e-6: row.append(np.array([at,at+(first-at)/3,first-(first-at)/3,first]))
        out.append(np.array(row))
    return out

def bottom(d, n=32):
    """How far down the white goes: the first x, the step, and the heights."""
    p = np.vstack([fit.points(c,60) for c in path(d)]); p = p[np.argsort(p[:,1])]; x0,x1 = p[:,0].min(),p[:,0].max(); step = (x1-x0)/n; return [round(x0,1),round(step,2),*[round(float(p[np.abs(p[:,0]-x0-step*i)<step*.6,1].max())) for i in range(n+1)]]

def eye(a, e):
    """One eye as layers from the back to the front, each a name, a colour and a path or an ellipse (x, y, half width, half height, turn).
    The iris lies inside the white, so it can move behind the lids; what is in it lies inside the iris."""
    at = np.array(e['at'],float); out = dict(at=e['at'],bottom=bottom(e['white']),edge=e['edge'],outer=e['outer'],below=[],iris=[],above=[])
    def add(where, name, like=None):
        if not e.get(name): return
        x,y = np.round(at+np.array(e['see'][like or name])/SIXTH).astype(int); v = e[name]; out[where].append(dict(name=name,rgb=np.median(a[y-3:y+4,x-3:x+4,:3].reshape(-1,3),0).astype(float),**(dict(d=v) if isinstance(v,str) else dict(e=[*v,e['tilt'] if name=='spark' else 0]))))
    for name in ('lid','white','shade'): add('below',name)
    for name in ('ring','iris','dim','light','glow','rim','pupil','spark'): add('iris',name)
    for name in ('lash','fold','low'): add('above',name,'lash')
    for p in out['above']:
        if p['name'] in e['shut']: p['shut'] = e['shut'][p['name']]; assert [len(c) for c in path(p['shut'])]==[len(c) for c in path(p['d'])]
    return out

def eyes(a): return [eye(a,LEFT),eye(a,RIGHT)]

def tag(p):
    fill = '#%02x%02x%02x'%tuple(int(round(v)) for v in p['rgb'][::-1])
    if 'd' in p: return f'<path fill="{fill}" d="{p["d"]}"/>'
    x,y,w,h,t = p['e']; return f'<ellipse fill="{fill}" cx="{x}" cy="{y}" rx="{w}" ry="{h}"'+(f' transform="rotate({t} {x} {y})"' if t else '')+'/>'

def svg(pair, k, x, y):
    """The eyes as SVG layers for a file whose pixel is 1/k of a pixel of her drawing, from (x, y)."""
    out = ''
    for i,e in enumerate(pair):
        by = {p['name']:p for w in ('below','iris','above') for p in e[w]}; put = lambda w: '\n'.join(map(tag,w)); within = [p for p in e['iris'] if p['name'] in ('dim','light','glow')]; first = e['iris'][:2]; last = [p for p in e['iris'][2:] if p not in within]
        out += f'<g id="eye{i}" transform="translate({e["at"][0]*k-x:.2f} {e["at"][1]*k-y:.2f}) scale({k/SIXTH:.6f})">\n<clipPath id="open{i}">{tag(by["white"])}</clipPath><clipPath id="round{i}">{tag(by["iris"])}</clipPath>\n{put(e["below"])}\n<g clip-path="url(#open{i})"><g id="iris{i}">\n{put(first)}\n<g clip-path="url(#round{i})">{put(within)}</g>\n{put(last)}\n</g></g>\n{put(e["above"])}\n</g>\n'
        out += f'<g id="shut{i}" display="none" transform="translate({e["at"][0]*k-x:.2f} {e["at"][1]*k-y:.2f}) scale({k/SIXTH:.6f})">\n{put([dict(p,d=p["shut"]) for p in e["above"] if "shut" in p])}\n</g>\n'
    return out

def bare(a, pair):
    """Her drawing without its eyes: skin in their place, up to the hair around them."""
    h,w = a.shape[:2]; m = np.zeros((h,w),np.uint8); t = np.linspace(0,1,24)[:,None]
    for e in pair:
        for c in [q/SIXTH+np.array(e['at']) for p in e['below']+e['above'] for q in path(p['d'])]: cv2.fillPoly(m,[np.rint(16*np.concatenate([(1-t)**3*b[0]+3*(1-t)**2*t*b[1]+3*(1-t)*t*t*b[2]+t**3*b[3] for b in c])).astype(np.int32)],1,shift=4)
    x0,y0,bw,bh = cv2.boundingRect(m); s = np.s_[y0-60:y0+bh+60,x0-60:x0+bw+60]; f = a[s][...,:3].astype(np.float32); m = m[s]; k = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2)
    dark = (f.max(-1)<150)&(cv2.dilate(m,k(3))==0); n,lab,st,_ = cv2.connectedComponentsWithStats(dark.astype(np.uint8)); hair = cv2.dilate(np.isin(lab,1+np.flatnonzero(st[1:,4]>400)).astype(np.uint8),k(3))>0
    hole = (cv2.dilate(m,k(6))>0)&~hair; skin = (~hole&(f[...,0]>175)&(f[...,2]>240)).astype(np.float32); g = lambda v: cv2.GaussianBlur(v,(0,0),25); fill = np.dstack([g(f[...,i]*skin) for i in range(3)])/np.maximum(g(skin),1e-4)[...,None]
    a = a.copy(); a[s][...,:3][hole] = fill[hole].round().clip(0,255); return a
