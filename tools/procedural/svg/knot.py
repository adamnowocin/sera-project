"""The knot of Sera's ribbon, drawn by hand on top of the traced lines: a rounded block over the ends of the lines that meet behind it. Coordinates: pixels in her box (lines.py)."""
import numpy as np
from shapely.geometry import Polygon
import fit, hands, ink

EDGE = (1036,1455),(1046,1450.5),(1062,1449),(1078,1450),(1088,1454.5),(1092.5,1465),(1093.7,1480),(1092.5,1497),(1089.5,1515),(1084.5,1531),(1077,1538),(1062,1540),(1048,1538.5),(1041,1531),(1035.5,1515),(1032,1497),(1030.8,1480),(1031.8,1465)
WIDTH = 8.; DARK,LIGHT,SHADE = (1032,1490),(1060,1480),(1060,1522)

def shapes(a):
    at = lambda p: np.median(a[p[1]-2:p[1]+3,p[0]-2:p[0]+3,:3].reshape(-1,3),0).astype(float); g = Polygon(fit.points(hands.smooth(EDGE,True))); low = Polygon(fit.points(hands.smooth([(1000,1503),(1040,1505),(1062,1507),(1080,1506),(1120,1498)])).tolist()+[(1120,1560),(1000,1560)]); return [(at(c),ink.outlines(q)) for c,q in ((DARK,g.buffer(WIDTH/2)),(LIGHT,g.buffer(-WIDTH/2)),(SHADE,g.buffer(-WIDTH/2).intersection(low)))]
