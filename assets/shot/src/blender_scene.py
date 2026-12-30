"""Generate Dyson sphere.blend in the current directory with Python and bpy 4.5.3.

Run python /path/to/blender_scene.py to build and check, or add --verify to
check an existing project without changing it. The build needs NumPy, SciPy,
trajectory.py and foundry.py. The saved scene is self-contained.
"""
import argparse
from collections import Counter
from itertools import combinations
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import bpy
import numpy as np
from mathutils import Matrix, Vector

import trajectory as tr

W, H, FPS, COUNT = 3840, 2160, 48, 2304
PROJECT = 'Dyson sphere.blend'
CUES = [(1,'Photosphere'),(145,'Solar limb'),(289,'Encirclement'),(769,'Veil'),(1585,'Totality'),
        (1873,'First light'),(2161,'Apertures')]
FREQUENCY = 4
CLOSE_UP = int(tr.holes[0])
SUN = .546
SOLAR_POLE = Vector((.204,.97778,.047)).normalized()
OMEGA = .0135
WIDE, DETAIL = 'Shell overview', 'Shutter detail'
PREVIEW = 2113


def unit(p):
    return p/np.linalg.norm(p)


def topology():
    """Weld face references, keeping the renderer’s craft and vertex order."""
    assert tr.FREQ==FREQUENCY==4 and tr.N==320
    assert tr.FPS==FPS and tr.COUNT==COUNT
    lookup, nodes, bays = {}, [], []
    for j,triangle in enumerate(tr.rest):
        ids = []
        for p in triangle:
            tag = tuple(np.round(p,10))
            if tag not in lookup:
                lookup[tag] = len(nodes)
                nodes.append(p)
            ids.append(lookup[tag])
        bays.append((j//16,tuple(ids)))
    pairs = Counter(tuple(sorted(p)) for _,tri in bays for p in combinations(tri,2))
    links = [[] for _ in nodes]
    for i,j in pairs:
        links[i].append(j)
        links[j].append(i)
    assert len(nodes)==162 and len(bays)==320 and len(pairs)==480
    assert set(pairs.values())=={2}
    assert Counter(map(len,links))=={5:12,6:150}
    return np.asarray(nodes),links,bays


def paint(name, rgb, metallic=0., roughness=.45, emission=0.):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.diffuse_color = (*rgb,1)
    mat.metallic = metallic
    mat.roughness = roughness
    tree = mat.node_tree
    bsdf = tree.nodes['Principled BSDF']
    if emission:
        mat.cycles.emission_sampling = 'NONE'
        tree.nodes.remove(bsdf)
        src = tree.nodes.new('ShaderNodeEmission')
        src.inputs[0].default_value = (*rgb,1)
        src.inputs[1].default_value = emission
        tree.links.new(src.outputs[0],tree.nodes['Material Output'].inputs['Surface'])
    else:
        bsdf.inputs['Base Color'].default_value = (*rgb,1)
        bsdf.inputs['Metallic'].default_value = metallic
        bsdf.inputs['Roughness'].default_value = roughness
    return mat


def palette():
    return [paint('Carbon seals',(.009,.013,.022),.24,.43),
            paint('Titanium',(.24,.30,.36),.81,.29),
            paint('Hammered copper',(.68,.225,.073),.78,.28),
            paint('Gold conductor',(.96,.55,.161),.78,.27),
            paint('Pressure rim',(1.,.193,.031),emission=1.65),
            paint('Hub glass',(.103,.62,1.),emission=3.6),
            paint('Blue steel',(.063,.103,.146),.77,.30),
            paint('Graphite',(.028,.040,.056),.60,.36),
            paint('Gunmetal',(.094,.111,.138),.71,.32),
            paint('Satin nickel',(.59,.64,.67),.75,.31),
            paint('Refractory bronze',(.285,.106,.051),.79,.39),
            paint('Radiator wells',(.004,.009,.013),.34,.44),
            paint('Molybdenum',(.166,.197,.244),.88,.32)]


def sphere_material():
    """A co-rotating, procedural surface with latitude-dependent shear."""
    mat = paint('Photosphere',(1.,.48,.096),emission=2.3)
    nt = mat.node_tree
    source = nt.nodes['Emission']
    link = nt.links.new

    def node(kind,name,x,y,op=None):
        n = nt.nodes.new('ShaderNode'+kind)
        n.name = n.label = name
        n.location = x,y
        if op:
            n.operation = op
        return n

    clock = node('Value','Plasma time',-3230,410)
    for f in (1,COUNT):
        clock.outputs[0].default_value = (f-1)/FPS
        clock.outputs[0].keyframe_insert(data_path='default_value',frame=f)
    for curve in nt.animation_data.action.fcurves:
        for key in curve.keyframe_points:
            key.interpolation = 'LINEAR'

    def rate(name,value,x,y):
        m = node('Math',name,x,y,'MULTIPLY')
        link(clock.outputs[0],m.inputs[0])
        m.inputs[1].default_value = value
        return m.outputs[0]

    coords = node('TexCoord','Local coordinates',-3450,75)
    normal = node('VectorMath','Unit sphere',-3230,75,'NORMALIZE')
    link(coords.outputs['Object'],normal.inputs[0])
    lat = node('VectorMath','Sine of latitude',-3010,75,'DOT_PRODUCT')
    link(normal.outputs[0],lat.inputs[0])
    lat.inputs[1].default_value = SOLAR_POLE
    square = node('Math','Latitude squared',-2800,65,'MULTIPLY')
    for k in range(2):
        link(lat.outputs['Value'],square.inputs[k])
    # The object already turns at the equatorial rate. In its local frame
    # sample ahead of the flow by the lag of the slower, higher latitudes.
    lag = node('Math','Latitude lag',-2570,255,'MULTIPLY')
    link(square.outputs[0],lag.inputs[0])
    link(rate('Pole lag',OMEGA*(1.-25./36.),-2800,315),lag.inputs[1])
    shear = node('VectorRotate','Differential rotation',-2340,35)
    shear.rotation_type = 'AXIS_ANGLE'
    shear.inputs['Axis'].default_value = SOLAR_POLE
    link(normal.outputs[0],shear.inputs['Vector'])
    link(lag.outputs[0],shear.inputs['Angle'])

    def plasma_field(name,vector,scale,speed,detail,x,y):
        noise = node('TexNoise',name,x,y)
        noise.noise_dimensions = '4D'
        noise.inputs['Scale'].default_value = scale
        noise.inputs['Detail'].default_value = detail
        noise.inputs['Roughness'].default_value = .63
        link(vector,noise.inputs['Vector'])
        # Blender scales W along with XYZ, so express turnover independently.
        link(rate(name+' rate',speed/scale,x-210,y-190),noise.inputs['W'])
        return noise

    transport = plasma_field('Rising cells',shear.outputs[0],8.7,.13,2.5,-1880,5)
    bend = node('VectorMath','Flow displacement',-1660,20,'MULTIPLY_ADD')
    link(transport.outputs['Color'],bend.inputs[0])
    bend.inputs[1].default_value = (.032,)*3
    bend.inputs[2].default_value = (-.016,)*3
    flow = node('VectorMath','Transported surface',-1440,50,'ADD')
    link(shear.outputs[0],flow.inputs[0])
    link(bend.outputs[0],flow.inputs[1])
    large = plasma_field('Active regions',flow.outputs[0],5.4,.041,5.,-1010,75)
    small = plasma_field('Granulation',flow.outputs[0],72.,.33,3.,-1010,-430)
    mix = node('Math','Plasma',-800,0,'MULTIPLY_ADD')
    link(small.outputs['Fac'],mix.inputs[0])
    mix.inputs[1].default_value = .53
    link(large.outputs['Fac'],mix.inputs[2])
    limb = node('LayerWeight','Glancing angle',-1030,290)
    limb.inputs[0].default_value = .5
    shade = node('Math','Limb darkening',-800,265,'MULTIPLY')
    link(limb.outputs['Facing'],shade.inputs[0])
    shade.inputs[1].default_value = .22
    diff = node('Math','Visible intensity',-595,30,'SUBTRACT')
    link(mix.outputs[0],diff.inputs[0])
    link(shade.outputs[0],diff.inputs[1])
    ramp = node('ValToRGB','Thermal colour',-370,30)
    ramp.color_ramp.elements[0].position = .47
    ramp.color_ramp.elements[0].color = (.022,.0019,.0008,1.)
    ramp.color_ramp.elements[1].position = 1.
    ramp.color_ramp.elements[1].color = (2.55,1.45,.761,1.)
    ramp.color_ramp.elements.new(.705).color = (.38,.026,.004,1.)
    ramp.color_ramp.elements.new(.854).color = (1.19,.295,.031,1.)
    link(diff.outputs[0],ramp.inputs[0])
    link(ramp.outputs[0],source.inputs['Color'])
    return mat


def add(col,name,data,location=(0,0,0)):
    ob = bpy.data.objects.new(name,data)
    ob.location = location
    col.objects.link(ob)
    return ob


def folder(parent,name):
    col = bpy.data.collections.new(name)
    parent.children.link(col)
    return col


# Mesh construction takes place in each craft's local X–Y plane. +Z points out.
# Dimensions below are fractions of the docking radius. All six hull shapes
# use the true geodesic chord lengths. No nonuniform object scaling is needed.
THROAT = .690
LIP = .452
RAIL = (1-THROAT)/(1-LIP)


def deck(x):
    """Offset from an edge, in units of the reference rail cross section."""
    return 1.-(1.-x)*RAIL


HINGE = deck(.460)
PIVOT_Z = .00732

LOCK_ARM = .845
LOCK_SIZE = .84
LOCK_Z = .0082


def when(t):
    return min(COUNT, round(t*FPS)+1)


def across(v):
    return np.array((-v[1],v[0]))


def regular(n,r,angle=0):
    theta = (math.tau/n)*np.arange(n)+angle
    return r*np.column_stack((np.cos(theta),np.sin(theta)))


def faces():
    points,_,facets = topology()
    for j,(sector,idx) in enumerate(facets):
        # Choose a repeatable first edge without ever mirroring a bay.
        order = [np.round(np.linalg.norm(points[idx[i]]-points[idx[i-1]]),8)
                 for i in range(3)]
        shape,indices = min((tuple(np.roll(order,-k)),tuple(np.roll(idx,-k)))
                            for k in range(3))
        xyz = points[list(indices)]
        center = xyz.mean(axis=0)
        a,b,c = xyz
        x = unit(b-a)
        z = unit(np.cross(x,c-a))
        rot = np.column_stack((x,np.cross(z,x),z))
        tri = ((xyz-center)@rot)[:,:2]
        yield j,sector,tuple(map(int,indices)),shape,tri,center,rot


class Parts:
    """Closed polygon solids, nested bevels and continuous annular profiles."""
    def __init__(self):
        self.vertices, self.polys, self.ids = [], [], []

    def ring(self,pts,z):
        base = len(self.vertices)
        self.vertices.extend(np.column_stack((pts,np.broadcast_to(z,len(pts)))))
        return list(range(base,len(self.vertices)))

    def face(self,idx,mat):
        self.polys.append(idx)
        self.ids.append(mat)

    def join(self,a,b,mat):
        for j in range(len(a)):
            self.face((a[j-1],a[j],b[j],b[j-1]),mat)

    def profile(self,outlines,base=0,top=None,loop=False):
        # Each successive material colors the surface leading to that ring.
        lower = self.ring(*outlines[0][:2])
        prev = lower
        for xy,z,mat in outlines[1:]:
            upper = self.ring(xy,z)
            self.join(prev,upper,mat)
            prev = upper
        if loop:
            self.join(prev,lower,base)
        else:
            self.face(lower[::-1],base)
            self.face(prev,outlines[-1][2] if top is None else top)

    def rim(self,tri,*stages,base=0):
        self.profile([(tri*deck(r),z,m) for r,z,m in stages],base=base,loop=True)

    def solid(self,pts,z,h,m,side=7,edge=None,cut=.1,base=0):
        layers = [(pts,z,0),(pts,h if edge is None else h-min(.0007,(h-z)*.28),side)]
        if edge is not None:
            layers.append((pts*(1-cut)+pts.mean(axis=0)*cut,h,edge))
        self.profile(layers,top=m,base=base)

    def bar(self,point,u,w,d,z,h,mat,side=7,edge=None):
        x,y = u*(w*.5),across(u)*(d*.5)
        self.solid(point+np.array([-x-y,x-y,x+y,y-x]),z,h,mat,side,edge)

    def boss(self,c,n,layers,top=None):
        poly = regular(n,1.,math.pi/n)
        self.profile([(c+poly*r,z,m) for r,z,m in layers],top=top)

    def mesh(self,name,mats):
        m = bpy.data.meshes.new(name)
        m.from_pydata(self.vertices,[],self.polys)
        colors = sorted(set(self.ids))
        for k in colors:
            m.materials.append(mats[k])
        m.polygons.foreach_set('material_index',np.array([colors.index(i) for i in self.ids],dtype='i'))
        m.update()
        if m.validate(verbose=True):
            raise RuntimeError('Invalid mesh '+name)
        return m


def shoulder(h,p,rng):
    """Three swept, bevelled nose fairings carry the docking collars."""
    start = len(h.vertices)
    x,y = unit(p),across(unit(p))
    length = np.linalg.norm(p)
    contour = np.array([(.490,-.07),(.545,-.127),(.695,-.096),(.881,-.038),
                        (.944,-.012),(.944,.012),(.881,.038),(.695,.096),
                        (.545,.127),(.490,.07)])
    mid = np.array([.69,0])
    def hull(scale):
        xy = (contour-mid)*scale+mid
        return length*(xy[:,:1]*x+xy[:,1:]*y)
    h.profile([(hull(1.),.0034,0),(hull(1.),.0065,7),
               (hull(.963),.0073,2),(hull(.935),.0073,10),
               (hull(.931),.0082,0),(hull(.873),.0112,6),
               (hull(.837),.0117,12),(hull(.806),.0117,7),
               (hull(.793),.0126,8)],top=6)
    # Split thermal straps and the indicators on either side.
    for side in (-1,1):
        s = p*.576+side*y*.052*length
        h.bar(s,x,.012,.0034,.01245,.0132,0)
        h.bar(s,x,.0094,.0014,.0132,.0135,3,2)
        h.bar(s-x*.003,x,.002,.0016,.0135,.0137,4)
    h.bar(p*.841,x,.012,.0039,.0125,.0131,2,10,3)
    loc = .707*p
    h.boss(loc,18,[(.013,.0092,0),(.013,.0129,7),(.0124,.01355,2),
                   (.01185,.01376,3),(.01072,.01376,10),
                   (.0106,.0141,1),(.00987,.0141,7),(.00972,.01362,0)],0)
    corner = np.array(h.vertices[start:])
    corner[:,:2] = p+RAIL*(corner[:,:2]-p)
    h.vertices[start:] = corner

    # A terraced hexagonal tower stands on the sloped bronze base. Its
    # height varies among the hull forms, with taller antennae on the rim.
    loc = deck(.707)*p
    length = np.linalg.norm(p)
    r = min(length*.060,.0105)
    h.boss(loc,6,[(r,.0126,0),(r,.0187,6),(.937*r,.0196,1),
                  (.936*r,.021,8),(.84*r,.021,2),(.84*r,.0235,7),
                  (.775*r,.0243,12),(.744*r,.026,1),(.711*r,.0262,6)])
    for n,direction in enumerate(regular(17,1.)):
        c = loc+direction*(r*.865)
        height = rng.uniform(.025,.037)
        h.bar(c,direction,.0026,.00172,.020,height,(6,12,8)[n%3],7)
        if n%4==0:
            h.bar(c,direction,.0021,.00117,height,height+.00052,4 if n%3 else 5,2)
    rise = rng.uniform(.017,.040)
    for n in range(5):
        base = .026+n*.2*rise
        rr = r*(.57-.083*n)
        h.boss(loc,8,[(rr,base,0),(rr,base+.2*rise-.0006,(8,1,6,2,6)[n]),
                      (rr*.953,base+.2*rise,(12,2,1,3,1)[n])])
    top = .026+rise
    h.boss(loc,8,[(.00131,top,0),(.00131,top+.004,7),
                  (.00071,top+.004,1),(.00071,top+.009,3),
                  (.00082,top+.009,1),(.00082,top+.0101,5)])


def lock_mesh(mats):
    """Moving toothed barrel with a three-way drive and an asymmetric index."""
    h = Parts()
    zero = np.zeros(2)
    h.boss(zero,18,[(.00875,.01363,0),(.00875,.0147,8),(.00824,.01523,2),
                    (.0067,.01523,10),(.00635,.01558,1),(.0056,.01558,0),
                    (.0054,.0151,7)],8)
    for i,unit_x in enumerate(regular(12,1.)):
        tooth = i%4==0
        h.bar(unit_x*(.0072 if tooth else .00864),unit_x,
              .0052 if tooth else .0018,.0026 if tooth else .0012,
              .01486,.01627 if tooth else .01555,2 if tooth else 12,7,3 if tooth else None)
        if tooth:
            h.bar(unit_x*.00745,unit_x,.0026,.00088,.01625,.01647,5 if i==0 else 1,6)
    h.boss(zero,6,[(.0036,.0151,0),(.0036,.0164,1),(.0032,.0167,9),
                   (.0021,.0167,7),(.0018,.01655,6)],0)
    h.boss(zero,6,[(.00167,.01654,0),(.00167,.01678,5)])
    h.vertices = np.asarray(h.vertices)*[LOCK_SIZE,LOCK_SIZE,1.]
    return h.mesh('Lock   /   three-dog rotor',mats)


def equipment(h,p,q,rng):
    """Finely stepped service decks, a band of cast cells and offset masts."""
    u = unit(q-p)
    v = across(u)
    # Keep the hinge line clear of the raised radiator cell walls.
    def edge(t,scale):
        return ((1-t)*p+t*q)*deck(scale)

    length = np.linalg.norm(q-p)
    mid = (p+q)*.5
    height = -(mid@v)
    # Recessed radiator panels. Cell ridges and wells are real polygons.
    for f0,f1 in ((.145,.455),(.545,.855)):
        h.solid(np.array([edge(f0,.769),edge(f1,.769),edge(f1,.545),edge(f0,.545)]),
                .0041,.00472,11,0)
    radius = .0017
    cell = regular(6,radius)@np.stack((u,v))
    for layer in range(2):
        inset = deck(.659)*height+(layer-.7)*math.sqrt(3.)*radius
        for sign in (-1,1):
            for i in range(17):
                shift = .010+1.5*radius*i
                center = (inset/height)*mid+sign*u*shift
                c = center+v*(i%2)*math.sqrt(3.)*radius*.5
                h.profile([(c+cell,.00455,0),(c+cell,.00512,7),
                           (c+cell*.865,.00521,1),(c+cell*.781,.00482,6)],top=11)
    for s in (-1,1):
        h.bar(edge(.5+s*.21,.524),u,length*.194,.0016,.0040,.00595,12,6)
        h.bar(edge(.5+s*.21,.524),u,length*.154,.00062,.00595,.0063,3,2)
        h.bar(edge(.5+s*.114,.804),u,length*.151,.0031,.00425,.00647,8,6,1)
        h.bar(edge(.5+s*.114,.804),u,length*.131,.0011,.00647,.00671,2,10)

    h.bar(edge(.5,.67),v,.246*height*RAIL,.0115,.0041,.0069,8,7,12)
    h.bar(edge(.5,.66),v,.176*height*RAIL,.0035,.0069,.0076,2,10)
    h.bar(edge(.5,.655),v,.135*height*RAIL,.001,.0076,.0079,4,2)
    # Raised equipment blocks form a deliberately broken silhouette.
    center = edge(.5,.871)
    for i in range(-7,8):
        if abs(i)<2 or abs(i)==6:
            continue
        peak = (1.-abs(i)/8)**2
        tower = center+u*(.0101*i)
        rise = .0065+(.0038+.014*peak)*rng.uniform(.45,1.2)
        metal = int(rng.choice([8,7,6,12]))
        h.bar(tower,u,.0098,.0079,.00405,rise,metal,8,12)
        h.bar(tower-.0008*v,u,.0077,.0052,rise,rise+.00255,8,7,1)
        h.bar(tower+.0004*v,u,.0052,.0017,rise+.00255,rise+.0032,2 if i%3 else 1,6)
        if i%3==0:
            h.bar(tower+.0026*v,u,.0052,.00095,rise+.0004,rise+.00115,4,2)
        if i%5==0:
            b = tower-.00185*v
            top = rise+.006+peak*.004
            h.bar(b,u,.0045,.0029,rise+.0026,top,12,6,1)
            h.bar(b,u,.0023,.0019,top,top+.0032,2,10)
            h.bar(b,u,.0014,.0011,top+.0032,top+.0096,9,1)
            h.bar(b,u,.00152,.00125,top+.0096,top+.0103,5,5)
    # The latch sits astride an armored bridge. Fine blades and two sets
    # of capture jaws flank the indexing race.
    center = mid*LOCK_ARM
    start = len(h.vertices)
    h.bar(center,u,.026,.017,.005,.0174,8,6,1)
    h.boss(center,24,[(.012,.016,0),(.012,.019,8),(.0118,.0197,1),
                      (.0114,.0205,7),(.01068,.0214,2),(.01016,.0214,3),
                      (.00999,.0219,1),(.00988,.0219,8),(.0097,.0218,0)])
    bridge = np.asarray(h.vertices[start:])
    bridge[:,:2] = center+LOCK_SIZE*(bridge[:,:2]-center)
    h.vertices[start:] = bridge
    for s in (-1,1):
        place = edge(.5,.738)+s*.061*u
        h.bar(place,u,.0187,.0149,.0045,.0204,8,6,1)
        h.bar(place-.001*v,u,.0135,.0108,.0204,.0229,6,7,12)
        for n in range(-2,3):
            h.bar(place-.0014*v+n*.00265*u,u,.00127,.0082,.0229,.0242,12,7)
        for n in (-1,1):
            h.bar(place+.0084*n*u,u,.0018,.0127,.0164,.0215,2,10,3)
        for n in range(10):
            center = edge(.5,.898)+s*(.075+n*.00276)*u
            height = .025+.012*(n/9.)**2+rng.uniform(-.004,.005)
            h.bar(center,u,.00196,.0051,.0046,height,(6,8,7)[n%3],8)
    # Narrow cooling channels at the edge and gold foil on the solar side.
    for s in (-1,1):
        h.bar(edge(.5+s*.192,.951),u,length*.306,.00165,.0045,.00555,2,10,3)
        h.bar(edge(.5+s*.192,.951),u,length*.286,.0009,.00555,.0058,8,7)
        h.bar(edge(.5+s*.057,.958),u,length*.029,.0025,.0046,.00623,12,6)
        for t in (.0,.033,.066):
            h.bar(edge(.5+s*(.19+t),.977),u,length*.016,.001,.0043,.0051,9,1)
    for j in range(6):
        a,b = .112+.13*j,.239+.13*j
        block = np.array([edge(a,.896),edge(b,.896),edge(b,.542),edge(a,.542)])
        h.solid(block,-.01672,-.01587,7,10,base=(10,2,10,8)[j%4])


def chassis(tri,number,mats):
    h = Parts()
    # Three nested decks around an open triangular throat.
    h.rim(tri,(.930,-.016,7),(.936,-.0152,10),(.955,-.010,7),
          (.466,-.010,0),(LIP,-.011,10),(LIP,-.0151,2),(.475,-.016,10),base=8)
    h.rim(tri,(.955,-.010,0),(.982,-.004,6),(.965,-.004,0),(.941,-.010,0))
    h.rim(tri,(.982,-.004,0),(1.,0.,7),(.995,.0026,0),(.983,.0034,2),(.97,.0034,10),
          (.962,.0049,2),(.949,.00522,3),(.939,.00522,10),(.933,.00435,0),
          (.812,.00435,8),(.799,.00478,1),(.788,.00478,7),(.782,.00433,0),
          (.548,.00433,7),(.535,.00485,8),(.524,.00485,1),(.516,.00565,2),
          (.498,.00565,10),(.489,.0062,2),(.478,.0062,3),(.471,.0059,1),
          (.466,.0051,7),(LIP,.0044,8),(LIP,-.004,0),base=7)
    rng = np.random.default_rng(477+number)
    for j,p in enumerate(tri):
        shoulder(h,p,rng)
        equipment(h,p,tri[(j+1)%3],rng)
    return h.mesh(f'Hull {number:02}   /   armor and radiator',mats)


def hinge(p,q):
    u = unit(q-p)
    base = HINGE*(p+q)*.5
    return (*base,PIVOT_Z),math.atan2(u[1],u[0])


def shutter(p,q,number,j,mats):
    """Hinge along local X. The two basal corners stay on this edge as it lifts."""
    h = Parts()
    u = unit(q-p)
    a,b = HINGE*p,HINGE*q
    left,right,tip = (np.array([a,b,np.zeros(2)])-(a+b)*.5)@np.stack((u,across(u))).T
    h.solid(np.stack((left,right,tip)),-.00088,.00002,7,0,base=10)
    for r in range(5):
        hi = 1.-r*.193-.009
        lo = hi-.181
        z = .00079+.00021*(4-r)
        def band(t,s):
            return np.array([tip+(k-tip)*f for f,k in
                             ((t,left),(t,right),(s,right),(s,left))])
        pts = band(hi,lo)
        panel = pts*.976+pts.mean(axis=0)*.024
        h.solid(panel,0,z,(6,8,7,6,8)[(r+j)%5],0,12,.026)
        h.solid(band(lo,lo-.004),.00002,z-.00015,2 if r in (0,4) else 12,0)
        if r<4:
            for s in (.21,.50,.79):
                part = (1-s)*left+s*right-tip
                h.bar(tip+part*(lo+hi)*.5,unit(part),.13*np.linalg.norm(part),
                      .00074,z,z+.00018,0)
    # Thin stiffeners converge on the hexagonal pickup at the apex.
    for side in (left,right):
        spine = side-tip
        h.bar(tip+.5*spine-np.array([0.,.00177]),unit(spine),.889*np.linalg.norm(spine),
              .00229,.0003,.0024,12,8,2)
    axis = np.array([0.,1.])
    post = tip.copy()
    post[1] *= .54
    h.bar(post,axis,.59*tip[1],.0041,.00025,.0028,8,6,1)
    h.bar(post,axis,.51*tip[1],.00123,.0028,.003,2,10)
    h.boss(tip*.87,6,[(.0031,.001,0),(.0031,.0023,2),(.0027,.0026,3),
                       (.0023,.00265,12),(.0015,.00265,7)])
    # Three copper knuckles around an actual pin passing through the hinge.
    start = len(h.vertices)
    for t in (-.29,0.,.29):
        x = t*(right[0]-left[0])
        h.boss(np.zeros(2),10,[(.0016,x-.008,0),(.0021,x-.007,1),
                                (.0021,x-.005,2),(.0019,x-.005,7),
                                (.0019,x+.005,8),(.0021,x+.005,7),
                                (.0021,x+.007,2),(.0016,x+.008,1)])
    length = .79*right[0]
    h.boss(np.zeros(2),8,[(.00094,-length,0),(.00094,length,12)])
    h.vertices[start:] = np.asarray(h.vertices[start:])[:,[2,0,1]]
    return h.mesh(f'Shutter {number:02}.{j+1}',mats)


def camera(sc,name):
    data = bpy.data.cameras.new(name)
    data.clip_start,data.clip_end = .001,100
    data.passepartout_alpha = 1.
    data.display_size = .08
    data.sensor_fit = 'HORIZONTAL'
    return add(sc.collection,name,data)


def frame_basis(rows):
    """Recover each craft's rigid frame without baking in XY shear."""
    x = tr.unit(rows[:,1]-rows[:,0])
    z = tr.unit(np.cross(x,rows[:,2]-rows[:,0]))
    return np.stack((x,np.cross(z,x),z),axis=-1)


def mechanisms(t):
    """Read local angles before converting the non-equilateral deck to a mesh."""
    poses = tr.deploy(t)[0].astype('d')
    # All three hinge mechanisms run in sync. The first edge uses identity
    # for its local in-plane bearing, so cancelling the deck gives Rx and Rz.
    base = np.linalg.inv(poses[0,:,:3,:3])
    hinge,rotor = (base@poses[i,:,:3,:3] for i in (1,4))
    pitch = np.arctan2(hinge[:,2,1],hinge[:,2,2])
    spin = np.arctan2(rotor[:,1,0],rotor[:,0,0])
    return pitch,spin


class Flight:
    """Sample the shot in the rest frame of the assembled constellation.

    A world change of basis puts the common bank on the camera. A settled
    vessel then needs no more translation or attitude keys. Pitch and rotor
    curves have knots only around the short periods of mechanical travel.
    """
    def __init__(self):
        frames = sorted(set(range(1,COUNT+1,3))|{2,COUNT,1583,1584,1585,1586,1587,1872,1873,1874})
        rest = frame_basis(tr.rest).transpose(0,2,1)
        positions,rotations,pitches,spins = [],[],[],[]
        for f in frames:
            t = (f-1)/FPS
            origin,delta,_ = tr.ship(t)
            unbank = tr.rotation(t).T
            positions.append(origin@unbank.T)
            rotations.append(unbank@frame_basis(delta.transpose(0,2,1))@rest)
            p,s = mechanisms(t)
            pitches.append(p)
            spins.append(s)
        self.frames = np.asarray(frames)
        self.pos = np.array(positions)
        self.rot = np.array(rotations)
        self.pitch = np.round(pitches,6)
        self.spin = np.round(np.unwrap(spins,axis=0),6)

    def approach(self,j,center,rot,craft):
        craft.rotation_mode = 'QUATERNION'
        previous = None
        distance = np.linalg.norm(self.pos[:,j]-center,axis=1)
        end = int(np.flatnonzero(distance>1.e-7)[-1])+1
        craft['Dock frame'] = when(tr.dock[j])
        craft['Home'] = center.tolist()
        for i in range(end+1):
            frame = int(self.frames[i])
            step = 12 if distance[i]>2. else (6 if distance[i]>.50 else 3)
            if frame>24 and i<end and (frame-1)%step:
                continue
            pose = Matrix(self.rot[i,j]@rot).to_quaternion()
            if previous is not None and pose.dot(previous)<0:
                pose.negate()
            craft.location = self.pos[i,j]
            craft.rotation_quaternion = pose
            craft.keyframe_insert(data_path='location',frame=frame)
            craft.keyframe_insert(data_path='rotation_quaternion',frame=frame)
            previous = pose

    def turn(self,part,axis,curve,offset=0.):
        active = np.flatnonzero(np.abs(np.diff(curve))>2.e-6)
        part.rotation_euler[axis] = float(curve[0]+offset)
        for i in np.union1d(active,active+1):
            part.rotation_euler[axis] = float(curve[i]+offset)
            part.keyframe_insert(data_path='rotation_euler',index=axis,
                                 frame=int(self.frames[i]))


def fleet(sc,mats):
    flight = Flight()
    hulls = {}
    lock = lock_mesh(mats)
    group = folder(sc.collection,'01   Docking constellation')
    sectors = [folder(group,f'Sector {s+1:02}   /   16 craft') for s in range(20)]
    selected = None
    for j,sector,idx,shape,tri,center,rot in faces():
        col = sectors[sector]
        name = f'{j+1:03}'
        if shape not in hulls:
            n = len(hulls)+1
            hulls[shape] = (chassis(tri,n,mats),
                            [shutter(tri[k],tri[(k+1)%3],n,k,mats) for k in range(3)])
        body,doors = hulls[shape]
        craft = add(col,'Craft '+name,body)
        craft['Corners'] = [i+1 for i in idx]
        flight.approach(j,center,rot,craft)
        craft['Release'] = bool(flight.pitch[-1,j]>.01)
        if j==CLOSE_UP:
            selected = craft
        for k,p in enumerate(tri):
            suffix = name+' · '+str(k+1)
            q = tri[(k+1)%3]
            edge_mid = (p+q)*.5
            origin,heading = hinge(p,q)
            rotor = add(col,'Lock '+suffix,lock,(*LOCK_ARM*edge_mid,LOCK_Z))
            rotor.parent = craft
            flight.turn(rotor,2,flight.spin[:,j],heading)
            door = add(col,'Leaf '+suffix,doors[k],origin)
            door.parent = craft
            door.rotation_euler.z = heading
            flight.turn(door,0,flight.pitch[:,j])
    assert len(hulls)==6 and selected
    return selected


def cameras(sc,selected):
    wide = camera(sc,WIDE)
    sc.camera = wide
    wide.rotation_mode = 'QUATERNION'
    sun = sc.objects['Sun']
    sun.rotation_mode = 'QUATERNION'
    sun['Spin'] = 'In camera space, 0.0135 rad/s at the equator. The material slows the poles to 25/36 of that rate.'
    # The ray generator applies pan and tilt in image heights, with +Y up.
    # Solar rotation is independent of the camera orientation.
    for f in sorted(set(range(1,COUNT+1,12))|set(range(1,290))|{COUNT-5,COUNT-2,COUNT-1,COUNT}):
        t = (f-1)/FPS
        params = tr.params(t)
        d,pan,tilt,F = map(float,params[[0,3,4,7]])
        orbit = Matrix(tr.rotation(t).T)
        wide.location = orbit@Vector((0,0,d))
        wide.rotation_quaternion = orbit.to_quaternion()
        # Camera and Sun inherit the same change of basis, so the tilted
        # stellar axis remains fixed in camera space during the long bank.
        sun.rotation_quaternion = (orbit@Matrix.Rotation(OMEGA*t,3,SOLAR_POLE)).to_quaternion()
        sun.keyframe_insert(data_path='rotation_quaternion',frame=f)
        wide.data.lens = wide.data.sensor_width*F*H/W
        wide.data.shift_x = -pan*H/W
        wide.data.shift_y = -tilt*H/W
        wide.keyframe_insert(data_path='location',frame=f)
        wide.keyframe_insert(data_path='rotation_quaternion',frame=f)
        for key in ('lens','shift_x','shift_y'):
            wide.data.keyframe_insert(data_path=key,frame=f)
    # A second camera rides the first reopening vessel.
    detail = camera(sc,DETAIL)
    detail.parent = selected
    detail.location = (.111,-.302,.559)
    look = Vector((0,.012,.002))-detail.location
    detail.data.lens = detail.data.sensor_width*look.length/.58
    detail.rotation_euler = look.to_track_quat('-Z','Y').to_euler()


def shell(sc):
    import bmesh
    mats = palette()
    sc['Design'] = 'Editable geodesic shell. Switch to the Shutters workspace for an onboard view.'
    sc['Scale'] = 'Shell vertices at radius 1. Photosphere radius 0.546. Concept dimensions only.'
    sc['Structure'] = 'Class I frequency 4. 320 triangular spacecraft on 162 vertices and 480 edges.'
    sc['Controls'] = 'Craft transform keys control flight. Leaf X drives each hinge. Lock Z turns the index.'
    sc['Meshes'] = 'Six linked hull forms. Make a mesh single-user to change just one craft.'
    sc['Cameras'] = f'Shell overview follows the assembly. Shutter detail rides Craft {CLOSE_UP+1:03}.'
    sc.render.engine = 'CYCLES'
    sc.cycles.samples = 16
    sc.cycles.max_bounces = 1
    sc.cycles.use_denoising = True
    sc.view_settings.view_transform = 'AgX'
    sc.view_settings.look = 'AgX - Medium High Contrast'
    sc.world = bpy.data.worlds.new('Deep black')
    sc.world.color = (.0007,.0011,.0021)

    star = bpy.data.meshes.new('Star   /   radius 0.546')
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm,u_segments=192,v_segments=96,radius=SUN)
    bm.to_mesh(star)
    bm.free()
    star.materials.append(sphere_material())
    for f in star.polygons:
        f.use_smooth = True
    add(sc.collection,'Sun',star)
    lights = folder(sc.collection,'02   Study lighting')
    for name,power,color,pos,size in (
            ('Soft key',235,(.79,.88,1.),(-2.8,3.8,4.2),4.),
            ('Warm edge',175,(1.,.55,.28),(3.2,.12,1.75),2.4),
            ('Cold edge',220,(.31,.58,1.),(-3.,-2.,.7),3.2),
            ('Backlight',200,(.81,.91,1.),(.5,2.,-3.2),3.4)):
        light = bpy.data.lights.new(name,type='AREA')
        light.energy = power
        light.color = color
        light.shape = 'DISK'
        light.size = size
        obj = add(lights,name,light,pos)
        obj.rotation_euler = (-Vector(pos)).to_track_quat('-Z','Y').to_euler()

    selected = fleet(sc,mats)
    cameras(sc,selected)
    sc.frame_set(PREVIEW)


def init(sc):
    sc.frame_start,sc.frame_end = 1,COUNT
    sc.render.resolution_x,sc.render.resolution_y = W,H
    sc.render.resolution_percentage = 100
    sc.render.fps,sc.render.fps_base = FPS,1.
    sc.render.use_sequencer = False
    sc.render.use_compositing = False
    sc.render.filepath = '//renders/'+sc.name+'-'
    sc.sync_mode = 'FRAME_DROP'
    for frame,name in CUES:
        sc.timeline_markers.new(name,frame=frame)


def arrange(design):
    ctx = bpy.context
    primary = ctx.workspace
    study = bpy.data.workspaces['Animation']
    for tab,title in ((primary,'Shell'), (study,'Shutters')):
        tab.name = tab.screens[0].name = title
        tab.object_mode = 'OBJECT'
        with ctx.temp_override(screen=tab.screens[0]):
            ctx.window.scene = design
            tab.use_pin_scene = True
            ctx.view_layer.update()
            lead = design.objects[f'Craft {CLOSE_UP+1:03}']
            lead.select_set(True)
            ctx.view_layer.objects.active = lead
            views = sorted((a for a in ctx.screen.areas if a.type=='VIEW_3D'),
                           key=lambda a:a.width)
            for a in views:
                sp = a.spaces.active
                if tab==primary or a!=views[-1]:
                    sp.use_local_camera = False
                    sp.camera = design.camera
                else:
                    sp.use_local_camera = True
                    sp.camera = design.objects[DETAIL]
                sp.overlay.show_overlays = False
                sp.show_gizmo = False
                sp.clip_start,sp.clip_end = .0005,100
                sp.shading.type = 'SOLID'
                sp.shading.light = 'STUDIO'
                sp.shading.color_type = 'MATERIAL'
                sp.shading.show_object_outline = False
                sp.shading.show_specular_highlight = True
                sp.shading.background_type = 'VIEWPORT'
                sp.shading.background_color = design.world.color
                rv = sp.region_3d
                rv.view_distance = 2.
                rv.view_location = (0,0,0)
                rv.view_perspective = 'CAMERA'
                rv.view_camera_zoom = 22 if a==views[-1] else 15
            for a in ctx.screen.areas:
                if a.type=='DOPESHEET_EDITOR' and a.height>100:
                    with ctx.temp_override(area=a,region=next(r for r in a.regions if r.type=='WINDOW')):
                        if bpy.ops.action.view_all.poll():
                            bpy.ops.action.view_all()

    bpy.data.batch_remove([ws for ws in bpy.data.workspaces
                           if ws.name not in ('Shell','Shutters')])


def build(path):
    if path.exists() or path.is_symlink():
        raise FileExistsError(f'Refusing to overwrite {path}. Use --verify or choose an empty directory.')
    bpy.ops.wm.read_factory_settings(use_empty=True)
    design = bpy.context.scene
    design.name = 'Shell'
    init(design)
    shell(design)
    arrange(design)
    # Factory startup can leave an empty sequence editor on the default scene.
    design.sequence_editor_clear()

    # Keep Blender's own save/backup operations away from the destination.
    # Exclusive creation also protects a file created during this long build.
    with TemporaryDirectory(prefix='.dyson-',dir=path.parent) as stage:
        draft = Path(stage)/PROJECT
        result = bpy.ops.wm.save_as_mainfile(filepath=str(draft),copy=True,
                                             compress=True,relative_remap=False)
        if result!={'FINISHED'}:
            raise RuntimeError(f'Blender save failed with {result}')
        with draft.open('rb') as source, path.open('xb') as output:
            shutil.copyfileobj(source,output)


def check_design(sc):
    from bpy_extras.object_utils import world_to_camera_view
    assert not sc.sequence_editor and sc.camera.name==WIDE
    assert sc.objects[DETAIL].parent==sc.objects[f'Craft {CLOSE_UP+1:03}']
    assert sc.objects[DETAIL].data.type=='PERSP'
    assert np.allclose(sc.objects['Sun'].dimensions,2*SUN,atol=2.e-5)
    objects = lambda s: sorted((o for o in sc.objects if o.name.startswith(s+' ')),
                               key=lambda o:o.name)
    bodies,leaves,rotors = [objects(k) for k in ('Craft','Leaf','Lock')]
    assert len(bodies)==320 and len(leaves)==len(rotors)==960
    assert len({o.data for o in bodies})==6
    assert len({o.data for o in rotors})==1
    assert len({o.data for o in leaves})==18
    assert all(not o.hide_render and not o.hide_viewport for o in bodies+leaves+rotors)
    assert all(o.parent==bodies[k//3] for group in (leaves,rotors)
               for k,o in enumerate(group))
    assert all(np.allclose(o.scale,1.) for o in bodies+leaves+rotors)
    assert set(j for j,o in enumerate(bodies) if o['Release'])==set(tr.holes)

    # Reconstruct every corner from the actual transformed seam vertices.
    # The second ring of the upper deck is exactly the docking perimeter.
    points,links,_ = topology()
    sc.frame_set(1585)
    rings = np.asarray([[o.matrix_world@o.data.vertices[k].co for k in (36,37,38)]
                         for o in bodies])
    home = points[np.array([o['Corners'] for o in bodies])-1]
    assert np.max(np.linalg.norm(rings-home,axis=2))<1.e-6
    assert np.allclose(np.linalg.norm(rings,axis=2),1.,atol=1.e-6)
    assert len(links)==162 and sum(map(len,links))==960
    # Check each shared chassis against its three radial boundary planes,
    # including the tapered inner deck and the upper capture jaws.
    for data in {o.data for o in bodies}:
        exemplar = next(o for o in bodies if o.data==data)
        xyz = np.array([v.co[:] for v in data.vertices])
        world = xyz@np.array(exemplar.matrix_world)[:3,:3].T+np.array(exemplar.location)
        weights = world@np.linalg.inv(world[36:39])
        assert weights.min()>-1.e-6, data.name


    # The scene is expressed in the reference frame of the completed shell.
    # Undoing the common bank must recover the prescribed camera and hull poses.
    for f in (1,193,445,577,769,997,1153,1297,1441,1585,1729,1825,1873,2017,2113,COUNT):
        sc.frame_set(f)
        t = (f-1)/FPS
        d,pan,tilt,F = map(float,tr.params(t)[[0,3,4,7]])
        origin,delta,_ = tr.ship(t)
        bank = tr.rotation(t)
        sun = sc.objects['Sun']
        # Compare actual relative orientation with Rodrigues' rotation.
        n = np.array(SOLAR_POLE)
        cross = np.cross(n,np.eye(3)).T
        expected = np.eye(3)+math.sin(OMEGA*t)*cross+(1.-math.cos(OMEGA*t))*cross@cross
        actual = np.array(sc.camera.matrix_world.to_3x3()).T@np.array(sun.matrix_world.to_3x3())
        assert np.allclose(actual,expected,atol=1.e-6)
        nt = sun.data.materials[0].node_tree
        assert abs(nt.animation_data.action.fcurves[0].evaluate(f)-t)<1.e-5
        assert np.allclose(nt.nodes['Differential rotation'].inputs['Axis'].default_value,n)
        assert np.isclose(nt.nodes['Pole lag'].inputs[1].default_value,OMEGA*(1.-25./36.))
        assert np.allclose(np.array(sc.camera.location)@bank.T,[0.,0.,d],atol=2.e-6)
        assert np.allclose(sc.camera.data.lens/sc.camera.data.sensor_width*W/H,F)
        uv = world_to_camera_view(sc,sc.camera,Vector((0.,0.,0.)))
        assert np.allclose(uv[:2],[.5+pan*H/W,.5+tilt],atol=1.e-6),tuple(uv)
        centers = np.asarray([o.location[:] for o in bodies])
        assert np.max(np.linalg.norm(centers@bank.T-origin,axis=1))<1.e-5
        pitch,spin = mechanisms(t)
        alpha = np.array([o.rotation_euler.x for o in leaves]).reshape(-1,3)
        assert np.max(np.abs(alpha-pitch[:,None]))<1.e-5
        angles = np.asarray([r.rotation_euler.z-l.rotation_euler.z for r,l in zip(rotors,leaves)])
        assert np.max(np.abs(np.exp(1j*angles)-np.exp(1j*np.repeat(spin,3))))<1.e-5
        # Check the front craft's actual projected corners during its approach.
        if 6.<=t<=16.:
            obj = bodies[tr.hero]
            raw = origin[tr.hero]+delta[tr.hero].T
            expected = raw[:,:2]*(F/(d-raw[:,2]))[:,None]+[pan,tilt]
            expected = .5+expected*np.array([H/W,1.])
            for k in (36,37,38):
                point = obj.matrix_world@obj.data.vertices[k].co
                uv = world_to_camera_view(sc,sc.camera,point)
                assert np.linalg.norm(expected-uv[:2],axis=1).min()<1.e-4

    def tips():
        return np.array([(o.matrix_local@o.data.vertices[2].co)[:] for o in leaves])
    def bases():
        return np.array([(o.matrix_local@Vector((o.data.vertices[0].co.x,0,0)))[:]
                         for o in leaves])
    sc.frame_set(1729)
    closed = tips()
    pins = bases()
    assert np.max(np.linalg.norm(closed[:,:2],axis=1))<1.e-6
    sc.frame_set(COUNT)
    lifted = tips()[:,2]-closed[:,2]
    mask = np.array([bool(o.parent['Release']) for o in leaves])
    assert np.min(lifted[mask])>.020 and np.max(np.abs(lifted[~mask]))<1.e-6
    assert np.max(np.linalg.norm(pins-bases(),axis=1))<1.e-6
    sc.frame_set(PREVIEW)



def verify(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    result = bpy.ops.wm.open_mainfile(filepath=str(path),use_scripts=False)
    if result!={'FINISHED'}:
        raise RuntimeError(f'Blender reopen failed with {result}')
    sc = bpy.context.scene
    assert sc.name==bpy.context.workspace.name=='Shell'
    assert len(bpy.data.scenes)==1 and not bpy.data.texts and not bpy.data.libraries
    assert not bpy.utils.blend_paths(),bpy.utils.blend_paths()
    assert not bpy.data.sounds and not bpy.data.movieclips and not sc.render.use_sequencer
    assert set(bpy.data.workspaces.keys())=={'Shell','Shutters'}
    for ws in bpy.data.workspaces:
        assert ws.use_pin_scene
        views = [a for a in ws.screens[0].areas if a.type=='VIEW_3D']
        sp = max(views,key=lambda a:a.width).spaces.active
        assert sp.region_3d.view_perspective=='CAMERA'
        assert sp.camera.name==(WIDE if ws.name=='Shell' else DETAIL)
    assert (sc.frame_start,sc.frame_end,sc.frame_current)==(1,COUNT,PREVIEW)
    assert sc.render.fps/sc.render.fps_base==FPS
    assert (sc.render.resolution_x,sc.render.resolution_y)==(W,H)
    assert sorted((m.frame,m.name) for m in sc.timeline_markers)==CUES
    assert sum(obj.type=='LIGHT' and obj.data.type=='AREA' for obj in sc.objects)==4
    bpy.context.view_layer.update()
    check_design(sc)
    print(f'Checked {PROJECT}, {W}x{H}, {COUNT} frames at {FPS} fps, '
          f'{len(CUES)} markers. Frequency 4, 320 craft, 960 locks, 960 hinged leaves. '
          'Verified cameras, solar rotation, flight, rigid docking, closure, lock indexing '
          'and release. No external files.')


if __name__=='__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--verify',action='store_true',help='Check the existing project without rebuilding.')
    options = args.parse_args()
    if not __debug__:
        args.error('Use standard Python without -O to enable the scene checks.')
    path = Path.cwd()/PROJECT
    if not options.verify:
        try:
            build(path)
        except FileExistsError as exc:
            args.error(str(exc))
    verify(path)
