"""A perspective camera and powered rendezvous with a class I geodesic shell."""
import numpy as np
from scipy.interpolate import PchipInterpolator as Curve
from scipy.spatial.transform import Rotation as R
from scipy.spatial import ConvexHull
from functools import lru_cache
from foundry import T,corners,cen
FPS,DURATION=48,48
COUNT=FPS*DURATION
FREQ=4
N=20*FREQ**2
def unit(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True)
def ease(a,b,t):
    v=np.clip((t-a)/(b-a),0,1)
    return (3-2*v)*v*v
def geodesic():
    phi=.5*(1+np.sqrt(5))
    v=unit(np.array([np.roll((0,a,phi*b),j) for j in range(3) for a in (-1,1) for b in (-1,1)]))
    f=[]
    for face in sorted(tuple(sorted(row)) for row in ConvexHull(v).simplices):
        a,b,c=v[list(face)]
        def p(i,j):return unit((4-i-j)*a+i*b+j*c)
        for i in range(4):
            for j in range(4-i):
                f.append([p(i,j),p(i+1,j),p(i,j+1)])
                if i+j<3:f.append([p(i+1,j),p(i+1,j+1),p(i,j+1)])
    f=np.array(f)
    mask=(np.cross(f[:,1]-f[:,0],f[:,2]-f[:,0])*f[:,0]).sum(1)<0
    f[mask]=f[mask][:,[1,0,2]]
    normal=unit(f.mean(1))
    k=np.argmax(normal[:,2])
    m=R.align_vectors([[0.,0.,1.]],normal[[k]])[0]
    rot=R.from_euler('zyx',[14,5,2],degrees=True)*m
    return f@rot.as_matrix().T
rest=geodesic()
C=rest.mean(1)
n=unit(C)
rng=np.random.default_rng(7665)
var=rng.random((N,7))
zen=np.arccos(n[:,2])
# A wave of spacecraft approaches from the rear and the sides.
dock=30.6-9.6*zen+2.6*(var[:,1]-.5)
dock=np.maximum(dock,8+4*var[:,0])
def pick(x,y):return int(np.argmax(n@unit(np.array([x,y,1.]))))
hero=pick(.26,.11)
group=np.argsort(-(n@n[hero]))
dock[hero]=11.9
dock[group[1:4]]=[14.3,16.,17.5]
dock[group[4:7]]=[18.,19.5,20.5]
last=np.argmax(n[:,2])
dock[last]=30.66
variant=(np.arange(N)+np.int32(16*var[:,0]))%3
variant[hero]=0
# Each body exits a progressively slower approach arc, then settles on rails.
axis=unit(np.cross(n,np.stack((np.cos(var[:,2]*6.28),np.sin(var[:,2]*6.28),var[:,4]),1)))
roll=(var[:,0]-.5)*1.2
tip=(var[:,4]-.5)*1.10
tip[hero]=.64
roll[hero]=-.64
def rotation(t):
    return R.from_euler('zyx',bank(t),degrees=True).as_matrix()
keys=[0,3,6,9,12,16,19,23,27,30,33,36,39,42,46,48]
D=Curve(keys,[1.373,1.53,1.705,1.875,2.005,2.19,2.42,2.83,3.29,3.62,3.91,3.939,3.91,3.815,3.54,3.39])
pan=Curve(keys,[-.051,-.043,.018,.082,.117,.114,.072,.022,-.024,-.035,-.033,-.029,-.023,-.011,.004,.011])
tilt=Curve(keys,[.065,.036,.013,-.013,-.031,-.057,-.043,-.029,-.01,.008,.008,.006,.004,.002,-.005,-.009])
lens=Curve(keys,[-23,-20,-17,-14,-11,-7,-3,4,8,10,12,14,15,16,18,19])
bank=Curve([0,6,11,17,23,28,33,39,43,48],[[-14,-46,-9],[-12,-39,-7],[-8,-32,-6],[-4,-21,-4],[2,-12,-4],[2,-5,-2],[0,0,0],[-1.8,1.6,1.1],[-3,4,-.3],[-7,9,-4]],axis=0)
# Start immersed in the lower corona, looking obliquely at the surface.
# Match both position and velocity of the outer camera before block four.
from scipy.interpolate import CubicHermiteSpline
def approach(base,samples):
    seconds=[0.,.72,1.47,2.3,3.12,4.12,5.05,5.96]
    vals=samples+[float(base(seconds[-1]))]
    slopes=Curve(seconds,vals).derivative()(seconds)
    slopes[-1]=base.derivative()(seconds[-1])
    arc=CubicHermiteSpline(seconds,vals,slopes)
    def track(t):
        if np.ndim(t)==0:return arc(t) if t<seconds[-1] else base(t)
        return np.where(t<seconds[-1],arc(t),base(t))
    return track
D=approach(D,[.568,.575,.596,.672,.823,1.142,1.521])
tilt=approach(tilt,[-1.23,-1.015,-.726,-.614,-.507,-.238,-.047])
pan=approach(pan,[-.247,-.087,-.014,.017,.006,-.004,.004])
F=1.384
def params(t):
    d=float(D(t));radius=F/np.sqrt(max(d*d-1.,.01))
    sun=F/np.sqrt((d*1.83)**2-1.)
    c=np.zeros(64,'f4')
    c[:8]=[d,t,radius,pan(t),tilt(t),np.deg2rad(lens(t)),sun,F]
    c[8:17]=rotation(t).ravel()
    c[48:51]=rotation(t)@C[last]
    c[19:19+len(holes)]=when[holes]
    return c
def ship(t):
    # Approach speed rises from the outer arc. Attitude settles while clear,
    # with position and velocity continuous as the latch seats.
    tau=np.maximum(0.,dock-t)
    r=1+.043*tau**2*(1+.08*var[:,5])
    angle=.34*(1-1/r)*ease(1.06,1.28,r)
    m=rotation(t)@R.from_rotvec(np.outer(-angle,[0,1,0])).as_matrix()
    home=np.einsum('nij,nj->ni',m,C)
    # Additional bank and angular drift in the waiting orbit.
    a=ease(1.28,2.82,r)
    z=R.from_rotvec(axis*(tip*a)[:,None]).as_matrix()
    q=R.from_rotvec(n*(roll*a)[:,None]).as_matrix()
    cm=m@z@q
    return home*r[:,None],cm@(rest-C[:,None]).transpose(0,2,1),r
# Selected openings are fixed to face ids as the camera moves.
def outlets():
    g=n@rotation(44).T
    chosen=[]
    for x,y in [(-.09,.0),(.51,.15),(-.5,-.44),(.02,.56),(.26,-.49),(-.59,.22),(.54,-.42),(-.16,.79),(-.20,-.65),(.765,.32),(-.76,-.12),(.39,.8),(.06,-.89),(-.46,.72),(.781,-.13),(.52,-.70),(-.57,-.68),(-.89,.31),(.17,.29),(-.29,-.07)]:
        ix=np.argmax(g@np.array([x,y,np.sqrt(max(0,1-x*x-y*y))]))
        if ix not in chosen:chosen.append(ix)
    return np.array(chosen)
holes=outlets()
when=np.full(N,99.)
when[holes]=np.interp(np.arange(len(holes)),[0,1,4,9,16,20],[39.021,39.62,40.55,41.79,43.7,44.85])
width=.91+var[:,6]*1.3
width[holes[0]]=.97
def deploy(t):
    center,d,r=ship(t)
    a,b,c=d.transpose(2,0,1)
    X=b-a
    Y=(c-a-.5*X)/T
    Z=unit(np.cross(X,Y))*np.sqrt(np.linalg.norm(X,axis=1)*np.linalg.norm(Y,axis=1))[:,None]
    basis=np.stack((X,Y,Z),axis=2)
    out=np.empty((7,N,4,4),'f4')
    out[0,:,:3,:3]=basis
    out[0,:,:3,3]=center+a
    shut=np.minimum(31.86,dock+.41+1.24*var[:,3])
    shut[last]=33.
    # Keep a single final open iris until the last beat.
    initial=(.21+.68*var[:,2])*(1-ease(shut-3,shut,t))
    initial[last]=1.31*(1-ease(30.95,33.005,t))**.395
    opened=ease(when,when+width,t)
    lift=initial+opened*(1.+.32*var[:,3])
    spin=2.09*ease(35.62+.65*var[:,4],38.41+.43*var[:,2],t)+.25*ease(38.53,38.91,t)
    spin+=1.57*ease(dock-.49,dock+.13,t)+.22*opened
    for j in range(3):
        # Rotate each leaf on its actual longitudinal bearing.
        A=corners[j]
        u=corners[(j+1)%3]-A
        v=np.array([-u[1],u[0]])
        B=np.array([[u[0],v[0],0],[u[1],v[1],0],[0,0,1]])
        local=basis@B
        org=center+(basis[:,:,:2]@(A-cen))
        out[1+j,:,:3,:3]=local@R.from_euler('x',lift[:,None]).as_matrix()
        out[1+j,:,:3,3]=org+local@np.array([.5,.0885,.015])
        out[4+j,:,:3,:3]=local@R.from_euler('z',(spin+2.094*j)[:,None]).as_matrix()
        out[4+j,:,:3,3]=org+local@np.array([.5,.048,.069])
    out[0,:,3,0]=variant
    out[1:4,:,3,0]=3
    out[4:,:,3,0]=4
    out[:,:,3,1]=np.arange(N)
    out[:,:,3,2]=np.clip((r-1)*2.,0,1)
    out[:,:,3,3]=np.maximum(initial*.7,opened)
    jets=np.zeros((64,8),'f4')
    active=holes[opened[holes]>0]
    jets[:len(active),:3]=center[active]
    jets[:len(active),3]=opened[active]
    jets[:len(active),4:7]=unit(Z[active])
    jets[:len(active),7]=np.arange(len(active))
    return out,jets,len(active)
if __name__=='__main__':
    print(hero,last,holes,dock[holes])
    for t in np.arange(0,34,1):
        center,ds,r=ship(t);dist=np.linalg.norm(center-[0,0,D(t)],axis=1)
        p=center[:,:2]*F/(D(t)-center[:,2,None])
        i=np.argmin(dist)
        f=np.where((np.abs(p[:,0])<.94)&(np.abs(p[:,1])<.55)&(center[:,2]<D(t))&(center[:,2]>0))[0]
        print(t,len(f),i,round(dist[i],2),np.round(p[hero],2),round(float(D(t)-center[hero,2]),2))
