"""Local clearance check of complete spacecraft convex hulls including leaves and locks. Run from the shot directory with python -B src/clearance.py 0 31.
Distances in shell radius units. IDs are zero-based, as in trajectory.py.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from scipy.spatial import ConvexHull,cKDTree
import numpy as np
import foundry as fd
import trajectory as tr
def norm(a):return np.linalg.norm(a,axis=-1)
def unit(a):return a/np.maximum(norm(a)[...,None],1e-16)
def bounds(points):
    q=ConvexHull(points)
    return points[q.vertices],q.equations[:,:3],points[q.simplices]
def pointdist(C,T):
    """Point to closed triangular surface, minimizing over faces and edges."""
    a,b,c=T.transpose(1,0,2)-C
    n=unit(np.cross(b-a,c-a))
    d=(n*a).sum(-1)
    ok=np.ones(len(a),bool)
    edge=np.full(len(a),np.inf)
    for p,q in ((a,b),(b,c),(c,a)):
        e=q-p
        ok&=(np.cross(p,q)*n).sum(-1)>=0
        r=np.clip((-e*p).sum(-1)/np.maximum((e*e).sum(-1),1e-22),0.,1.)
        edge=np.minimum(edge,norm(p+e*r[:,None]))
    return min(edge.min(),abs(d[ok]).min(initial=np.inf))
def geom(gasket=False):
    models=list(fd.models())
    # The first loop consists of three quadrilateral solids forming the flexible seal.
    # Exclude only this 1.0015-scale flange when isolating rigid parts.
    g=[]
    for src in models[:3]:
        points=np.unique(src[0 if gasket else 108:,:3],axis=0).astype(float)
        g.append(bounds(points))
    return g
def pad(a):
    z=max(map(len,a))
    return np.array([np.pad(x,((0,z-len(x)),(0,0)),mode='edge') for x in a])
def evalrun(start=8,end=28,step=1/48,gasket=False):
    g=geom(gasket)
    model=list(fd.models())
    leaf,lock=[bounds(np.unique(s[:,:3],axis=0).astype(float))[0] for s in model[3:5]]
    def mesh(inst,base):
        ps=inst[:,base,:3,:3].astype(float)
        org=inst[:,:,:3,3][:,base].astype(float)
        return np.concatenate([V[base]@ps[0].transpose(0,2,1)+org[0,:,None],
                   *[leaf@ps[j].transpose(0,2,1)+org[j,:,None] for j in (1,2,3)],
                   *[lock@ps[j].transpose(0,2,1)+org[j,:,None] for j in (4,5,6)]],axis=1)
    minRadar=[9999]
    minView=[9999]
    maxReach=0.
    vertices,planes,T=zip(*g)
    V=pad(vertices)[tr.variant]
    N=pad(planes)[tr.variant]
    # Invariant maximal distance from craft center, as only its pose changes.
    inst=tr.deploy(0)[0][0,:,:3].astype(float)
    radii=norm((V-np.r_[fd.cen,0])@inst[:,:,:3].transpose(0,2,1)).max(1)+2e-6
    records=[]; camera=[]
    tests=np.zeros(3,int)
    for t in np.arange(start,end+step/4,step):
        allinst=tr.deploy(t)[0]
        inst=allinst[0,:,:3].astype(float)
        M=inst[:,:,:3];offset=inst[:,:,3]
        C=M@np.r_[fd.cen,0]+offset
        cam=np.array([0,0,tr.D(t)])
        moving=t<tr.dock
        dv=norm(C-cam)
        j=dv.argmin()
        lower=dv-radii
        for j in np.flatnonzero((lower<.30)&moving):
            d=pointdist(cam,T[tr.variant[j]]@M[j].T+offset[j])
            camera.append([d,t,j,dv[j]])
        # Bound secondary components against the main-body sphere in local units.
        # Build the complete vertex cloud at every time for tighter camera/neighbor checks.
        p=mesh(allinst,np.arange(tr.N)); reach=norm(p-C[:,None,:]).max(axis=1)+1e-6
        maxReach=max(maxReach,reach.max())
        j=(dv-reach).argmin()
        if dv[j]-reach[j]<minRadar[0]:minRadar=[dv[j]-reach[j],t,j]
        candidate=np.flatnonzero(moving&(dv-reach<.30))
        for j in candidate:
            vv=p[j]
            q=pointdist(cam,vv[ConvexHull(vv).simplices])
            if q<minView[0]:minView=[q,t,j]
        I,J=cKDTree(C).query_pairs(2*reach.max(),output_type='ndarray').T
        ix=(moving[I]|moving[J])&(norm(C[I]-C[J])<=reach[I]+reach[J])
        I,J=I[ix],J[ix]
        tests[0]+=len(I)
        if not len(I):continue
        A=p[I]
        B=p[J]
        # First try a separating plane nearly through the edges plus the radial directions.
        def prelim(id):
            tri=fd.corners@M[id,:,:2].transpose(0,2,1)+offset[id,None,:]
            return np.concatenate((unit(np.cross(tri,np.roll(tri,1,axis=1))),unit(M[id,:,2])[:,None,:]),axis=1)
        axes=np.concatenate((prelim(I),prelim(J),unit(C[I]-C[J])[:,None,:]),axis=1)
        At=axes@A.transpose(0,2,1);Bt=axes@B.transpose(0,2,1)
        gap=np.maximum(At.min(2)-Bt.max(2),Bt.min(2)-At.max(2)).max(1)
        ix=gap<1e-6
        A,B,I,J=A[ix],B[ix],I[ix],J[ix]
        tests[1]+=len(I)
        if not len(I):continue
        # Test all main-body convex hull face normals against full assemblies, both directions. Positive separation proves no intersection.
        gaps=np.full(len(I),-np.inf)
        for id in (I,J):
            ns=unit(N[id]@np.linalg.inv(M[id]))
            At=ns@A.transpose(0,2,1);Bt=ns@B.transpose(0,2,1)
            gaps=np.maximum(gaps,np.maximum(At.min(2)-Bt.max(2),Bt.min(2)-At.max(2)).max(1))
        ix=gaps<1e-6
        A,B,I,J,gaps=A[ix],B[ix],I[ix],J[ix],gaps[ix]
        tests[2]+=len(I)
        for i,j,gap in zip(I,J,gaps):
            records.append([t,i,j,gap,max(tr.dock[i],tr.dock[j])-t,*C[i],*C[j]])
    print("complete camera sphere",minRadar,"convex",minView,"reach",maxReach)
    print("gasket",gasket,"max radius",radii.max(),"counts",tests,"worst camera per ID")
    for i in sorted({int(r[2]) for r in camera}):print(i,np.round(min(r for r in camera if r[2]==i),6))
    if len(records):
        a=np.array(records)
        for lead in [0,.1,.25,.5,1,2,3,4]:
            b=a[a[:,4]>=lead]
            if not len(b):continue
            print("lead",lead,len(b),len(set(map(tuple,b[:,1:3]))),"peak candidate",np.round(b[b[:,3].argmin()],6))
        print("top leads, conservative candidates only")
        for r in sorted(records,key=lambda r:-r[4])[:10]:print(np.round(r,5))
    return np.array(records)
from functools import lru_cache
from scipy.optimize import linprog
class Parts(fd.Forge):
    def __init__(self,k):
        super().__init__(807+k)
        self.pieces=[]
        self.hull(k)
    def solid(self,*args,**kw):
        i=len(self.faces)
        super().solid(*args,**kw)
        q=np.ascontiguousarray(self.faces[i:],dtype='f4')[:,:,:3].reshape(-1,3)
        self.pieces.append(np.unique(q,axis=0).astype(float))
@lru_cache(maxsize=3)
def parts(k):
    f=Parts(k)
    bodies=f.pieces[3:]
    arr=np.concatenate(bodies,axis=0)
    ix=np.cumsum([0]+list(map(len,bodies)))
    return arr,ix
def exact(t,i,j):
    # A certificate of rigid overlap between two generated convex solid elements:
    # find a ball satisfying both transformed hulls' half-space constraints.
    inst=tr.deploy(t)[0][0,:,:3].astype(float)
    def world(k):
        p,ix=parts(tr.variant[k])
        a=p@inst[k,:,:3].T+inst[k,:,3]
        return a,ix,np.minimum.reduceat(a,ix[:-1],axis=0),np.maximum.reduceat(a,ix[:-1],axis=0)
    a,ia,la,ha=world(i);b,ib,lb,hb=world(j)
    test=(ha[:,None,:]>lb[None,:,:]).all(2)&(hb[None,:,:]>la[:,None,:]).all(2)
    pairs=np.argwhere(test)
    for l,m in pairs:
        p=a[ia[l]:ia[l+1]];q=b[ib[m]:ib[m+1]]
        if np.linalg.matrix_rank(p[1:]-p[:1])<3 or np.linalg.matrix_rank(q[1:]-q[:1])<3:continue
        cp,cq=ConvexHull(p).equations,ConvexHull(q).equations
        if np.any(np.min(p@cq[:,:3].T+cq[:,3],axis=0)>-1.e-7):continue
        if np.any(np.min(q@cp[:,:3].T+cp[:,3],axis=0)>-1.e-7):continue
        planes=np.concatenate((cp,cq),axis=0)
        x=linprog([0,0,0,-1],A_ub=np.c_[planes[:,:3],np.ones(len(planes))],b_ub=-planes[:,3],bounds=[(None,None)]*3+[(0,None)],method="highs")
        if not x.success:continue
        r=x.x[-1]
        if r<1e-7: continue
        pos=x.x[:3]
        uv=pos[:2]*tr.F/(tr.D(t)-pos[2])+[tr.pan(t),tr.tilt(t)]
        return (t,i,j,l+3,m+3,round(float(r),7),np.round(pos,5).tolist(),np.round([uv[0]*9/16+.5,.5-uv[1]],4).tolist())
    return None
if __name__=="__main__":
    evalrun(*(map(float,sys.argv[1:])))
