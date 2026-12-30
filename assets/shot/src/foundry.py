"""Parametric spacecraft modeled in edge-length units. Counterclockwise XY deck."""
import math
import numpy as np
from pathlib import Path
from math import cos,sin,pi,sqrt
T=sqrt(3)*.5
corners=np.array([[0.,0.],[1.,0.],[.5,T]])
cen=corners.mean(0)
def poly(s):return cen+(corners-cen)*s
class Forge:
    def __init__(self,seed):
        self.r=np.random.default_rng(seed)
        self.faces=[]
        self.base(0)
    def base(self,i):
        self.o=corners[i]
        self.a=corners[(i+1)%3]-self.o
        self.b=np.array([-self.a[1],self.a[0]])
    def face(self,a,b,c,m,r,ao=1.):
        self.faces.append([(*a,m),(*b,r),(*c,ao)])
    def belt(self,p,q,m,r,ao=1):
        for i in range(len(p)):
            self.face(p[i-1],p[i],q[i],m,r,ao)
            self.face(p[i-1],q[i],q[i-1],m,r,ao)
    def solid(self,q,z,h,m,bevel=.0,ao=1,r=None,wall=None):
        r=self.r.random() if r is None else r
        A=np.column_stack((q,np.full(len(q),z)))
        B=A.copy();B[:,2]+=h-bevel
        self.belt(A,B,m if wall is None else wall,r,ao*.68)
        if bevel:
            n=q-q.mean(0)
            C=B.copy();C[:,2]+=bevel
            C[:,:2]-=bevel*n/(np.max(np.abs(n),axis=1,keepdims=True)+1e-12)
            self.belt(B,C,6 if m not in (2,3,4,7) else m,r,ao)
            B=C
        for i in range(2,len(q)):
            self.face(A[0],A[i],A[i-1],m,r,ao*.65)
            self.face(B[0],B[i-1],B[i],m,r,ao)
    def rect(self,x,y,z,w,d,h,m=0,b=.0,ao=1,ang=0):
        a=self.a*cos(ang)+self.b*sin(ang);bb=self.b*cos(ang)-self.a*sin(ang)
        q=self.o+self.a*x+self.b*y+np.array([[-w,-d],[w,-d],[w,d],[-w,d]])@np.stack([a,bb])*.5
        self.solid(q,z,h,m,b,ao)
    def disk(self,x,y,z,r,h,m=0,n=20,b=.0,a=0):
        t=np.arange(n)*2*pi/n+a
        q=self.o+self.a*x+self.b*y+r*(np.cos(t)[:,None]*self.a+np.sin(t)[:,None]*self.b)
        self.solid(q,z,h,m,b)
    def loop(self,s1,s2,z,h,m=0,b=.0):
        A,B=poly(s1),poly(s2)
        for i in range(3):self.solid(np.asarray([A[i-1],A[i],B[i],B[i-1]]),z,h,m,b)
    def hull(self,variant):
        # A thin compressible overlap gasket, stepped reveals and a recessed clear throat.
        self.loop(1.0015,.683,-.004,.005,1)
        self.loop(.989,.686,.000,.027,0,.003)
        self.loop(.987,.955,.025,.012,6,.002)
        self.loop(.944,.706,.026,.013,1,.001)
        self.loop(.704,.675,.021,.026,2,.002)
        self.loop(.697,.686,.047,.004,5,.0006)
        self.loop(.978,.690,-.017,.017,2,.002)
        self.loop(.952,.80,-.028,.013,5,.001)
        self.loop(.91,.88,-.031,.005,6)
        # Each corner has its own set of tapered vanes and a separate service core.
        for side in range(3):
            self.base(side)
            u=self.r.random
            self.rect(.5,.015,.035,.73,.010,.008,5,.0012)
            self.rect(.5,.071,.038,.675,.018,.012,0,.0017)
            self.rect(.5,.067,.050,.63,.0022,.0017,2)
            for j in range(23):
                x=.5+(j-11)*.029
                h=u()*.009
                self.rect(x,.045,.036,.026,.032,.012+h,0 if j%4 else 6,.0017)
                if j%3:
                    self.rect(x,.045,.048+h,.020,.009,.003,1)
                if j%7==0:self.rect(x,.03,.049+h,.009,.0018,.0016,3)
            for j in range(34):
                x=.5+(j-16.5)*.024
                self.rect(x,.021,.035,.009,.017,.010+u()*.004,6 if j%2 else 1)
            # Telescoping kinematic capture jaws.
            for x in [.254,.746]:
                self.rect(x,.039,.043,.069,.065,.031,0,.004)
                self.rect(x,.033,.073,.05,.044,.008,1,.001)
                for j in range(6):self.rect(x+(j-2.5)*.007,.029,.081,.004,.027,.003,5)
                for dx in [-.031,.031]:
                    self.rect(x+dx,.031,.065,.009,.054,.014,2,.001)
            for x in [.36,.64]:
                self.rect(x,.069,.046,.068,.023,.016,2,.002)
                self.rect(x,.066,.062,.052,.014,.005,1)
                for j in [-2,-1,0,1,2]:self.rect(x+j*.009,.065,.067,.0045,.01,.002,6)
            # Turbine race under the rotating latch.
            self.disk(.5,.048,.04,.046,.024,6,32,.003)
            self.disk(.5,.048,.064,.041,.003,1,32)
            self.disk(.5,.048,.067,.033,.003,2,32)
            # Bastion at this vertex with terraces, cooling fins, a spire and beacons.
            self.disk(.097,.056,.018,.039,.05,0,6,.004)
            self.disk(.111,.064,.067,.04,.026,6,6,.004)
            self.disk(.111,.064,.093,.030,.019,1,6,.002)
            spire=(.08+.035*u())*(1.34 if variant==0 else .95 if variant==1 else .68)
            for j in range(5):
                h=spire*.20
                self.disk(.111,.064,.111+h*j,.022-.0033*j,h+.001,0 if j%2==0 else 5,8,.001)
            self.disk(.111,.064,.111+spire,.005,.019,6,8)
            self.disk(.111,.064,.129+spire,.002,.018,2,6)
            self.disk(.111,.064,.146+spire,.0022,.0028,3,6)
            for j in range(28):
                a=j*pi/14
                x,y=.111+.032*cos(a),.064+.032*sin(a)
                h=(.028+.045*u()+.017*sin(7*a))*(1.32 if variant==0 else 1)
                self.rect(x,y,.087,.008,.005,h,5 if j%7==0 else 0,.0007,ang=a)
                if j%3==0:self.rect(x,y,.087+h,.003,.002,.0018,3 if j%6 else 4,ang=a)
            # Cooling fins taper away from the high corner mass.
            for flip in (0,1):
                for j in range(15):
                    t=j/15
                    xx=.147+t*.19
                    yy=.031+u()*.017
                    x,y,ang=(xx,yy,0) if flip==0 else (.5*xx+T*yy,T*xx-.5*yy,pi/3)
                    h=.011+(.049+.064*u())*(1-t)**2
                    self.rect(x,y,.043,.009,.015+u()*.017,h,0 if j%5 else 6,.001,ang=ang)
            for j in range(9):
                self.rect(.5+(j-4)*.068,.039,-.042,.055,.034,.016,0,.002)
                self.rect(.5+(j-4)*.068,.039,-.044,.048,.021,.003,5)
            # On the Sun-facing deck a receiver is mounted independently of the leaves.
            self.disk(.104,.060,-.043,.046,.024,8,12,.002)
            self.disk(.104,.060,-.054,.038,.012,2,20)
            self.disk(.104,.060,-.057,.033,.005,1,20)
            self.disk(.104,.060,-.062,.018,.006,6,8)
            self.disk(.104,.060,-.064,.014,.004,8,8)
            for j in range(6):
                a=pi*j/3
                self.rect(.104+.030*cos(a),.060+.030*sin(a),-.056,.035,.005,.013,5,ang=a)
            self.rect(.5,.032,-.037,.665,.052,.011,8)
            for i in range(17):
                x=.5+(i-8)*.037
                h=.011+.005*u()+.003*(i%3)
                self.rect(x,.034,-.038-h,.032,.044,h,8)
                self.rect(x,.034,-.040-h,.024,.037,.003,1)
                for k in range(3):
                    self.rect(x-.011+.011*k,.034,-.043-h,.004,.031,.005,2 if i%4 else 5)
            self.rect(.5,.014,-.042,.72,.005,.011,6)
            for x in (.283,.717):
                self.rect(x,.056,-.060,.074,.031,.034,0)
                self.rect(x,.056,-.064,.060,.020,.006,5)
                for i in range(6):self.rect(x+.009*(i-2.5),.056,-.066,.004,.014,.004,1)
    def leaf(self):
        # Hinge in local X, apex +Y. Interleaved gaskets behind the leaf.
        q=np.array([[-.352,-.002],[.352,-.002],[0,.2035]])
        self.solid(q,-.011,.026,1,.0018)
        self.solid(q*.97,.015,.009,0,.0012)
        self.solid(np.array([[-.299,.012],[.299,.012],[0,.185]]),.024,.002,7)
        for j in [-1,1]:
            self.rect(j*.151,.100,.023,.348,.009,.007,5,.001,ang=-j*pi/6)
            self.rect(j*.153,.105,.027,.332,.002,.004,6,ang=-j*pi/6)
        for j in range(-5,6):
            x=j*.045
            h=.146-abs(x)*.535
            self.rect(x,.022+h*.5,.025,.002,h,.0018,6)
        self.rect(0,.008,.023,.567,.008,.010,6,.001)
        for j in range(-3,4):
            self.rect(.068*j,.01,.030,.044,.009,.005,1)
        self.rect(0,.109,.026,.027,.121,.005,0,.001)
        self.rect(0,.110,.031,.008,.088,.001,5)
        self.disk(0,.170,.026,.013,.006,2,6,.001)
        # The articulated absorber carries the same inboard detail while deployed.
        self.solid(np.array([[-.328,.004],[.328,.004],[0,.194]]),-.014,.004,8)
        for sign in [-1,1]:
            self.rect(.154*sign,.095,-.018,.331,.009,.005,5,ang=-sign*pi/6)
            self.rect(.126*sign,.024,-.026,.082,.027,.013,0)
            self.rect(.126*sign,.024,-.030,.069,.017,.005,2)
            self.rect(.126*sign,.024,-.032,.048,.010,.003,8)
        for j in range(-8,9):
            h=.145-abs(j)*.016
            self.rect(.029*j,.010+.5*h,-.017,.0035,h,.004,0)
        self.solid(np.array([[-.017,.013],[.017,.013],[0,.177]]),-.023,.010,6)
        self.rect(0,.066,-.025,.007,.100,.008,8)
        self.rect(0,.006,-.019,.594,.004,.006,5)
    def lock(self):
        self.disk(0,0,0,.037,.009,6,28,.001)
        self.disk(0,0,.009,.030,.005,1,28)
        self.disk(0,0,.014,.016,.003,2,16)
        self.disk(0,0,.017,.012,.002,0,12)
        self.disk(0,0,.019,.005,.001,4,12)
        for k in range(18):
            a=k*pi/9
            self.rect(.026*cos(a),.026*sin(a),.013,.012,.004,.004,5 if k%3 else 6,ang=a)
        for k in range(3):
            a=k*2*pi/3
            self.rect(.024*cos(a),.024*sin(a),.017,.019,.006,.004,2,.0007,ang=a)
            self.rect(.028*cos(a),.028*sin(a),.021,.008,.002,.0008,3,ang=a)
def models():
    for k in range(5):
        f=Forge(807+k)
        if k<3:f.hull(k)
        elif k==3:f.leaf()
        else:f.lock()
        yield np.ascontiguousarray(f.faces,dtype='f4').reshape(-1,4)
if __name__=='__main__':
    for x in models():print(len(x)//3,'triangles')
