"""Resident GPU maps. Linear temporal reconstruction on NASA's original frame grid."""
if not __debug__:
    raise RuntimeError("Run without -O and unset PYTHONOPTIMIZE to enable required checks.")

from pathlib import Path
import os,sys,ctypes as C, time,json
from functools import lru_cache
import numpy as np,cv2 as cv,av
import trajectory as tr,foundry
from scipy.interpolate import PchipInterpolator
cv.setNumThreads(3)
@lru_cache(maxsize=1)
def device():
    lib=C.CDLL(str(Path('build/sky.so').resolve()))
    lib.model.argtypes=[C.c_int,C.c_int,C.c_void_p]
    lib.assembly.argtypes=[C.c_int,C.c_void_p,C.c_int,C.c_void_p]
    assert not lib.start()
    for i,geo in enumerate(foundry.models()):
        assert not lib.model(i,len(geo),geo.ctypes.data)
    lib.loadMap.argtypes=[C.c_int]*3+[C.c_void_p]
    lib.paint.argtypes=[C.c_void_p]+[C.c_int]*4+[C.c_float]*2
    lib.star.argtypes=[C.c_void_p,C.c_int,C.c_int,C.c_int]
    lib.lensdata.argtypes=[C.c_void_p]
    lib.finish.argtypes=[C.c_void_p]*2+[C.c_int]*3
    lib.outputs.argtypes=[C.c_int]*2+[C.c_void_p]*3
    lut=np.fromfile('assets/AgX.bin',dtype='f2')
    assert len(lut)==97**3*4 and not lib.lensdata(lut.ctypes.data)
    sky=np.memmap('build/milky.bin',mode='r',dtype='f2')
    assert sky.size==16384*8192*4 and not lib.loadMap(1,16384,8192,sky.ctypes.data)
    return lib
def send(index,buf):
    assert buf.flags.c_contiguous and buf.dtype==np.uint8
    assert not device().loadMap(index,buf.shape[1],buf.shape[0],buf.ctypes.data)
class Source:
    def __init__(self):
        self.reader=av.open('assets/SDO_2014-06-10_171_Two4One_ProRes_4k.mov')
        self.st=self.reader.streams.video[0]
        self.st.thread_count=4
        self.at=-10
        self.loaded=[-1,-1]
        self.good=np.setdiff1d(np.arange(667),json.loads(Path('assets/suspect-frames.json').read_text()))
        self.timemap=PchipInterpolator([0,5,12,18,24,33,39,48],[276,376,435,479,523,574,601,663])
    def read(self,n):
        if n<=self.at or n-self.at>4:
            self.reader.seek(int(n/self.st.average_rate/self.st.time_base),stream=self.st,any_frame=True)
            self.frames=self.reader.decode(self.st)
            self.at=-1
        while self.at<n:
            a=next(self.frames)
            self.at=int(round(a.pts*a.time_base*self.st.average_rate))
        assert self.at==n
        return a.reformat(format='rgba',src_colorspace='ITU709').to_ndarray()
    def pair(self,t):
        tm=float(self.timemap(t))
        k=int(np.clip(self.good.searchsorted(tm),1,len(self.good)-1))
        l,r=map(int,self.good[k-1:k+1])
        for n in [l,r]:
            if n not in self.loaded:
                slot=next(i for i in (0,1) if self.loaded[i] not in (l,r))
                send(slot*2,self.read(n));self.loaded[slot]=n
        a=(tm-l)/(r-l)
        return a if self.loaded[0]==l else 1-a
@lru_cache(maxsize=1)
def source():
    return Source()
def image(t,w=3840,n=8,shutter=.375,capture=True):
    import thermal
    thermal.check()
    lib=device()
    blend=source().pair(t)
    h=w*9//16
    out=np.empty((h,w,3),'u2') if capture else None
    center=tr.params(t)
    center[17]=blend
    if t<5.96:
        interval=shutter/tr.FPS
        plus=tr.params(t+interval*.5)
        minus=tr.params(t-interval*.5)
        center[52:57]=(plus-minus)[[0,1,3,4,6]]
    assert not lib.star(center.ctypes.data,w,h,n)
    i=np.arange(n)
    xy=np.column_stack((i*.754877666+.18,i*.569840291+.95))%1
    xy=(np.argsort(np.argsort(xy,axis=0),axis=0)+.5)/n-.5
    for k in range(n):
        sh=((k+.5)/n-.5)
        time_sample=t+sh*shutter/tr.FPS
        cam=tr.params(time_sample)
        mat,jets,nj=tr.deploy(time_sample)
        assert not lib.assembly(mat.size//16,mat.ctypes.data,nj,jets.ctypes.data)
        cam[17]=blend
        x,y=xy[k]
        assert not lib.paint(cam.ctypes.data,w,h,k,n,x,y)
    assert not lib.finish(center.ctypes.data,out.ctypes.data if capture else None,w,h,round(t*tr.FPS))
    return out
if __name__=='__main__':
    w=int(os.getenv('W','1728'));n=int(os.getenv('N','6'))
    if not 160 <= w <= 7680 or w%16 or not 1 <= n <= 64:
        raise SystemExit("Choose W divisible by 16 in [160,7680] and N in [1,64].")
    for arg in sys.argv[1:]:
        if not arg.replace('.','',1).isascii() or not arg.replace('.','',1).isdigit() or not 0<=float(arg)<48:
            raise SystemExit("Use times in seconds between 0 and 48, excluding 48.")
        path=Path('tmp')/('star-'+arg+'.jpg')
        if path.exists() or path.is_symlink(): raise FileExistsError(path)
        start=time.monotonic()
        a=image(float(arg),w,n)
        print(arg,round(time.monotonic()-start,3),np.round(a.mean((0,1))/65535,4),np.round(np.percentile(a[::4,::4,:],[25,75,95,99,100])/65535,3),flush=True)
        if not cv.imwrite(str(path),np.uint8(a[:,:,::-1]/257+.5),[1,97]): raise IOError(path)
