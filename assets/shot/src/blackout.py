"""Independent optical test with the Sun enabled during totality.

Run from the root of a compiled working copy. The production star kernel
normally skips work during the hold. Overriding only its timestamp restores
radiance. The spacecraft, camera and their exposure all keep their true time.
"""
from pathlib import Path
import ctypes as C
import json
import numpy as np
import field,trajectory as tr

def check(w=3840):
    lib=field.device()
    star=lib.star
    def continuous(p,width,height,n):
        buf=C.cast(p,C.POINTER(C.c_float))
        cam=np.ctypeslib.as_array(buf,shape=(64,)).copy()
        # Reuse the last fully computed pose of the star for a repeatable lamp.
        cam[1]=32.97
        return star(cam.ctypes.data,width,height,n)
    lib.star=continuous
    stats=[]
    h=w*9//16
    try:
        for i in range(33*tr.FPS,39*tr.FPS):
            t=i/tr.FPS
            pic=field.image(t,w,1,shutter=0.)
            o=tr.params(t)
            # Crop to the sightlines to the Sun, loops and extended gas.
            r=1.35*o[6]*h
            u,v=w*.5+o[3]*h,h*(.5-o[4])
            x1,y1=int(u-r),int(v-r)
            x2,y2=int(u+r)+1,int(v+r)+1
            a=pic[y1:y2,x1:x2].max(axis=2)
            y,x=np.ogrid[y1:y2,x1:x2]
            mask=(x+.5-u)**2+(y+.5-v)**2<=r*r
            a=a[mask]
            stats.append(dict(frame=i+1,peak=round(int(a.max())/257.,4),
                              rays=len(a),over_4=int(np.count_nonzero(a>4*257))))
            if (i+1)%48==0:print(stats[-1],flush=True)
    finally:
        lib.star=star
    report=dict(resolution=[w,h],shutter=0,samples_per_pixel=1,
        test="Full solar emission during the blackout, projected radius times 1.35. Peak RGB on a 0 to 255 scale.",
        frames=len(stats),max_peak=max(d['peak'] for d in stats),
        rays=sum(d['rays'] for d in stats),over_4=sum(d['over_4'] for d in stats))
    print(report)
    report['samples']=stats
    Path('review/blackout.json').write_text(json.dumps(report,indent=1)+'\n')
if __name__=='__main__':check()
