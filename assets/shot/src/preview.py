"""Compact first pass for checking motion, framing and tonal continuity."""
import numpy as np,cv2 as cv,subprocess,imageio_ffmpeg
from pathlib import Path
import field,trajectory as tr,sys,time,json
def render(w=1280,n=6):
    if not 160<=w<=7680 or w%32 or not 1<=n<=64:
        raise ValueError("Use width divisible by 32 in [160,7680] and samples in [1,64].")
    if Path('build/Preview.mp4').exists(): raise FileExistsError('build/Preview.mp4')
    h=w*9//16
    Path('build').mkdir(exist_ok=True)
    cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-nostdin','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb48le','-video_size',f'{w}x{h}','-framerate','48','-i','pipe:0','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-c:v','libx264','-crf','14','-preset','veryfast','-threads','6','-colorspace','bt709','-color_trc','bt709','-color_primaries','bt709','-movflags','faststart','build/Preview.mp4']
    p=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    metrics=[];prev=None;start=time.monotonic()
    for i in range(tr.COUNT):
        t=i/48
        a=field.image(t,w,n=n,shutter=.375)
        p.stdin.write(a.data)
        b=cv.resize(a,(480,270),interpolation=cv.INTER_AREA).astype('f4')/257
        y=cv.cvtColor(b,cv.COLOR_RGB2GRAY)
        delta=0 if prev is None else float(cv.absdiff(prev,y).mean())
        metrics.append([i+1,t,float(y.mean()),delta,float(y.max()),float((y>=250).mean())])
        prev=y
        if (i+1)%96==0:print(i+1,round(time.monotonic()-start,2),metrics[-1][2:],flush=True)
    p.stdin.close();assert not p.wait()
    np.savetxt('build/preview.csv',metrics,delimiter=',',fmt='%.7f')
if __name__=='__main__':render(*map(int,sys.argv[1:]))
