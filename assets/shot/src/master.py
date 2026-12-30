"""Native 8K shutter integration, 10-bit HEVC, UHD H.264 and ProRes 422 HQ."""
from pathlib import Path
import os,time,sys,subprocess,shutil,hashlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np,cv2 as cv,av,imageio_ffmpeg
import field,trajectory as tr
W,H=7680,4320
FPS=tr.FPS
BLOCK=96
PARTS=tr.COUNT//BLOCK
assert tr.COUNT==PARTS*BLOCK
TITLE='dyson-sphere'
ROOT=Path('build')/TITLE
ROOT.mkdir(exist_ok=True,parents=True)
for name in ['Stills','review',ROOT/'thumbs']:Path(name).mkdir(exist_ok=True,parents=True)
TARGET={'film':TITLE+'.mp4','full':TITLE+'-8K.mp4','edit':TITLE+'.mov'}
CREDIT='dyson-sphere. A work of science fiction. Solar imagery from NASA Goddard SDO AIA. Deep Star Maps from NASA Goddard SVS and Ernie Wright. Native 7680 x 4320.'
BASE=[imageio_ffmpeg.get_ffmpeg_exe(),'-nostdin','-hide_banner','-loglevel','error','-y','-filter_threads','3']
VIDEO=['-f','rawvideo','-pix_fmt','rgb48le','-video_size','3840x2160','-framerate',str(FPS),'-i','pipe:0']
TAG=['-color_range','tv','-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709']
def convert(fmt):
    return ['-map','0:v:0','-vf','scale=out_color_matrix=bt709:out_range=tv:flags=lanczos+accurate_rnd+full_chroma_int,format='+fmt+',setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709',*TAG]
def path(i,k):
    return ROOT/(f'{k}-{i:02}'+Path(TARGET[k]).suffix)
def smaller(i):
    return subprocess.Popen([*BASE,*VIDEO,*convert('yuv420p'),'-c:v','libx264','-crf','10','-preset','medium','-profile:v','high','-threads:v','5','-g',str(BLOCK),str(path(i,'film')),*convert('yuv422p10le'),'-c:v','prores_ks','-profile:v','3','-vendor','apl0','-threads:v','5',str(path(i,'edit'))],stdin=subprocess.PIPE)
def bigger(i):
    out=av.open(str(path(i,'full')),'w')
    s=out.add_stream('hevc_nvenc',rate=FPS)
    c=s.codec_context
    c.width=W;c.height=H;c.pix_fmt='p010le';c.codec_tag='hvc1'
    c.colorspace=c.color_range=c.color_trc=c.color_primaries=1
    # Use the higher quality setting on all 24 blocks. Hard surface detail,
    # fire and faint stars all need more bandwidth than the default VBR allows.
    c.options={'preset':'p7','tune':'hq','rc':'constqp','qp':'18','profile':'main10','bf':'3','g':str(BLOCK)}
    return out,s
stills={f:f'{TITLE}-{f:04}' for f in [*range(1,tr.COUNT+1,96),753,1584,1585,1872,1874,tr.COUNT]}
def samples(i):
    return [12,14,16,16,20,20,24,28,23,25,32,26,24,25,22,21,18,15,16,18,20,21,20,20][i]
def save(p,where):
    assert cv.imwrite(str(where),p[:,:,::-1],[16,2])
def section(i):
    assert shutil.disk_usage('.').free>7_000_000_000
    lib=field.device()
    proc=smaller(i)
    out,s=bigger(i)
    pool=ThreadPoolExecutor(2)
    jobs=[]
    lastWrite=None
    start=time.monotonic()
    for j in range(BLOCK):
        f=i*BLOCK+j+1
        t=(f-1)/FPS
        t0=time.monotonic()
        current=field.image(t,W,n=samples(i),capture=f in stills)
        if current is not None:
            jobs.append(pool.submit(save,current,Path('Stills')/(stills[f]+'.png')))
        q=np.empty((H//2,W//2,3),'u2')
        a=av.VideoFrame(W,H,'p010le')
        assert [p.line_size for p in a.planes]==[2*W,2*W]
        assert not lib.outputs(W,H,a.planes[0].buffer_ptr,a.planes[1].buffer_ptr,q.ctypes.data)
        a.pts=j
        for packet in s.encode(a):out.mux(packet)
        if lastWrite:assert lastWrite.result()==q.nbytes
        lastWrite=pool.submit(proc.stdin.write,q.data)
        thumb=cv.resize(q,(640,360),interpolation=cv.INTER_AREA)
        assert cv.imwrite(str(ROOT/f'thumbs/{f:04}.jpg'),np.uint8(thumb[:,:,::-1]/257.+.5),[1,95])
        print('FRAME',f,'seconds',round(time.monotonic()-t0,3),'mean',round(float(thumb.mean()/65535),5),'peak',round(float(q.max()/65535),5),flush=True)
    assert lastWrite.result()==q.nbytes
    proc.stdin.close()
    for packet in s.encode():out.mux(packet)
    assert not s.codec_context.options,s.codec_context.options
    out.close()
    for job in jobs:job.result()
    pool.shutdown()
    assert proc.wait()==0
    for k in TARGET:
        with av.open(str(path(i,k))) as src:
            st=src.streams.video[0]
            assert st.frames==BLOCK and st.average_rate==FPS
            assert st.codec_context.width==(W if k=='full' else W//2)
    (ROOT/f'{i:02}.ok').write_text(str(BLOCK)+' frames\n')
    print('SECTION',i,'done',round(time.monotonic()-start,1),time.asctime(),flush=True)
def mux(k):
    assert all((ROOT/f'{i:02}.ok').exists() for i in range(PARTS))
    files=[path(i,k) for i in range(PARTS)]
    listing=ROOT/(k+'.txt')
    listing.write_text(''.join(f'file {p.name}\nduration {BLOCK/FPS:.9f}\n' for p in files))
    tmp=ROOT/('joined-'+k+files[0].suffix)
    options=['-tag:v','hvc1'] if k=='full' else []
    subprocess.run([*BASE,'-f','concat','-safe','1','-i',str(listing),'-c:v','copy',*options,*TAG,'-movflags','+faststart+write_colr','-metadata','title='+TITLE+' '+('8K' if k=='full' else 'UHD'),'-metadata','comment='+CREDIT,str(tmp)],check=True)
    with av.open(str(tmp)) as src:
        st=src.streams.video[0]
        assert st.frames==tr.COUNT and st.average_rate==FPS and st.duration*st.time_base==tr.DURATION
    tmp.replace(TARGET[k])
    print('READY',TARGET[k],flush=True)
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='mux':
        for k in TARGET:mux(k)
    else:
        order=list(map(int,sys.argv[1:])) or list(range(PARTS))
        for i in order:
            if not (ROOT/f'{i:02}.ok').exists():
                print('START',i,time.asctime(),flush=True)
                section(i)
