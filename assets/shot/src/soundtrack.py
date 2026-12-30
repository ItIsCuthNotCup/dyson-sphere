"""Add the final 48 kHz mix without encoding a second generation of pictures."""
if not __debug__:
    raise RuntimeError("Run without -O and unset PYTHONOPTIMIZE to enable required checks.")

from pathlib import Path
import sys,subprocess as sp,av,imageio_ffmpeg
BASE=[imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-hide_banner','-nostdin','-y']
def mux(p,out):
    p,out=map(Path,(p,out))
    audio=['-c:a','pcm_s24le'] if out.suffix=='.mov' else ['-c:a','aac','-b:a','320k']
    tag=['-tag:v','hvc1'] if '8K' in p.name else []
    tmp=out.with_suffix('.temp'+out.suffix)
    sp.run([*BASE,'-i',str(p),'-i','dyson-sphere.wav','-map','0:v:0','-map','1:a:0','-map_metadata','-1',
            '-c:v','copy',*tag,*audio,'-ar','48000','-ac','2','-movflags','+faststart+write_colr',
            '-metadata','title=dyson-sphere','-metadata','comment=Science fiction. Solar observations from NASA SDO AIA. Star field from NASA Goddard SVS, Ernie Wright.',str(tmp)],check=True)
    with av.open(str(tmp)) as f:
        a,=f.streams.audio
        v,=f.streams.video
        assert v.average_rate==48 and v.frames==2304
        assert v.duration*v.time_base==48 and a.duration*a.time_base==48
        assert v.start_time==a.start_time==0 and a.codec_context.sample_rate==48000
    tmp.replace(out)
    print('Ready',out,out.stat().st_size,flush=True)
if __name__=='__main__':
    for name in ['dyson-sphere.mp4','dyson-sphere-8K.mp4','dyson-sphere.mov']:
        if Path(name).exists(): raise FileExistsError(name)
        mux(Path('build/picture')/name, name)
