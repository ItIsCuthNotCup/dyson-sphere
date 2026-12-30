"""Compare the silent dyson-sphere picture masters with 16-bit RGB stills.

    python src/fidelity.py
    python src/fidelity.py --with-mov
    python src/fidelity.py --root tmp/qc --frames 12 --stills 1

Frame numbers in filenames are one-based. The root holds both movies and the
Stills/ directory. No source project, renderer, CUDA device or network needed.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

from inspect_movie import BLOCK, ENCODINGS, FPS, FRAMES, PRORES, SIZES, check, digest, rnd
import av
import cv2 as cv
import numpy as np

cv.setNumThreads(1)
ROOT = Path(__file__).resolve().parents[1]
PLANNED = tuple(sorted({*range(1,FRAMES+1,BLOCK),753,1584,1585,1872,1874,FRAMES}))


def decode(path, frame, width, expected, threads):
    """Sample by presentation time. Keep planar codes without RGB conversion."""
    with av.open(str(path)) as src:
        v = src.streams.video[0]
        check((v.width,v.height)==SIZES[width], f"Unexpected video dimensions in {path.name}")
        check(v.average_rate==FPS and v.frames in (0,expected),
              f"Unexpected video duration or fps in {path.name}")
        v.thread_count = threads
        v.thread_type = "AUTO"
        v.codec_context.options = {"err_detect":"explode"}
        src.seek(int((frame-1)/(FPS*v.time_base)),stream=v,any_frame=False,backward=True)
        for f in src.decode(v):
            check(f.pts is not None and not f.is_corrupt, "Invalid decoded frame")
            idx = 1+f.pts*f.time_base*FPS
            if idx < frame:
                continue
            check(idx==frame, f"Frame {frame} missing in {path.name}")
            expected_format = PRORES[2] if path.suffix==".mov" else ENCODINGS[width][2]
            check(f.format.name==expected_format and int(f.color_range)==1,
                  f"Expected limited-range {expected_format} in {path.name}")
            dtype = np.dtype("u1" if f.format.name=="yuv420p" else "<u2")
            return tuple(np.ndarray((p.height,p.width),dtype,buffer=p,
                         strides=(p.line_size,dtype.itemsize)).copy() for p in f.planes)
    raise ValueError(f"Frame {frame} missing in {path.name}")


def shrink(a, factor):
    if factor==1:
        return a
    return cv.resize(a,(a.shape[1]//factor,a.shape[0]//factor),interpolation=cv.INTER_AREA)


def psnr(mse):
    return rnd(-10*math.log10(mse)) if mse>0 else None


def compare(reference, planes, width):
    """Use 8x8 luma moments and area-matched chroma. Process stripes to cap RAM."""
    scale = 7680//width
    y,cb,cr = planes
    codes = 1 if y.dtype.itemsize==1 else 4
    chroma_y = y.shape[0]//cb.shape[0]
    totals = defaultdict(lambda:np.zeros(8,np.float64))
    color = np.zeros((2,3),np.float64)
    severe = 0
    worst = 0.
    location = [0,0]
    # All picture dimensions and stripe sizes divide into whole 8x8 blocks.
    for start in range(0,len(y),192):
        end = min(start+192,len(y))
        rgb = reference[start*scale:end*scale].astype(np.float32)
        rgb *= 1./65535
        # The UHD source averages each 2x2 group in display RGB. GPU output
        # is rounded to 16 bits before video conversion, negligible here.
        rgb = shrink(rgb,scale)
        ref = cv.transform(rgb,np.float32([[.0722,.7152,.2126]]))
        got = (y[start:end].astype(np.float32) - 16*codes)/(219*codes)
        a,b = shrink(ref,8),shrink(got,8)
        va = np.maximum(shrink(ref*ref,8)-a*a,0.)
        vb = np.maximum(shrink(got*got,8)-b*b,0.)
        cov = shrink(ref*got,8)-a*b
        ssim = (2*a*b+.0001)*(2*cov+.0009)/((a*a+b*b+.0001)*(va+vb+.0009))
        mse = shrink((ref-got)**2,8)
        _,mx,_,ij = cv.minMaxLoc(mse)
        if mx>worst:
            worst = mx
            location = [ij[0]*8,start+ij[1]*8]
        # A newly clipped pixel only counts if its reference was more than
        # 5% from that endpoint. Genuine black silhouettes and glare survive.
        severe += int(np.count_nonzero(((ref>.05)&(got<=0.))|((ref<.95)&(got>=1.))))
        # All masks are reference-selected. Detail can include a dark panel
        # on a dark background even if that area is absent in the encode.
        regions = {"all":np.ones(a.shape,bool), "lit":a>.03,
                   "shadow":(a>.005)&(a<.10), "highlight":a>.85, "edge":va>.04**2}
        for name,mask in regions.items():
            totals[name] += [mask.sum(), *[x[mask].sum(dtype=np.float64)
                for x in (a,b,mse,ssim,va,vb,cov)]]
        for i,(channel,index,denom) in enumerate(((cb,0,1.8556),(cr,2,1.5748))):
            # Centered box chroma matches the 10-bit writer. UHD's Lanczos
            # 4:2:0 resampler can give small differences at colored edges.
            ref_chroma = cv.resize(rgb[:,:,index]-ref,(width//2,(end-start)//chroma_y),
                                   interpolation=cv.INTER_AREA)/denom
            actual = (channel[start//chroma_y:end//chroma_y].astype(np.float32)-128*codes)/(224*codes)
            err = actual-ref_chroma
            color[i] += [err.size,err.sum(dtype=np.float64),(err*err).sum(dtype=np.float64)]
    stats = {}
    for name,t in totals.items():
        if not t[0]:
            stats[name] = {"blocks":0}
            continue
        n,rs,gs,mse,sim,va,vb,cov = t
        stats[name] = dict(blocks=int(n),fraction=rnd(n*64/y.size),
            reference_mean_255=rnd(255*rs/n),decoded_mean_255=rnd(255*gs/n),
            bias_255=rnd(255*(gs-rs)/n),PSNR_Y=psnr(mse/n),
            RMSE_255=rnd(255*math.sqrt(mse/n)),SSIM_Y=rnd(sim/n),
            contrast_ratio=rnd(math.sqrt(vb/va)) if va>1e-8*n else None,
            texture_correlation=rnd(cov/math.sqrt(va*vb)) if min(va,vb)>1e-8*n else None)
    chroma = {key:dict(bias_255=rnd(255*s/n),RMSE_255=rnd(255*math.sqrt(e/n)))
              for key,(n,s,e) in zip(("Cb","Cr"),color)}
    review = []
    lit = stats["lit"]
    if lit["blocks"]<1:
        review.append("no_lit_region")
    elif lit["SSIM_Y"]<.94 or abs(lit["bias_255"])>1.25 or lit["RMSE_255"]>4.:
        review.append("lit_area_difference")
    edge = stats["edge"]
    if edge["blocks"]>20 and (not .87<(edge["contrast_ratio"] or 0.)<1.13
                              or (edge["texture_correlation"] or 0.)<.92):
        review.append("edge_loss")
    for region in ("shadow","highlight"):
        zone = stats[region]
        if zone["blocks"]>20 and abs(zone["bias_255"])>1.5:
            review.append(region+"_bias")
    if severe > y.size*.0002:
        review.append("new_rail_clipping")
    if any(abs(c["bias_255"])>1.5 or c["RMSE_255"]>3. for c in chroma.values()):
        review.append("chroma_difference")
    return dict(width=width, regions=stats, chroma=chroma, new_rail_pixels=severe,
                worst_block_xy=location,worst_block_RMSE_255=rnd(255*math.sqrt(worst)),review=review)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--frames",type=int,default=FRAMES)
    p.add_argument("--title",default="dyson-sphere",help="shared movie and still filename prefix")
    p.add_argument("--stills",help="comma-separated PNG frame numbers, all, or planned (default for the full dyson-sphere film)")
    p.add_argument("--with-mov",action="store_true",help="also check UHD ProRes 422 HQ")
    p.add_argument("--threads",type=int,choices=range(1,9),default=2)
    p.add_argument("--out",type=Path,help="output JSON path, default review/fidelity.json under root")
    p.add_argument("--pictures",type=Path,help="optional directory containing the silent movies")
    args = p.parse_args()
    pictures = args.pictures or args.root
    title = args.title
    files = {f"{title}-8K.mp4":7680,f"{title}.mp4":3840}
    if args.with_mov:
        files[f"{title}.mov"] = 3840
    folder = args.root/"Stills"
    output = args.out or args.root/"review"/"fidelity.json"
    if args.stills=="planned" or (args.stills is None and title=="dyson-sphere" and args.frames==FRAMES):
        frames = PLANNED
    elif args.stills and args.stills!="all":
        frames = tuple(int(f) for f in args.stills.split(","))
    else:
        frames = tuple(sorted(int(f.stem.split("-")[-1])
            for f in folder.glob(f"{title}-[0-9][0-9][0-9][0-9].png")))
    check(frames and len(set(frames))==len(frames) and all(1<=f<=args.frames for f in frames),
          "Expected distinct, in-range numbered stills")
    report = dict(fps=FPS,expected_frames=args.frames,stills=list(frames),
        method="One-based 16-bit RGB PNGs in matched display space. UHD uses a 2x2 box reduction. Limited-range BT.709 planar video reconstructed without clamping. Cb and Cr errors include chroma resampling differences.",
        regions="8x8 reference blocks. Lit mean >3%, shadow 0.5 to 10%, highlight above 85%, edge standard deviation >4%. Masks may overlap. New rail pixels differ from the reference endpoint by over 5%. Worst block uses zero-based top-left coordinates.",
        limits="Still comparisons measure sampled encode fidelity only. See full decode reports for timing and temporal checks.",
        sha256={name:digest(pictures/name) for name in files},rows=[])
    if title=="dyson-sphere" and args.frames==FRAMES:
        report["planned_not_sampled"] = sorted(set(PLANNED)-set(frames))
    for frame in frames:
        filename = folder/f"{title}-{frame:04}.png"
        check(filename.is_file(),f"Missing reference {filename.name}")
        row = dict(frame=frame,source=filename.name,sha256=digest(filename),encodes={})
        for name,width in files.items():
            planes = decode(pictures/name,frame,width,args.frames,args.threads)
            if width==7680:
                ref = cv.imread(str(filename),cv.IMREAD_UNCHANGED)
                check(ref is not None and ref.dtype==np.uint16 and ref.shape==(4320,7680,3),
                      f"Expected native RGB16 reference {filename.name}")
            info = row["encodes"][name] = compare(ref,planes,width)
            del planes
            print(name,frame,"lit PSNR",info["regions"]["lit"].get("PSNR_Y"),
                  "lit SSIM",info["regions"]["lit"].get("SSIM_Y"),info["review"],flush=True)
        del ref
        report["rows"].append(row)
    report["status"] = "REVIEW" if any(info["review"] for r in report["rows"]
        for info in r["encodes"].values()) else "PASS"
    output.parent.mkdir(exist_ok=True,parents=True)
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(report["status"],output)


if __name__=="__main__":
    main()
