"""Inspect the silent 48 fps UHD and 8K SDR dyson-sphere picture masters with PyAV.

    python src/inspect_movie.py dyson-sphere.mp4 dyson-sphere-8K.mp4 dyson-sphere.mov
    python src/inspect_movie.py --width 7680 --frames 96 --cuts none tmp/full-04.mp4
    python src/inspect_movie.py --frames 96 --cuts 49,50 --threads 2 tmp/film-19.mp4

Each input gets a review/inspect_<stem>_<extension>.json report.
The default sequence is continuous. Use --cuts for intentional edits.
Frame numbers are one-based. A REVIEW is a visual inspection cue. A FAIL
exits nonzero.
"""
import argparse
import hashlib
import json
from collections import Counter
from bisect import bisect_right
import os
from pathlib import Path
from fractions import Fraction
import sys

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import av
import cv2 as cv
import numpy as np

cv.setNumThreads(1)
SIZES = {3840: (3840,2160), 7680: (7680,4320)}
FPS = 48
FRAMES = 2304
CUTS = ()
BLOCK = 96
POOL = (1920, 1080)
GRID = (32, 18)
# Legal black space, panel silhouettes and a bright stellar surface are
# all expected. Report rail occupancy and compare changes *within* a shot.
KERNEL = np.ones((9, 9), np.uint8)
ENCODINGS = {3840: ("h264", "High", "yuv420p"),
             7680: ("hevc", "Main 10", "yuv420p10le")}
PRORES = ("prores","HQ","yuv422p10le")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def rnd(value):
    return round(float(value), 7)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(4 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def luma(frame, code_range):
    """Read native planar Y, excluding row padding. Handle e.g. RGB via swscale."""
    fmt = frame.format
    if (not fmt.components[0].is_luma or (not fmt.is_planar and len(fmt.components) > 1)
            or fmt.name.startswith(("p010", "p012", "p016", "p210", "p216"))):
        frame = frame.reformat(format="yuv444p10le", dst_colorspace="ITU709")
        fmt, code_range = frame.format, int(frame.color_range) or 1
    depth = fmt.components[0].bits
    check(8 <= depth <= 16, f"Unsupported luma depth {depth}")
    dtype = np.dtype("u1" if depth == 8 else ">u2" if fmt.is_big_endian else "<u2")
    p = frame.planes[0]
    y = np.ndarray((p.height, p.width), dtype, buffer=p, strides=(p.line_size, dtype.itemsize))
    if not dtype.isnative:
        y = y.astype(np.uint16)
    black, white = (0, 2**depth-1) if code_range==2 else (16 << (depth-8), 235 << (depth-8))
    return y, black, white, depth


def exposure(y, black, white, depth, row):
    # Work in code space. A pixel at the legal rail alone is not proof of
    # source clipping. Preserve below-black and above-white counts separately.
    levels = 2**depth
    # OpenCV returns float32 bin counts. Keep each stripe below 2**24
    # pixels so even a nearly uniform 8K frame is counted exactly.
    hist = np.zeros(levels, np.float64)
    stripe = (1 << 24)//y.shape[1]
    for start in range(0, y.shape[0], stripe):
        hist += cv.calcHist([y[start:start+stripe]], [0], None, [levels], [0,levels]).ravel()
    check(int(hist.sum()) == y.size, "Luma samples outside declared bit depth")
    lo, hi = np.flatnonzero(hist)[[0,-1]]
    width = white-black
    gain = 255.0/width
    near = black + round(width*.05)
    bottom = hist[:black+1].sum()/y.size
    top = hist[white:].sum()/y.size
    toe = hist[black+1:near+1].sum()/y.size
    shoulder = hist[white-round(.05*width):white].sum()/y.size
    # Codec rounding can move a uniform maximum one code above nominal.
    # Separate small rounding errors from excursions over 2/255.
    margin = int(width*2/255)
    excursion = (hist[:black-margin].sum()+hist[white+margin+1:].sum())/y.size
    quantiles = np.searchsorted(hist.cumsum(), y.size*np.array([.5,.9,.99,.999]))
    row.update(min_y=rnd((lo-black)*gain), max_y=rnd((hi-black)*gain),
               **{key:rnd((v-black)*gain) for key,v in
                  zip(("p50_y","p90_y","p99_y","p999_y"),quantiles)},
               black_rail=rnd(bottom), below_black=rnd(hist[:black].sum()/y.size),
               white_rail=rnd(top), above_white=rnd(hist[white+1:].sum()/y.size),
               dark_detail=rnd(toe), bright_detail=rnd(shoulder), excursion=rnd(excursion))
    if (hi-black)*gain <= 3:
        row["fail"].append("black_frame")
    elif (lo-black)*gain >= 252:
        row["fail"].append("white_frame")
    else:
        if bottom > .999 or top > .995:
            row["review"].append("almost_blank")
        if excursion > .005:
            row["review"].append("range_overshoot")
    # Pool the same angular area at either resolution, 2 x 2 or 4 x 4 pixels.
    small = cv.resize(y, POOL, interpolation=cv.INTER_AREA).astype(np.float32)
    small -= black
    small *= gain
    mean, sd = cv.meanStdDev(small)
    row.update(mean_y=rnd(mean.item()), std_y=rnd(sd.item()))
    return small


def temporal(previous, current, following, row):
    # Only count a transient if neither neighbor has a comparable value
    # within +/-8 UHD pixels (16 at 8K). A translating edge normally falls inside
    # this envelope. Very fast points can still trigger a review.
    high = cv.dilate(cv.max(previous,following), KERNEL)
    low = cv.erode(cv.min(previous,following), KERNEL)
    cv.subtract(current,high,dst=high)
    cv.subtract(low,current,dst=low)
    outside = cv.max(high,low,dst=high)
    _,peak,_,location = cv.minMaxLoc(outside)
    mask = np.float32(outside > 12.)
    activity = cv.resize(mask, GRID, interpolation=cv.INTER_AREA)
    _, local, _, xy = cv.minMaxLoc(activity)
    row.update(transient_fraction=rnd(cv.mean(mask)[0]), transient_tile_fraction=rnd(local),
               transient_tile=list(xy), transient_peak_y=rnd(max(0.,peak)),
               transient_peak_cell=list(location), hard_transients=int(cv.countNonZero(
                   cv.compare(outside,40.,cv.CMP_GT))),
               exposure_residual=rnd(cv.mean(current)[0]-.5*(cv.mean(previous)[0]+cv.mean(following)[0])))


def frame_check(frame, video, rows, prior, prev, coarse, fingerprints, cuts):
    idx = len(rows)+1
    row = dict(frame=idx, pts=frame.pts, keyframe=bool(frame.key_frame), review=[], fail=[],
               shot=1+bisect_right(cuts,idx), cut=idx in cuts)
    check(not frame.is_corrupt and [frame.width,frame.height]==video["size"],
          f"Corrupt or resized picture at frame {idx}")
    check(frame.format.name == video["format"], f"Changed pixel format at frame {idx}")
    check(frame.pts is not None, f"Missing PTS at frame {idx}")
    now = frame.pts*frame.time_base
    half_tick = frame.time_base/2
    if abs(now-Fraction(idx-1,FPS)) > half_tick:
        row["fail"].append("timestamp")
    if frame.duration and abs(frame.duration*frame.time_base-Fraction(1,FPS)) > frame.time_base:
        row["fail"].append("frame_duration")
    row["seconds"] = rnd(now)
    color_range = int(frame.color_range) or video["range"] or 1
    y, lo, hi, depth = luma(frame, color_range)
    if not rows:
        video.update(measured_depth=depth, nominal_y=[lo,hi])
    check(video["nominal_y"] == [lo,hi], f"Changed code range at frame {idx}")
    # A 128-bit fingerprint of every native luma byte catches nonconsecutive
    # repeats even when the container timestamps and keyframes look correct.
    fingerprint = hashlib.sha256(np.ascontiguousarray(y)).digest()[:16]
    duplicate = fingerprints.setdefault(fingerprint,idx)
    if duplicate != idx:
        row.update(same_luma_as=duplicate)
        row["fail"].append("duplicate_luma")
    small = exposure(y,lo,hi,depth,row)
    smooth = cv.resize(small, (480,270), interpolation=cv.INTER_AREA)
    if prev is not None:
        delta = cv.absdiff(smooth,coarse)
        tiles = cv.resize(delta, GRID, interpolation=cv.INTER_AREA)
        _, peak, _, xy = cv.minMaxLoc(tiles)
        row.update(motion=rnd(cv.mean(delta)[0]), tile_motion=rnd(peak), motion_tile=list(xy),
                   large_change_fraction=rnd(cv.countNonZero(cv.compare(delta,16.,cv.CMP_GT))/delta.size),
                   mean_step_y=rnd(row["mean_y"]-rows[-1]["mean_y"]))
    # The transition is still measured on the incoming frame of every edit.
    # Never form a three-frame shimmer window across an edit.
    if prior is not None and not row["cut"] and not rows[-1]["cut"]:
        temporal(prior,prev,small,rows[-1])
    elif prior is not None and row["cut"] and rows[-1]["cut"]:
        # The inserted frame lasts exactly one frame. Compare the regular
        # pictures on either side as an extra check on the return.
        before = cv.resize(prior,(480,270),interpolation=cv.INTER_AREA)
        across = cv.absdiff(smooth,before)
        row.update(across_insert_motion=rnd(cv.mean(across)[0]),
                   across_insert_tile=rnd(cv.minMaxLoc(cv.resize(across,GRID,interpolation=cv.INTER_AREA))[1]))
    rows.append(row)
    return prev,small,smooth


def decode(path, result, expected, threads):
    rows = result["frames"]
    with av.open(str(path)) as movie:
        check(len(movie.streams.video)==1, "Expected exactly one video stream")
        v = movie.streams.video[0]
        cc = v.codec_context
        stream = result["video"] = dict(codec=cc.name,profile=str(cc.profile),
            format=cc.pix_fmt,size=[v.width,v.height],rate=str(v.average_rate),
            time_base=str(v.time_base),reported_frames=v.frames,range=int(cc.color_range),
            primaries=int(cc.color_primaries),transfer=int(cc.color_trc),matrix=int(cc.colorspace),
            audio_streams=len(movie.streams.audio),
            duration_s=rnd(v.duration*v.time_base) if v.duration is not None else None)
        w,h = result["expected_size"]
        check((v.width,v.height)==(w,h), f"Expected {w} x {h} picture")
        codec, profile, fmt = PRORES if path.suffix.lower()==".mov" else ENCODINGS[w]
        if (cc.name,str(cc.profile),cc.pix_fmt) != (codec,profile,fmt):
            result["errors"].append(f"Expected {codec} {profile} {fmt}")
        if any(stream[k]!=1 for k in ("range","primaries","transfer","matrix")):
            result["errors"].append("Expected limited-range SDR with BT.709 primaries, transfer and matrix")
        if movie.streams.audio:
            result["errors"].append("Unexpected audio stream in silent master")
        if v.average_rate != FPS:
            result["errors"].append(f"Expected {FPS} fps, got {v.average_rate}")
        if v.frames not in (0, expected):
            result["errors"].append(f"Container declares {v.frames} frames, expected {expected}")
        if v.duration is None or abs(v.duration*v.time_base-Fraction(expected,FPS)) > v.time_base/2:
            result["errors"].append("Incorrect or unknown picture duration")
        v.thread_count = threads
        v.thread_type = "AUTO"
        cc.options = {**cc.options, "err_detect": "explode"}
        prior = prev = coarse = None
        fingerprints = {}
        for packet in movie.demux(v):
            check(not packet.is_corrupt, f"Damaged video packet at PTS {packet.pts}")
            for f in packet.decode():
                prior,prev,coarse = frame_check(f,stream,rows,prior,prev,coarse,fingerprints,result["cuts"])
                if len(rows)%120 == 0:
                    print(f"  {path.name}  {len(rows)}/{expected}", flush=True)
    if len(rows)!=expected:
        result["errors"].append(f"Decoded {len(rows)} frames, expected {expected}")


def analyze(rows):
    # Every non-edit transition, including each codec join, is screened.
    for i, row in enumerate(rows):
        if not i:
            continue
        peers = rows[max(1,i-6):i] + rows[i+1:i+7]
        peers = [p for p in peers if p["shot"]==row["shot"] and not p["cut"]]
        flags = row["review"]
        d = row["motion"]
        tile = row["tile_motion"]
        if row["cut"]:
            # For a one-frame insert there are no other deltas in its shot.
            # Test the entrance against the lead-in, and exit against the tail.
            if not peers:
                peers = [p for p in rows[max(1,i-6):i] if not p["cut"]]
            typical = float(np.median([p["motion"] for p in peers])) if peers else 0.
            if d <= max(.10,1.3*typical):
                flags.append("weak_edit")
            if row.get("across_insert_motion",0.) > max(1.,6.*typical):
                flags.append("insert_return_jump")
            continue
        if d < .017 and tile < .12:
            flags.append("near_freeze")
        if peers:
            base = float(np.median([r["motion"] for r in peers]))
            typical_tile = float(np.median([r["tile_motion"] for r in peers]))
            row["motion_ratio"] = rnd(d/max(.001,base))
            if d > 1.62*base and d-base > .04:
                flags.append("motion_jump")
            if (d>max(1.,4.*base) and row["large_change_fraction"]>.01
                    or d>25 and row["large_change_fraction"]>.25):
                flags.append("suspected_edit")
            step_base = float(np.median([p["mean_step_y"] for p in peers]))
            if abs(row["mean_step_y"]-step_base)>1.25:
                flags.append("brightness_jump")
            if d < .52*base and base-d > .04:
                flags.append("stall")
            if tile > max(4., 2.1*typical_tile+.7):
                flags.append("local_jump")
        if "transient_fraction" in row:
            f = row["transient_fraction"]
            # A few isolated bright cells can be reflected sunlight. A burst
            # in a single region or a repeated high rate needs visual review.
            def baseline(key):
                values = [p[key] for p in peers if key in p]
                return float(np.median(values)) if values else 0.
            if (f > .003 or f > max(.0001,3.*baseline("transient_fraction"))
                    or row["transient_tile_fraction"] > .12
                    or row["transient_tile_fraction"] > max(.012,3.*baseline("transient_tile_fraction"))
                    or row["hard_transients"] > max(8, 4.*baseline("hard_transients"))):
                flags.append("shimmer")
            if abs(row["exposure_residual"]) > .65:
                flags.append("exposure_step")
            # Occupancy at either rail can be high for most of a shot.
            # Only abrupt changes within the shot are singled out here.
            for rail in ("white_rail","black_rail"):
                delta = row[rail]-.5*(rows[i-1][rail]+rows[i+1][rail])
                if abs(delta)>.025:
                    flags.append(rail+"_pulse")


def shot_summary(rows):
    a = {"shot":rows[0]["shot"], "start":rows[0]["frame"], "end":rows[-1]["frame"]}
    if rows[0]["cut"]:
        a["edit_motion"] = rows[0]["motion"]
    a["review_counts"] = dict(Counter(flag for r in rows for flag in r["review"]))
    for k in ("mean_y","black_rail","white_rail","motion","tile_motion","transient_fraction",
              "transient_tile_fraction","hard_transients","transient_peak_y"):
        seq = [(r[k],r["frame"]) for r in rows if k in r and
               not (r["cut"] and k in ("motion","tile_motion"))]
        if not seq:
            continue
        val,frame = max(seq)
        a[k] = dict(median=rnd(np.median([v for v,_ in seq])),max=val,max_frame=frame)
    return a


def summarize(result):
    rows = result["frames"]
    result["decoded_frames"] = len(rows)
    result["fail_frames"] = [r["frame"] for r in rows if r["fail"]]
    result["review_frames"] = [r["frame"] for r in rows if r["review"]]
    result["review_counts"] = dict(Counter(flag for r in rows for flag in r["review"]))
    result["suspected_edits"] = [r["frame"] for r in rows if "suspected_edit" in r["review"]]
    result["planned_edits"] = [{k:r[k] for k in ("frame","seconds","motion","tile_motion",
                               "across_insert_motion","across_insert_tile","review") if k in r}
                               for r in rows if r["cut"]]
    # Keep every encoded section boundary available for visual checks even
    # when it blends in perfectly with the adjacent moves.
    result["joins"] = [{k:r.get(k) for k in ("frame","motion","motion_ratio","tile_motion",
                      "large_change_fraction","mean_step_y","review")} for r in rows[BLOCK::BLOCK]]
    result["shots"] = [shot_summary([r for r in rows if r["shot"]==s])
                       for s in sorted({r["shot"] for r in rows})]
    # Persistent sparkling can become its own local baseline. Give it one
    # representative shot-level cue even when no single frame is an outlier.
    for shot in result["shots"]:
        hard = shot.get("hard_transients")
        if hard and (hard["median"]>100 or shot["transient_fraction"]["median"]>.0005):
            result["warnings"].append(
                f"Shot {shot['shot']} has persistent transient activity. Inspect motion and glints near frame {hard['max_frame']}.")
    if result["fail_frames"]:
        result["errors"].append("Frame integrity failure. See fail_frames and per-frame reasons.")
    stats = result["summary"] = {}
    for key in ("mean_y", "p50_y", "p90_y", "p99_y", "p999_y", "black_rail",
                "dark_detail", "white_rail", "bright_detail",
                "above_white", "below_black", "excursion", "motion", "motion_ratio", "tile_motion",
                "large_change_fraction","mean_step_y",
                "transient_fraction","transient_tile_fraction","transient_peak_y",
                "hard_transients","exposure_residual"):
        pairs = [(r["frame"],r[key]) for r in rows if key in r and
                 not (r["cut"] and key in ("motion","tile_motion","large_change_fraction","mean_step_y"))]
        if not pairs:
            continue
        n, x = np.array(pairs).T
        stats[key] = dict(min=float(x.min()),median=rnd(np.median(x)),max=float(x.max()),
                          min_frame=int(n[x.argmin()]),max_frame=int(n[x.argmax()]))
    status = "FAIL" if result["errors"] else "REVIEW" if result["warnings"] or result["review_frames"] else "PASS"
    result["status"] = status


def run(path, expected=FRAMES, threads=2, width=None, cuts=None):
    if width is None:
        width = 7680 if path.stem.endswith("-8K") else 3840
    if cuts is None:
        cuts = CUTS if expected==FRAMES else ()
    result = dict(file=path.name,expected_frames=expected,expected_size=list(SIZES[width]),
        fps=FPS,pyav=av.__version__,cuts=list(cuts),
        units="One-based frames. Full-display luma 0 to 255 before clamping. Area fractions 0 to 1.",
        method=dict(motion="Mean absolute change of 480 x 270 pooled luma. Large changes exceed 16/255. The delta belongs to the incoming frame.",
                    joins="Each incoming frame after a 96-frame render block, screened like all other transitions.",
                    edits="One-based incoming shot frames. Motion summaries and three-frame checks exclude edits. For one-frame inserts the extra motion field compares the pictures immediately before and after.",
                    shimmer="Fraction of 1920 x 1080 cells outside both neighbors' 9 x 9 envelopes by over 12 luma units. Hard transients exceed 40. Peak cell uses zero-based x, y.",
                    tiles="Zero-based x and y in a 32 x 18 grid.",
                    exposure="Native Y rail occupancy. Shadow and highlight detail span 5% just inside the rails. Excursion counts values over 2/255 beyond either rail.",
                    limitations="Rail counts alone cannot establish clipping. Fast glints may trigger shimmer checks. Spatial pooling can miss subpixel defects."),
        warnings=[],errors=[],frames=[])
    try:
        check(list(cuts)==sorted(set(cuts)) and all(1<k<=expected for k in cuts),
              "Cuts must be strictly increasing incoming frames between 2 and the frame count")
        check(path.suffix.lower() in (".mov",".mp4"), "Expected .mp4 or .mov input")
        check(path.is_file(), f"Missing input {path.name}")
        result["bytes"] = path.stat().st_size
        result["sha256"] = digest(path)
        decode(path,result,expected,threads)
    except Exception as e:
        result["errors"].append(f"{type(e).__name__} {str(e).replace(str(path), path.name)}")
    analyze(result["frames"])
    summarize(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("movie",type=Path,nargs="+")
    parser.add_argument("--frames",type=int,default=FRAMES,help=f"expected frames per movie (default {FRAMES})")
    parser.add_argument("--cuts",help="comma-separated incoming shot frames (one-based), or none. Release defaults apply at full length only")
    parser.add_argument("--width",type=int,choices=tuple(SIZES),
                        help="expected width (default 7680 for -8K stems, otherwise 3840)")
    parser.add_argument("--threads",type=int,default=2,choices=range(1,9))
    parser.add_argument("--out",type=Path,default=Path(__file__).resolve().parents[1]/"review")
    args = parser.parse_args()
    if args.frames is not None and args.frames<1:
        parser.error("--frames must be positive")
    cuts = None
    if args.cuts is not None:
        try:
            cuts = () if args.cuts.lower()=="none" else tuple(int(f) for f in args.cuts.split(","))
            if cuts and cuts[0]==1:
                cuts = cuts[1:]
        except ValueError:
            parser.error("Expected --cuts 97,193 or --cuts none")
    args.out.mkdir(parents=True,exist_ok=True)
    failed = False
    used = set()
    for path in args.movie:
        stem = "inspect_"+path.name.replace(".","_")
        target = args.out/(stem+".json")
        n = 2
        while target in used:
            target = args.out/(f"{stem}_{n}.json")
            n += 1
        used.add(target)
        result = run(path,args.frames,args.threads,args.width,cuts)
        failed |= result["status"]=="FAIL"
        target.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        print(result["status"],path.name,result["decoded_frames"],"frames",target,flush=True)
        for message in result["errors"]+result["warnings"]:
            print(" ",message)
        for label in ("fail_frames","review_frames"):
            if result[label]:
                print(" ",label,len(result[label]),result[label][:20])
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
