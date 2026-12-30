"""Cache the central half of the galactic chart for fast linear sampling."""
if not __debug__:
    raise RuntimeError("Run without -O and unset PYTHONOPTIMIZE to enable required checks.")

from pathlib import Path
import os
os.environ['OPENCV_IO_ENABLE_OPENEXR']='1'
import cv2 as cv,numpy as np
cv.setNumThreads(6)
p=cv.imread('assets/starmap_2020_32k_gal.exr',cv.IMREAD_UNCHANGED)
assert p.shape[:2]==(16384,32768)
with open('build/milky.bin','wb') as f:
    for k in range(4096,4096+8192,256):
        a=p[k:k+256,8192:-8192,:3][:,:,::-1]
        b=np.empty((256,16384,4),'f2')
        b[:,:,:3]=a;b[:,:,3]=1
        b.tofile(f)
