# Rendering the film on an NVIDIA GPU

This path uses a separate renderer. The Blender scene and the storyboard work without these downloads. Start with a fresh shot from [the setup instructions](../README.md#try-it-without-codex). Run every command from the shot root, where `src/`, `assets/` and `build/` are siblings. Leave Python assertions enabled. Unset `PYTHONOPTIMIZE` and omit `-O`.

## Check the machine first

The example targets a DGX Spark with GB10, Linux ARM64, CUDA 13.0, a compatible NVIDIA driver with `libnvoptix`, OptiX 9 headers, Bash, Git and Python 3.12. The build uses `sm_121` for CUDA and `sm_100` for OptiX IR. Other GPUs may require changes to `src/compile.sh` and a different encoder.

- Check `nvidia-smi`, `nvcc --version` and `df -h .`. Budget at least 50 GB of working space for caches, intermediate segments and masters. Allow more for duplicates with sound. Loading the EXR requires several GB of RAM.
- OpenCV needs OpenEXR support. PyAV must decode ProRes. Full output also needs 8K 10-bit HEVC via NVENC in PyAV. The FFmpeg executable from imageio-ffmpeg needs libx264, prores_ks and, for sound, AAC.
- Use a dedicated working directory. Only load binaries you build from trusted source. The renderer uses GPU 0 and checks its reported temperature and thermal flags through `nvidia-smi`. It pauses at 84 °C or on a thermal slowdown and waits for a reading below 74 °C with clear flags. This is an extra check between frames. Keep normal system protections active.

## Prepare the inputs

Place the two original data files in the shot's `assets/` directory with the exact filenames below. The GPU path registers features to a particular movie and star projection. The check script compares their SHA-256 hashes and the bundled frame exclusion list. A different edition needs a new registration.

1. [SDO_2014-06-10_171_Two4One_ProRes_4k.mov](https://assets.science.nasa.gov/content/dam/science/cds/svs/a010000/a011500/a011564/SDO_2014-06-10_171_Two4One_ProRes_4k.mov) from [the June 2014 solar observations](https://svs.gsfc.nasa.gov/11564/), about 3.1 GB. Credit NASA/Goddard/SDO. Courtesy of NASA/SDO and the AIA, EVE, and HMI science teams.
2. [starmap_2020_32k_gal.exr](https://assets.science.nasa.gov/content/dam/science/cds/svs/a000000/a004800/a004851/starmap_2020_32k_gal.exr) from [Deep Star Maps 2020](https://svs.gsfc.nasa.gov/4851/), about 1.3 GB. Credit Ernie Wright (USRA), NASA’s Goddard Space Flight Center, Scientific Visualization Studio. Catalogues include Hipparcos-2, Tycho-2 and Gaia DR2 (ESA/Gaia).

Retain these credits when sharing renders and review the [NASA media guidelines](https://www.nasa.gov/nasa-brand-center/images-and-media/). The solar color, camera move and time scales are artistic choices.

Build the AgX color lookup table once on a system with the Python 3.11 Blender packages, using the activated environment from the quick start.

```sh
python -m pip install -r blender.txt &&
python -B src/color.py
```

If Blender wheels are unavailable on the render machine, generate this file in a separate shot on a supported computer. Copy just `assets/AgX.bin` into the same location on the render machine. The table contains 97³ four-channel half-float samples.

## Compile and preview

Set `OPTIX_INCLUDE` to the directory containing `optix.h` or obtain the [NVIDIA OptiX 9 headers](https://github.com/NVIDIA/optix-dev/tree/fff65c2a7c592f1ea5f1661ad7d2381cf965f9bd) under NVIDIA’s terms with this command.

```sh
git clone --branch v9.0.0 --depth 1 https://github.com/NVIDIA/optix-dev.git tmp/optix
```

Use a fresh shell on the render machine, inside the shot directory.

```sh
python3.12 -m venv .gpu &&
. .gpu/bin/activate &&
python -m pip install -r gpu.txt &&
python -B src/check_inputs.py &&
bash src/compile.sh &&
python -B src/map.py &&
python -B src/check_inputs.py --ready
```

Keep that environment active for the remaining commands. The star cache in `build/milky.bin` is 1 GiB. Test frames before committing to the full shot.

```sh
W=1248 N=8 python -B src/field.py 0 5.96 22 28 36 39 44 &&
python -B src/preview.py 960 6
```

Inspect `tmp/star-*.jpg` and `build/Preview.mp4` against the [shot guide](direction.md). The preview covers all 2,304 frames. Its two arguments are width in pixels (a multiple of 32) and samples per pixel. Keep existing tests by moving them out of the way before repeating. To test the seal independently, run `python -B src/blackout.py`. It restores solar emission for the 288 frames of totality and reports bright pixels in `review/blackout.json`. Inspect any leaks before proceeding.

## Master and verify

Run `bash src/render.sh` only after approving the preview. It renders 24 blocks of 96 frames. The renderer can reuse completed blocks in the same unchanged shot after an interruption. Use a fresh shot if inputs or code change. The script refuses existing master files.

| Silent master in `build/picture/` | Format |
| --- | --- |
| `dyson-sphere.mp4` | 3840 × 2160 H.264 |
| `dyson-sphere-8K.mp4` | 7680 × 4320 HEVC Main 10 |
| `dyson-sphere.mov` | 3840 × 2160 ProRes 422 HQ |

For optional sound, provide your own 48-second stereo mix at 48 kHz as `dyson-sphere.wav` in the shot root. The render script detects it automatically. You can also add it afterward with `python -B src/soundtrack.py`. This creates copies with sound at the shot root and preserves the silent masters.

Review `build/main.log`, `build/temperature.csv`, the checks in `review/` and the frames in `Stills/`. Play the encoded movie and inspect the locks, final glint, dark hold and first reopening. Verify the mix separately if supplied.
