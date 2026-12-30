#!/bin/bash
# Run in a separate working copy, after preparing the cache and compiling.
set -eu
for output in dyson-sphere.mp4 dyson-sphere-8K.mp4 dyson-sphere.mov; do
    if [ -e "$output" ] || [ -e "build/picture/$output" ]; then
        echo "Existing movie $output. Use a fresh shot directory." >&2
        exit 1
    fi
done
python -B src/check_inputs.py --ready
mkdir -p build/picture review Stills
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
# Release the CUDA and hardware encoder contexts between blocks.
touch build/main.log
for ((block=0; block<24; block++)); do
    marker=$(printf 'build/dyson-sphere/%02d.ok' "$block")
    if [ -s "$marker" ]; then continue; fi
    if ! python -Bu src/master.py "$block" >>build/main.log 2>&1; then
        if ! tail -n 8 build/main.log | grep -q 'avcodec_open2("hevc_nvenc"'; then exit 1; fi
        sleep 10
        python -Bu src/master.py "$block" >>build/main.log 2>&1
    fi
done
python -Bu src/master.py mux >>build/main.log 2>&1
for file in dyson-sphere.mp4 dyson-sphere-8K.mp4 dyson-sphere.mov; do
    mv "$file" "build/picture/$file"
done
(
    (cd build/picture && sha256sum dyson-sphere.mp4 dyson-sphere-8K.mp4 dyson-sphere.mov)
    sha256sum Stills/dyson-sphere-*.png
) >build/manifest.tmp
mv build/manifest.tmp review/render.sha256
# CPU verification runs concurrently with sound multiplexing.
python -Bu src/inspect_movie.py build/picture/dyson-sphere.mp4 build/picture/dyson-sphere.mov --threads 5 >build/qc.log 2>&1 &
uhd=$!
python -Bu src/inspect_movie.py build/picture/dyson-sphere-8K.mp4 --threads 7 >build/large.log 2>&1 &
big=$!
if [ -f dyson-sphere.wav ]; then
    python -Bu src/soundtrack.py >build/audio.log 2>&1
else
    echo "Silent masters are in build/picture."
fi
python -Bu src/fidelity.py --with-mov --threads 4 --pictures build/picture >build/fidelity.log 2>&1
wait "$uhd"
wait "$big"
printf '%s\n' 'Decoded all three versions, see review/ for any alerts.'
