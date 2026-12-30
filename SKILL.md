---
name: dyson-sphere
description: Plan, animate, render or review a cinematic Dyson sphere assembling around a star. Use for solar close-ups, geodesic collector fleets, mechanical shutters, eclipse lighting and star-field reveals in Blender or CUDA/OptiX.
---

# Dyson sphere

Match the requested deliverable. A storyboard, an editable scene and a rendered movie are different outputs. For an existing project, preserve its format, timing and user edits. For a new project the included example takes 48 seconds at 48 fps. It follows a single continuous camera move.

## Stage a new shot

Resolve `SKILL` to the directory containing this file. Choose a fresh destination outside the installation, under an existing parent. The helper copies a fixed list of source files and notices. It refuses an existing destination. Run subsequent commands inside the shot directory. Reuse a prepared Python 3.11 environment if available. Omit the environment setup and install steps when its dependencies are already present. For offline use, provision packages ahead of time.

```sh
python3 "${SKILL:?Set SKILL to the skill folder}/scripts/new_shot.py" ./stellar-shot &&
cd stellar-shot &&
python3.11 -m venv .venv &&
. .venv/bin/activate &&
python -m pip install -r requirements.txt &&
python -B src/plan.py
```

Inspect `plan.png` before committing to a costly render. The nine views use the camera and craft transforms with simplified geometry. Change `BEATS` in the shot's `src/plan.py` to sample other moments. Use `--output another.png` to keep earlier plans.

- **Editable Blender scene.** Run `python -m pip install -r blender.txt` in the Python 3.11 environment if needed. Run `python -B src/blender_scene.py` in a separate process. It resets the in-memory Blender scene. Open `Dyson sphere.blend` in Blender 4.5. Check the Shell and Shutters workspaces. Use `python -B src/blender_scene.py --verify` to validate the untouched example. Save edits as a new version. This path needs no external media or NVIDIA hardware.
- **Rendered animation.** Use the user's preferred engine. For Blender, test individual frames with the chosen lighting and camera, render an image sequence and encode at the project's frame rate. For the supplied native 8K path, read [the GPU guide](references/gpu.md) first. Check disk, GPU, input data, codecs and preview quality before launching a full render. Use local resources unless the user has authorized another host.
- **Direction or review.** Use [the shot guide](references/direction.md) for camera, materials, timing, sound and physics. The same visual tests work in other engines.

## Preserve the illusion of scale

Track a single sunspot as the view pulls back. Keep the star rotating under the plasma. Let the nearest spacecraft cross the solar limb, brake into a seat and remain part of the final shell. Separate moving components with occlusion, grazing highlights and short shadows. Position the camera where a deep structure can be seen edge-on.

Let the sky emerge as visible solar area decreases. Finish most of the exposure change before the last glint disappears. Keep silhouettes moving in totality. Turn the locks before each aperture opens. Tie any rays to the revealed openings and a stated scattering or camera effect.

## Check the result

After changing trajectories, run `python -B src/clearance.py 0 31` and inspect any reported close pairs in motion. Test the closure from the actual shot camera with the star still emitting. Inspect several adjacent frames at fast crossings, totality and first light. Verify duration, frame count, playback and any audio cues from the encoded output. Report what ran, the artistic assumptions and any untested steps. Keep private inputs and new renders in the working project.
