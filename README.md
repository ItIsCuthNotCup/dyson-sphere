# Dyson sphere

Start above a boiling solar surface. Pull back as 320 spacecraft take their places around the star. The last gap closes, the Milky Way emerges, and twenty banks of shutters turn to let the light back out.

Dyson sphere is an open-source Codex skill with a working 48-second shot. You can also run the scripts directly.

![Dark triangular spacecraft crossing a turbulent, glowing Sun during assembly](assets/eclipse.jpg)

*22 seconds into the example, rendered with the optional GPU pipeline. Solar imagery courtesy of [NASA/Goddard/SDO and the AIA, EVE and HMI science teams](https://svs.gsfc.nasa.gov/11564/). Sky from [Deep Star Maps 2020 by Ernie Wright (USRA), NASA Goddard Scientific Visualization Studio](https://svs.gsfc.nasa.gov/4851/).*

## Install in Codex

[Download the ZIP](https://github.com/ItIsCuthNotCup/dyson-sphere/archive/refs/heads/main.zip), extract it, rename the folder containing `SKILL.md` to `dyson-sphere` and place it in `~/.codex/skills/` or your custom `$CODEX_HOME/skills/`. With Git you can install in one step instead.

```sh
git clone https://github.com/ItIsCuthNotCup/dyson-sphere.git "${CODEX_HOME:-$HOME/.codex}/skills/dyson-sphere"
```

Start a new Codex session and try this prompt.

> Use $dyson-sphere to plan a solar eclipse from the viewpoint of an arriving collector. Show me the nine-frame board, then build an editable Blender scene. Wait for me to choose a camera before rendering the movie.

## Choose your output

| Output | What you get | Requirements |
| --- | --- | --- |
| Storyboard | Nine frames from the actual flight paths with simplified silhouettes and lighting | Python 3.11, NumPy, SciPy and Pillow |
| Blender scene | A self-contained Cycles study with 320 craft, 960 locks, 960 shutters, animated solar material and two cameras | Python 3.11 with Blender's `bpy` package, Blender 4.5 to edit |
| [GPU film](references/gpu.md) | The look in the image above, with solar observations, ray-traced hardware, optical effects and up to 8K output | Compatible NVIDIA hardware, Linux, CUDA, OptiX and separate source data |

The first two paths run on CPU and need no external media. The Blender scene shares the flight choreography with the GPU film and uses its own geometry, materials and lighting. The [shot guide](references/direction.md) explains the timing, physics and design decisions.

## Try it without Codex

From the repository root, use a fresh directory for each experiment. These examples use a POSIX shell. Package installation needs network access unless you have prepared the dependencies locally.

```sh
python3 scripts/new_shot.py ../first-star &&
cd ../first-star &&
python3.11 -m venv .venv &&
. .venv/bin/activate &&
python -m pip install -r requirements.txt &&
python -B src/plan.py
```

Open `plan.png`. After the board succeeds, run the following in the same active environment inside `first-star` to build and reopen the example for verification.

```sh
python -m pip install -r blender.txt &&
python -B src/blender_scene.py &&
python -B src/blender_scene.py --verify
```

Open `Dyson sphere.blend` and switch between **Shell** for the wide view and **Shutters** for the mechanical detail. Try frames 791, 1501, 1729 and 1945. Edit a copy to keep the original example intact.

## License and credits

The skill, code and documentation use the [MIT license](LICENSE). The color transform in `response.py` adapts work from Zach Miller's [agent-demos](https://github.com/millZach/agent-demos/tree/bde38da0702024ce5754df6b952f93ef31b79ea7) via [planetary-freefall](https://github.com/ItIsCuthNotCup/planetary-freefall). Retain the [original notice](references/millZach-LICENSE).

The sample is an artistic visualization. Scientific imagery, third-party software and any media you supply remain subject to their respective terms. See the [data credits and setup](references/gpu.md) and [NASA media guidelines](https://www.nasa.gov/nasa-brand-center/images-and-media/). No endorsement is implied. The download includes no soundtrack, source movies or precompiled kernels.
