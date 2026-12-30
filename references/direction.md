# Directing the shot

The example imagines a powered shell that closes completely. A swarm of free satellites would have different orbits, gaps and thermal behavior. Pick the concept that fits the brief before tuning the final blackout.

## Timing in the example

| Screen time | Camera and action | What to inspect |
| --- | --- | --- |
| 0–6 s | Pull back through the lower corona. Follow dark filaments and the hot bridge above a sunspot. | The opening fills all four corners. Camera position and velocity meet the wide shot at 5.96 s. |
| 6–21 s | Show the distant hemisphere filling first. One craft crosses close enough to reveal its thickness. | Hold a reference point on the Sun as the foreground crosses it. Avoid a flat screen of triangles. |
| 21–33 s | Sweep a second bank of plates past the lens. Let a shrinking triangular gap form the final glint. | Expose for the sky while a substantial gap is still closing, around 28–29 s. Check any jump at 33 s. |
| 33–39 s | Hold a dark silhouette against the Milky Way. Let the planets continue moving. | Disable any programmed blackout to look for leaks. Track moving edges in the dark. |
| 39–48 s | Unlock and open twenty apertures in sequence. | Keep separate light sources readable. Leave some sky visible as the exposure settles. |

Frame numbers start at one. At 48 fps, time in seconds is `(frame - 1) / 48`. Inspect frames 1, 289, 1009, 1345, 1584, 1585, 1729, 1873, 1875, 2017 and 2304. The public example has a continuous timeline.

## Ten choices that make a difference

1. **Scale.** Follow the same sunspot as it shrinks. Start close enough that the horizon is invisible. Avoid a separate zoom on the background sky.
2. **Convection.** Break the spacing of the glowing cell centers with a second spatial scale. Route tiny bright points along cool lanes. Keep features attached to the rotating surface.
3. **Solar depth.** Give each magnetic loop two footpoints and a height. Hide its far leg behind the limb. The GPU path combines retimed solar data and invented plasma in false color.
4. **Rigid flight.** Each of 320 craft owns one triangular seat on a frequency-four icosphere. Move the whole craft along a curved approach, then match the seat's orientation and velocity. Preserve the craft's size.
5. **Mechanical detail.** Break broad faces with inset seams, cooling fins, three hinges and three locks. The detail camera rides with a reopening craft. Use it to inspect pivots and clearances.
6. **Surface response.** Use dark ceramic, rough metal and narrow copper highlights. Make the material legible in a grazing pass before increasing ambient light.
7. **Occlusion.** Sample the extended Sun through the gaps. Let the blocked fraction control glare. A flare that survives behind a solid plate reveals the effect.
8. **Exposure.** Keep the sky stable in world space. Dim the two planetary crescents at different times as their sunlight disappears. Heat stored in a planet prevents an instantaneous freeze.
9. **Optics.** Keep lens distortion mild. Concentrate chromatic separation and falloff at the edges. Light shafts require luminous or scattering matter, or an optical effect. Empty vacuum gives no visible beam from the side.
10. **Sound.** If requested, plan an original low pulse beneath the approach, a sharp strike at closure, sparse mechanical detail during the hold and a high sustained chord at release. Treat sound as score or a structure-borne perspective. Leave the silent version accessible.

## Editing and limits

- `src/trajectory.py` controls the camera, apparent banking, arrival times and opening sequence. `ship(t)` and `deploy(t)` drive the generated designs. `src/foundry.py` builds the GPU hardware. The Blender mesh builders are separate in `src/blender_scene.py`.
- For a different camera path or timing, regenerate the plan and scene in a fresh directory. For a shorter edit, retime the complete frame sequence and align sound to the new event times. Changing only `FPS`, `COUNT` or `FREQ` breaks assumptions in the loaders, shaders and checks.
- The simulated shell radius is 1.83 solar radii. The flyout, orbits and [differential rotation](https://science.nasa.gov/sun/facts/) compress time independently. The camera path represents an editorial move. A real dark shell this close would need a way to remove extraordinary amounts of heat. The scenario is science fiction.
- Judge detail on moving frames and at normal playback speed. The fastest surface textures can soften. A dim planetary crescent is easy to lose in compression. Check a bright and a dark display before lifting the whole image.
