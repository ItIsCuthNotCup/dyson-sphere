"""Stage the bundled Dyson sphere source in a new, user-owned working directory."""
import argparse
from pathlib import Path
from shutil import copyfile

ROOT = Path(__file__).resolve().parents[1]
SHOT = ROOT / "assets" / "shot"
SOURCES = """
blender_scene.py plan.py foundry.py trajectory.py clearance.py
blackout.py check_inputs.py color.py compile.sh field.py master.py map.py
preview.py render.sh response.py soundtrack.py thermal.py inspect_movie.py fidelity.py
common.cuh cosmos.cuh finish.cuh glare.cuh light.cuh radiance.cuh rays.cu
sky.cu solar.cuh surface.cuh
""".split()


def stage(dest):
    dest = dest.expanduser().absolute()
    if ROOT in dest.resolve().parents:
        raise ValueError("Choose a shot directory outside the installed skill.")
    items = {SHOT / "src" / name: Path("src", name) for name in SOURCES}
    for name in ("requirements.txt", "blender.txt", "gpu.txt", "assets/suspect-frames.json"):
        items[SHOT / name] = Path(name)
    items[ROOT / "LICENSE"] = Path("LICENSE")
    items[ROOT / "references" / "millZach-LICENSE"] = Path("millZach-LICENSE")
    for src in items:
        if src.is_symlink() or not src.is_file() or src.resolve() != src:
            raise ValueError(f"Expected a regular source file at {src}")
    dest.mkdir(exist_ok=False)
    for directory in ("src", "assets", "tmp", "build", "review", "Stills"):
        (dest / directory).mkdir()
    for src, local in items.items():
        copyfile(src, dest / local)
    print(f"Prepared {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="new directory in an existing parent")
    args = parser.parse_args()
    try:
        stage(args.destination)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
