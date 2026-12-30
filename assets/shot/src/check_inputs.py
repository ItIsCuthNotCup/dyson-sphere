"""Validate local assets for the GPU path. No network or GPU calls."""
import argparse
import hashlib
from pathlib import Path
import sys

SOURCES = {
    "SDO_2014-06-10_171_Two4One_ProRes_4k.mov":
        "26f1bf434db8b19b1d32666ec4d9cb46286e15fc939ef35737afa2d13d3e2af2",
    "starmap_2020_32k_gal.exr":
        "d5cf199f97990f7b76fc93074081ae78138aca3974f9d3cac33d858d9c15418a",
    "suspect-frames.json":
        "dc2a5fb807e3ffa30500f6809d6d3a4b3dfe8df96334a28b5c5f72db8c8f7992",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ready", action="store_true", help="also check compiled kernels and map cache")
    args = parser.parse_args()
    errors = []
    for name, digest in SOURCES.items():
        path = Path("assets", name)
        if not path.is_file():
            errors.append(f"Missing {path}")
            continue
        with path.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != digest:
                errors.append(f"Different source bytes in {path}. Check the edition and registration.")
    required = {"assets/AgX.bin": 97**3 * 8}
    if args.ready:
        required.update({"build/milky.bin": 16384 * 8192 * 8, "build/rays.optixir": None,
                         "build/sky.so": None})
    for name, size in required.items():
        p = Path(name)
        if not p.is_file() or p.stat().st_size == 0:
            errors.append(f"Missing or empty {p}")
        elif size and p.stat().st_size != size:
            errors.append(f"Wrong byte count for {p}, expected {size}")
    if errors:
        print("\n".join(errors), file=sys.stderr)
        print("See the GPU guide. The planner and Blender scene run without these inputs.", file=sys.stderr)
        return 1
    print("Local inputs verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
