from ase.io import read, write
import glob
import os

os.makedirs("figures", exist_ok=True)

for f in sorted(glob.glob("results/*.traj")):
    atoms = read(f)
    name = os.path.splitext(os.path.basename(f))[0]

    write(f"figures/{name}_top.png", atoms,
          rotation="0x,0y,0z", radii=0.9)

    write(f"figures/{name}_side.png", atoms,
          rotation="-85x", radii=0.9)

    print("Created:", name)
