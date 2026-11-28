import os
import numpy as np

from ase import Atoms
from ase.build import fcc111, add_adsorbate
from ase.constraints import FixAtoms
from ase.optimize import BFGS
from ase.io import read, write
from mace.calculators import mace_mp

calc = mace_mp(model="medium", device="cpu", default_dtype="float64")

OUT = "MACE/convergence_results"
os.makedirs(OUT, exist_ok=True)

# Reuse the existing isolated Hg reference
hg_ref = read("MACE/results/Hg_atom.traj")
e_hg = hg_ref.get_potential_energy()

tests = [
    ("thickness_3layers", (4, 4, 3)),
    ("lateral_3x3", (3, 3, 4)),
]

results = []

for label, size in tests:
    print(f"\n===== {label}: slab size {size} =====")

    slab = fcc111("Au", size=size, vacuum=12.0)

    # Fix only the bottom Au layer
    zmin = min(atom.position[2] for atom in slab)
    fixed = [atom.position[2] < zmin + 0.1 for atom in slab]
    slab.set_constraint(FixAtoms(mask=fixed))

    # Relax clean slab
    slab.calc = calc
    opt = BFGS(slab, logfile=None)
    opt.run(fmax=0.005)
    e_clean = slab.get_potential_energy()
    write(f"{OUT}/{label}_clean.traj", slab)

    # Relax Hg at FCC site
    ads = slab.copy()
    add_adsorbate(ads, "Hg", height=2.5, position="fcc")
    ads.calc = calc
    opt = BFGS(ads, logfile=None)
    opt.run(fmax=0.005)
    e_ads_system = ads.get_potential_energy()
    write(f"{OUT}/{label}_Hg_fcc.traj", ads)

    e_adsorption = e_ads_system - e_clean - e_hg

    results.append((label, size, e_clean, e_ads_system, e_adsorption))

    print(f"Clean slab energy:     {e_clean:.8f} eV")
    print(f"Adsorbed system energy:{e_ads_system:.8f} eV")
    print(f"Adsorption energy:     {e_adsorption:.8f} eV")

# Save results
with open(f"{OUT}/convergence_results.txt", "w") as f:
    f.write("MACE FCC ADSORPTION CONVERGENCE TESTS\n")
    f.write("Vacuum = 12 Angstrom; fmax = 0.005 eV/Angstrom\n\n")
    f.write(f"Isolated Hg reference energy = {e_hg:.8f} eV\n\n")

    for label, size, ec, ea, eads in results:
        f.write(f"{label}, size={size}\n")
        f.write(f"Clean slab energy = {ec:.8f} eV\n")
        f.write(f"Adsorbed energy = {ea:.8f} eV\n")
        f.write(f"Adsorption energy = {eads:.8f} eV\n\n")

print("\n===== CONVERGENCE COMPARISON =====")
reference = -0.72881991

for label, size, ec, ea, eads in results:
    difference = abs(eads - reference) * 1000
    print(f"{label}: Eads = {eads:.6f} eV | "
          f"Difference from 4x4x4 = {difference:.3f} meV")

print("\nResults saved in:", OUT)
