from ase.build import fcc111, add_adsorbate
from ase.constraints import FixAtoms
from ase.optimize import BFGS
from ase import Atoms
from mace.calculators import mace_mp

calc = mace_mp(model="medium", device="cpu",
               default_dtype="float64")

def relax(atoms):
    atoms.calc = calc
    opt = BFGS(atoms, logfile=None)
    opt.run(fmax=0.005)
    return atoms.get_potential_energy(), opt.nsteps

# Isolated Hg reference
hg = Atoms("Hg", cell=[15, 15, 15], pbc=True)
hg.center()
hg.calc = calc
E_Hg = hg.get_potential_energy()

results = {}

for vacuum in [12.0, 15.0]:
    slab = fcc111("Au", size=(4, 4, 4),
                  a=4.08, vacuum=vacuum)

    zmin = min(slab.positions[:, 2])
    mask = [atom.position[2] < zmin + 0.1
            for atom in slab]
    slab.set_constraint(FixAtoms(mask=mask))

    E_slab, steps_slab = relax(slab)

    ads = slab.copy()
    add_adsorbate(ads, "Hg", height=2.5,
                  position="fcc")

    E_total, steps_ads = relax(ads)

    E_ads = E_total - E_slab - E_Hg

    results[vacuum] = E_ads

    print(f"\nVacuum: {vacuum:.1f} A")
    print(f"Clean slab energy: {E_slab:.8f} eV")
    print(f"Adsorbed energy:   {E_total:.8f} eV")
    print(f"Hg reference:      {E_Hg:.8f} eV")
    print(f"Adsorption energy: {E_ads:.8f} eV")
    print(f"Slab steps: {steps_slab}")
    print(f"Adsorption steps: {steps_ads}")

delta = abs(results[15.0] - results[12.0])

print("\n========== VACUUM CONVERGENCE ==========")
print(f"Energy difference: {delta:.8f} eV")
print(f"Energy difference: {delta*1000:.3f} meV")
print("========================================")
