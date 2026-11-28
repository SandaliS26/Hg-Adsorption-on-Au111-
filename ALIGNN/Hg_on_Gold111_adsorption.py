"""
ASE + ALIGNN-FF: Adsorption of Hg atom on Au(111) slab.

Requires: ase, alignn, torch
"""
import warnings
import numpy as np
from ase import Atoms
from ase.build import fcc111, add_adsorbate
from ase.optimize import BFGS
from ase.constraints import FixAtoms
from ase.io import write

from alignn.ff.ff import AlignnAtomwiseCalculator, default_path

warnings.filterwarnings("ignore")


# ----------------------------------------------------------------------
# Calculator
# ----------------------------------------------------------------------
def get_alignn_calculator(device: str = "cpu") -> AlignnAtomwiseCalculator:
    """Initialize the pre-trained ALIGNN-FF calculator."""
    model_path = default_path()
    calc = AlignnAtomwiseCalculator(path=model_path, device=device)
    return calc


# ----------------------------------------------------------------------
# Slab construction
# ----------------------------------------------------------------------
def build_au111_slab(a: float = 4.08,
                     size=(4, 4, 4),
                     vacuum: float = 12.0) -> Atoms:
    """Construct an Au(111) slab and fix the bottom layer."""
    slab = fcc111('Au', size=size, a=a, vacuum=vacuum)

    z_coords = slab.get_positions()[:, 2]
    z_sorted = np.sort(z_coords)
    layer_thickness = (z_sorted[-1] - z_sorted[0]) / 3.0
    fix_mask = z_coords < (z_sorted[0] + 0.1)
    slab.set_constraint(FixAtoms(mask=fix_mask))
    return slab


# ----------------------------------------------------------------------
# High-symmetry sites from surface geometry
# ----------------------------------------------------------------------
def _cross2d(u, v):
    """Scalar 2D cross product: u_x * v_y - u_y * v_x."""
    return u[0] * v[1] - u[1] * v[0]

def get_high_symmetry_sites(slab: Atoms):
    """Return periodic ontop, bridge, FCC and HCP sites."""

    positions = slab.get_positions()
    z = positions[:, 2]

    levels = np.sort(np.unique(np.round(z, 3)))
    top = positions[np.isclose(z, levels[-1], atol=0.01, rtol=0)]
    second = positions[np.isclose(z, levels[-2], atol=0.01, rtol=0)]
    third = positions[np.isclose(z, levels[-3], atol=0.01, rtol=0)]

    ref = top[0, :2]

    # Primitive vectors of the Au(111) surface lattice
    a1 = np.array([2.885, 0.0])
    a2 = np.array([1.4425, 2.498])

    ontop = ref
    bridge = ref + 0.5 * a1

    # Hollow above a third-layer Au atom = FCC
    fcc = ref + (a1 + a2) / 3.0

    # Hollow above a second-layer Au atom = HCP
    hcp = ref + 2.0 * (a1 + a2) / 3.0

    return {
        "ontop": tuple(ontop),
        "bridge": tuple(bridge),
        "fcc": tuple(fcc),
        "hcp": tuple(hcp),
    }
   
 


# ----------------------------------------------------------------------
# Adsorption energy
# ----------------------------------------------------------------------
def adsorption_energy(slab: Atoms,
                      site: tuple,
                      height: float = 2.5,
                      calc=None):
    """Compute E_ads = E(slab+Hg) - E(slab) - E(Hg) at a given (x, y) site."""
    # 1. Clean slab reference
    clean = slab.copy()
    clean.calc = calc
    BFGS(clean, logfile=None).run(fmax=0.005, steps=500); e_clean = clean.get_potential_energy()

    # 2. Isolated Hg reference (periodic box, large vacuum)
    hg_atom = Atoms('Hg', positions=[(0.0, 0.0, 0.0)],
                    cell=(10.0, 10.0, 10.0), pbc=True)
    hg_atom.calc = calc
    e_hg = hg_atom.get_potential_energy()

    # 3. Slab + adsorbate, relax (constraints inherited from slab.copy())
    ads = slab.copy()
    add_adsorbate(ads, 'Hg', height=height, position=site)
    ads.calc = calc

    opt = BFGS(ads, logfile=None)
    try:
        opt.run(fmax=0.005, steps=500)
    except Exception as exc:
        print(f"  Optimization warning for site {site}: {exc}")

    e_total = ads.get_potential_energy()
    e_ads = e_total - (e_clean + e_hg)
    return e_ads, ads


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
if __name__ == "__main__":
    DEVICE = "cpu"   # switch to "cuda" if a GPU is available in WSL2

    slab = build_au111_slab()
    print(f"Slab: {len(slab)} atoms, constraints: {len(slab.constraints)}")

    calc = get_alignn_calculator(device=DEVICE)

    site_positions = get_high_symmetry_sites(slab)
    print("High-symmetry sites (Cartesian x, y in A):")
    for name, xy in site_positions.items():
        print(f"  {name:6s}: ({xy[0]:7.3f}, {xy[1]:7.3f})")

    results = {}
    final_geometries = {}
    for name, xy in site_positions.items():
        e_ads, ads_final = adsorption_energy(slab, site=xy, height=2.5, calc=calc)
        results[name] = e_ads
        final_geometries[name] = ads_final
        write(f"HgAu_alignn_{name}.traj", ads_final)

        hg_xy = ads_final.positions[-1][:2]
        hg_z = ads_final.positions[-1][2]
        print(f"Site {name:6s}: E_ads = {e_ads:+.3f} eV | "
              f"Hg final (x, y, z) = ({hg_xy[0]:6.2f}, {hg_xy[1]:6.2f}, {hg_z:6.2f})")

    best = min(results, key=results.get)
    print(f"\nMost stable site: {best} ({results[best]:+.3f} eV)")
