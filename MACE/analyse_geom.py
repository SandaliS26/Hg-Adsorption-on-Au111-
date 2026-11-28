from ase.io import read, write
import glob
for f in sorted(glob.glob('results/HgAu_*.traj')):
    a = read(f)
    sym = a.get_chemical_symbols()
    hg = sym.index('Hg')
    au = [i for i, s in enumerate(sym) if s == 'Au']
    ztop = max(a.positions[au, 2])
    d = a.get_distances(hg, au, mic=True)
    print(f"{f}: height = {a.positions[hg,2]-ztop:.3f} A, "
          f"nearest Hg-Au = {d.min():.3f} A, "
          f"Au neighbours within 3.3 A = {int((d < 3.3).sum())}")
    write(f[:-5] + '_top.png', a, rotation='0x,0y,0z', radii=0.9)
