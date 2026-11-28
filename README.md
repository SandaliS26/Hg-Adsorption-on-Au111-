# Mercury (Hg) Adsorption on Au(111) Using Machine-Learning Interatomic Potentials

## 1. Project Overview

This project investigates the adsorption behaviour of a mercury (Hg) atom on the Au(111) gold surface using machine-learning interatomic potentials (MLIPs).

The study compares predicted adsorption energies, optimized adsorption geometries, adsorption heights, and structural relaxation of the Au surface using four computational approaches:

- ALIGNN-FF
- NequIP
- MACE-MP
- MACE-MP with D4 dispersion correction (MACE-D4)

The calculations are performed using the Atomic Simulation Environment (ASE).

## 2. Research Objectives

The main objectives are:

- Investigate Hg adsorption at different sites on Au(111).
- Calculate and compare adsorption energies using different MLIPs.
- Examine optimized Hg adsorption heights and local geometries.
- Analyse structural displacements of the Au layers following adsorption.
- Investigate the sensitivity of adsorption energy to computational cell dimensions.

## 3. Adsorption Configurations

Four initial adsorption configurations are investigated:

- **Ontop:** Hg positioned above a surface Au atom.
- **Bridge:** Hg positioned between two surface Au atoms.
- **FCC hollow:** Hg positioned above a threefold FCC hollow site.
- **HCP hollow:** Hg positioned above a threefold HCP hollow site.

The final relaxed geometries are analysed because an initially selected adsorption configuration may change during optimization.

## 4. Computational Approaches

| Model | Description |
|---|---|
| ALIGNN-FF | Atomistic Line Graph Neural Network force field |
| NequIP | E(3)-equivariant neural network interatomic potential |
| MACE-MP | MACE Materials Project potential |
| MACE-MP + D4 | MACE-MP with D4 dispersion correction |

Calculations use ASE for structure construction, geometry optimization and analysis.

The Au(111) surface models are based on a 4 × 4 lateral slab containing four Au layers. The optimization constraints and convergence settings are model-dependent and are documented in the corresponding calculation scripts.

## 5. Adsorption Energy Results

Adsorption energy is calculated as:

\[
E_{\mathrm{ads}} =
E_{\mathrm{Hg/Au(111)}} -
E_{\mathrm{Au(111)}} -
E_{\mathrm{Hg}}
\]

Negative adsorption energies indicate energetically favourable adsorption relative to the separately calculated clean slab and isolated Hg references.

### Calculated adsorption energies

Values are in eV.

| Model | Ontop | Bridge | FCC | HCP |
|---|---:|---:|---:|---:|
| ALIGNN-FF | -0.59350 | -0.57245 | -0.59096 | -0.57306 |
| NequIP | -0.26502 | -0.31751 | -0.34595 | -0.33804 |
| MACE-MP | -0.56776 | -0.70843 | -0.72882 | -0.72491 |
| MACE-MP + D4 | -0.99370 | -1.17329 | -1.17381 | -1.16837 |

These values should be compared within each model. Absolute total energies and adsorption energies obtained using different potentials should not be interpreted as directly interchangeable because the models have different energy references and descriptions.

The initial MACE-D4 bridge configuration relaxes towards a hollow-like geometry. Its final geometry should therefore be considered when interpreting the bridge-labelled result.

## 6. Optimized Adsorption Heights

The calculated Hg heights above the surface are:

| Model | Ontop (Å) | Bridge (Å) | FCC (Å) | HCP (Å) |
|---|---:|---:|---:|---:|
| ALIGNN-FF | 2.3652 | 2.3731 | 2.3657 | 2.3725 |
| NequIP | 2.8739 | 2.5437 | 2.4337 | 2.4504 |
| MACE-MP | 2.6152 | 2.4858 | 2.4519 | 2.4564 |
| MACE-MP + D4 | 2.6560 | 2.3665 | 2.3658 | 2.3748 |

## 7. Au-Layer Displacement Analysis

The structural response of the Au slab following Hg adsorption is investigated by comparing the relaxed Au positions with the corresponding clean-slab reference structures.

The analysis includes:

- Layer-resolved RMS displacement.
- Mean and maximum atomic displacement.
- Overall Au RMS displacement.
- Vertical displacement components.

Minimum-image displacement vectors are used for periodic structures.

The layer-resolved results are presented for the different adsorption configurations and MLIPs.

**Constraint consideration:** ALIGNN-FF, MACE-MP and MACE-MP + D4 calculations fix the bottom Au layer, whereas the NequIP calculation fixes the bottom two Au layers. This difference must be considered when comparing displacement magnitudes.

### Comparative Visualizations

Comparison figures are available in `cross-model-comparison/images/` and include:

- Adsorption energy comparison.
- Relative adsorption energy comparison.
- Hg adsorption-height comparison.
- Layer-resolved RMS displacement for FCC and HCP sites.
- Layer-resolved RMS displacement for ontop and bridge sites.
- Maximum Au-layer displacement.
- Overall Au RMS displacement.
- Vertical Au-layer displacement.

## 8. Convergence Analysis

### 8.1 Vacuum-thickness test

A vacuum-thickness test was performed using MACE-MP for FCC Hg adsorption on a 4 × 4 × 4 Au(111) slab.

The tested vacuum thicknesses were 12 Å and 15 Å.

| Vacuum thickness | Adsorption energy (eV) |
|---|---:|
| 12 Å | -0.72881991 |
| 15 Å | -0.72881991 |

The calculated adsorption-energy difference was 0.000 meV at the reported numerical precision.

This result indicates negligible sensitivity to the tested vacuum change for this particular MACE-MP configuration. It does not establish convergence with respect to slab thickness or lateral surface-cell size.

Further convergence tests are to be documented when completed.

## 9. Atomic Structure Visualization

Optimized structures and clean Au(111) slabs are provided as CIF files in:

`cross-model-comparison/VESTA/`

These files can be opened using visualization software such as VESTA.

## 10. Repository Structure

- `ALIGNN/` – ALIGNN-FF calculation scripts, optimized structures and results.
- `NEQUIP/` – NequIP calculation scripts, logs and saved structures.
- `MACE/` – MACE-MP calculation scripts, results and vacuum convergence script.
- `MACE-D4/` – MACE-D4 calculation scripts and results.
- `convergence/` – Vacuum convergence data.
- `cross-model-comparison/` – Comparative analysis scripts and datasets.
- `cross-model-comparison/images/` – Generated comparison figures in PNG and PDF formats.
- `cross-model-comparison/VESTA/` – CIF files for optimized structures and clean slabs.

## 11. Software and Tools

- Python
- Atomic Simulation Environment (ASE)
- ALIGNN-FF
- NequIP
- MACE-MP
- D4 dispersion correction
- NumPy
- Matplotlib
- Linux / WSL
- Git and GitHub

## 12. Further Work

The current repository contains the four-model adsorption comparison, structural displacement analysis, visualization files, and a MACE vacuum convergence check.

Further work may include additional slab-thickness and lateral-supercell convergence tests, literature benchmarking, and extended structural analysis.

## Research Context

This work was carried out as part of a research project investigating machine-learning interatomic potentials for atomic adsorption on gold surfaces.
