import os
import csv
import numpy as np
import matplotlib.pyplot as plt
from ase.io import read
from ase.geometry import find_mic

models = {
    "ALIGNN": (
        "ALIGNN/alignn_clean_slab.traj",
        "ALIGNN/HgAu_alignn_{}.traj"
    ),
    "NequIP": (
        "NEQUIP/results_saved/slab_clean.traj",
        "NEQUIP/results_saved/hg_{}.traj"
    ),
    "MACE": (
        "MACE/results/clean_slab.traj",
        "MACE/results/HgAu_{}.traj"
    ),
    "MACE-D4": (
        "MACE-D4/results/MACE-D4_clean_slab.traj",
        "MACE-D4/results/MACE-D4_HgAu_{}.traj"
    )
}

sites = ["ontop", "bridge", "fcc", "hcp"]
output_dir = "cross-model-comparison"
image_dir = os.path.join(output_dir, "images")

layer_rows = []
atom_rows = []
overall_rows = []

for model, (clean_file, ads_pattern) in models.items():

    clean = read(clean_file, index=-1)
    clean_pos = clean.positions.copy()

    # Assign atoms to layers using clean-slab z coordinates.
    z_levels = np.sort(np.unique(np.round(clean_pos[:, 2], 3)))
    layer_ids = np.argmin(
        np.abs(clean_pos[:, 2, None] - z_levels[None, :]), axis=1
    )

    print(f"\n========== {model} ==========")
    print("Clean slab energy:", clean.get_potential_energy())
    print("Layer z positions:", z_levels)

    for site in sites:
        ads = read(ads_pattern.format(site), index=-1)
        au_ads = ads[:-1]

        if len(au_ads) != len(clean):
            raise ValueError(f"Atom count mismatch: {model} {site}")

        if clean.get_chemical_symbols() != au_ads.get_chemical_symbols():
            raise ValueError(f"Atom ordering mismatch: {model} {site}")

        if not np.allclose(clean.cell, au_ads.cell):
            raise ValueError(f"Cell mismatch: {model} {site}")

        # Minimum-image displacement vectors.
        raw_vectors = au_ads.positions - clean_pos
        vectors, distances = find_mic(
            raw_vectors, cell=clean.cell, pbc=clean.pbc
        )

        print(f"\n{site}: overall RMS = "
              f"{np.sqrt(np.mean(distances**2)):.6f} Å")

        for i in range(len(clean)):
            atom_rows.append({
                "model": model,
                "site": site,
                "Au_atom_index": i,
                "layer": int(layer_ids[i] + 1),
                "dx_A": vectors[i, 0],
                "dy_A": vectors[i, 1],
                "dz_A": vectors[i, 2],
                "displacement_A": distances[i]
            })

        for layer in range(len(z_levels)):
            mask = layer_ids == layer
            d = distances[mask]
            v = vectors[mask]

            rms = np.sqrt(np.mean(d**2))
            mean = np.mean(d)
            maximum = np.max(d)

            layer_rows.append({
                "model": model,
                "site": site,
                "layer": layer + 1,
                "reference_z_A": z_levels[layer],
                "atom_count": int(mask.sum()),
                "RMS_displacement_A": rms,
                "mean_displacement_A": mean,
                "max_displacement_A": maximum,
                "RMS_dx_A": np.sqrt(np.mean(v[:, 0]**2)),
                "RMS_dy_A": np.sqrt(np.mean(v[:, 1]**2)),
                "RMS_dz_A": np.sqrt(np.mean(v[:, 2]**2))
            })

        overall_rows.append({
            "model": model,
            "site": site,
            "overall_RMS_A": np.sqrt(np.mean(distances**2)),
            "mean_displacement_A": np.mean(distances),
            "maximum_displacement_A": np.max(distances)
        })

def save_csv(filename, rows):
    with open(os.path.join(output_dir, filename), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

save_csv("au_layer_displacement.csv", layer_rows)
save_csv("au_atom_displacement.csv", atom_rows)
save_csv("au_overall_displacement.csv", overall_rows)

# -------------------------------------------------------
# Graph 1: Layer-resolved RMS displacement, four panels
# -------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharey=True)
axes = axes.flatten()

for ax, model in zip(axes, models):
    for site in sites:
        rows = [
            r for r in layer_rows
            if r["model"] == model and r["site"] == site
        ]
        rows.sort(key=lambda r: r["layer"])
        ax.plot(
            [r["layer"] for r in rows],
            [r["RMS_displacement_A"] for r in rows],
            marker="o", label=site
        )

    ax.set_title(model)
    ax.set_xlabel("Au layer (bottom to top)")
    ax.set_ylabel("RMS displacement (Å)")
    ax.set_xticks([1, 2, 3, 4])
    ax.grid(True, alpha=0.3)
    ax.legend()

fig.suptitle("Layer-resolved RMS displacement of Au atoms", fontsize=14)
fig.tight_layout()
fig.savefig(os.path.join(image_dir, "layer_resolved_rms_displacement.png"), dpi=300)
fig.savefig(os.path.join(image_dir, "layer_resolved_rms_displacement.pdf"))
plt.close(fig)

# -------------------------------------------------------
# Graph 2: Maximum displacement in each layer
# -------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharey=True)
axes = axes.flatten()

for ax, model in zip(axes, models):
    for site in sites:
        rows = [
            r for r in layer_rows
            if r["model"] == model and r["site"] == site
        ]
        rows.sort(key=lambda r: r["layer"])
        ax.plot(
            [r["layer"] for r in rows],
            [r["max_displacement_A"] for r in rows],
            marker="s", label=site
        )

    ax.set_title(model)
    ax.set_xlabel("Au layer (bottom to top)")
    ax.set_ylabel("Maximum displacement (Å)")
    ax.set_xticks([1, 2, 3, 4])
    ax.grid(True, alpha=0.3)
    ax.legend()

fig.suptitle("Maximum Au atomic displacement by layer", fontsize=14)
fig.tight_layout()
fig.savefig(os.path.join(image_dir, "maximum_layer_displacement.png"), dpi=300)
fig.savefig(os.path.join(image_dir, "maximum_layer_displacement.pdf"))
plt.close(fig)

# -------------------------------------------------------
# Graph 3: Overall RMS displacement by adsorption site
# -------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(sites))
width = 0.19

for j, model in enumerate(models):
    values = [
        next(r["overall_RMS_A"] for r in overall_rows
             if r["model"] == model and r["site"] == site)
        for site in sites
    ]
    ax.bar(x + (j - 1.5) * width, values, width, label=model)

ax.set_xticks(x)
ax.set_xticklabels(sites)
ax.set_xlabel("Initial adsorption site")
ax.set_ylabel("Overall Au-slab RMS displacement (Å)")
ax.set_title("Overall Au-slab displacement by model and site")
ax.grid(axis="y", alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(image_dir, "overall_au_rms_displacement.png"), dpi=300)
fig.savefig(os.path.join(image_dir, "overall_au_rms_displacement.pdf"))
plt.close(fig)

# -------------------------------------------------------
# Graph 4: Vertical RMS displacement by layer
# -------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharey=True)
axes = axes.flatten()

for ax, model in zip(axes, models):
    for site in sites:
        rows = [
            r for r in layer_rows
            if r["model"] == model and r["site"] == site
        ]
        rows.sort(key=lambda r: r["layer"])
        ax.plot(
            [r["layer"] for r in rows],
            [r["RMS_dz_A"] for r in rows],
            marker="o", label=site
        )

    ax.set_title(model)
    ax.set_xlabel("Au layer (bottom to top)")
    ax.set_ylabel("RMS vertical displacement (Å)")
    ax.set_xticks([1, 2, 3, 4])
    ax.grid(True, alpha=0.3)
    ax.legend()

fig.suptitle("Layer-resolved vertical displacement of Au atoms", fontsize=14)
fig.tight_layout()
fig.savefig(os.path.join(image_dir, "vertical_layer_displacement.png"), dpi=300)
fig.savefig(os.path.join(image_dir, "vertical_layer_displacement.pdf"))
plt.close(fig)

print("\n========== ANALYSIS COMPLETE ==========")
print("CSV files:")
print("  au_layer_displacement.csv")
print("  au_atom_displacement.csv")
print("  au_overall_displacement.csv")
print("\nFour graphs saved in:", image_dir)
