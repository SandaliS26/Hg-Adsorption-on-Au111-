import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# --------------------------------------------------
# Final calculated data
# --------------------------------------------------

models = ["ALIGNN", "NequIP", "MACE", "MACE-D4"]
sites = ["ontop", "bridge", "fcc", "hcp"]

energies = {
    "ALIGNN": [-0.59350, -0.57245, -0.59096, -0.57306],
    "NequIP": [-0.26502, -0.31751, -0.34595, -0.33804],
    "MACE": [-0.56776, -0.70843, -0.72882, -0.72491],
    "MACE-D4": [-0.99370, -1.17329, -1.17381, -1.16837],
}

heights = {
    "ALIGNN": [2.3652, 2.3731, 2.3657, 2.3725],
    "NequIP": [2.8739, 2.5437, 2.4337, 2.4504],
    "MACE": [2.6152, 2.4858, 2.4519, 2.4564],
    "MACE-D4": [2.6560, 2.3665, 2.3658, 2.3748],
}

out = Path("cross-model-comparison/images")
out.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# Export CSV
# --------------------------------------------------

csv_path = Path("cross-model-comparison/final_comparison_data.csv")

with open(csv_path, "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow([
        "Model", "Initial_site",
        "Adsorption_energy_eV", "Hg_height_A"
    ])

    for model in models:
        for i, site in enumerate(sites):
            writer.writerow([
                model, site,
                energies[model][i],
                heights[model][i]
            ])

print("CSV saved:", csv_path)

# --------------------------------------------------
# Plot 1: Adsorption energy comparison
# --------------------------------------------------

x = np.arange(len(sites))
width = 0.19

fig, ax = plt.subplots(figsize=(10, 6))

for i, model in enumerate(models):
    offset = (i - 1.5) * width
    ax.bar(
        x + offset,
        energies[model],
        width,
        label=model
    )

ax.set_xlabel("Initial adsorption site", fontsize=12)
ax.set_ylabel("Adsorption energy (eV)", fontsize=12)
ax.set_title("Hg Adsorption Energy on Au(111): Model Comparison")
ax.set_xticks(x)
ax.set_xticklabels(sites)
ax.axhline(0, linewidth=0.8)
ax.legend()
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()

fig.savefig(out / "adsorption_energy_comparison.png", dpi=300)
fig.savefig(out / "adsorption_energy_comparison.pdf")
plt.close(fig)

# --------------------------------------------------
# Plot 2: Relative adsorption energy
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 6))

for i, model in enumerate(models):
    values = np.array(energies[model])
    relative = values - values.min()

    offset = (i - 1.5) * width
    ax.bar(
        x + offset,
        relative,
        width,
        label=model
    )

ax.set_xlabel("Initial adsorption site", fontsize=12)
ax.set_ylabel("Relative adsorption energy (eV)", fontsize=12)
ax.set_title("Relative Stability of Hg Adsorption Sites")
ax.set_xticks(x)
ax.set_xticklabels(sites)
ax.axhline(0, linewidth=0.8)
ax.legend()
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()

fig.savefig(out / "relative_adsorption_energy.png", dpi=300)
fig.savefig(out / "relative_adsorption_energy.pdf")
plt.close(fig)

# --------------------------------------------------
# Plot 3: Adsorption height comparison
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 6))

for i, model in enumerate(models):
    offset = (i - 1.5) * width
    ax.bar(
        x + offset,
        heights[model],
        width,
        label=model
    )

ax.set_xlabel("Initial adsorption site", fontsize=12)
ax.set_ylabel("Hg adsorption height (Å)", fontsize=12)
ax.set_title("Hg Adsorption Height on Au(111): Model Comparison")
ax.set_xticks(x)
ax.set_xticklabels(sites)
ax.legend()
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()

fig.savefig(out / "adsorption_height_comparison.png", dpi=300)
fig.savefig(out / "adsorption_height_comparison.pdf")
plt.close(fig)

print("\nAll graphs generated successfully!")
print("Output directory:", out)

for f in sorted(out.iterdir()):
    print(f.name, "|", f.stat().st_size, "bytes")
