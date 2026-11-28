import pandas as pd
import matplotlib.pyplot as plt
import os

# Load calculated RMS displacement data
df = pd.read_csv(
    "cross-model-comparison/au_layer_displacement.csv"
)

outdir = "cross-model-comparison/images"
os.makedirs(outdir, exist_ok=True)

models = ["ALIGNN", "NequIP", "MACE", "MACE-D4"]

graphs = {
    "hollow_site_rms_comparison": {
        "sites": ["fcc", "hcp"],
        "title": "Au Layer RMS Displacement: Hollow Adsorption Sites",
        "labels": {"fcc": "FCC", "hcp": "HCP"}
    },
    "ontop_bridge_rms_comparison": {
        "sites": ["ontop", "bridge"],
        "title": "Au Layer RMS Displacement: Ontop and Bridge Sites",
        "labels": {"ontop": "Ontop", "bridge": "Bridge"}
    }
}

# One colour per model; different markers for adsorption sites
colors = {
    "ALIGNN": "tab:blue",
    "NequIP": "tab:orange",
    "MACE": "tab:green",
    "MACE-D4": "tab:red"
}

markers = {
    "fcc": "o",
    "hcp": "s",
    "ontop": "o",
    "bridge": "s"
}

for filename, config in graphs.items():

    fig, ax = plt.subplots(figsize=(10, 6))

    for model in models:
        for site in config["sites"]:

            data = df[
                (df["model"] == model) &
                (df["site"] == site)
            ].sort_values("layer")

            if data.empty:
                continue

            ax.plot(
                data["layer"],
                data["RMS_displacement_A"],
                marker=markers[site],
                linewidth=2,
                markersize=7,
                color=colors[model],
                label=f"{model} – {config['labels'][site]}"
            )

    ax.set_title(config["title"], fontsize=14, weight="bold")
    ax.set_xlabel("Au Layer Number", fontsize=12)
    ax.set_ylabel("RMS Displacement (Å)", fontsize=12)

    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlim(1, 4)
    ax.set_ylim(bottom=0)

    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=9, ncol=2, frameon=True)

    fig.tight_layout()

    fig.savefig(
        f"{outdir}/{filename}.png",
        dpi=300,
        bbox_inches="tight"
    )
    fig.savefig(
        f"{outdir}/{filename}.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Created {filename}.png and .pdf")

print("\nBoth RMS comparison graphs created successfully.")
