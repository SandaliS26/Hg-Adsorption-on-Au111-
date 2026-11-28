import pandas as pd
import matplotlib.pyplot as plt
import os

os.makedirs("MACE/convergence_results", exist_ok=True)

data = pd.DataFrame({
    "Test": [
        "Vacuum\n12 vs 15 Å",
        "Slab thickness\n3 vs 4 layers",
        "Lateral size\n3×3 vs 4×4"
    ],
    "Energy difference (meV)": [0.000, 0.591, 1.956]
})

data.to_csv("MACE/convergence_results/convergence_summary.csv", index=False)

plt.figure(figsize=(8, 5))
bars = plt.bar(data["Test"], data["Energy difference (meV)"])
plt.ylabel("Absolute change in adsorption energy (meV)")
plt.title("MACE-MP convergence tests for Hg adsorption on Au(111)")
plt.axhline(5, linestyle="--", label="5 meV reference guide")
plt.legend()

for bar, value in zip(bars, data["Energy difference (meV)"]):
    plt.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 0.04,
             f"{value:.3f}",
             ha="center")

plt.tight_layout()
plt.savefig("MACE/convergence_results/convergence_summary.png", dpi=300)
plt.savefig("MACE/convergence_results/convergence_summary.pdf")
print(data.to_string(index=False))
print("\nSaved CSV, PNG and PDF in MACE/convergence_results/")
