import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

# Ensure results directory exists
Path("results").mkdir(exist_ok=True)

# Load original and mitigated model results
baseline = pd.read_csv(
    "results/baseline_model_metrics.csv"
)

mitigated = pd.read_csv(
    "results/mitigated_model_metrics.csv"
)

# Merge results
comparison = baseline.merge(
    mitigated,
    on="Metric",
    validate="one_to_one"
)

# Define ideal values
ideal_values = {
    "Accuracy": 1.0,
    "Balanced Accuracy": 1.0,
    "Statistical Parity Difference": 0.0,
    "Disparate Impact Ratio": 1.0,
    "Equal Opportunity Difference": 0.0,
    "Average Odds Difference": 0.0
}

comparison["Ideal Value"] = (
    comparison["Metric"].map(ideal_values)
)

# Calculate change
comparison["Change"] = (
    comparison["Mitigated Model"]
    - comparison["Original Model"]
)

# Evaluate movement toward ideal value
def evaluate_outcome(row):

    if pd.isna(row["Ideal Value"]):
        return "Group rate change"

    original_gap = abs(
        row["Original Model"] - row["Ideal Value"]
    )

    mitigated_gap = abs(
        row["Mitigated Model"] - row["Ideal Value"]
    )

    if np.isclose(original_gap, mitigated_gap):
        return "Unchanged"

    if mitigated_gap < original_gap:
        return "Improved"

    return "Worsened"


comparison["Outcome"] = comparison.apply(
    evaluate_outcome,
    axis=1
)

# Save final comparison table
comparison.to_csv(
    "results/final_model_comparison.csv",
    index=False
)

print("=" * 85)
print("FINAL ORIGINAL VS. MITIGATED MODEL COMPARISON")
print("=" * 85)

print(
    comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

# Calculate fairness improvements
indexed = comparison.set_index("Metric")

original_spd = indexed.loc[
    "Statistical Parity Difference",
    "Original Model"
]

mitigated_spd = indexed.loc[
    "Statistical Parity Difference",
    "Mitigated Model"
]

spd_improvement = (
    (abs(original_spd) - abs(mitigated_spd))
    / abs(original_spd)
) * 100

original_di = indexed.loc[
    "Disparate Impact Ratio",
    "Original Model"
]

mitigated_di = indexed.loc[
    "Disparate Impact Ratio",
    "Mitigated Model"
]

di_improvement = (
    (abs(original_di - 1) - abs(mitigated_di - 1))
    / abs(original_di - 1)
) * 100

accuracy_change = indexed.loc[
    "Accuracy", "Change"
] * 100

print("\n--- Key Findings ---")

print(
    f"Statistical parity gap reduction: "
    f"{spd_improvement:.2f}%"
)

print(
    f"Disparate impact deviation reduction: "
    f"{di_improvement:.2f}%"
)

print(
    f"Accuracy change: "
    f"{accuracy_change:.2f} percentage points"
)

# --------------------------------------
# Figure 1: Classification performance
# --------------------------------------

performance = indexed.loc[
    ["Accuracy", "Balanced Accuracy"],
    ["Original Model", "Mitigated Model"]
] * 100

ax = performance.plot(
    kind="bar",
    figsize=(9, 5),
    rot=0
)

ax.set_title(
    "Original vs. Mitigated Model Performance"
)

ax.set_ylabel("Performance (%)")
ax.set_xlabel("")
ax.set_ylim(0, 100)

for bars in ax.containers:
    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=3
    )

plt.tight_layout()

plt.savefig(
    "results/model_performance_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------
# Figure 2: Favorable prediction rates
# --------------------------------------

rates = indexed.loc[
    [
        "Privileged Favorable Rate",
        "Unprivileged Favorable Rate"
    ],
    ["Original Model", "Mitigated Model"]
] * 100

rates.index = [
    "Age > 25",
    "Age <= 25"
]

ax = rates.plot(
    kind="bar",
    figsize=(9, 5),
    rot=0
)

ax.set_title(
    "Favorable Credit Predictions by Age Group"
)

ax.set_ylabel("Favorable Prediction Rate (%)")
ax.set_xlabel("Age Group")
ax.set_ylim(0, 100)

for bars in ax.containers:
    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=3
    )

plt.tight_layout()

plt.savefig(
    "results/favorable_rate_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------
# Figure 3: Difference-based fairness
# --------------------------------------

fairness = indexed.loc[
    [
        "Statistical Parity Difference",
        "Equal Opportunity Difference",
        "Average Odds Difference"
    ],
    ["Original Model", "Mitigated Model"]
]

fairness.index = ["SPD", "EOD", "AOD"]

ax = fairness.plot(
    kind="bar",
    figsize=(9, 5),
    rot=0
)

ax.axhline(
    0,
    linestyle="--",
    label="Ideal value (0)"
)

ax.set_title(
    "Original vs. Mitigated Fairness Metrics"
)

ax.set_ylabel("Fairness Metric Value")
ax.set_xlabel("")
ax.set_ylim(-0.20, 0.20)

for bars in ax.containers:
    ax.bar_label(
        bars,
        fmt="%.4f",
        padding=3
    )

ax.legend()

plt.tight_layout()

plt.savefig(
    "results/fairness_metrics_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------
# Figure 4: Disparate impact ratio
# --------------------------------------

fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(
    ["Original Model", "Mitigated Model"],
    [original_di, mitigated_di]
)

ax.axhline(
    1,
    linestyle="--",
    label="Ideal value (1.0)"
)

ax.bar_label(
    bars,
    fmt="%.4f",
    padding=3
)

ax.set_title(
    "Disparate Impact Ratio Comparison"
)

ax.set_ylabel("Disparate Impact Ratio")
ax.set_ylim(0, 1.3)
ax.legend()

plt.tight_layout()

plt.savefig(
    "results/disparate_impact_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\n--- Generated Files ---")

print("results/final_model_comparison.csv")
print("results/model_performance_comparison.png")
print("results/favorable_rate_comparison.png")
print("results/fairness_metrics_comparison.png")
print("results/disparate_impact_comparison.png")

print("\nAll comparison results generated successfully!")
print("=" * 85)