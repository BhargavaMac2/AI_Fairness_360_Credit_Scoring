from aif360.datasets import GermanDataset
from aif360.metrics import BinaryLabelDatasetMetric
import pandas as pd

# Load German Credit Dataset
dataset = GermanDataset(
    protected_attribute_names=['age'],
    privileged_classes=[lambda age: age > 25],
    features_to_drop=['personal_status', 'sex']
)

# Define protected groups
privileged_groups = [{'age': 1}]
unprivileged_groups = [{'age': 0}]

# Calculate original dataset fairness metrics
metric = BinaryLabelDatasetMetric(
    dataset,
    unprivileged_groups=unprivileged_groups,
    privileged_groups=privileged_groups
)

privileged_rate = metric.base_rate(privileged=True)
unprivileged_rate = metric.base_rate(privileged=False)
spd = metric.statistical_parity_difference()
di = metric.disparate_impact()

print("=" * 60)
print("ORIGINAL GERMAN CREDIT DATASET - BIAS ANALYSIS")
print("=" * 60)

print("Total records:", len(dataset.labels))
print("Protected attribute: Age")
print("Privileged group: Age > 25")
print("Unprivileged group: Age <= 25")

print("\n--- Favorable Credit Outcome Rates ---")
print(f"Privileged group:   {privileged_rate:.2%}")
print(f"Unprivileged group: {unprivileged_rate:.2%}")

print("\n--- Original Dataset Fairness Metrics ---")
print(f"Statistical Parity Difference: {spd:.4f}")
print(f"Disparate Impact Ratio:        {di:.4f}")

print("\n--- Ideal Fairness Values ---")
print("Statistical Parity Difference: 0.0000")
print("Disparate Impact Ratio:        1.0000")

# Save results
results = pd.DataFrame({
    'Metric': [
        'Privileged Favorable Rate',
        'Unprivileged Favorable Rate',
        'Statistical Parity Difference',
        'Disparate Impact Ratio'
    ],
    'Original Dataset': [
        privileged_rate,
        unprivileged_rate,
        spd,
        di
    ],
    'Ideal Value': [
        None,
        None,
        0.0,
        1.0
    ]
})

results.to_csv(
    'results/original_dataset_bias.csv',
    index=False
)

print("\nResults saved successfully:")
print("results/original_dataset_bias.csv")
print("=" * 60)