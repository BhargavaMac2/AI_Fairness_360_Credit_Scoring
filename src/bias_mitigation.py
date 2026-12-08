import numpy as np
import pandas as pd

from aif360.datasets import GermanDataset
from aif360.metrics import BinaryLabelDatasetMetric
from aif360.algorithms.preprocessing import Reweighing

# Load German Credit Dataset
dataset = GermanDataset(
    protected_attribute_names=['age'],
    privileged_classes=[lambda age: age > 25],
    features_to_drop=['personal_status', 'sex']
)

# Define protected groups
privileged_groups = [{'age': 1}]
unprivileged_groups = [{'age': 0}]

# Use the same split as the baseline model
train, test = dataset.split(
    [0.7],
    shuffle=True,
    seed=42
)

# Calculate original training dataset metrics
original_metric = BinaryLabelDatasetMetric(
    train,
    unprivileged_groups=unprivileged_groups,
    privileged_groups=privileged_groups
)

# Initialize AIF360 Reweighing
reweighing = Reweighing(
    unprivileged_groups=unprivileged_groups,
    privileged_groups=privileged_groups
)

# Apply mitigation only to training data
mitigated_train = reweighing.fit_transform(train)

# Calculate mitigated training dataset metrics
mitigated_metric = BinaryLabelDatasetMetric(
    mitigated_train,
    unprivileged_groups=unprivileged_groups,
    privileged_groups=privileged_groups
)

print("=" * 65)
print("AIF360 BIAS MITIGATION - REWEIGHING")
print("=" * 65)

print("\n--- Experiment Configuration ---")
print("Algorithm: AIF360 Reweighing")
print("Protected attribute: Age")
print("Training records:", len(train.labels))
print("Testing records:", len(test.labels))
print("Random seed: 42")
print("Test data remains unchanged")

print("\n--- Reweighing Sample Weights ---")

print(
    f"Privileged / Good Credit:   "
    f"{reweighing.w_p_fav:.4f}"
)

print(
    f"Privileged / Bad Credit:    "
    f"{reweighing.w_p_unfav:.4f}"
)

print(
    f"Unprivileged / Good Credit: "
    f"{reweighing.w_up_fav:.4f}"
)

print(
    f"Unprivileged / Bad Credit:  "
    f"{reweighing.w_up_unfav:.4f}"
)

# Create fairness comparison
comparison = pd.DataFrame({
    'Metric': [
        'Privileged Favorable Rate',
        'Unprivileged Favorable Rate',
        'Statistical Parity Difference',
        'Disparate Impact Ratio'
    ],
    'Original Training Data': [
        original_metric.base_rate(privileged=True),
        original_metric.base_rate(privileged=False),
        original_metric.statistical_parity_difference(),
        original_metric.disparate_impact()
    ],
    'Mitigated Training Data': [
        mitigated_metric.base_rate(privileged=True),
        mitigated_metric.base_rate(privileged=False),
        mitigated_metric.statistical_parity_difference(),
        mitigated_metric.disparate_impact()
    ]
})

print("\n--- Original vs. Mitigated Training Data ---")

print(
    comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\n--- Dataset Integrity Verification ---")

print(
    "Original labels unchanged:",
    np.array_equal(
        train.labels,
        mitigated_train.labels
    )
)

print(
    "Original features unchanged:",
    np.array_equal(
        train.features,
        mitigated_train.features
    )
)

print(
    "Sample weights modified:",
    not np.array_equal(
        train.instance_weights,
        mitigated_train.instance_weights
    )
)

# Save comparison results
comparison.to_csv(
    'results/reweighing_comparison.csv',
    index=False
)

# Save original and mitigated sample weights
weights = pd.DataFrame({
    'Original Weight': train.instance_weights,
    'Mitigated Weight': mitigated_train.instance_weights
})

weights.to_csv(
    'results/reweighing_sample_weights.csv',
    index=False
)

print("\nResults saved successfully:")
print("results/reweighing_comparison.csv")
print("results/reweighing_sample_weights.csv")
print("=" * 65)