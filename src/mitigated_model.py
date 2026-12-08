import numpy as np
import pandas as pd

from aif360.datasets import GermanDataset
from aif360.metrics import ClassificationMetric
from aif360.algorithms.preprocessing import Reweighing

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# Load German Credit Dataset
dataset = GermanDataset(
    protected_attribute_names=['age'],
    privileged_classes=[lambda age: age > 25],
    features_to_drop=['personal_status', 'sex']
)

# Define protected groups
privileged_groups = [{'age': 1}]
unprivileged_groups = [{'age': 0}]

# Use the same training and testing split
train, test = dataset.split(
    [0.7],
    shuffle=True,
    seed=42
)

# Apply Reweighing only to training data
reweighing = Reweighing(
    unprivileged_groups=unprivileged_groups,
    privileged_groups=privileged_groups
)

mitigated_train = reweighing.fit_transform(train)

# Use the same feature standardization
# as the baseline model
scaler = StandardScaler()

X_train = scaler.fit_transform(
    mitigated_train.features
)

X_test = scaler.transform(test.features)

y_train = mitigated_train.labels.ravel()

# Retrieve adjusted sample weights
sample_weights = mitigated_train.instance_weights

# Train mitigated logistic regression model
model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

model.fit(
    X_train,
    y_train,
    sample_weight=sample_weights
)

# Generate predictions on unchanged test data
predictions = model.predict(X_test)

# Create prediction dataset
predicted_dataset = test.copy(deepcopy=True)

predicted_dataset.labels = predictions.reshape(
    -1, 1
)

# Calculate model performance and fairness
metric = ClassificationMetric(
    test,
    predicted_dataset,
    unprivileged_groups=unprivileged_groups,
    privileged_groups=privileged_groups
)

accuracy = metric.accuracy()

balanced_accuracy = (
    metric.true_positive_rate()
    + metric.true_negative_rate()
) / 2

spd = metric.statistical_parity_difference()
di = metric.disparate_impact()
eod = metric.equal_opportunity_difference()
aod = metric.average_odds_difference()

privileged_rate = metric.selection_rate(
    privileged=True
)

unprivileged_rate = metric.selection_rate(
    privileged=False
)

# Display experimental results
print("=" * 65)
print("MITIGATED LOGISTIC REGRESSION - AIF360 REWEIGHING")
print("=" * 65)

print("\n--- Model Configuration ---")
print("Algorithm: Logistic Regression")
print("Bias mitigation: AIF360 Reweighing")
print("Protected attribute: Age")
print("Random seed: 42")
print("Training records:", len(train.labels))
print("Testing records:", len(test.labels))

print(
    "Sample weights applied:",
    not np.array_equal(
        train.instance_weights,
        sample_weights
    )
)

print("\n--- Model Performance ---")
print(f"Accuracy:          {accuracy:.2%}")
print(f"Balanced Accuracy: {balanced_accuracy:.2%}")

print("\n--- Favorable Prediction Rates ---")
print(f"Privileged group:   {privileged_rate:.2%}")
print(f"Unprivileged group: {unprivileged_rate:.2%}")

print("\n--- Mitigated Fairness Metrics ---")
print(f"Statistical Parity Difference: {spd:.4f}")
print(f"Disparate Impact Ratio:        {di:.4f}")
print(f"Equal Opportunity Difference:  {eod:.4f}")
print(f"Average Odds Difference:       {aod:.4f}")

# Save mitigated model results
results = pd.DataFrame({
    'Metric': [
        'Accuracy',
        'Balanced Accuracy',
        'Privileged Favorable Rate',
        'Unprivileged Favorable Rate',
        'Statistical Parity Difference',
        'Disparate Impact Ratio',
        'Equal Opportunity Difference',
        'Average Odds Difference'
    ],
    'Mitigated Model': [
        accuracy,
        balanced_accuracy,
        privileged_rate,
        unprivileged_rate,
        spd,
        di,
        eod,
        aod
    ]
})

results.to_csv(
    'results/mitigated_model_metrics.csv',
    index=False
)

print("\nResults saved successfully:")
print("results/mitigated_model_metrics.csv")
print("=" * 65)