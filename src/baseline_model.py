import numpy as np
import pandas as pd

from aif360.datasets import GermanDataset
from aif360.metrics import ClassificationMetric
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

# Split dataset: 70% training, 30% testing
train, test = dataset.split(
    [0.7],
    shuffle=True,
    seed=42
)

# Standardize features using training data only
scaler = StandardScaler()

X_train = scaler.fit_transform(train.features)
X_test = scaler.transform(test.features)

y_train = train.labels.ravel()

# Train original logistic regression model
model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

model.fit(X_train, y_train)

# Generate predictions
predictions = model.predict(X_test)

# Create prediction dataset for AIF360
predicted_dataset = test.copy(deepcopy=True)
predicted_dataset.labels = predictions.reshape(-1, 1)

# Evaluate accuracy and fairness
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

# Display results
print("=" * 65)
print("BASELINE LOGISTIC REGRESSION - WITHOUT BIAS MITIGATION")
print("=" * 65)

print("\n--- Model Configuration ---")
print("Algorithm: Logistic Regression")
print("Random seed: 42")
print("Training records:", len(train.labels))
print("Testing records:", len(test.labels))
print("Bias mitigation: None")

print("\n--- Model Performance ---")
print(f"Accuracy:          {accuracy:.2%}")
print(f"Balanced Accuracy: {balanced_accuracy:.2%}")

print("\n--- Favorable Prediction Rates ---")
print(f"Privileged group:   {privileged_rate:.2%}")
print(f"Unprivileged group: {unprivileged_rate:.2%}")

print("\n--- Baseline Fairness Metrics ---")
print(f"Statistical Parity Difference: {spd:.4f}")
print(f"Disparate Impact Ratio:        {di:.4f}")
print(f"Equal Opportunity Difference:  {eod:.4f}")
print(f"Average Odds Difference:       {aod:.4f}")

# Save baseline results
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
    'Original Model': [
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
    'results/baseline_model_metrics.csv',
    index=False
)

print("\nResults saved successfully:")
print("results/baseline_model_metrics.csv")
print("=" * 65)