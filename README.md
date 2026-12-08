# AI Fairness 360 — German Credit Scoring

## Project Overview

This project investigates age-related algorithmic bias in credit scoring using IBM's open-source AI Fairness 360 (AIF360) toolkit and the German Credit Dataset.

The project was developed as part of the Final Signature Assignment for Advanced Artificial Intelligence (MSCS-633-B01) at the University of the Cumberlands.

## Objectives

- Identify historical age-related disparities in credit scoring.
- Train a baseline logistic regression model.
- Apply AIF360 Reweighing to mitigate training data bias.
- Evaluate original and mitigated models using fairness and accuracy metrics.
- Investigate trade-offs between predictive performance and algorithmic fairness.

## Technologies

- Python 3.11.18
- IBM AI Fairness 360 0.6.1
- Scikit-learn 1.9.1
- Pandas
- NumPy
- Matplotlib
- Visual Studio Code

## Dataset

Source: UCI Machine Learning Repository — Statlog German Credit Data.

- Total records: 1,000
- Processed features: 57
- Training records: 700
- Testing records: 300
- Privileged group: Age > 25
- Unprivileged group: Age ≤ 25
- Random seed: 42

## Methodology

1. Download and validate the German Credit Dataset.
2. Calculate original dataset fairness metrics.
3. Train a baseline logistic regression model.
4. Apply AIF360 Reweighing to training data.
5. Train a weighted logistic regression model.
6. Evaluate both models on the same unchanged test dataset.
7. Generate comparison tables and visualizations.

## Experimental Results

| Metric | Original Model | Mitigated Model |
|---|---:|---:|
| Accuracy | 76.33% | 74.33% |
| Balanced Accuracy | 68.99% | 66.64% |
| Privileged Favorable Rate | 78.75% | 75.00% |
| Unprivileged Favorable Rate | 66.67% | 81.67% |
| Statistical Parity Difference | -0.1208 | 0.0667 |
| Disparate Impact Ratio | 0.8466 | 1.0889 |
| Equal Opportunity Difference | -0.0673 | 0.0906 |
| Average Odds Difference | -0.0604 | 0.1298 |

## Key Findings

- Statistical parity gap decreased by 44.83%.
- Disparate impact deviation decreased by 42.07%.
- Favorable predictions for younger applicants increased by 15 percentage points.
- Overall accuracy decreased by 2 percentage points.
- Equal opportunity and average odds differences worsened.

These results demonstrate that improving one definition of fairness does not necessarily improve all fairness metrics.

## Installation

Create and activate a Python virtual environment, then install the project dependencies:

    python3.11 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt

Copy the German Credit Dataset into the AIF360 package data directory:

    AIF360_DATA_DIR=$(python -c "import aif360, pathlib; print(pathlib.Path(aif360.__file__).parent / 'data' / 'raw' / 'german')")
    mkdir -p "$AIF360_DATA_DIR"
    cp data/german.data data/german.doc "$AIF360_DATA_DIR/"

## Execution

Run the following scripts in order from the project root:

    python src/dataset_bias_analysis.py
    python src/baseline_model.py
    python src/bias_mitigation.py
    python src/mitigated_model.py
    python src/results_comparison.py

## Limitations

This experiment uses a historical dataset, a single train-test split, one protected attribute, and one mitigation algorithm. The results do not establish complete algorithmic fairness or legal compliance. The model is intended for academic research rather than production lending decisions.

## Resources

- AI Fairness 360: https://github.com/Trusted-AI/AIF360
- German Credit Dataset: https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data

## Author

Bhargava Machineni

University of the Cumberlands

Advanced Artificial Intelligence (MSCS-633-B01)

December 2026