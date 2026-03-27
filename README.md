# Ridge, Lasso & Elastic Net Regression

Regression analysis on the Algerian Forest Fires dataset using Ridge, Lasso, and Elastic Net models to predict the Fire Weather Index (FWI).

## Dataset

**Algerian Forest Fires Dataset** — contains meteorological data and fire occurrence records from two regions of Algeria.

- Target variable: `FWI` (Fire Weather Index)
- Features: Temperature, RH, Wind speed, Rain, FFMC, DMC, DC, ISI, BUI, Classes

## Project Workflow

1. Data cleaning — drop date columns, encode `Classes` (fire / not fire)
2. Feature selection — remove highly correlated features (threshold > 0.85)
3. Feature scaling — StandardScaler
4. Model training & evaluation — MAE and R² score

## Models Used

| Model | Description |
|-------|-------------|
| Linear Regression | Baseline model |
| Lasso | L1 regularization |
| LassoCV | Lasso with cross-validated alpha |
| Ridge | L2 regularization |
| RidgeCV | Ridge with cross-validated alpha |
| ElasticNet | Combined L1 + L2 regularization |

## Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
```

Install with:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

## Usage

```bash
python "rigedand lasso.py"
```

## Results

Each model outputs:
- Mean Absolute Error (MAE)
- R² Score
- Scatter plot of Actual vs Predicted values
