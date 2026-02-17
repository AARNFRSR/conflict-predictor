# Global Conflict Risk Predictor

Predicts 2025 conflict risk for 75 countries across the Middle East, Africa, and Southeast Asia. Built on 947,000+ conflict events from ACLED (2015-2024) using an XGBoost classifier, with an interactive Streamlit dashboard for exploration.

## Live Dashboard

Run locally:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## How It Works

**Data:** ACLED (Armed Conflict Location & Event Data) covering battles, explosions, protests, and violence against civilians.

**Target:** Binary classification — does a country experience 100+ conflict fatalities in a given year?

**Features (all lagged to avoid data leakage):**
- Prior-year fatalities and violent event counts
- Fatality trends (year-over-year change)
- Violence intensity (fatalities per event)
- Civilian targeting rate
- Protest activity
- Neighboring country conflict spillover

**Model:** XGBoost classifier trained on 2015-2021, tested on 2022-2024.

| Metric | No Conflict | Conflict |
|--------|------------|----------|
| Precision | 0.98 | 0.96 |
| Recall | 0.97 | 0.98 |
| F1-Score | 0.98 | 0.97 |

Overall accuracy: 97.3% (vs. 60% majority-class baseline).

## Project Structure

```
app.py                  Streamlit dashboard
notebooks/
  datasetup.ipynb       Data ingestion and feature engineering
  first_model.ipynb     Model training, evaluation, and prediction
data/
  predictions_2025.csv  Final 2025 risk predictions
  country_year_*.csv    Processed country-year datasets
  xgb_conflict_model.pkl  Trained model
```

Raw ACLED CSVs (~520MB) are excluded from the repo. Download from [acleddata.com](https://acleddata.com) to reproduce from scratch.

## Limitations

- Based on historical patterns only — does not account for sudden political changes
- Small dataset (600 country-year observations) relative to global scope
- All 6 test set misclassifications occurred in the Middle East
- Predictions should be used alongside qualitative analysis

## Data Source

[ACLED (Armed Conflict Location & Event Data Project)](https://acleddata.com)
