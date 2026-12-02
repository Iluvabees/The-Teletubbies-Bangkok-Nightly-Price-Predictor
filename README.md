---
title: Bangkok Airbnb Nightly Price Predictor
emoji: 🏙️
colorFrom: blue
colorTo: cyan
sdk: gradio
sdk_version: 6.5.1
python_version: "3.13"
app_file: app.py
pinned: false
---

# Bangkok Airbnb Nightly Price Predictor

**The Teletubbies | ICT336 Machine Learning | Section 131 | Rangsit University**

An applied supervised regression project to help new Airbnb hosts in Bangkok estimate an advertised nightly listing price before publishing a listing. The output is a market benchmark in Thai baht (THB), not a recommended profit-maximising price, revenue forecast or guarantee of bookings.

## Try the predictor

Run the app locally using the steps below. Once the team publishes a Hugging Face Space, its public URL can also be shared for online testing. The app uses the exported scikit-learn pipeline; it does not train a new model when a visitor clicks Predict.

1. Choose a Bangkok district, room type and property type.
2. Enter capacity, bedrooms, beds, bathrooms and minimum nights.
3. Select **Estimate nightly price**. Compare the estimate with the chart of historical training-set medians.

Suggested demo: Khlong Toei, Entire home/apt, Entire condo, 2 guests, 1 bedroom, 1 bed, 1 bathroom and minimum stay of 1 night. For a what-if comparison, select Private room and Private room in condo while keeping the other inputs unchanged. These are example inputs, not actual individual properties.

## Run locally

Python 3.13 is the tested runtime. Download or clone the repository and open a terminal in its root folder.

```bash
python -m venv .venv
```

Activate the environment:

- Windows PowerShell: `.\.venv\Scripts\Activate.ps1`
- macOS / Linux: `source .venv/bin/activate`

```bash
python -m pip install -r requirements.txt
python app.py
```

Open the local address printed in the terminal (typically `http://127.0.0.1:7860`). No dataset download is required for inference: the app loads the saved pipeline and aggregate benchmarks. Only load model artifacts from trusted sources; joblib files can execute code during deserialization.

## Repository contents

| File | Purpose |
|---|---|
| `ICT336_131_Notebook.ipynb` | Cleaning, EDA, leakage review, baseline, 5-fold CV, group audit, tuning, final evaluation and export |
| `app.py` | Gradio web interface and prediction chart |
| `model.joblib` | Trained preprocessing and regression pipeline |
| `model_info.json` | Computed model scores, input schema and aggregate benchmarks |
| `requirements.txt` | Pinned package versions |
| `prepare_data.py` | Extracts the nine approved columns from the original source |
| `.gitignore` | Keeps local data and environment files out of Git |

## Data and reproducibility

- Source: [Inside Airbnb — Get the Data](https://insideairbnb.com/get-the-data/), Bangkok detailed listings, 22 September 2026.
- [Download the original snapshot](https://data.insideairbnb.com/thailand/central-thailand/bangkok/2026-09-22/data/listings.csv.gz).
- Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); see [Inside Airbnb's data policies](https://insideairbnb.com/data-policies/). Credit Inside Airbnb for the data.
- Original dimensions: 30,922 rows × 90 columns. The project retains nine columns (eight input features and the target), excludes 2,259 missing/invalid prices and 807 prices outside THB 300–10,000, leaving 27,856 in-scope records.
- The raw data and the row-level extracted CSV are deliberately not redistributed here. Do not upload host names, listing IDs, precise coordinates or other identifiers.

To reproduce training, download `listings.csv.gz` directly from the source into the notebook folder and run `python prepare_data.py`, or use the team's existing `ICT336_131_Data.csv` locally. In Google Colab, upload the notebook and one of these files. The notebook automatically selects the safe columns and can also attempt the original URL if no local file exists. If the source URL fails, obtain the dated file from Inside Airbnb and retry. Install the exact modelling versions from `requirements.txt`, restart the runtime if needed, then run all cells. The notebook exports `model.joblib` and `model_info.json` together. Re-export after changes; do not mix scores from different runs.

## Method and evaluation

The target is the advertised nightly price (THB). The eight model inputs are district, room type, property type, accommodates, bedrooms, beds, parsed bathroom count and minimum nights. Price-derived variables, reviews, host/listing identifiers and post-listing information are excluded. Missing predictors are imputed and categoricals encoded inside each pipeline.

The notebook uses an 80/20 split (22,284 training and 5,572 holdout listings; random state 42), shuffled 5-fold cross-validation on training data, a median DummyRegressor baseline, Ridge regression, Random Forest and Histogram Gradient Boosting. The best training-CV candidate is tuned using GridSearchCV before the single final holdout evaluation. The primary metric is mean absolute error (MAE) in THB per night: lower is better. The proposal requires final holdout MAE ≤ THB 500 and at least 20% improvement over the holdout dummy baseline.

### Results

| Model | Mean training 5-fold CV MAE (THB) |
|---|---:|
| Dummy (median) | 1,027.08 |
| Ridge regression | 773.60 |
| Random Forest | 662.89 |
| Histogram Gradient Boosting | 686.96 |

After tuning the Random Forest (`max_depth=18`, `min_samples_leaf=2`):

| Final evaluation | Result |
|---|---:|
| Tuned training CV MAE | 659.50 THB |
| Holdout dummy MAE | 1,016.24 THB |
| Holdout model MAE | 629.28 THB |
| Holdout error reduction | 38.08% |

The model beats the 20% improvement criterion but does not reach the absolute MAE target of THB 500. The combined success criterion is therefore **not met**. See the final notebook outputs and `model_info.json` for details; the app displays scores from the same run.

### Quick smoke tests

- The Khlong Toei entire-condo example above should return approximately THB 2,113 per night.
- The private-room condo example should return approximately THB 2,017 per night.
- The Vadhana example (Entire home/apt, Entire condo, 4 guests, 2 bedrooms, 2 beds, 2 bathrooms, 1 minimum night) should return approximately THB 4,131 per night.
- Negative guest capacity should be rejected. These examples are functional tests, not independent evidence of model accuracy.

## Ethics and limitations

The model estimates advertised price for listings similar to the September 2026 Bangkok dataset and within the THB 300–10,000 training price scope. It does not use room size in square metres, distance to BTS/MRT, building age, amenities, seasonality, ratings, booking history or exact coordinates. Treat estimates for rare property/room combinations and unusual or luxury listings cautiously. Room-type MAE is reported as a group-performance audit, not certification of demographic fairness. The app does not request personal information or intentionally save user inputs; platform infrastructure may retain operational logs. No booking or payment is made through this app.

## Team and AI use

Kyaw Zaw Lin · Aung Khant Tun · Aung Kaung Sett Naing · Thant Mg Mg Lwin · Han Htoo Zaw

ChatGPT assisted with topic research, notebook/code drafting, documentation, final model export and app setup. The team must review the generated code, reproduce the results, verify the public demo and record substantial AI assistance in the project AI-use log. This repository is coursework, not an official Airbnb product.
