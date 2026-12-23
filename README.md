# Flipkart Customer Service Satisfaction — Machine Learning

## Project overview
This project builds a **multi-class classification** model to predict the customer satisfaction (CSAT) score (1–5) from customer-support interaction attributes. It follows the supplied Flipkart project brief: EDA, data cleanup, feature engineering, preprocessing, multiple models, evaluation, hyperparameter tuning, explainability and business recommendations.

The supplied dataset has **85,907 rows and 20 columns**. The target is `CSAT Score` (five classes). The project excludes direct identifiers such as unique IDs, order IDs and employee names from model features to reduce memorization and avoid exposing personal/employee identifiers in the model interface.

## Dataset setup
The source CSV is intentionally **not committed to GitHub** because it contains customer remarks and named agent/supervisor/manager fields. Obtain the authorized project dataset from the project owner and place it at:

`data/raw/Customer_support_data.csv`

Do not publish the raw dataset or customer/employee information in a public repository without explicit authorization.

## Setup
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

## Run
From the repository root:
```bash
python src/train.py
```
This trains Logistic Regression and Random Forest models, tunes Logistic Regression with randomized cross-validation, compares macro-F1 and other metrics, and saves the best pipeline to `models/best_model.joblib` plus evaluation artifacts to `models/`.

Launch the demo:
```bash
streamlit run app.py
```

## Project workflow
1. Load and validate the dataset.
2. Inspect dimensions, types, duplicates, missingness and target distribution.
3. Derive issue response time from issue-reported and issue-responded timestamps.
4. Impute missing numeric/categorical values inside the training pipeline.
5. One-hot encode categorical features and TF-IDF vectorize customer remarks.
6. Split data using stratified 80/20 train/test split.
7. Compare Logistic Regression and Random Forest; tune Logistic Regression using 3-fold randomized search.
8. Evaluate accuracy, balanced accuracy, macro/weighted F1, precision, recall, confusion matrix and one-vs-rest ROC-AUC where available.
9. Select the model with the best test macro-F1 and save it.
10. Use findings to recommend targeted service improvements.

## Important methodological notes
- `CSAT Score` is an ordinal five-class target, modelled here as multi-class classification.
- `macro-F1` is the primary selection metric because the classes are imbalanced (class 5 is much more frequent than classes 2 and 3).
- Missing values are imputed in the pipeline, which prevents test-set statistics from leaking into training.
- Employee names, record IDs and order IDs are excluded from predictors.
- The response-time feature is computed from issue timestamps. Check timestamp conventions and negative/invalid durations during EDA.
- The model is an analytical aid, not a causal explanation or a substitute for customer feedback.
- Results are only produced after running training against the actual CSV. No performance scores are fabricated or pre-filled.

## Repository structure
```text
.
├── app.py
├── data/
│   ├── raw/                 # place authorized CSV here (ignored by Git)
│   └── processed/
├── models/                  # generated model and metrics (ignored by Git)
├── notebooks/
│   ├── 01_flipkart_eda.ipynb
│   └── 02_flipkart_ml.ipynb
├── reports/                 # generated plots/reports
├── src/
│   ├── preprocessing.py
│   └── train.py
├── requirements.txt
└── README.md
```

## Suggested business recommendations to validate from results
- Review low-CSAT issue categories and sub-categories and create targeted resolution playbooks.
- Compare support channels using class-wise CSAT, not only average score.
- Investigate long response-time groups and staffing/shift patterns.
- Use customer remarks themes to identify recurring friction points.
- Coach teams using aggregate patterns; avoid ranking individual agents from predictions alone.

## Submission checklist
- [ ] Add the authorized CSV locally to `data/raw/`.
- [ ] Run the training script successfully.
- [ ] Review `models/metrics.json` and `models/model_comparison.csv`.
- [ ] Run both notebooks top-to-bottom and save outputs.
- [ ] Launch and test the Streamlit app.
- [ ] Add screenshots and a 7+ minute walkthrough video link if required by the brief.
- [ ] Push source code and notebooks to GitHub; keep restricted raw data and model binaries private.
