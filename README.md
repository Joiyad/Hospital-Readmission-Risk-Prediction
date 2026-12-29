# 30-Day Hospital Readmission Risk

**If a care team can only follow up with 20% of discharged patients, who should it call?**

This project ranks hospital stays by risk of readmission within 30 days, using about 100,000 stays of diabetic patients at 130 US hospitals (1999-2008).

## Results (19,867 held-out stays, patients never seen in training)

| Method | ROC-AUC | Readmissions found in top 20% |
|---|---|---|
| Random selection | 0.500 | 20.0% |
| Simple rule: most prior inpatient stays | 0.609 | 34.2% |
| Logistic Regression | 0.659 | 36.7% |
| Random Forest | 0.669 | 38.3% |
| **XGBoost (selected on validation data)** | **0.671** | **38.4%** |

- 95% intervals for XGBoost: ROC-AUC 0.659-0.684, top-20% capture 36.4%-40.5%.
- Flagged stays were readmitted 21.9% of the time, against 8.8% for the rest.
- The simple rule is a strong baseline. XGBoost finds 4.2 percentage points more readmissions (95% interval 2.6-5.7).

![Capture curve](outputs/capture_curve.png)
![Calibration](outputs/calibration.png)
![SHAP importance](outputs/shap_importance.png)

## Key decisions

- **Split by patient.** Many patients have several stays, so all of a patient's stays go in one part: 60% train, 20% validation, 20% test.
- **Removed deaths and hospice discharges** (2,423 stays), plus 3 with unknown gender. 99,340 of 101,766 stays remain.
- **No class weighting.** It did not improve ranking and pushed average predicted risk to 45%, when the actual rate is 11%.
- **"None" for a lab test means not tested**, so it is kept as a category rather than treated as missing.
- **Dropped weight** (97% missing) and payer code (40% missing).
- **Race is not a model input.** Results by race and gender are in `outputs/subgroups.csv`; groups with fewer than 50 readmissions in the test set are left out.

## Limitations

- The data ends in 2008 and covers only diabetic patients. It would need retraining and testing on current data before any real use.
- The split is random across patients, not over time, because the data has no dates.
- Diagnosis codes may be finalised after discharge, so they might not be available at the moment of prediction.
- SHAP shows what the model relies on, not what causes readmission.

## Run it

1. Download the data from the [UCI repository](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) and put `diabetic_data.csv` in `data/`.
2. `pip install -r requirements.txt`
3. `python src/train.py`

`outputs/test_predictions.csv` can be loaded into Power BI.

Data: Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). UCI Machine Learning Repository. https://doi.org/10.24432/C5230J
