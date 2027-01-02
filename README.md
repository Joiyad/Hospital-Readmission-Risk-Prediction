# 30-Day Hospital Readmission Risk
 
## Business question
 
A care team has time to call only 20% of the patients it discharges. Which ones should it call to catch the most readmissions within 30 days?
 
I treated this as a ranking problem. Each hospital stay gets a risk score, the stays are sorted, and the top 20% go on the call list. The main measure is the share of all readmissions that end up on that list.
 
## Methodology
 
**Data.** The UCI Diabetes dataset has 101,766 hospital stays from 130 US hospitals between 1999 and 2008. One row is one stay, so a patient can appear more than once.
 
**Who is included.** I removed 2,423 stays that ended in death or hospice care, since a follow-up call doesn't apply to them, and 3 stays with unknown gender. That left 99,340 stays from 69,987 patients.
 
**Target.** 1 if the patient was readmitted within 30 days, 0 otherwise. 11.4% of stays are a 1.
 
**Split.** 60% train, 20% validation, 20% test, split by patient. All of a patient's stays go into the same part, so the model is never tested on someone it has already seen.
 
**Data choices**
 
- "None" for A1C or glucose means the test wasn't done, so I kept it as its own category.
- I dropped weight (97% missing) and payer code (40% missing).
- Race is not a model input. I used it only to check results across groups.
- I tried class weighting and left it out. The ranking didn't improve, and the average predicted risk went up to 45% when the real rate is about 11%.
 
**Models.** I started with a rule that needs no machine learning: call the patients with the most inpatient stays in the past year, and use emergency visits to break ties. Then I compared Logistic Regression, Random Forest and XGBoost on the validation set. XGBoost had the best ROC-AUC, so I refitted it on train + validation and scored the test set once.
 
## Model run
 
Results on 19,867 test stays:
 
| Method | ROC-AUC | Readmissions found in top 20% |
|---|---|---|
| Random selection | 0.500 | 20.0% |
| Simple rule | 0.609 | 34.2% |
| Logistic Regression | 0.659 | 36.7% |
| Random Forest | 0.669 | 38.3% |
| **XGBoost** | **0.671** | **38.4%** |
 
The 95% intervals for XGBoost are 0.659-0.684 for ROC-AUC and 36.4%-40.5% for readmissions found.
 
![Capture curve](outputs/capture_curve.png)
![Calibration](outputs/calibration.png)
 
To run it yourself:
 
1. Download the data (link below) and put `diabetic_data.csv` in `data/`.
2. Install the packages: `pip install -r requirements.txt`
3. Train and evaluate: `python src/train.py`
 
## Insights
 
**About the model**
 
- The call list caught 870 of 2,263 readmissions. Patients on it came back 21.9% of the time, against 8.8% for everyone else.
- The simple rule is hard to beat. XGBoost finds 4.2 percentage points more readmissions (95% interval 2.6-5.7). A hospital that can't maintain a model would still do fairly well with the rule.
- XGBoost and Random Forest are almost level. The choice between them matters much less than having a sensible ranking in the first place.
 
**About the patients**
 
- Past stays are the strongest signal. 8.6% of patients with no inpatient stay in the past year were readmitted, rising to 31.4% for those with four or more.
- Even so, half of all readmissions come from patients with no inpatient stay in the past year, so past stays can't be the only thing a team looks at.
- Patients sent home were readmitted 9.3% of the time. For those sent to rehab or psychiatric care it was 28.3%, though some of these may be planned transfers.
 
![SHAP importance](outputs/shap_importance.png)
 
**What to keep in mind**
 
- The data stops in 2008 and covers only diabetic patients. The model would need recent data before any real use.
- There are no dates, so I couldn't train on earlier years and test on later ones.
- Diagnosis codes may be finalised after discharge, so they might not be ready when the call list is made.
- SHAP shows what the model relies on, not what causes readmission.
- The model finds who is at risk, not who would benefit from a call. Only a pilot can answer that.
 
## Important links
 
- [Dataset on the UCI repository](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)
- [Training code](src/train.py)
- [Test predictions](outputs/test_predictions.csv), which can be loaded into Power BI
- [Results by race and gender](outputs/subgroups.csv), leaving out groups with fewer than 50 readmissions in the test set
 
Data citation: Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). *Diabetes 130-US Hospitals for Years 1999-2008*. UCI Machine Learning Repository. https://doi.org/10.24432/C5230J
 
