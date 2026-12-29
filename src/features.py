"""Load, clean and engineer features. Every feature is known by the time of discharge."""
import pandas as pd

# Died or went to hospice: cannot be readmitted in the usual sense.
DEATH_OR_HOSPICE = [11, 13, 14, 19, 20, 21]
MEDS = ["metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
        "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
        "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide", "insulin",
        "glyburide-metformin", "glipizide-metformin", "glimepiride-pioglitazone",
        "metformin-rosiglitazone", "metformin-pioglitazone"]
NUMERIC = ["age_mid", "time_in_hospital", "num_lab_procedures", "num_procedures",
           "num_medications", "number_outpatient", "number_emergency", "number_inpatient",
           "number_diagnoses", "n_diabetes_meds", "n_med_changes", "has_circulatory",
           "has_diabetes_complication", "has_renal_failure", "has_heart_failure", "has_copd"]
CATEGORICAL = ["gender", "admission_type", "admission_source", "discharge_to", "specialty",
               "primary_diagnosis", "A1Cresult", "max_glu_serum", "insulin", "metformin",
               "change", "diabetesMed"]


def icd9_group(code):
    if code == "?":
        return "Missing"
    if code[0] in "EV":
        return "Other"
    x = float(code)
    if 390 <= x < 460 or int(x) == 785: return "Circulatory"
    if 460 <= x < 520 or int(x) == 786: return "Respiratory"
    if 520 <= x < 580 or int(x) == 787: return "Digestive"
    if int(x) == 250: return "Diabetes"
    if 800 <= x < 1000: return "Injury"
    if 710 <= x < 740: return "Musculoskeletal"
    if 580 <= x < 630 or int(x) == 788: return "Genitourinary"
    if 140 <= x < 240: return "Neoplasms"
    return "Other"


def discharge_group(i):
    if i == 1: return "Home"
    if i in (6, 8): return "Home with care"
    if i in (3, 4, 24): return "Nursing facility"
    if i in (22, 28): return "Rehab or psychiatric"
    if i in (2, 5, 9, 10, 15, 23, 27, 29, 30): return "Other inpatient care"
    if i == 7: return "Left against advice"
    if i in (18, 25, 26): return "Unknown"
    return "Other"


def load(path="data/diabetic_data.csv"):
    # keep_default_na=False: "None" means "test not done", not missing data.
    raw = pd.read_csv(path, low_memory=False, keep_default_na=False)
    d = raw[~raw.discharge_disposition_id.isin(DEATH_OR_HOSPICE)
            & (raw.gender != "Unknown/Invalid")].reset_index(drop=True).copy()
    d["y"] = (d.readmitted == "<30").astype(int)
    d["age_mid"] = d.age.str.extract(r"\[(\d+)-")[0].astype(int) + 5
    d["admission_type"] = d.admission_type_id.map(
        {1: "Emergency", 2: "Urgent", 3: "Elective", 7: "Trauma"}).fillna("Unknown/other")
    d["admission_source"] = d.admission_source_id.map(
        lambda i: "Emergency room" if i == 7 else "Referral" if i in (1, 2, 3)
        else "Transfer" if i in (4, 5, 6, 10, 18, 22, 25, 26) else "Unknown/other")
    d["discharge_to"] = d.discharge_disposition_id.map(discharge_group)
    d["specialty"] = d.medical_specialty.replace("?", "Missing")
    d["primary_diagnosis"] = d.diag_1.map(icd9_group)
    dx = d[["diag_1", "diag_2", "diag_3"]]
    any_dx = lambda f: dx.apply(lambda c: c.map(f)).any(axis=1).astype(int)
    d["has_circulatory"] = any_dx(lambda c: icd9_group(c) == "Circulatory")
    d["has_diabetes_complication"] = any_dx(lambda c: c.startswith("250.") and c[4] in "123456789")
    d["has_renal_failure"] = any_dx(lambda c: c[:3] in ("584", "585", "586"))
    d["has_heart_failure"] = any_dx(lambda c: c[:3] == "428")
    d["has_copd"] = any_dx(lambda c: c[:3] in ("490", "491", "492", "496"))
    d["n_diabetes_meds"] = (d[MEDS] != "No").sum(axis=1)
    d["n_med_changes"] = d[MEDS].isin(["Up", "Down"]).sum(axis=1)
    return raw, d
