"""Train, select and evaluate 30-day readmission models. Run: python src/train.py"""
import json, os, joblib
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from features import CATEGORICAL, NUMERIC, load

SEED, TOP = 42, 0.20
FEATS = NUMERIC + CATEGORICAL
os.makedirs("outputs", exist_ok=True)


def prep():
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=200), CATEGORICAL)])


def capture(y, p, top=TOP):
    """Share of all readmissions found in the top x% highest-risk stays."""
    k = int(round(len(y) * top))
    return np.asarray(y)[np.argsort(-np.asarray(p), kind="stable")[:k]].sum() / np.sum(y)


def scores(y, p):
    return dict(roc_auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p),
                capture_top20=capture(y, p), brier=brier_score_loss(y, p), mean_pred=float(np.mean(p)))


def fit(name, tr, seed=SEED):
    y = tr.y
    if name == "Logistic Regression":
        m = LogisticRegression(C=0.1, max_iter=2000)
    elif name == "Random Forest":
        m = RandomForestClassifier(400, min_samples_leaf=20, max_features=0.2, n_jobs=-1, random_state=seed)
    else:
        w = (y == 0).sum() / (y == 1).sum() if "weighted" in name else 1
        m = xgb.XGBClassifier(**XGB_PARAMS, scale_pos_weight=w, random_state=seed, n_jobs=-1)
    return make_pipeline(prep(), m).fit(tr[FEATS], y)


XGB_PARAMS = dict(n_estimators=400, learning_rate=0.03, max_depth=5, min_child_weight=20,
                  subsample=0.8, colsample_bytree=0.5, reg_lambda=5, tree_method="hist")
XGB_GRID = [dict(max_depth=d, n_estimators=n) for d in (3, 5, 7) for n in (250, 500)]

raw, df = load()
# 60/20/20 split BY PATIENT: nobody appears in more than one part.
fold = np.zeros(len(df), int)
for i, (_, idx) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
                             .split(df, df.y, df.patient_nbr)):
    fold[idx] = i
tr, va, te = df[fold >= 2], df[fold == 1], df[fold == 0]
for a, b in ((tr, va), (tr, te), (va, te)):
    assert not set(a.patient_nbr) & set(b.patient_nbr)
R = dict(raw_rows=len(raw), rows=len(df), patients=int(df.patient_nbr.nunique()),
         base_rate=df.y.mean(), sizes=dict(train=len(tr), val=len(va), test=len(te)))

# 1. Tune XGBoost and pick the model on validation. The test set is untouched until step 2.
grid = []
for g in XGB_GRID:
    XGB_PARAMS.update(g)
    grid.append((roc_auc_score(va.y, fit("XGBoost", tr).predict_proba(va[FEATS])[:, 1]), g))
best_auc, best = max(grid, key=lambda t: t[0]); XGB_PARAMS.update(best)
R["xgb_best"] = best
NAMES = ["Logistic Regression", "Random Forest", "XGBoost", "XGBoost (class-weighted)"]
R["validation"] = {n: scores(va.y, fit(n, tr).predict_proba(va[FEATS])[:, 1]) for n in NAMES}
chosen = max(NAMES[:3], key=lambda n: R["validation"][n]["roc_auc"]); R["chosen"] = chosen

# 2. Refit on train + validation, evaluate once on test.
trva = pd.concat([tr, va])
models = {n: fit(n, trva) for n in NAMES}
P = {n: m.predict_proba(te[FEATS])[:, 1] for n, m in models.items()}
R["test"] = {n: scores(te.y, p) for n, p in P.items()}
prior = te.number_inpatient + te.number_emergency / 1000   # simple rule: most prior inpatient stays first
R["simple_rule"] = dict(roc_auc=roc_auc_score(te.y, prior), capture_top20=capture(te.y, prior))

# 3. 95% intervals, resampling patients (not rows).
rng = np.random.default_rng(SEED); y = te.y.to_numpy(); p = P[chosen]
groups = list(te.reset_index(drop=True).groupby("patient_nbr").indices.values())
boot = []
for _ in range(500):
    ix = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
    r = prior.to_numpy()[ix]
    boot.append((roc_auc_score(y[ix], p[ix]), capture(y[ix], p[ix]), capture(y[ix], p[ix]) - capture(y[ix], r)))
R["ci"] = {k: np.percentile(v, [2.5, 97.5]).tolist() for k, v in
           zip(["roc_auc", "capture_top20", "capture_gain_vs_rule"], zip(*boot))}
k = int(round(len(te) * TOP)); order = np.argsort(-p, kind="stable"); flag = np.zeros(len(te), bool); flag[order[:k]] = True
R["flagged"] = dict(n=k, readmitted=int(y[flag].sum()), total_readmitted=int(y.sum()),
                    rate_flagged=y[flag].mean(), rate_rest=y[~flag].mean())

# 4. Fairness check: race is NOT a model input, but results are compared across groups.
t = te.assign(p=p, flag=flag)
rows = []
for col in ("race", "gender"):
    for g, s in t.groupby(col):
        if s.y.sum() >= 50:
            rows.append(dict(group=f"{col}: {g}", stays=len(s), readmit_rate=s.y.mean(), mean_predicted=s.p.mean(),
                             roc_auc=roc_auc_score(s.y, s.p), flagged=s.flag.mean(), readmissions_caught=s.flag[s.y == 1].mean()))
pd.DataFrame(rows).round(3).to_csv("outputs/subgroups.csv", index=False)

# 5. SHAP, added up over each feature's one-hot columns.
xm = models["XGBoost"]; X = xm[0].transform(te[FEATS]); X = X.toarray() if hasattr(X, "toarray") else X
sv = xm[-1].get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]
src = [n.split("__", 1)[1] for n in xm[0].get_feature_names_out()]
owner = [n if n in NUMERIC else next(c for c in sorted(CATEGORICAL, key=len, reverse=True) if n.startswith(c + "_")) for n in src]
S = pd.DataFrame(sv).T.groupby(owner).sum().T
imp = S.abs().mean().sort_values(ascending=False); imp.rename("mean_abs_shap").to_csv("outputs/shap_importance.csv")
R["top_shap"] = imp.head(10).round(4).to_dict()

# 6. Charts
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 11})
BLUE, GREY, ORANGE = "#2a6fb0", "#9aa0a6", "#d9742b"
def save(name): plt.tight_layout(); plt.savefig(f"outputs/{name}.png", dpi=150); plt.close()

xs = np.linspace(0, 1, 101)[1:]
plt.figure(figsize=(6.4, 4.4))
plt.plot(xs * 100, [100 * capture(y, p, q) for q in xs], color=BLUE, lw=2.4, label=chosen)
plt.plot(xs * 100, [100 * capture(y, prior, q) for q in xs], color=ORANGE, lw=1.8, label="Rule: most prior inpatient stays")
plt.plot([0, 100], [0, 100], color=GREY, ls="--", label="Random selection")
plt.axvline(20, color=GREY, lw=.8); c = 100 * capture(y, p)
plt.annotate(f"Top 20% finds {c:.0f}%", (20, c), (2, 62), arrowprops=dict(arrowstyle="-", color="#555"))
plt.xlabel("% of hospital stays flagged, highest risk first"); plt.ylabel("% of readmissions found")
plt.legend(frameon=False, loc="lower right"); save("capture_curve")

plt.figure(figsize=(6.4, 4.4))
for n, col in ((chosen, BLUE), ("XGBoost (class-weighted)", ORANGE)):
    f, m = calibration_curve(y, P[n], n_bins=10, strategy="quantile"); plt.plot(m * 100, f * 100, "o-", color=col, label=n)
plt.plot([0, 80], [0, 80], color=GREY, ls="--", label="Perfect calibration")
plt.xlabel("Predicted risk (%)"); plt.ylabel("Actual readmission rate (%)"); plt.legend(frameon=False); save("calibration")

LABEL = {"number_inpatient": "Prior inpatient stays", "discharge_to": "Where discharged to", "specialty": "Doctor's specialty",
 "primary_diagnosis": "Primary diagnosis", "age_mid": "Age", "num_medications": "Number of medications", "number_diagnoses": "Number of diagnoses",
 "time_in_hospital": "Length of stay", "num_lab_procedures": "Lab procedures", "number_emergency": "Prior emergency visits",
 "num_procedures": "Procedures", "admission_source": "Admission source", "diabetesMed": "On diabetes medication", "metformin": "Metformin", "insulin": "Insulin",
 "number_outpatient": "Prior outpatient visits", "has_diabetes_complication": "Diabetes complication", "n_diabetes_meds": "Number of diabetes drugs", "admission_type": "Admission type"}
i10 = imp.head(10)[::-1]; plt.figure(figsize=(6.8, 4.4)); plt.barh([LABEL.get(i, i) for i in i10.index], i10, color=BLUE)
plt.xlabel("Average effect on XGBoost prediction (mean |SHAP|, log-odds)"); save("shap_importance")

# 7. Interview experiment: what a careless random row split would have reported.
rp = np.random.default_rng(SEED).permutation(len(df)); cut = int(.2 * len(df))
a, b = df.iloc[rp[cut:]], df.iloc[rp[:cut]]
R["random_row_split_auc"] = roc_auc_score(b.y, fit("XGBoost", a).predict_proba(b[FEATS])[:, 1])
R["random_row_split_shared_stays"] = b.patient_nbr.isin(a.patient_nbr).mean()

te[["age", "gender", "primary_diagnosis", "discharge_to", "number_inpatient", "time_in_hospital", "num_medications"]].assign(
    risk=p.round(4), flagged_top20=flag.astype(int), readmitted_30d=y).to_csv("outputs/test_predictions.csv", index=False)
joblib.dump(models[chosen], "outputs/model.joblib")
json.dump(R, open("outputs/results.json", "w"), indent=2, default=float)
print(json.dumps(R, indent=1, default=lambda v: round(float(v), 4))); print(pd.DataFrame(rows).round(3).to_string())
