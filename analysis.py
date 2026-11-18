"""Medical Cost Drivers Analysis
Data: Kaggle "Medical Cost Personal Datasets" (insurance.csv), 1,338 members.
Goal: find what drives annual medical charges, quantify cost gaps by segment,
and flag likely high-cost members so a health plan can target cost-reduction programs.
"""
import json
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, roc_auc_score
from sklearn.inspection import permutation_importance

df = pd.read_csv("insurance.csv")
out = {}

# 1. Data quality assessment
out["rows"] = len(df)
out["missing_values"] = int(df.isna().sum().sum())
dups = df[df.duplicated(keep="first")]
out["duplicate_rows_removed"] = len(dups)
df = df.drop_duplicates().reset_index(drop=True)
out["rows_after_cleaning"] = len(df)

# 2. KPIs and segment cost gaps
out["total_charges"] = round(df.charges.sum(), 0)
out["avg_charge"] = round(df.charges.mean(), 0)
out["median_charge"] = round(df.charges.median(), 0)
smk = df.groupby("smoker").charges.mean()
out["avg_smoker"] = round(smk["yes"], 0)
out["avg_nonsmoker"] = round(smk["no"], 0)
out["smoker_cost_multiple"] = round(smk["yes"] / smk["no"], 2)
out["smoker_share_members_pct"] = round(100 * (df.smoker == "yes").mean(), 1)
out["smoker_share_charges_pct"] = round(100 * df.loc[df.smoker == "yes", "charges"].sum() / df.charges.sum(), 1)
t = stats.ttest_ind(df.loc[df.smoker == "yes", "charges"], df.loc[df.smoker == "no", "charges"], equal_var=False)
out["smoker_ttest_p"] = float(f"{t.pvalue:.1e}")

df["obese"] = df.bmi >= 30
grp = df.groupby(["smoker", "obese"]).charges.agg(["count", "mean"]).round(0)
out["smoker_x_obesity"] = {f"smoker={a}, bmi30+={b}": {"members": int(r["count"]), "avg_charge": r["mean"]}
                           for (a, b), r in grp.iterrows()}
sm_ob = grp.loc[("yes", True), "mean"]; sm_nob = grp.loc[("yes", False), "mean"]
out["obese_smoker_vs_nonobese_smoker_multiple"] = round(sm_ob / sm_nob, 2)
out["age_charge_corr"] = round(df.age.corr(df.charges), 3)
age_trend = np.polyfit(df.loc[df.smoker == "no", "age"], df.loc[df.smoker == "no", "charges"], 1)[0]
out["nonsmoker_cost_per_year_of_age"] = round(age_trend, 0)
out["region_avg"] = df.groupby("region").charges.mean().round(0).to_dict()

# 3. Model comparison (5-fold CV R^2)
X = df[["age", "sex", "bmi", "children", "smoker", "region"]]
y = df.charges
pre = ColumnTransformer([("num", StandardScaler(), ["age", "bmi", "children"]),
                         ("cat", OneHotEncoder(drop="first"), ["sex", "smoker", "region"])])
models = {
    "Linear Regression": Pipeline([("pre", pre), ("m", LinearRegression())]),
    "Random Forest": Pipeline([("pre", pre), ("m", RandomForestRegressor(n_estimators=400, min_samples_leaf=5, random_state=42))]),
    "Gradient Boosting": Pipeline([("pre", pre), ("m", GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=42))]),
}
cv = KFold(5, shuffle=True, random_state=42)
out["cv_r2"] = {n: round(cross_val_score(m, X, y, cv=cv, scoring="r2").mean(), 3) for n, m in models.items()}
best = max(out["cv_r2"], key=out["cv_r2"].get)
out["best_model"] = best

# 4. Holdout test
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
m = models[best].fit(Xtr, ytr)
p = m.predict(Xte)
out["holdout_r2"] = round(r2_score(yte, p), 3)
out["holdout_mae"] = round(mean_absolute_error(yte, p), 0)
base = mean_absolute_error(yte, np.full(len(yte), ytr.median()))
out["baseline_mae_median"] = round(base, 0)
out["mae_reduction_pct"] = round(100 * (1 - mean_absolute_error(yte, p) / base), 1)
lin = models["Linear Regression"].fit(Xtr, ytr)
out["linear_holdout_r2"] = round(r2_score(yte, lin.predict(Xte)), 3)

# 5. Cost drivers (permutation importance on holdout)
pi = permutation_importance(m, Xte, yte, n_repeats=30, random_state=42, scoring="r2")
imp = pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False)
out["driver_importance"] = imp.round(3).to_dict()
out["top3_share_of_importance_pct"] = round(100 * imp.head(3).clip(lower=0).sum() / imp.clip(lower=0).sum(), 1)

# 6. High-cost member flag (top 20% of charges)
thr = y.quantile(0.80)
out["high_cost_threshold"] = round(thr, 0)
yhi = (yte >= thr).astype(int)
out["high_cost_auc"] = round(roc_auc_score(yhi, p), 3)
k = int(np.ceil(0.20 * len(yte)))
top = np.argsort(-p)[:k]
out["high_cost_precision_top20_pct"] = round(100 * yhi.values[top].mean(), 1)
out["high_cost_recall_top20_pct"] = round(100 * yhi.values[top].sum() / yhi.sum(), 1)
out["high_cost_share_of_charges_pct"] = round(100 * df.loc[df.charges >= thr, "charges"].sum() / df.charges.sum(), 1)

json.dump(out, open("results.json", "w"), indent=2, default=str)
print(json.dumps(out, indent=2, default=str))
