"""Flipkart customer support CSAT analysis and low-satisfaction classifier.

Run from this folder: python run_project.py
The target is a CSAT score <= 3. The code uses a date-ordered train,
validation, and test design and avoids staff names and free-text remarks.
"""
from pathlib import Path
import json
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score,
                             fbeta_score, precision_score, recall_score,
                             roc_auc_score, roc_curve, precision_recall_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "Customer_support_data.csv"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")

CAT = ["channel_name", "category", "Sub-category", "Product_category", "Tenure Bucket", "Agent Shift"]
NUM = ["issue_hour", "issue_weekday", "is_weekend", "order_age_days", "order_age_missing", "item_price_log", "item_price_missing"]
FEATURES = CAT + NUM


def load_prepare():
    """Read source, derive eligible features and a post-interaction target."""
    if not DATA.exists():
        raise FileNotFoundError(f"Expected source CSV: {DATA}")
    raw = pd.read_csv(DATA, low_memory=False)
    required = {"channel_name", "category", "Sub-category", "Issue_reported at", "Survey_response_Date", "CSAT Score"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"Required columns are missing: {sorted(missing)}")
    df = raw.copy()
    df["issue_dt"] = pd.to_datetime(df["Issue_reported at"], format="%d/%m/%Y %H:%M", errors="coerce")
    df["survey_dt"] = pd.to_datetime(df["Survey_response_Date"], format="%d-%b-%y", errors="coerce")
    df["order_dt"] = pd.to_datetime(df["order_date_time"], format="%d/%m/%Y %H:%M", errors="coerce")
    df["CSAT Score"] = pd.to_numeric(df["CSAT Score"], errors="coerce")
    df = df.dropna(subset=["issue_dt", "survey_dt", "CSAT Score"]).copy()
    df["low_csat"] = (df["CSAT Score"] <= 3).astype("int8")
    df["issue_hour"] = df.issue_dt.dt.hour
    df["issue_weekday"] = df.issue_dt.dt.dayofweek
    df["issue_day"] = df.issue_dt.dt.day
    df["is_weekend"] = (df.issue_weekday >= 5).astype("int8")
    # Negative order age is invalid, so mark it as missing rather than treating it as a real duration.
    order_age = (df.issue_dt - df.order_dt).dt.total_seconds() / 86400
    df["order_age_missing"] = (order_age.isna() | (order_age < 0)).astype("int8")
    df["order_age_days"] = order_age.where(order_age >= 0)
    price = pd.to_numeric(df.get("Item_price", np.nan), errors="coerce")
    df["item_price_missing"] = price.isna().astype("int8")
    df["item_price_log"] = np.log1p(price.where(price >= 0))
    for col in CAT:
        if col not in df:
            df[col] = "Unknown"
        df[col] = df[col].fillna("Unknown").astype(str).replace({"nan": "Unknown", "None": "Unknown"})
    # Survey date is used only to create chronological partitions, never as a predictor.
    df = df.sort_values(["survey_dt", "issue_dt"]).reset_index(drop=True)
    return raw, df


def split_by_calendar(df):
    """Train on Aug 1–21, tune on Aug 22–24, and test Aug 25–31, 2023."""
    train = df[df.survey_dt < pd.Timestamp("2023-08-22")].copy()
    valid = df[(df.survey_dt >= pd.Timestamp("2023-08-22")) & (df.survey_dt < pd.Timestamp("2023-08-25"))].copy()
    test = df[df.survey_dt >= pd.Timestamp("2023-08-25")].copy()
    if min(len(train), len(valid), len(test)) == 0:
        raise ValueError("Expected support surveys spanning Aug 1–31, 2023 for chronological evaluation.")
    return train, valid, test


def build_preprocessor(dense=False):
    num_pipe = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=False)), ("scale", StandardScaler())])
    cat_pipe = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                         ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20,
                                                    sparse_output=not dense))])
    return ColumnTransformer([("categorical", cat_pipe, CAT), ("numeric", num_pipe, NUM)],
                             sparse_threshold=0 if dense else 1)


def models():
    return {
        "No-information baseline": DummyClassifier(strategy="prior"),
        "Balanced logistic regression": Pipeline([("prep", build_preprocessor()),
            ("model", LogisticRegression(max_iter=700, class_weight="balanced", C=0.5, solver="liblinear", random_state=42))]),
        "Random forest": Pipeline([("prep", build_preprocessor(dense=True)),
            ("model", RandomForestClassifier(n_estimators=180, max_depth=18, min_samples_leaf=35,
                max_features=0.8, class_weight="balanced_subsample", n_jobs=-1, random_state=42))]),
        "Histogram gradient boosting": Pipeline([("prep", build_preprocessor(dense=True)),
            ("model", HistGradientBoostingClassifier(max_iter=140, learning_rate=0.08,
                max_leaf_nodes=15, l2_regularization=2.0, class_weight="balanced", random_state=42))]),
    }


def metric_values(y, prob, threshold):
    pred = (prob >= threshold).astype(int)
    return {"threshold": float(threshold), "average_precision": float(average_precision_score(y, prob)),
            "roc_auc": float(roc_auc_score(y, prob)), "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)), "f1": float(f1_score(y, pred, zero_division=0)),
            "f2": float(fbeta_score(y, pred, beta=2, zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "predicted_flag_rate": float(pred.mean())}


def best_f2_threshold(y, p):
    thresholds = np.linspace(0.05, 0.95, 181)
    vals = [fbeta_score(y, p >= t, beta=2, zero_division=0) for t in thresholds]
    return float(thresholds[int(np.argmax(vals))])


def safe_savefig(name):
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=145, bbox_inches="tight")
    plt.close()


def chart_set(raw, df, test, chosen_name, final_model, test_prob, threshold, perm):
    """Save a structured set of EDA and model diagnostics without exposing staff identifiers."""
    colors = sns.color_palette("viridis", 5)
    # 1 score count, 2 low/high target share
    plt.figure(figsize=(7, 4)); sns.countplot(data=df, x="CSAT Score", hue="CSAT Score", palette=colors, legend=False); plt.title("1. CSAT score distribution"); plt.xlabel("Survey score (1–5)"); safe_savefig("01_csat_distribution.png")
    plt.figure(figsize=(6, 4)); sns.countplot(data=df.assign(satisfaction=np.where(df.low_csat.eq(1), "Low (1–3)", "High (4–5)")), x="satisfaction", order=["Low (1–3)", "High (4–5)"], hue="satisfaction", legend=False); plt.title("2. Low versus high satisfaction cases"); safe_savefig("02_target_balance.png")
    # 3 by survey day counts
    daily=df.groupby("survey_dt").size()
    plt.figure(figsize=(11, 4)); daily.plot(); plt.title("3. Survey responses by date"); plt.ylabel("Tickets"); safe_savefig("03_daily_volume.png")
    # 4 average score by survey date
    plt.figure(figsize=(11, 4)); df.groupby("survey_dt")["CSAT Score"].mean().plot(marker="o",ms=3); plt.ylim(1,5); plt.title("4. Mean CSAT by survey date"); plt.ylabel("Mean score"); safe_savefig("04_daily_csat.png")
    # 5 channel volume, 6 channel low-rate
    plt.figure(figsize=(7, 4)); sns.countplot(data=df,x="channel_name",order=df.channel_name.value_counts().index); plt.title("5. Tickets by support channel"); safe_savefig("05_channel_volume.png")
    ch=df.groupby("channel_name").low_csat.agg(["mean","count"]).sort_values("mean")
    plt.figure(figsize=(7, 4)); sns.barplot(x=ch.index,y=ch["mean"]*100,color="#4c78a8"); plt.title("6. Low-CSAT rate by channel"); plt.ylabel("Low CSAT (%)"); safe_savefig("06_channel_low_rate.png")
    # 7 category volume, 8 category risk
    topcat=df.category.value_counts().head(12).index
    plt.figure(figsize=(10, 5)); sns.countplot(data=df[df.category.isin(topcat)],y="category",order=topcat); plt.title("7. Ticket volume by issue category"); safe_savefig("07_category_volume.png")
    cat=df.groupby("category").low_csat.agg(["mean","count"]); cat=cat[cat["count"]>=100].sort_values("mean")
    plt.figure(figsize=(10, 5)); sns.barplot(x=cat["mean"]*100,y=cat.index,color="#f58518"); plt.title("8. Low-CSAT rate by category (n ≥ 100)"); plt.xlabel("Low CSAT (%)"); safe_savefig("08_category_low_rate.png")
    # 9 subcategory volume, 10 selected subcategory risk
    topsub=df["Sub-category"].value_counts().head(15).index
    plt.figure(figsize=(10, 6)); sns.countplot(data=df[df["Sub-category"].isin(topsub)],y="Sub-category",order=topsub); plt.title("9. Most common support subcategories"); safe_savefig("09_subcategory_volume.png")
    sub=df.groupby("Sub-category").low_csat.agg(["mean","count"]); sub=sub[sub["count"]>=300].sort_values("mean",ascending=False).head(15)
    plt.figure(figsize=(10, 6)); sns.barplot(x=sub["mean"]*100,y=sub.index,color="#e45756"); plt.title("10. Highest low-CSAT subcategories (n ≥ 300)"); plt.xlabel("Low CSAT (%)"); safe_savefig("10_subcategory_low_rate.png")
    # 11 tenure risk, 12 shift risk
    order_tenure=[x for x in ["On Job Training","0-30","31-60","61-90",">90"] if x in df["Tenure Bucket"].unique()]
    plt.figure(figsize=(8, 4)); sns.barplot(data=df,x="Tenure Bucket",y="low_csat",order=order_tenure,errorbar=None); plt.title("11. Low-CSAT rate by agent tenure band"); plt.ylabel("Low-CSAT share"); safe_savefig("11_tenure_low_rate.png")
    sh=df.groupby("Agent Shift").low_csat.agg(["mean","count"]).sort_values("mean")
    plt.figure(figsize=(7, 4)); sns.barplot(x=sh.index,y=sh["mean"],color="#72b7b2"); plt.title("12. Low-CSAT rate by shift"); plt.ylabel("Low-CSAT share"); safe_savefig("12_shift_low_rate.png")
    # 13 product category high missingness, 14 price distribution
    prod=df["Product_category"].value_counts().head(10)
    plt.figure(figsize=(9, 4)); sns.barplot(x=prod.index,y=prod.values,color="#54a24b"); plt.xticks(rotation=30,ha="right"); plt.title("13. Recorded product category (missing values grouped)"); plt.ylabel("Tickets"); safe_savefig("13_product_category.png")
    price=pd.to_numeric(df.Item_price,errors="coerce")
    plt.figure(figsize=(8, 4)); sns.histplot(np.log1p(price.dropna()),bins=35,kde=True); plt.title("14. Log item price among recorded rows"); plt.xlabel("log(1 + item price)"); safe_savefig("14_price_distribution.png")
    # 15 hour profile, 16 weekday profile
    hr=df.groupby("issue_hour").low_csat.agg(["mean","count"])
    plt.figure(figsize=(9, 4)); plt.plot(hr.index,hr["mean"]*100,marker="o"); plt.xticks(range(0,24,2)); plt.title("15. Low-CSAT rate by issue hour"); plt.xlabel("Issue hour"); plt.ylabel("Low CSAT (%)"); safe_savefig("15_hour_low_rate.png")
    # Use an explicit ordered day aggregation for clarity.
    daymeans=df.groupby(df.issue_dt.dt.dayofweek)["CSAT Score"].mean()
    daynames=["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
    plt.figure(figsize=(8, 4)); plt.bar([daynames[i] for i in daymeans.index],daymeans.values,color="#b279a2"); plt.ylim(1,5); plt.title("16. Mean CSAT by issue weekday"); safe_savefig("16_weekday_score.png")
    # 17 missingness
    miss=raw.isna().mean().sort_values(ascending=False).head(12).sort_values()*100
    plt.figure(figsize=(9, 5)); plt.barh(miss.index,miss.values,color="#9d755d"); plt.title("17. Fields with the most missing values"); plt.xlabel("Missing (%)"); safe_savefig("17_missingness.png")
    # 18 numeric association heatmap, 19 test ROC/PR, 20 confusion and 21 feature importance
    numeric=df[["CSAT Score","low_csat","issue_hour","issue_weekday","issue_day","item_price_log","order_age_days"]].corr()
    plt.figure(figsize=(7, 6)); sns.heatmap(numeric,annot=True,fmt=".2f",cmap="vlag",center=0); plt.title("18. Numeric feature and target correlations"); safe_savefig("18_numeric_correlation.png")
    y=test.low_csat.to_numpy(); pred=(test_prob>=threshold).astype(int)
    fpr,tpr,_=roc_curve(y,test_prob); precision,recall,_=precision_recall_curve(y,test_prob)
    plt.figure(figsize=(6, 5)); plt.plot(fpr,tpr,label=f"ROC AUC={roc_auc_score(y,test_prob):.3f}"); plt.plot([0,1],[0,1],"--",color="gray"); plt.legend(); plt.xlabel("False positive rate"); plt.ylabel("Recall"); plt.title("19. Test-set ROC curve"); safe_savefig("19_test_roc.png")
    plt.figure(figsize=(6, 5)); plt.plot(recall,precision,label=f"Average precision={average_precision_score(y,test_prob):.3f}"); plt.axhline(y.mean(),ls="--",color="gray",label=f"Prevalence={y.mean():.3f}"); plt.legend(); plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("20. Test-set precision–recall curve"); safe_savefig("20_test_precision_recall.png")
    cm=confusion_matrix(y,pred)
    plt.figure(figsize=(5, 4)); sns.heatmap(cm,annot=True,fmt="d",cmap="Blues",xticklabels=["Not flagged","Flagged"],yticklabels=["Not low CSAT","Low CSAT"]); plt.title("21. Test confusion matrix"); plt.xlabel("Predicted"); plt.ylabel("Actual"); safe_savefig("21_test_confusion_matrix.png")
    top=perm.sort_values().tail(12)
    plt.figure(figsize=(9, 6)); plt.barh(top.index,top.values,color="#4c78a8"); plt.title("22. Permutation importance on test sample"); plt.xlabel("Average precision decrease when shuffled"); safe_savefig("22_permutation_importance.png")


def hypothesis_tests(df):
    """Three pre-specified chi-square tests; Holm correction controls family-wise error."""
    specs=[("Channel vs low CSAT","channel_name"),("Issue category vs low CSAT","category"),("Agent shift vs low CSAT","Agent Shift")]
    rows=[]
    for label,col in specs:
        tab=pd.crosstab(df[col],df.low_csat)
        chi2,p,dof,expected=chi2_contingency(tab)
        n=tab.to_numpy().sum(); cramers_v=float(np.sqrt((chi2/n)/max(1,min(tab.shape)-1)))
        rows.append({"hypothesis":label,"field":col,"chi2":float(chi2),"dof":int(dof),"p_value":float(p),"cramers_v":cramers_v,"min_expected_count":float(expected.min())})
    # Holm–Bonferroni adjusted p-values for the planned family of three tests.
    idx=np.argsort([r["p_value"] for r in rows]); m=len(rows); running=0.0
    for rank,i in enumerate(idx):
        adjusted=min(1.0,(m-rank)*rows[i]["p_value"])
        running=max(running,adjusted); rows[i]["holm_p_value"]=running
        rows[i]["reject_at_0_05"]=bool(running<0.05)
    return pd.DataFrame(rows)


def main():
    raw,df=load_prepare()
    train,valid,test=split_by_calendar(df)
    Xtr,ytr=train[FEATURES],train.low_csat
    Xv,yv=valid[FEATURES],valid.low_csat
    Xt,yt=test[FEATURES],test.low_csat
    # Select among models on validation average precision; the test set is reserved for final reporting.
    val_rows=[]; val_probs={}; fitted={}
    for name,est in models().items():
        est.fit(Xtr,ytr)
        p=est.predict_proba(Xv)[:,1]
        val_probs[name]=p; fitted[name]=est
        val_rows.append({"model":name,"validation_average_precision":average_precision_score(yv,p),"validation_roc_auc":roc_auc_score(yv,p)})
    val_table=pd.DataFrame(val_rows).sort_values("validation_average_precision",ascending=False)
    selected=val_table.iloc[0].model
    threshold=best_f2_threshold(yv,val_probs[selected]) if selected!="No-information baseline" else 0.5
    # Refit chosen estimator on all pre-test dates; keep threshold fixed from validation.
    full_train=pd.concat([train,valid],ignore_index=True)
    final=clone(models()[selected]).fit(full_train[FEATURES],full_train.low_csat)
    test_prob=final.predict_proba(Xt)[:,1]
    # Final report includes both the fixed 0.5 operating point and the validation-tuned F2 threshold.
    metric_rows=[]
    for tname,t in [("fixed_0.50",0.5),("validation_tuned_F2",threshold)]:
        vals=metric_values(yt.to_numpy(),test_prob,t); vals["operating_point"]=tname; metric_rows.append(vals)
    # Baseline performance at 0.5 threshold is included for context.
    base_prob=np.repeat(float(full_train.low_csat.mean()),len(test))
    baseline_metrics=metric_values(yt.to_numpy(),base_prob,0.5); baseline_metrics["operating_point"]="baseline_fixed_0.50"
    metrics=pd.DataFrame([baseline_metrics]+metric_rows)
    # Compute grouped permutation importance on a bounded random sample of the untouched test period.
    sample_n=min(4000,len(test)); sample_idx=np.random.default_rng(42).choice(len(test),sample_n,replace=False)
    perm=permutation_importance(final,Xt.iloc[sample_idx],yt.iloc[sample_idx],n_repeats=3,random_state=42,
                                scoring="average_precision",n_jobs=1)
    perm_s=pd.Series(perm.importances_mean,index=FEATURES)
    chart_set(raw,df,test,selected,final,test_prob,threshold,perm_s)
    hypotheses=hypothesis_tests(df)
    OUT.mkdir(exist_ok=True)
    val_table.to_csv(OUT/"validation_model_comparison.csv",index=False)
    metrics.to_csv(OUT/"test_metrics.csv",index=False)
    hypotheses.to_csv(OUT/"hypothesis_tests.csv",index=False)
    perm_s.sort_values(ascending=False).rename("average_precision_decrease").to_csv(OUT/"permutation_importance.csv")
    joblib.dump({"model":final,"feature_columns":FEATURES,"categorical_columns":CAT,"numeric_columns":NUM,
                 "positive_class":"CSAT Score <= 3","threshold_from_validation":threshold,
                 "training_cutoff":"2023-08-24","test_window":"2023-08-25 to 2023-08-31"},OUT/"flipkart_low_csat_model.joblib")
    summary={"source_rows":int(len(raw)),"analysis_rows":int(len(df)),"columns":int(raw.shape[1]),
             "duplicate_rows":int(raw.duplicated().sum()),"overall_missing_cells":int(raw.isna().sum().sum()),
             "issue_date_min":str(df.issue_dt.min()),"issue_date_max":str(df.issue_dt.max()),
             "survey_date_min":str(df.survey_dt.min().date()),"survey_date_max":str(df.survey_dt.max().date()),
             "low_csat_count":int(df.low_csat.sum()),"low_csat_rate":float(df.low_csat.mean()),
             "train_count":len(train),"validation_count":len(valid),"test_count":len(test),
             "train_window":[str(train.survey_dt.min().date()),str(train.survey_dt.max().date())],
             "validation_window":[str(valid.survey_dt.min().date()),str(valid.survey_dt.max().date())],
             "test_window":[str(test.survey_dt.min().date()),str(test.survey_dt.max().date())],
             "selected_model":selected,"validation_threshold_f2":threshold,
             "test_average_precision":float(average_precision_score(yt,test_prob)),
             "test_roc_auc":float(roc_auc_score(yt,test_prob)),
             "test_precision_at_threshold":float(precision_score(yt,test_prob>=threshold,zero_division=0)),
             "test_recall_at_threshold":float(recall_score(yt,test_prob>=threshold,zero_division=0)),
             "test_f2_at_threshold":float(fbeta_score(yt,test_prob>=threshold,beta=2,zero_division=0)),
             "response_timestamp_negative_rows":int((pd.to_datetime(df["issue_responded"],format="%d/%m/%Y %H:%M",errors="coerce") < df.issue_dt).sum()),
             "order_age_missing_or_invalid_share":float(df.order_age_missing.mean()),
             "remarks_missing_share":float(raw["Customer Remarks"].isna().mean()),
             "item_price_missing_share":float(raw["Item_price"].isna().mean())}
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2))
    print("\nValidation model comparison:\n",val_table.to_string(index=False))
    print("\nHoldout metrics:\n",metrics.to_string(index=False))
    print("\nHypothesis tests:\n",hypotheses.to_string(index=False))
    print(f"\nSaved 22 charts, report inputs, and model artifacts under {OUT}")


if __name__ == "__main__":
    main()
