# shap_ablation_cat.py
import os, numpy as np, pandas as pd, matplotlib.pyplot as plt
from datetime import datetime
from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from imblearn.under_sampling import RandomUnderSampler
from sklearn.metrics import roc_auc_score
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import StratifiedShuffleSplit
import shap
from tqdm import tqdm
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "2"

def task_type_from_env():
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvd and cvd != "-1":
        return ("GPU", "0")
    return ("CPU", None)

TASK_TYPE, GPU_DEVICES = task_type_from_env()
print(f"[device] task_type={TASK_TYPE} CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES','')}")

MODEL = "CATBOOST"  # "CATBOOST" # "LASSO"
WINDOW = "recent_None"
print(MODEL,WINDOW)

PARQUET = f"../integrated/MWC_full_wide_person_period_102325_{WINDOW}.parquet"
OUTCOME = "symp_burden" #"symp_burden"  # "ERorHosp"
ABLATION_NAME = "D+P+H+T"
KEEP_GROUPS = ("Demo", "PRO", "HOSP", "Treatment")
SEED, NSPLITS, UNDER_SAMP, TOPN, SUBK = 2025, 20, 0.1, 18, 10000

FEATURE_GROUPS = {
    "Demo": ("DEMO_",),
    "PRO": ("PRO",),
    "HOSP": ("ER_", "HOSP_"),
    "Treatment": (
        "Surgery_",
        "Rad_",
        "Chemo_",
        "Hormone_",
        "Immuno_",
        "Unspecified_",
        "Treatment_",
    ),
    "Lab": ("Lab_",),
}

PRETTY_NAME = {}

def _col_group(c):
    for g, pfx in FEATURE_GROUPS.items():
        if any(c.startswith(x) for x in pfx):
            return g
    return None

df = pd.read_parquet(PARQUET)
target = f"event_{OUTCOME}"
df = df.dropna(subset=[target]).copy()
df[target] = df[target].astype(int)
y = df[target].to_numpy()
groups = df["MRN"].to_numpy()

event_cols = [c for c in df.columns if c.startswith("event_")]
base_drop = set(["MRN"] + event_cols)
cols_keep = ["period"]
for c in df.columns:
    if c in base_drop or c == target or c == "period":
        continue
    g = _col_group(c)
    if g in KEEP_GROUPS:
        cols_keep.append(c)
X_all = df[cols_keep].copy()

cv = StratifiedGroupKFold(n_splits=NSPLITS, shuffle=True, random_state=SEED)
all_sv, all_X, all_base = [], [], []
all_y, all_mrn = [], []
oof_proba = np.zeros(len(df), dtype=float)
all_cols = None

for tr, te in tqdm(cv.split(X_all, y, groups), total=NSPLITS):
    X_tr, X_te = X_all.iloc[tr].copy(), X_all.iloc[te].copy()
    y_tr = y[tr]

    X_tr["period"] = X_tr["period"].astype(int)
    X_te["period"] = X_te["period"].astype(int)
    X_tr = pd.get_dummies(X_tr, columns=["period"], drop_first=False)
    X_te = pd.get_dummies(X_te, columns=["period"], drop_first=False)
    X_te = X_te[X_tr.columns]
    assert list(X_te.columns) == list(X_tr.columns), "X_te columns drifted vs X_tr"
    if all_cols is None:
        all_cols = list(X_tr.columns)
    else:
        assert list(X_tr.columns) == all_cols, "Train columns changed across folds"

    rus = RandomUnderSampler(sampling_strategy=UNDER_SAMP, random_state=SEED)
    X_res, y_res = rus.fit_resample(X_tr, y_tr)

    if MODEL == "CATBOOST":
        assert list(X_te.columns) == all_cols, "X_te columns drifted vs all_cols"
        assert X_te.shape[1] == len(all_cols), "X_te ncol != all_cols"
        X_res_np = X_res.to_numpy(dtype=np.float32, copy=False)
        X_te_np  = X_te.to_numpy(dtype=np.float32, copy=False)
        train_pool = Pool(X_res_np, y_res, feature_names=all_cols)
        test_pool  = Pool(X_te_np, feature_names=all_cols)

        cb_kwargs = dict(
            task_type=TASK_TYPE,
            loss_function="Logloss",
            eval_metric="PRAUC",
            random_seed=SEED,
            verbose=False,
            thread_count=4,
        )
        if TASK_TYPE == "GPU" and GPU_DEVICES is not None:
            cb_kwargs["devices"] = GPU_DEVICES

        model = CatBoostClassifier(**cb_kwargs)
        try:
            model.fit(train_pool)
        except Exception as e:
            msg = str(e).lower()
            if TASK_TYPE == "GPU" and ("out of memory" in msg or "cuda" in msg):
                cb_kwargs["task_type"] = "CPU"
                cb_kwargs.pop("devices", None)
                model = CatBoostClassifier(**cb_kwargs)
                model.fit(train_pool)
            else:
                raise
        proba = model.predict_proba(test_pool)[:, 1]
        sv_full = model.get_feature_importance(test_pool, type="ShapValues")
        assert sv_full.shape[0] == proba.shape[0] == X_te.shape[0], "Mismatch: SHAP/proba/X_te rows"
        base = sv_full[:, -1].astype(np.float64)
        sv = sv_full[:, :-1].astype(np.float64)

        all_y.append(y[te])
        all_mrn.append(df.iloc[te]["MRN"].to_numpy())

    else:  # LASSO
        model = LogisticRegression(
            penalty="l1", solver="liblinear", C=0.1, max_iter=1000, random_state=SEED
        )
        model.fit(X_res, y_res)
        proba = model.predict_proba(X_te)[:, 1]


        k_te = min(SUBK, len(X_te))
        y_te = y[te]
        if k_te < len(X_te) and len(np.unique(y_te)) > 1:
            sss = StratifiedShuffleSplit(n_splits=1, test_size=k_te, random_state=SEED)
            _, test_pos = next(sss.split(np.zeros((len(X_te), 1)), y_te))
            idx_te = test_pos
        else:
            rng = np.random.default_rng(SEED)
            idx_te = rng.choice(len(X_te), size=k_te, replace=False)

        bg_n = min(1000, len(X_tr))
        bg = shap.sample(X_tr, bg_n, random_state=SEED)

        expl = shap.LinearExplainer(model, bg, link=shap.links.logit)
        E = np.array(expl.expected_value)
        ev = E.item() if E.ndim == 0 else (E[1] if E.size > 1 else E[0])

        sv = expl(X_te.iloc[idx_te]).values.astype(np.float64)
        base = np.full(len(idx_te), ev, dtype=np.float64)
        X_to_append = X_te.iloc[idx_te].reset_index(drop=True)

        all_y.append(y_te[idx_te])
        all_mrn.append(df.iloc[te]["MRN"].to_numpy()[idx_te])
        y_sub = y_te[idx_te]
        print(f"[LASSO SHAP] n={len(idx_te)}, +={y_sub.sum()} ({y_sub.mean():.2%}), -={len(idx_te)-y_sub.sum()}")

    oof_proba[te] = proba
    all_sv.append(sv)
    X_to_append = X_to_append if MODEL == "LASSO" else X_te.reset_index(drop=True)
    all_X.append(X_to_append)
    all_base.append(base)

Xtest = pd.concat(all_X, axis=0).reset_index(drop=True)
Xtest_np = Xtest.to_numpy(dtype=np.float64, copy=False)

SV = np.asarray(np.vstack(all_sv), dtype=np.float64)
BASE = np.asarray(np.concatenate(all_base), dtype=np.float64)
Ytest   = np.concatenate(all_y)
MRNtest = np.concatenate(all_mrn)

assert SV.shape[0] == Xtest.shape[0] == BASE.shape[0] == Ytest.shape[0]
assert SV.shape[1] == Xtest.shape[1], "SV features != Xtest features"
assert list(Xtest.columns) == all_cols, "Xtest columns differ from all_cols"

feat_groups = [(_col_group(c) or "Other") for c in all_cols]
mean_abs = np.abs(SV).mean(axis=0)
mean_signed = SV.mean(axis=0)
pos_frac = (SV > 0).mean(axis=0)

imp = (
    pd.DataFrame(
        {
            "model": MODEL,
            "outcome": OUTCOME,
            "ablation": ABLATION_NAME,
            "window": WINDOW,
            "feature": all_cols,
            "group": feat_groups,
            "mean_abs_shap": mean_abs,
            "mean_shap": mean_signed,
            "pos_frac": pos_frac,
        }
    )
    .sort_values("mean_abs_shap", ascending=False)
    .assign(rank=lambda d: np.arange(1, len(d) + 1))
)

os.makedirs("results_shap_251214_165105_6dd73827", exist_ok=True)
ts = datetime.now().strftime("%m%d%y_%H%M%S")
imp.to_csv(
    f"results_shap_251214_165105_6dd73827/shap_summary_{MODEL}_{OUTCOME}_{ABLATION_NAME}_{WINDOW}_{ts}.csv", index=False
)

period_cols = [c for c in all_cols if c.startswith("period_")]
period_idx  = [all_cols.index(c) for c in period_cols]
period_mat = Xtest_np[:, period_idx]
month_idx  = period_mat.argmax(axis=1)
month_vals = np.array(
    [int(period_cols[j].split("_")[1]) for j in month_idx], dtype=int
)

feat_mask   = ~pd.Series(all_cols).str.startswith("period_")
feat_cols   = np.array(all_cols)[feat_mask]
feat_groups = [(_col_group(c) or "Other") for c in feat_cols]
pretty_feat = [c for c in feat_cols]
SV_feat     = SV[:, feat_mask]

rows = []
for j, (feat, grp, pretty) in enumerate(zip(feat_cols, feat_groups, pretty_feat)):
    sv_j = SV_feat[:, j]
    df_tmp = pd.DataFrame({
        "month": month_vals,
        "sv": sv_j,
        "event": Ytest.astype(int),
    })

    agg = (
        df_tmp
        .groupby(["month", "event"], sort=True)["sv"]
        .agg(
            mean_shap      = "mean",
            sd_shap        = "std",
            mean_abs_shap  = lambda x: np.mean(np.abs(x)),
            pos_frac       = lambda x: np.mean(x > 0),
            n              = "count",
        )
        .reset_index()
    )

    agg = agg.assign(
        model          = MODEL,
        outcome        = OUTCOME,
        ablation       = ABLATION_NAME,
        window         = WINDOW,
        feature        = feat,
        feature_pretty = pretty,
        group          = str(grp),
    )

    rows.append(agg)

evolving = pd.concat(rows, axis=0, ignore_index=True)

evolving.to_csv(
    f"results_shap_251214_165105_6dd73827/shap_evolving_{MODEL}_{OUTCOME}_{ABLATION_NAME}_{WINDOW}_{ts}.csv",
    index=False,
)
