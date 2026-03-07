from collections import Counter
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from itertools import combinations

# from xgboost import XGBClassifier
from catboost import CatBoostClassifier, Pool

# from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from imblearn.over_sampling import RandomOverSampler
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import precision_recall_curve, roc_auc_score, classification_report
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import RandomOverSampler
from sklearn.metrics import precision_recall_curve, average_precision_score
from sklearn.metrics import (
    roc_auc_score,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
)
from pprint import pprint
from tqdm import tqdm
from datetime import datetime
import uuid
import subprocess
import shutil

def task_type_from_env():
    """
    If CUDA_VISIBLE_DEVICES is set (and not -1), assume we should use GPU.
    Otherwise use CPU.
    """
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvd and cvd != "-1":
        return ("GPU", "0")  # within the process, the visible GPU is device 0
    return ("CPU", None)

tmstmp = datetime.now().strftime("%Y%m%d")
# RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
timestamp = tmstmp
# RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
RUN_ID = None
RUN_DIR = None
OOF_DIR = None
PR_DIR = None
timestamp = datetime.now().strftime("%Y%m%d")

# import os
# # make only GPU 0 visible
# os.environ["CUDA_VISIBLE_DEVICES"] = "1"


# person_period_df = pd.read_parquet(
#     # f"../integrated/MWC_full_wide_person_period_092925.parquet"
#     # f"../integrated/MWC_full_wide_person_period_100325.parquet"
#     # f"../integrated/MWC_full_wide_person_period_100625.parquet",
#     # f"../integrated/MWC_full_wide_person_period_100825.parquet",
#     # f"../integrated/MWC_full_wide_person_period_101325.parquet"
#     # f"../integrated/MWC_full_wide_person_period_101625.parquet",
#     # f"../integrated/MWC_full_wide_person_period_102325.parquet",
#     f"../integrated/MWC_full_wide_person_period_102325_sliding_2.parquet",
#     f"../integrated/MWC_full_wide_person_period_102325_sliding_4.parquet",
#     f"../integrated/MWC_full_wide_person_period_102325_sliding_6.parquet",
#     f"../integrated/MWC_full_wide_person_period_102325_sliding_12.parquet",
#     f"../integrated/MWC_full_wide_person_period_102325_expanding_None.parquet",
# )
# PERSON_PERIOD_FILES = [
#     # "../integrated/MWC_full_wide_person_period_102325_sliding_2.parquet",
#     # "../integrated/MWC_full_wide_person_period_102325_sliding_4.parquet", ##
#     # "../integrated/MWC_full_wide_person_period_102325_sliding_6.parquet",
#     # "../integrated/MWC_full_wide_person_period_102325_sliding_12.parquet", ##
#     # "../integrated/MWC_full_wide_person_period_102325_expanding_None.parquet", ##
#     # "../integrated/MWC_full_wide_person_period_102325_frozen_None.parquet", ##
#     # "../integrated/MWC_full_wide_person_period_102325_recent_None.parquet", ##
# ]
# print(PERSON_PERIOD_FILES)
# print(len(person_period_df["MRN"].unique()))

FEATURE_GROUPS = {
    "Demo": ("DEMO_",),
    # "BPA": ("PRO_BPA_",),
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


def _col_group(col):
    for g, prefixes in FEATURE_GROUPS.items():
        if any(col.startswith(pfx) for pfx in prefixes):
            return g
    raise ValueError("ok")
    return None


def _group_columns(
    cols, keep_groups=("Demo", "PRO", "HOSP", "Treatment"), exclude=("period",)
):
    groups = {g: [] for g in keep_groups}
    passthrough = []
    for c in cols:
        if c.startswith("period_"):
            passthrough.append(c)
            continue
        g = _col_group(c)
        if g in keep_groups:
            groups[g].append(c)
    return groups, passthrough


def _fit_transform_group_pca(
    X_train, X_test, groups_dict, var_target=0.6, scale=True, seed=42
):
    """
    Fit PCA per group on X_train[group_cols], transform both train/test,
    and return concatenated DataFrames with columns named <group>_PC1, ...
    For groups with 0/1 column, pass-through (no PCA).
    """
    rng = np.random.RandomState(seed)
    out_train, out_test = [], []
    for g, cols in groups_dict.items():
        if len(cols) == 0:
            continue
        Gtr = X_train[cols].astype(float).copy()
        Gte = X_test[cols].astype(float).copy()

        if len(cols) == 1:
            raise ValueError("ok")
            # # no PCA useful; just keep as-is but rename for clarity
            # cname = f"{g}_PC1"  # treat as “PC1”
            # out_train.append(Gtr.rename(columns={cols[0]: cname})[[cname]])
            # out_test.append(Gte.rename(columns={cols[0]: cname})[[cname]])
            # continue

        if scale:
            scaler = StandardScaler()
            Gtr = scaler.fit_transform(Gtr)
            Gte = scaler.transform(Gte)

        # choose n_components by variance target
        pca_full = PCA(svd_solver="full", random_state=seed)
        pca_full.fit(Gtr)
        cum_variance = np.cumsum(pca_full.explained_variance_ratio_)
        final_n = (cum_variance >= 0.4).argmax() + 1
        # n_comp = int((cum >= var_target).argmin() + 1) if (cum >= var_target).any() else len(cols)

        pca = PCA(n_components=final_n, svd_solver="full", random_state=seed)
        Gtr_pc = pca.fit_transform(Gtr)
        Gte_pc = pca.transform(Gte)

        pc_cols = [f"{g}_PC{i+1}" for i in range(final_n)]
        out_train.append(pd.DataFrame(Gtr_pc, index=X_train.index, columns=pc_cols))
        out_test.append(pd.DataFrame(Gte_pc, index=X_test.index, columns=pc_cols))

    # concat all group PCs
    Xtr_pca = (
        pd.concat(out_train, axis=1) if out_train else pd.DataFrame(index=X_train.index)
    )
    Xte_pca = (
        pd.concat(out_test, axis=1) if out_test else pd.DataFrame(index=X_test.index)
    )

    return Xtr_pca, Xte_pca


# def _bootstrap_metrics(y_true, y_proba, n_boot=1000, seed=42, threshold=0.5):
#     rng = np.random.default_rng(seed)
#     n = len(y_true)
#     aucs, precs, recs, f1s = [], [], [], []
#     y_true = np.asarray(y_true)
#     y_proba = np.asarray(y_proba)
#     for _ in tqdm(range(n_boot), total=n_boot):
#         idx = rng.integers(0, n, size=n)
#         yt = y_true[idx]
#         yp = y_proba[idx]
#         # AUC can fail if only one class present in resample; skip those
#         try:
#             aucs.append(roc_auc_score(yt, yp))
#         except ValueError:
#             continue
#         yhat = (yp >= threshold).astype(int)
#         # For precision/recall/F1, handle edge cases (no positives predicted)
#         precs.append(precision_score(yt, yhat))
#         recs.append(recall_score(yt, yhat))
#         f1s.append(f1_score(yt, yhat))

    def stats(arr):
        arr = np.array(arr)
        return {
            "mean": float(arr.mean()),
            "ci95": (float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))),
            "n_boot": int(len(arr)),
        }

    return {
        "auc": stats(aucs),
        "precision": stats(precs),
        "recall": stats(recs),
        "f1": stats(f1s),
    }


def _pr_table(y_true, y_proba, label="model"):
    """Return a DataFrame with precision, recall, threshold, and label."""
    p, r, t = precision_recall_curve(y_true, y_proba)
    # precision/recall have length len(t)+1; align by dropping the last point
    df_pr = pd.DataFrame(
        {"precision": p[:-1], "recall": r[:-1], "threshold": t, "label": label}
    )
    df_pr["prevalence"] = float(np.mean(y_true))  # useful baseline line
    df_pr["avg_precision"] = average_precision_score(y_true, y_proba)
    return df_pr


def _bootstrap_pr(
    y_true, y_proba, n_boot=1000, seed=42, n_grid=201, ci=(2.5, 97.5), label="model",
    compute_auc=True,
):
    """
    Returns a DataFrame with columns:
      recall, precision_mean, precision_lo, precision_hi, label,
      prevalence, ap_mean, ap_lo, ap_hi
    If compute_auc=True, also adds:
      auc_mean, auc_lo, auc_hi
    """
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    n = len(y_true)
    prevalence = float(np.mean(y_true))

    rgrid = np.linspace(0, 1, n_grid)

    P = []   # precision curves on the common grid
    AP = []  # average precision per bootstrap
    AUC = []

    for _ in tqdm(range(n_boot), total=n_boot, disable=False):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_proba[idx]

        if yt.min() == yt.max():
            continue

        p, r, _ = precision_recall_curve(yt, yp, pos_label=1)
        order = np.argsort(r, kind="mergesort")
        r_sorted = r[order]
        p_sorted = p[order]
        p_sorted = np.maximum.accumulate(p_sorted[::-1])[::-1]

        idx_r = np.searchsorted(r_sorted, rgrid, side="left")
        idx_r[idx_r >= len(p_sorted)] = len(p_sorted) - 1
        p_at_grid = p_sorted[idx_r]
        P.append(p_at_grid)

        AP.append(average_precision_score(yt, yp))

        if compute_auc:
            # try/except in case a resample is degenerate,
            # though we already checked yt.min()!=yt.max()
            AUC.append(roc_auc_score(yt, yp))
            # try:
            #     AUC.append(roc_auc_score(yt, yp))
            # except ValueError:
            #     pass

    P = np.array(P)
    AP = np.array(AP)
    if P.size == 0:
        raise RuntimeError(
            "All bootstrap samples were degenerate (only one class). Try increasing n_boot."
        )

    p_mean = P.mean(axis=0)
    p_lo = np.percentile(P, ci[0], axis=0)
    p_hi = np.percentile(P, ci[1], axis=0)

    ap_mean = float(AP.mean())
    ap_lo = float(np.percentile(AP, ci[0]))
    ap_hi = float(np.percentile(AP, ci[1]))

    df = pd.DataFrame(
        {
            "recall": rgrid,
            "precision_mean": p_mean,
            "precision_lo": p_lo,
            "precision_hi": p_hi,
            "label": label,
        }
    )
    df["prevalence"] = prevalence
    df["ap_mean"] = ap_mean
    df["ap_lo"] = ap_lo
    df["ap_hi"] = ap_hi

    if compute_auc and len(AUC) > 0:
        AUC = np.array(AUC)
        df["auc_mean"] = float(AUC.mean())
        df["auc_lo"] = float(np.percentile(AUC, ci[0]))
        df["auc_hi"] = float(np.percentile(AUC, ci[1]))
    else:
        raise ValueError('ok')
        # keep columns consistent (optional)
        df["auc_mean"] = np.nan
        df["auc_lo"] = np.nan
        df["auc_hi"] = np.nan

    return df


def _random_baseline_band(prevalence, n_grid=201, label="random"):
    """Flat baseline: precision = prevalence, no uncertainty (lo=hi=mean)."""
    rgrid = np.linspace(0, 1, n_grid)
    return pd.DataFrame(
        {
            "recall": rgrid,
            "precision_mean": np.full(n_grid, prevalence),
            "precision_lo": np.full(n_grid, prevalence),
            "precision_hi": np.full(n_grid, prevalence),
            "label": f"{label} (AP={prevalence:.3f})",
            "prevalence": prevalence,
            "ap_mean": prevalence,
            "ap_lo": prevalence,
            "ap_hi": prevalence,
        }
    )


def run_multi_outcome_testbed(
    person_period_df,
    outcome_names,
    n_splits=10,
    n_boot=1000,
    seed=42,
    keep_groups=("Demo", "PRO", "HOSP", "Treatment"),
    ablation_name="base",
    model_name=None,
    dataset_name=None,
    fast=False,
    sampling_strategy=0.1,
    balance_mode="undersample",
    lasso_C=0.1
):
    print(keep_groups)
    results = {}

    for outcome in outcome_names:
        print(f"\n{'='*20} Processing Outcome: {outcome} {'='*20}")
        target_col = f"event_{outcome}"

        # df_current = person_period_df[[c for c in person_period_df if "DEMO" not in c]].copy()
        df_current = person_period_df.copy()
        # df_current = df_current[[c for c in person_period_df.columns
        #                          if "Lab" not in c and "BPA" not in c and "Unspecified_" not in c]]

        # drop rows where the patient was not at risk for THIS outcome
        # drop rows where this outcome is NA (e.g., horizon window not fully observed)
        df_current = df_current.dropna(subset=[target_col]).copy()
        df_current[target_col] = df_current[target_col].astype(int)
        df_current = df_current.sort_values(["MRN", "period"]).reset_index(drop=True)
        y = df_current[target_col].to_numpy()
        print(f"prevalence={float(np.mean(y)):.3f}")

        # --- NEW: build feature set by group ---
        event_cols_to_drop = [
            o for o in df_current.columns if o.startswith("event_")
        ]  # outcome_names]
        # event_cols_to_drop = [o for o in outcome_names if o.startswith("event_")]#outcome_names]
        print(event_cols_to_drop)
        base_drop = set(["MRN"] + event_cols_to_drop)

        cols_keep = ["period"]
        for c in df_current.columns:
            if c in base_drop or c == target_col or c == "period":
                continue
            g = _col_group(c)
            if g is not None and g in keep_groups:
                cols_keep.append(c)

        # Features are everything except patient ID and ALL event columns
        # event_cols_to_drop = [f"event_{o}" for o in outcome_names]
        # X = df_current.drop(columns=["MRN"] + event_cols_to_drop)
        X = df_current[cols_keep]
        print(
            f"Data prepared for {outcome}. Shape: {X.shape}. Event rate: {y.mean():.2%}"
        )
        assert not len([c for c in cols_keep if "event_" in c])

        # --- 10-fold patient-level CV (stratified by y, grouped by MRN) ---
        groups = df_current["MRN"].values
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)

        oof_proba = np.zeros(len(df_current), dtype=float)
        oof_pred = np.zeros(len(df_current), dtype=int)

        fold_id = 0
        for train_idx, test_idx in tqdm(cv.split(X, y, groups), total=n_splits, disable=False):
            fold_id += 1
            X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
            y_train, y_test = y[train_idx], y[test_idx]
            print(X_train.shape, X_test.shape, y_train.shape)
            # Keep period for routing; do not model on it.
            train_period = X_train["period"].astype(int).to_numpy()
            test_period = X_test["period"].astype(int).to_numpy()

            # X_train = X_train.drop(columns=["period"])
            # X_test = X_test.drop(columns=["period"])
            X_train["period"] = X_train["period"].astype(int)
            X_test["period"] = X_test["period"].astype(int)
            X_train = pd.get_dummies(X_train, columns=["period"], drop_first=False)
            X_test = pd.get_dummies(X_test, columns=["period"], drop_first=False)
            X_test = X_test[X_train.columns]

            # ros = RandomUnderSampler(
            #     sampling_strategy=0.1, random_state = seed
            # )  # RandomOverSampler(sampling_strategy=0.5)  # 0.1 best
            # X_res, y_res = ros.fit_resample(X_train.to_numpy(dtype=np.float32, copy=False), y_train)
            # X_res, y_res = ros.fit_resample(X_train, y_train)
            # print(f"Resampled dataset shape {Counter(y_res)} {np.mean(y_res):.2%}")
            # --- Class imbalance handling (parameterized for sensitivity analysis) ---
            if balance_mode == "undersample":
                rus = RandomUnderSampler(
                    sampling_strategy=sampling_strategy, random_state=seed
                )
                X_res, y_res = rus.fit_resample(X_train, y_train)
                sample_weight = None
                print(f"Undersampled to {sampling_strategy}: {Counter(y_res)} {np.mean(y_res):.2%}")
            elif balance_mode == "class_weight":
                # No resampling; pass balanced weights to the model instead
                X_res, y_res = X_train.copy(), y_train.copy()
                sample_weight = compute_sample_weight("balanced", y_res)
                print(f"Class-weight balanced (no resampling): {Counter(y_res)} {np.mean(y_res):.2%}")
            elif balance_mode == "none":
                # No resampling, no reweighting — raw imbalanced data
                X_res, y_res = X_train.copy(), y_train.copy()
                sample_weight = None
                print(f"No rebalancing: {Counter(y_res)} {np.mean(y_res):.2%}")
            else:
                raise ValueError(f"Unknown balance_mode: {balance_mode}")

            # groups_dict, passthrough = _group_columns(
            #     X_res.columns, keep_groups=("Demo","PRO","HOSP","Treatment"), exclude=("period",)
            # )
            # Xtr_pca, Xte_pca = _fit_transform_group_pca(
            #     X_res, X_test, groups_dict, var_target=0.9, scale=True, seed=seed
            # )

            # re-attach passthrough columns (only 'period' here)
            # X_train = pd.concat([Xtr_pca, X_res[passthrough]], axis=1)
            # X_test  = pd.concat([Xte_pca, X_test[passthrough]], axis=1)
            X_train = X_res.copy()
            # import IPython
            # IPython.embed()
            # exit()

            # # --- 1. Create a validation set from the training fold ---
            # # We stratify to maintain the event ratio in both sub-sets
            # # X_train_sub, X_val, y_train_sub, y_val = train_test_split(
            # #     X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
            # # )
            # X_train_sub = X_train
            # y_train_sub = y_train
            # scaler = StandardScaler()
            # X_train_sub["period"] = X_train_sub["period"].astype(float)
            # # X_val["period"] = X_val["period"].astype(float)
            # X_test["period"] = X_test["period"].astype(float)
            # X_train_sub.loc[:, "period"] = scaler.fit_transform(X_train_sub[["period"]])
            # # X_val.loc[:, "period"] = scaler.transform(X_val[["period"]])
            # X_test.loc[:, "period"] = scaler.transform(X_test[["period"]])

            if model_name == "CATBOOST":
                if sample_weight is not None:
                    train_pool = Pool(X_train.to_numpy(dtype=np.float32, copy=False), y_res,
                                      weight=sample_weight)
                else:
                    train_pool = Pool(X_train.to_numpy(dtype=np.float32, copy=False), y_res)

                cb_kwargs = dict(
                    task_type=TASK_TYPE,
                    loss_function="Logloss",
                    eval_metric="PRAUC",
                    random_seed=seed,
                    verbose=False,
                    thread_count=4
                )
                # only set devices for GPU mode
                if TASK_TYPE == "GPU" and GPU_DEVICES is not None:
                    cb_kwargs["devices"] = GPU_DEVICES  # usually "0"

                model = CatBoostClassifier(**cb_kwargs)
                # model = CatBoostClassifier(
                #     task_type="CPU",
                #     # iterations=800,            # tune
                #     # learning_rate=0.05,        # tune
                #     # depth=6,                   # tune
                #     loss_function="Logloss",
                #     eval_metric="PRAUC",  # "PRAUC",       # more informative for imbalance
                #     # auto_class_weights="Balanced",  # or use class_weights=[1.0, w]
                #     random_seed=seed,
                #     verbose=False,
                # )
                try:
                    model.fit(train_pool)
                except Exception as e:
                    msg = str(e).lower()
                    if TASK_TYPE == "GPU" and ("out of memory" in msg or "cuda" in msg):
                        # fallback to CPU
                        cb_kwargs["task_type"] = "CPU"
                        cb_kwargs.pop("devices", None)
                        model = CatBoostClassifier(**cb_kwargs)
                        model.fit(train_pool)
                    else:
                        raise
            elif model_name == "LASSO":
                model = LogisticRegression(
                    # class_weight="balanced",
                    penalty="l1",
                    solver="liblinear",
                    C=lasso_C,
                    max_iter=1000,
                    random_state=seed,
                    # n_jobs=-1,
                )
                if sample_weight is not None:
                    model.fit(X_train, y_res, sample_weight=sample_weight)
                else:
                    model.fit(X_train, y_res)
            elif model_name == "RIDGE":
                model = LogisticRegression(
                    # class_weight="balanced",
                    penalty="l2",
                    solver="liblinear",
                    C=0.1,
                    max_iter=1000,
                    random_state=seed,
                    # n_jobs=-1,
                )
                model.fit(X_train, y_res)
            else:
                raise ValueError("ok")
            # model.fit(train_pool)
            # model.fit(X_train, y_res)
            y_proba_test = model.predict_proba(
                X_test.to_numpy(dtype=np.float32, copy=False)
            )[:, 1]
            y_hat_test = (y_proba_test >= 0.5).astype(int)
            oof_proba[test_idx] = y_proba_test
            oof_pred[test_idx] = y_hat_test

            # Fit a separate logistic regression per period present in the training fold
            # period_models = {}

            # for p in np.unique(train_period):
            #     mask_p = train_period == p
            #     Xp = X_train.loc[mask_p]
            #     yp = y_train[mask_p]
            #     # Skip empty/degenerate subsets
            #     if Xp.shape[0] == 0 or len(np.unique(yp)) < 2:
            #         raise ValueError("ok")
            #     # X_tr, X_val, y_tr, y_val = train_test_split(
            #     #     Xp, yp, test_size=0.05, random_state=seed, stratify=yp
            #     # )

            #     # Resample *within* this period
            #     # ros = RandomUnderSampler(random_state=42, sampling_strategy=0.8)
            #     # ros = RandomOverSampler(sampling_strategy=0.1)  # 0.1 best
            #     # X_res, y_res = ros.fit_resample(Xp, yp)
            #     # Xp_res, yp_res = rus.fit_resample(Xp, yp)
            #     # print("Resampled dataset shape %s" % Counter(y_res))
            #     print("Resampled dataset shape %s" % Counter(yp))
            #     # w = compute_sample_weight(class_weight={0:1.0, 1:20.0}, y=yp)  # <-- tune 20.0
            #     # model_p = LogisticRegression(
            #     #     # class_weight={0:1.0, 1:20.0},
            #     #     # C=0.5,
            #     #     max_iter=1000,
            #     #     random_state=seed,
            #     #     n_jobs=-1,
            #     # )
            #     # model_p = SVC(kernel='linear', C=0.1,probability=True)
            #     # model_p.fit(X_res, y_res)
            #     model_p = CatBoostClassifier(
            #         # iterations=800,            # tune
            #         # learning_rate=0.05,        # tune
            #         # depth=6,                   # tune
            #         loss_function="Logloss",
            #         eval_metric="Precision",#"PRAUC",       # more informative for imbalance
            #         auto_class_weights="Balanced",  # or use class_weights=[1.0, w]
            #         random_seed=seed,
            #         verbose=False
            #     )
            #     model_p.fit(Xp, yp)
            #     # model_p.fit(X_tr, y_tr,
            #     #             eval_set=(X_val, y_val),
            #     #             use_best_model=True,
            #     #             early_stopping_rounds=500
            #     #             )
            #     period_models[p] = model_p

            # # Predict on test fold by routing rows to their period-specific model
            # y_proba_test = np.zeros(len(X_test), dtype=float)

            # for p in np.unique(test_period):
            #     mask_p_test = test_period == p
            #     Xp_test = X_test.loc[mask_p_test]
            #     assert p in period_models
            #     y_proba_test[mask_p_test] = period_models[p].predict_proba(Xp_test)[:, 1]

            # y_hat_test = (y_proba_test >= 0.5).astype(int)
            # oof_proba[test_idx] = y_proba_test
            # oof_pred[test_idx] = y_hat_test

            # rus = RandomUnderSampler(random_state=42,sampling_strategy=0.6)
            # # # rus = RandomOverSampler()
            # X_res, y_res = rus.fit_resample(X_train_sub, y_train_sub)
            # print('Resampled dataset shape %s' % Counter(y_res))
            # X_res = X_train_sub
            # y_res = y_train_sub

            # pca = PCA(n_components=100, svd_solver='full')
            # pca.fit(X_res)
            # cum_variance = np.cumsum(pca.explained_variance_ratio_)
            # final_n = (cum_variance >= 0.8).argmax() + 1
            # print(final_n)
            # pca = PCA(n_components=final_n, svd_solver='full')
            # X_res = pca.fit_transform(X_res)
            # X_test = pca.transform(X_test)
            # model = LogisticRegression(
            #     # class_weight="balanced",
            #     # C=0.1,
            #     max_iter=1000,
            #     random_state=seed,
            #     n_jobs=-1,
            # )
            # y_train_counts = pd.Series(y_train_sub).value_counts()
            # scale_pos_weight = y_train_counts[0] / y_train_counts[1]
            # model = XGBClassifier(
            #     eval_metric='logloss',
            #     scale_pos_weight=scale_pos_weight, # Use this instead of resampling
            #     random_state=42,
            #     n_jobs=-1,
            # )
            # # model = XGBClassifier(eval_metric='logloss',random_state=42)
            # model.fit(X_res, y_res)

            # y_val_proba = model.predict_proba(X_val)[:, 1]
            # precision, recall, thresholds = precision_recall_curve(y_val, y_val_proba)
            # f1_scores = 2 * (precision * recall) / (precision + recall + 1e-9)
            # optimal_threshold = thresholds[np.argmax(f1_scores)]
            # print(f"Fold {fold_id}: Optimal threshold found: {optimal_threshold:.3f}")

            # y_proba_test = model.predict_proba(X_test)[:, 1]
            # y_hat_test = (y_proba_test >= 0.5).astype(int)
            # oof_proba[test_idx] = y_proba_test
            # oof_pred[test_idx] = y_hat_test

        # =======================
        # OOF reproducibility diagnostics
        # =======================
        # --- Save OOF predictions for paired bootstrap later ---
        oof_df = pd.DataFrame({
            "MRN": df_current["MRN"].values,
            "period": df_current["period"].astype(int).values,
            "y_true": y.astype(int),
            "y_proba": oof_proba.astype(float),
        })
        oof_df["outcome"] = outcome
        oof_df["ablation"] = ablation_name
        oof_df["model"] = model_name
        oof_df["dataset"] = dataset_name
        oof_df["sampling_strategy"] = sampling_strategy
        oof_df["balance_mode"] = balance_mode
        oof_df["lasso_C"] = lasso_C

        os.makedirs("results_new/oof", exist_ok=True)
        balance_tag = f"{balance_mode}_{sampling_strategy}" if balance_mode == "undersample" else balance_mode
        #oof_path = os.path.join(OOF_DIR, f"oof_{outcome}_{model_name}_{dataset_name}_{timestamp}.csv")
        # oof_path = os.path.join(OOF_DIR, f"oof_{outcome}_{model_name}_{dataset_name}_{balance_tag}_{timestamp}.csv")
        C_tag = f"_C{lasso_C}" if model_name == "LASSO" else ""
        oof_path = os.path.join(OOF_DIR, f"oof_{outcome}_{model_name}_{dataset_name}_{balance_tag}{C_tag}_{timestamp}.csv")
        assert RUN_ID is not None
        assert OOF_DIR is not None
        write_header = not os.path.exists(oof_path)
        oof_df["run_id"] = RUN_ID
        oof_df.to_csv(oof_path, index=False, mode="a", header=write_header)
        if fast:
            # stop here for speed
            continue

        # --- Evaluate OOF predictions ---
        roc_auc = roc_auc_score(y, oof_proba)
        avg_precision = average_precision_score(y, oof_proba)
        report_str = classification_report(y, oof_pred)
        print(f"{dataset_name} {model_name} {ablation_name}")
        print(f"\nOOF ROC AUC Score for {outcome}: {roc_auc:.3f}")
        print(f"OOF Average Precision (AP) for {outcome}: {avg_precision:.3f}")
        print(report_str)

        # ========= OVERALL PR BOOTSTRAP =========
        y_pr = y.copy()
        proba_pr = oof_proba.copy()

        auprc = average_precision_score(y_pr, proba_pr)
        pr_boot_df = _bootstrap_pr(
            y_true=y_pr,
            y_proba=proba_pr,
            n_boot=n_boot,
            seed=seed,
            n_grid=201,
            label=f"{ablation_name} (AP={auprc:.3f})",
        )

        baseline_df = _random_baseline_band(prevalence=float(np.mean(y_pr)), n_grid=201)
        pr_boot_all = pd.concat([pr_boot_df, baseline_df], ignore_index=True)
        pr_boot_all["ablation"] = ablation_name
        pr_boot_all["level"] = "overall"
        pr_boot_all["period"] = np.nan

        # per-period precision/recall/F1 using OOF predictions
        period_arr = df_current["period"].astype(int).to_numpy()
        per_period_rows = []
        pp_pr_frames = []
        for p in np.sort(np.unique(period_arr)):
            m = period_arr == p
            n = int(m.sum())
            if n == 0:
                continue
            yt = y[m]
            yp = oof_pred[m]  # thresholded OOF preds
            yhat_bin = oof_pred[m]  # for P/R/F1 (thresholded)
            yp_prob = oof_proba[m]  # for PR curves/bootstraps

            # skip degenerate periods (only one class)
            # if len(yt) == 0 or np.min(yt) == np.max(yt):
            #     continue
            # ap_p = average_precision_score(yt, yp)
            # robust to edge cases (no positives predicted / only one class present)
            prec = precision_score(yt, yhat_bin, zero_division=0)
            rec = recall_score(yt, yhat_bin, zero_division=0)
            f1 = f1_score(yt, yhat_bin, zero_division=0)
            prev = float(yt.mean())

            per_period_rows.append(
                {
                    "period": int(p),
                    "support": n,
                    "prevalence": prev,
                    "precision": float(prec),
                    "recall": float(rec),
                    "f1": float(f1),
                }
            )

            # PR bootstrap per period (use probabilities, not hard preds)
            # Skip if degenerate (only one class)
            if yt.min() != yt.max():
                ap_p = average_precision_score(yt, yp_prob)
                pr_p = _bootstrap_pr(
                    y_true=yt,
                    y_proba=yp_prob,
                    n_boot=n_boot,
                    seed=seed,
                    n_grid=201,
                    # label=f"{ablation_name} (period={p}, AP={ap_p:.3f})",
                    label=f"{ablation_name} (AP={ap_p:.3f})",
                )
                pr_p["ablation"] = ablation_name
                pr_p["level"] = "per-period"
                pr_p["period"] = int(p)
                pp_pr_frames.append(pr_p)

        per_period_df = pd.DataFrame(per_period_rows).sort_values("period")
        print("\nPer-period precision/recall/F1")
        print(per_period_df.to_string(index=False))
        # continue

        per_period_pr = pd.concat(pp_pr_frames, ignore_index=True)
        # Merge overall and per-period bands into one table for saving/plotting
        pr_boot_all_full = pd.concat([pr_boot_all, per_period_pr], ignore_index=True)
        pr_boot_all_full["dataset"] = dataset_name

        # os.makedirs("results", exist_ok=True)
        # overall + per-period PR bands (one file per outcome/model)
        out_csv = os.path.join(PR_DIR, f"pr_boot_{outcome}_{model_name}_{dataset_name}_{timestamp}.csv")
        write_header = not os.path.exists(out_csv)
        pr_boot_all_full["run_id"] = RUN_ID
        pr_boot_all_full.to_csv(out_csv, index=False, mode="a", header=write_header)

        # per-period classification metrics table
        # per_metrics_csv = f"results/per_period_metrics_{outcome}_{model_name}_{ablation_name}_{timestamp}.csv"
        # per_period_df.to_csv(per_metrics_csv, index=False)

        results[outcome] = {
            "oof_auc": roc_auc,
            "oof_proba": oof_proba,
            "oof_pred": oof_pred,
            "oof_y": y,
            "keep_groups": keep_groups,
            "pr_boot_dict": pr_boot_all_full.to_dict(orient="list"),
            "per_period_metrics": per_period_df.to_dict(orient="list"),
        }
    return results


# import os
# import glob
# folder = "results_new"
# # Delete all files inside folder
# for f in glob.glob(os.path.join(folder, "*")):
#     if os.path.isfile(f):
#         os.remove(f)

# model_to_run = "CATBOOST"
# model_to_run = "LASSO"
# os.remove(f"results/pr_boot_ER_ablations.csv")
# Define the outcomes you want to model from your dataframe
# outcomes_to_run = [
#     "ERorHosp",
#     # "symp_burden",
#     # 'ERorHosp_1m_to_6m',
#     # 'ERorHosp_6m_to_12m',
#     # "symp_burden_1m_to_6m",
#     # "symp_burden_6m_to_12m"
# ]
# Run the testbed
# all_model_results = run_multi_outcome_testbed(
#     person_period_df, outcomes_to_run, n_splits=10, n_boot=1000, seed=42
# )

# ABLATIONS = [
#     # ("D+H+T", ("Demo", "HOSP", "Treatment")),
#     # ("D+P+T", ("Demo", "PRO", "Treatment")),
#     ("D+P+H", ("Demo", "PRO", "HOSP")),
#     # ("D+P+H+T", ("Demo", "PRO", "HOSP", "Treatment")),
#     # ("D+P+H", ("Demo", "PRO", "HOSP")),
#     # ("D", ("Demo")),
#     # ("D+P+H+T", ("PRO")),
#     # add more as needed...
# ]
CODE_TO_GROUP = {
    "D": "Demo",
    "P": "PRO",
    "H": "HOSP",
    "T": "Treatment",
}
ABLATIONS = []
codes = list(CODE_TO_GROUP.keys())
for r in range(1, len(codes) + 1):
    for combo in combinations(codes, r):
        label = "+".join(combo)
        groups = tuple(CODE_TO_GROUP[c] for c in combo)
        ABLATIONS.append((label, groups))

# for pp_path in PERSON_PERIOD_FILES:
#     # derive a short dataset name, e.g. "102325_sliding_6"
#     ds_base = os.path.basename(pp_path)
#     dataset_name = ds_base.replace("MWC_full_wide_person_period_", "").replace(".parquet", "")
#     print(f"\n=== Dataset: {dataset_name} ===")

#     person_period_df = pd.read_parquet(pp_path)
#     print(len(person_period_df["MRN"].unique()))

#     for name, kg in ABLATIONS:
#         res_all = run_multi_outcome_testbed(
#             person_period_df,
#             outcomes_to_run,
#             n_splits=10,
#             n_boot=1000,
#             seed=SEED,
#             keep_groups=kg,
#             ablation_name=name,
#             model_name=model_to_run,
#             dataset_name=dataset_name
#         )
#         print(f"\n\n--- Results for outcomes {outcomes_to_run} / groups={kg} ---")
#         for outcome in outcomes_to_run:
#             o_res = res_all[outcome]
#             print(f"{outcome}: OOF ROC AUC = {o_res['oof_auc']:.3f}")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["LASSO", "CATBOOST", "RIDGE"])
    parser.add_argument("--outcome", required=True, choices=["ERorHosp", "symp_burden"])
    parser.add_argument("--pp_path", required=True, help="Path to person-period parquet")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_boot", type=int, default=1000)
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--run_id", default=None, help="Run folder id")
    parser.add_argument("--sampling_strategy", type=float, default=0.1,
                        help="Undersampling target ratio (default: 0.1)")
    parser.add_argument("--balance_mode", default="undersample",
                        choices=["undersample", "class_weight", "none"],
                        help="Imbalance strategy: undersample, class_weight, or none")
    parser.add_argument("--ablation", default=None,
                        help="Run only this ablation (e.g., 'D+P+H+T'). Default: all.")
    parser.add_argument("--lasso_C", type=float, default=0.1,
                        help="LASSO regularization strength (default: 0.1)")
    args = parser.parse_args()

    TASK_TYPE, GPU_DEVICES = task_type_from_env()
    print(f"[device] task_type={TASK_TYPE} CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES','')}")


    # global RUN_ID, RUN_DIR, OOF_DIR, PR_DIR
    RUN_ID = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    RUN_DIR = os.path.join("results_new", "runs", RUN_ID)
    OOF_DIR = os.path.join(RUN_DIR, "oof")
    PR_DIR  = os.path.join(RUN_DIR, "pr")
    os.makedirs(OOF_DIR, exist_ok=True)
    os.makedirs(PR_DIR, exist_ok=True)

    print(args.pp_path)
    print("RUN_ID:", RUN_ID)
    print("RUN_DIR:", RUN_DIR)

    # reproducibility (global)
    # np.random.seed(args.seed)

    pp_path = args.pp_path
    dataset_name = os.path.basename(pp_path).replace("MWC_full_wide_person_period_", "").replace(".parquet", "")
    print(f"\n=== Dataset: {dataset_name} ===")
    print(f"Model={args.model} Outcome={args.outcome} Seed={args.seed} n_boot={args.n_boot}")

    person_period_df = pd.read_parquet(pp_path)
    print("N patients:", len(person_period_df["MRN"].unique()))

    outcomes_to_run = [args.outcome]
    model_to_run = args.model

    ablations_to_run = ABLATIONS
    if args.ablation:
        ablations_to_run = [(n, kg) for n, kg in ABLATIONS if n == args.ablation]
        if not ablations_to_run:
            raise ValueError(f"Ablation '{args.ablation}' not found in {[n for n,_ in ABLATIONS]}")

    for name, kg in ablations_to_run:
    # for name, kg in ABLATIONS:
        res_all = run_multi_outcome_testbed(
            person_period_df,
            outcomes_to_run,
            n_splits=args.n_splits,
            n_boot=args.n_boot,
            seed=args.seed,
            keep_groups=kg,
            ablation_name=name,
            model_name=model_to_run,
            dataset_name=dataset_name,
            fast=args.fast,
            sampling_strategy=args.sampling_strategy,
            balance_mode=args.balance_mode,
            lasso_C=args.lasso_C
        )
        for outcome in outcomes_to_run:
            if args.fast:
                print(f"{outcome}: FAST mode (OOF written; metrics skipped)")
            else:
                o_res = res_all[outcome]
                print(f"{outcome}: OOF ROC AUC = {o_res['oof_auc']:.3f}")
