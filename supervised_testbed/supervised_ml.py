from collections import Counter
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from itertools import combinations
from catboost import CatBoostClassifier, Pool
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

def task_type_from_env():
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvd and cvd != "-1":
        return ("GPU", "0")
    return ("CPU", None)

tmstmp = datetime.now().strftime("%Y%m%d")

timestamp = tmstmp

RUN_ID = None
RUN_DIR = None
OOF_DIR = None
PR_DIR = None
timestamp = datetime.now().strftime("%Y%m%d")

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
    )
}

def _col_group(col):
    for g, prefixes in FEATURE_GROUPS.items():
        if any(col.startswith(pfx) for pfx in prefixes):
            return g
    raise ValueError("ok")

def _bootstrap_pr(
    y_true, y_proba, n_boot=1000, seed=42, n_grid=201, ci=(2.5, 97.5), label="model",
    compute_auc=True,
):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    n = len(y_true)
    prevalence = float(np.mean(y_true))

    rgrid = np.linspace(0, 1, n_grid)

    P = []
    AP = []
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
            AUC.append(roc_auc_score(yt, yp))

    P = np.array(P)
    AP = np.array(AP)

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
    fast=False
):
    print(keep_groups)
    results = {}

    for outcome in outcome_names:
        print(f"\n{'='*20} Processing Outcome: {outcome} {'='*20}")
        target_col = f"event_{outcome}"

        df_current = person_period_df.copy()

        df_current = df_current.dropna(subset=[target_col]).copy()
        df_current[target_col] = df_current[target_col].astype(int)
        df_current = df_current.sort_values(["MRN", "period"]).reset_index(drop=True)
        y = df_current[target_col].to_numpy()
        print(f"prevalence={float(np.mean(y)):.3f}")

        event_cols_to_drop = [
            o for o in df_current.columns if o.startswith("event_")
        ]

        print(event_cols_to_drop)
        base_drop = set(["MRN"] + event_cols_to_drop)

        cols_keep = ["period"]
        for c in df_current.columns:
            if c in base_drop or c == target_col or c == "period":
                continue
            g = _col_group(c)
            if g is not None and g in keep_groups:
                cols_keep.append(c)

        X = df_current[cols_keep]
        print(
            f"Data prepared for {outcome}. Shape: {X.shape}. Event rate: {y.mean():.2%}"
        )
        assert not len([c for c in cols_keep if "event_" in c])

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

            X_train["period"] = X_train["period"].astype(int)
            X_test["period"] = X_test["period"].astype(int)
            X_train = pd.get_dummies(X_train, columns=["period"], drop_first=False)
            X_test = pd.get_dummies(X_test, columns=["period"], drop_first=False)
            X_test = X_test[X_train.columns]

            ros = RandomUnderSampler(
                sampling_strategy=0.1, random_state = seed
            )
            X_res, y_res = ros.fit_resample(X_train, y_train)
            print(f"Resampled dataset shape {Counter(y_res)} {np.mean(y_res):.2%}")

            X_train = X_res.copy()

            if model_name == "CATBOOST":
                train_pool = Pool(X_train.to_numpy(dtype=np.float32, copy=False), y_res)
                cb_kwargs = dict(
                    task_type=TASK_TYPE,
                    loss_function="Logloss",
                    eval_metric="PRAUC",
                    random_seed=seed,
                    verbose=False,
                    thread_count=4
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
            elif model_name == "LASSO":
                model = LogisticRegression(
                    penalty="l1",
                    solver="liblinear",
                    C=0.1,
                    max_iter=1000,
                    random_state=seed,
                )
                model.fit(X_train, y_res)
            elif model_name == "RIDGE":
                model = LogisticRegression(
                    penalty="l2",
                    solver="liblinear",
                    C=0.1,
                    max_iter=1000,
                    random_state=seed,
                )
                model.fit(X_train, y_res)
            else:
                raise ValueError("ok")
            y_proba_test = model.predict_proba(
                X_test.to_numpy(dtype=np.float32, copy=False)
            )[:, 1]
            y_hat_test = (y_proba_test >= 0.5).astype(int)
            oof_proba[test_idx] = y_proba_test
            oof_pred[test_idx] = y_hat_test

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

        os.makedirs("results_new/oof", exist_ok=True)
        oof_path = os.path.join(OOF_DIR, f"oof_{outcome}_{model_name}_{dataset_name}_{timestamp}.csv")
        assert RUN_ID is not None
        assert OOF_DIR is not None
        write_header = not os.path.exists(oof_path)
        oof_df["run_id"] = RUN_ID
        oof_df.to_csv(oof_path, index=False, mode="a", header=write_header)
        if fast:
            continue

        roc_auc = roc_auc_score(y, oof_proba)
        avg_precision = average_precision_score(y, oof_proba)
        report_str = classification_report(y, oof_pred)
        print(f"{dataset_name} {model_name} {ablation_name}")
        print(f"\nOOF ROC AUC Score for {outcome}: {roc_auc:.3f}")
        print(f"OOF Average Precision (AP) for {outcome}: {avg_precision:.3f}")
        print(report_str)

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

        period_arr = df_current["period"].astype(int).to_numpy()
        per_period_rows = []
        pp_pr_frames = []
        for p in np.sort(np.unique(period_arr)):
            m = period_arr == p
            n = int(m.sum())
            if n == 0:
                continue
            yt = y[m]
            yp = oof_pred[m]
            yhat_bin = oof_pred[m]
            yp_prob = oof_proba[m]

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

            if yt.min() != yt.max():
                ap_p = average_precision_score(yt, yp_prob)
                pr_p = _bootstrap_pr(
                    y_true=yt,
                    y_proba=yp_prob,
                    n_boot=n_boot,
                    seed=seed,
                    n_grid=201,
                    label=f"{ablation_name} (AP={ap_p:.3f})",
                )
                pr_p["ablation"] = ablation_name
                pr_p["level"] = "per-period"
                pr_p["period"] = int(p)
                pp_pr_frames.append(pr_p)

        per_period_df = pd.DataFrame(per_period_rows).sort_values("period")
        print("\nPer-period precision/recall/F1")
        print(per_period_df.to_string(index=False))

        per_period_pr = pd.concat(pp_pr_frames, ignore_index=True)
        pr_boot_all_full = pd.concat([pr_boot_all, per_period_pr], ignore_index=True)
        pr_boot_all_full["dataset"] = dataset_name

        out_csv = os.path.join(PR_DIR, f"pr_boot_{outcome}_{model_name}_{dataset_name}_{timestamp}.csv")
        write_header = not os.path.exists(out_csv)
        pr_boot_all_full["run_id"] = RUN_ID
        pr_boot_all_full.to_csv(out_csv, index=False, mode="a", header=write_header)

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
    args = parser.parse_args()

    TASK_TYPE, GPU_DEVICES = task_type_from_env()
    print(f"[device] task_type={TASK_TYPE} CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES','')}")

    RUN_ID = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    RUN_DIR = os.path.join("results_new", "runs", RUN_ID)
    OOF_DIR = os.path.join(RUN_DIR, "oof")
    PR_DIR  = os.path.join(RUN_DIR, "pr")
    os.makedirs(OOF_DIR, exist_ok=True)
    os.makedirs(PR_DIR, exist_ok=True)

    print(args.pp_path)
    print("RUN_ID:", RUN_ID)
    print("RUN_DIR:", RUN_DIR)

    pp_path = args.pp_path
    dataset_name = os.path.basename(pp_path).replace("MWC_full_wide_person_period_", "").replace(".parquet", "")
    print(f"\n=== Dataset: {dataset_name} ===")
    print(f"Model={args.model} Outcome={args.outcome} Seed={args.seed} n_boot={args.n_boot}")

    person_period_df = pd.read_parquet(pp_path)
    print("N patients:", len(person_period_df["MRN"].unique()))

    outcomes_to_run = [args.outcome]
    model_to_run = args.model

    for name, kg in ABLATIONS:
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
            fast=args.fast
        )
        for outcome in outcomes_to_run:
            if args.fast:
                print(f"{outcome}")
            else:
                o_res = res_all[outcome]
                print(f"{outcome}: OOF ROC AUC = {o_res['oof_auc']:.3f}")
