import pandas as pd
import numpy as np
from functools import reduce
from tqdm import tqdm

DT = pd.read_parquet("integrated/DiagnosisTable_090125.parquet")\
    [['MRN', 'MWC_anchor_date']]\
    .dropna(subset=['MWC_anchor_date'])
DT


HSP_OTHERS = pd.read_parquet("integrated/MWC_hospital_others_091325.parquet")\
    [['MRN', 'n_ER_ge_1yr_after_anchor', 'n_Hosp_ge_1yr_after_anchor', 'n_Surgery_ge_1yr_after_anchor',
              'n_Rad_ge_1yr_after_anchor', 'n_Lab_ge_1yr_after_anchor']]
COMORB = pd.read_parquet("integrated/MWC_comorb_090125.parquet")
COMORB.columns = [c if c == "MRN" else f"{c}_comorb" for c in COMORB.columns]
DEMO = pd.read_parquet("integrated/MWC_demographics_090125.parquet")
DEMO.columns = [c if c == "MRN" else f"{c}_demo" for c in DEMO.columns]

THERAPY = pd.read_parquet("integrated/MWC_therapy_091325.parquet")\
        [['MRN', 'n_Chemo_ge_1yr_after_anchor',
         'n_Hormone_ge_1yr_after_anchor',
         'n_Immuno_ge_1yr_after_anchor',
         'n_Unspecified_ge_1yr_after_anchor']]

PRO = pd.read_parquet("integrated/PRO_allresponses_090125.parquet").reset_index(drop=True)
PRO_anchor = PRO.merge(DT[["MRN","MWC_anchor_date"]], on="MRN", how="left")

MWCSep_BPA = pd.read_parquet("integrated/MWCSep_BPA_090125.parquet")
MWCSep_BPA_anchor = MWCSep_BPA.merge(PRO_anchor[["MRN", "CSN", "MWC_anchor_date", "PROMIS_DT"]],
                                     on=["MRN","CSN"], how="left")

def get_counts(df,anchor_date_col,date_col,prefix):
        mask = (
                df[anchor_date_col].notna() &
                df[date_col].notna() &
                (df[date_col] >= df[anchor_date_col])
        )
        df2 = df.loc[mask].copy()
        df2 = df2.sort_values(["MRN", date_col])
        df2["ev_num"] = df2.groupby("MRN").cumcount() + 1

        counts = (df2.groupby("MRN")["ev_num"].max()
                .astype("Int64")
                .rename(f"n_{prefix}_after_anchor")
                .reset_index())

        df2["_days"] = (df2[date_col] - df2[anchor_date_col]).dt.days.astype("Int64")
        counts_1y = (df2.groupby("MRN")["_days"]
                        .apply(lambda s: int((s >= 365).sum()))
                        .astype("Int64")
                        .rename(f"n_{prefix}_ge_1yr_after_anchor")
                        .reset_index())

        return counts.merge(counts_1y, on="MRN", how="left")

pro_counts = get_counts(PRO_anchor,"MWC_anchor_date","PROMIS_DT","PRO")
bpa_counts = get_counts(MWCSep_BPA_anchor,"MWC_anchor_date","PROMIS_DT","BPA")

MWC = (DT[["MRN"]]
        .merge(pro_counts, on="MRN", how="left")
        .merge(bpa_counts, on="MRN", how="left")
        .merge(HSP_OTHERS, on="MRN", how="left")
        .merge(THERAPY, on="MRN", how="left")
        .merge(DEMO, on="MRN", how="left")
        .merge(COMORB, on="MRN", how="left")
)
MWC

def preprocess_features(df):
    df_processed = df.copy()
    df_processed = df_processed.drop('GENDER', axis=1)
    df_processed['Interpreter'] = df_processed['Interpreter'].map({'Y': 1, 'N': 0})

    def height_to_numeric(height_str):
        if pd.isna(height_str) or height_str == 'None':
            return np.nan
        try:
            height_str = str(height_str).replace('"', '').strip()
            if "'" in height_str:
                parts = height_str.split("'")
                feet = int(parts[0])
                inches = int(parts[1].strip()) if parts[1].strip() else 0
                return feet * 12 + inches
            else:
                return float(height_str)
        except:
            return np.nan

    df_processed['HEIGHT'] = df_processed['HEIGHT'].apply(height_to_numeric)
    df_processed['Remission'] = df_processed['Remission'].map({'Y': 1, 'N': 0, 'None': np.nan})
    df_processed['Recurrence'] = df_processed['Recurrence'].map({'Y': 1, 'N': 0, 'None': np.nan})
    return df_processed

DT = pd.read_parquet("integrated/DiagnosisTable_090125.parquet")\
    [['MRN', 'MWC_anchor_date', 'MWC_anchor_icdcat','LastFollowUpDate']]\
    .dropna(subset=['MWC_anchor_date'])

COMORB = pd.read_parquet("integrated/MWC_comorb_090125.parquet")

COMORB.columns = [c if c == "MRN" else f"{c}_comorb" for c in COMORB.columns]
DEMO = pd.read_parquet("integrated/MWC_demographics_090125.parquet")
DEMO = preprocess_features(DEMO)
DEMO.columns = [c if c == "MRN" else f"{c}_demo" for c in DEMO.columns]
static_features = DEMO.merge(COMORB, on="MRN", how="outer")

static_features = DT.merge(static_features, on='MRN', how='left')\
    .drop(columns=['isDead_demo','Remission_demo', 'Recurrence_demo', 'isSmoking_demo',
                   'isSubstance_demo', 'BachelorOrHigher_demo'])
static_features=static_features.rename(columns={'MWC_anchor_icdcat':'MWC_anchor_icdcat_demo'})
static_features = static_features.melt(
    id_vars=["MRN", "MWC_anchor_date", 'LastFollowUpDate'],
    var_name="feature_name",
    value_name="feature_value"
).assign(
    event_date=lambda d: d["MWC_anchor_date"],
    event_type="DEMO"
)

static_to_bin_cols = ['WEIGHT_demo', 'HEIGHT_demo', 'age_at_first_MWC_demo',
                      'CharlsonScore_comorb']
static_to_cat_cols = list(set(static_features['feature_name'].unique())
                              - set(static_to_bin_cols))

HSP_OTHERS_LONG = pd.read_parquet("integrated/MWC_hospital_others_long_101625.parquet")
HSP_OTHERS_LONG = HSP_OTHERS_LONG.merge(
    DT[["MRN"]],
    on="MRN",
    how="inner"
)

_all_hsp_feats = HSP_OTHERS_LONG['feature_name'].unique().tolist()
VOLUME_FEATS = ['ER', 'HOSP', 'Surgery']


hsp_others_to_cat_cols = ['CEA','CA 19-9', 'ALPHA FETOPROTEIN, TUMOR MARKER',
                          'ALBUMIN', 'HEMOGLOBIN', 'Dose reduction']
hsp_others_to_bin_cols = list(set(HSP_OTHERS_LONG['feature_name'].unique())-set(hsp_others_to_cat_cols))

THERAPY_LONG = pd.read_parquet("integrated/MWC_therapy_long_100325.parquet")
THERAPY_LONG = THERAPY_LONG.merge(
    DT[["MRN"]],
    on="MRN",
    how="inner"
)
therapy_to_cat_cols = THERAPY_LONG['feature_name'].unique().tolist()

PRO = pd.read_parquet("integrated/PRO_allresponses_102325.parquet").reset_index(drop=True)
PRO_anchor = PRO.merge(DT[["MRN","MWC_anchor_date",'LastFollowUpDate']], on="MRN", how="inner")

MWCSep_BPA = pd.read_parquet("integrated/MWCSep_BPA_100325.parquet")
MWCSep_BPA_anchor = MWCSep_BPA.merge(PRO_anchor[["MRN", "CSN", "MWC_anchor_date", "PROMIS_DT",'LastFollowUpDate']],
                                     on=["MRN","CSN"], how="left")
MWCSep_BPA_anchor = MWCSep_BPA_anchor.merge(
    DT[["MRN"]],
    on="MRN",
    how="inner"
)

def get_after_anchor(df,anchor_date_col,date_col,prefix):
        mask = (
                df[anchor_date_col].notna() &
                df[date_col].notna() &
                (df[date_col] >= df[anchor_date_col])
        )
        df2 = df.loc[mask].copy()
        return df2
nutneeds_cols = [c for c in PRO_anchor.columns
                 if c.startswith("NutritionalNeeds") or c.startswith("TimeInHours")]

pro_after_anchor = get_after_anchor(PRO_anchor,"MWC_anchor_date","PROMIS_DT","PRO")\
        .drop(columns=['MYCPRO1', 'MYCPRO2', 'MYCPRO3',
                        'MYCPRO4', 'MYCPRO5', 'MYCPRO6',
                        'MYCPRO7', 'MYCPRO8', 'MYCPRO9',
                        'MYCPRO10','TimeQuestionnaire','count',
                        'Visit_Provider','Location','Department','Checkin_DTT',
                        "NS_NScorrected", "Tscore_QOLScore"
                        ]+nutneeds_cols)
bpa_after = get_after_anchor(MWCSep_BPA_anchor,"MWC_anchor_date","PROMIS_DT","BPA")\
        .drop(columns=["MWC_anchor_date"])
pro_bpa = pro_after_anchor.merge(bpa_after, on=["MRN","CSN","PROMIS_DT",'LastFollowUpDate'], how="left")

id_vars = ['MRN', 'PROMIS_DT', 'MWC_anchor_date', 'LastFollowUpDate']
value_vars = [col for col in pro_bpa.columns if col not in id_vars]

pro_bpa_long = pd.melt(
    pro_bpa,
    id_vars=id_vars,
    value_vars=value_vars,
    var_name='feature_name',
    value_name='feature_value'
)
pro_bpa_long['feature_value'] = pro_bpa_long['feature_value'].replace({pd.NA: np.nan, None: np.nan})
pro_bpa_long.rename(columns={'PROMIS_DT': 'event_date'}, inplace=True)
pro_bpa_long = pro_bpa_long[pro_bpa_long['feature_name']!='CSN'].copy()
pro_bpa_long = pro_bpa_long.drop(columns=['MWC_anchor_date','LastFollowUpDate'])

mrns = DT[["MRN","MWC_anchor_date",'LastFollowUpDate']].drop_duplicates()
qs = pro_bpa_long[["feature_name"]].drop_duplicates()
mrn_qs = mrns.merge(qs, how="cross")
pro_bpa_long = mrn_qs.merge(pro_bpa_long, on=["MRN", "feature_name"], how="left")
pro_bpa_long['event_type'] = 'PRO'

MWC_long = pd.concat([static_features,pro_bpa_long,HSP_OTHERS_LONG,THERAPY_LONG],ignore_index=0)
MWC_long

def fit_adaptive_episode_bins(ep_count, min_bin_size=1000):
    s = pd.to_numeric(ep_count, errors='coerce').dropna()
    if s.empty:
        raise ValueError('ok')
    freq = s.value_counts().sort_index()
    edges = [freq.index.min() - 0.5]
    run = 0
    for n, f in freq.items():
        run += f
        if run >= min_bin_size:
            edges.append(n + 0.5)
            run = 0
    edges.append(np.inf)
    labels = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        lo_int = int(lo + 0.5)
        if np.isinf(hi):
            labels.append(f"{lo_int}+")
        else:
            hi_int = int(hi - 0.5)
            labels.append(str(lo_int) if lo_int == hi_int else f"{lo_int}-{hi_int}")
    return {"edges": edges, "labels": labels}

def apply_adaptive_episode_bins(ep_count, binspec):
    if not binspec or not binspec["edges"]:
        raise ValueError('ok')
    return pd.cut(pd.to_numeric(ep_count, errors='raise'),
                  bins=binspec["edges"], right=False, labels=binspec["labels"])

WINDOW_MODE = "recent"  # "expanding", "sliding", "frozen", or "recent"
WINDOW_WIDTH = None# months for sliding window, 6, 12
FROZEN_CUTOFF_MONTH = 6
STATIC_EVENT_TYPES = {"DEMO"}
print(WINDOW_MODE,WINDOW_WIDTH)

def make_feature_scaffold(df_long, outcome_start_month, outcome_end_month):
    ps = df_long[['MRN','MWC_anchor_date','LastFollowUpDate']].drop_duplicates().set_index('MRN')
    rows = []
    for period in range(1, outcome_end_month+1):
        period_start = ps['MWC_anchor_date'] + pd.DateOffset(months=period-1)
        obs = ps[ps['LastFollowUpDate'] >= period_start].index.astype(str)
        assert len(obs)
        rows.append(pd.DataFrame({'MRN': obs, 'period': period}))
    scaf = pd.concat(rows, ignore_index=True)
    return scaf

def _freeze_after_month(wide, cols, freeze_month=FROZEN_CUTOFF_MONTH):
    if wide.empty:
        return wide

    wide = wide.sort_values(["MRN", "period"]).copy()

    before = wide[wide["period"] <= freeze_month]
    if not before.empty:
        anchor1 = (
            before
            .groupby("MRN")[cols]
            .last()
        )
    else:
        anchor1 = pd.DataFrame(columns=cols)

    anchor2 = (
        wide
        .groupby("MRN")[cols]
        .last()
    )

    if not anchor1.empty:
        anchors = anchor1.reindex(anchor2.index)
        anchors = anchors.where(anchors.notna(), anchor2)
    else:
        anchors = anchor2

    mask = wide["period"] > freeze_month
    if mask.any():
        mrn_for_rows = wide.loc[mask, "MRN"]
        wide.loc[mask, cols] = anchors.loc[mrn_for_rows.values, cols].to_numpy()
    return wide

def process_categorical_features_tv(df, features_to_bin, cat_dtype_map=None,
                                    scaffold=None, outcome_start_month=None, outcome_end_month=None,
                                    window_mode="expanding", window_width=None):
    df_binned = df[df['feature_name'].isin(features_to_bin)].copy()
    all_period_features = []

    assert scaffold is not None, "process_categorical_features_tv: scaffold is required"
    assert outcome_start_month is not None and outcome_end_month is not None
    if window_mode == "sliding":
        assert window_width is not None, "sliding window_mode requires window_width"
    scaf = scaffold[['MRN','period']].copy()
    scaf['MRN'] = scaf['MRN'].astype(str)

    for feature in tqdm(features_to_bin):
        feature_subset = df_binned[df_binned['feature_name'] == feature].copy()
        if feature_subset.empty:
            raise ValueError('ok')
        feature_subset['MRN'] = feature_subset['MRN'].astype(str)
        assert cat_dtype_map and feature in cat_dtype_map
        feature_subset['feature_value'] = feature_subset['feature_value'].astype(cat_dtype_map[feature])

        feature_subset = feature_subset.assign(period=feature_subset['avail_period'])
        feature_subset = feature_subset[feature_subset['period'].ge(1) & feature_subset['period'].le(outcome_end_month)]
        pfx = feature_subset['event_type'].unique().tolist()

        if len(pfx) != 1:
            print(f"Skipping feature {feature} (no usable rows in window)")
            continue

        dummies = pd.get_dummies(feature_subset['feature_value'],
                                 prefix=f"{pfx[0]}_{feature}",
                                 dummy_na=False, dtype='Int64', drop_first=False)
        dummies = pd.concat([feature_subset[['MRN','period']], dummies], axis=1)
        dummies = dummies.groupby(['MRN','period'], as_index=False).max()
        wide = scaf.merge(dummies, on=['MRN','period'], how='left')
        base_cols = [c for c in wide.columns if c not in ['MRN','period']]
        assert len(base_cols) > 0
        wide.sort_values(['MRN','period'], inplace=True)

        if (window_mode == "recent") and (pfx[0] not in STATIC_EVENT_TYPES):
            for c in base_cols:
                wide[c] = (
                    wide.groupby('MRN')[c]
                        .ffill()
                )
            wide[base_cols] = wide[base_cols].fillna(0).astype('Int64')
        else:
            wide[base_cols] = wide[base_cols].fillna(0).astype('Int64')
            if (pfx[0] in STATIC_EVENT_TYPES) or (window_mode in ["expanding", "frozen"]):
                for c in base_cols:
                    wide[c] = wide.groupby('MRN')[c].cummax().astype('Int64')
            elif window_mode == "sliding":
                for c in base_cols:
                    wide[c] = (
                        wide.groupby('MRN')[c]
                            .rolling(window=window_width, min_periods=1)
                            .max()
                            .reset_index(level=0, drop=True)
                            .astype('Int64')
                    )
            else:
                raise ValueError(f"Unknown window_mode: {window_mode}")
        if (window_mode == "frozen") and (pfx[0] not in STATIC_EVENT_TYPES):
            wide = _freeze_after_month(wide, base_cols)
        wide = wide[wide['period'].between(outcome_start_month, outcome_end_month)]
        has_valid = wide[base_cols].max(axis=1) if base_cols else 0
        wide[f"{pfx[0]}_{feature}_nan"] = (has_valid == 0).astype('Int64')

        all_period_features.append(wide)

    combined = reduce(lambda L, R: pd.merge(L, R, on=['MRN','period'], how='outer', validate='one_to_one'), all_period_features)
    return combined

def process_numeric_features_tv(df, features_to_bin, num_binspec_map,
                                scaffold=None, outcome_start_month=None,
                                outcome_end_month=None,
                                window_mode="expanding",window_width=None):
    df_binned = df[df['feature_name'].isin(features_to_bin)].copy()
    df_binned['feature_value'] = pd.to_numeric(df_binned['feature_value'], errors='raise')
    all_period_features = []

    assert scaffold is not None, "process_numeric_features_tv: scaffold is required"
    assert outcome_start_month is not None and outcome_end_month is not None
    if window_mode == "sliding":
        assert window_width is not None, "sliding window_mode requires window_width"
    scaf = scaffold[['MRN','period']].copy()
    scaf['MRN'] = scaf['MRN'].astype(str)

    for feature in tqdm(features_to_bin):
        feature_subset = df_binned[df_binned['feature_name'] == feature].copy()
        if feature_subset.empty:
            raise ValueError('ok')
        feature_subset['MRN'] = feature_subset['MRN'].astype(str)

        bins = apply_adaptive_episode_bins(feature_subset['feature_value'], num_binspec_map[feature])
        feature_subset = feature_subset.assign(_bins=bins, period=feature_subset['avail_period'])
        feature_subset = feature_subset[
            feature_subset['period'].ge(1) & feature_subset['period'].le(outcome_end_month)
        ]
        pfx = feature_subset['event_type'].dropna().unique().tolist()
        if len(pfx) != 1:
            print(f"Skipping feature {feature} (no usable rows in window)")
            continue

        if feature in VOLUME_FEATS:
            g = (feature_subset
                 .groupby(['MRN', 'period'])
                 .size()
                 .reset_index(name='_count'))

            tmp = scaf.merge(g, on=['MRN','period'], how='left')
            tmp['_count'] = tmp['_count'].fillna(0).astype('Int64')
            if window_mode == "sliding":
                tmp['_cum_window'] = (
                    tmp.groupby('MRN')['_count']
                       .rolling(window=window_width, min_periods=1)
                       .sum()
                       .reset_index(level=0, drop=True)
                )
                vol_for_bins = tmp['_cum_window']
            elif window_mode == "recent":
                vol_for_bins = tmp['_count']
            else:
                tmp['_cum'] = tmp.groupby('MRN')['_count'].cumsum()
                vol_for_bins = tmp['_cum']

            binned = apply_adaptive_episode_bins(vol_for_bins, num_binspec_map[feature])

            dummies = pd.get_dummies(binned,
                                     prefix=f"{pfx[0]}_{feature}_bin",
                                     dummy_na=False, dtype='Int64')
            dummies = pd.concat([tmp[['MRN','period']], dummies], axis=1)
            dummies = dummies.groupby(['MRN','period'], as_index=False).max()
        else:
            dummies = pd.get_dummies(feature_subset['_bins'],
                                    prefix=f"{pfx[0]}_{feature}_bin",
                                    dummy_na=False, dtype='Int64')
            dummies = pd.concat([feature_subset[['MRN','period']], dummies], axis=1)
            dummies = dummies.groupby(['MRN','period'], as_index=False).max()

        wide = scaf.merge(dummies, on=['MRN','period'], how='left')
        base_cols = [c for c in wide.columns if c not in ['MRN','period']]
        assert len(base_cols) > 0
        wide.sort_values(['MRN','period'], inplace=True)
        if feature in VOLUME_FEATS:
            wide[base_cols] = wide[base_cols].fillna(0).astype('Int64')
            if window_mode == "frozen":
                wide = _freeze_after_month(wide, base_cols)
        else:
            if (window_mode == "recent") and (pfx[0] not in STATIC_EVENT_TYPES):
                for c in base_cols:
                    wide[c] = wide.groupby('MRN')[c].ffill()
                wide[base_cols] = wide[base_cols].fillna(0).astype('Int64')
            elif (pfx[0] in STATIC_EVENT_TYPES) or (window_mode in ["expanding", "frozen"]):
                wide[base_cols] = wide[base_cols].fillna(0).astype('Int64')
                for c in base_cols:
                    wide[c] = wide.groupby('MRN')[c].cummax().astype('Int64')
            elif window_mode == "sliding":
                wide[base_cols] = wide[base_cols].fillna(0).astype('Int64')
                for c in base_cols:
                    wide[c] = (
                        wide.groupby('MRN')[c]
                            .rolling(window=window_width, min_periods=1)
                            .max()
                            .reset_index(level=0, drop=True)
                            .astype('Int64')
                    )
            else:
                raise ValueError(f"Unknown window_mode: {window_mode}")
            if (window_mode == "frozen") and (pfx[0] not in STATIC_EVENT_TYPES):
                wide = _freeze_after_month(wide, base_cols)

        wide = wide[wide['period'].between(outcome_start_month, outcome_end_month)]
        has_valid = wide[base_cols].max(axis=1) if base_cols else 0
        wide[f"{pfx[0]}_{feature}_bin_nan"] = (has_valid == 0).astype('Int64')

        all_period_features.append(wide)

    combined = reduce(lambda L, R: pd.merge(L, R, on=['MRN','period'], how='outer', validate='one_to_one'), all_period_features)
    return combined

numeric_features = [
    'FACTG7_TotalScore', 'NS_Nutriscore'
]
categorical_features = [
    'PhysicalSymptomBPA', 'EmotionalSymptomBPA', 'SupportiveCareBPA', 'NutriscoreBPA',
    'FACT_Have_nausea', 'FACT_Have_pain',
    'FACT_Lack_of_energy', 'FACT_content_with_QOL', 'FACT_enjoy_life',
    'FACT_sleeping_well', 'FACT_worry_my_condition_worse',
    "NS_1","NS_2","NS_3","NS_4","NS_5","NS_6",
    'PhysAct_Physicallyactive', 'Practical_AYA', 'Practical_AccesstoMedicine',
    'Practical_AdvancedDirectives', 'Practical_Care_Others',
    'Practical_Care_myself', 'Practical_Childcare', 'Practical_Coping',
    'Practical_FamilyProblem', 'Practical_FinancialORInsurance',
    'Practical_Financial_otherthanBill', 'Practical_FoodProblem',
    'Practical_GeneralEducation', 'Practical_Housing', 'Practical_Insurance',
    'Practical_Noneeds', 'Practical_Oncofertility', 'Practical_SexualHealth',
    'Practical_Spiritual', 'Practical_Transportation', 'Practical_Work_School',
    'Visit_Type', 'anxiety', 'depression', 'pain', 'declined_function',
    'fatigue'
]
categorical_features += therapy_to_cat_cols + hsp_others_to_cat_cols + static_to_cat_cols
numeric_features += hsp_others_to_bin_cols + static_to_bin_cols

df_cat_full = MWC_long[MWC_long['feature_name'].isin(categorical_features)].copy()
df_num_full = MWC_long[MWC_long['feature_name'].isin(numeric_features)].copy()
df_num_full['feature_value'] = pd.to_numeric(df_num_full['feature_value'], errors='raise')

cat_dtype_map = {}
for feat in categorical_features:
    vals = df_cat_full.loc[df_cat_full['feature_name']==feat, 'feature_value']
    try:
        assert not vals.empty
    except:
        print(feat)
        assert 1==2
    cats = pd.unique(vals.dropna())
    cat_dtype_map[feat] = pd.api.types.CategoricalDtype(categories=list(cats), ordered=False)

num_binspec_map = {}
for feat in numeric_features:
    if feat in VOLUME_FEATS:
        s_full = (MWC_long.loc[MWC_long['feature_name'] == feat]
                            .groupby('MRN').size())
        num_binspec_map[feat] = fit_adaptive_episode_bins(s_full)
    else:
        s_full = df_num_full.loc[df_num_full['feature_name']==feat, 'feature_value']
        num_binspec_map[feat] = fit_adaptive_episode_bins(s_full)


assert not MWC_long['MWC_anchor_date'].isna().sum()
MWC_long['MRN'] = MWC_long['MRN'].astype(str)
MWC_long['event_date'] = pd.to_datetime(MWC_long['event_date'])
ev  = MWC_long['event_date']
anc = MWC_long['MWC_anchor_date']

mask = ev.notna() & anc.notna()

months_diff_all = pd.Series(pd.NA, index=MWC_long.index, dtype='Int64')
months_diff_all.loc[mask] = (
    (ev.loc[mask].dt.year - anc.loc[mask].dt.year) * 12
    + (ev.loc[mask].dt.month - anc.loc[mask].dt.month)
).astype('int64')

MWC_long['obs_period']   = months_diff_all + 1
MWC_long['avail_period'] = MWC_long['obs_period'] + 1
is_static = MWC_long['event_type'].eq('DEMO')
MWC_long.loc[is_static, 'obs_period'] = 0
MWC_long.loc[is_static, 'avail_period'] = 1

MWC_long['cutoff_start'] = MWC_long['MWC_anchor_date']

feature_start_month = 1
outcome_start_month = 2
outcome_end_month   = 36

MWC_long['cutoff_end'] = MWC_long['MWC_anchor_date'] + pd.DateOffset(months=outcome_end_month)
mask_valid = (
    (MWC_long['event_date'] >= MWC_long['MWC_anchor_date']) &
    (MWC_long['event_date'] <  MWC_long['cutoff_end'])
)
MWC_masked = MWC_long.copy()
MWC_masked.loc[~mask_valid, 'feature_value'] = np.nan

df_numeric = MWC_masked[MWC_masked['feature_name'].isin(numeric_features)].copy()
df_categorical = MWC_masked[MWC_masked['feature_name'].isin(categorical_features)].copy()

feature_scaffold = make_feature_scaffold(MWC_long, feature_start_month, outcome_end_month)

categorical_tv = process_categorical_features_tv(
    df_categorical, categorical_features, cat_dtype_map,
    scaffold=feature_scaffold,
    outcome_start_month=feature_start_month,
    outcome_end_month=outcome_end_month,
    window_mode=WINDOW_MODE,
    window_width=WINDOW_WIDTH
)
binned_numeric_tv = process_numeric_features_tv(
    df_numeric, numeric_features, num_binspec_map,
    scaffold=feature_scaffold,
    outcome_start_month=feature_start_month,
    outcome_end_month=outcome_end_month,
    window_mode=WINDOW_MODE,
    window_width=WINDOW_WIDTH
)

final_observed_features = categorical_tv.merge(
    binned_numeric_tv, on=['MRN','period'], how='outer'
)

def create_multi_outcome_person_period_df(df_long, feature_df, event_feature_names,
                                          outcome_start_month, outcome_end_month,
                                          future_windows=None):
    if future_windows is None:
        future_windows = []

    patient_summary = df_long[['MRN', 'MWC_anchor_date', 'LastFollowUpDate']].drop_duplicates().set_index('MRN')
    all_periods_list = []
    for period in range(outcome_start_month, outcome_end_month + 1,1):
        period_start_date = patient_summary['MWC_anchor_date'] + pd.DateOffset(months=period - 1)
        observable_patients = patient_summary[patient_summary['LastFollowUpDate'] >= period_start_date]
        assert not observable_patients.empty
        period_df = pd.DataFrame(index=observable_patients.index)
        period_df['period'] = period
        all_periods_list.append(period_df)

    assert len(all_periods_list) > 1
    scaffold_df = pd.concat(all_periods_list).reset_index()
    for event_name in tqdm(event_feature_names):
        assert event_name in df_long['feature_name'].unique()
        events = df_long[
            (df_long['feature_name'] == event_name) &
            (df_long['feature_value'].notna()) &
            (df_long['feature_value'].isin([True, 1]))
        ].copy()
        events['event_date'] = pd.to_datetime(events['event_date'])
        events['outcome_start_date'] = events['MWC_anchor_date'] + pd.DateOffset(months=outcome_start_month -1)
        events['outcome_end_date'] = events['MWC_anchor_date'] + pd.DateOffset(months=outcome_end_month)

        events_in_window = events[
            (events['event_date'] >= events['outcome_start_date']) &
            (events['event_date'] < events['outcome_end_date'])
        ].copy()

        ev  = events_in_window['event_date']
        anc = events_in_window['MWC_anchor_date']
        months_elapsed = (
            (ev.dt.year - anc.dt.year) * 12
            + (ev.dt.month - anc.dt.month)
            - (ev.dt.day < anc.dt.day).astype('Int64')
        ).astype('Int64')
        events_in_window['period'] = months_elapsed + 1

        event_indicators = events_in_window.groupby(['MRN', 'period']).size().reset_index(name='count')
        event_indicators[f'event_{event_name}'] = 1

        scaffold_df = scaffold_df.merge(
            event_indicators[['MRN', 'period', f'event_{event_name}']],
            on=['MRN', 'period'],
            how='left'
        )
        scaffold_df[f'event_{event_name}']=scaffold_df[f'event_{event_name}'].fillna(0)#, inplace=True)


    if future_windows:
        scaffold_df = scaffold_df.sort_values(['MRN','period'])
        for event_name in tqdm(event_feature_names):
            base_col = f'event_{event_name}'
            if base_col not in scaffold_df.columns:
                continue

            for (L, R) in future_windows:
                col = f"{base_col}_{L}m_to_{R}m"
                def _mark_window(g):
                    s = g[base_col].fillna(0).to_numpy()
                    n = len(s)
                    out = np.zeros(n, dtype=int)
                    for i in range(n):
                        start = i + L
                        end   = i + R - 1
                        if start < n:
                            end = min(end, n - 1)
                            out[i] = s[start:end+1].sum()
                        else:
                            out[i] = 0

                    g[col] = pd.Series(out > 0, index=g.index, dtype="Int64")
                    return g
                scaffold_df = scaffold_df.groupby("MRN", group_keys=False).apply(_mark_window)

        max_period = scaffold_df.groupby('MRN')['period'].transform('max')
        for event_name in event_feature_names:
            base_col = f'event_{event_name}'
            for (L, R) in future_windows:
                col = f"{base_col}_{L}m_to_{R}m"
                if col in scaffold_df.columns:
                    mask = scaffold_df['period'] + R > max_period
                    scaffold_df.loc[mask, col] = pd.NA
                    scaffold_df[col] = scaffold_df[col].astype('Int64')

    feat_for_merge = feature_df.copy()
    final_df = scaffold_df.merge(feat_for_merge, on=['MRN','period'], how='left')
    return final_df

outcomes_to_test = ['ER', 'HOSP', 'anxiety', 'depression',
                    'pain', 'declined_function', 'fatigue']

multi_outcome_df = create_multi_outcome_person_period_df(
    df_long=MWC_long,
    feature_df=final_observed_features,
    event_feature_names=outcomes_to_test,
    outcome_start_month=outcome_start_month,
    outcome_end_month=36,
    future_windows=None
)

symp_events = ['anxiety', 'depression', 'pain',
               'declined_function', 'fatigue']

multi_outcome_df['event_symp_burden'] = multi_outcome_df[
    [f'event_{e}' for e in symp_events]
].max(axis=1)

multi_outcome_df['event_ERorHosp'] = ((multi_outcome_df['event_ER'] == 1) | (multi_outcome_df['event_HOSP'] == 1)).astype('Int64')


multi_outcome_df.to_parquet(
    f"integrated/MWC_full_wide_person_period_102325_{WINDOW_MODE}_{WINDOW_WIDTH}.parquet")



