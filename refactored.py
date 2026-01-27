"""
Helper utilities to clean, transform, compute effect sizes, and plot results
for the PROGRESS notebook. Import these functions from the notebook to keep
the notebook cells short and readable.
"""
from typing import Tuple, Dict, Iterable
import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.stats.meta_analysis as meta

# -----------------------------
# I/O and basic cleaning
# -----------------------------
def load_data(path: str | Path, sheet_name: str = "Raw Scores - Cohort specific") -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=sheet_name)
    return df

def basic_column_cleanup(df: pd.DataFrame) -> pd.DataFrame:
    # Drop columns you don't need early
    drop_cols = [
        'Cognitive test', 'Baseline (mean)', 'Baseline (SD)', 'Baseline (other reporting)',
        'Last FU (mean)', 'Last FU (SD)', 'Last FU (other reporting)', 'Score', 'Output'
    ]
    existing = [c for c in drop_cols if c in df.columns]
    if existing:
        df = df.drop(columns=existing)
    # Standardize some labels
    if 'Severity' in df.columns:
        df = df.copy()
        df['Severity'] = df['Severity'].replace(
            {'mild': 'Mild', 'mod-sev': 'Moderate-Severe', 'sev': 'Severe', 'mod': 'Moderate'},
            regex=True
        )
    if 'Country of recruitment' in df.columns:
        df = df.copy()
        df['Country of recruitment'] = df['Country of recruitment'].replace({'USA': 'United States'}, regex=True)
    return df

# -----------------------------
# Time parsing helpers
# -----------------------------
# unified parser for baseline and follow-up time strings -> days (float)
def parse_time_to_days(value: object, allow_relative_plus: bool = True) -> float | object:
    """
    Convert common time-reporting strings to days. If string value uses relative
    syntax like '+30', return string/value unchanged if allow_relative_plus=True,
    so caller can resolve relative-to-baseline afterwards.
    """
    s = str(value).strip()
    if s == 'nan' or s == '' or s.lower() == 'none':
        return np.nan
    # months
    m = re.search(r'(\d+(?:\.\d+)?)\s*mos?', s)
    if m:
        return float(m.group(1)) * 30.0
    # years
    m = re.search(r'(\d+(?:\.\d+)?)\s*yrs?|(\d+(?:\.\d+)?)\s*yr', s)
    if m:
        # first matched group is months/years; pick the non-None
        val = next(g for g in m.groups() if g)
        return float(val) * 365.0
    # weeks
    m = re.search(r'(\d+(?:\.\d+)?)\s*wks?|\bwithin\s+(\d+)\s*wks?\b', s)
    if m:
        val = next((g for g in m.groups() if g), None)
        if val:
            return float(val) * 7.0
    # days / hrs
    m = re.search(r'(\d+(?:\.\d+)?)\s*days?|\b(\d+(?:\.\d+)?)\s*d\b', s)
    if m:
        val = next((g for g in m.groups() if g), None)
        return float(val)
    m = re.search(r'(\d+(?:\.\d+)?)\s*hrs?', s)
    if m:
        return float(m.group(1)) / 24.0
    # some common phrases
    if re.search(r'immediately|on admission|within 48 h', s, flags=re.I):
        return 2.0  # approximate hours -> days (within 48h -> 2 days)
    if re.search(r'within 2 wks|1-7 days p/i', s, flags=re.I):
        return 7.0
    # relative plus sign: keep as "+N" string so the caller can resolve relative to baseline
    if allow_relative_plus and re.match(r'^\+?\d+(\.\d+)?$', s):
        return s
    # fallback: try numeric conversion
    try:
        return float(s)
    except Exception:
        return np.nan

def compute_baseline_and_followup_times(df: pd.DataFrame,
                                        baseline_col: str = 'Baseline (mean)',
                                        baseline_alt_col: str = 'Baseline (other reporting)',
                                        lastfu_col: str = 'Last FU (mean)',
                                        lastfu_alt_col: str = 'Last FU (other reporting)') -> pd.DataFrame:
    df = df.copy()
    # Use alternate reporting if main col is NaN
    if baseline_col in df.columns and baseline_alt_col in df.columns:
        df[baseline_col] = df[baseline_col].fillna(df[baseline_alt_col])
    if lastfu_col in df.columns and lastfu_alt_col in df.columns:
        df[lastfu_col] = df[lastfu_col].fillna(df[lastfu_alt_col])
    # Parse
    df['BaselineTime(days)'] = df[baseline_col].apply(parse_time_to_days) if baseline_col in df.columns else np.nan
    df['LastFUTime_raw'] = df[lastfu_col].apply(parse_time_to_days) if lastfu_col in df.columns else np.nan
    # Resolve relative last FU values that start with '+' relative to baseline
    def resolve_lastfu(row):
        val = row['LastFUTime_raw']
        bl = row.get('BaselineTime(days)', np.nan)
        if isinstance(val, str) and val.startswith('+'):
            try:
                return float(val.lstrip('+')) + float(bl)
            except Exception:
                return np.nan
        if isinstance(val, str) and re.match(r'^\+?\d+(\.\d+)?$', val):
            # positive absolute number (treated as days)
            return float(val.lstrip('+'))
        return val
    df['LastFUTime(days)'] = df.apply(resolve_lastfu, axis=1)
    # Ensure floats
    df['BaselineTime(days)'] = pd.to_numeric(df['BaselineTime(days)'], errors='coerce')
    df['LastFUTime(days)'] = pd.to_numeric(df['LastFUTime(days)'], errors='coerce')
    return df

# -----------------------------
# SD fill and numeric conversions
# -----------------------------
def ensure_numeric_and_fill_sd(df: pd.DataFrame, group_col: str = 'Cog Test Abbreviation') -> pd.DataFrame:
    df = df.copy()
    for col in ['BL SD', 'Last FU SD']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            # 1) group-median by test
            if group_col in df.columns:
                df[col] = df[col].fillna(df.groupby(group_col)[col].transform('median'))
            # 2) overall median
            df[col] = df[col].fillna(df[col].median()).astype(float)
    return df

# -----------------------------
# Effect / SE computations
# -----------------------------
def compute_rate_of_change(df: pd.DataFrame, bl_val_col: str = 'BL value', fu_val_col: str = 'Last FU value') -> pd.DataFrame:
    df = df.copy()
    df['Rate of Change'] = (df[fu_val_col] - df[bl_val_col]) / df['BL SD']
    # time interval in days (guard against missing columns)
    if 'LastFUTime(days)' in df.columns and 'BaselineTime(days)' in df.columns:
        df['time_interval'] = df['LastFUTime(days)'] - df['BaselineTime(days)']
    return df

def compute_se_of_standardized_change(df: pd.DataFrame,
                                      bl_sd_col: str = 'BL SD',
                                      fu_sd_col: str = 'Last FU SD',
                                      bl_val_col: str = 'BL value',
                                      fu_val_col: str = 'Last FU value',
                                      n_col: str = 'n') -> pd.DataFrame:
    """
    Approximate SE of (M2 - M1)/SD1 using delta-method approximations:
    - SE of mean difference: sqrt(SD1^2/n + SD2^2/n)
    - SE of SD1: SD1 / sqrt(2*(n-1))
    Var(d) ≈ (SE_diff / SD1)^2 + ((M2-M1)^2 / SD1^4) * Var(SD1)
    """
    df = df.copy()
    # Ensure numeric
    for c in [bl_sd_col, fu_sd_col, bl_val_col, fu_val_col, n_col]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')
    # compute
    sd1 = df[bl_sd_col]
    sd2 = df[fu_sd_col]
    n = df[n_col].replace(0, np.nan)
    # SE of mean diff
    se_mean_diff = np.sqrt((sd1 ** 2) / n + (sd2 ** 2) / n)
    # Var(SD1) approx
    var_sd1 = (sd1 ** 2) / (2.0 * (n - 1))
    var_sd1 = var_sd1.clip(lower=0)  # numerical safety
    # d numerator
    diff = df[fu_val_col] - df[bl_val_col]
    # variance of d
    term1 = (se_mean_diff / sd1) ** 2
    term2 = ((diff ** 2) / (sd1 ** 4)) * var_sd1
    var_d = term1 + term2
    var_d = var_d.replace([np.inf, -np.inf], np.nan)
    se_d = np.sqrt(var_d)
    df['SE Rate'] = se_d
    return df

# -----------------------------
# Meta-analysis wrappers
# -----------------------------
def pooled_random_effects(effects: Iterable[float], variances: Iterable[float], method_re: str = "dl"):
    """
    Return pooled effect and 95% CI. Uses statsmodels combine_effects.
    Returns dict {'effect':..., 'ci_lower':..., 'ci_upper':..., 'tau2':...}
    Caller should handle empty or invalid inputs.
    """
    eff = np.asarray(effects, dtype=float)
    var = np.asarray(variances, dtype=float)
    # filter invalid
    mask = np.isfinite(eff) & np.isfinite(var) & (var >= 0)
    if mask.sum() == 0:
        return {'effect': np.nan, 'ci_lower': np.nan, 'ci_upper': np.nan, 'tau2': np.nan}
    try:
        res = meta.combine_effects(eff[mask], var[mask], method_re=method_re)
        est = float(res[0])  # combined effect
        # statsmodels returns conf_int for some versions as tuple/array of arrays; unify
        ci = res.conf_int(alpha=0.05)
        # ci could be (array([lower, upper]),) or array([...])
        if isinstance(ci, tuple) or (hasattr(ci, "__len__") and np.asarray(ci).ndim > 1):
            # prefer first row if multiple groups returned
            ci_arr = np.asarray(ci)[0]
        else:
            ci_arr = np.asarray(ci)
        return {'effect': est, 'ci_lower': float(ci_arr[0]), 'ci_upper': float(ci_arr[1]), 'tau2': float(getattr(res, 'tau2', np.nan))}
    except Exception:
        return {'effect': np.nan, 'ci_lower': np.nan, 'ci_upper': np.nan, 'tau2': np.nan}

def pooled_by_group(df: pd.DataFrame, group_col: str = 'Severity', effect_col: str = 'Rate of Change', se_col: str = 'SE Rate') -> pd.DataFrame:
    """
    Return a DataFrame indexed by group_col with pooled effect and CI.
    """
    rows = []
    for grp, gdf in df.groupby(group_col):
        effects = gdf[effect_col].values
        vars_ = (gdf[se_col].values) ** 2
        pooled = pooled_random_effects(effects, vars_)
        rows.append({
            group_col: grp,
            'pooled_effect': pooled['effect'],
            'ci_lower': pooled['ci_lower'],
            'ci_upper': pooled['ci_upper'],
            'tau2': pooled['tau2'],
            'n_studies': len(gdf)
        })
    return pd.DataFrame(rows).set_index(group_col)

# -----------------------------
# Plotting helpers
# -----------------------------
def plot_by_severity_scatter_with_ci(df: pd.DataFrame,
                                     group_col: str = 'Severity',
                                     effect_col: str = 'Rate of Change',
                                     pooled_df: pd.DataFrame | None = None,
                                     title: str | None = None,
                                     figsize: Tuple[int, int] = (10, 6)):
    """
    Scatter individual points jittered by group; overlay pooled median/effect with asymmetric CI.
    pooled_df: expected to have columns pooled_effect, ci_lower, ci_upper and index=group_col
    """
    severity_levels = sorted(df[group_col].dropna().unique(), key=str)
    mapping = {sev: i for i, sev in enumerate(severity_levels)}
    df = df.copy()
    df['__grp_idx'] = df[group_col].map(mapping)
    plt.figure(figsize=figsize)
    jitter = 0.08
    x_jittered = df['__grp_idx'] + np.random.uniform(-jitter, jitter, size=len(df))
    plt.scatter(x_jittered, df[effect_col], alpha=0.4)
    # overlay pooled effects
    if pooled_df is not None:
        xs = []
        ys = []
        yerr_lower = []
        yerr_upper = []
        for sev in severity_levels:
            if sev in pooled_df.index:
                row = pooled_df.loc[sev]
                xs.append(mapping[sev])
                ys.append(row['pooled_effect'])
                yerr_lower.append(row['pooled_effect'] - row['ci_lower'])
                yerr_upper.append(row['ci_upper'] - row['pooled_effect'])
            else:
                xs.append(mapping[sev])
                ys.append(np.nan)
                yerr_lower.append(np.nan)
                yerr_upper.append(np.nan)
        yerr = np.vstack([yerr_lower, yerr_upper])
        plt.errorbar(xs, ys, yerr=yerr, fmt='o', color='red', capsize=5, label='Pooled effect (RE)')
    plt.xticks(list(mapping.values()), [f"{s}\n(n={len(df[df[group_col]==s])})" for s in severity_levels])
    plt.xlabel(group_col)
    plt.ylabel(effect_col)
    if title:
        plt.title(title)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.show()
