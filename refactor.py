"""
progress/refactor.py

Helper utilities to clean, transform, compute effect sizes, and plot results
for the PROGRESS notebook.

Contains:
- load_data
- basic_column_cleanup
- parse_time_to_days
- compute_baseline_and_followup_times
- ensure_numeric_and_fill_sd
- compute_rate_of_change
- compute_se_of_standardized_change
- pooled_random_effects
- pooled_by_group
- plot_by_severity_scatter_with_ci
"""
from typing import Iterable, Tuple
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.stats.meta_analysis as meta


# -----------------------------
# I/O and basic cleaning
# -----------------------------
def load_data(path: str, sheet_name: str = "Raw Scores - Cohort specific") -> pd.DataFrame:
    """Load Excel sheet into a DataFrame."""
    return pd.read_excel(path, sheet_name=sheet_name)


def basic_column_cleanup(df: pd.DataFrame) -> pd.DataFrame:
    """Lightweight cleanup: standardize labels and drop verbose columns if present."""
    df = df.copy()
    drop_cols = [
        'Score', 'Output', 'Cognitive test', 'Baseline (mean)', 'Baseline (SD)',
        'Baseline (other reporting)', 'Last FU (mean)', 'Last FU (SD)', 'Last FU (other reporting)'
    ]
    existing = [c for c in drop_cols if c in df.columns]
    if existing:
        df = df.drop(columns=[c for c in existing if c in df.columns])
    if 'Severity' in df.columns:
        df['Severity'] = df['Severity'].replace(
            {'mild': 'Mild', 'mod-sev': 'Moderate-Severe', 'sev': 'Severe', 'mod': 'Moderate'},
            regex=True
        )
    if 'Country of recruitment' in df.columns:
        df['Country of recruitment'] = df['Country of recruitment'].replace({'USA': 'United States'}, regex=True)
    return df


# -----------------------------
# Time parsing helpers
# -----------------------------
def parse_time_to_days(value: object):
    """
    Convert common reporting strings to days.

    Returns:
      float days, np.nan, or a '+N' style string (left for resolution relative to baseline).
    """
    s = str(value).strip()
    if s in ['', 'nan', 'None', 'NaN']:
        return np.nan
    s_low = s.lower()
    # months (approx 30 days)
    m = re.search(r'(\d+(?:\.\d+)?)\s*mos?', s_low)
    if m:
        return float(m.group(1)) * 30.0
    # years
    m = re.search(r'(\d+(?:\.\d+)?)\s*yrs?|\b(\d+(?:\.\d+)?)\s*yr\b', s_low)
    if m:
        val = next((g for g in m.groups() if g), None)
        if val:
            return float(val) * 365.0
    # weeks
    m = re.search(r'(\d+(?:\.\d+)?)\s*wks?|\bwithin\s+(\d+)\s*wks?\b', s_low)
    if m:
        val = next((g for g in m.groups() if g), None)
        return float(val) * 7.0
    # days
    m = re.search(r'(\d+(?:\.\d+)?)\s*days?|\b(\d+(?:\.\d+)?)\s*d\b', s_low)
    if m:
        val = next((g for g in m.groups() if g), None)
        return float(val)
    # hours
    m = re.search(r'(\d+(?:\.\d+)?)\s*hrs?', s_low)
    if m:
        return float(m.group(1)) / 24.0
    # common phrases
    if re.search(r'immediately|on admission|within 48 h', s, flags=re.I):
        return 2.0
    if re.search(r'1-7 days p/i|within 2 wks', s, flags=re.I):
        return 7.0
    # relative plus (like "+30")
    if re.match(r'^\+\d+(?:\.\d+)?$', s):
        return s
    # try numeric fallback
    try:
        return float(s)
    except Exception:
        return np.nan


def compute_baseline_and_followup_times(df: pd.DataFrame,
                                        baseline_col: str = 'Baseline (mean)',
                                        baseline_alt_col: str = 'Baseline (other reporting)',
                                        lastfu_col: str = 'Last FU (mean)',
                                        lastfu_alt_col: str = 'Last FU (other reporting)') -> pd.DataFrame:
    """
    Parse baseline and last-followup time columns into days. Resolve '+N' relative values
    by adding to baseline where possible.
    """
    df = df.copy()
    if baseline_col in df.columns and baseline_alt_col in df.columns:
        df[baseline_col] = df[baseline_col].fillna(df[baseline_alt_col])
    if lastfu_col in df.columns and lastfu_alt_col in df.columns:
        df[lastfu_col] = df[lastfu_col].fillna(df[lastfu_alt_col])
    if baseline_col in df.columns:
        df['BaselineTime(days)'] = df[baseline_col].apply(parse_time_to_days)
    else:
        df['BaselineTime(days)'] = np.nan
    if lastfu_col in df.columns:
        df['LastFUTime_raw'] = df[lastfu_col].apply(parse_time_to_days)
    else:
        df['LastFUTime_raw'] = np.nan

    def resolve_lastfu(row):
        val = row['LastFUTime_raw']
        bl = row.get('BaselineTime(days)', np.nan)
        if isinstance(val, str) and val.startswith('+'):
            try:
                return float(val.lstrip('+')) + float(bl)
            except Exception:
                return np.nan
        if isinstance(val, str) and re.match(r'^\+?\d+(\.\d+)?$', val):
            return float(val.lstrip('+'))
        return val

    df['LastFUTime(days)'] = df.apply(resolve_lastfu, axis=1)
    df['BaselineTime(days)'] = pd.to_numeric(df['BaselineTime(days)'], errors='coerce')
    df['LastFUTime(days)'] = pd.to_numeric(df['LastFUTime(days)'], errors='coerce')
    return df


# -----------------------------
# SD fill and numeric conversions
# -----------------------------
def ensure_numeric_and_fill_sd(df: pd.DataFrame, group_col: str = 'Cog Test Abbreviation') -> pd.DataFrame:
    """
    Ensure BL SD and Last FU SD are numeric and fill missing values using
    group median (by test) then overall median.
    """
    df = df.copy()
    for col in ['BL SD', 'Last FU SD']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            if group_col in df.columns:
                df[col] = df[col].fillna(df.groupby(group_col)[col].transform('median'))
            df[col] = df[col].fillna(df[col].median()).astype(float)
    return df


# -----------------------------
# Effect / SE computations
# -----------------------------
def compute_rate_of_change(df: pd.DataFrame, bl_val_col: str = 'BL value', fu_val_col: str = 'Last FU value') -> pd.DataFrame:
    """Compute standardized rate-of-change: (Last FU - BL) / BL SD and time_interval if available."""
    df = df.copy()
    df['Rate of Change'] = (df[fu_val_col] - df[bl_val_col]) / df['BL SD']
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
      SE_mean_diff = sqrt(SD1^2 / n + SD2^2 / n)
      Var(SD1) ≈ SD1^2 / (2*(n-1))
      Var(d) ≈ (SE_mean_diff / SD1)^2 + ((M2-M1)^2 / SD1^4) * Var(SD1)
    """
    df = df.copy()
    for c in [bl_sd_col, fu_sd_col, bl_val_col, fu_val_col, n_col]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')
    sd1 = df[bl_sd_col]
    sd2 = df[fu_sd_col]
    n = df[n_col].replace(0, np.nan)
    se_mean_diff = np.sqrt((sd1 ** 2) / n + (sd2 ** 2) / n)
    var_sd1 = (sd1 ** 2) / (2.0 * (n - 1))
    var_sd1 = var_sd1.clip(lower=0)
    diff = df[fu_val_col] - df[bl_val_col]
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
    """Pool effects using statsmodels.combine_effects; guard invalid inputs."""
    eff = np.asarray(effects, dtype=float)
    var = np.asarray(variances, dtype=float)
    mask = np.isfinite(eff) & np.isfinite(var) & (var >= 0)
    if mask.sum() == 0:
        return {'effect': np.nan, 'ci_lower': np.nan, 'ci_upper': np.nan, 'tau2': np.nan}
    try:
        res = meta.combine_effects(eff[mask], var[mask], method_re=method_re)
        est = float(res[0])
        ci = res.conf_int(alpha=0.05)
        ci_arr = np.asarray(ci)
        if ci_arr.ndim > 1:
            ci_row = ci_arr[0]
        else:
            ci_row = ci_arr
        return {'effect': est, 'ci_lower': float(ci_row[0]), 'ci_upper': float(ci_row[1]), 'tau2': float(getattr(res, 'tau2', np.nan))}
    except Exception:
        return {'effect': np.nan, 'ci_lower': np.nan, 'ci_upper': np.nan, 'tau2': np.nan}


def pooled_by_group(df: pd.DataFrame, group_col: str = 'Severity', effect_col: str = 'Rate of Change', se_col: str = 'SE Rate') -> pd.DataFrame:
    """Return pooled effect and CI per group (index=group_col)."""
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
                                     pooled_df: pd.DataFrame = None,
                                     title: str = None,
                                     figsize: Tuple[int, int] = (10, 6)) -> None:
    """Scatter of individual points jittered by group and overlay pooled effects with asymmetric CI."""
    severity_levels = sorted(df[group_col].dropna().unique(), key=str)
    mapping = {sev: i for i, sev in enumerate(severity_levels)}
    df = df.copy()
    df['__grp_idx'] = df[group_col].map(mapping)
    plt.figure(figsize=figsize)
    jitter = 0.08
    x_jittered = df['__grp_idx'] + np.random.uniform(-jitter, jitter, size=len(df))
    plt.scatter(x_jittered, df[effect_col], alpha=0.4)
    if pooled_df is not None:
        xs, ys, yerr_lower, yerr_upper = [], [], [], []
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
