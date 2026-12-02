"""
prediction.py — RQ3 analysis (main + all sensitivity configurations).

Reproduces (table numbers refer to the compiled PDF, see README §2.1):
    Tables 12, 13  univariate chi-square comparisons (--univariate)
    Table 15   main full-thread logistic regression (default); Firth estimates are
               reported in the paper text (§6.1), not as a numbered table
    Table 16   classifier CV
    Table 17   feature importance
    Table 18   via --dim_col (four windows); see also rq3_sensitivity.py
    Table 19   via --dim_col + --include_thread_length/--include_experience (see rq3_sensitivity.py)
    Table 21   via --use_density --density_window {full,body,before_newbie_issue_only,before_newbie_all}
               (density features only, without label covariates — matches the paper's computation)
    Table 22   via --restrict_success_issue_comment (row 3 of Table 22); --include_thread_length (row 2)
    Table 23   via --include_experience
    Table 24   via --tertile_experience (tertile cutoffs = 1/3, 2/3 quantiles of log(1+commits),
               rounded to 4.63 / 6.63 in the paper; simplified model in all three tertiles)
    Table 25   via --interaction_experience (full model with raw log(1+commits) and 4 interactions)

Usage examples:
    python prediction.py
    python prediction.py --univariate --output_csv out/univariate
    python prediction.py --use_density --density_window full --output_csv out/t21_full
    python prediction.py --restrict_success_issue_comment --output_csv out/t22_restrict
    python prediction.py --include_experience --output_csv out/t23_main_plus_exp
    python prediction.py --tertile_experience
    python prediction.py --interaction_experience
"""
import argparse
import ast
import os
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
import xgboost as xgb
from scipy import stats
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings('ignore')

DIMENSIONS = [
    'Problem Understanding and Comprehension',
    'Solution Design and Approach',
    'Implementation and Verification Support',
    'Project Environment and Knowledge Foundation',
]
DIM_SHORT = ['PU', 'SD', 'IV', 'PE']

LABEL_CLASSIF_COLS = [
    'issue_type_classification', 'priority_classification', 'difficulty_classification',
    'impact_area_classification', 'theme_classification', 'status_classification',
    'technology_classification',
]
CLASSIF_SHORT = {
    'issue_type_classification': 'issue_type',
    'priority_classification': 'priority',
    'difficulty_classification': 'difficulty',
    'impact_area_classification': 'impact_area',
    'theme_classification': 'theme',
    'status_classification': 'status',
    'technology_classification': 'technology',
}

THREAD_LENGTH_COLS_ISSUE_ONLY = [
    'new_before_comment_count', 'new_before_participant_count',
    'new_before_word_count', 'new_before_days_open',
    'full_comment_count', 'full_participant_count',
    'full_word_count', 'full_days_open',
]
THREAD_LENGTH_COLS_WITH_PR = [
    'new_before_comment_count_with_pr', 'new_before_participant_count_with_pr',
    'new_before_word_count_with_pr', 'new_before_days_open',
    'full_comment_count_with_pr', 'full_participant_count_with_pr',
    'full_word_count_with_pr', 'full_days_open',
]
EXPERIENCE_COLS = ['commit_count_log', 'account_age_years', 'contributed_repos_count']

DIM_COL_OPTIONS = [
    'data_dimensions',
    'body_dimensions',
    'before_newbie_issue_only_dimensions',
    'before_newbie_all_dimensions',
    'body_plus_before_newbie_issue_only_dimensions',
    'body_plus_before_newbie_all_dimensions',
]
DENSITY_WINDOWS = ['body', 'before_newbie_issue_only', 'before_newbie_all', 'full']

CLASSIFIERS = ['random_forest', 'xgboost', 'logistic_regression', 'mlp', 'knn']
RANDOM_SEED = 42
N_SPLITS = 10


# ---------- Firth ----------
class FirthLogisticRegressionCustom:
    def __init__(self, max_iter=5000, tol=1e-8):
        self.max_iter = max_iter
        self.tol = tol
        self.coef_ = None
        self.intercept_ = None
        self.se_ = None
        self.p_values_ = None
        self.feature_conf_int_ = None

    def fit(self, X, y):
        n, p = X.shape
        Xd = np.column_stack([np.ones(n), X])
        try:
            lr = LogisticRegression(penalty='l2', C=1e6, solver='lbfgs', max_iter=5000)
            lr.fit(X, y)
            init = np.concatenate([[lr.intercept_[0]], lr.coef_[0]])
        except Exception:
            init = np.zeros(p + 1)

        def neg_pen(beta):
            eta = Xd @ beta
            mu = np.clip(expit(eta), 1e-10, 1 - 1e-10)
            ll = np.sum(y * np.log(mu) + (1 - y) * np.log(1 - mu))
            W = np.clip(mu * (1 - mu), 1e-10, 1 - 1e-10)
            F = (Xd.T * W) @ Xd
            sign, logdet = np.linalg.slogdet(F)
            return -(ll + 0.5 * logdet) if sign > 0 else 1e10

        res = minimize(neg_pen, init, method='L-BFGS-B',
                       options={'maxiter': self.max_iter, 'gtol': self.tol, 'ftol': 1e-12})
        beta = res.x
        self.intercept_, self.coef_ = beta[0], beta[1:]
        eta = Xd @ beta
        W = np.clip(expit(eta) * (1 - expit(eta)), 1e-10, 1 - 1e-10)
        F = (Xd.T * W) @ Xd
        try:
            cov = np.linalg.inv(F)
        except np.linalg.LinAlgError:
            cov = np.linalg.pinv(F)
        se = np.sqrt(np.diag(cov))
        z = beta / se
        pv = 2 * (1 - stats.norm.cdf(np.abs(z)))
        self.se_, self.p_values_ = se[1:], pv[1:]
        za = stats.norm.ppf(0.975)
        ci = np.column_stack([beta - za * se, beta + za * se])
        self.feature_conf_int_ = ci[1:]
        return self

    def predict_proba(self, X):
        p = expit(X @ self.coef_ + self.intercept_)
        return np.column_stack([1 - p, p])


def hosmer_lemeshow(y, p, g=10):
    df = pd.DataFrame({'y': y, 'p': p})
    try:
        df['d'] = pd.qcut(df['p'], g, duplicates='drop')
    except Exception:
        return float('nan'), float('nan')
    obs = df.groupby('d')['y'].sum()
    exp = df.groupby('d')['p'].sum()
    n = df.groupby('d').size()
    hl = np.sum((obs - exp) ** 2 / (exp * (1 - exp / n)))
    return hl, 1 - stats.chi2.cdf(hl, len(obs) - 2)


def parse_dims(s):
    if s is None:
        return []
    try:
        if pd.isna(s):
            return []
    except (TypeError, ValueError):
        pass
    s = str(s).strip()
    if not s or s.lower() in ('nan', 'none', '[]'):
        return []
    if s.startswith('['):
        try:
            v = ast.literal_eval(s)
            if isinstance(v, list):
                return [str(x).strip() for x in v]
        except Exception:
            pass
        s = s.strip('[]').replace("'", '').replace('"', '')
    return [x.strip() for x in s.split(',') if x.strip()]


def extract_dim_features(df, col):
    if col not in df.columns:
        raise ValueError(f'Missing dim column: {col}. '
                         f'Available: {[c for c in DIM_COL_OPTIONS if c in df.columns]}')
    X = np.zeros((len(df), 4))
    for i, s in enumerate(df[col]):
        dims = parse_dims(s)
        for j, d in enumerate(DIMENSIONS):
            if d in dims:
                X[i, j] = 1
    return X, [f'dim_{s}' for s in DIM_SHORT]


def extract_density_features(df, window):
    cols = [f'{window}_density_{d}' for d in DIM_SHORT]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f'Missing density columns for window={window}: {missing}')
    X = df[cols].apply(pd.to_numeric, errors='coerce').fillna(0).values
    X = np.log1p(X)
    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd[sd == 0] = 1.0
    X = (X - mu) / sd
    return X, [f'density_{window}_{d}' for d in DIM_SHORT]


def extract_label_features(df):
    uniq = defaultdict(set)
    for c in LABEL_CLASSIF_COLS:
        if c not in df.columns:
            continue
        for v in df[c].dropna():
            for x in parse_dims(v):
                uniq[c].add(x)
    names = []
    for c in LABEL_CLASSIF_COLS:
        for x in sorted(uniq[c]):
            names.append(f'{CLASSIF_SHORT[c]}::{x}')
    X = np.zeros((len(df), len(names)))
    for i, (_, row) in enumerate(df.iterrows()):
        k = 0
        for c in LABEL_CLASSIF_COLS:
            row_cats = set(parse_dims(row.get(c, '')))
            for x in sorted(uniq[c]):
                if x in row_cats:
                    X[i, k] = 1
                k += 1
    return X, names


def extract_thread_length(df, use_pr=False):
    cols = THREAD_LENGTH_COLS_WITH_PR if use_pr else THREAD_LENGTH_COLS_ISSUE_ONLY
    X = np.zeros((len(df), len(cols)))
    missing = []
    for j, c in enumerate(cols):
        if c in df.columns:
            X[:, j] = pd.to_numeric(df[c], errors='coerce').fillna(0).values
        else:
            missing.append(c)
    if missing:
        print(f'[warn] missing thread-length columns: {missing}')
    return X, cols


def extract_experience(df):
    X = np.zeros((len(df), len(EXPERIENCE_COLS)))
    for j, c in enumerate(EXPERIENCE_COLS):
        if c in df.columns:
            X[:, j] = pd.to_numeric(df[c], errors='coerce').fillna(0).values
    return X, EXPERIENCE_COLS


def prepare_features(df, dim_col, use_density, density_window,
                     use_pr_thread, include_thread_length, include_experience):
    blocks, names = [], []
    if use_density:
        Xd, nd = extract_density_features(df, density_window)
    else:
        Xd, nd = extract_dim_features(df, dim_col)
    blocks.append(Xd); names += nd
    # The density-based operationalization (Table 21) uses only the four density
    # features, without the 37 label covariates (per the paper's computation).
    if not use_density:
        Xl, nl = extract_label_features(df); blocks.append(Xl); names += nl
    else:
        nl = []
    if include_thread_length:
        Xt, nt = extract_thread_length(df, use_pr=use_pr_thread)
        blocks.append(Xt); names += nt
    if include_experience:
        Xe, ne = extract_experience(df); blocks.append(Xe); names += ne
    X = np.hstack(blocks)
    y = df['success'].values.astype(int)
    print(f'[features] dim={"density:" + density_window if use_density else dim_col} '
          f'({len(nd)}), label={len(nl)}, '
          f'thread_len={"on" if include_thread_length else "off"}, '
          f'experience={"on" if include_experience else "off"}')
    print(f'[features] X shape={X.shape}, positives={y.sum()}/{len(y)}')
    return X, y, names, nd


def create_clf(name):
    if name == 'xgboost':
        return xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                                 random_state=RANDOM_SEED, eval_metric='logloss',
                                 verbosity=0, use_label_encoder=False)
    if name == 'logistic_regression':
        return LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)
    if name == 'random_forest':
        return RandomForestClassifier(n_estimators=100, max_depth=10,
                                      random_state=RANDOM_SEED, n_jobs=-1)
    if name == 'knn':
        return KNeighborsClassifier(n_neighbors=5)
    if name == 'mlp':
        return MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=500,
                             early_stopping=True, random_state=RANDOM_SEED)
    raise ValueError(name)


def evaluate_clf(X, y, clf, n_splits=N_SPLITS):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    M = {k: [] for k in ['accuracy', 'precision', 'recall', 'f1', 'auc']}
    for tr, te in skf.split(X, y):
        m = create_clf(clf); m.fit(X[tr], y[tr])
        p = m.predict(X[te])
        pr = m.predict_proba(X[te])[:, 1] if hasattr(m, 'predict_proba') else None
        M['accuracy'].append(accuracy_score(y[te], p))
        M['precision'].append(precision_score(y[te], p, zero_division=0))
        M['recall'].append(recall_score(y[te], p, zero_division=0))
        M['f1'].append(f1_score(y[te], p, zero_division=0))
        if pr is not None:
            M['auc'].append(roc_auc_score(y[te], pr))
    return {k: (float(np.mean(v)), float(np.std(v))) for k, v in M.items() if v}


def run_logistic(X, y, names, dim_names, use_density=False):
    Xs = sm.add_constant(X)
    null = sm.Logit(y, np.ones((len(y), 1))).fit(disp=0)
    # The density operationalization (Table 21) matches the paper's computation,
    # which used the default Newton optimizer; other runs use BFGS.
    fit_kwargs = {} if use_density else {'method': 'bfgs', 'maxiter': 500}
    try:
        result = sm.Logit(y, Xs).fit(disp=0, **fit_kwargs)
    except Exception as e:
        print(f'[logit] failed: {e}')
        result = None

    firth = FirthLogisticRegressionCustom().fit(X, y)
    fb = np.insert(firth.coef_, 0, firth.intercept_)
    fci = firth.feature_conf_int_
    fp = firth.p_values_
    firth_df = pd.DataFrame({
        'feature': ['const'] + names,
        'odds_ratio_firth': np.exp(fb),
        'ci_lower_firth': np.exp(np.concatenate([[np.nan], fci[:, 0]])),
        'ci_upper_firth': np.exp(np.concatenate([[np.nan], fci[:, 1]])),
        'p_value_firth': np.concatenate([[np.nan], fp]),
    })

    coef_df = None
    fit = {}
    if result is not None:
        params = np.array(result.params); bse = np.array(result.bse)
        pv = np.array(result.pvalues)
        ci = result.conf_int()
        lo = np.array(ci.iloc[:, 0]) if hasattr(ci, 'iloc') else ci[:, 0]
        hi = np.array(ci.iloc[:, 1]) if hasattr(ci, 'iloc') else ci[:, 1]
        _, q, _, _ = multipletests(pv[1:], method='fdr_bh')
        qv = np.insert(q, 0, np.nan)
        coef_df = pd.DataFrame({
            'feature': ['const'] + names,
            'coef': params, 'odds_ratio': np.exp(params),
            'ci_lower': np.exp(lo), 'ci_upper': np.exp(hi),
            'p_value': pv, 'q_value': qv,
        })
        coef_df.loc[0, ['odds_ratio', 'ci_lower', 'ci_upper']] = np.nan
        hl, hlp = hosmer_lemeshow(y, result.predict())
        fit = {'AIC_null': null.aic, 'AIC_full': result.aic,
               'McFadden_R2': 1 - result.llf / null.llf, 'HL_chi2': hl, 'HL_p': hlp}
    return coef_df, firth_df, fit


def print_dim_ors(coef_df, dim_names):
    print(f'\n=== Standard logistic (dimension ORs) ===')
    print(f"{'Dimension':<50} {'OR':>8} {'95% CI':>22} {'p':>11} {'q':>11}")
    for _, row in coef_df[coef_df['feature'].isin(dim_names)].iterrows():
        ci = f"[{row['ci_lower']:.3f}, {row['ci_upper']:.3f}]"
        print(f"{row['feature']:<50} {row['odds_ratio']:>8.3f} {ci:>22} "
              f"{row['p_value']:>11.2e} {row['q_value']:>11.2e}")


def run_tertile(df, dim_col):
    """Table 24 — tertile-stratified regression (simplified: dim indicators only).

    Matches the paper's computation: tertile cutoffs are the 1/3 and 2/3 quantiles
    of log(1+commits) (rounded to 4.63 / 6.63 in the paper), bins are right-closed,
    and all three tertiles use the simplified model (dimension indicators only).
    """
    if 'commit_count_log' not in df.columns:
        raise ValueError('commit_count_log not found; cannot run --tertile_experience')
    X_dim, names_dim = extract_dim_features(df, dim_col)
    y = df['success'].values.astype(int)
    exp = pd.to_numeric(df['commit_count_log'], errors='coerce').fillna(0).values
    cuts = np.quantile(exp, [1 / 3, 2 / 3])
    tert = pd.cut(exp, [-np.inf, cuts[0], cuts[1], np.inf],
                  labels=[0, 1, 2]).astype(int)
    rows = []
    for t, label in enumerate(['Low', 'Mid', 'High']):
        m = tert == t
        n = int(m.sum()); s = int(y[m].sum())
        if n < 20 or s == 0 or s == n:
            rows.append({'tertile': label, 'N': n, 'successes': s,
                         **{f'{d}_OR': np.nan for d in DIM_SHORT},
                         **{f'{d}_p': np.nan for d in DIM_SHORT}})
            continue
        try:
            res = sm.Logit(y[m], sm.add_constant(X_dim[m])).fit(disp=0, method='bfgs', maxiter=300)
            ors = np.exp(res.params[1:]); ps = res.pvalues[1:]
        except Exception:
            ors = [np.nan] * 4; ps = [np.nan] * 4
        rows.append({'tertile': label, 'N': n, 'successes': s,
                     **{f'{DIM_SHORT[j]}_OR': float(ors[j]) for j in range(4)},
                     **{f'{DIM_SHORT[j]}_p': float(ps[j]) for j in range(4)}})
    out = pd.DataFrame(rows)
    print('\n=== Table 24 (tertile-stratified, simplified model) ===')
    print(f'[tertile] cutoffs on commit_count_log: {cuts}')
    print(out.to_string(index=False))
    return out


def run_interaction(df, dim_col):
    """Table 25 — dim x experience interaction (full model: dim + 37 labels + exp + 4 interactions).

    Matches the paper's computation: experience enters as the raw log(1+commits)
    value (not standardized), and the interaction terms are dim * exp.
    """
    if 'commit_count_log' not in df.columns:
        raise ValueError('commit_count_log not found; cannot run --interaction_experience')
    X_dim, _ = extract_dim_features(df, dim_col)
    X_lab, lab_names = extract_label_features(df)
    exp = pd.to_numeric(df['commit_count_log'], errors='coerce').fillna(0).values
    X_int = X_dim * exp[:, None]
    X = np.hstack([X_dim, X_lab, exp[:, None], X_int])
    names = ([f'dim_{d}' for d in DIM_SHORT] + lab_names +
             ['experience'] + [f'{d}_x_exp' for d in DIM_SHORT])
    y = df['success'].values.astype(int)
    try:
        m = sm.Logit(y, sm.add_constant(X)).fit(disp=0, method='bfgs', maxiter=1000)
    except Exception as e:
        print(f'[interaction] failed: {e}')
        return None
    params = m.params[1:]; ci = m.conf_int()[1:]; ps = m.pvalues[1:]
    _, q, _, _ = multipletests(ps, method='fdr_bh')
    out = pd.DataFrame({
        'term': names,
        'OR': np.exp(params),
        'ci_lower': np.exp(ci[:, 0] if hasattr(ci, 'shape') else [x[0] for x in ci]),
        'ci_upper': np.exp(ci[:, 1] if hasattr(ci, 'shape') else [x[1] for x in ci]),
        'p': ps, 'q': q,
    })
    print('\n=== Table 25 (dim x experience interaction; dims + experience + interactions shown) ===')
    show = out.iloc[list(range(4)) + [len(out) - 5, len(out) - 4, len(out) - 3, len(out) - 2, len(out) - 1]]
    print(show.to_string(index=False))
    return out


def resolve_resolver_col(df_success):
    for c in ('resolver', 'closed_by', 'merged_by', 'key_user'):
        if c in df_success.columns:
            return c
    return None


def run_univariate(df, out_dir='out'):
    """Univariate chi-square (Yates-corrected) comparisons of the four dimension
    indicators and the 37 label dummies between successful and unsuccessful GFIs,
    with Benjamini--Hochberg FDR computed across all 41 tests.
    Reproduces Tables 12 and 13 of the compiled paper."""
    Xd, dn = extract_dim_features(df, 'data_dimensions')
    Xl, ln = extract_label_features(df)
    n_succ = int(df['success'].sum())
    n_fail = int(len(df) - n_succ)
    mask_s = df['success'].values == 1
    Xd_s, Xd_f = Xd[mask_s], Xd[~mask_s]
    Xl_s, Xl_f = Xl[mask_s], Xl[~mask_s]

    recs = []
    for j, d in enumerate(dn):
        a = int(Xd_s[:, j].sum())
        b = int(Xd_f[:, j].sum())
        # chi2_contingency applies Yates' correction by default, matching the paper.
        chi2, p, _, _ = stats.chi2_contingency(
            np.array([[a, n_succ - a], [b, n_fail - b]]))
        recs.append((d, a / n_succ, b / n_fail, chi2, p))
    for j, n in enumerate(ln):
        a = int(Xl_s[:, j].sum())
        b = int(Xl_f[:, j].sum())
        chi2, p, _, _ = stats.chi2_contingency(
            np.array([[a, n_succ - a], [b, n_fail - b]]))
        recs.append((n, a / n_succ, b / n_fail, chi2, p))
    q = multipletests([r[4] for r in recs], method='fdr_bh')[1]

    out = pd.DataFrame([dict(feature=r[0], success=r[1], failure=r[2],
                             delta=r[1] - r[2], chi2=r[3], p_value=r[4],
                             q_value=qv)
                        for r, qv in zip(recs, q)])
    dim_df = out[out['feature'].str.startswith('dim_')]
    lab_df = out[~out['feature'].str.startswith('dim_')]

    print('\n=== Univariate comparison: dimension presence (Table 12) ===')
    print(f"{'Dimension':<10} {'Success':>9} {'Failure':>9} {'Delta':>8} "
          f"{'chi2':>9} {'p':>11} {'q':>11}")
    for _, r in dim_df.iterrows():
        print(f"{r['feature']:<10} {r['success']:>9.3f} {r['failure']:>9.3f} "
              f"{r['delta']:>8.3f} {r['chi2']:>9.2f} {r['p_value']:>11.3e} "
              f"{r['q_value']:>11.3e}")

    print('\n=== Univariate comparison: labels with q < 0.05 (Table 13) ===')
    print(f"{'Feature':<42} {'Success':>9} {'Failure':>9} {'Delta':>8} "
          f"{'chi2':>9} {'p':>11} {'q':>11}")
    for _, r in lab_df[lab_df['q_value'] < 0.05].iterrows():
        print(f"{r['feature']:<42} {r['success']:>9.3f} {r['failure']:>9.3f} "
              f"{r['delta']:>8.3f} {r['chi2']:>9.2f} {r['p_value']:>11.3e} "
              f"{r['q_value']:>11.3e}")

    os.makedirs(out_dir, exist_ok=True)
    dim_df.to_csv(os.path.join(out_dir, 'univariate_dim.csv'), index=False)
    lab_df.to_csv(os.path.join(out_dir, 'univariate_labels.csv'), index=False)
    print(f'[csv] univariate outputs written to {out_dir}/')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--success', default='gfi_iss_data_v2.xlsx')
    ap.add_argument('--failure', default='rq3/gfi_fail_data_v2.xlsx')
    ap.add_argument('--dim_col', default='data_dimensions', choices=DIM_COL_OPTIONS)
    ap.add_argument('--use_density', action='store_true')
    ap.add_argument('--density_window', default='full', choices=DENSITY_WINDOWS)
    ap.add_argument('--include_thread_length', action='store_true')
    ap.add_argument('--use_pr_thread', action='store_true')
    ap.add_argument('--include_experience', action='store_true')
    ap.add_argument('--restrict_success_issue_comment', action='store_true')
    ap.add_argument('--tertile_experience', action='store_true')
    ap.add_argument('--interaction_experience', action='store_true')
    ap.add_argument('--univariate', action='store_true',
                    help='Run the univariate chi-square comparisons (Tables 12, 13) and exit.')
    ap.add_argument('--output_csv', default=None,
                    help='If set, write the dimension OR table (and other structural outputs) to CSV files in this directory.')
    args = ap.parse_args()

    if args.output_csv:
        os.makedirs(args.output_csv, exist_ok=True)

    print(f'\n=== RQ3 run ===')
    print(f'    dim_col={args.dim_col} use_density={args.use_density} '
          f'density_window={args.density_window}')
    print(f'    thread_length={args.include_thread_length} (use_pr={args.use_pr_thread}), '
          f'experience={args.include_experience}')
    print(f'    restrict_success_issue_comment={args.restrict_success_issue_comment}')
    print(f'    tertile={args.tertile_experience}  interaction={args.interaction_experience}')

    df_s = pd.read_excel(args.success); df_s['success'] = 1
    df_f = pd.read_excel(args.failure); df_f['success'] = 0

    if args.restrict_success_issue_comment:
        if 'newbie_source' not in df_s.columns:
            raise ValueError('newbie_source not in success table; cannot apply --restrict_success_issue_comment')
        mask = df_s['newbie_source'].fillna('').astype(str).str.strip() == 'issue_comment'
        n_before = len(df_s)
        df_s = df_s[mask].copy()
        print(f'[restrict] success group restricted: {n_before} -> {len(df_s)}')

    df = pd.concat([df_s, df_f], ignore_index=True, sort=False)
    print(f'    success={len(df_s)}, failure={len(df_f)}')

    if args.univariate:
        run_univariate(df, args.output_csv or 'out')
        return

    if args.tertile_experience:
        out = run_tertile(df, args.dim_col)
        if args.output_csv and out is not None:
            out.to_csv(os.path.join(args.output_csv, 'tertile.csv'), index=False)
        return
    if args.interaction_experience:
        out = run_interaction(df, args.dim_col)
        if args.output_csv and out is not None:
            out.to_csv(os.path.join(args.output_csv, 'interaction.csv'), index=False)
        return

    X, y, names, dim_names = prepare_features(
        df, args.dim_col, args.use_density, args.density_window,
        args.use_pr_thread, args.include_thread_length, args.include_experience)

    coef_df, firth_df, fit = run_logistic(X, y, names, dim_names,
                                          use_density=args.use_density)
    print_dim_ors(coef_df, dim_names)

    print(f'\n=== Firth logistic (dimension ORs) ===')
    print(f"{'Dimension':<50} {'OR':>8} {'95% CI':>22} {'p':>11}")
    for _, row in firth_df[firth_df['feature'].isin(dim_names)].iterrows():
        ci = f"[{row['ci_lower_firth']:.3f}, {row['ci_upper_firth']:.3f}]"
        print(f"{row['feature']:<50} {row['odds_ratio_firth']:>8.3f} {ci:>22} "
              f"{row['p_value_firth']:>11.2e}")

    if fit:
        print(f"\nAIC null={fit['AIC_null']:.2f}, full={fit['AIC_full']:.2f}, "
              f"McFadden R2={fit['McFadden_R2']:.4f}, "
              f"HL chi2={fit['HL_chi2']:.2f} (p={fit['HL_p']:.3f})")

    if args.output_csv:
        if coef_df is not None:
            coef_df.to_csv(os.path.join(args.output_csv, 'logistic_standard.csv'), index=False)
        firth_df.to_csv(os.path.join(args.output_csv, 'logistic_firth.csv'), index=False)
        print(f'[csv] outputs written to {args.output_csv}/')

    print(f'\n=== Classifier CV (10-fold) ===')
    np.random.seed(RANDOM_SEED)
    idx = np.random.permutation(len(X))
    Xs, ys = X[idx], y[idx]
    for clf in CLASSIFIERS:
        res = evaluate_clf(Xs, ys, clf)
        print(f"  {clf:<22} F1={res['f1'][0]:.3f}  AUC={res.get('auc', (np.nan,))[0]:.3f}")

    print(f'\n=== Feature importance (RF) ===')
    m = create_clf('random_forest'); m.fit(X, y)
    imp = pd.DataFrame({'feature': names, 'importance': m.feature_importances_})
    imp = imp.sort_values('importance', ascending=False)
    for _, row in imp.head(15).iterrows():
        print(f'  {row["feature"]:<50} {row["importance"]:.4f}')


if __name__ == '__main__':
    main()
