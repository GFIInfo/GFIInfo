"""
appendix_misclassification.py — Appendix E.

Identifies the 48 boundary GFIs (resolver == newbie_actor AND
newbie_source == 'issue_comment'), then re-estimates the main regression
after moving them from the unsuccessful to the successful group.

The resolver column name varies across datasets; pass --resolver_col to
specify it, otherwise the script probes resolver -> closed_by -> merged_by -> key_user
and raises an explicit error if none is present.

Reads:  gfi_iss_data_v2.xlsx, rq3/gfi_fail_data_v2.xlsx
Writes: appendix_misclassification.csv
"""
import argparse
import ast
from collections import defaultdict

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

DIMS = [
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


def _parse(s):
    if pd.isna(s) or not str(s).strip():
        return []
    s = str(s).strip()
    if s.startswith('['):
        try:
            v = ast.literal_eval(s)
            return [str(x).strip() for x in v]
        except Exception:
            pass
        s = s.strip('[]').replace("'", '').replace('"', '')
    return [x.strip() for x in s.split(',') if x.strip()]


def _build_dim(df):
    X = np.zeros((len(df), 4))
    for i, s in enumerate(df['data_dimensions']):
        dims = set(_parse(s))
        for j, d in enumerate(DIMS):
            if d in dims:
                X[i, j] = 1
    return X


def _build_labels(df):
    uniq = defaultdict(set)
    for c in LABEL_CLASSIF_COLS:
        if c not in df.columns:
            continue
        for v in df[c].dropna():
            for x in _parse(v):
                uniq[c].add(x)
    names = []
    for c in LABEL_CLASSIF_COLS:
        for x in sorted(uniq[c]):
            names.append(f'{CLASSIF_SHORT[c]}::{x}')
    X = np.zeros((len(df), len(names)))
    for i, (_, row) in enumerate(df.iterrows()):
        k = 0
        for c in LABEL_CLASSIF_COLS:
            row_cats = set(_parse(row.get(c, '')))
            for x in sorted(uniq[c]):
                if x in row_cats:
                    X[i, k] = 1
                k += 1
    return X, names


def _fit(X, y):
    m = sm.Logit(y, sm.add_constant(X)).fit(disp=0, method='bfgs', maxiter=500)
    pv = m.pvalues[1:]
    _, q, _, _ = multipletests(pv, method='fdr_bh')
    out = {}
    for j in range(4):
        ci = m.conf_int()[j + 1]
        out[DIM_SHORT[j]] = {
            'OR': float(np.exp(m.params[j + 1])),
            'ci_lower': float(np.exp(ci[0])),
            'ci_upper': float(np.exp(ci[1])),
            'p': float(pv[j]),
            'q': float(q[j]),
        }
    return out


def resolve_resolver_col(df, override=None):
    if override:
        if override not in df.columns:
            raise ValueError(f'--resolver_col={override!r} not in columns; '
                             f'available: {list(df.columns)[:30]}')
        return override
    for c in ('resolver', 'closed_by', 'merged_by', 'key_user'):
        if c in df.columns:
            return c
    raise ValueError('No resolver column found. Pass --resolver_col. '
                     'Checked: resolver, closed_by, merged_by, key_user. '
                     f'Available columns: {list(df.columns)[:30]}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--success', default='gfi_iss_data_v2.xlsx')
    ap.add_argument('--failure', default='rq3/gfi_fail_data_v2.xlsx')
    ap.add_argument('--resolver_col', default=None)
    args = ap.parse_args()

    df_s = pd.read_excel(args.success); df_s['success'] = 1
    df_f = pd.read_excel(args.failure); df_f['success'] = 0

    rcol = resolve_resolver_col(df_f, args.resolver_col)
    print(f'[resolver] using column {rcol!r}')

    # Identify boundary cases
    mask = (
        df_f[rcol].fillna('').astype(str).str.strip()
        == df_f['newbie_actor'].fillna('').astype(str).str.strip()
    ) & (
        df_f['newbie_source'].fillna('').astype(str).str.strip() == 'issue_comment'
    )
    n_boundary = int(mask.sum())
    n_resolver_eq = int((
        df_f[rcol].fillna('').astype(str).str.strip()
        == df_f['newbie_actor'].fillna('').astype(str).str.strip()
    ).sum())
    print(f'Boundary GFIs (resolver == newbie_actor AND newbie_source == issue_comment): '
          f'{n_boundary} / {len(df_f)}')
    print(f'Of which resolver == newbie_actor only: {n_resolver_eq}')

    # Baseline
    df_base = pd.concat([df_s, df_f], ignore_index=True, sort=False)
    X_dim_base = _build_dim(df_base)
    X_lab_base, _ = _build_labels(df_base)
    X_base = np.hstack([X_dim_base, X_lab_base])
    base = _fit(X_base, df_base['success'].values.astype(int))

    # Reclassified: move the 48 boundary GFIs from the unsuccessful to the successful group
    # and re-fit the same full model (four dimension indicators + 37 issue-attribute covariates),
    # per the method stated in Appendix E of the paper.
    df_f_reclass = df_f[mask].copy()
    df_f_reclass['success'] = 1
    df_f_remain = df_f[~mask].copy()
    df_aug_s = pd.concat([df_s, df_f_reclass], ignore_index=True)
    df_aug = pd.concat([df_aug_s, df_f_remain], ignore_index=True, sort=False)
    # same label vocabulary as baseline (identical rows, only the success flag moves)
    X_lab_aug, _ = _build_labels(df_aug)
    X_aug = np.hstack([_build_dim(df_aug), X_lab_aug])
    reclass = _fit(X_aug, df_aug['success'].values.astype(int))

    print('\n=== Sensitivity check: boundary GFIs moved to success ===')
    print(f'Group proportions: {len(df_s)}:{len(df_f)} '
          f'-> {len(df_aug_s)}:{len(df_f_remain)}')
    print(f"\n{'Dim':<5} {'main OR':>10} {'reclass OR':>12} {'rel diff':>10}")
    rows = []
    for s in DIM_SHORT:
        or_b = base[s]['OR']; or_r = reclass[s]['OR']
        # paper convention: relative change computed on the ORs rounded to 3 decimals
        rel = (round(or_r, 3) - round(or_b, 3)) / round(or_b, 3) * 100
        print(f'{s:<5} {or_b:>10.3f} {or_r:>12.3f} {rel:>+9.1f}%')
        rows.append({
            'dimension': s,
            'main_or': round(or_b, 3),
            'main_p': base[s]['p'], 'main_q': base[s]['q'],
            'reclass_or': round(or_r, 3),
            'reclass_p': reclass[s]['p'], 'reclass_q': reclass[s]['q'],
            'rel_diff_pct': round(rel, 1),
        })
    pd.DataFrame(rows).to_csv('appendix_misclassification.csv', index=False)
    print('-> appendix_misclassification.csv')


if __name__ == '__main__':
    main()
