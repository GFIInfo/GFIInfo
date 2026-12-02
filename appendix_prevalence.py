"""
appendix_prevalence.py — Appendix A: two-group prevalence of the 12 categories and 4 dimensions
(Tables 26, 27).

Reads:  gfi_iss_data_v2.xlsx, rq3/gfi_fail_data_v2.xlsx
Writes: appendix_prevalence_category.csv   (Table 26)
        appendix_prevalence_dimension.csv  (Table 27)
"""
import ast
import pandas as pd

DIM_CATS = {
    'Problem Understanding and Comprehension': [
        'Problem Reproduction and Validation',
        'Context and Root Cause Analysis',
        'Expected Behavior and Scope',
    ],
    'Solution Design and Approach': [
        'Solution Strategy Guidance',
        'Implementation Reference and Planning',
        'Solution Validation and Approval',
    ],
    'Implementation and Verification Support': [
        'Technical Implementation Guidance',
        'Testing and Verification',
    ],
    'Project Environment and Knowledge Foundation': [
        'Quality and Standards',
        'Documentation and References',
        'Workflow and Process Support',
        'Environment and Tool Setup',
    ],
}


def _parse(s):
    if pd.isna(s) or not str(s).strip():
        return set()
    s = str(s).strip()
    if s.startswith('['):
        try:
            v = ast.literal_eval(s)
            return {str(x).strip() for x in v}
        except Exception:
            pass
        s = s.strip('[]').replace("'", '').replace('"', '')
    return {x.strip() for x in s.split(',') if x.strip()}


def _ensure_data_categories(df, path):
    if 'data_categories' in df.columns:
        return df
    raise ValueError(f'{path} missing data_categories')


def _count_presence(df, target_set):
    return sum(1 for s in df['data_categories'] if _parse(s) & target_set)


def main():
    df_s = _ensure_data_categories(pd.read_excel('gfi_iss_data_v2.xlsx'),
                                   'gfi_iss_data_v2.xlsx')
    df_f = _ensure_data_categories(pd.read_excel('rq3/gfi_fail_data_v2.xlsx'),
                                   'rq3/gfi_fail_data_v2.xlsx')
    n_s, n_f = len(df_s), len(df_f)

    rows = []
    for dim, cats in DIM_CATS.items():
        for cat in cats:
            n_sc = _count_presence(df_s, {cat})
            n_fc = _count_presence(df_f, {cat})
            pct_s = round(100 * n_sc / n_s, 1)
            pct_f = round(100 * n_fc / n_f, 1)
            rows.append({
                'dimension': dim, 'category': cat,
                'success_n': n_sc, 'success_pct': pct_s,
                'failure_n': n_fc, 'failure_pct': pct_f,
                # paper convention: delta = difference of the rounded percentages
                'diff_pp': round(pct_s - pct_f, 1),
            })
    pd.DataFrame(rows).to_csv('appendix_prevalence_category.csv', index=False)
    print('-> appendix_prevalence_category.csv   (Table 26)')

    rows_dim = []
    for dim, cats in DIM_CATS.items():
        n_sd = _count_presence(df_s, set(cats))
        n_fd = _count_presence(df_f, set(cats))
        pct_s = round(100 * n_sd / n_s, 1)
        pct_f = round(100 * n_fd / n_f, 1)
        rows_dim.append({
            'dimension': dim,
            'success_pct': pct_s,
            'failure_pct': pct_f,
            'diff_pp': round(pct_s - pct_f, 1),
        })
    pd.DataFrame(rows_dim).to_csv('appendix_prevalence_dimension.csv', index=False)
    print('-> appendix_prevalence_dimension.csv  (Table 27)')


if __name__ == '__main__':
    main()
