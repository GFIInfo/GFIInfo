"""
appendix_label_dummies.py — Appendix B (Table 28): composition of the 37 label dummies.

Side output `appendix_difficulty_priority.csv` reproduces the distribution reported in
Table 8 of the paper (difficulty and priority distribution within each outcome group).

Reads:  gfi_iss_data_v2.xlsx, rq3/gfi_fail_data_v2.xlsx
Writes: appendix_label_dummies.csv         (Table 28)
        appendix_difficulty_priority.csv   (Table 8)
"""
import ast
import pandas as pd

CLASSIFS = [
    'issue_type_classification', 'priority_classification', 'difficulty_classification',
    'impact_area_classification', 'theme_classification', 'status_classification',
    'technology_classification',
]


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


def main():
    df_s = pd.read_excel('gfi_iss_data_v2.xlsx')
    df_f = pd.read_excel('rq3/gfi_fail_data_v2.xlsx')
    n_s, n_f = len(df_s), len(df_f)

    # --- Table 28: per-label counts ---
    labels = {}
    for c in CLASSIFS:
        uniq = set()
        for df in (df_s, df_f):
            if c in df.columns:
                for v in df[c].dropna():
                    uniq.update(_parse(v))
        labels[c] = sorted(uniq)

    total = sum(len(v) for v in labels.values())
    print(f'Total label dummies: {total} (expected 37)')

    rows = []
    for c in CLASSIFS:
        for lbl in labels[c]:
            n_sc = sum(1 for s in df_s[c] if lbl in _parse(s))
            n_fc = sum(1 for s in df_f[c] if lbl in _parse(s))
            pct_s = round(100 * n_sc / n_s, 1)
            pct_f = round(100 * n_fc / n_f, 1)
            rows.append({
                'classification': c, 'label': lbl,
                'success_n': n_sc, 'success_pct': pct_s,
                'failure_n': n_fc, 'failure_pct': pct_f,
                # paper convention: delta = difference of the rounded percentages
                'diff_pp': round(pct_s - pct_f, 1),
            })
    pd.DataFrame(rows).to_csv('appendix_label_dummies.csv', index=False)
    print(f'-> appendix_label_dummies.csv   (Table 28, {len(rows)} rows)')

    # --- Table 8: difficulty & priority distribution within each group ---
    dp_rows = []
    for cls, display in [('difficulty_classification', 'Difficulty'),
                         ('priority_classification', 'Priority')]:
        if cls not in df_s.columns or cls not in df_f.columns:
            continue
        vals = sorted(set(labels[cls]))
        for v in vals:
            n_sc = sum(1 for s in df_s[cls] if v in _parse(s))
            n_fc = sum(1 for s in df_f[cls] if v in _parse(s))
            dp_rows.append({
                'classification': display, 'value': v,
                'success_n': n_sc, 'success_pct': round(100 * n_sc / n_s, 1),
                'failure_n': n_fc, 'failure_pct': round(100 * n_fc / n_f, 1),
            })
        # unlabelled count
        n_s_un = sum(1 for s in df_s[cls] if not _parse(s))
        n_f_un = sum(1 for s in df_f[cls] if not _parse(s))
        if n_s_un or n_f_un:
            dp_rows.append({
                'classification': display, 'value': '(no label)',
                'success_n': n_s_un, 'success_pct': round(100 * n_s_un / n_s, 1),
                'failure_n': n_f_un, 'failure_pct': round(100 * n_f_un / n_f, 1),
            })
    if dp_rows:
        pd.DataFrame(dp_rows).to_csv('appendix_difficulty_priority.csv', index=False)
        print('-> appendix_difficulty_priority.csv  (Table 8)')


if __name__ == '__main__':
    main()
