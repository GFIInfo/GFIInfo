"""
subcategory_evidence.py — reverse-path evidence for WPS1, TIG5, SV1 (§6.1).

Reproduces the subcategory-level numbers cited in the paper's threats-to-validity
section: how often the reviewer's three named subcategories appear in the issue body
versus in the full issue thread, and the share of full-thread mentions that are
comment-only (i.e., not present in the issue body).

    WPS1 (Contribution Process Guidance)    0.8% bodies vs 9.7% full threads (92% comment-only)
    TIG5 (Solution Correction)              0.3% bodies vs 3.6% full threads (91% comment-only)
    SV1  (Solution Feasibility Validation)  0.2% bodies vs 8.6% full threads (98% comment-only)
    SV1 among successful GFIs:              14.5% of full threads vs 0.3% of bodies
    SV1 among unsuccessful GFIs:            0.2% of full threads vs 0.1% of bodies

Reads:
    gfi_iss_data_v2.xlsx, rq3/gfi_fail_data_v2.xlsx   (body_subcategories)
    gfi_issues_classified.xlsx                        (row_data = full-thread subcategories,
                                                       successful group)
    rq3/gfi_fail_data.xlsx                            (data_subcategories = full-thread
                                                       subcategories, unsuccessful group)
Writes: subcategory_evidence.csv
"""
import ast

import pandas as pd

SUBS = [
    ('WPS1', 'Contribution Process Guidance'),
    ('TIG5', 'Solution Correction'),
    ('SV1', 'Solution Feasibility Validation'),
]


def _parse(s):
    if pd.isna(s) or not str(s).strip():
        return set()
    s = str(s).strip()
    if s.startswith('['):
        try:
            return {str(x).strip() for x in ast.literal_eval(s)}
        except Exception:
            pass
        s = s.strip('[]').replace("'", '').replace('"', '')
    return {x.strip() for x in s.split(',') if x.strip()}


def main():
    s2 = pd.read_excel('gfi_iss_data_v2.xlsx')
    f2 = pd.read_excel('rq3/gfi_fail_data_v2.xlsx')
    s1 = pd.read_excel('gfi_issues_classified.xlsx')      # row_data: full-thread subcategories
    f1 = pd.read_excel('rq3/gfi_fail_data.xlsx')          # data_subcategories: full-thread
    n_s, n_f = len(s1), len(f1)
    n_all = n_s + n_f

    rows = []
    for code, sub in SUBS:
        body_s = sum(1 for v in s2['body_subcategories'] if sub in _parse(v))
        body_f = sum(1 for v in f2['body_subcategories'] if sub in _parse(v))
        full_s = sum(1 for v in s1['row_data'] if sub in _parse(v))
        full_f = sum(1 for v in f1['data_subcategories'] if sub in _parse(v))
        body_all = body_s + body_f
        full_all = full_s + full_f
        # comment-only share = (full-thread mentions - body mentions) / full-thread mentions
        comment_only = (full_all - body_all) / full_all * 100 if full_all else float('nan')
        rows.append({
            'code': code, 'subcategory': sub,
            'body_pct_all': round(100 * body_all / n_all, 1),
            'full_thread_pct_all': round(100 * full_all / n_all, 1),
            'comment_only_pct': round(comment_only),
            'body_n_succ': body_s, 'body_pct_succ': round(100 * body_s / n_s, 1),
            'full_n_succ': full_s, 'full_pct_succ': round(100 * full_s / n_s, 1),
            'body_n_fail': body_f, 'body_pct_fail': round(100 * body_f / n_f, 1),
            'full_n_fail': full_f, 'full_pct_fail': round(100 * full_f / n_f, 1),
        })

    out = pd.DataFrame(rows)
    out.to_csv('subcategory_evidence.csv', index=False)
    print('-> subcategory_evidence.csv')
    print()
    print('Body-vs-full-thread evidence for WPS1 / TIG5 / SV1 (all 3,038 GFIs):')
    print(out[['code', 'body_pct_all', 'full_thread_pct_all',
               'comment_only_pct']].to_string(index=False))
    print()
    print('SV1 detail (successful group): body {:.1f}%, full thread {:.1f}%'.format(
        rows[2]['body_pct_succ'], rows[2]['full_pct_succ']))
    print('SV1 detail (unsuccessful group): body {:.1f}%, full thread {:.1f}%'.format(
        rows[2]['body_pct_fail'], rows[2]['full_pct_fail']))


if __name__ == '__main__':
    main()
