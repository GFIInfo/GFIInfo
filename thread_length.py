"""
thread_length.py — Table 20: thread-length distributions for both groups.

For each of the 14 thread-length indicators, report
mean (SD) / median for both groups, Mann-Whitney p, and Cliff's delta
(defined as P(X_succ > X_fail) - P(X_succ < X_fail)).

Reads:  gfi_iss_data_v2.xlsx, rq3/gfi_fail_data_v2.xlsx
Writes: tab_thread_length.csv
"""
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

COLS = [
    # pre-engagement
    ('new_before_comment_count',           'Pre-engagement', 'Comments (issue only)'),
    ('new_before_participant_count',       'Pre-engagement', 'Participants (issue only)'),
    ('new_before_word_count',              'Pre-engagement', 'Words (body + comments)'),
    ('new_before_days_open',               'Pre-engagement', 'Days open until newcomer'),
    ('new_before_comment_count_with_pr',   'Pre-engagement', 'Comments (incl. PR)'),
    ('new_before_participant_count_with_pr','Pre-engagement', 'Participants (incl. PR)'),
    ('new_before_word_count_with_pr',      'Pre-engagement', 'Words (incl. PR)'),
    # full thread
    ('full_comment_count',                 'Full thread',    'Comments (issue only)'),
    ('full_participant_count',             'Full thread',    'Participants (issue only)'),
    ('full_word_count',                    'Full thread',    'Words (body + comments)'),
    ('full_days_open',                     'Full thread',    'Days open'),
    ('full_comment_count_with_pr',         'Full thread',    'Comments (incl. PR)'),
    ('full_participant_count_with_pr',     'Full thread',    'Participants (incl. PR)'),
    ('full_word_count_with_pr',            'Full thread',    'Words (incl. PR)'),
]


def cliffs_delta(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[~np.isnan(x)]; y = y[~np.isnan(y)]
    if len(x) == 0 or len(y) == 0:
        return np.nan
    # P(X>Y) - P(X<Y) via rank trick
    greater = np.sum(x[:, None] > y[None, :])
    less    = np.sum(x[:, None] < y[None, :])
    return (greater - less) / (len(x) * len(y))


def main():
    df_s = pd.read_excel('gfi_iss_data_v2.xlsx')
    df_f = pd.read_excel('rq3/gfi_fail_data_v2.xlsx')

    rows = []
    for col, block, label in COLS:
        if col not in df_s.columns or col not in df_f.columns:
            print(f'[skip] missing {col} in one of the tables')
            continue
        s = pd.to_numeric(df_s[col], errors='coerce').dropna().values
        f = pd.to_numeric(df_f[col], errors='coerce').dropna().values
        if len(s) == 0 or len(f) == 0:
            continue
        try:
            _, mwp = mannwhitneyu(s, f, alternative='two-sided')
        except Exception:
            mwp = np.nan
        rows.append({
            'block': block,
            'indicator': label,
            'succ_mean': float(np.mean(s)),
            'succ_sd':   float(np.std(s, ddof=1)),
            'succ_median': float(np.median(s)),
            'fail_mean': float(np.mean(f)),
            'fail_sd':   float(np.std(f, ddof=1)),
            'fail_median': float(np.median(f)),
            'mw_p': float(mwp) if not np.isnan(mwp) else np.nan,
            'cliffs_delta': float(cliffs_delta(s, f)),
        })
    out = pd.DataFrame(rows)
    out.to_csv('tab_thread_length.csv', index=False)
    print('-> tab_thread_length.csv')
    print(out.to_string(index=False))


if __name__ == '__main__':
    main()
