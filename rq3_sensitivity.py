"""
rq3_sensitivity.py — batch runs all 10 sensitivity configurations.

Covers:
    Table 18   windows (a), (b), (b')             -> configs s1, s2, s3
    Table 19   full thread + thread/exp/both      -> configs s4, s5, s6
               window (b)  + thread/exp/both      -> configs s7, s8, s9
    Table 22   restricted-success (row 3)         -> config s10
                (row 1 and row 2 are the default run and s4, respectively)

Each config calls prediction.py as a subprocess and tees stdout to
`sensitivity_logs/<tag>.txt`. The `--output_csv` of prediction.py writes a per-config
CSV directory so that Table 18 and Table 19 can be assembled by concatenating CSVs.
"""
import os
import subprocess
import sys

CONFIGS = [
    # tag, dim_col, extra flags
    ('s1_window_a_body_only',
     'body_dimensions', []),
    ('s2_window_b_before_issue_only',
     'body_plus_before_newbie_issue_only_dimensions', []),
    ('s3_window_bprime_before_all',
     'body_plus_before_newbie_all_dimensions', []),
    ('s4_full_plus_thread_length',
     'data_dimensions', ['--include_thread_length']),
    ('s5_full_plus_experience',
     'data_dimensions', ['--include_experience']),
    ('s6_full_plus_both',
     'data_dimensions', ['--include_thread_length', '--include_experience']),
    ('s7_before_issue_only_plus_thread_length',
     'body_plus_before_newbie_issue_only_dimensions', ['--include_thread_length']),
    ('s8_before_issue_only_plus_experience',
     'body_plus_before_newbie_issue_only_dimensions', ['--include_experience']),
    ('s9_before_issue_only_plus_both',
     'body_plus_before_newbie_issue_only_dimensions',
     ['--include_thread_length', '--include_experience']),
    ('s10_restricted_success',
     'data_dimensions', ['--restrict_success_issue_comment']),
    # Body-only window (a): covariate configurations (paper §4.3.6).
    ('s11_window_a_body_only_thread_length',
     'body_dimensions', ['--include_thread_length']),
    ('s12_window_a_body_only_experience',
     'body_dimensions', ['--include_experience']),
    ('s13_window_a_body_only_both',
     'body_dimensions', ['--include_thread_length', '--include_experience']),
    # Before-newcomer incl.-PR window (b'): covariate configurations (paper §4.3.6).
    ('s14_window_bprime_before_all_thread_length',
     'body_plus_before_newbie_all_dimensions', ['--include_thread_length']),
    ('s15_window_bprime_before_all_experience',
     'body_plus_before_newbie_all_dimensions', ['--include_experience']),
    ('s16_window_bprime_before_all_both',
     'body_plus_before_newbie_all_dimensions',
     ['--include_thread_length', '--include_experience']),
]

SUCCESS = 'gfi_iss_data_v2.xlsx'
FAILURE = 'rq3/gfi_fail_data_v2.xlsx'
OUT_DIR = 'sensitivity_logs'
CSV_DIR_ROOT = 'sensitivity_csvs'


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(CSV_DIR_ROOT, exist_ok=True)
    for tag, dim_col, extra in CONFIGS:
        csv_dir = os.path.join(CSV_DIR_ROOT, tag)
        cmd = [sys.executable, 'prediction.py',
               '--success', SUCCESS, '--failure', FAILURE,
               '--dim_col', dim_col,
               '--output_csv', csv_dir] + extra
        print(f'\n>>> {" ".join(cmd)}')
        res = subprocess.run(cmd, capture_output=True, text=True)
        log_path = os.path.join(OUT_DIR, f'{tag}.txt')
        with open(log_path, 'w', encoding='utf-8') as f:
            f.write(f'CMD: {" ".join(cmd)}\n\n')
            f.write(res.stdout)
            if res.returncode != 0:
                f.write(f'\n[STDERR]\n{res.stderr}')
        print(f'    -> {log_path}  (rc={res.returncode})')

    print('\nAll sensitivity configurations completed. '
          'Logs in', OUT_DIR, '; CSVs in', CSV_DIR_ROOT)


if __name__ == '__main__':
    main()
