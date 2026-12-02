"""
appendix_full_figures.py — Appendix C: full bar charts of all issue-type and domain
categories in the successful group.

Reads:  gfi_iss_data_v2.xlsx
Writes: full_issue_type_bar.pdf, full_domain_bar.pdf

The counts use the *inductively grouped* classification columns, so that the category
labels match those displayed in Figures 3 and 5 of the paper (e.g. "Bug Report" rather
than the raw label string "bug" or "type: bug").
"""
import ast
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd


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


def _plot(df, col, title, outfile):
    if col not in df.columns:
        raise ValueError(f'{col} not found in the successful-group table')
    counter = {}
    for s in df[col]:
        for lbl in _parse(s):
            counter[lbl] = counter.get(lbl, 0) + 1
    if not counter:
        print(f'[skip] {col}: empty')
        return
    data = pd.DataFrame(list(counter.items()), columns=['label', 'count'])
    data = data.sort_values('count', ascending=False)
    plt.figure(figsize=(9, max(3, len(data) * 0.35)))
    plt.barh(data['label'], data['count'])
    plt.xlabel('Number of successful GFIs')
    plt.title(title)
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(outfile, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'-> {outfile}')


def main():
    df = pd.read_excel('gfi_iss_data_v2.xlsx')
    _plot(df, 'issue_type_classification',
          'All issue-type categories in the successful group (n=1,790)',
          'full_issue_type_bar.pdf')
    _plot(df, 'technology_classification',
          'All domain categories in the successful group (n=1,790)',
          'full_domain_bar.pdf')


if __name__ == '__main__':
    main()
