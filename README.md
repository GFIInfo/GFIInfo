# Replication Package — Characterizing Background Information in Good First Issues:
# A Comparative Study

This package reproduces all analyses reported in the paper and its revision-stage additions:
temporal-window sensitivity (§4.3.6), thread-length and density re-operationalization (§4.3.7),
symmetric restriction of the successful group (§4.3.8), newcomer-experience adjustment
stratification and interaction (§4.3.9), and the 48-case misclassification sensitivity check
(Appendix E).

Table and section numbers below refer to the compiled revision PDF; §2.1 lists the complete
table numbering. Appendix A through Appendix E; sections §3.2, §3.3, §3.4.1, §4.3.6–§4.3.9,
§5.1, §5.2, §6.1, §6.3, §7.

## 0. Environment

Python 3.7+ (the package has been verified with Python 3.7). Install the pinned
dependency versions to reproduce the reported numbers exactly:

```
pip install pandas==1.3.5 numpy==1.21.6 scipy==1.7.3 statsmodels==0.12.2 scikit-learn==1.0.2 xgboost==1.6.2 openpyxl matplotlib
```

Run all commands from the package root (the directory containing this `README.md`).

## 1. File inventory

### 1.1 Input data

| File | Rows × Cols | Role |
|---|---|---|
| `gfi_issues_classified.xlsx` | 1,790 × 21 | RQ1/RQ2 successful group (raw schema) |
| `rq3/gfi_fail_data.xlsx` | 1,248 × 16 | RQ2 unsuccessful group (raw schema) |
| `gfi_iss_data_v2.xlsx` | 1,790 × 114 | RQ3 successful group (extended schema) |
| `rq3/gfi_fail_data_v2.xlsx` | 1,248 × 96 | RQ3 unsuccessful group (extended schema) |
| `final.xlsx` | 3,038 × 3 | Final reconciled coding |
| `coder_1.xlsx` … `coder_4.xlsx` | see §3.2.2–3.2.3 | Raw coder records |
| `coding_manual.md` | — | Final coding manual (62 subcategories, per R2.6) |

**The two `*_v2.xlsx` files ship with this package.** They were produced offline from the
raw tables (§4), which required MongoDB + GitHub API access outside the package. If you
re-generate them yourself, copy them to the locations above and keep the documented
row × column sizes.

### 1.2 Scripts

| Script | Purpose | Produced hard-coded tables / figures |
|---|---|---|
| `analyze_dimensions.py` | RQ2: dimension presence + frequency by issue type / domain | Tables 6, 7 (chi-square / Kruskal-Wallis); writes Figures 2, 3, 6 (`d_count.pdf`, `d_type_domain.pdf`, `dimensnum.pdf`) |
| `analyze_categories.py` | RQ2: category-level presence + frequency for the five high-frequency categories | Table 11 (subcategory chi-square); writes Figures 4, 5 (`c_count.pdf`, `c_type_domain.pdf`) |
| `prediction.py` | RQ3 main analysis, Firth check, classifier CV, feature importance; supports alternative measurement windows, density, thread-length, experience, symmetric restriction, and univariate comparisons | Tables 12, 13 (univariate), 15 (main logistic), 16 (classifiers), 17 (importance), 18, 19, 21, 22, 23, 24, 25; Firth estimates are reported in the paper text (§6.1) |
| `thread_length.py` | **NEW** — thread-length distributions for both groups | **Table 20** |
| `rq3_sensitivity.py` | **UPDATED** — runs all 16 sensitivity configurations in one shot | **Tables 18, 19, 22** |
| `subcategory_evidence.py` | **NEW** — body-vs-full-thread evidence for WPS1/TIG5/SV1 cited in §6 | **§6 reverse-path numbers** |
| `appendix_prevalence.py` | Two-group prevalence of the 12 categories and 4 dimensions | **Appendix A** (Tables 26, 27) |
| `appendix_label_dummies.py` | Composition of the 37 label dummies; also yields the distribution in **Table 8** | **Appendix B** (Table 28); Table 8 |
| `appendix_full_figures.py` | Full bar charts of issue-type and domain categories | **Appendix C** (Figures 7, 8) |
| `appendix_misclassification.py` | Identification of the 48 boundary GFIs + reclassification sensitivity | **Appendix E** (Table 31) |

Static tables that are hand-typeset in the paper, using the numbers written by the scripts
above to the package CSVs: Tables 1–5, 8–10, 14, 29, 30 in the compiled numbering (see §2.1).

### 1.3 Supplementary tables (Markdown)

- `tab_subcat_presence_posthoc.md` — full subcategory-level presence post-hoc table (supplementary §4.2 material; the dimension-level full post-hoc tables in Appendix D are hand-typeset from `presence_posthoc.csv`)
- `tab_subcat_frequency_posthoc.md` — full subcategory-level frequency post-hoc table (supplementary §4.2 material; the dimension-level full post-hoc tables in Appendix D are hand-typeset from `frequency_posthoc.csv`)

## 2. Recommended execution order

### 2.1 Table numbering in the compiled PDF

Order of `\begin{table}` in the revised source (31 tables):

1 top-repos · 2 reference-times · 3 taxonomy-overview · 4 label-counts · 5 rq3-sample ·
6 chisq-results · 7 freq-results · 8 difficulty-priority · 9 presence-posthoc ·
10 frequency-posthoc · 11 subcat-chisq · 12 rq3-univariate-dim · 13 rq3-univariate-labels ·
14 separation-check · 15 rq3-logistic · 16 rq3-classifier · 17 rq3-importance ·
18 rq3-window · 19 rq3-window-cov · 20 thread-length · 21 density-or · 22 r1-2-summary ·
23 r2-3-main · 24 r2-3-tertile · 25 r2-3-interaction · 26 appendix-prevalence ·
27 appendix-prevalence-dim · 28 appendix-label-dummies · 29 presence-posthoc-full ·
30 frequency-posthoc-full · 31 appendix-misclass

```bash
# RQ2 (also writes Figures 2, 3, 6 and the global/post-hoc CSVs)
python analyze_dimensions.py
# RQ2 subcategory level (also writes Figures 4, 5)
python analyze_categories.py

# RQ3 main analysis (full-thread window, binary indicators, 37 label covariates)
#   -> Table 15 (main logistic regression), Table 16 (classifiers),
#      Table 17 (feature importance); Firth estimates appear in the paper text (§6.1)
python prediction.py

# RQ3 univariate comparisons (Tables 12, 13)
python prediction.py --univariate --output_csv out/univariate

# RQ3 robustness: all 16 sensitivity configurations in one command
#   -> Table 18 (three temporal windows)
#   -> Table 19 (four covariate configurations × four windows; two windows shown in the paper)
#   -> Table 22 (restricted-success, thread-length, main)
python rq3_sensitivity.py

# Thread-length distributions (Table 20)
python thread_length.py

# Reverse-path subcategory evidence cited in §6 (WPS1 / TIG5 / SV1)
python subcategory_evidence.py

# Density-based operationalization (Table 21) — full thread.
# NOTE: --output_csv is a DIRECTORY (per-config CSVs are written inside it).
python prediction.py --use_density --density_window full --output_csv out/t21_full
# and the other three windows
python prediction.py --use_density --density_window body --output_csv out/t21_body
python prediction.py --use_density --density_window before_newbie_issue_only --output_csv out/t21_before_issue
python prediction.py --use_density --density_window before_newbie_all --output_csv out/t21_before_all

# Experience-adjusted (Table 23), tertile (Table 24), interaction (Table 25)
python prediction.py --include_experience --output_csv out/t23_main_plus_exp
python prediction.py --tertile_experience --output_csv out/t24_tertile
python prediction.py --interaction_experience --output_csv out/t25_interaction

# Symmetric restriction of the successful group (Table 22 row 3)
python prediction.py --restrict_success_issue_comment --output_csv out/t22_restrict

# Appendices
python appendix_prevalence.py
python appendix_label_dummies.py
python appendix_full_figures.py
python appendix_misclassification.py
```

## 3. Schema for the extended RQ3 tables (`*_v2.xlsx`)

The two extended tables share a common schema. Column groups:

### 3.1 Identity and text
`URL`, `title`, `body`, `issue_comments`, `pr_comments` (`|||`-joined), `issue_labels` (successful) / `labels` (both), `repo_topics`, `repo_language`, `repo_languages`, `repo_description`, `repo_readme` (successful only).

### 3.2 Whole-thread coding
`data_dimensions`, `data_categories` — comma-separated whole-thread codes.
Whole-thread subcategory codes live in the raw tables (`row_data` in
`gfi_issues_classified.xlsx` for the successful group; `data_subcategories` in
`rq3/gfi_fail_data.xlsx` for the unsuccessful group) and are used by
`subcategory_evidence.py`.

### 3.3 Additional measurement windows
For each `{window}` in `{body, before_newbie_issue_only, before_newbie_all}`:
`{window}_dimensions`, `{window}_categories`, `{window}_subcategories`.
Two merged columns used in **Table 18**:
`body_plus_before_newbie_issue_only_dimensions`, `body_plus_before_newbie_all_dimensions`.

### 3.4 Key user and timing
- `newbie_actor` — resolver in the successful group; participating newcomer in the unsuccessful group
- `newbie_join_time`, `newbie_source` (`issue_comment` or `pr_open:<owner>/<repo>#<n>`)
- `created_at`, `closed_at`, `key_time`
- **`key_user`** — GitHub login of the developer who actually resolved the issue
  (the `resolver` column). Confirmed present as `key_user` in both v2 tables; the
  scripts accept `--resolver_col` and fall back to `resolver` → `closed_by` → `merged_by` → `key_user`.

### 3.5 Experience indicators (measured at `key_time`)
`commit_count_raw`, `commit_count_log` (= log(1+raw)), `account_age_years`, `contributed_repos_count`.

### 3.6 Thread-length indicators
Pre-engagement: `new_before_comment_count`, `new_before_participant_count`, `new_before_word_count`, `new_before_days_open`.
Full thread: `full_comment_count`, `full_participant_count`, `full_word_count`, `full_days_open`.
With linked-PR: `new_before_comment_count_with_pr`, `new_before_participant_count_with_pr`, `new_before_word_count_with_pr`, `full_comment_count_with_pr`, `full_participant_count_with_pr`, `full_word_count_with_pr`.

### 3.7 Density features
For each `{window}` in `{body, before_newbie_issue_only, before_newbie_all, full}` and each `{dim}` in `{PU, SD, IV, PE}`:
- `{window}_dim_{dim}_count` — number of distinct subcategories of dimension `{dim}` present in `{window}`
- `{window}_density_{dim}` — `{window}_dim_{dim}_count / (word_count_of_window / 1000)`

### 3.8 Participants and linked PRs
`all_participants`, `issue_all_participants`, `participants_before_newbie`, `issue_participants_before_newbie`, `linked_prs`, `linked_pr_count`.

### 3.9 Label classification columns
`issue_type_classification`, `priority_classification`, `difficulty_classification`, `impact_area_classification`, `theme_classification`, `status_classification`, `technology_classification` — comma-separated.

## 4. How the extended tables were produced

`gfi_iss_data_v2.xlsx` and `rq3/gfi_fail_data_v2.xlsx` were produced from the raw tables by:
1. Re-coding each issue's text with `coding_manual.md` for three additional measurement windows
   (issue body only; body + pre-newcomer issue comments; body + pre-newcomer text incl. linked-PR discussion);
2. Querying GitHub's REST API for three experience indicators time-anchored to `newbie_join_time`
   (`/search/commits?q=author:<user>+author-date:<key_time>`, `/users/<user>`, `/users/<user>/repos?type=owner`);
3. Computing thread-length and density features directly from the pre-collected text fields.

The full collection pipeline requires credentials and a local MongoDB populated with the GFI-Bot crawl;
it is not part of this package.

## 5. Known limitations

- 19 of the 3,038 GFIs have empty `row_data` / `data_subcategories` (zero dimensions in every window). All regressions treat them as `dim_* = 0`.
- `priority_classification` and `difficulty_classification` are nearly constant (**Table 8**, **Table 28**); retained in RQ3 only as partial-out covariates, not as reportable findings. Their post-hoc rows were removed from the RQ2 post-hoc outputs (R2.7); the global omnibus Bonferroni correction still covers all four attributes, matching the corrected p-values printed in the paper.
- Figure 1 of the paper (taxonomy overview diagram) is hand-drawn and not produced by a script; the remaining PDF figures are written by `analyze_dimensions.py`, `analyze_categories.py`, and `appendix_full_figures.py`.
- The replication package does not include the original MongoDB instance or API credentials.
- The resolver column is `key_user` in both v2 tables (see §3.4). `appendix_misclassification.py` raises an explicit error if no resolver column is found.
- Stochastic outputs (classifier CV in Table 16 and RF feature importances in Table 17) depend on the pinned `scikit-learn`/`xgboost` versions and the fixed seed; the numbers above are reproduced with the versions in §0.
