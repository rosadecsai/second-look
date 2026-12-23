# What is a second look worth?

Data and code for the article

> José A. García, Rosa Rodriguez-Sánchez and J. Fdez-Valdivia. *What is a second look worth? Revised review scores, later acceptance and citations.* Submitted to the *Journal of Informetrics*.

In peer review with a discussion phase, reviewers rate a paper, read the authors' reply and may change their rating. The article asks whether a point gained in that discussion is worth as much as a point given at first sight, using two outside yardsticks in the public record of 29,461 ICLR submissions (2021–2025): acceptance at a later venue and citations.

## What is here

| Folder | Contents |
| --- | --- |
| `data/` | The analysis datasets, built from the public sources listed below (compressed CSV). `data/README.md` describes every column. |
| `results/` | The results files from which every number, table and figure of the article was written, and Figure 2. |
| `code/analysis/` | Scripts that recompute from `data/` the results of the article listed in the next section. |
| `code/record/` | The code that collected and matched the data and computed the remaining results, kept as it was run (see below). |

## Reproducing the results

Python 3 with the packages of `requirements.txt` (the versions with which the scripts were checked; Python 3.13):

```
pip install -r requirements.txt
python code/run_all.py
```

`run_all.py` runs the scripts of `code/analysis/` in order, each in its own process, and writes their results to `output/`. It then runs `code/check_results.py`, which compares every number in `output/` with the same number in `results/`. The whole run took about 20 minutes on our machine, most of it in scripts 09 and 10 (script 10 draws 1,000 bootstrap replications). Every number is reproduced, except three interval bounds of a count model with the full set of controls that the article does not report (in `paper_numbers_v14_checks.json`): some of its bootstrap replications do not converge, and those bounds can vary slightly from run to run; the checker lists them apart. To run some scripts only, give their numbers: `python code/run_all.py 10 11 12`.

Table, figure and section numbers are those of the revised manuscript; numbers with the prefix S are those of its Supplementary material.

| Script | Results file | In the article |
| --- | --- | --- |
| `01_reviewers_and_subscores.py` | `paper_numbers_v11_b.json` | Table S3 (later acceptance); reviewers' accuracy at each stated confidence (Section 5.6 and Supplementary Section S4); sub-scores of 2025 |
| `02_simulations_appendix.py` | `paper_sims_v11.json` | Simulations of Supplementary Section S3 (input of script 05) |
| `03_citations_count_model_and_direct_test.py` | `paper_numbers_cit_final_b.json` | Tables S3 and S5; count model; Cai and Wang's design on this record |
| `04_citations_checks.py` | `paper_numbers_cit_final_c.json` | Table S5; medians; what each sub-score allows |
| `05_simulation_chair_by_decision.py` | `paper_sims_v13.json` | Table S2 |
| `06_citations_accepted_vs_rejected.py` | `paper_numbers_cit_final_d.json` | Accepted against rejected papers |
| `07_readers_weights_2025.py` | `paper_numbers_cit_final_e.json` | Readers' weights within presentation categories |
| `08_controls.py` | `paper_numbers_v14_controls.json` | Estimates with controls for topic and authors |
| `09_checks_scale_and_raisers.py` | `paper_numbers_v14_checks.json` | Tables S1 and S3; rating scales; recoding of the scale |
| `10_main_estimates_bootstrap.py` | `paper_numbers_v14_final.json` | Tables 1, 2 and S4; Figure 2 |
| `11_main_estimates_six_decimals.py` | `paper_numbers_v14_final.json` | The same estimates, stored with six decimals |
| `12_figure_2.py` | `value_of_revised_point.png` | Figure 2 |

The scripts are the analysis code as it was run, unchanged except for the lines that read the working tables: the analysis was first run as notebook cells that kept those tables in a working folder, and `code/common.py` now rebuilds each of them from `data/`. Script 12 draws Figure 2 with the plot settings of the analysis environment written out in plain matplotlib.

## Results computed by the record code

A few results come from steps that need the public sources themselves, or the working files built from them, and not only the datasets of `data/`. Their results files are in `results/` and the code that produced them is in `code/record/`:

| Results file | Record file | In the article |
| --- | --- | --- |
| `paper_numbers.json` | `r034_numbers_of_the_draft.py`, `r037_data_section_counts.py` | New ICLR panel (Table 1 and Figure 2); ICLR 2026 chairs and erased raises (Section 5.5 and Figure 2); Table S6 |
| `paper_numbers_v11_c.json` | `r073_chairs_2026_and_resubmissions.py` | ICLR 2026 chairs measured like later acceptance; resubmissions |
| `paper_numbers_cit_final.json` | `r085_openalex_final_join.py` | Citation descriptives of the final OpenAlex data |
| `paper_numbers_v14_more.json` | `r099_checks_scale_poisson_validation_sample.py` | Count model with controls; concentration of citations |
| `match_counts_v14.json` | `r100_validation_sample_and_counts.py` | Validation of the matching rule (Section 4.3 and Supplementary Section S2) |

The record holds, in the order in which they were run, the other cells of the analysis notebook that built a dataset or a results file of the article, and a few checks run along the way; each has a header that says what it read and wrote. Cells that only checked references, inspected files or drew earlier versions of the figure are left out. It is kept as it was run, so it expects the notebook's working folder (`$CS_WORKDIR/.cache`), the public sources in `/home/claude/data`, and, for the OpenAlex requests, a search helper of the analysis environment (`openalex_job.py` holds the download code). It documents how the data were built rather than offering a script to run.

## Sources

* First-look scores. ICLR 2021: `evanzd/ICLR2021-OpenReviewData` (snapshot of 11 November 2020). ICLR 2022 and 2023: `fedebotu/ICLR2022-OpenReviewData` and `fedebotu/ICLR2023-OpenReviewData` (11 November 2021 and 5 November 2022). ICLR 2024 and 2025: the first and last rating of each review collected by Kargaran et al. (2025), `papercopilot/iclr-insights`.
* Final scores, decisions, Google Scholar citation counts (June 2025), the lists of accepted papers at twenty venues, and the dated history of ICLR 2026: Paper Copilot, `papercopilot/paperlists`.
* Citation counts of December 2026: OpenAlex (Priem et al., 2022), through its public interface.

All of these are public. The review scores come from OpenReview, whose content is shared under CC BY 4.0. OpenAlex data are CC0.

## Licence

Code: MIT licence (`LICENSE`). Data and results files: CC BY 4.0 for what we derived, with credit to the sources above; the fields taken from those sources remain under their own terms.
