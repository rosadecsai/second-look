# Data

Compressed CSV files (UTF-8). In every file `NA` marks a missing value and an empty field is an empty string. Scores are on each edition's own rating scale; a paper's first-look score is the mean of its reviewers' ratings on the day the reviews were released, and its final score is the mean after discussion. `id` is the paper's OpenReview identifier.

## `iclr_2021.csv.gz` to `iclr_2025.csv.gz`: ICLR submissions with both scores (29,461 papers)

| Column | Meaning |
| --- | --- |
| `id` | OpenReview identifier |
| `year` | ICLR edition |
| `m0`, `n0` | mean first-look rating and number of first-look ratings |
| `m1`, `n1` | mean final rating and number of final ratings |
| `status` | decision as recorded by Paper Copilot: Oral, Spotlight, Poster, Top-5%, Top-25% (accepted), Reject, Withdraw, Desk Reject |
| `acc` | 1 if accepted, 0 if rejected, empty if withdrawn or desk rejected |
| `tier` | oral, spotlight or poster for accepted papers |
| `tr` | `tracing_score` of the record of Kargaran et al. (2025), 2024 and 2025 only |
| `gs`, `gsv` | Google Scholar citations and versions recorded by Paper Copilot (June 2025) |
| `n_auth`, `area`, `aff`, `country` | number of authors, primary area, affiliations and countries, as recorded by Paper Copilot |

## `later_acceptance.csv.gz`: papers rejected or withdrawn at ICLR 2021–2026 (33,312) and their match with later venues

Each paper is compared with 130,023 papers accepted from 2021 to 2026 at twenty venues (NeurIPS, ICML, ICLR, CVPR, AAAI, ACL, EMNLP, ICCV, ECCV, IJCAI, NAACL, WACV, AISTATS, COLM, ACM Multimedia, CoRL, KDD, UAI, WWW, COLT).

| Column | Meaning |
| --- | --- |
| `year`, `id`, `status`, `m0`, `m1` | as above |
| `cos` | highest cosine similarity of title and abstract (term-frequency vectors) with an accepted paper |
| `venue`, `vyear` | venue and year of that paper |
| `have_auth` | both records list authors |
| `shared` | authors shared with that paper |
| `exact`, `exact_shared`, `exact_venue`, `exact_vyear` | an accepted paper with the same title exists; its shared authors, venue and year |
| `band` | similarity band of `cos` |
| `pub` | 1 if later accepted by the rule of the article: `cos` ≥ 0.55 with a shared author, or the same title with a shared author |
| `d` | revision, `m1` − `m0` |
| `m0s`, `ds`, `m1s` | `m0`, `d` and `m1` divided by the standard deviation of first-look scores in the edition |
| `bin`, `bin0` | quarter-point bins of the standardised final and first-look scores |

## `citations_2021_2024.csv.gz` and `citations_2025.csv.gz`: citation counts of the decided papers

The first file holds the decided papers of 2021–2024, the second those of 2025; columns shared with the ICLR files mean the same.

| Column | Meaning |
| --- | --- |
| `d` | revision, `m1` − `m0` |
| `lc` | log(1 + Google Scholar citations), June 2025 |
| `cited_sum`, `cited_max` | OpenAlex citations (December 2026), summed over the works located for the paper and of the most cited one |
| `found`, `by`, `abs_searched` | located in OpenAlex; whether by title or by phrases of the abstract; abstract searched |
| `oa`, `oamax` | log(1 + `cited_sum`) and log(1 + `cited_max`); a paper not located counts as zero |
| `dec` | acc or rej |

The two files ending in `_preliminary` are the same join before the last OpenAlex download (19 December 2026). Only script 01 reads them, for numbers that do not involve citations.

## `controls.csv.gz`: controls for topic and authors (all ICLR 2021–2025 submissions in the Paper Copilot lists)

| Column | Meaning |
| --- | --- |
| `year`, `id` | edition and OpenReview identifier |
| `n_auth`, `lna` | number of authors and its logarithm |
| `rec_max`, `lrec` | largest number of papers accepted at the twenty venues in the five previous years among the authors, and log(1 + that number) |
| `rec_first`, `lrec_first` | the same for the first author |
| `has_us`, `has_cn`, `has_ctry` | an author's institution is in the United States, in China, or has a recorded country |
| `has_prof`, `has_pos` | an author's recorded position is a professorship; a position is recorded |
| `top20`, `has_inst` | an author belongs to one of the twenty most frequent institutions; an institution is recorded |
| `area` | primary area chosen by the authors (from 2024) |
| `topic` | topic cluster (one of 40) of title and abstract: TF-IDF, 80 latent dimensions, k-means on all submissions of 2021–2025; the estimates use topic within edition |

## `reviews_2024.csv.gz` and `reviews_2025.csv.gz`: first and last record of each review

From Kargaran et al. (2025). `rid` is the anonymous reviewer identifier of the public record. For each field (rating, confidence and the sub-scores of the form: correctness and technical novelty in 2024; soundness, contribution and presentation in 2025), `0` is the first record, `1` the last, and `_n` the number of records.

## `match_validation_sample.txt`

The random sample of pairs read to validate the matching rule (Section 4.3 of the article and Section S2 of its Supplementary material), with how each group of pairs was read.
