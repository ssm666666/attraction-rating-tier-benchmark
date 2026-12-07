# Attraction rating-tier benchmark

Code for the paper "Predicting attraction rating tiers from destination descriptions for
nature-based and rural attractions in China" (X. Shi, Discover Artificial Intelligence).

The code builds the analytic sample from the public Qunar attraction dataset, predicts ordered
rating tiers (low < 4.0, middle 4.0–4.4, high ≥ 4.5) from attraction descriptions, and runs the
robustness, interpretation and aspect analyses reported in the paper.

## Data

The source data are not included. Download the "China City Attraction Details" dataset
(version 3, Apache 2.0) from Kaggle and put the city CSV files in `data/raw/`:

https://www.kaggle.com/datasets/audreyhengruizhang/china-city-attraction-details

No description text is redistributed by this repository. The record-level outputs contain only
record identifiers (a hash of the attraction URL), labels, fold assignments and predictions.

## Setup

```
pip install -r requirements.txt
```

`torch` and `transformers` are needed only for `run_encoder.py`. `jieba` is needed only for the
word 1–2-gram configuration in Table 11.

## Running

| Command | Produces |
|---|---|
| `python run_primary.py` | Tables 5, 6, 7, 8, 10, 11; Supplementary Tables S1, S3; primary folds and predictions |
| `python run_robustness.py` | Tables 9, 12, 13; figures quoted in Section 4.6; robustness folds and predictions |
| `python run_aspects.py` | Section 4.1 sample comparison; Table 14 |
| `python run_aspects.py --coded DIR` | Table 4 and the flag precision/recall in Table 14, from completed coding sheets |
| `python run_aspects.py --frames` | Draws coding frames for the manual validation |
| `python run_encoder.py` | RoBERTa-wwm row of Table 5 (run after `run_primary.py`) |
| `python smoke_test.py` | Checks that the pipeline runs, on synthetic data only |

Results are written to `outputs/`. Set `RAW_DIR`, `OUT_DIR` or `N_BOOT` as environment variables
to change the input folder, the output folder or the number of bootstrap resamples (default 2,000).

`run_primary.py` first prints the sample-construction counts next to the values reported in the
paper (30,938 unique URLs, 11,872 name-selected records, 4,511 analytic records, tiers of
527 / 1,647 / 2,337, 4,507 description groups). Check these before reading any model result.

## Files

- `common.py`: lexicons (Tables 2 and 3, Supplementary Table S2), sample construction, ticket
  coding, features, grouped cross-validation, metrics.
- `run_primary.py`, `run_robustness.py`, `run_aspects.py`, `run_encoder.py`: the analyses.
- `smoke_test.py`: end-to-end run on random synthetic records.

## Method summary

- Records are concatenated in sorted city-filename order and deduplicated by URL (first kept).
- Selection uses the case-sensitive name markers of Table 2 with the listed exclusions.
- Features: character 2–4-gram TF-IDF (4,000 features, sublinear TF) plus ten structural inputs
  (explicit-free flag, log(1 + price), log(1 + description length), seven aspect flags).
  TF-IDF and the min–max scaler are fitted on training folds only.
- Models: Multinomial NB (α = 0.1), logistic regression (C = 0.2, balanced), linear SVM
  (C = 0.2, balanced), random forest (500 trees, minimum leaf size 2, balanced subsample).
- Evaluation: five-fold stratified group cross-validation (seed 42), groups defined by the
  normalized description; ordinal metrics, bootstrap intervals, repeated partitions with the
  corrected resampled t statistic, nested selection, held-out cities.

## Reproducibility notes

Fold assignment by `StratifiedGroupKFold` depends on the scikit-learn version, so macro-F1 can
differ by a few tenths of a point between versions (the paper reports 39.3% for combined LR under
scikit-learn 1.6.1 and 38.7% on the seed-42 partition under 1.9.1). The fold index of every record
is saved with the predictions so that a partition can be reused exactly.

Choices that the paper does not specify to the last detail are implemented as follows and can be
changed in `common.py` or at the top of each script:

- Column headers of the city files: `COLS` in `common.py` (Chinese and English candidates).
- Ticket coding: the sets `FREE` and `PRICE_RE` (whole-field rules).
- Marker group of a name: multi-character village marker, else multi-character natural-landscape
  marker, else single-character only.
- Seeds of the five repeated partitions: 42–46.
- Status markers: `STATUS_RE`. Ridge penalties: eleven values from 0.01 to 1,000.
