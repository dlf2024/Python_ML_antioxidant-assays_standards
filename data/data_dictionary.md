# Data dictionary

## Dataset

**File name:** `standard-assay-results.csv`  
**Dataset type:** Phenolic standard-mixture antioxidant assay dataset  
**Number of rows:** 1,236  
**Number of columns:** 10  
**Unit of observation:** One replicate-level measurement for a given standard or standard mixture, assay, concentration and replicate.

This dataset contains antioxidant assay measurements for single phenolic standards and standard mixtures. Five standards are encoded as `A`, `B`, `C`, `D` and `E`. Mixtures are organised by combination size from `CB1` to `CB5`. Measurements were generated across four antioxidant-related assays: `TPC`, `ABTS`, `DPPH` and `FRAP`.

---

## Column definitions

| Column | Data type | Description | Example values | Missing values |
|---|---|---|---|---|
| `sample_type` | Text | Sample category. In this dataset, all rows correspond to standard or standard-mixture samples. | `standard` | None |
| `comb_type` | Text | Combination class indicating the number of phenolic standards included in the sample. | `CB1`, `CB2`, `CB3`, `CB4`, `CB5` | None |
| `std_mix` | Integer | Number of standards present in the mixture. This corresponds to the numeric component of `comb_type`. | `1`, `2`, `3`, `4`, `5` | None |
| `assay` | Text | Antioxidant assay used to generate the measurement. | `TPC`, `ABTS`, `DPPH`, `FRAP` | None |
| `factor_correction` | Text | Correction factor or standard-curve equation used during assay processing. For CB1 standard-curve rows, this may be recorded as `std curve`; for other rows, this may contain an equation. | `std curve`, `y=10.427x`, `y=-6.1428x + 0.6387` | None |
| `std_code` | Text | Standard or mixture code. Single letters represent individual standards; multi-letter codes represent mixtures. | `A`, `B`, `AB`, `ACD`, `ABCDE` | None |
| `exp_conc` | Numeric | Experimental total concentration of the standard or mixture. For mixtures, this represents the total mixture concentration, not the concentration of each individual component. | `0.003125`, `0.00625`, `0.0125`, `0.025`, `0.05` | None |
| `rep` | Integer | Technical replicate number. | `1`, `2`, `3` | None |
| `GAE_raw` | Numeric | Raw gallic-acid-equivalent value used for exploratory analysis and machine-learning modelling. | `0.00384`, `0.00769`, `0.01558` | None |
| `GAE_corrected` | Numeric | Corrected gallic-acid-equivalent value where applicable. This column is not populated for CB1 standard-curve rows and was not used as the main modelling target in the revised notebook. | `0.011508583`, `0.007672389` | 300 missing values |

---

## Combination classes

| Combination class | Meaning | Number of unique standard codes | Number of rows |
|---|---|---:|---:|
| `CB1` | Single-compound standards | 5 | 300 |
| `CB2` | Binary mixtures | 10 | 360 |
| `CB3` | Ternary mixtures | 10 | 360 |
| `CB4` | Quaternary mixtures | 5 | 180 |
| `CB5` | Five-compound mixture | 1 | 36 |

---

## Assay structure

Each combination class was measured across four assays:

| Assay | Description |
|---|---|
| `TPC` | Total phenolic content assay |
| `ABTS` | ABTS radical-scavenging antioxidant assay |
| `DPPH` | DPPH radical-scavenging antioxidant assay |
| `FRAP` | Ferric reducing antioxidant power assay |

Row counts by combination class and assay:

| Combination class | ABTS | DPPH | FRAP | TPC |
|---|---:|---:|---:|---:|
| `CB1` | 75 | 75 | 75 | 75 |
| `CB2` | 90 | 90 | 90 | 90 |
| `CB3` | 90 | 90 | 90 | 90 |
| `CB4` | 45 | 45 | 45 | 45 |
| `CB5` | 9 | 9 | 9 | 9 |

---

## Standard codes

The five individual standards are encoded as:

| Code | Meaning |
|---|---|
| `A` | Phenolic standard A |
| `B` | Phenolic standard B |
| `C` | Phenolic standard C |
| `D` | Phenolic standard D |
| `E` | Phenolic standard E |

Mixtures are encoded by concatenating the letters of the standards present in the mixture.

Examples:

| `std_code` | Interpretation |
|---|---|
| `A` | Standard A alone |
| `AB` | Mixture containing standards A and B |
| `ACD` | Mixture containing standards A, C and D |
| `ABCD` | Mixture containing standards A, B, C and D |
| `ABCDE` | Mixture containing all five standards |

---

## Concentration structure

The `exp_conc` column records the total experimental concentration for each standard or mixture.

Observed concentration values differ by combination class:

| Combination class | Experimental concentrations |
|---|---|
| `CB1` | `0.003125`, `0.00625`, `0.0125`, `0.025`, `0.05` |
| `CB2` | `0.003`, `0.006`, `0.013` |
| `CB3` | `0.002`, `0.004`, `0.008` |
| `CB4` | `0.002`, `0.003`, `0.006` |
| `CB5` | `0.001`, `0.003`, `0.005` |

For machine-learning feature engineering, per-compound concentration features were derived by dividing the total concentration by the number of compounds in the mixture and assigning that value to each compound present.

---

## Replicate structure

Each experimental condition was measured using three technical replicates.

An experimental condition is defined by the combination of:

```text
comb_type + std_code + assay + exp_conc