# Assessing the Accuracy of Total Antioxidant Activity Methods Using Machine Learning Approaches

## Author

Dr Delphine Vincent  
Website: https://dlf2024.github.io/  
GitHub: https://github.com/dlf2024  
Date: 2 July 2026

---

## Overview

This repository contains the Python/Jupyter Notebook workflow used for the manuscript:

**Alam, Vincent et al. _Assessing the Accuracy of Total Antioxidant Activity Methods Using Machine Learning Approaches_.**

The workflow evaluates antioxidant assay responses from phenolic standard mixtures using exploratory data analysis, supervised machine-learning models, grouped independent validation, and residual-based classification of model-defined interaction patterns.


---

## Graphical Workflow

![Graphical workflow of the antioxidant assay machine-learning analysis](workflow_figure/graphical-workflow.png)

---


## Workflow Summary

- Combinatorial design of five phenolic standards A–E
- CB1 standard-curve analysis
- PCA of single-compound and multi-compound mixtures
- Pairwise assay comparison and correlation analysis
- Linear Regression, Random Forest and XGBoost model comparison
- Grouped train/test split to avoid technical replicate leakage
- Grouped 5-fold cross-validation on the training set
- Independent grouped test-set evaluation
- Final tuned XGBoost refitting on the full dataset
- Residual-based interaction classification

---

## Repository Structure

## Repository Structure

```text
Python_ML_antioxidant-assays_standards/
│
├── README.md
├── LICENSE
├── CITATION.cff
├── .gitignore
├── .gitattributes
│
├── notebooks/
├── data/
├── Python_outputs/
├── environment/
└── workflow_figures/
```

---

## Data

The required input dataset is:

```text
data/standard-assay-results.csv
```

The dataset contains 1,236 replicate-level observations from phenolic standard mixtures measured across four antioxidant-related assays: TPC, ABTS, DPPH and FRAP.

A detailed description of the dataset columns is provided in:

```text
data/data_dictionary.md
```

---

## Reproducibility

This repository contains the input dataset, Jupyter Notebook, software environment files, generated output tables and generated output figures required to reproduce the computational workflow associated with the manuscript.

The main notebook is:

```text
notebooks/ML_antioxidant-assays_standards_revised_dlf2024.ipynb
```

To reproduce the analysis, create the software environment using:

```bash
conda env create -f environment/environment.yml
conda activate antioxidant_ml
jupyter lab
```

Then open the notebook and run all cells from top to bottom.

The notebook uses grouped train/test splitting and grouped cross-validation to keep technical replicates from the same experimental condition together during model validation.

---

## Outputs

Generated tables are stored in:

```text
Python_outputs/tables/
```

Generated figures are stored in:

```text
Python_outputs/figures/
```

These outputs include model-validation summaries, selected hyperparameters, feature-importance tables, independent test-set predictions, final residual-based interaction labels, and visual summaries.

---

## Software Requirements

The analysis was developed using Python and the following main packages:

* pandas
* numpy
* matplotlib
* seaborn
* scikit-learn
* xgboost
* networkx
* jupyterlab

The full reproducible environment is provided in:

```text
environment/environment.yml
```

Package versions used for the final notebook run are documented in:

```text
environment/software_versions.md
```

---

## AI-assisted code development statement

Parts of the code development, troubleshooting, workflow refinement and notebook documentation were supported by OpenAI’s ChatGPT. The tool was used for code drafting, debugging support, revision of the validation strategy, documentation wording and organisation of the reproducible GitHub workflow.

All analytical decisions, code review, interpretation of outputs, manuscript integration and final responsibility for the analysis remain with the notebook author.

---

## Citation

If you use this repository, please cite the associated manuscript and this code repository:

**Alam, Vincent et al. *Assessing the Accuracy of Total Antioxidant Activity Methods Using Machine Learning Approaches*.**

A machine-readable citation file is provided as:

```text
CITATION.cff
```
---

## Zenodo

The archived release is available on Zenodo:

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21126173.svg)](https://doi.org/10.5281/zenodo.21126173)

---

## License

This repository is released under the MIT License. See:

```text
LICENSE
```
