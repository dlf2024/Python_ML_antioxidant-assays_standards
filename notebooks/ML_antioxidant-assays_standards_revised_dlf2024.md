# Assessing the Accuracy of Total Antioxidant Activity Methods Using Machine Learning Approaches

**Notebook author:** Delphine Vincent  
**Date:** 2 July 2026  
**Manuscript:** Alam, Vincent et al. _Assessing the Accuracy of Total Antioxidant Activity Methods Using Machine Learning Approaches_

This Jupyter Notebook contains the Python code used for the manuscript. It documents the full analytical workflow used to examine standard phenolic compound mixtures across antioxidant assays, including combinatorial design, standard-curve assessment, exploratory data analysis, supervised machine-learning model comparison, grouped independent validation, and residual-based classification of model-defined interaction patterns.

Parts of the code development, troubleshooting, workflow refinement and wording of notebook documentation were supported by OpenAI’s ChatGPT.   
All analytical decisions, code review, interpretation of outputs, manuscript integration and final responsibility for the analysis remain with the notebook author.

## 1/ Loading Python 3 libraries   
_Steps:_    
- Load core Python libraries required for data handling, analysis and visualisation
- Import `pandas` and `numpy` for tabular data processing and numerical operations
- Import `matplotlib`, `seaborn` and `networkx` for plotting and visualisation
- Import `display` for rendering intermediate tables within the notebook
- Import Linear Regression, Random Forest and XGBoost regressors for model comparison
- Import grouped splitting and grouped cross-validation tools for reviewer-requested independent validation
- Import regression metrics including R², MAE and RMSE
- Import `clone` to safely refit models during grouped cross-validation
- Keep the import list restricted to packages used in the final revised notebook

_Note:_ Unused legacy imports from earlier exploratory analyses were removed to make the notebook cleaner, easier to reproduce, and more suitable for GitHub/Zenodo deposition.


```python
# load packages
# ===============================
# 📦 Library Imports
# ===============================

# --- Standard library ---
from itertools import combinations

# --- Data handling ---
import pandas as pd
import numpy as np

# --- Plotting & visualisation ---
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from IPython.display import display

# --- Machine learning & stats ---
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import (
    GroupShuffleSplit,
    GroupKFold,
    RandomizedSearchCV
)
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)
from sklearn.base import clone

from xgboost import XGBRegressor
```

## 2/ Combinatorial design  
_Steps:_  
- Define the five phenolic standards as `A`, `B`, `C`, `D` and `E`
- Generate all unique standard combinations from one to five compounds
- Organise combinations into five mixture classes:
  - `CB1`: single-compound standards
  - `CB2`: binary mixtures
  - `CB3`: ternary mixtures
  - `CB4`: quaternary mixtures
  - `CB5`: quinary mixture
- Display the complete combinatorial design as a summary table
- Export the design table as `standard-combinatorial-design.csv`
- Visualise the combinatorial structure using network diagrams for CB2–CB5
- Generate a multi-ring layout showing all standard combinations across CB1–CB5

_Note:_ This section documents the experimental mixture design used throughout the notebook. It is descriptive rather than predictive and does not perform any modelling.


```python
from itertools import combinations
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib_venn import venn3, venn3_circles, venn2
from IPython.display import display

# Define the 5 standards
standards = ['A', 'B', 'C', 'D', 'E']

# Generate all unique combinations of 1, 2, 3, 4, and 5 standards
combo_1 = list(combinations(standards, 1))
combo_2 = list(combinations(standards, 2))
combo_3 = list(combinations(standards, 3))
combo_4 = list(combinations(standards, 4))
combo_5 = list(combinations(standards, 5))

# Determine the maximum length to standardize column lengths
max_len = max(len(combo_1), len(combo_2), len(combo_3), len(combo_4), len(combo_5))

# Create a dataframe with padded lists
all_combinations = pd.DataFrame({
    "CB1": combo_1 + [None]*(max_len - len(combo_1)),
    "CB2": combo_2 + [None]*(max_len - len(combo_2)),
    "CB3": combo_3 + [None]*(max_len - len(combo_3)),
    "CB4": combo_4 + [None]*(max_len - len(combo_4)),
    "CB5": combo_5 + [None]*(max_len - len(combo_5))
})
display("Standard Combinations: ", all_combinations)
# export table
all_combinations.to_csv("standard-combinatorial-design.csv", index=False)

# ---------- 2-Standard Combinations (Original Pentagram) ----------
G2 = nx.Graph()
G2.add_nodes_from(standards)
G2.add_edges_from(combo_2)
pos2 = nx.circular_layout(G2)

plt.figure(figsize=(3,3))
nx.draw(G2, pos2, with_labels=True, node_color='skyblue', node_size=1500, 
        font_size=14, edge_color='black', style='dashdot', width=1.5)
plt.title("CB2 (Pairs)", fontsize=12)
plt.axis('off')
plt.show()

# ---------- 3-Standard Combinations (One triangle per plot) ----------
# Plot all triangles in a single plot, but with lighter edges to avoid clutter
G3 = nx.Graph()
G3.add_nodes_from(standards)
for triplet in combo_3:
    G3.add_edges_from([(triplet[0], triplet[1]), 
                       (triplet[1], triplet[2]), 
                       (triplet[2], triplet[0])])
pos3 = nx.circular_layout(G3)

plt.figure(figsize=(3,3))
nx.draw(G3, pos3, with_labels=True, node_color='lightgreen', node_size=1500, 
        font_size=14, edge_color='darkgreen', style='dashed', width=1.5)
plt.title("CB3 (Triangles)", fontsize=12)
plt.axis('off')
plt.show()

# ---------- 4-Standard Combinations (Multiple cliques) ----------
G4 = nx.Graph()
G4.add_nodes_from(standards)
for quartet in combo_4:
    G4.add_edges_from(combinations(quartet, 2))  # Fully connected subgraph
pos4 = nx.circular_layout(G4)

plt.figure(figsize=(3,3))
nx.draw(G4, pos4, with_labels=True, node_color='salmon', node_size=1500, 
        font_size=14, edge_color='darkred', style='dotted', width=1.5)
plt.title("CB4 (Cliques)", fontsize=12)
plt.axis('off')
plt.show()

# ---------- 5-Standard Combinations (Pentagram) ----------
G5 = nx.Graph()
G5.add_nodes_from(standards)
G5.add_edges_from([('A', 'B'), ('B', 'C'), ('C', 'D'), ('D', 'E'), ('E', 'A')])

# Layout (pentagon)
pos5 = nx.circular_layout(G5)

# Plot
plt.figure(figsize=(3, 3))
nx.draw(G5, pos5, with_labels=True, node_color='pink', node_size=1500, 
        font_size=14, edge_color='purple', style='solid', width=2)
plt.title("CB5 (Pentagon Only)", fontsize=12)
plt.axis('off')
plt.show()

# Define levels and labels
levels = [combo_1, combo_2, combo_3, combo_4, combo_5]
level_labels = ["CB1", "CB2", "CB3", "CB4", "CB5"]
colors = plt.cm.spring(np.linspace(0.1, 0.9, len(levels)))

# Begin figure
fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={'polar': True})
colors = plt.cm.spring(np.linspace(0.1, 0.9, len(levels)))
label_positions = {
    "CB1": (0, 1),
    "CB2": (np.pi/8, 2),
    "CB3": (np.pi/8, 3),
    "CB4": (np.pi/8, 4),
    "CB5": (np.pi/8, 5),
}
horizontal_label_offsets = {
    "CB1": (0, -0.3),
    "CB2": (0, -0.3),
    "CB3": (0, -0.3),
    "CB4": (0, -0.3),
    "CB5": (0, -0.3),
}

# Draw each ring of combinations
for radius, (level, color) in enumerate(zip(levels, colors), start=1):
    n = len(level)
    for i, combo in enumerate(level):
        theta = 2 * np.pi * i / n
        ax.plot(theta, radius, 'o', color=color, markersize=25)
        ax.text(theta, radius, ''.join(combo), fontsize=12, ha='center', va='center')

# Manually add CBx labels horizontally aligned near right arc
for label, (theta, radius) in label_positions.items():
    offset_x, offset_y = horizontal_label_offsets[label]
    x = theta
    y = radius + offset_y
    ax.text(x, y, label, ha='right', va='center', rotation=0,
            fontsize=10, fontweight='bold', color='#3F007E', clip_on=True)

# Final styling
ax.set_ylim(0.5, len(levels) + 0.5)
ax.set_yticks([])
ax.set_xticks([])
ax.set_frame_on(False)
ax.set_title("Multi-Ring Layout of All Standard Combinations", va='bottom', 
             fontweight='bold', color='#3F007E', fontsize=14)
plt.savefig("Multi-Ring-Standard-Combinations.png", dpi=1200, bbox_inches='tight')
plt.show()
```


    'Standard Combinations: '



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>CB1</th>
      <th>CB2</th>
      <th>CB3</th>
      <th>CB4</th>
      <th>CB5</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>(A,)</td>
      <td>(A, B)</td>
      <td>(A, B, C)</td>
      <td>(A, B, C, D)</td>
      <td>(A, B, C, D, E)</td>
    </tr>
    <tr>
      <th>1</th>
      <td>(B,)</td>
      <td>(A, C)</td>
      <td>(A, B, D)</td>
      <td>(A, B, C, E)</td>
      <td>None</td>
    </tr>
    <tr>
      <th>2</th>
      <td>(C,)</td>
      <td>(A, D)</td>
      <td>(A, B, E)</td>
      <td>(A, B, D, E)</td>
      <td>None</td>
    </tr>
    <tr>
      <th>3</th>
      <td>(D,)</td>
      <td>(A, E)</td>
      <td>(A, C, D)</td>
      <td>(A, C, D, E)</td>
      <td>None</td>
    </tr>
    <tr>
      <th>4</th>
      <td>(E,)</td>
      <td>(B, C)</td>
      <td>(A, C, E)</td>
      <td>(B, C, D, E)</td>
      <td>None</td>
    </tr>
    <tr>
      <th>5</th>
      <td>None</td>
      <td>(B, D)</td>
      <td>(A, D, E)</td>
      <td>None</td>
      <td>None</td>
    </tr>
    <tr>
      <th>6</th>
      <td>None</td>
      <td>(B, E)</td>
      <td>(B, C, D)</td>
      <td>None</td>
      <td>None</td>
    </tr>
    <tr>
      <th>7</th>
      <td>None</td>
      <td>(C, D)</td>
      <td>(B, C, E)</td>
      <td>None</td>
      <td>None</td>
    </tr>
    <tr>
      <th>8</th>
      <td>None</td>
      <td>(C, E)</td>
      <td>(B, D, E)</td>
      <td>None</td>
      <td>None</td>
    </tr>
    <tr>
      <th>9</th>
      <td>None</td>
      <td>(D, E)</td>
      <td>(C, D, E)</td>
      <td>None</td>
      <td>None</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](output_4_2.png)
    



    
![png](output_4_3.png)
    



    
![png](output_4_4.png)
    



    
![png](output_4_5.png)
    



    
![png](output_4_6.png)
    


## 3/ CB1 - Standard curves + PCA
_Steps:_  
- Load the standard assay dataset and clean the relevant columns
- Summarise the experimental setup, including assays, standards, concentration range, mixture classes and replicate structure
- Compare the concentration distribution of CB1 single-compound standards versus CB2–CB5 mixtures
- Filter CB1 observations corresponding to individual standards A–E
- Generate CB1 standard curves for each compound across all assays combined
- Generate assay-specific CB1 standard curves for each compound
- Generate assay-level CB1 standard curves with compounds aggregated
- Summarise compound response slopes across assays using a radar chart
- Perform PCA on CB1 GAE profiles to examine replicate consistency, concentration effects and assay-level separation
- Compare PCA results using standardised values and log-transformed standardised values
- Generate assay-specific PCA plots for CB1 standards

_Note:_ This section characterises the behaviour of single-compound standards before modelling mixture responses. It confirms the expected linearity of individual standard curves and provides an exploratory view of how concentration and assay type influence GAE measurements.


```python
# -----------------------------
# Step 0: load standard data
# -----------------------------
standards_df = pd.read_csv("standard-assay-results.csv")
display("standards_df dimensions:", standards_df.shape) # (1236, 17) last 7 columns are addiotional empty columns to remove
display(standards_df.head())

# -----------------------------
# Step 1: Clean dataset
# -----------------------------
# Remove empty columns and rename relevant ones for clarity
standards_clean = standards_df.iloc[:, :10].copy()
standards_clean.columns = [
    "sample_type", "comb_type", "std_mix", "assay", "factor_correction",
    "std_code", "exp_conc", "rep", "GAE_raw", "GAE_corrected"
]

# -----------------------------
# Step 2: Summarise the experimental setup
# -----------------------------
summary = {
    "Unique assays": standards_clean["assay"].unique().tolist(),
    "Standard codes (A–E)": standards_clean["std_code"].unique().tolist(),
    "Combination types": standards_clean["comb_type"].unique().tolist(),
    "Mixture sizes": standards_clean["std_mix"].unique().tolist(),
    "Experimental concentration range": (
        standards_clean["exp_conc"].min(), standards_clean["exp_conc"].max()
    ),
    "Replicates per condition (min–max)": (
        standards_clean["rep"].value_counts().min(), standards_clean["rep"].value_counts().max()
    ),
    "Total measurements": len(standards_clean)
}

# -----------------------------
# Step 3: visualise distribution by group
# -----------------------------
# Add a group type for visualisation
standards_clean['combo_level'] = standards_clean['std_code'].apply(lambda x: 'CB1' if len(x) == 1 else 'CB2–CB5')

# Plot concentration distribution
plt.figure(figsize=(3, 4))
sns.boxplot(data=standards_clean, x='combo_level', y='exp_conc', hue='combo_level', palette='Set1', legend=False)
plt.title('Concentration Range by Combination', fontweight='bold', color='#3F007E', fontsize=11)
plt.ylabel('Total Concentration (mM)')
plt.xlabel('Standard Combination Level')
plt.tight_layout()
plt.savefig("Standards-combination-distribution.png", dpi=600, bbox_inches='tight')
plt.show()

# -----------------------------
# Step 4: Plot standard curves (CB1 only, individual compounds A–E)
# -----------------------------
cb1_indiv = standards_clean[
    (standards_clean["comb_type"] == "CB1") &
    (standards_clean["std_mix"] == 1)
]
# Summarise CB1 individual compound data (mean ± std per concentration per compound)
cb1_summary = (
    cb1_indiv.groupby(["std_code", "exp_conc"])
    .agg(mean=("GAE_raw", "mean"), std=("GAE_raw", "std"))
    .reset_index()
)

## plot standard curves with regression equations per compound (all assays aggregated
# Dictionary to store regression equations and R2
regression_equations_r2 = {}

plt.figure(figsize=(6, 6))
colors = plt.get_cmap("Set1").colors  # Up to 9 discrete colors

for i, compound in enumerate(cb1_summary["std_code"].unique()):
    subset = cb1_summary[cb1_summary["std_code"] == compound]
    X = subset["exp_conc"].values.reshape(-1, 1)
    y = subset["mean"].values

    # Fit linear regression
    model = LinearRegression()
    model.fit(X, y)
    y_pred = model.predict(X)
    slope = model.coef_[0]
    intercept = model.intercept_
    r2 = r2_score(y, y_pred)

    # Store equation and R²
    equation = f"y = {slope:.2f}x + {intercept:.2f}, R² = {r2:.3f}"
    regression_equations_r2[compound] = equation

    # Predict fitted values for plotting
    x_fit = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
    y_fit = model.predict(x_fit)

    # Plot with error bars and regression line
    plt.errorbar(
        subset["exp_conc"], subset["mean"], yerr=subset["std"],
        label=f"{compound}: {equation}", marker='o', capsize=3, linestyle='None', color=colors[i]
    )
    plt.plot(x_fit, y_fit, linestyle='-', color=colors[i])

plt.title("Standard Curves per Compound (CB1) (all assays aggregated)", fontweight='bold', color='#3F007E', fontsize=11)
plt.xlabel("Concentration")
plt.ylabel("GAE (mg/mL)")
plt.legend(title="Compound")
plt.grid(True)
plt.tight_layout()
plt.savefig("Standards-curves-per-compound_assays-aggregated.png", dpi=600, bbox_inches='tight')
plt.show()

regression_equations_r2

# -----------------------------
# Step 5: Plot standard curves per assay (2×2 layout)
# -----------------------------
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Summarise per assay × std_code × exp_conc
cb1_summary_all = (
    cb1_indiv.groupby(["assay", "std_code", "exp_conc"])
    .agg(mean=("GAE_raw", "mean"), std=("GAE_raw", "std"))
    .reset_index()
)
# Check that std is not zero or missing
print("SD distribution:")
print(cb1_summary_all["std"].describe())

# Check number of replicates used to calculate std
print("Replicates per group:")
reps_per_group = cb1_indiv.groupby(["assay", "std_code", "exp_conc"])["rep"].nunique()
print(reps_per_group.value_counts())
print("Replicates unique:")
print(cb1_indiv.groupby(["assay", "std_code", "exp_conc"]).size())

# Setup subplot grid
assays = cb1_summary_all["assay"].unique()
fig, axes = plt.subplots(2, 2, figsize=(10, 10), sharex=False, sharey=False)
axes = axes.flatten()

# Color palette
colors = plt.get_cmap("Set1").colors  # Supports up to 9 colors

# Dictionary to store equations
regression_equations_by_assay = {}

for ax, assay in zip(axes, assays):
    subset_assay = cb1_summary_all[cb1_summary_all["assay"] == assay]
    regression_equations_by_assay[assay] = {}

    for i, compound in enumerate(subset_assay["std_code"].unique()):
        subset = subset_assay[subset_assay["std_code"] == compound]
        X = subset["exp_conc"].values.reshape(-1, 1)
        y = subset["mean"].values

        # Fit linear regression
        model = LinearRegression()
        model.fit(X, y)
        y_pred = model.predict(X)
        slope = model.coef_[0]
        intercept = model.intercept_
        r2 = r2_score(y, y_pred)

        # Store regression info
        equation = f"y = {slope:.2f}x + {intercept:.5f}, R² = {r2:.5f}"
        regression_equations_by_assay[assay][compound] = equation

        # Predict fitted values
        x_fit = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
        y_fit = model.predict(x_fit)

        # Plot
        ax.errorbar(
            subset["exp_conc"], subset["mean"], yerr=subset["std"],
            label=f"{compound}: {equation}",
            marker='o', capsize=3, linestyle='None', color=colors[i]
        )
        ax.plot(x_fit, y_fit, linestyle='-', color=colors[i])

    ax.set_title(f"{assay} – Standard Curves", fontweight='bold', color='#3F007E')
    ax.set_xlabel("Concentration")
    ax.set_ylabel("GAE (mg/mL)")
    ax.grid(True)
    ax.legend(fontsize=8)

plt.suptitle("Standard Curves per Compound and Assay (CB1)", fontsize=13, fontweight='bold', color='#3F007E')
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("Standards-curves-per-compound-per-assay.png", dpi=600, bbox_inches='tight')
plt.show()

# -----------------------------
# Step 6: Plot assay curves (CB1, across standards)
# -----------------------------
# Filter CB1 individual compound data (as before)
cb1_indiv = standards_clean[
    (standards_clean["comb_type"] == "CB1") &
    (standards_clean["std_mix"] == 1)
]

# Aggregate across all compounds per assay × exp_conc
cb1_agg_summary = (
    cb1_indiv
    .groupby(["assay", "exp_conc"])
    .agg(mean=("GAE_raw", "mean"), std=("GAE_raw", "std"))
    .reset_index()
)

# Dictionary to store regression equations
regression_equations_agg_by_assay = {}

# Plot: one curve per assay
plt.figure(figsize=(6, 6))
colors = plt.get_cmap("Set1").colors  # Different color palette for clarity

for i, assay in enumerate(cb1_agg_summary["assay"].unique()):
    subset = cb1_agg_summary[cb1_agg_summary["assay"] == assay]
    X = subset["exp_conc"].values.reshape(-1, 1)
    y = subset["mean"].values

    # Fit linear regression
    model = LinearRegression()
    model.fit(X, y)
    y_pred = model.predict(X)
    slope = model.coef_[0]
    intercept = model.intercept_
    r2 = r2_score(y, y_pred)

    # Store equation
    equation = f"y = {slope:.2f}x + {intercept:.5f}, R² = {r2:.3f}"
    regression_equations_agg_by_assay[assay] = equation

    # Predict fitted values for smooth line
    x_fit = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
    y_fit = model.predict(x_fit)

    # Plot with error bars and regression line
    plt.errorbar(
        subset["exp_conc"], subset["mean"], yerr=subset["std"],
        label=f"{assay}: {equation}", marker='o', capsize=3, linestyle='None', color=colors[i]
    )
    plt.plot(x_fit, y_fit, linestyle='-', color=colors[i])

plt.title("Standard Curves per Assay (CB1)(all compounds aggregated)", fontweight='bold', color='#3F007E', fontsize=11)
plt.xlabel("Concentration")
plt.ylabel("GAE (mg/mL)")
plt.legend(title="Assay")
plt.grid(True)
plt.tight_layout()
plt.savefig("Standards-curves-per-assay_compound_aggregated.png", dpi=600, bbox_inches='tight')
plt.show()

# Optional: view regression equations
regression_equations_agg_by_assay

# -----------------------------
# Step 7: Plot radar chart
# -----------------------------
# Sample slope data per compound and assay (normally extracted from regression_equations_by_assay)
# Format: regression_equations_by_assay[assay][compound] = "y = slope x + intercept, R² = ..."
slope_data = {
    "ABTS": {"A": 9.31, "B": 7.50, "C": 8.71, "D": 6.68, "E": 2.18},
    "DPPH": {"A": 3.60, "B": 2.77, "C": 1.55, "D": 2.77, "E": 1.67},
    "FRAP": {"A": 0.65, "B": 0.69, "C": 0.80, "D": 1.75, "E": 0.69},
    "TPC":  {"A": 1.26, "B": 1.93, "C": 1.69, "D": 2.32, "E": 1.64}
}

# Convert to DataFrame
slope_df = pd.DataFrame(slope_data).T
slope_df = slope_df[["A", "B", "C", "D", "E"]]
slope_df.index.name = "Assay"
slope_df.columns.name = "Compound"

# Create a ranking table
ranking_df = slope_df.rank(axis=1, ascending=False, method='min').astype(int)

# Prepare data for radar chart
labels = slope_df.columns.tolist()
assays = slope_df.index.tolist()
angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
angles += angles[:1]  # close the loop

# Radar chart
fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))

for i, assay in enumerate(assays):
    values = slope_df.loc[assay].tolist()
    values += values[:1]  # close the loop
    ax.plot(angles, values, label=assay, linewidth=2)
    ax.fill(angles, values, alpha=0.1)

ax.set_theta_offset(np.pi / 2)
ax.set_theta_direction(-1)
ax.set_thetagrids(np.degrees(angles[:-1]), labels)
plt.title("Radar Chart of Compound Slopes per Assay", fontweight='bold', color='#3F007E', fontsize=11)
plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
plt.tight_layout()
plt.savefig("Standards-curves_slope_radar-plot.png", dpi=600, bbox_inches='tight')
plt.show()

display("Slope Summary per Compound and Assay:", slope_df.round(2))

# -----------------------------
# Step 8: PCA on CB1 GAE values
# -----------------------------
## option 1: Apply standardisation prior to PCA
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.markers as mmarkers
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np

# --- Prepare dataset for PCA ---
cb1_data_full = standards_clean[
    (standards_clean["comb_type"] == "CB1") &
    (standards_clean["std_mix"] == 1)
].copy()

# Reshape so each std_code is a column
pca_wide = cb1_data_full.pivot_table(
    index=["assay", "exp_conc", "rep"],
    columns="std_code",
    values="GAE_raw"
).reset_index()

# Fill missing values
pca_wide = pca_wide.fillna(0)

# --- Extract features and scale ---
features = cb1_data_full["std_code"].unique().tolist()
X = pca_wide[features].values
X_scaled = StandardScaler().fit_transform(X)

# --- PCA ---
pca = PCA(n_components=2)
pca_scores = pca.fit_transform(X_scaled)
pca_df_plot = pca_wide.copy()
pca_df_plot["PC1"] = pca_scores[:, 0]
pca_df_plot["PC2"] = pca_scores[:, 1]

# --- Marker styles for assays ---
assay_labels = sorted(pca_df_plot["assay"].unique())
markers_list = ['o', 's', '^', 'd', 'P', 'X', '*', 'v']
marker_map_assay = {assay: markers_list[i % len(markers_list)] for i, assay in enumerate(assay_labels)}

# --- Colour map for concentrations ---
unique_concs = sorted(pca_df_plot["exp_conc"].unique(), reverse=True)  # highest first
norm = plt.Normalize(vmin=min(unique_concs), vmax=max(unique_concs))
cmap = plt.colormaps.get_cmap('viridis_r')  # sequential dark-to-light
color_map_conc = {conc: cmap(norm(conc)) for conc in unique_concs}

# --- Plot PCA ---
plt.figure(figsize=(7, 6))
for assay in assay_labels:
    for conc in unique_concs:
        subset = pca_df_plot[(pca_df_plot["assay"] == assay) & (pca_df_plot["exp_conc"] == conc)]
        plt.scatter(
            subset["PC1"], subset["PC2"],
            color=color_map_conc[conc],
            marker=marker_map_assay[assay],
            edgecolor='k',
            s=80
        )

# --- Legends ---
# Assay legend
assay_handles = [
    plt.Line2D([0], [0], marker=marker_map_assay[a], color='w', markerfacecolor='grey', 
               markeredgecolor='k', markersize=8, linestyle='None', label=a)
    for a in assay_labels
]
# Concentration legend
conc_handles = [
    plt.Line2D([0], [0], marker='.', color='w', markerfacecolor=color_map_conc[c], 
               markeredgecolor='k', markersize=8, linestyle='None', label=f"{c}")
    for c in unique_concs
]

first_legend = plt.legend(handles=assay_handles, title="Assay", loc='upper right', bbox_to_anchor=(1.25, 1))
plt.gca().add_artist(first_legend)
plt.legend(handles=conc_handles, title="Concentration", loc='lower right', bbox_to_anchor=(1.3, 0))

# --- Axis labels, title, grid ---
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
plt.title("PCA of CB1 GAE Values\n(Standardised)", fontweight='bold', color='#3F007E', fontsize=11)
plt.grid(True, linestyle='--', alpha=0.5)
plt.axhline(0, color='grey', lw=0.8)
plt.axvline(0, color='grey', lw=0.8)
plt.gca().set_aspect('equal', adjustable='datalim')  # Equal scaling
plt.tight_layout()
plt.savefig("PCA_CB1_absorbance_standardised.png", dpi=600, bbox_inches='tight')
plt.show()

# Explained variance
print("Explained variance ratio:", pca.explained_variance_ratio_)

# -----------------------------
## Option 2: Apply log-transformation prior to standardisation
# --- Apply log transform ---
epsilon = 1e-6  # to avoid log(0)
X_log = np.log10(pca_wide[features] + epsilon)

# --- Standardise after log transform ---
X_scaled = StandardScaler().fit_transform(X_log)

# --- PCA ---
pca = PCA(n_components=2)
pca_scores = pca.fit_transform(X_scaled)
pca_df_plot = pca_wide.copy()
pca_df_plot["PC1"] = pca_scores[:, 0]
pca_df_plot["PC2"] = pca_scores[:, 1]

# --- Marker styles for assays ---
assay_labels = sorted(pca_df_plot["assay"].unique())
markers_list = ['o', 's', '^', 'd', 'P', 'X', '*', 'v']
marker_map_assay = {assay: markers_list[i % len(markers_list)] for i, assay in enumerate(assay_labels)}

# --- Colour map for concentrations ---
unique_concs = sorted(pca_df_plot["exp_conc"].unique(), reverse=True)  # highest first
norm = plt.Normalize(vmin=min(unique_concs), vmax=max(unique_concs))
cmap = plt.colormaps.get_cmap('viridis_r')  # sequential dark-to-light
color_map_conc = {conc: cmap(norm(conc)) for conc in unique_concs}

# --- Plot PCA ---
plt.figure(figsize=(7.5, 6))
for assay in assay_labels:
    for conc in unique_concs:
        subset = pca_df_plot[(pca_df_plot["assay"] == assay) & (pca_df_plot["exp_conc"] == conc)]
        plt.scatter(
            subset["PC1"], subset["PC2"],
            color=color_map_conc[conc],
            marker=marker_map_assay[assay],
            edgecolor='k',
            s=80
        )

# --- Legends ---
# Assay legend (markers)
assay_handles = [
    plt.Line2D([0], [0], marker=marker_map_assay[a], color='w', markerfacecolor='grey', 
               markeredgecolor='k', markersize=8, linestyle='None', label=a)
    for a in assay_labels
]
# Concentration legend (colours)
conc_handles = [
    plt.Line2D([0], [0], marker='.', color='w', markerfacecolor=color_map_conc[c], 
               markeredgecolor='k', markersize=8, linestyle='None', label=f"{c}")
    for c in unique_concs
]

first_legend = plt.legend(handles=assay_handles, title="Assay", loc='upper right', bbox_to_anchor=(1.25, 1))
plt.gca().add_artist(first_legend)
plt.legend(handles=conc_handles, title="Concentration", loc='lower right', bbox_to_anchor=(1.3, 0))

# --- Axis labels and title ---
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
plt.title("PCA of CB1 GAE Values\n(Log-transformed + Standardised)", fontweight='bold', color='#3F007E', fontsize=11)
plt.grid(True, linestyle='--', alpha=0.5)
plt.axhline(0, color='grey', lw=0.8)
plt.axvline(0, color='grey', lw=0.8)
plt.tight_layout()
plt.savefig("PCA_CB1_absorbance_log-standardised.png", dpi=600, bbox_inches='tight')
plt.show()

# -----------------------------
## Option 3: Apply log-transformation prior to standardisation and plot each assay individually
# --- Prepare data in wide format ---
pca_wide = cb1_data_full.pivot_table(
    index=["assay", "exp_conc", "rep"],
    columns="std_code",
    values="GAE_raw"
).reset_index()

# Fill missing values
pca_wide = pca_wide.fillna(0)

# --- Setup colour map for concentrations ---
unique_concs = sorted(pca_wide["exp_conc"].unique(), reverse=True)  # highest first
norm = plt.Normalize(vmin=min(unique_concs), vmax=max(unique_concs))
cmap = plt.colormaps.get_cmap('viridis_r')  # reversed so highest = light
color_map_conc = {conc: cmap(norm(conc)) for conc in unique_concs}

# --- Figure setup ---
assay_labels = sorted(pca_wide["assay"].unique())
fig, axes = plt.subplots(2, 2, figsize=(8, 6))
axes = axes.flatten()

# --- Loop over assays ---
for ax, assay in zip(axes, assay_labels):
    df_assay = pca_wide[pca_wide["assay"] == assay].copy()
    
    # --- Log transform + standardise ---
    features = cb1_data_full["std_code"].unique().tolist()
    X_log = np.log10(df_assay[features] + 1e-6)
    X_scaled = StandardScaler().fit_transform(X_log)
    
    # --- PCA ---
    pca = PCA(n_components=2)
    pca_scores = pca.fit_transform(X_scaled)
    df_assay["PC1"] = pca_scores[:, 0]
    df_assay["PC2"] = pca_scores[:, 1]
    
    # --- Plot points ---
    for conc in unique_concs:
        subset = df_assay[df_assay["exp_conc"] == conc]
        ax.scatter(
            subset["PC1"], subset["PC2"],
            color=color_map_conc[conc],
            marker='o',
            edgecolor='k',
            s=80,
            label=f"{conc}" if assay == assay_labels[0] else None
        )
    
    # Axes formatting
    ax.set_title(f"{assay} – PCA", fontweight='bold', color='#3F007E')
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    ax.axhline(0, color='grey', lw=0.8)
    ax.axvline(0, color='grey', lw=0.8)
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.set_aspect('equal', adjustable='datalim')

# --- Shared legend for concentrations ---
handles = [
    plt.Line2D([0], [0], marker='.', color='w', markerfacecolor=color_map_conc[c],
               markeredgecolor='k', markersize=8, linestyle='None', label=f"{c}")
    for c in unique_concs
]
fig.legend(handles=handles, title="Concentration", loc='upper right', bbox_to_anchor=(1.15, 0.9))

plt.suptitle("PCA of CB1 GAE Values per Assay\n(Log-transformed + Standardised)",
             fontweight='bold', color='#3F007E', fontsize=13)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("PCA_CB1_per_assay_log-standardised.png", dpi=600, bbox_inches='tight')
plt.show()

```


    'standards_df dimensions:'



    (1236, 10)



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>sample_type</th>
      <th>comb_type</th>
      <th>std_mix</th>
      <th>assay</th>
      <th>factor_correction</th>
      <th>std_code</th>
      <th>exp_conc</th>
      <th>rep</th>
      <th>GAE_raw</th>
      <th>GAE_corrected</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>standard</td>
      <td>CB1</td>
      <td>1</td>
      <td>TPC</td>
      <td>std curve</td>
      <td>A</td>
      <td>0.003125</td>
      <td>1</td>
      <td>0.00384</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>1</th>
      <td>standard</td>
      <td>CB1</td>
      <td>1</td>
      <td>TPC</td>
      <td>std curve</td>
      <td>A</td>
      <td>0.006250</td>
      <td>1</td>
      <td>0.00769</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>2</th>
      <td>standard</td>
      <td>CB1</td>
      <td>1</td>
      <td>TPC</td>
      <td>std curve</td>
      <td>A</td>
      <td>0.012500</td>
      <td>1</td>
      <td>0.01558</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>3</th>
      <td>standard</td>
      <td>CB1</td>
      <td>1</td>
      <td>TPC</td>
      <td>std curve</td>
      <td>A</td>
      <td>0.025000</td>
      <td>1</td>
      <td>0.03135</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>4</th>
      <td>standard</td>
      <td>CB1</td>
      <td>1</td>
      <td>TPC</td>
      <td>std curve</td>
      <td>A</td>
      <td>0.050000</td>
      <td>1</td>
      <td>0.06289</td>
      <td>NaN</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](output_6_3.png)
    



    
![png](output_6_4.png)
    


    SD distribution:
    count    100.000000
    mean       0.000193
    std        0.000032
    min        0.000105
    25%        0.000180
    50%        0.000190
    75%        0.000200
    max        0.000260
    Name: std, dtype: float64
    Replicates per group:
    rep
    3    100
    Name: count, dtype: int64
    Replicates unique:
    assay  std_code  exp_conc
    ABTS   A         0.003125    3
                     0.006250    3
                     0.012500    3
                     0.025000    3
                     0.050000    3
                                ..
    TPC    E         0.003125    3
                     0.006250    3
                     0.012500    3
                     0.025000    3
                     0.050000    3
    Length: 100, dtype: int64
    


    
![png](output_6_6.png)
    



    
![png](output_6_7.png)
    



    
![png](output_6_8.png)
    



    'Slope Summary per Compound and Assay:'



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Compound</th>
      <th>A</th>
      <th>B</th>
      <th>C</th>
      <th>D</th>
      <th>E</th>
    </tr>
    <tr>
      <th>Assay</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>ABTS</th>
      <td>9.31</td>
      <td>7.50</td>
      <td>8.71</td>
      <td>6.68</td>
      <td>2.18</td>
    </tr>
    <tr>
      <th>DPPH</th>
      <td>3.60</td>
      <td>2.77</td>
      <td>1.55</td>
      <td>2.77</td>
      <td>1.67</td>
    </tr>
    <tr>
      <th>FRAP</th>
      <td>0.65</td>
      <td>0.69</td>
      <td>0.80</td>
      <td>1.75</td>
      <td>0.69</td>
    </tr>
    <tr>
      <th>TPC</th>
      <td>1.26</td>
      <td>1.93</td>
      <td>1.69</td>
      <td>2.32</td>
      <td>1.64</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](output_6_11.png)
    


    Explained variance ratio: [0.9370801  0.05482282]
    


    
![png](output_6_13.png)
    



    
![png](output_6_14.png)
    


__Interpretation:__  
The R² = 1.000 for all standards indicates a perfect linear fit across the tested concentration range — as expected for standard curves.  
The GAE is highly linear with concentration for individual compounds.
PCA shows how close replicates are (almost indistinguishable) as well as how assays impact the GAE readings.   
Replicates become slightly separated at the most dilute concentrations (0.003125). 
PC1 (95.3%) is explained by the serial diluation while PC2 (3.1%) is explained by assay types.
TPC and FRAP produce very similar GAE values, well from DPPH and even further from ABTS assays.

## 4/ CB2-CB5 - PCA, pairplots and correlations
This section explores the behaviour of multi-compound standard mixtures before supervised modelling. The analyses focus on CB2–CB5 mixtures while also comparing assay relationships across the full CB1–CB5 dataset where relevant.

_Steps:_  
- Filter the dataset to separate CB1 single-compound standards from CB2–CB5 mixtures
- Explore CB2–CB5 mixture structure using PCA
- Compare assay responses using pairplots across CB1–CB5 and CB2–CB5
- Examine assay-to-assay relationships using correlation heatmaps
- Use both raw GAE and log-transformed GAE where appropriate to account for scale effects

_Note:_ This section is exploratory. It helps visualise concentration effects, assay separation, mixture-type structure and agreement between antioxidant assays before machine-learning model development.

### 4.1/ PCA on CB2-CB5
_Steps:_  
- Filter the dataset to retain CB2–CB5 multi-compound mixtures only
- Reshape the data into wide format with standard mixtures as features
- Perform PCA using standardised GAE values
- Repeat PCA using log-transformed and standardised GAE values
- Visualise PCA scores by assay, concentration and combination type
- Generate assay-specific PCA plots to examine whether CB2–CB5 mixture patterns differ between assays
- Report the proportion of variance explained by PC1 and PC2

_Note:_ PCA is used here as an unsupervised exploratory tool to assess whether mixture responses cluster primarily by concentration, assay type or combination complexity.


```python
# -----------------------------
# Step 9: PCA on CB2-5 GAE values
# -----------------------------
## option 1: Apply standardisation prior to PCA
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.markers as mmarkers
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np

# --- Prepare dataset for PCA ---
cb2_5_data_full = standards_clean[
    (standards_clean["comb_type"] != "CB1") &
    (standards_clean["std_mix"] != 1)
].copy()

# Reshape so each std_code is a column
pca_wide = cb2_5_data_full.pivot_table(
    index=["assay", "exp_conc", "rep"],
    columns="std_code",
    values="GAE_raw"
).reset_index()

# --- Fill missing & protect against log issues ---
epsilon = 1e-6
pca_wide = pca_wide.fillna(0)  # replace NaNs with 0
features = cb2_5_data_full["std_code"].unique().tolist()

# Replace any negative values (shouldn't happen with GAE) with 0
pca_wide[features] = pca_wide[features].clip(lower=0)


# --- Extract features and scale ---
features = cb2_5_data_full["std_code"].unique().tolist()
X = pca_wide[features].values
X_scaled = StandardScaler().fit_transform(X)

# --- PCA ---
pca = PCA(n_components=2)
pca_scores = pca.fit_transform(X_scaled)
pca_df_plot = pca_wide.copy()
pca_df_plot["PC1"] = pca_scores[:, 0]
pca_df_plot["PC2"] = pca_scores[:, 1]

# --- Marker styles for assays ---
assay_labels = sorted(pca_df_plot["assay"].unique())
markers_list = ['o', 's', '^', 'd', 'P', 'X', '*', 'v']
marker_map_assay = {assay: markers_list[i % len(markers_list)] for i, assay in enumerate(assay_labels)}

# --- Colour map for concentrations ---
unique_concs = sorted(pca_df_plot["exp_conc"].unique(), reverse=True)  # highest first
norm = plt.Normalize(vmin=min(unique_concs), vmax=max(unique_concs))
cmap = plt.colormaps.get_cmap('viridis_r')  # sequential dark-to-light
color_map_conc = {conc: cmap(norm(conc)) for conc in unique_concs}

# --- Plot PCA ---
plt.figure(figsize=(7, 6))
for assay in assay_labels:
    for conc in unique_concs:
        subset = pca_df_plot[(pca_df_plot["assay"] == assay) & (pca_df_plot["exp_conc"] == conc)]
        plt.scatter(
            subset["PC1"], subset["PC2"],
            color=color_map_conc[conc],
            marker=marker_map_assay[assay],
            edgecolor='k',
            s=80
        )

# --- Legends ---
# Assay legend
assay_handles = [
    plt.Line2D([0], [0], marker=marker_map_assay[a], color='w', markerfacecolor='grey', 
               markeredgecolor='k', markersize=8, linestyle='None', label=a)
    for a in assay_labels
]
# Concentration legend
conc_handles = [
    plt.Line2D([0], [0], marker='.', color='w', markerfacecolor=color_map_conc[c], 
               markeredgecolor='k', markersize=8, linestyle='None', label=f"{c}")
    for c in unique_concs
]

first_legend = plt.legend(handles=assay_handles, title="Assay", loc='upper right', bbox_to_anchor=(1.25, 1))
plt.gca().add_artist(first_legend)
plt.legend(handles=conc_handles, title="Concentration", loc='lower right', bbox_to_anchor=(1.3, 0))

# --- Axis labels, title, grid ---
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
plt.title("PCA of CB2-5 GAE Values\n(Standardised)", fontweight='bold', color='#3F007E', fontsize=11)
plt.grid(True, linestyle='--', alpha=0.5)
plt.axhline(0, color='grey', lw=0.8)
plt.axvline(0, color='grey', lw=0.8)
plt.gca().set_aspect('equal', adjustable='datalim')  # Equal scaling
plt.tight_layout()
plt.savefig("PCA_CB2-5_absorbance_standardised.png", dpi=600, bbox_inches='tight')
plt.show()

# Explained variance
print("Explained variance ratio:", pca.explained_variance_ratio_)

# -----------------------------
## Option 2: Apply log-transformation prior to standardisation
# --- Apply log transform ---
epsilon = 1e-6  # to avoid log(0)
X_log = np.log10(pca_wide[features] + epsilon)

# --- Standardise after log transform ---
X_scaled = StandardScaler().fit_transform(X_log)

# --- PCA ---
pca = PCA(n_components=2)
pca_scores = pca.fit_transform(X_scaled)
pca_df_plot = pca_wide.copy()
pca_df_plot["PC1"] = pca_scores[:, 0]
pca_df_plot["PC2"] = pca_scores[:, 1]

# --- Marker styles for assays ---
assay_labels = sorted(pca_df_plot["assay"].unique())
markers_list = ['o', 's', '^', 'd', 'P', 'X', '*', 'v']
marker_map_assay = {assay: markers_list[i % len(markers_list)] for i, assay in enumerate(assay_labels)}

# --- Colour map for concentrations ---
unique_concs = sorted(pca_df_plot["exp_conc"].unique(), reverse=True)  # highest first
norm = plt.Normalize(vmin=min(unique_concs), vmax=max(unique_concs))
cmap = plt.colormaps.get_cmap('viridis_r')  # sequential dark-to-light
color_map_conc = {conc: cmap(norm(conc)) for conc in unique_concs}

# --- Plot PCA ---
plt.figure(figsize=(7, 6))
for assay in assay_labels:
    for conc in unique_concs:
        subset = pca_df_plot[(pca_df_plot["assay"] == assay) & (pca_df_plot["exp_conc"] == conc)]
        plt.scatter(
            subset["PC1"], subset["PC2"],
            color=color_map_conc[conc],
            marker=marker_map_assay[assay],
            edgecolor='k',
            s=80
        )

# --- Legends ---
# Assay legend (markers)
assay_handles = [
    plt.Line2D([0], [0], marker=marker_map_assay[a], color='w', markerfacecolor='grey', 
               markeredgecolor='k', markersize=8, linestyle='None', label=a)
    for a in assay_labels
]
# Concentration legend (colours)
conc_handles = [
    plt.Line2D([0], [0], marker='.', color='w', markerfacecolor=color_map_conc[c], 
               markeredgecolor='k', markersize=8, linestyle='None', label=f"{c}")
    for c in unique_concs
]

first_legend = plt.legend(handles=assay_handles, title="Assay", loc='upper right', bbox_to_anchor=(1.25, 1))
plt.gca().add_artist(first_legend)
plt.legend(handles=conc_handles, title="Concentration", loc='lower right', bbox_to_anchor=(1.3, 0))

# --- Axis labels and title ---
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
plt.title("PCA of CB2-5 GAE Values\n(Log-transformed + Standardised)", fontweight='bold', color='#3F007E', fontsize=11)
plt.grid(True, linestyle='--', alpha=0.5)
plt.axhline(0, color='grey', lw=0.8)
plt.axvline(0, color='grey', lw=0.8)
plt.tight_layout()
plt.savefig("PCA_CB2-5_absorbance_log-standardised.png", dpi=600, bbox_inches='tight')
plt.show()

# -----------------------------
## Option 3: Apply log-transformation prior to standardisation and plot each assay individually
# --- Prepare data in wide format ---
pca_wide = cb2_5_data_full.pivot_table(
    index=["assay", "exp_conc", "rep", "comb_type"],  # keep comb_type for plotting
    columns="std_code",
    values="GAE_raw"
).reset_index()

# Fill missing and ensure no negatives before log
pca_wide = pca_wide.fillna(0)
features = cb2_5_data_full["std_code"].unique().tolist()
pca_wide[features] = pca_wide[features].clip(lower=0)

# --- Colour map for concentrations ---
unique_concs = sorted(pca_wide["exp_conc"].unique(), reverse=True)
norm = plt.Normalize(vmin=min(unique_concs), vmax=max(unique_concs))
cmap = plt.colormaps.get_cmap('viridis_r')  # highest conc = light
color_map_conc = {conc: cmap(norm(conc)) for conc in unique_concs}

# --- Marker map for comb_type ---
comb_types = sorted(pca_wide["comb_type"].unique())
marker_list = ['o', 's', '^', 'D', 'P', 'X', '*', 'v']
marker_map_comb = {ct: marker_list[i % len(marker_list)] for i, ct in enumerate(comb_types)}

# --- Figure setup ---
assay_labels = sorted(pca_wide["assay"].unique())
fig, axes = plt.subplots(2, 2, figsize=(10, 10))
axes = axes.flatten()

# --- Loop over assays ---
for ax, assay in zip(axes, assay_labels):
    df_assay = pca_wide[pca_wide["assay"] == assay].copy()

    # Log transform + standardise
    X_log = np.log10(df_assay[features] + 1e-6)
    X_scaled = StandardScaler().fit_transform(X_log)

    # PCA
    pca = PCA(n_components=2)
    pca_scores = pca.fit_transform(X_scaled)
    df_assay["PC1"] = pca_scores[:, 0]
    df_assay["PC2"] = pca_scores[:, 1]

    # Plot points by comb_type and concentration
    for ct in comb_types:
        for conc in unique_concs:
            subset = df_assay[(df_assay["comb_type"] == ct) & (df_assay["exp_conc"] == conc)]
            ax.scatter(
                subset["PC1"], subset["PC2"],
                color=color_map_conc[conc],
                marker=marker_map_comb[ct],
                edgecolor='k',
                s=80
            )

    # Axes formatting
    ax.set_title(f"{assay} – PCA", fontweight='bold', color='#3F007E')
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    ax.axhline(0, color='grey', lw=0.8)
    ax.axvline(0, color='grey', lw=0.8)
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.set_aspect('equal', adjustable='datalim')

# Hide unused axes
for ax in axes[len(assay_labels):]:
    ax.set_visible(False)

# --- Shared legends ---
# Concentration legend
conc_handles = [
    plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=color_map_conc[c],
               markeredgecolor='k', markersize=8, linestyle='None', label=f"{c}")
    for c in unique_concs
]
# comb_type legend
comb_handles = [
    plt.Line2D([0], [0], marker=marker_map_comb[ct], color='w', markerfacecolor='grey',
               markeredgecolor='k', markersize=8, linestyle='None', label=ct)
    for ct in comb_types
]

# Place legends outside
first_legend = fig.legend(handles=conc_handles, title="Concentration",
                          loc='center right', bbox_to_anchor=(1.12, 0.7))
fig.add_artist(first_legend)
fig.legend(handles=comb_handles, title="Combination Type",
           loc='center right', bbox_to_anchor=(1.12, 0.3))

plt.suptitle("PCA of CB2–CB5 GAE Values per Assay\n(Log-transformed + Standardised)",
             fontweight='bold', color='#3F007E', fontsize=14)
plt.tight_layout(rect=[0, 0, 0.95, 0.96])
plt.savefig("PCA_CB2-5_per_assay_log-standardised.png", dpi=600, bbox_inches='tight')
plt.show()

```


    
![png](output_10_0.png)
    


    Explained variance ratio: [0.4990115  0.27443034]
    


    
![png](output_10_2.png)
    



    
![png](output_10_3.png)
    


### 4.2/ Pairplots on CB1-CB5 and CB2-CB5
_Steps:_  
- Reshape the dataset into wide format with one column per assay
- Generate assay pairplots using raw GAE values for the full CB1–CB5 dataset
- Generate assay pairplots using raw GAE values for CB2–CB5 mixtures only
- Apply log10 transformation to GAE values to reduce scale effects
- Generate log-transformed assay pairplots for CB1–CB5 and CB2–CB5
- Add regression lines and R² annotations to evaluate pairwise assay agreement
- Colour observations by combination type to visualise how CB1–CB5 classes distribute across assay relationships

_Note:_ Pairplots provide a direct visual comparison of assay behaviour and help identify whether assays respond consistently across standards and mixtures.


```python
# -----------------------------
# Step 0: load standard data
# -----------------------------
standards_df = pd.read_csv("standard-assay-results.csv")
#display("standards_df dimensions:", standards_df.shape) # (1236, 17) last 7 columns are addiotional empty columns to remove
#display(standards_df.head())

# -----------------------------
# Step 1: Clean dataset
# -----------------------------
# Remove empty columns and rename relevant ones for clarity
standards_clean = standards_df.iloc[:, :10].copy()
standards_clean.columns = [
    "sample_type", "comb_type", "std_mix", "assay", "factor_correction",
    "std_code", "exp_conc", "rep", "GAE_raw", "GAE_corrected"
]

# -----------------------------
# Step 2: Summarise the experimental setup
# -----------------------------
summary = {
    "Unique assays": standards_clean["assay"].unique().tolist(),
    "Standard codes (A–E)": standards_clean["std_code"].unique().tolist(),
    "Combination types": standards_clean["comb_type"].unique().tolist(),
    "Mixture sizes": standards_clean["std_mix"].unique().tolist(),
    "Experimental concentration range": (
        standards_clean["exp_conc"].min(), standards_clean["exp_conc"].max()
    ),
    "Replicates per condition (min–max)": (
        standards_clean["rep"].value_counts().min(), standards_clean["rep"].value_counts().max()
    ),
    "Total measurements": len(standards_clean)
}

# Add a group type for visualisation
standards_clean['combo_level'] = standards_clean['std_code'].apply(lambda x: 'CB1' if len(x) == 1 else 'CB2–CB5')

# -----------------------------
# Step 3: Prepare data in wide format 
# -----------------------------
# using all data CB1-CB5
df_wide = standards_clean.pivot_table(
    index=["std_code", "exp_conc", "rep", "comb_type"],  # keep comb_type for plotting
    columns="assay",
    values="GAE_raw"
).reset_index()

# Identify assay columns (everything that's not an index/meta col)
meta_cols = ["std_code", "exp_conc", "rep", "comb_type"]
assay_cols = [c for c in df_wide.columns if c not in meta_cols]

# Optional: keep only rows with complete data across assays (pairplot hates too many NaNs)
df_plot = df_wide.dropna(subset=assay_cols)

# -----------------------------
# using only CB2-CB5 (excluding CB1)
cb2_5_data_full = standards_clean[
    (standards_clean["comb_type"] != "CB1") &
    (standards_clean["std_mix"] != 1)
].copy()

cb2_5_wide = cb2_5_data_full.pivot_table(
    index=["std_code", "exp_conc", "rep", "comb_type"],  # keep comb_type for plotting
    columns="assay",
    values="GAE_raw"
).reset_index()

# Identify assay columns (everything that's not an index/meta col)
meta_cols = ["std_code", "exp_conc", "rep", "comb_type"]
assay_cols = [c for c in cb2_5_wide.columns if c not in meta_cols]

# Optional: keep only rows with complete data across assays (pairplot hates too many NaNs)
cb2_5_plot = cb2_5_wide.dropna(subset=assay_cols)

# -----------------------------
# Log10 transform (all comb_type included)
# Clamp negative or zero values to a small positive number before log
df_plot_log = df_plot.copy()
df_plot_log[assay_cols] = df_plot_log[assay_cols].clip(lower=1e-6)
df_plot_log[assay_cols] = np.log10(df_plot_log[assay_cols])

# -----------------------------
# Log10 transform (CB1 excluded)
# Clamp negative or zero values to a small positive number before log
cb2_5_plot_log = cb2_5_plot.copy()
cb2_5_plot_log[assay_cols] = cb2_5_plot_log[assay_cols].clip(lower=1e-6)
cb2_5_plot_log[assay_cols] = np.log10(cb2_5_plot_log[assay_cols])


# -----------------------------
# Step 5: pairplots of assays using GAE on CB1-CB5
# -----------------------------
g = sns.pairplot(
    df_plot,
    vars=assay_cols,
    hue="comb_type",            # colour by fraction/type
    palette="Set1",
    diag_kind="kde",
    plot_kws={"alpha": 0.7, "edgecolor": "k"}
)

g.fig.suptitle(
    "Scatterplot Matrix of Assays on Standards (GAE)\n(CB1-CB5)",
    y=1.02, fontweight='bold', color='#3F007E'
)
plt.savefig("standards_scatterplot_matrix_Abs_CB1-CB5.png", dpi=600, bbox_inches="tight")
plt.show()

# -----------------------------
# Step 6: pairplots of assays using GAE on CB2-CB5
# -----------------------------
g = sns.pairplot(
    cb2_5_plot,
    vars=assay_cols,
    hue="comb_type",            # colour by fraction/type
    palette="Set1",
    diag_kind="kde",
    plot_kws={"alpha": 0.7, "edgecolor": "k"}
)

g.fig.suptitle(
    "Scatterplot Matrix of Assays on Standards (GAE)\n(CB2-CB5)",
    y=1.02, fontweight='bold', color='#3F007E'
)
plt.savefig("standards_scatterplot_matrix_Abs_CB2-CB5.png", dpi=600, bbox_inches="tight")
plt.show()


# -----------------------------
# Step 7: pairplots of assays using log-transformed GAE on CB1-CB5
# -----------------------------
# compute R2
def annotate_r2(x, y, **kwargs):
    """Compute and annotate R² without plotting regression lines."""
    ax = plt.gca()
    mask = ~np.isnan(x) & ~np.isnan(y)
    if mask.sum() > 1:
        X = np.array(x[mask]).reshape(-1, 1)
        y_vals = np.array(y[mask])
        model = LinearRegression().fit(X, y_vals)
        r2 = r2_score(y_vals, model.predict(X))
        ax.text(
            0.05, 0.9, f"$R^2$ = {r2:.2f}",
            transform=ax.transAxes, fontsize=8, fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.7)
        )

# Create pairplot
g = sns.pairplot(
    df_plot_log,
    vars=assay_cols,
    hue="comb_type",
    palette="Set1",
    diag_kind="kde",
    plot_kws={"alpha": 0.7, "edgecolor": "k"}
)

# Add R² annotations to off-diagonals
g.map_offdiag(annotate_r2)

# Title + save
g.fig.suptitle(
    "Scatterplot Matrix of Assays on Standards (Log10 GAE)\n(CB1-CB5)",
    y=1.02, fontweight='bold', color='#3F007E'
)
plt.savefig("standards_scatterplot_matrix_LogAbs_CB1-CB5.png", dpi=600, bbox_inches="tight")
plt.show()

# -----------------------------
# Step 8: pairplots of assays using log-transformed GAE on CB2-CB5
# -----------------------------
g = sns.pairplot(
    cb2_5_plot_log,
    vars=assay_cols,
    hue="comb_type",
    palette="Set1",
    diag_kind="kde",
    plot_kws={"alpha": 0.7, "edgecolor": "k"}
)

g.fig.suptitle(
    "Scatterplot Matrix of Assays on Standards (Log10 GAE)\n(CB2-CB5)",
    y=1.02, fontweight='bold', color='#3F007E'
)
plt.savefig("standards_scatterplot_matrix_LogAbs_CB2-CB5.png", dpi=600, bbox_inches="tight")
plt.show()
```


    
![png](output_12_0.png)
    



    
![png](output_12_1.png)
    



    
![png](output_12_2.png)
    



    
![png](output_12_3.png)
    



```python
# -----------------------------
# Step 7a: pairplots of assays using log-transformed GAE on CB1-CB5 with regression lines and R2
# -----------------------------

def annotate_single_regression(x, y, color=None, **kwargs):
    """Draw a single regression line and R² value for all points in the biplot."""
    ax = plt.gca()
    # Drop NaNs
    mask = ~np.isnan(x) & ~np.isnan(y)
    x_vals = np.array(x[mask]).reshape(-1, 1)
    y_vals = np.array(y[mask])

    if len(x_vals) > 1:
        model = LinearRegression().fit(x_vals, y_vals)
        r2 = r2_score(y_vals, model.predict(x_vals))
        # Regression line over full range
        xs = np.linspace(x_vals.min(), x_vals.max(), 100).reshape(-1, 1)
        ax.plot(xs, model.predict(xs), color="black", linewidth=1)
        # Annotate R²
        ax.text(
            0.05, 0.9, f"$R^2$ = {r2:.2f}",
            transform=ax.transAxes,
            fontsize=8, fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.7)
        )

# Build the grid but draw points separately from regression
g = sns.PairGrid(
    df_plot_log,
    vars=assay_cols,
    hue="comb_type",
    palette="Set1",
    diag_sharey=False
)

# Diagonals: KDE
g.map_diag(sns.kdeplot, fill=True, alpha=0.5)

# Off-diagonals: scatter by hue, then single regression line
g.map_offdiag(sns.scatterplot, alpha=0.7, edgecolor="k")
g.map_offdiag(annotate_single_regression)

# Legend + title
g.add_legend()
g.fig.suptitle(
    "Scatterplot Matrix of Assays on Standards (Log10 GAE)\n(CB1-CB5)",
    y=1.02, fontweight='bold', color='#3F007E'
)

plt.savefig("standards_scatterplot_matrix_LogAbs_CB1-CB5_regression-lines.png", dpi=600, bbox_inches="tight")
plt.show()
```


    
![png](output_13_0.png)
    


### 4.3/ Correlations on CB1-CB5 and CB2-CB5
_Steps:_  
- Use the wide-format assay table generated in Section 4.2
- Calculate Spearman correlations between assays using log10-transformed GAE values
- Calculate Spearman correlations between assays using raw GAE values as a robustness check
- Visualise assay-to-assay correlations as heatmaps
- Compare whether assay relationships are consistent across raw and log-transformed values

_Note:_ Spearman correlation is used because it evaluates monotonic assay relationships without assuming strictly linear behaviour. These correlations provide an additional summary of agreement between TPC, ABTS, DPPH and FRAP measurements.


```python
# =============================
# Correlations (CB1–CB5)
# =============================
# Recompute assay columns from the full wide table (avoid reuse from CB2–CB5)
meta_cols_full = ["std_code", "exp_conc", "rep", "comb_type"]
assay_cols_full = [c for c in df_wide.columns if c not in meta_cols_full]

# Matrix for correlations
M_raw = df_plot[assay_cols_full].copy()                 # complete rows only (from earlier)
M_log = np.log10(M_raw.clip(lower=1e-6))                # clamp to avoid log(0)

# ---- Spearman on log-transformed (recommended) ----
corr_spearman_log = M_log.corr(method="spearman")

plt.figure(figsize=(4,4))
ax = sns.heatmap(
    corr_spearman_log, vmin=-1, vmax=1, center=0,
    annot=True, fmt=".2f", square=True, linewidths=0.5, cmap="vlag"
)
ax.set_title("Assay Spearman Correlations \n(log10 GAE) \n(CB1–CB5)", color="#3F007E", fontweight="bold", fontsize=11)
plt.tight_layout()
plt.savefig("standards_assays_corr_heatmap_Spearman_LogAbs_CB1-CB5.png", dpi=600, bbox_inches="tight")
plt.show()

# ---- (Optional) Raw-scale Spearman, if you want to check robustness ----
corr_spearman_raw = M_raw.corr(method="spearman")
plt.figure(figsize=(4,4))
ax = sns.heatmap(
    corr_spearman_raw, vmin=-1, vmax=1, center=0,
    annot=True, fmt=".2f", square=True, linewidths=0.5, cmap="vlag"
)
ax.set_title("Assay Spearman Correlations \n(Spearman, GAE) \n(CB1–CB5)", color="#3F007E", fontweight="bold", fontsize=11)
plt.tight_layout()
plt.savefig("standards_assays_corr_heatmap_Spearman_RawAbs_CB1-CB5.png", dpi=600, bbox_inches="tight")
plt.show()

```


    
![png](output_15_0.png)
    



    
![png](output_15_1.png)
    


## 5/ ML to model concentration/GAE relationship from all antioxidant assays 
__Combined Model with Assay as Feature__   
Train a single model where:  
- Input features include compound info + assay type (one-hot encoded)
- Target is GAE  

This allows:  
- Modelling interactions between assay type and composition
- Comparing feature importance per assay
- Unified interpretability

_Steps:_  
- Reshape the data to wide format
- Include assay type as a one-hot encoded feature
- Show the resulting feature matrix
- Split the data (train/test)
- Fit a model
- Evaluate model
- Report feature coefficients


### 5.1/ Linear model
_Steps:_    
- Load and clean the full standard-mixture dataset (`n = 1236` replicate-level observations)
- Engineer model input features from compound-specific concentrations and assay type
- Include assay type as a one-hot encoded feature, using TPC as the reference assay
- Define experimental-condition groups to keep technical replicates together
- Split the data into a grouped training set and an independent grouped test set
- Perform grouped 5-fold cross-validation on the training set only
- Fit a Linear Regression model on the full training set
- Evaluate final model performance on the independent test set using R², MAE, and RMSE
- Report the number of observations, experimental-condition groups, input features, and model coefficients
- Plot predicted vs. observed values and residuals for the independent test set


```python
# ============================================================
# 5.1 / Machine-learning dataset setup + Linear Regression
# Reviewer-proof version:
# - uses full n = 1236 dataset
# - grouped independent train/test split
# - grouped 5-fold CV within training set only
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.base import clone
from IPython.display import display

# ------------------------------------------------------------
# Step 0: Load and clean data
# ------------------------------------------------------------
standards_df = pd.read_csv("standard-assay-results.csv")

standards_clean = standards_df.iloc[:, :10].copy()
standards_clean.columns = [
    "sample_type", "comb_type", "std_mix", "assay", "factor_correction",
    "std_code", "exp_conc", "rep", "GAE_raw", "GAE_corrected"
]

# Ensure expected data types
standards_clean["exp_conc"] = pd.to_numeric(standards_clean["exp_conc"], errors="coerce")
standards_clean["GAE_raw"] = pd.to_numeric(standards_clean["GAE_raw"], errors="coerce")
standards_clean["rep"] = pd.to_numeric(standards_clean["rep"], errors="coerce")

# Drop rows with missing essential values, if any
standards_clean = standards_clean.dropna(
    subset=["comb_type", "std_code", "assay", "exp_conc", "rep", "GAE_raw"]
).copy()

# ------------------------------------------------------------
# Step 1: Feature engineering
# ------------------------------------------------------------
valid_compounds = ["A", "B", "C", "D", "E"]

# Compound presence indicators
for compound in valid_compounds:
    standards_clean[compound] = standards_clean["std_code"].apply(
        lambda x: int(compound in str(x))
    )

# Number of compounds in each standard or mixture
standards_clean["num_compounds"] = standards_clean[valid_compounds].sum(axis=1)

# Per-compound concentration features
# For mixtures, total experimental concentration is divided equally across present compounds.
for compound in valid_compounds:
    standards_clean[f"{compound}_conc"] = (
        standards_clean[compound] *
        standards_clean["exp_conc"] /
        standards_clean["num_compounds"]
    )

# One-hot encode assay, using TPC as the reference/baseline assay
ml_df = pd.get_dummies(standards_clean, columns=["assay"], prefix="assay")

if "assay_TPC" in ml_df.columns:
    ml_df = ml_df.drop(columns=["assay_TPC"])

# Define input features and target
feature_cols = (
    [f"{compound}_conc" for compound in valid_compounds] +
    [col for col in ml_df.columns if col.startswith("assay_")]
)

X = ml_df[feature_cols].copy()
y = ml_df["GAE_raw"].copy()

# ------------------------------------------------------------
# Step 2: Define grouped split to avoid replicate leakage
# ------------------------------------------------------------
# All technical replicates for the same experimental condition are kept together.
ml_df["condition_id"] = (
    ml_df["sample_type"].astype(str) + "|" +
    ml_df["comb_type"].astype(str) + "|" +
    ml_df["std_code"].astype(str) + "|" +
    ml_df["exp_conc"].round(9).astype(str) + "|" +
    ml_df["assay_ABTS"].astype(str) + "|" +
    ml_df["assay_DPPH"].astype(str) + "|" +
    ml_df["assay_FRAP"].astype(str)
)

groups = ml_df["condition_id"]

# Independent held-out test set: 20% of experimental conditions
splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
train_idx, test_idx = next(splitter.split(X, y, groups=groups))

X_train = X.iloc[train_idx].copy()
X_test = X.iloc[test_idx].copy()
y_train = y.iloc[train_idx].copy()
y_test = y.iloc[test_idx].copy()

groups_train = groups.iloc[train_idx].copy()
groups_test = groups.iloc[test_idx].copy()

train_metadata = ml_df.iloc[train_idx].copy()
test_metadata = ml_df.iloc[test_idx].copy()

# ------------------------------------------------------------
# Step 3: Report dataset and split summary
# ------------------------------------------------------------
split_summary = pd.DataFrame({
    "Dataset": ["Full dataset", "Training set", "Independent test set"],
    "Rows": [len(ml_df), len(X_train), len(X_test)],
    "Experimental conditions": [
        groups.nunique(),
        groups_train.nunique(),
        groups_test.nunique()
    ],
    "Technical replicates per condition": [
        len(ml_df) / groups.nunique(),
        len(X_train) / groups_train.nunique(),
        len(X_test) / groups_test.nunique()
    ]
})

feature_summary = pd.DataFrame({
    "Feature_number": range(1, len(feature_cols) + 1),
    "Input_feature": feature_cols
})

display("Dataset split summary:", split_summary)
display("Model input features:", feature_summary)

# Save split information for reproducibility
split_output = ml_df[[
    "sample_type", "comb_type", "std_mix", "std_code", "exp_conc",
    "rep", "GAE_raw", "condition_id"
]].copy()

split_output["split"] = "training"
split_output.loc[test_idx, "split"] = "independent_test"

split_output.to_csv("standards_ML_grouped_train_test_split.csv", index=False)
ml_df.to_csv("standards_ML_dataset_model-inputs_full.csv", index=False)

# ------------------------------------------------------------
# Step 4: Helper functions for model evaluation
# ------------------------------------------------------------
def regression_metrics(y_true, y_pred):
    """Return R2, MAE and RMSE as a dictionary."""
    return {
        "R2": r2_score(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred))
    }


def grouped_cv_regression(model, X_data, y_data, group_data, n_splits=5):
    """
    Run grouped K-fold cross-validation.
    Groups prevent technical replicates from the same condition appearing
    in both training and validation folds.
    """
    cv = GroupKFold(n_splits=n_splits)
    fold_results = []

    for fold, (cv_train_idx, cv_val_idx) in enumerate(
        cv.split(X_data, y_data, groups=group_data), start=1
    ):
        model_cv = clone(model)

        X_cv_train = X_data.iloc[cv_train_idx]
        X_cv_val = X_data.iloc[cv_val_idx]
        y_cv_train = y_data.iloc[cv_train_idx]
        y_cv_val = y_data.iloc[cv_val_idx]

        model_cv.fit(X_cv_train, y_cv_train)
        y_cv_pred = model_cv.predict(X_cv_val)

        metrics = regression_metrics(y_cv_val, y_cv_pred)
        metrics["Fold"] = fold
        fold_results.append(metrics)

    fold_df = pd.DataFrame(fold_results)

    summary = {
        "CV_R2_mean": fold_df["R2"].mean(),
        "CV_R2_sd": fold_df["R2"].std(ddof=1),
        "CV_MAE_mean": fold_df["MAE"].mean(),
        "CV_MAE_sd": fold_df["MAE"].std(ddof=1),
        "CV_RMSE_mean": fold_df["RMSE"].mean(),
        "CV_RMSE_sd": fold_df["RMSE"].std(ddof=1)
    }

    return fold_df, summary

# ------------------------------------------------------------
# Step 5: Linear Regression baseline model
# ------------------------------------------------------------
lr_model = LinearRegression()

# Cross-validation is performed on the training set only
lr_cv_folds, lr_cv_summary = grouped_cv_regression(
    model=lr_model,
    X_data=X_train,
    y_data=y_train,
    group_data=groups_train,
    n_splits=5
)

# Fit final LR model on full training set
lr_model.fit(X_train, y_train)

# Evaluate once on the independent test set
y_test_pred_lr = lr_model.predict(X_test)
lr_test_metrics = regression_metrics(y_test, y_test_pred_lr)

# Coefficients
lr_coefficients = pd.Series(
    lr_model.coef_,
    index=feature_cols,
    name="LR_coefficient"
).sort_values(ascending=False)

# Collect model summary
lr_summary = pd.DataFrame([{
    "Model": "Linear Regression",
    **lr_cv_summary,
    "Independent_test_R2": lr_test_metrics["R2"],
    "Independent_test_MAE": lr_test_metrics["MAE"],
    "Independent_test_RMSE": lr_test_metrics["RMSE"],
    "n_full": len(ml_df),
    "n_train": len(X_train),
    "n_test": len(X_test),
    "n_features": len(feature_cols),
    "n_groups_full": groups.nunique(),
    "n_groups_train": groups_train.nunique(),
    "n_groups_test": groups_test.nunique(),
    "CV_strategy": "Grouped 5-fold CV on training set only",
    "Test_strategy": "Grouped 80/20 independent held-out test set",
    "Replicate_handling": "Technical replicates from the same condition kept in the same split/fold"
}])

display("Linear Regression grouped CV folds:", lr_cv_folds.round(4))
display("Linear Regression summary:", lr_summary.round(4))
display("Linear Regression coefficients:", lr_coefficients.round(4))

# Save outputs
lr_cv_folds.to_csv("standards_LR_grouped-CV_folds.csv", index=False)
lr_summary.to_csv("standards_LR_grouped-CV_independent-test_summary.csv", index=False)
lr_coefficients.to_csv("standards_LR_coefficients.csv")

lr_predictions = test_metadata[[
    "sample_type", "comb_type", "std_mix", "std_code", "exp_conc",
    "rep", "GAE_raw", "condition_id"
]].copy()
lr_predictions["GAE_predicted_LR"] = y_test_pred_lr
lr_predictions["residual_LR"] = lr_predictions["GAE_raw"] - lr_predictions["GAE_predicted_LR"]
lr_predictions.to_csv("standards_LR_independent-test_predictions.csv", index=False)

# ------------------------------------------------------------
# Step 6: Plot observed vs predicted for independent test set
# ------------------------------------------------------------
plt.figure(figsize=(6, 6))
plt.scatter(y_test, y_test_pred_lr, alpha=0.6, edgecolor="k")
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="orange", linestyle="--", lw=2,
    label="Perfect prediction (y = x)"
)

plt.xlabel("Observed GAE")
plt.ylabel("Predicted GAE")
plt.title(
    "Linear Regression: Independent Test Set\nObserved vs Predicted GAE",
    fontweight="bold", color="#3F007E", fontsize=11
)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("standards_LR_independent-test_obs-vs-pred.png", dpi=600, bbox_inches="tight")
plt.show()

# ------------------------------------------------------------
# Step 7: Residual plot for independent test set
# ------------------------------------------------------------
residuals_lr = y_test - y_test_pred_lr

plt.figure(figsize=(6, 4))
plt.scatter(y_test_pred_lr, residuals_lr, alpha=0.6, edgecolor="k")
plt.axhline(0, color="orange", linestyle="--", label="No residual (y = 0)")
plt.xlabel("Predicted GAE")
plt.ylabel("Residuals (Observed - Predicted)")
plt.title(
    "Linear Regression: Independent Test Set Residuals",
    fontweight="bold", color="#3F007E", fontsize=11
)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("standards_LR_independent-test_residuals.png", dpi=600, bbox_inches="tight")
plt.show()
```


    'Dataset split summary:'



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Dataset</th>
      <th>Rows</th>
      <th>Experimental conditions</th>
      <th>Technical replicates per condition</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Full dataset</td>
      <td>1236</td>
      <td>412</td>
      <td>3.0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Training set</td>
      <td>987</td>
      <td>329</td>
      <td>3.0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Independent test set</td>
      <td>249</td>
      <td>83</td>
      <td>3.0</td>
    </tr>
  </tbody>
</table>
</div>



    'Model input features:'



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Feature_number</th>
      <th>Input_feature</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>A_conc</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2</td>
      <td>B_conc</td>
    </tr>
    <tr>
      <th>2</th>
      <td>3</td>
      <td>C_conc</td>
    </tr>
    <tr>
      <th>3</th>
      <td>4</td>
      <td>D_conc</td>
    </tr>
    <tr>
      <th>4</th>
      <td>5</td>
      <td>E_conc</td>
    </tr>
    <tr>
      <th>5</th>
      <td>6</td>
      <td>assay_ABTS</td>
    </tr>
    <tr>
      <th>6</th>
      <td>7</td>
      <td>assay_DPPH</td>
    </tr>
    <tr>
      <th>7</th>
      <td>8</td>
      <td>assay_FRAP</td>
    </tr>
  </tbody>
</table>
</div>



    'Linear Regression grouped CV folds:'



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>R2</th>
      <th>MAE</th>
      <th>RMSE</th>
      <th>Fold</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0.2659</td>
      <td>0.2909</td>
      <td>0.3555</td>
      <td>1</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0.0525</td>
      <td>0.2699</td>
      <td>0.3324</td>
      <td>2</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0.2854</td>
      <td>0.2252</td>
      <td>0.2695</td>
      <td>3</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0.0636</td>
      <td>0.2947</td>
      <td>0.3586</td>
      <td>4</td>
    </tr>
    <tr>
      <th>4</th>
      <td>-0.0419</td>
      <td>0.3011</td>
      <td>0.3886</td>
      <td>5</td>
    </tr>
  </tbody>
</table>
</div>



    'Linear Regression summary:'



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Model</th>
      <th>CV_R2_mean</th>
      <th>CV_R2_sd</th>
      <th>CV_MAE_mean</th>
      <th>CV_MAE_sd</th>
      <th>CV_RMSE_mean</th>
      <th>CV_RMSE_sd</th>
      <th>Independent_test_R2</th>
      <th>Independent_test_MAE</th>
      <th>Independent_test_RMSE</th>
      <th>n_full</th>
      <th>n_train</th>
      <th>n_test</th>
      <th>n_features</th>
      <th>n_groups_full</th>
      <th>n_groups_train</th>
      <th>n_groups_test</th>
      <th>CV_strategy</th>
      <th>Test_strategy</th>
      <th>Replicate_handling</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Linear Regression</td>
      <td>0.1251</td>
      <td>0.1436</td>
      <td>0.2763</td>
      <td>0.0309</td>
      <td>0.3409</td>
      <td>0.0447</td>
      <td>0.0827</td>
      <td>0.2946</td>
      <td>0.3612</td>
      <td>1236</td>
      <td>987</td>
      <td>249</td>
      <td>8</td>
      <td>412</td>
      <td>329</td>
      <td>83</td>
      <td>Grouped 5-fold CV on training set only</td>
      <td>Grouped 80/20 independent held-out test set</td>
      <td>Technical replicates from the same condition k...</td>
    </tr>
  </tbody>
</table>
</div>



    'Linear Regression coefficients:'



    assay_FRAP    0.3217
    assay_DPPH    0.0177
    assay_ABTS   -0.0815
    D_conc       -0.9801
    A_conc       -3.1273
    C_conc       -4.0920
    E_conc       -5.4977
    B_conc       -5.8211
    Name: LR_coefficient, dtype: float64



    
![png](output_18_10.png)
    



    
![png](output_18_11.png)
    


__Interpretation:__

##### 📊 1. Dataset, validation design and model performance metrics
- The Linear Regression model was evaluated using the revised grouped validation framework.
- The full dataset contained 1,236 replicate-level observations, representing 412 experimental conditions.
- The grouped split produced:
  - Training set: 987 observations from 329 experimental conditions
  - Independent test set: 249 observations from 83 experimental conditions
- Technical replicates from the same condition were kept together in the same split/fold, reducing replicate leakage.
- Cross-validation was performed as grouped 5-fold CV on the training set only.
- CV performance was weak:
  - CV R² = 0.125 ± 0.144
  - CV MAE = 0.276 ± 0.031
  - CV RMSE = 0.341 ± 0.045
- Independent test-set performance was also poor:
  - Test R² = 0.083
  - Test MAE = 0.295
  - Test RMSE = 0.361
- These results indicate that Linear Regression explains only a small proportion of the variance in GAE values and does not generalise well to held-out experimental conditions.

---

##### 🧪 2. Regression coefficients
- The model used 8 input features:
  - 5 compound-specific concentration features: A_conc, B_conc, C_conc, D_conc, E_conc
  - 3 assay indicators: assay_ABTS, assay_DPPH, assay_FRAP, with TPC used as the reference assay
- The assay coefficients show that FRAP has the largest positive assay effect relative to TPC, while ABTS is slightly negative and DPPH is close to neutral.
- The compound-concentration coefficients are mostly negative in this fitted linear model, which is not chemically intuitive in isolation.
- This suggests that a simple additive linear model is not appropriate for these data, where assay-specific behaviour and mixture non-additivity are likely important.

---

##### 📊 3. Scatter plot: observed vs predicted
- The observed vs predicted plot shows poor alignment with the y = x identity line.
- Predicted values are compressed into a narrow range, while observed GAE values span a much broader range.
- High observed GAE values are strongly underpredicted.
- Low and mid-range observations are inconsistently predicted, with several points showing substantial deviation from the identity line.
- This pattern indicates that the linear model cannot capture the response surface of the full standard-mixture dataset.

---

##### 4. 🟰 Residuals plot
- The residuals are not randomly scattered around zero.
- Residuals show clear structure and large spread across the prediction range.
- Several high positive residuals indicate strong underprediction of high observed GAE values.
- Clusters of negative residuals indicate overprediction for some lower and intermediate observations.
- This non-random residual pattern confirms violation of the linearity assumption and supports the need for non-linear models.

---

##### 5. 🧠 Summary
- R² is low under both grouped CV and independent test-set validation.
- MAE and RMSE remain high relative to the GAE scale.
- Predicted values are overly compressed and fail to track the full observed range.
- Residuals are structured rather than random.
- Overall, Linear Regression provides a useful baseline model, but it is insufficient for modelling the assay- and mixture-dependent behaviour of the antioxidant standard dataset.

__Conclusions:__  
Despite the strong linearity observed for individual CB1 standard curves, Linear Regression performs poorly when applied to the full CB1–CB5 dataset under grouped independent validation. This likely reflects non-linear assay responses, compound-mixture effects, and non-additive behaviour that cannot be represented adequately by a simple linear additive model. Non-linear ensemble models such as Random Forest and XGBoost are therefore required for the next modelling step.


### 5.2/ Non-linear model 1 - Random Forest (RF)
_Steps:_    
- Reuse the full model-input dataset and grouped train/test split created in Section 5.1
- Reuse the same compound-specific concentration features and one-hot encoded assay features
- Keep technical replicates from the same experimental condition together in all splits/folds
- Tune Random Forest hyperparameters using RandomizedSearchCV with grouped 5-fold cross-validation on the training set only
- Fit the selected Random Forest model on the full training set
- Evaluate final model performance on the independent test set using R², MAE, and RMSE
- Report the selected hyperparameters, grouped cross-validation results, independent test-set metrics, and feature importances
- Plot predicted vs. observed values and residuals for the independent test set   

_Note:_ Random Forest is generally robust on small and moderately structured datasets, but Reviewer 2 requested model hyperparameters and stronger evidence of model robustness.  
Therefore, Random Forest hyperparameters are now tuned within the training set only, and final performance is assessed once on the independent grouped test set.


```python
# ============================================================
# 5.2 / Random Forest model
# Reviewer-proof version:
# - reuses the same grouped train/test split from Section 5.1
# - performs RF hyperparameter tuning on the training set only
# - performs grouped 5-fold CV on the training set only
# - evaluates final RF model once on the independent test set
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV, GroupKFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from IPython.display import display

# ------------------------------------------------------------
# Step 0: Check that Section 5.1 has been run
# ------------------------------------------------------------
required_objects = [
    "X_train", "X_test", "y_train", "y_test",
    "groups_train", "test_metadata", "feature_cols",
    "regression_metrics", "grouped_cv_regression"
]

missing_objects = [obj for obj in required_objects if obj not in globals()]

if missing_objects:
    raise RuntimeError(
        "Please run Section 5.1 first. Missing objects: "
        + ", ".join(missing_objects)
    )

# ------------------------------------------------------------
# Step 1: Define Random Forest model and hyperparameter search
# ------------------------------------------------------------
rf_base = RandomForestRegressor(
    random_state=42,
    n_jobs=-1
)

rf_param_dist = {
    "n_estimators": [200, 300, 500, 800],
    "max_depth": [None, 4, 6, 8, 10, 15],
    "min_samples_split": [2, 4, 6, 10],
    "min_samples_leaf": [1, 2, 3, 5],
    "max_features": ["sqrt", "log2", None],
    "bootstrap": [True]
}

rf_group_cv = GroupKFold(n_splits=5)

rf_search = RandomizedSearchCV(
    estimator=rf_base,
    param_distributions=rf_param_dist,
    n_iter=40,
    scoring="r2",
    cv=rf_group_cv,
    random_state=42,
    n_jobs=-1,
    refit=True,
    return_train_score=True
)

# Hyperparameter tuning is performed on the training set only
rf_search.fit(X_train, y_train, groups=groups_train)

rf_best_model = rf_search.best_estimator_

# ------------------------------------------------------------
# Step 2: Grouped CV performance for the selected RF model
# ------------------------------------------------------------
rf_cv_folds, rf_cv_summary = grouped_cv_regression(
    model=rf_best_model,
    X_data=X_train,
    y_data=y_train,
    group_data=groups_train,
    n_splits=5
)

# ------------------------------------------------------------
# Step 3: Fit final RF model on full training set
# ------------------------------------------------------------
rf_best_model.fit(X_train, y_train)

# Independent test-set prediction
y_test_pred_rf = rf_best_model.predict(X_test)

# Independent test-set metrics
rf_test_metrics = regression_metrics(y_test, y_test_pred_rf)

# ------------------------------------------------------------
# Step 4: Feature importance and hyperparameter summary
# ------------------------------------------------------------
rf_feature_importance = pd.Series(
    rf_best_model.feature_importances_,
    index=feature_cols,
    name="RF_feature_importance"
).sort_values(ascending=False)

rf_hyperparameters = pd.DataFrame({
    "Hyperparameter": list(rf_search.best_params_.keys()),
    "Selected_value": list(rf_search.best_params_.values())
}).sort_values("Hyperparameter")

rf_search_results = pd.DataFrame(rf_search.cv_results_).sort_values(
    "rank_test_score"
)

# Collect model summary
rf_summary = pd.DataFrame([{
    "Model": "Random Forest",
    **rf_cv_summary,
    "Independent_test_R2": rf_test_metrics["R2"],
    "Independent_test_MAE": rf_test_metrics["MAE"],
    "Independent_test_RMSE": rf_test_metrics["RMSE"],
    "n_train": len(X_train),
    "n_test": len(X_test),
    "n_features": len(feature_cols),
    "n_groups_train": groups_train.nunique(),
    "n_groups_test": groups_test.nunique(),
    "CV_strategy": "Grouped 5-fold CV on training set only",
    "Test_strategy": "Grouped 80/20 independent held-out test set",
    "Tuning_strategy": "RandomizedSearchCV with grouped 5-fold CV on training set only",
    "Replicate_handling": "Technical replicates from the same condition kept in the same split/fold"
}])

# ------------------------------------------------------------
# Step 5: Display outputs
# ------------------------------------------------------------
display("Random Forest selected hyperparameters:", rf_hyperparameters)
display("Random Forest grouped CV folds:", rf_cv_folds.round(4))
display("Random Forest summary:", rf_summary.round(4))
display("Random Forest feature importance:", rf_feature_importance.round(4))

# ------------------------------------------------------------
# Step 6: Save outputs
# ------------------------------------------------------------
rf_cv_folds.to_csv("standards_RF_grouped-CV_folds.csv", index=False)
rf_summary.to_csv("standards_RF_grouped-CV_independent-test_summary.csv", index=False)
rf_feature_importance.to_csv("standards_RF_feature_importance.csv")
rf_hyperparameters.to_csv("standards_RF_selected_hyperparameters.csv", index=False)
rf_search_results.to_csv("standards_RF_hyperparameter-search_results.csv", index=False)

rf_predictions = test_metadata[[
    "sample_type", "comb_type", "std_mix", "std_code", "exp_conc",
    "rep", "GAE_raw", "condition_id"
]].copy()

rf_predictions["GAE_predicted_RF"] = y_test_pred_rf
rf_predictions["residual_RF"] = rf_predictions["GAE_raw"] - rf_predictions["GAE_predicted_RF"]
rf_predictions.to_csv("standards_RF_independent-test_predictions.csv", index=False)

# ------------------------------------------------------------
# Step 7: Plot observed vs predicted for independent test set
# ------------------------------------------------------------
plt.figure(figsize=(6, 6))
plt.scatter(y_test, y_test_pred_rf, alpha=0.6, edgecolor="k")
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="orange", linestyle="--", lw=2,
    label="Perfect prediction (y = x)"
)

plt.xlabel("Observed GAE")
plt.ylabel("Predicted GAE")
plt.title(
    "Random Forest: Independent Test Set\nObserved vs Predicted GAE",
    fontweight="bold", color="#3F007E", fontsize=11
)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("standards_RF_independent-test_obs-vs-pred.png", dpi=600, bbox_inches="tight")
plt.show()

# ------------------------------------------------------------
# Step 8: Residual plot for independent test set
# ------------------------------------------------------------
residuals_rf = y_test - y_test_pred_rf

plt.figure(figsize=(6, 4))
plt.scatter(y_test_pred_rf, residuals_rf, alpha=0.6, edgecolor="k")
plt.axhline(0, color="orange", linestyle="--", label="No residual (y = 0)")
plt.xlabel("Predicted GAE")
plt.ylabel("Residuals (Observed - Predicted)")
plt.title(
    "Random Forest: Independent Test Set Residuals",
    fontweight="bold", color="#3F007E", fontsize=11
)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("standards_RF_independent-test_residuals.png", dpi=600, bbox_inches="tight")
plt.show()

```


    'Random Forest selected hyperparameters:'



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Hyperparameter</th>
      <th>Selected_value</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>5</th>
      <td>bootstrap</td>
      <td>True</td>
    </tr>
    <tr>
      <th>4</th>
      <td>max_depth</td>
      <td>10</td>
    </tr>
    <tr>
      <th>3</th>
      <td>max_features</td>
      <td>sqrt</td>
    </tr>
    <tr>
      <th>2</th>
      <td>min_samples_leaf</td>
      <td>3</td>
    </tr>
    <tr>
      <th>1</th>
      <td>min_samples_split</td>
      <td>4</td>
    </tr>
    <tr>
      <th>0</th>
      <td>n_estimators</td>
      <td>800</td>
    </tr>
  </tbody>
</table>
</div>



    'Random Forest grouped CV folds:'



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>R2</th>
      <th>MAE</th>
      <th>RMSE</th>
      <th>Fold</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0.5203</td>
      <td>0.2190</td>
      <td>0.2874</td>
      <td>1</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0.2750</td>
      <td>0.2379</td>
      <td>0.2908</td>
      <td>2</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0.3687</td>
      <td>0.2024</td>
      <td>0.2533</td>
      <td>3</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0.3156</td>
      <td>0.2308</td>
      <td>0.3066</td>
      <td>4</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0.3011</td>
      <td>0.2399</td>
      <td>0.3183</td>
      <td>5</td>
    </tr>
  </tbody>
</table>
</div>



    'Random Forest summary:'



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Model</th>
      <th>CV_R2_mean</th>
      <th>CV_R2_sd</th>
      <th>CV_MAE_mean</th>
      <th>CV_MAE_sd</th>
      <th>CV_RMSE_mean</th>
      <th>CV_RMSE_sd</th>
      <th>Independent_test_R2</th>
      <th>Independent_test_MAE</th>
      <th>Independent_test_RMSE</th>
      <th>n_train</th>
      <th>n_test</th>
      <th>n_features</th>
      <th>n_groups_train</th>
      <th>n_groups_test</th>
      <th>CV_strategy</th>
      <th>Test_strategy</th>
      <th>Tuning_strategy</th>
      <th>Replicate_handling</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Random Forest</td>
      <td>0.3561</td>
      <td>0.098</td>
      <td>0.226</td>
      <td>0.0155</td>
      <td>0.2913</td>
      <td>0.0246</td>
      <td>0.5142</td>
      <td>0.1914</td>
      <td>0.2629</td>
      <td>987</td>
      <td>249</td>
      <td>8</td>
      <td>329</td>
      <td>83</td>
      <td>Grouped 5-fold CV on training set only</td>
      <td>Grouped 80/20 independent held-out test set</td>
      <td>RandomizedSearchCV with grouped 5-fold CV on t...</td>
      <td>Technical replicates from the same condition k...</td>
    </tr>
  </tbody>
</table>
</div>



    'Random Forest feature importance:'



    assay_FRAP    0.2052
    E_conc        0.1510
    D_conc        0.1411
    B_conc        0.1304
    A_conc        0.1297
    C_conc        0.1136
    assay_ABTS    0.0701
    assay_DPPH    0.0590
    Name: RF_feature_importance, dtype: float64



    
![png](output_21_8.png)
    



    
![png](output_21_9.png)
    


__Interpretation:__  
The **Random Forest (RF) regression model** was trained and evaluated using the same grouped validation framework as the Linear Regression model. It improves substantially over Linear Regression, but its performance is more modest under the stricter grouped independent-test design than under the previous row-wise split.

---

##### 🧪 Model Evaluation Metrics

```python
{
 'CV R² Mean': 0.3561,
 'CV R² SD': 0.0980,
 'CV MAE Mean': 0.2260,
 'CV RMSE Mean': 0.2913,
 'Independent Test R²': 0.5142,
 'Independent Test MAE': 0.1914,
 'Independent Test RMSE': 0.2629
}
````

| Metric                    | Interpretation                                                                            |
| ------------------------- | ----------------------------------------------------------------------------------------- |
| **CV R² = 0.356 ± 0.098** | Moderate cross-validated performance under grouped 5-fold CV.                             |
| **Test R² = 0.514**       | The model explains approximately 51% of the variance in the independent grouped test set. |
| **Test MAE = 0.191**      | Average prediction error is lower than Linear Regression, but still substantial.          |
| **Test RMSE = 0.263**     | Remaining larger errors indicate that some held-out conditions are poorly predicted.      |

✅ Random Forest clearly improves over Linear Regression, but the grouped validation design shows that prediction of fully held-out experimental conditions remains challenging.

---

##### ⚙️ Selected hyperparameters

```text
bootstrap          True
max_depth          10
max_features       sqrt
min_samples_leaf   3
min_samples_split  4
n_estimators       800
```

* Hyperparameters were selected using RandomizedSearchCV with grouped 5-fold cross-validation on the training set only.
* The selected model uses many trees (`n_estimators = 800`) and moderate depth (`max_depth = 10`).
* The use of `min_samples_leaf = 3`, `min_samples_split = 4`, and `max_features = sqrt` adds regularisation and reduces overfitting.
* This is a more defensible model specification for the manuscript because the hyperparameters are now explicitly reported.

---

##### 📉 Residual Plot Interpretation

From the **independent test-set residual plot**:

* Residuals are more centred around zero than for Linear Regression.
* The model reduces the extreme compression observed in the linear model.
* However, residuals remain structured rather than fully random.
* Some large positive residuals remain, indicating underprediction of selected high-GAE observations.
* Some negative residual clusters also remain, indicating overprediction for some lower or intermediate observations.

✅ RF captures some non-linear structure, but the residual pattern shows that it still does not fully model all assay- and mixture-dependent variation.

---

##### 🧬 Feature Importance

```text
assay_FRAP    0.2052
E_conc        0.1510
D_conc        0.1411
B_conc        0.1304
A_conc        0.1297
C_conc        0.1136
assay_ABTS    0.0701
assay_DPPH    0.0590
```

* **assay_FRAP** is the strongest feature, indicating that assay identity contributes substantially to predicted GAE.
* Compound concentration features all contribute meaningfully, with **E_conc**, **D_conc**, and **B_conc** ranking highest among the compounds.
* The importance values are more balanced than the Linear Regression coefficients, suggesting that RF captures distributed non-linear contributions from compounds and assays.

✅ These results support the importance of both assay type and compound composition in determining measured antioxidant response.

---

##### 🔀 Cross-Validation Performance

```python
{
 'Fold R² range': 0.275 to 0.520,
 'CV R² Mean': 0.356,
 'CV R² SD': 0.098,
 'CV RMSE Mean': 0.291,
 'CV RMSE SD': 0.025
}
```

* Grouped CV performance varies across folds, indicating that prediction accuracy depends on which experimental conditions are held out.
* The CV R² values are consistently positive, unlike the weak Linear Regression baseline.
* However, the moderate CV R² confirms that RF does not achieve near-perfect generalisation under the stricter grouped validation design.

✅ This is an important and more realistic estimate of robustness than the previous row-wise validation.

---

##### 🧠 Final Interpretation

| Aspect                       | Outcome                                    |
| ---------------------------- | ------------------------------------------ |
| Model Fit                    | Improved over Linear Regression            |
| Independent Test Performance | Moderate                                   |
| Residuals                    | Improved but still structured              |
| Generalisation by Grouped CV | Moderate and fold-dependent                |
| Feature Interpretation       | Assay and compound features both important |
| Synergy Scoring              | Not performed in this section              |

> 📌 **Conclusion**: The tuned Random Forest model provides a clear improvement over Linear Regression and captures important non-linear assay and compound effects. However, under grouped independent validation, its predictive performance remains moderate rather than excellent. This supports continuing to the tuned XGBoost model, which will be evaluated using the same grouped train/test split and cross-validation framework.


### 5.3/ Non-linear model 2 - XGBoost  
_Steps:_    
- Reuse the full model-input dataset and grouped train/test split created in Section 5.1
- Reuse the same compound-specific concentration features and one-hot encoded assay features
- Keep technical replicates from the same experimental condition together in all splits/folds
- Tune XGBoost hyperparameters using RandomizedSearchCV with grouped 5-fold cross-validation on the training set only
- Fit the selected XGBoost model on the full training set
- Evaluate final model performance on the independent test set using R², MAE, and RMSE
- Report the selected hyperparameters, grouped cross-validation results, independent test-set metrics, and feature importances
- Plot predicted vs. observed values and residuals for the independent test set  

_NOTE:_ XGBoost is highly flexible and sensitive to hyperparameter settings. Reviewer 2 requested model hyperparameters and stronger evidence of robustness.  
Therefore, XGBoost hyperparameters are tuned within the training set only, and final model performance is assessed once on the independent grouped test set.


```python
# ============================================================
# 5.3 / Tuned XGBoost model
# Reviewer-proof version:
# - reuses the same grouped train/test split from Section 5.1
# - performs XGBoost hyperparameter tuning on the training set only
# - performs grouped 5-fold CV on the training set only
# - evaluates final XGB model once on the independent test set
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from xgboost import XGBRegressor
from sklearn.model_selection import RandomizedSearchCV, GroupKFold
from IPython.display import display

# ------------------------------------------------------------
# Step 0: Check that Section 5.1 has been run
# ------------------------------------------------------------
required_objects = [
    "X_train", "X_test", "y_train", "y_test",
    "groups_train", "groups_test", "test_metadata", "feature_cols",
    "regression_metrics", "grouped_cv_regression"
]

missing_objects = [obj for obj in required_objects if obj not in globals()]

if missing_objects:
    raise RuntimeError(
        "Please run Section 5.1 first. Missing objects: "
        + ", ".join(missing_objects)
    )

# ------------------------------------------------------------
# Step 1: Define XGBoost model and hyperparameter search
# ------------------------------------------------------------
xgb_base = XGBRegressor(
    objective="reg:squarederror",
    random_state=42,
    n_jobs=-1
)

xgb_param_dist = {
    "n_estimators": [100, 200, 300, 500, 800],
    "max_depth": [2, 3, 4, 5, 6, 8, 10],
    "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
    "subsample": [0.6, 0.8, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "min_child_weight": [1, 2, 3, 5, 10],
    "gamma": [0, 0.01, 0.05, 0.1, 0.2],
    "reg_alpha": [0, 0.001, 0.01, 0.1],
    "reg_lambda": [0.5, 1, 2, 5, 10]
}

xgb_group_cv = GroupKFold(n_splits=5)

xgb_search = RandomizedSearchCV(
    estimator=xgb_base,
    param_distributions=xgb_param_dist,
    n_iter=60,
    scoring="r2",
    cv=xgb_group_cv,
    random_state=42,
    n_jobs=-1,
    refit=True,
    return_train_score=True
)

# Hyperparameter tuning is performed on the training set only
xgb_search.fit(X_train, y_train, groups=groups_train)

xgb_best_model = xgb_search.best_estimator_

# ------------------------------------------------------------
# Step 2: Grouped CV performance for the selected XGB model
# ------------------------------------------------------------
xgb_cv_folds, xgb_cv_summary = grouped_cv_regression(
    model=xgb_best_model,
    X_data=X_train,
    y_data=y_train,
    group_data=groups_train,
    n_splits=5
)

# ------------------------------------------------------------
# Step 3: Fit final XGB model on full training set
# ------------------------------------------------------------
xgb_best_model.fit(X_train, y_train)

# Independent test-set prediction
y_test_pred_xgb = xgb_best_model.predict(X_test)

# Independent test-set metrics
xgb_test_metrics = regression_metrics(y_test, y_test_pred_xgb)

# ------------------------------------------------------------
# Step 4: Feature importance and hyperparameter summary
# ------------------------------------------------------------
xgb_feature_importance = pd.Series(
    xgb_best_model.feature_importances_,
    index=feature_cols,
    name="XGB_feature_importance"
).sort_values(ascending=False)

xgb_hyperparameters = pd.DataFrame({
    "Hyperparameter": list(xgb_search.best_params_.keys()),
    "Selected_value": list(xgb_search.best_params_.values())
}).sort_values("Hyperparameter")

xgb_search_results = pd.DataFrame(xgb_search.cv_results_).sort_values(
    "rank_test_score"
)

# Collect model summary
xgb_summary = pd.DataFrame([{
    "Model": "XGBoost tuned",
    **xgb_cv_summary,
    "Independent_test_R2": xgb_test_metrics["R2"],
    "Independent_test_MAE": xgb_test_metrics["MAE"],
    "Independent_test_RMSE": xgb_test_metrics["RMSE"],
    "n_train": len(X_train),
    "n_test": len(X_test),
    "n_features": len(feature_cols),
    "n_groups_train": groups_train.nunique(),
    "n_groups_test": groups_test.nunique(),
    "CV_strategy": "Grouped 5-fold CV on training set only",
    "Test_strategy": "Grouped 80/20 independent held-out test set",
    "Tuning_strategy": "RandomizedSearchCV with grouped 5-fold CV on training set only",
    "Replicate_handling": "Technical replicates from the same condition kept in the same split/fold"
}])

# ------------------------------------------------------------
# Step 5: Display outputs
# ------------------------------------------------------------
display("XGBoost selected hyperparameters:", xgb_hyperparameters)
display("XGBoost grouped CV folds:", xgb_cv_folds.round(4))
display("XGBoost summary:", xgb_summary.round(4))
display("XGBoost feature importance:", xgb_feature_importance.round(4))

# ------------------------------------------------------------
# Step 6: Save outputs
# ------------------------------------------------------------
xgb_cv_folds.to_csv("standards_XGB_grouped-CV_folds.csv", index=False)
xgb_summary.to_csv("standards_XGB_grouped-CV_independent-test_summary.csv", index=False)
xgb_feature_importance.to_csv("standards_XGB_feature_importance.csv")
xgb_hyperparameters.to_csv("standards_XGB_selected_hyperparameters.csv", index=False)
xgb_search_results.to_csv("standards_XGB_hyperparameter-search_results.csv", index=False)

xgb_predictions = test_metadata[[
    "sample_type", "comb_type", "std_mix", "std_code", "exp_conc",
    "rep", "GAE_raw", "condition_id"
]].copy()

xgb_predictions["GAE_predicted_XGB"] = y_test_pred_xgb
xgb_predictions["residual_XGB"] = xgb_predictions["GAE_raw"] - xgb_predictions["GAE_predicted_XGB"]
xgb_predictions.to_csv("standards_XGB_independent-test_predictions.csv", index=False)

# ------------------------------------------------------------
# Step 7: Plot observed vs predicted for independent test set
# ------------------------------------------------------------
plt.figure(figsize=(6, 6))
plt.scatter(y_test, y_test_pred_xgb, alpha=0.6, edgecolor="k")
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="orange", linestyle="--", lw=2,
    label="Perfect prediction (y = x)"
)

plt.xlabel("Observed GAE")
plt.ylabel("Predicted GAE")
plt.title(
    "XGBoost Tuned: Independent Test Set\nObserved vs Predicted GAE",
    fontweight="bold", color="#3F007E", fontsize=11
)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("standards_XGB_independent-test_obs-vs-pred.png", dpi=600, bbox_inches="tight")
plt.show()

# ------------------------------------------------------------
# Step 8: Residual plot for independent test set
# ------------------------------------------------------------
residuals_xgb = y_test - y_test_pred_xgb

plt.figure(figsize=(6, 4))
plt.scatter(y_test_pred_xgb, residuals_xgb, alpha=0.6, edgecolor="k")
plt.axhline(0, color="orange", linestyle="--", label="No residual (y = 0)")
plt.xlabel("Predicted GAE")
plt.ylabel("Residuals (Observed - Predicted)")
plt.title(
    "XGBoost Tuned: Independent Test Set Residuals",
    fontweight="bold", color="#3F007E", fontsize=11
)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("standards_XGB_independent-test_residuals.png", dpi=600, bbox_inches="tight")
plt.show()

```


    'XGBoost selected hyperparameters:'



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Hyperparameter</th>
      <th>Selected_value</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>8</th>
      <td>colsample_bytree</td>
      <td>0.800</td>
    </tr>
    <tr>
      <th>7</th>
      <td>gamma</td>
      <td>0.010</td>
    </tr>
    <tr>
      <th>6</th>
      <td>learning_rate</td>
      <td>0.200</td>
    </tr>
    <tr>
      <th>5</th>
      <td>max_depth</td>
      <td>8.000</td>
    </tr>
    <tr>
      <th>4</th>
      <td>min_child_weight</td>
      <td>10.000</td>
    </tr>
    <tr>
      <th>3</th>
      <td>n_estimators</td>
      <td>300.000</td>
    </tr>
    <tr>
      <th>2</th>
      <td>reg_alpha</td>
      <td>0.001</td>
    </tr>
    <tr>
      <th>1</th>
      <td>reg_lambda</td>
      <td>1.000</td>
    </tr>
    <tr>
      <th>0</th>
      <td>subsample</td>
      <td>0.600</td>
    </tr>
  </tbody>
</table>
</div>



    'XGBoost grouped CV folds:'



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>R2</th>
      <th>MAE</th>
      <th>RMSE</th>
      <th>Fold</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0.7173</td>
      <td>0.1642</td>
      <td>0.2206</td>
      <td>1</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0.3917</td>
      <td>0.1973</td>
      <td>0.2663</td>
      <td>2</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0.5453</td>
      <td>0.1512</td>
      <td>0.2150</td>
      <td>3</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0.5988</td>
      <td>0.1804</td>
      <td>0.2347</td>
      <td>4</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0.4567</td>
      <td>0.2079</td>
      <td>0.2806</td>
      <td>5</td>
    </tr>
  </tbody>
</table>
</div>



    'XGBoost summary:'



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Model</th>
      <th>CV_R2_mean</th>
      <th>CV_R2_sd</th>
      <th>CV_MAE_mean</th>
      <th>CV_MAE_sd</th>
      <th>CV_RMSE_mean</th>
      <th>CV_RMSE_sd</th>
      <th>Independent_test_R2</th>
      <th>Independent_test_MAE</th>
      <th>Independent_test_RMSE</th>
      <th>n_train</th>
      <th>n_test</th>
      <th>n_features</th>
      <th>n_groups_train</th>
      <th>n_groups_test</th>
      <th>CV_strategy</th>
      <th>Test_strategy</th>
      <th>Tuning_strategy</th>
      <th>Replicate_handling</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>XGBoost tuned</td>
      <td>0.5419</td>
      <td>0.1263</td>
      <td>0.1802</td>
      <td>0.0232</td>
      <td>0.2435</td>
      <td>0.0288</td>
      <td>0.5771</td>
      <td>0.1545</td>
      <td>0.2453</td>
      <td>987</td>
      <td>249</td>
      <td>8</td>
      <td>329</td>
      <td>83</td>
      <td>Grouped 5-fold CV on training set only</td>
      <td>Grouped 80/20 independent held-out test set</td>
      <td>RandomizedSearchCV with grouped 5-fold CV on t...</td>
      <td>Technical replicates from the same condition k...</td>
    </tr>
  </tbody>
</table>
</div>



    'XGBoost feature importance:'



    assay_FRAP    0.3618
    D_conc        0.1167
    assay_DPPH    0.1011
    A_conc        0.0973
    B_conc        0.0936
    E_conc        0.0909
    assay_ABTS    0.0773
    C_conc        0.0612
    Name: XGB_feature_importance, dtype: float32



    
![png](output_24_8.png)
    



    
![png](output_24_9.png)
    


__Interpretation:__  
The **tuned XGBoost regression model** was trained and evaluated using the same grouped validation framework as Linear Regression and Random Forest. Under this stricter design, XGBoost provides the best performance so far, outperforming both Linear Regression and Random Forest on the independent grouped test set.

---

##### 🔍 **1. Model Performance Summary**

| Metric | XGBoost Tuned | Interpretation |
| ---------------- | ---------------- | ---------------------------------------------------------------------- |
| **CV R² Mean ± SD** | **0.542 ± 0.126** | Moderate-to-good grouped cross-validation performance across held-out experimental conditions. |
| **CV MAE Mean ± SD** | **0.180 ± 0.023** | Lower average error than Random Forest during grouped CV. |
| **CV RMSE Mean ± SD** | **0.243 ± 0.029** | Lower cross-validated RMSE than Random Forest, indicating improved predictive accuracy. |
| **Independent Test R²** | **0.577** | The model explains approximately 58% of the variance in the independent grouped test set. |
| **Independent Test MAE** | **0.154** | Average prediction error is lower than both Linear Regression and Random Forest. |
| **Independent Test RMSE** | **0.245** | Remaining larger errors are still present, but reduced compared with the other models. |

📌 **Interpretation:**

* XGBoost is the best-performing model so far under the grouped independent-test framework.
* Performance is improved compared with Random Forest, especially for MAE and RMSE.
* The performance is still lower than the previous row-wise split results, which confirms that the grouped split is a more rigorous and realistic validation test.
* This supports using XGBoost as the operational predictive model, while keeping the interpretation cautious.

---

##### ⚙️ **2. Selected hyperparameters**

```text
colsample_bytree   0.80
gamma              0.01
learning_rate      0.20
max_depth          8
min_child_weight   10
n_estimators       300
reg_alpha          0.001
reg_lambda         1.0
subsample          0.60
````

📌 **Notes:**

* Hyperparameters were selected using RandomizedSearchCV with grouped 5-fold cross-validation on the training set only.
* The model uses moderately deep trees (`max_depth = 8`) and 300 boosting rounds.
* `subsample = 0.60` and `colsample_bytree = 0.80` introduce regularisation by using only part of the data and features during tree building.
* `min_child_weight = 10`, `reg_alpha = 0.001`, and `reg_lambda = 1.0` further constrain model complexity.
* These settings provide a defensible tuned model specification for the manuscript and response to Reviewer 2.

---

##### 📊 **3. Plot Interpretation**

###### 🔷 **Predicted vs Observed**

* The observed vs predicted plot shows better alignment with the identity line than both Linear Regression and Random Forest.
* Predictions capture the overall increasing trend in GAE values.
* However, several high observed GAE values remain underpredicted.
* Some mid-range values are overpredicted or underpredicted, indicating that not all assay- and mixture-specific responses are fully captured.
* The model performs well overall, but prediction accuracy remains condition-dependent.

###### 🔷 **Residual Plot**

* Residuals are more centred around zero than for the previous models.
* The spread is reduced compared with Linear Regression and Random Forest.
* Some large positive residuals remain, indicating underprediction for selected high-GAE observations.
* Some negative residuals remain at higher predicted GAE values, indicating overprediction for some conditions.
* The residual structure is improved but not completely random, supporting a cautious interpretation of prediction-derived interaction classes.

---

##### 📈 **4. Feature Importance (XGBoost)**

| Rank | Feature      | Importance |
| ---- | ------------ | ---------- |
| 1    | `assay_FRAP` | 0.3618     |
| 2    | `D_conc`     | 0.1167     |
| 3    | `assay_DPPH` | 0.1011     |
| 4    | `A_conc`     | 0.0973     |
| 5    | `B_conc`     | 0.0936     |
| 6    | `E_conc`     | 0.0909     |
| 7    | `assay_ABTS` | 0.0773     |
| 8    | `C_conc`     | 0.0612     |

📌 **Notes:**

* `assay_FRAP` is the strongest feature, confirming that assay identity is a major driver of measured GAE values.
* Compound concentration features all contribute to the model, with `D_conc`, `A_conc`, `B_conc`, and `E_conc` showing broadly comparable influence.
* `assay_DPPH` and `assay_ABTS` also contribute, although less strongly than `assay_FRAP`.
* These results support the manuscript’s interpretation that antioxidant response is both assay-dependent and compound-composition-dependent.

---

##### 🧪 **5. Synergy/Antagonism Labeling**

* Synergy/antagonism classification is not performed in this model-comparison section.
* At this stage, XGBoost is being evaluated only as a supervised regression model for predicting GAE.
* Interaction classes will be assigned later using the final selected model and will be described as operational classes relative to the model-derived additive baseline.

📌 This distinction is important for the revision because it prevents the model-comparison section from overstating synergy or antagonism before the final modelling framework is defined.

---

##### ✅ **Conclusion**

The tuned XGBoost model outperforms both Linear Regression and Random Forest under the revised grouped validation framework. It provides the best independent test-set performance and the lowest prediction errors among the models tested so far. However, the grouped validation results also show that prediction of fully held-out experimental conditions remains more challenging than suggested by the original row-wise split. Therefore, XGBoost is supported as the preferred operational model, but its outputs should be interpreted as predictive and analytical rather than mechanistic proof of phenolic interactions.

### 5.4/ Comparing all models  
_Steps:_  
- Reuse the Linear Regression, Random Forest and XGBoost outputs generated in Sections 5.1–5.3
- Compare all models using the same grouped training set, grouped 5-fold cross-validation, and independent grouped test set
- Summarise cross-validation performance using R², MAE and RMSE mean ± SD
- Summarise independent test-set performance using R², MAE and RMSE
- Report the number of training observations, test observations, input features and experimental-condition groups
- Compile selected hyperparameters for all models
- Plot independent test-set observed vs predicted values across models
- Plot independent test-set residuals across models
- Plot independent test-set R², MAE and RMSE summaries

_Note:_ This comparison replaces the previous full-dataset refitting approach. Models are now compared only using training-set cross-validation and independent held-out test-set performance, which addresses Reviewer 2’s request for a more rigorous model-quality assessment.


```python
# ============================================================
# 5.4 / Comparing all models
# Reviewer-proof version:
# - compares LR, RF and XGB using the same grouped CV and independent test set
# - uses outputs already generated in Sections 5.1, 5.2 and 5.3
# - does not perform synergy/antagonism classification
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display

# ------------------------------------------------------------
# Step 0: Check required objects exist
# ------------------------------------------------------------
required_objects = [
    "lr_summary", "rf_summary", "xgb_summary",
    "lr_cv_folds", "rf_cv_folds", "xgb_cv_folds",
    "y_test",
    "y_test_pred_lr", "y_test_pred_rf", "y_test_pred_xgb",
    "residuals_lr", "residuals_rf", "residuals_xgb"
]

missing_objects = [obj for obj in required_objects if obj not in globals()]

if missing_objects:
    raise RuntimeError(
        "Please run Sections 5.1, 5.2 and 5.3 first. Missing objects: "
        + ", ".join(missing_objects)
    )

# ------------------------------------------------------------
# Step 1: Combine model summaries
# ------------------------------------------------------------
model_comparison = pd.concat(
    [lr_summary, rf_summary, xgb_summary],
    ignore_index=True
)

# Keep manuscript-relevant columns
model_comparison_table = model_comparison[[
    "Model",
    "CV_R2_mean", "CV_R2_sd",
    "CV_MAE_mean", "CV_MAE_sd",
    "CV_RMSE_mean", "CV_RMSE_sd",
    "Independent_test_R2",
    "Independent_test_MAE",
    "Independent_test_RMSE",
    "n_train", "n_test", "n_features",
    "n_groups_train", "n_groups_test"
]].copy()

# Round numeric values for display
model_comparison_display = model_comparison_table.copy()
numeric_cols = model_comparison_display.select_dtypes(include=[np.number]).columns
model_comparison_display[numeric_cols] = model_comparison_display[numeric_cols].round(4)

display("Model comparison summary:", model_comparison_display)

# Save comparison table
model_comparison_table.to_csv("standards_ML_model-comparison_grouped-CV_independent-test.csv", index=False)

# ------------------------------------------------------------
# Step 2: Combine selected hyperparameters
# ------------------------------------------------------------
# Linear Regression has no tuned hyperparameters, but include it for completeness.
lr_hyperparameters = pd.DataFrame({
    "Model": ["Linear Regression"],
    "Hyperparameter": ["fit_intercept"],
    "Selected_value": [str(lr_model.fit_intercept)]
})

rf_hyperparameters_for_table = rf_hyperparameters.copy()
rf_hyperparameters_for_table.insert(0, "Model", "Random Forest")

xgb_hyperparameters_for_table = xgb_hyperparameters.copy()
xgb_hyperparameters_for_table.insert(0, "Model", "XGBoost tuned")

all_hyperparameters = pd.concat(
    [lr_hyperparameters, rf_hyperparameters_for_table, xgb_hyperparameters_for_table],
    ignore_index=True
)

display("Selected model hyperparameters:", all_hyperparameters)

all_hyperparameters.to_csv("standards_ML_selected_hyperparameters_all-models.csv", index=False)

# ------------------------------------------------------------
# Step 3: Prepare independent test-set prediction table
# ------------------------------------------------------------
comparison_predictions = pd.DataFrame({
    "Observed_GAE": y_test.values,
    "Predicted_LR": y_test_pred_lr,
    "Residual_LR": residuals_lr.values if hasattr(residuals_lr, "values") else residuals_lr,
    "Predicted_RF": y_test_pred_rf,
    "Residual_RF": residuals_rf.values if hasattr(residuals_rf, "values") else residuals_rf,
    "Predicted_XGB": y_test_pred_xgb,
    "Residual_XGB": residuals_xgb.values if hasattr(residuals_xgb, "values") else residuals_xgb
})

comparison_predictions.to_csv("standards_ML_independent-test_predictions_all-models.csv", index=False)

# ------------------------------------------------------------
# Step 4: Plot observed vs predicted for all models
# ------------------------------------------------------------
models_for_plot = [
    ("Linear Regression", y_test_pred_lr),
    ("Random Forest", y_test_pred_rf),
    ("XGBoost tuned", y_test_pred_xgb)
]

fig, axs = plt.subplots(1, 3, figsize=(13, 5), sharex=True, sharey=True)

for ax, (model_name, y_pred_model) in zip(axs, models_for_plot):
    ax.scatter(y_test, y_pred_model, alpha=0.6, edgecolor="k")
    ax.plot(
        [y_test.min(), y_test.max()],
        [y_test.min(), y_test.max()],
        color="orange", linestyle="--", lw=2,
        label="Perfect prediction (y = x)"
    )
    ax.set_title(model_name, fontsize=10)
    ax.set_xlabel("Observed GAE")
    ax.set_ylabel("Predicted GAE")
    ax.grid(True)
    ax.legend(fontsize=8)

plt.suptitle(
    "Independent Test Set: Observed vs Predicted GAE Across Models",
    fontweight="bold", color="#3F007E", fontsize=13
)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("standards_ML_model-comparison_independent-test_obs-vs-pred.png", dpi=600, bbox_inches="tight")
plt.show()

# ------------------------------------------------------------
# Step 5: Plot residuals for all models
# ------------------------------------------------------------
residuals_for_plot = [
    ("Linear Regression", y_test_pred_lr, residuals_lr),
    ("Random Forest", y_test_pred_rf, residuals_rf),
    ("XGBoost tuned", y_test_pred_xgb, residuals_xgb)
]

fig, axs = plt.subplots(1, 3, figsize=(13, 4), sharey=True)

for ax, (model_name, y_pred_model, residual_model) in zip(axs, residuals_for_plot):
    ax.scatter(y_pred_model, residual_model, alpha=0.6, edgecolor="k")
    ax.axhline(0, color="orange", linestyle="--", label="No residual (y = 0)")
    ax.set_title(model_name, fontsize=10)
    ax.set_xlabel("Predicted GAE")
    ax.set_ylabel("Residuals")
    ax.grid(True)
    ax.legend(fontsize=8)

plt.suptitle(
    "Independent Test Set: Residual Comparison Across Models",
    fontweight="bold", color="#3F007E", fontsize=13
)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("standards_ML_model-comparison_independent-test_residuals.png", dpi=600, bbox_inches="tight")
plt.show()

# ------------------------------------------------------------
# Step 6: Plot independent test-set metrics as bar charts
# ------------------------------------------------------------
metric_plot_df = model_comparison_table[[
    "Model",
    "Independent_test_R2",
    "Independent_test_MAE",
    "Independent_test_RMSE"
]].copy()

# R2 plot
plt.figure(figsize=(5, 4))
plt.bar(metric_plot_df["Model"], metric_plot_df["Independent_test_R2"])
plt.ylabel("Independent test R²")
plt.xlabel("Model")
plt.title("Independent Test R² by Model", fontweight="bold", color="#3F007E", fontsize=11)
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig("standards_ML_model-comparison_independent-test_R2_barplot.png", dpi=600, bbox_inches="tight")
plt.show()

# Error metrics plot
error_metric_long = metric_plot_df.melt(
    id_vars="Model",
    value_vars=["Independent_test_MAE", "Independent_test_RMSE"],
    var_name="Metric",
    value_name="Value"
)

fig, ax = plt.subplots(figsize=(6, 4))

models = metric_plot_df["Model"].tolist()
x = np.arange(len(models))
width = 0.35

mae_vals = metric_plot_df["Independent_test_MAE"].values
rmse_vals = metric_plot_df["Independent_test_RMSE"].values

ax.bar(x - width/2, mae_vals, width, label="MAE")
ax.bar(x + width/2, rmse_vals, width, label="RMSE")

ax.set_ylabel("Error")
ax.set_xlabel("Model")
ax.set_title("Independent Test Error Metrics by Model", fontweight="bold", color="#3F007E", fontsize=11)
ax.set_xticks(x)
ax.set_xticklabels(models, rotation=30, ha="right")
ax.legend()
ax.grid(axis="y", alpha=0.4)

plt.tight_layout()
plt.savefig("standards_ML_model-comparison_independent-test_error_barplot.png", dpi=600, bbox_inches="tight")
plt.show()

```


    'Model comparison summary:'



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Model</th>
      <th>CV_R2_mean</th>
      <th>CV_R2_sd</th>
      <th>CV_MAE_mean</th>
      <th>CV_MAE_sd</th>
      <th>CV_RMSE_mean</th>
      <th>CV_RMSE_sd</th>
      <th>Independent_test_R2</th>
      <th>Independent_test_MAE</th>
      <th>Independent_test_RMSE</th>
      <th>n_train</th>
      <th>n_test</th>
      <th>n_features</th>
      <th>n_groups_train</th>
      <th>n_groups_test</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Linear Regression</td>
      <td>0.1251</td>
      <td>0.1436</td>
      <td>0.2763</td>
      <td>0.0309</td>
      <td>0.3409</td>
      <td>0.0447</td>
      <td>0.0827</td>
      <td>0.2946</td>
      <td>0.3612</td>
      <td>987</td>
      <td>249</td>
      <td>8</td>
      <td>329</td>
      <td>83</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Random Forest</td>
      <td>0.3561</td>
      <td>0.0980</td>
      <td>0.2260</td>
      <td>0.0155</td>
      <td>0.2913</td>
      <td>0.0246</td>
      <td>0.5142</td>
      <td>0.1914</td>
      <td>0.2629</td>
      <td>987</td>
      <td>249</td>
      <td>8</td>
      <td>329</td>
      <td>83</td>
    </tr>
    <tr>
      <th>2</th>
      <td>XGBoost tuned</td>
      <td>0.5419</td>
      <td>0.1263</td>
      <td>0.1802</td>
      <td>0.0232</td>
      <td>0.2435</td>
      <td>0.0288</td>
      <td>0.5771</td>
      <td>0.1545</td>
      <td>0.2453</td>
      <td>987</td>
      <td>249</td>
      <td>8</td>
      <td>329</td>
      <td>83</td>
    </tr>
  </tbody>
</table>
</div>



    'Selected model hyperparameters:'



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Model</th>
      <th>Hyperparameter</th>
      <th>Selected_value</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Linear Regression</td>
      <td>fit_intercept</td>
      <td>True</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Random Forest</td>
      <td>bootstrap</td>
      <td>True</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Random Forest</td>
      <td>max_depth</td>
      <td>10</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Random Forest</td>
      <td>max_features</td>
      <td>sqrt</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Random Forest</td>
      <td>min_samples_leaf</td>
      <td>3</td>
    </tr>
    <tr>
      <th>5</th>
      <td>Random Forest</td>
      <td>min_samples_split</td>
      <td>4</td>
    </tr>
    <tr>
      <th>6</th>
      <td>Random Forest</td>
      <td>n_estimators</td>
      <td>800</td>
    </tr>
    <tr>
      <th>7</th>
      <td>XGBoost tuned</td>
      <td>colsample_bytree</td>
      <td>0.8</td>
    </tr>
    <tr>
      <th>8</th>
      <td>XGBoost tuned</td>
      <td>gamma</td>
      <td>0.01</td>
    </tr>
    <tr>
      <th>9</th>
      <td>XGBoost tuned</td>
      <td>learning_rate</td>
      <td>0.2</td>
    </tr>
    <tr>
      <th>10</th>
      <td>XGBoost tuned</td>
      <td>max_depth</td>
      <td>8.0</td>
    </tr>
    <tr>
      <th>11</th>
      <td>XGBoost tuned</td>
      <td>min_child_weight</td>
      <td>10.0</td>
    </tr>
    <tr>
      <th>12</th>
      <td>XGBoost tuned</td>
      <td>n_estimators</td>
      <td>300.0</td>
    </tr>
    <tr>
      <th>13</th>
      <td>XGBoost tuned</td>
      <td>reg_alpha</td>
      <td>0.001</td>
    </tr>
    <tr>
      <th>14</th>
      <td>XGBoost tuned</td>
      <td>reg_lambda</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>15</th>
      <td>XGBoost tuned</td>
      <td>subsample</td>
      <td>0.6</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](output_27_4.png)
    



    
![png](output_27_5.png)
    



    
![png](output_27_6.png)
    



    
![png](output_27_7.png)
    


__Interpretation:__  
The three regression models were compared using the same revised validation framework: grouped 5-fold cross-validation on the training set and final evaluation on an independent grouped test set. This comparison directly addresses Reviewer 2’s request for a more rigorous model-quality assessment.

---

##### 📊 1. Model comparison design

- All models were evaluated using the same full model-input dataset and the same grouped train/test split.
- The training set contained 987 replicate-level observations from 329 experimental conditions.
- The independent test set contained 249 replicate-level observations from 83 held-out experimental conditions.
- All models used the same 8 input features:
  - 5 compound-specific concentration features: `A_conc`, `B_conc`, `C_conc`, `D_conc`, `E_conc`
  - 3 assay-indicator features: `assay_ABTS`, `assay_DPPH`, `assay_FRAP`, with TPC as the reference assay
- Technical replicates from the same experimental condition were kept together in the same split and fold.

✅ This provides a stricter and more defensible validation framework than the previous row-wise split.

---

##### 🧪 2. Cross-validation performance

| Model | CV R² mean ± SD | CV MAE mean ± SD | CV RMSE mean ± SD |
|---|---:|---:|---:|
| Linear Regression | 0.125 ± 0.144 | 0.276 ± 0.031 | 0.341 ± 0.045 |
| Random Forest | 0.356 ± 0.098 | 0.226 ± 0.016 | 0.291 ± 0.025 |
| XGBoost tuned | 0.542 ± 0.126 | 0.180 ± 0.023 | 0.243 ± 0.029 |

- Linear Regression showed weak cross-validated performance, confirming that a simple additive linear model does not adequately capture the dataset structure.
- Random Forest improved performance, indicating that non-linear ensemble models better capture assay- and mixture-dependent variation.
- Tuned XGBoost achieved the highest CV R² and the lowest CV MAE/RMSE.

✅ Cross-validation supports XGBoost as the strongest model among the three under grouped validation.

---

##### 📈 3. Independent test-set performance

| Model | Test R² | Test MAE | Test RMSE |
|---|---:|---:|---:|
| Linear Regression | 0.083 | 0.295 | 0.361 |
| Random Forest | 0.514 | 0.191 | 0.263 |
| XGBoost tuned | 0.577 | 0.154 | 0.245 |

- Linear Regression explained only ~8% of the variance in the independent test set.
- Random Forest explained ~51% of the variance and substantially reduced MAE and RMSE.
- Tuned XGBoost performed best, explaining ~58% of the variance and producing the lowest prediction errors.

✅ XGBoost is the preferred operational model based on independent test-set performance.

---

##### 📊 4. Observed vs predicted plots

- Linear Regression predictions are compressed into a narrow range and fail to follow the full observed GAE range.
- Random Forest captures the general increasing trend more effectively, but several high-GAE observations remain underpredicted.
- XGBoost shows the closest overall alignment with the identity line, particularly across low-to-mid GAE values.
- Nevertheless, some high observed values are still underpredicted, indicating that prediction of fully held-out experimental conditions remains challenging.

✅ The plots visually confirm the metric-based ranking: Linear Regression < Random Forest < XGBoost.

---

##### 📉 5. Residual comparison

- Linear Regression residuals show strong structure and large systematic errors.
- Random Forest residuals are more centred around zero but still show structured clusters.
- XGBoost residuals are generally tighter and more balanced, although some large residuals remain.
- The residuals are improved but not completely random, which supports cautious interpretation of downstream prediction-derived interaction classes.

✅ XGBoost reduces prediction error most effectively, but model outputs should still be interpreted as predictive rather than mechanistic.

---

##### ⚙️ 6. Hyperparameter reporting

- Linear Regression was used as a baseline model with `fit_intercept = True`.
- Random Forest and XGBoost hyperparameters were tuned using RandomizedSearchCV with grouped 5-fold cross-validation on the training set only.
- The selected hyperparameters were exported to:

```text
standards_ML_selected_hyperparameters_all-models.csv
````

✅ This output will support the revised manuscript and response to Reviewer 2’s request for model hyperparameters.

---

##### 🧠 Final interpretation

| Aspect                 | Best model    | Interpretation                                   |
| ---------------------- | ------------- | ------------------------------------------------ |
| Cross-validated R²     | XGBoost tuned | Highest grouped CV performance                   |
| Independent test R²    | XGBoost tuned | Best generalisation to held-out conditions       |
| Independent test MAE   | XGBoost tuned | Lowest average absolute prediction error         |
| Independent test RMSE  | XGBoost tuned | Lowest penalised prediction error                |
| Residual behaviour     | XGBoost tuned | Improved but not perfect                         |
| Practical model choice | XGBoost tuned | Best operational model for subsequent prediction |

**Conclusion:**
Under the revised grouped validation framework, tuned XGBoost outperformed both Linear Regression and Random Forest. This supports its selection as the final predictive model for subsequent mixture-response and interaction-class analyses. However, the independent test-set results are more moderate than the earlier row-wise validation results, confirming that grouped validation is a stricter and more realistic assessment of model quality. The manuscript should therefore describe XGBoost as the best-performing predictive model, while avoiding claims that the model mechanistically proves phenolic synergy or antagonism.


## 6/ Tuned XGBoost model to classify residual deviations  
The tuned XGBoost model produced the best predictive performance under grouped independent validation. After model selection, the final tuned XGBoost model was refitted on the full dataset to generate fitted GAE values for all observations. Residuals between observed and predicted GAE values were then used to assign operational interaction classes.


### 6.1/ Predict interaction classes on the full dataset  
_Steps:_  
- Refit the selected tuned XGBoost model on the full standard-mixture dataset
- Use the same compound-specific concentration and assay-indicator features defined in Sections 5.1–5.4
- Predict GAE values for all CB1–CB5 observations
- Calculate residuals between observed and predicted GAE values
- Calculate relative deviation scores as residual / predicted GAE
- Classify observations as Additive, Synergistic or Antagonistic using a ±10% threshold
- Treat CB1 observations as Additive because they are single-compound standards
- Summarise interaction classes overall, by combination type and by assay
- Export the full interaction-labelled dataset and summary tables

_Note:_ These interaction labels are operational residual-based classifications relative to the final XGBoost prediction. They should be interpreted as model-defined deviations, not as direct mechanistic proof of chemical synergy or antagonism.


```python
# ============================================================
# 6.1 / Predict interaction classes on the full dataset using
# the final tuned XGBoost model
#
# Revised strategy:
# - keep the rigorous grouped validation from Sections 5.1–5.4
# - refit the selected XGBoost model on the full dataset for final prediction
# - calculate residuals and relative deviations from model-predicted GAE
# - classify observations using the ±10% operational threshold
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from IPython.display import display

# ------------------------------------------------------------
# Step 0: Check that the tuned XGBoost model from Section 5.3 exists
# ------------------------------------------------------------
required_objects = [
    "xgb_best_model",
    "feature_cols",
    "valid_compounds"
]

missing_objects = [obj for obj in required_objects if obj not in globals()]

if missing_objects:
    raise RuntimeError(
        "Please run Sections 5.1–5.3 first. Missing objects: "
        + ", ".join(missing_objects)
    )

# ------------------------------------------------------------
# Step 1: Load and clean full dataset
# ------------------------------------------------------------
standards_df = pd.read_csv("standard-assay-results.csv")

standards_clean = standards_df.iloc[:, :10].copy()
standards_clean.columns = [
    "sample_type", "comb_type", "std_mix", "assay", "factor_correction",
    "std_code", "exp_conc", "rep", "GAE_raw", "GAE_corrected"
]

standards_clean["exp_conc"] = pd.to_numeric(standards_clean["exp_conc"], errors="coerce")
standards_clean["GAE_raw"] = pd.to_numeric(standards_clean["GAE_raw"], errors="coerce")
standards_clean["rep"] = pd.to_numeric(standards_clean["rep"], errors="coerce")

standards_clean = standards_clean.dropna(
    subset=["comb_type", "std_code", "assay", "exp_conc", "rep", "GAE_raw"]
).copy()

# ------------------------------------------------------------
# Step 2: Feature engineering
# ------------------------------------------------------------
full_df = standards_clean.copy()

for compound in valid_compounds:
    full_df[compound] = full_df["std_code"].apply(lambda x: int(compound in str(x)))

full_df["num_compounds"] = full_df[valid_compounds].sum(axis=1)

for compound in valid_compounds:
    full_df[f"{compound}_conc"] = (
        full_df[compound] *
        full_df["exp_conc"] /
        full_df["num_compounds"]
    )

# Preserve original assay label before one-hot encoding
full_df["assay_original"] = full_df["assay"]

# One-hot encode assay, using TPC as the reference assay
full_df = pd.get_dummies(full_df, columns=["assay"], prefix="assay")

if "assay_TPC" in full_df.columns:
    full_df = full_df.drop(columns=["assay_TPC"])

# Ensure all expected model feature columns exist
for col in feature_cols:
    if col not in full_df.columns:
        full_df[col] = 0

X_full = full_df[feature_cols].copy()
y_full = full_df["GAE_raw"].copy()

# ------------------------------------------------------------
# Step 3: Refit final tuned XGBoost model on the full dataset
# ------------------------------------------------------------
# Use the selected hyperparameters from the grouped-validation XGBoost model
xgb_selected_params = xgb_best_model.get_params()

xgb_final_model = XGBRegressor(
    objective="reg:squarederror",
    n_estimators=xgb_selected_params.get("n_estimators", 300),
    max_depth=xgb_selected_params.get("max_depth", 8),
    learning_rate=xgb_selected_params.get("learning_rate", 0.2),
    subsample=xgb_selected_params.get("subsample", 0.6),
    colsample_bytree=xgb_selected_params.get("colsample_bytree", 0.8),
    min_child_weight=xgb_selected_params.get("min_child_weight", 10),
    gamma=xgb_selected_params.get("gamma", 0.01),
    reg_alpha=xgb_selected_params.get("reg_alpha", 0.001),
    reg_lambda=xgb_selected_params.get("reg_lambda", 1.0),
    random_state=42,
    n_jobs=-1
)

xgb_final_model.fit(X_full, y_full)

# ------------------------------------------------------------
# Step 4: Predict GAE and calculate residual-based deviation scores
# ------------------------------------------------------------
full_df["GAE_predicted_XGB"] = xgb_final_model.predict(X_full)

# Avoid division by zero or tiny negative prediction artefacts
full_df["GAE_predicted_XGB"] = full_df["GAE_predicted_XGB"].clip(lower=1e-9)

full_df["residual_XGB"] = full_df["GAE_raw"] - full_df["GAE_predicted_XGB"]

full_df["synergy_score"] = (
    full_df["residual_XGB"] / full_df["GAE_predicted_XGB"]
)

# ------------------------------------------------------------
# Step 5: Assign operational interaction labels
# ------------------------------------------------------------
threshold = 0.10

full_df["synergy_label_XGB"] = np.select(
    [
        full_df["synergy_score"] > threshold,
        full_df["synergy_score"] < -threshold
    ],
    [
        "Synergistic",
        "Antagonistic"
    ],
    default="Additive"
)

# CB1 observations are single-compound standards and are treated as additive
full_df.loc[full_df["comb_type"] == "CB1", "synergy_label_XGB"] = "Additive"

# Restore original assay column for downstream plotting
full_df["assay"] = full_df["assay_original"]

# ------------------------------------------------------------
# Step 6: Summarise final model fit and interaction classes
# ------------------------------------------------------------
xgb_full_fit_metrics = pd.DataFrame([{
    "Model": "Final tuned XGBoost refitted on full dataset",
    "n_rows": len(full_df),
    "n_features": len(feature_cols),
    "R2_full_dataset_fit": r2_score(y_full, full_df["GAE_predicted_XGB"]),
    "MAE_full_dataset_fit": mean_absolute_error(y_full, full_df["GAE_predicted_XGB"]),
    "RMSE_full_dataset_fit": np.sqrt(mean_squared_error(y_full, full_df["GAE_predicted_XGB"]))
}])

interaction_distribution = (
    full_df["synergy_label_XGB"]
    .value_counts()
    .rename_axis("Interaction_label")
    .reset_index(name="Count")
)

interaction_distribution["Percentage"] = (
    interaction_distribution["Count"] / interaction_distribution["Count"].sum() * 100
)

interaction_by_comb_type = (
    full_df.groupby(["comb_type", "synergy_label_XGB"])
    .size()
    .unstack(fill_value=0)
)

interaction_by_comb_type_percent = (
    interaction_by_comb_type.div(interaction_by_comb_type.sum(axis=1), axis=0) * 100
)

interaction_by_assay = (
    full_df.groupby(["assay", "synergy_label_XGB"])
    .size()
    .unstack(fill_value=0)
)

interaction_by_assay_percent = (
    interaction_by_assay.div(interaction_by_assay.sum(axis=1), axis=0) * 100
)

display("Final XGBoost full-dataset fit metrics:", xgb_full_fit_metrics.round(4))
display("Overall interaction-label distribution:", interaction_distribution.round(2))
display("Interaction-label counts by combination type:", interaction_by_comb_type)
display("Interaction-label percentages by combination type:", interaction_by_comb_type_percent.round(2))
display("Interaction-label counts by assay:", interaction_by_assay)
display("Interaction-label percentages by assay:", interaction_by_assay_percent.round(2))

# ------------------------------------------------------------
# Step 7: Save outputs
# ------------------------------------------------------------
full_df.to_csv(
    "standards_XGB_final-model_interaction-labels_full-dataset.csv",
    index=False
)

xgb_full_fit_metrics.to_csv(
    "standards_XGB_final-model_full-dataset-fit-metrics.csv",
    index=False
)

interaction_distribution.to_csv(
    "standards_XGB_final-model_interaction-label_distribution.csv",
    index=False
)

interaction_by_comb_type.to_csv(
    "standards_XGB_final-model_interaction-label_counts_by-comb-type.csv"
)

interaction_by_comb_type_percent.to_csv(
    "standards_XGB_final-model_interaction-label_percent_by-comb-type.csv"
)

interaction_by_assay.to_csv(
    "standards_XGB_final-model_interaction-label_counts_by-assay.csv"
)

interaction_by_assay_percent.to_csv(
    "standards_XGB_final-model_interaction-label_percent_by-assay.csv"
)

# Keep short alias for the next visualisation section
df = full_df.copy()

# ------------------------------------------------------------
# Step 8: Diagnostic plots
# ------------------------------------------------------------
plt.figure(figsize=(6, 6))
sns.scatterplot(
    data=full_df,
    x="GAE_predicted_XGB",
    y="GAE_raw",
    hue="comb_type",
    alpha=0.7,
    edgecolor="k"
)

min_val = min(full_df["GAE_predicted_XGB"].min(), full_df["GAE_raw"].min())
max_val = max(full_df["GAE_predicted_XGB"].max(), full_df["GAE_raw"].max())

plt.plot(
    [min_val, max_val],
    [min_val, max_val],
    color="orange",
    linestyle="--",
    label="Perfect prediction (y = x)"
)

plt.xlabel("Predicted GAE")
plt.ylabel("Observed GAE")
plt.title(
    "Observed vs Predicted GAE\nFinal Tuned XGBoost Model",
    fontweight="bold", color="#3F007E", fontsize=11
)
plt.legend()
plt.tight_layout()
plt.savefig(
    "standards_XGB_final-model_obs-vs-predicted-full-dataset.png",
    dpi=600,
    bbox_inches="tight"
)
plt.show()

plt.figure(figsize=(6, 4))
sns.histplot(full_df["synergy_score"], bins=60, kde=True)
plt.axvline(-threshold, color="orange", linestyle="--", label="-10% threshold")
plt.axvline(0, color="black", linestyle="--", label="Model prediction")
plt.axvline(threshold, color="orange", linestyle="--", label="+10% threshold")
plt.xlabel("Relative deviation from model-predicted GAE")
plt.ylabel("Frequency")
plt.title(
    "Distribution of Relative Deviations from XGBoost Predictions",
    fontweight="bold", color="#3F007E", fontsize=11
)
plt.legend()
plt.tight_layout()
plt.savefig(
    "standards_XGB_final-model_synergy-score_distribution.png",
    dpi=600,
    bbox_inches="tight"
)
plt.show()

```


    'Final XGBoost full-dataset fit metrics:'



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Model</th>
      <th>n_rows</th>
      <th>n_features</th>
      <th>R2_full_dataset_fit</th>
      <th>MAE_full_dataset_fit</th>
      <th>RMSE_full_dataset_fit</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Final tuned XGBoost refitted on full dataset</td>
      <td>1236</td>
      <td>8</td>
      <td>0.9688</td>
      <td>0.0433</td>
      <td>0.0655</td>
    </tr>
  </tbody>
</table>
</div>



    'Overall interaction-label distribution:'



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Interaction_label</th>
      <th>Count</th>
      <th>Percentage</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Additive</td>
      <td>769</td>
      <td>62.22</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Antagonistic</td>
      <td>257</td>
      <td>20.79</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Synergistic</td>
      <td>210</td>
      <td>16.99</td>
    </tr>
  </tbody>
</table>
</div>



    'Interaction-label counts by combination type:'



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>synergy_label_XGB</th>
      <th>Additive</th>
      <th>Antagonistic</th>
      <th>Synergistic</th>
    </tr>
    <tr>
      <th>comb_type</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>CB1</th>
      <td>300</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>CB2</th>
      <td>136</td>
      <td>124</td>
      <td>100</td>
    </tr>
    <tr>
      <th>CB3</th>
      <td>217</td>
      <td>78</td>
      <td>65</td>
    </tr>
    <tr>
      <th>CB4</th>
      <td>105</td>
      <td>43</td>
      <td>32</td>
    </tr>
    <tr>
      <th>CB5</th>
      <td>11</td>
      <td>12</td>
      <td>13</td>
    </tr>
  </tbody>
</table>
</div>



    'Interaction-label percentages by combination type:'



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>synergy_label_XGB</th>
      <th>Additive</th>
      <th>Antagonistic</th>
      <th>Synergistic</th>
    </tr>
    <tr>
      <th>comb_type</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>CB1</th>
      <td>100.00</td>
      <td>0.00</td>
      <td>0.00</td>
    </tr>
    <tr>
      <th>CB2</th>
      <td>37.78</td>
      <td>34.44</td>
      <td>27.78</td>
    </tr>
    <tr>
      <th>CB3</th>
      <td>60.28</td>
      <td>21.67</td>
      <td>18.06</td>
    </tr>
    <tr>
      <th>CB4</th>
      <td>58.33</td>
      <td>23.89</td>
      <td>17.78</td>
    </tr>
    <tr>
      <th>CB5</th>
      <td>30.56</td>
      <td>33.33</td>
      <td>36.11</td>
    </tr>
  </tbody>
</table>
</div>



    'Interaction-label counts by assay:'



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>synergy_label_XGB</th>
      <th>Additive</th>
      <th>Antagonistic</th>
      <th>Synergistic</th>
    </tr>
    <tr>
      <th>assay</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>ABTS</th>
      <td>161</td>
      <td>79</td>
      <td>69</td>
    </tr>
    <tr>
      <th>DPPH</th>
      <td>221</td>
      <td>47</td>
      <td>41</td>
    </tr>
    <tr>
      <th>FRAP</th>
      <td>231</td>
      <td>36</td>
      <td>42</td>
    </tr>
    <tr>
      <th>TPC</th>
      <td>156</td>
      <td>95</td>
      <td>58</td>
    </tr>
  </tbody>
</table>
</div>



    'Interaction-label percentages by assay:'



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>synergy_label_XGB</th>
      <th>Additive</th>
      <th>Antagonistic</th>
      <th>Synergistic</th>
    </tr>
    <tr>
      <th>assay</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>ABTS</th>
      <td>52.10</td>
      <td>25.57</td>
      <td>22.33</td>
    </tr>
    <tr>
      <th>DPPH</th>
      <td>71.52</td>
      <td>15.21</td>
      <td>13.27</td>
    </tr>
    <tr>
      <th>FRAP</th>
      <td>74.76</td>
      <td>11.65</td>
      <td>13.59</td>
    </tr>
    <tr>
      <th>TPC</th>
      <td>50.49</td>
      <td>30.74</td>
      <td>18.77</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](output_31_12.png)
    



    
![png](output_31_13.png)
    


__Interpretation:__ 

##### 🧪 **Interaction Label Distribution**

Using the final tuned XGBoost model refitted on the full dataset (`n = 1236`), the residual-based interaction classification assigned:

* **769 (62.2%)** as **Additive**
* **257 (20.8%)** as **Antagonistic**
* **210 (17.0%)** as **Synergistic**

This distribution is much more balanced and plausible than the additive-baseline attempt, where very small predicted baseline values inflated the relative deviation scores. Here, most observations are classified as Additive, while a smaller subset shows residual deviations beyond the ±10% operational threshold.

---

##### 🧾 **Model Fit Metrics**

```python
{
 'R² full-dataset fit': 0.9688,
 'MAE full-dataset fit': 0.0433,
 'RMSE full-dataset fit': 0.0655
}
````

| Metric           | Interpretation                                                                      |
| ---------------- | ----------------------------------------------------------------------------------- |
| **R² = 0.969**   | The final refitted XGBoost model explains ~97% of the variance in the full dataset. |
| **MAE = 0.043**  | Average prediction error is low relative to the GAE scale.                          |
| **RMSE = 0.066** | Residual spread remains modest, although some outliers are still visible.           |

✅ These metrics show that the final model fits the full dataset well. However, for manuscript reporting, the independent grouped test-set metrics from Section 5.4 remain the correct evidence for model generalisation.

---

##### 📊 **Observed vs Predicted Plot**

* The observed vs predicted plot shows strong alignment with the identity line across most of the GAE range.
* CB1–CB5 observations follow the same broad trend, suggesting that the final model captures the main concentration-, assay- and mixture-dependent structure.
* A small number of observations deviate substantially from the fitted trend; these are the observations most likely to drive residual-based Synergistic or Antagonistic labels.
* The plot is much more stable than the additive-baseline attempt, confirming that the residual-based strategy is more appropriate for the current workflow.

---

##### 📉 **Relative Deviation Distribution**

* Most relative deviations are concentrated around zero, consistent with the predominance of Additive classifications.
* The ±10% thresholds define the operational boundary between Additive and non-additive residual behaviour.
* The long right tail indicates a small number of observations with unusually large positive residuals relative to model-predicted GAE.
* These extreme values should be interpreted cautiously, as they may reflect prediction uncertainty, low predicted values, or assay-specific behaviour rather than direct mechanistic synergy.

✅ The distribution supports using residual-based interaction labels, but the language in the manuscript should remain cautious.

---

##### 🧪 **Interaction Labels by Combination Type**

| Combination type |     Additive | Antagonistic | Synergistic |
| ---------------- | -----------: | -----------: | ----------: |
| **CB1**          | 300 (100.0%) |     0 (0.0%) |    0 (0.0%) |
| **CB2**          |  136 (37.8%) |  124 (34.4%) | 100 (27.8%) |
| **CB3**          |  217 (60.3%) |   78 (21.7%) |  65 (18.1%) |
| **CB4**          |  105 (58.3%) |   43 (23.9%) |  32 (17.8%) |
| **CB5**          |   11 (30.6%) |   12 (33.3%) |  13 (36.1%) |

* CB1 was forced to Additive because these observations represent single-compound standards.
* CB2 showed the largest number of non-additive labels, with both Antagonistic and Synergistic deviations.
* CB3 and CB4 were mostly Additive.
* CB5 had the highest proportion of Synergistic labels, but the total number of CB5 observations is small, so this should be interpreted cautiously.

---

##### 🧪 **Interaction Labels by Assay**

| Assay    |    Additive | Antagonistic | Synergistic |
| -------- | ----------: | -----------: | ----------: |
| **ABTS** | 161 (52.1%) |   79 (25.6%) |  69 (22.3%) |
| **DPPH** | 221 (71.5%) |   47 (15.2%) |  41 (13.3%) |
| **FRAP** | 231 (74.8%) |   36 (11.7%) |  42 (13.6%) |
| **TPC**  | 156 (50.5%) |   95 (30.7%) |  58 (18.8%) |

* DPPH and FRAP were dominated by Additive classifications.
* ABTS and TPC showed higher proportions of non-additive residual deviations.
* TPC had the highest proportion of Antagonistic labels.
* ABTS had the highest proportion of Synergistic labels among the four assays.

---

##### 🧠 **Final Interpretation**

The final residual-based XGBoost classification gives a more credible distribution than the attempted additive-baseline strategy. Most observations are classified as Additive, while a smaller subset shows positive or negative residual deviations exceeding the ±10% threshold. These labels should be described as **operational residual-based interaction classes** derived from the final XGBoost model, not as direct proof of chemical synergy or antagonism.

**Conclusion:**
The final tuned XGBoost model fits the full dataset well and provides a practical basis for classifying residual deviations in CB1–CB5 observations. The resulting interaction labels suggest that most standard-mixture responses are close to model-predicted additive behaviour, while non-additive residual patterns vary by mixture complexity and assay. In the manuscript, this result should be framed cautiously as a model-based classification of deviations from expected responses rather than mechanistic confirmation of synergy or antagonism.


### 6.2/ Visualise residual-based interaction classes  
_Steps:_  
- Use the full interaction-labelled dataset generated in Section 6.1
- Visualise the overall distribution of Additive, Antagonistic and Synergistic labels
- Plot interaction-label counts for each standard mixture
- Plot interaction-label proportions by combination type
- Plot interaction-label proportions by assay and combination type
- Summarise assay-specific interaction-label patterns as a heatmap
- Summarise compound-associated interaction-label patterns for CB2–CB5 mixtures
- Visualise relative deviation scores by combination type
- Export visualisation summary tables for manuscript revision and supplementary material

_Note:_ These plots visualise residual-based interaction classes derived from the final tuned XGBoost model. They should be interpreted as model-defined deviations from expected responses, not as direct mechanistic proof of chemical synergy or antagonism.


```python
# ============================================================
# 6.2 / Visualise residual-based interaction classes
#
# Uses the final interaction-labelled dataset generated in Section 6.1:
# - df / full_df
# - synergy_label_XGB
# - synergy_score
# - GAE_raw
# - GAE_predicted_XGB
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display

# ------------------------------------------------------------
# Step 0: Check that Section 6.1 has been run
# ------------------------------------------------------------
required_objects = ["full_df", "df"]

missing_objects = [obj for obj in required_objects if obj not in globals()]

if missing_objects:
    raise RuntimeError(
        "Please run Section 6.1 first. Missing objects: "
        + ", ".join(missing_objects)
    )

# Work from the final labelled dataframe
df = full_df.copy()

# Ensure assay column exists
if "assay" not in df.columns and "assay_original" in df.columns:
    df["assay"] = df["assay_original"]

# ------------------------------------------------------------
# Step 1: Define plotting order and colours
# ------------------------------------------------------------
label_order = ["Additive", "Antagonistic", "Synergistic"]
label_palette = {
    "Additive": "lightgrey",
    "Antagonistic": "#3F007E",
    "Synergistic": "#FF3399"
}

comb_order = ["CB1", "CB2", "CB3", "CB4", "CB5"]
assay_order = ["ABTS", "DPPH", "FRAP", "TPC"]
valid_compounds = ["A", "B", "C", "D", "E"]

# ------------------------------------------------------------
# Step 2: Overall interaction-label distribution
# ------------------------------------------------------------
overall_counts = (
    df["synergy_label_XGB"]
    .value_counts()
    .reindex(label_order, fill_value=0)
)

overall_percent = overall_counts / overall_counts.sum() * 100

overall_summary = pd.DataFrame({
    "Count": overall_counts,
    "Percentage": overall_percent
})

display("Overall residual-based interaction-label distribution:", overall_summary.round(2))

plt.figure(figsize=(4.5, 4))
plt.bar(
    overall_counts.index,
    overall_counts.values,
    color=[label_palette[label] for label in overall_counts.index]
)
plt.title(
    "Overall Interaction-Class Distribution",
    fontweight="bold", color="#3F007E", fontsize=11
)
plt.xlabel("Interaction class")
plt.ylabel("Count")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig(
    "standards_XGB_final-model_interaction-label_overall_barplot.png",
    dpi=600,
    bbox_inches="tight"
)
plt.show()

# ------------------------------------------------------------
# Step 3: Stacked bar chart per standard mixture
# ------------------------------------------------------------
all_combos = (
    df[["comb_type", "std_code"]]
    .drop_duplicates()
    .sort_values(["comb_type", "std_code"])
    .set_index(["comb_type", "std_code"])
)

label_counts_by_mixture = (
    df.groupby(["comb_type", "std_code"])["synergy_label_XGB"]
      .value_counts()
      .unstack(fill_value=0)
      .reindex(columns=label_order, fill_value=0)
)

label_counts_by_mixture = label_counts_by_mixture.reindex(
    all_combos.index,
    fill_value=0
)

label_counts_by_mixture.index = [
    f"{ct} – {sc}" for ct, sc in label_counts_by_mixture.index
]

label_counts_by_mixture.plot(
    kind="bar",
    stacked=True,
    figsize=(9, 6),
    color=[label_palette[label] for label in label_order]
)

plt.title(
    "Residual-Based Interaction Classes per Standard Mixture",
    fontweight="bold", color="#3F007E", fontsize=11
)
plt.xlabel("Standard mixture")
plt.ylabel("Count")
plt.xticks(rotation=90)
plt.legend(title="Interaction class", loc="upper right")
plt.tight_layout()
plt.savefig(
    "standards_XGB_final-model_interaction-label_by-mixture_stacked-barplot.png",
    dpi=600,
    bbox_inches="tight"
)
plt.show()

# ------------------------------------------------------------
# Step 4: Stacked bar chart by combination type
# ------------------------------------------------------------
label_counts_by_comb = (
    df.groupby(["comb_type", "synergy_label_XGB"])
      .size()
      .unstack(fill_value=0)
      .reindex(index=comb_order, columns=label_order, fill_value=0)
)

label_percent_by_comb = (
    label_counts_by_comb.div(label_counts_by_comb.sum(axis=1), axis=0) * 100
)

display("Interaction-label counts by combination type:", label_counts_by_comb)
display("Interaction-label percentages by combination type:", label_percent_by_comb.round(2))

(label_percent_by_comb / 100).plot(
    kind="bar",
    stacked=True,
    figsize=(4.5, 4),
    color=[label_palette[label] for label in label_order]
)

plt.title(
    "Interaction-Class Distribution by Combination Type",
    fontweight="bold", color="#3F007E", fontsize=11
)
plt.ylabel("Proportion")
plt.xlabel("Combination type")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.legend(title="Interaction class", loc="upper left", bbox_to_anchor=(1.05, 1), borderaxespad=0)
plt.tight_layout()
plt.savefig(
    "standards_XGB_final-model_interaction-label_by-comb-type_stacked-barplot.png",
    dpi=600,
    bbox_inches="tight"
)
plt.show()

# ------------------------------------------------------------
# Step 5: Stacked bar subplots by assay and combination type
# ------------------------------------------------------------
assays = [assay for assay in assay_order if assay in df["assay"].dropna().unique()]

fig, axes = plt.subplots(
    1,
    len(assays),
    figsize=(2.6 * len(assays), 4),
    sharey=True
)

if len(assays) == 1:
    axes = [axes]

for ax, assay in zip(axes, assays):
    dfa = df[df["assay"] == assay].copy()

    counts = (
        dfa.groupby(["comb_type", "synergy_label_XGB"])
           .size()
           .unstack(fill_value=0)
           .reindex(index=comb_order, columns=label_order, fill_value=0)
    )

    props = counts.div(counts.sum(axis=1).replace(0, 1), axis=0)

    bottom = np.zeros(len(props.index))

    for label in label_order:
        values = props[label].values
        ax.bar(
            props.index,
            values,
            bottom=bottom,
            label=label,
            color=label_palette[label]
        )
        bottom += values

    ax.set_title(assay, fontweight="bold", color="#3F007E", fontsize=11)
    ax.set_xlabel("Combination type")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=90)

axes[0].set_ylabel("Proportion")

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles,
    labels,
    title="Interaction class",
    loc="upper right",
    bbox_to_anchor=(1.18, 0.9)
)

plt.suptitle(
    "Interaction-Class Distribution by Assay",
    fontweight="bold", color="#3F007E", fontsize=12
)
plt.tight_layout()
plt.subplots_adjust(top=0.82)
plt.savefig(
    "standards_XGB_final-model_interaction-label_by-assay-and-comb-type_stacked-bars.png",
    dpi=600,
    bbox_inches="tight"
)
plt.show()

# ------------------------------------------------------------
# Step 6: Heatmap of interaction-label proportions per assay
# ------------------------------------------------------------
label_percent_by_assay = (
    df.groupby(["assay", "synergy_label_XGB"])
      .size()
      .unstack(fill_value=0)
      .reindex(index=assay_order, columns=label_order, fill_value=0)
)

label_percent_by_assay = (
    label_percent_by_assay.div(label_percent_by_assay.sum(axis=1), axis=0)
)

display("Interaction-label proportions by assay:", label_percent_by_assay.round(3))

plt.figure(figsize=(5.5, 3.5))
sns.heatmap(
    label_percent_by_assay,
    annot=True,
    fmt=".2f",
    linewidths=0.5,
    cmap="coolwarm",
    vmin=0,
    vmax=1,
    cbar_kws={"label": "Proportion"}
)

plt.title(
    "Interaction-Class Proportions by Assay",
    fontweight="bold", color="#3F007E", fontsize=11
)
plt.xlabel("Interaction class")
plt.ylabel("Assay")
plt.tight_layout()
plt.savefig(
    "standards_XGB_final-model_interaction-label_heatmap_by-assay.png",
    dpi=600,
    bbox_inches="tight"
)
plt.show()

# ------------------------------------------------------------
# Step 7: Heatmap of interaction-label proportions per compound
# CB2-CB5 only
# ------------------------------------------------------------
cb2_5_df = df[df["comb_type"].isin(["CB2", "CB3", "CB4", "CB5"])].copy()

for compound in valid_compounds:
    if compound not in cb2_5_df.columns:
        cb2_5_df[compound] = cb2_5_df["std_code"].apply(
            lambda x: int(compound in str(x))
        )

melted = cb2_5_df.melt(
    id_vars=["synergy_label_XGB"],
    value_vars=valid_compounds,
    var_name="Compound",
    value_name="Present"
)

melted = melted[melted["Present"] == 1]

label_counts_by_compound = (
    melted.groupby(["Compound", "synergy_label_XGB"])
    .size()
    .unstack(fill_value=0)
    .reindex(index=valid_compounds, columns=label_order, fill_value=0)
)

label_props_by_compound = (
    label_counts_by_compound.div(label_counts_by_compound.sum(axis=1), axis=0)
)

display("Interaction-label counts by compound, CB2-CB5 only:", label_counts_by_compound)
display("Interaction-label proportions by compound, CB2-CB5 only:", label_props_by_compound.round(3))

plt.figure(figsize=(6, 3.5))
sns.heatmap(
    label_props_by_compound,
    annot=True,
    fmt=".2f",
    linewidths=0.5,
    cmap="coolwarm",
    vmin=0,
    vmax=1,
    cbar_kws={"label": "Proportion"}
)

plt.title(
    "Interaction-Class Proportions per Compound\nCB2-CB5 Only",
    fontsize=11,
    color="#3F007E",
    fontweight="bold"
)
plt.xlabel("Interaction class")
plt.ylabel("Compound")
plt.tight_layout()
plt.savefig(
    "standards_XGB_final-model_interaction-label_heatmap_by-compound_percent.png",
    dpi=600,
    bbox_inches="tight"
)
plt.show()

plt.figure(figsize=(6, 3.5))
sns.heatmap(
    label_counts_by_compound,
    annot=True,
    fmt="d",
    linewidths=0.5,
    cmap="coolwarm",
    cbar_kws={"label": "Count"}
)

plt.title(
    "Interaction-Class Counts per Compound\nCB2-CB5 Only",
    fontsize=11,
    color="#3F007E",
    fontweight="bold"
)
plt.xlabel("Interaction class")
plt.ylabel("Compound")
plt.tight_layout()
plt.savefig(
    "standards_XGB_final-model_interaction-label_heatmap_by-compound_counts.png",
    dpi=600,
    bbox_inches="tight"
)
plt.show()

# ------------------------------------------------------------
# Step 8: Synergy-score boxplot by combination type
# ------------------------------------------------------------
plt.figure(figsize=(5.5, 4))
sns.boxplot(
    data=df,
    x="comb_type",
    y="synergy_score",
    order=comb_order
)
plt.axhline(-0.10, color="orange", linestyle="--", label="-10% threshold")
plt.axhline(0, color="black", linestyle="--", label="Model prediction")
plt.axhline(0.10, color="orange", linestyle="--", label="+10% threshold")
plt.ylim(
    max(df["synergy_score"].quantile(0.01), -1),
    min(df["synergy_score"].quantile(0.99), 1)
)
plt.title(
    "Relative Deviation Scores by Combination Type",
    fontweight="bold", color="#3F007E", fontsize=11
)
plt.xlabel("Combination type")
plt.ylabel("Relative deviation from XGBoost prediction")
plt.legend(loc="upper right", fontsize=8)
plt.tight_layout()
plt.savefig(
    "standards_XGB_final-model_synergy-score_boxplot_by-comb-type.png",
    dpi=600,
    bbox_inches="tight"
)
plt.show()

# ------------------------------------------------------------
# Step 9: Save visualisation summary tables
# ------------------------------------------------------------
overall_summary.to_csv(
    "standards_XGB_final-model_visual-summary_overall.csv"
)

label_counts_by_mixture.to_csv(
    "standards_XGB_final-model_visual-summary_counts_by-mixture.csv"
)

label_counts_by_comb.to_csv(
    "standards_XGB_final-model_visual-summary_counts_by-comb-type.csv"
)

label_percent_by_comb.to_csv(
    "standards_XGB_final-model_visual-summary_percent_by-comb-type.csv"
)

label_percent_by_assay.to_csv(
    "standards_XGB_final-model_visual-summary_percent_by-assay.csv"
)

label_counts_by_compound.to_csv(
    "standards_XGB_final-model_visual-summary_counts_by-compound_CB2-CB5.csv"
)

label_props_by_compound.to_csv(
    "standards_XGB_final-model_visual-summary_percent_by-compound_CB2-CB5.csv"
)

```


    'Overall residual-based interaction-label distribution:'



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Count</th>
      <th>Percentage</th>
    </tr>
    <tr>
      <th>synergy_label_XGB</th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Additive</th>
      <td>769</td>
      <td>62.22</td>
    </tr>
    <tr>
      <th>Antagonistic</th>
      <td>257</td>
      <td>20.79</td>
    </tr>
    <tr>
      <th>Synergistic</th>
      <td>210</td>
      <td>16.99</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](output_34_2.png)
    



    
![png](output_34_3.png)
    



    'Interaction-label counts by combination type:'



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>synergy_label_XGB</th>
      <th>Additive</th>
      <th>Antagonistic</th>
      <th>Synergistic</th>
    </tr>
    <tr>
      <th>comb_type</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>CB1</th>
      <td>300</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>CB2</th>
      <td>136</td>
      <td>124</td>
      <td>100</td>
    </tr>
    <tr>
      <th>CB3</th>
      <td>217</td>
      <td>78</td>
      <td>65</td>
    </tr>
    <tr>
      <th>CB4</th>
      <td>105</td>
      <td>43</td>
      <td>32</td>
    </tr>
    <tr>
      <th>CB5</th>
      <td>11</td>
      <td>12</td>
      <td>13</td>
    </tr>
  </tbody>
</table>
</div>



    'Interaction-label percentages by combination type:'



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>synergy_label_XGB</th>
      <th>Additive</th>
      <th>Antagonistic</th>
      <th>Synergistic</th>
    </tr>
    <tr>
      <th>comb_type</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>CB1</th>
      <td>100.00</td>
      <td>0.00</td>
      <td>0.00</td>
    </tr>
    <tr>
      <th>CB2</th>
      <td>37.78</td>
      <td>34.44</td>
      <td>27.78</td>
    </tr>
    <tr>
      <th>CB3</th>
      <td>60.28</td>
      <td>21.67</td>
      <td>18.06</td>
    </tr>
    <tr>
      <th>CB4</th>
      <td>58.33</td>
      <td>23.89</td>
      <td>17.78</td>
    </tr>
    <tr>
      <th>CB5</th>
      <td>30.56</td>
      <td>33.33</td>
      <td>36.11</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](output_34_8.png)
    



    
![png](output_34_9.png)
    



    'Interaction-label proportions by assay:'



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>synergy_label_XGB</th>
      <th>Additive</th>
      <th>Antagonistic</th>
      <th>Synergistic</th>
    </tr>
    <tr>
      <th>assay</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>ABTS</th>
      <td>0.521</td>
      <td>0.256</td>
      <td>0.223</td>
    </tr>
    <tr>
      <th>DPPH</th>
      <td>0.715</td>
      <td>0.152</td>
      <td>0.133</td>
    </tr>
    <tr>
      <th>FRAP</th>
      <td>0.748</td>
      <td>0.117</td>
      <td>0.136</td>
    </tr>
    <tr>
      <th>TPC</th>
      <td>0.505</td>
      <td>0.307</td>
      <td>0.188</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](output_34_12.png)
    



    'Interaction-label counts by compound, CB2-CB5 only:'



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>synergy_label_XGB</th>
      <th>Additive</th>
      <th>Antagonistic</th>
      <th>Synergistic</th>
    </tr>
    <tr>
      <th>Compound</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>A</th>
      <td>282</td>
      <td>138</td>
      <td>120</td>
    </tr>
    <tr>
      <th>B</th>
      <td>290</td>
      <td>139</td>
      <td>111</td>
    </tr>
    <tr>
      <th>C</th>
      <td>269</td>
      <td>150</td>
      <td>121</td>
    </tr>
    <tr>
      <th>D</th>
      <td>272</td>
      <td>144</td>
      <td>124</td>
    </tr>
    <tr>
      <th>E</th>
      <td>285</td>
      <td>143</td>
      <td>112</td>
    </tr>
  </tbody>
</table>
</div>



    'Interaction-label proportions by compound, CB2-CB5 only:'



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>synergy_label_XGB</th>
      <th>Additive</th>
      <th>Antagonistic</th>
      <th>Synergistic</th>
    </tr>
    <tr>
      <th>Compound</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>A</th>
      <td>0.522</td>
      <td>0.256</td>
      <td>0.222</td>
    </tr>
    <tr>
      <th>B</th>
      <td>0.537</td>
      <td>0.257</td>
      <td>0.206</td>
    </tr>
    <tr>
      <th>C</th>
      <td>0.498</td>
      <td>0.278</td>
      <td>0.224</td>
    </tr>
    <tr>
      <th>D</th>
      <td>0.504</td>
      <td>0.267</td>
      <td>0.230</td>
    </tr>
    <tr>
      <th>E</th>
      <td>0.528</td>
      <td>0.265</td>
      <td>0.207</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](output_34_17.png)
    



    
![png](output_34_18.png)
    



    
![png](output_34_19.png)
    


__Interpretation:__

##### 📊 1. Overall interaction-class distribution

The final tuned XGBoost residual-based classification assigned the full dataset (`n = 1236`) as follows:

| Interaction class | Count | Percentage |
|---|---:|---:|
| Additive | 769 | 62.2% |
| Antagonistic | 257 | 20.8% |
| Synergistic | 210 | 17.0% |

Most observations were classified as Additive, indicating that the majority of measured responses were within ±10% of the final XGBoost-predicted GAE. Antagonistic and Synergistic classes represented smaller subsets of observations showing negative or positive residual deviations beyond the operational threshold.

---

##### 📊 2. Interaction classes by combination type

| Combination type | Additive | Antagonistic | Synergistic |
|---|---:|---:|---:|
| CB1 | 100.0% | 0.0% | 0.0% |
| CB2 | 37.8% | 34.4% | 27.8% |
| CB3 | 60.3% | 21.7% | 18.1% |
| CB4 | 58.3% | 23.9% | 17.8% |
| CB5 | 30.6% | 33.3% | 36.1% |

CB1 observations were treated as Additive because they represent single-compound standards. Among mixtures, CB3 and CB4 were mostly Additive, whereas CB2 and CB5 showed higher proportions of non-additive residual classifications. The CB5 result should be interpreted cautiously because CB5 contains fewer observations than CB2–CB4.

---

##### 🧪 3. Interaction classes by assay

| Assay | Additive | Antagonistic | Synergistic |
|---|---:|---:|---:|
| ABTS | 52.1% | 25.6% | 22.3% |
| DPPH | 71.5% | 15.2% | 13.3% |
| FRAP | 74.8% | 11.7% | 13.6% |
| TPC | 50.5% | 30.7% | 18.8% |

DPPH and FRAP showed the highest proportion of Additive classifications, suggesting that their responses were more often close to the model-predicted values. ABTS and TPC showed higher proportions of non-additive residual deviations, with TPC showing the highest Antagonistic proportion and ABTS showing the highest Synergistic proportion among the assays.

---

##### 🧬 4. Interaction classes by compound presence

For CB2–CB5 mixtures, compound-associated interaction-label proportions were broadly similar across compounds:

| Compound | Additive | Antagonistic | Synergistic |
|---|---:|---:|---:|
| A | 52.2% | 25.6% | 22.2% |
| B | 53.7% | 25.7% | 20.6% |
| C | 49.8% | 27.8% | 22.4% |
| D | 50.4% | 26.7% | 23.0% |
| E | 52.8% | 26.5% | 20.7% |

No single compound overwhelmingly dominated the residual-based interaction classes. This suggests that the classification patterns are more likely driven by mixture context, assay type, concentration and model residual structure rather than the presence of one compound alone.

---

##### 📉 5. Relative deviation scores

The boxplot of relative deviation scores shows that most observations are centred near the model prediction, with the ±10% threshold separating Additive from non-additive residual classes. CB1 shows a wide spread in relative deviation values, but CB1 labels were set to Additive because these observations define the single-compound standard reference. For mixture classes, CB2 and CB5 show broader residual variability than CB3 and CB4, consistent with their higher proportions of non-additive labels.

---

##### 🧠 Final interpretation

These visualisations show that the final XGBoost-based workflow produces a predominantly Additive classification, with smaller subsets of Antagonistic and Synergistic residual deviations. The patterns vary by combination type and assay, while compound-level patterns are broadly similar across A–E. This supports the use of the tuned XGBoost model as an exploratory tool for identifying mixture responses that deviate from model-predicted behaviour.

__Conclusion:__  
The interaction-class visualisations provide a transparent summary of model-defined residual deviations across mixtures, assays and compounds. For the manuscript, these results should be reported as **operational residual-based classifications** relative to the final tuned XGBoost model. They should not be described as direct mechanistic confirmation of chemical synergy or antagonism.

# End of notebook
