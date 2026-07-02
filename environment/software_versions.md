import sys
import pandas as pd
import numpy as np
import matplotlib
import seaborn as sns
import sklearn
import xgboost
import networkx as nx

versions = {
    "Python": sys.version,
    "pandas": pd.__version__,
    "numpy": np.__version__,
    "matplotlib": matplotlib.__version__,
    "seaborn": sns.__version__,
    "scikit-learn": sklearn.__version__,
    "xgboost": xgboost.__version__,
    "networkx": nx.__version__,
}

for package, version in versions.items():
    print(f"- {package}: {version}")