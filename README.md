# Water quality and machine learning at UWM

Can water measurements distinguish the two year groups in the VLagun dataset? I explored this question during my Erasmus semester at the University of Warmia and Mazury in Olsztyn, Poland.

Start with the [water chemistry notebook](./Water_Quality_EDA_Analysis.ipynb) for distributions, correlations and principal components. Then open the [physical measurements notebook](./Multi_Classifier_Comparison.ipynb) to see how wind speed, temperature, depth and other features contribute to predictions through SHAP plots.

## What the data shows

The three tables in [Datas.zip](./Datas.zip) describe the same 120 samples. The target, `Years`, contains 64 rows labeled `0` and 56 labeled `1`. The files do not specify which calendar years those codes represent.

I compared a random forest with a classifier that always predicts the most frequent training label. The table reports mean accuracy and standard deviation across the same five stratified folds, using the example below.

| Measurements | Features | Majority baseline | Random forest |
| --- | ---: | ---: | ---: |
| Physical | 8 | 53.3% ± 1.7% | 93.3% ± 3.3% |
| Chemical | 11 | 53.3% ± 1.7% | 80.8% ± 5.0% |
| Physical, chemical and biological | 57 | 53.3% ± 1.7% | 96.7% ± 4.9% |

The eight physical features alone came within four correct predictions of the full model across 120 held-out predictions. With only 24 samples per fold, a single prediction changes that fold’s accuracy by about four percentage points.

**Scope.** The split mixes observations from both groups. These scores measure how well the models distinguish the recorded groups. They cannot establish performance at a new site or in a future year, or whether water is safe to drink.

## Reproduce the comparison

Run `python -m pip install pandas==2.3.3 scikit-learn==1.8.0` in a Python 3.11 environment. Run the following code from the directory containing `Datas.zip`. It reads the CSVs directly from the archive.

```python
from zipfile import ZipFile

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=7)
models = {
    "Majority": DummyClassifier(strategy="most_frequent"),
    "Forest": RandomForestClassifier(n_estimators=100, random_state=7),
}

with ZipFile("Datas.zip") as archive:
    for table in ("Phys_Years3", "Chem_Years3", "Total_Years4"):
        with archive.open(f"VLagun_{table}.csv") as source:
            data = pd.read_csv(source)
        y = data.pop("Years")
        for name, model in models.items():
            scores = cross_val_score(model, data, y, cv=cv, scoring="accuracy")
            print(f"{table:14} {name:8} {scores.mean():.1%} ± {scores.std():.1%}")
```

This comparison fixes the folds and model seed across tables. The original coursework notebooks use several different train/test splits and some unseeded models, so their saved scores vary.

## Explore the coursework

| Notebook | What to look for | Input from the archive |
| --- | --- | --- |
| [Water chemistry](./Water_Quality_EDA_Analysis.ipynb) | Missing values, PCA, voting and stacking | `VLagun_Chem_Years3.csv` |
| [Physical measurements](./Multi_Classifier_Comparison.ipynb) | Classifier comparisons, confusion matrices and SHAP explanations | `VLagun_Phys_Years3.csv` |
| [Boosting](./Comparison_of_Boosting_Algo%27s.ipynb) | AdaBoost, gradient boosting, XGBoost, LightGBM and CatBoost | `VLagun_Phys_Years3.csv` |
| [Ensemble learning](./Ensemble_Learning.ipynb) | Compare individual classifiers with a blended model | `VLagun_Total_Years4.csv` |
| [Classical ML](./Tradycyjne_algorytmy_ML.ipynb) | Logistic regression, nearest neighbors and PCA | `VLagun_Phys_Years3.csv`, `wine.csv` |

Download [the HTML data profile](./eda_report.html) and open it locally to inspect the report without running Jupyter.

To run the original notebooks, extract the relevant files first. Several notebooks expect files under `/content/` in Google Colab. In local Jupyter, replace those paths with the paths to your extracted files. The full notebooks use extra packages such as `shap`, `xgboost`, `eli5`, `yellowbrick` and `ydata-profiling`. The physical measurements notebook also includes a Colab-specific widget cell.

<details>
<summary>Other exercises and earlier versions</summary>

- [MNIST classification](./CNN.ipynb) trains a convolutional network with PyTorch and downloads MNIST through torchvision.
- [Two-layer neural network](./Deep_Learning_2.ipynb) implements forward and backward propagation in NumPy using `X.npy` and `Y.npy`.
- [Wine regression plot](./Lin_reg.ipynb) uses `wine.csv`.
- [Tree models and XGBoost](./AhmetYusufOzturk10_04.ipynb) expects `diabetes.csv` and `vlaPhytoBasin.csv`. Neither file is in the archive.
- The [earlier ensemble notebook](./ensemble_learning_notebook.ipynb) and [validation notes](./vertopal.com_model_validation_recipe.ipynb) use an absolute Windows path. Start with [Ensemble Learning](./Ensemble_Learning.ipynb) for the version with saved results.

</details>
