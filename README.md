# HerbalFormulaCompletion

Code and data for comparing ingredient recommendation in herbal formulas and food recipes.

[Open in Google Colab](https://colab.research.google.com/github/inseong101/HerbalFormulaCompletion/blob/main/Colab.ipynb)

Run the notebook cells in order to reproduce preprocessing, analysis tables, and Figures 1–5 from the input data. Herbal Hit@10 intervals use a formula-level paired cluster bootstrap; the code also saves paired method contrasts.

| File or folder | Contents |
|---|---|
| `Colab.ipynb` | Step-by-step analysis and displayed results |
| `run.py` | Analysis and figure-generation code |
| `requirements.txt` | Python dependencies, including irregular-plural normalization |
| `data/` | Input datasets and herbal display names |
| `figures/` | Manuscript figures |

Herbal formula data were provided by the Korea Institute of Oriental Medicine through the Korean Public Data Portal. Food recipe data came from Recipe1M, with ingredient preprocessing based on Inverse Cooking.

Food ingredient plural normalization uses the `inflect` package to singularize the final ingredient word, including irregular plurals. A plural alias is merged only when its singular form is present in the observed vocabulary. The generated `work/food/plural_normalization.csv` records the mappings applied during preprocessing. Herbal confidence intervals and paired method contrasts are saved in `work/evaluation/herbal_cluster_bootstrap.csv` and `work/evaluation/herbal_method_contrasts.csv`.

Install dependencies with `python -m pip install -r requirements.txt` before running `python run.py`.

See [data sources and download instructions](data/README.md) for the five herbal datasets, Recipe1M access, and input-file checksums.
