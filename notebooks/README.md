# Archived notebook

`Masters_ML.ipynb` is Mary's September 2025 ensemble recipe. It is not the manuscript entry point, and it has no saved outputs.

Do not rerun it for the numbers in `outputs/tables/SUMMARY.md`. Two bugs in that notebook are fixed in `src/snowml` instead:

- It renames SNOTEL `WTEQ` to `SWE` and does not convert inches to millimetres (`× 25.4`). `SNWD` is left in inches rather than converted to metres (`× 0.0254`).
- `LightGBM` is given `subsample=0.8` without `bagging_freq`, and `CatBoost` is given `subsample` without `bootstrap_type="Bernoulli"`. Both settings are ignored by those libraries. This pipeline sets the switches so the subsample is actually used.

The notebook also uses HRRR `WEASD` and `SNOD` as predictors and scores random or grouped row splits. The manuscript run reports those snow predictors as their own feature set and keeps random 5-fold CV labeled internal.
