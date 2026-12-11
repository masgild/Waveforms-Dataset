# waveform k-nn experiments

Meryem Ben Yahia, Introduction to Machine Learning, Jean Monnet University

I test how fewer prototypes and fewer minority-class examples affect k-NN, and compare ways to find exact neighbors. I use all 5,000 waves from UCI's 21-feature dataset, select models on the training set, and evaluate on one stratified test split.

- [Waveform k-NN experiments paper](waveform-knn-experiments-paper.pdf)
- [Waveform k-NN experiments notebook](waveform-knn-experiments-notebook.ipynb)
- [Reference results](results/metrics.json)
- [Waveform noise and exact search paper](extension/waveform-noise-and-exact-search-paper.pdf)
- [Waveform noise and exact search notebook](extension/waveform-noise-and-exact-search-notebook.ipynb)
- [Extension reproduction instructions](extension/README.md)

## Reference findings (seed 42)

| Experiment | On the 1,000-wave test set |
| --- | --- |
| Choose k by cross-validation | Raw features selected k=18 and scored 84.3% accuracy. Standardized features selected k=50 and scored 84.4%. |
| Edit and condense 1-NN | Editing raised accuracy from 77.2% to 78.9%. Condensation kept 713 of 4,000 prototypes and scored 75.1%. Both paired accuracy intervals include zero. |
| Resample imbalanced training folds | SMOTE raised class 2 recall from 60.8% to 91.2% and lowered class 0 recall from 92.8% to 64.8%. Macro-F1 rose from 78.3% to 80.9%, with a paired interval that includes zero. |
| Search for the exact nearest wave | All four implementations agreed with brute force on every query. SciPy's KD-tree was fastest per query in the reference run. The Python KD-tree was slower than a vectorized full scan. |

