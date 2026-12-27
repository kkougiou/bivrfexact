# bivrfexact 1.1.0

* Train seeded bivariate probability forests with `bivrf_fit_exact()`
  (experimental). The C++17 trainer reproduces Windows/Rtools (`libstdc++`)
  `ranger` 0.18.0 probability forests on the verified numeric configurations
  and returns out-of-fold or in-sample predictions directly without OOB
  diagnostics. The same seed gave bit-identical predictions with one and twelve
  threads on the tested Windows toolchain.
* `bivrfexact_predict_batch()` (experimental) adapts chunk sizes to the memory
  budget.

# bivrfexact 1.0.3

- Large sparse numerical prediction batches can use an exact Fenwick sweep.
- Weighted accumulated local effects reuse bin assignments. BIOMOD imports require a unique full-run RF archive for each positively weighted pair.

# bivrfexact 1.0.2

- Updated package citation and attribution metadata.
- Bounded temporary memory for IMOS lookups on large prediction batches.

# bivrfexact 1.0.1

- Packed compiled forests in a portable binary format. Existing compiled forest archives remain readable.
- Improved numerical consistency across platforms and prediction batch sizes.
- Corrected partial dependence aggregation for median and committee ensembles and corrected committee uncertainty.
- Refined conditional Shapley interpolation and weighted background bootstrap uncertainty.

# bivrfexact 1.0.0

- Compiles fitted bivariate random forests from `ranger` and `randomForest` for exact prediction.
- Added tiled prediction, conditional Shapley attribution and accumulated local effects.
