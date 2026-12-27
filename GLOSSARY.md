# `bivrfexact` Domain Glossary

Canonical domain vocabulary for the `bivrfexact` R package.

**Bivariate Random Forest**:
A Random Forest model (`randomForest` or `ranger`) trained on exactly two environmental predictors ($d = 2$), defining a piecewise-constant response surface over a 2D rectilinear partition induced by the forest's split thresholds and categorical partitions.

**Active split threshold**:
A unique double-precision split value occurring at an internal continuous or ordered node of a bivariate forest that strictly separates at least two valid query values on that axis, i.e., $s \in [\min x, \max x)$. Thresholds below $\min x$ or at/above $\max x$ are inactive over the query domain and do not alter any tree path.

**Split cell**:
An equivalence class $(i_1, i_2)$ of the 2D predictor plane determined by the exact split-interval index on axis 1 (or exact factor level index for categorical predictors) and the exact split-interval or level index on axis 2. Every point inside a split cell follows the identical root-to-leaf path in every tree of the forest.

**Occupied split cell**:
A split cell $(i_1, i_2)$ hit by at least one valid query across the supplied scenario set, as opposed to empty cells in the Cartesian product $(S_1 + 1) \times (S_2 + 1)$.

**Observed-pair representative**:
The first actual observed valid query pair $(x_1, x_2)$ landing in an occupied split cell $(i_1, i_2)$, used directly for forest evaluation instead of a synthetic interval midpoint. Guarantees exact IEEE-754 threshold comparison (`<=` vs `>`) even when adjacent split thresholds are separated by 1 ULP, and natively represents categorical factor levels.

**Occupancy ratio ($U / N_{\text{valid}}$)**:
The number of distinct occupied split cells $U$ divided by the number of valid cell-scenario queries $N_{\text{valid}}$. Smaller values indicate higher exact deduplication compression.

**Early-abort adaptive fallback**:
Termination of split-cell memoization as soon as $U$ exceeds $\text{fallback\_ratio} \times N_{\text{valid}}$, immediately switching to exact blocked tree-major (`t`-outer) direct evaluation so high-occupancy workloads avoid hash-table overhead.

**Pair-level scenario-invariance caching**:
Exact reuse of bivariate model predictions across scenarios whose predictor values are identical for a given pair (e.g., static–static pairs evaluated once; climate–static pairs evaluated once per unique climate; LULC–static pairs evaluated once per unique land-use scenario).

**Quantile thinning (deprecated approximation)**:
Subsampling a forest's split thresholds to a fixed axis cap (such as `max_axis = 220`), which merges distinct split cells and breaks exact equivalence. Explicitly avoided in `bivrfexact`.
