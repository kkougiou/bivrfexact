# References & Package Acknowledgements

`bivrfexact` builds directly upon foundational statistical-learning theory, rare-species ecological modelling methodology, and open-source R software. We gratefully acknowledge every author and maintainer whose methods, reference implementations, or infrastructure enabled and validated this package. Users publishing results obtained with `bivrfexact` should cite the underlying Random Forest, ESM, Shapley, and spatial software papers listed below alongside `bivrfexact`.

---

## 1. Upstream R Packages, Compatibility & Parity References

| R Package | Key Authors / Maintainers | Relationship to `bivrfexact` | Primary Reference / Link |
| :--- | :--- | :--- | :--- |
| **`randomForest`** | A. Liaw & M. Wiener (after L. Breiman & A. Cutler) | Supported bivariate RF backend; numerical parity reference for `predict_biv_rf()` across regression, classification, votes, and unordered categorical bitmask splits | Liaw & Wiener (2002), *R News* 2(3):18-22; <https://CRAN.R-project.org/package=randomForest> |
| **`ranger`** | M. N. Wright & A. Ziegler | Supported bivariate RF backend (`Probability estimation`, `Classification`, `Regression`; `"ignore"`, `"order"`, `"partition"` unordered factors); numerical parity reference for `predict_biv_rf()` | Wright & Ziegler (2017), *J. Stat. Softw.* 77(1):1-17, [doi:10.18637/jss.v077.i01](https://doi.org/10.18637/jss.v077.i01); <https://CRAN.R-project.org/package=ranger> |
| **`ecospat`** | O. Broennimann, V. Di Cola, F. T. Breiner, A. Guisan *et al.* | Original R reference implementation of Ensembles of Small Models (ESMs); establishes the ESM weighting, positive-weight filtering, and `0-1000` suitability scaling conventions supported by `as_biv_esm_bundle()` and `as_biv_esm_bundle_biomod()` | Di Cola *et al.* (2017), *Ecography* 40(6):774-787, [doi:10.1111/ecog.02671](https://doi.org/10.1111/ecog.02671); Broennimann *et al.* (2026), [doi:10.32614/CRAN.package.ecospat](https://doi.org/10.32614/CRAN.package.ecospat) |
| **`biomod2`** | W. Thuiller, D. Georges, M. Gueguen, R. Engler, F. T. Breiner *et al.* | Reference conventions for multi-model ensemble forecasting, `0-1000` suitability scaling, `EMca` committee averaging (`agg = "committee"`), and saved ESM RF directory layouts | Thuiller *et al.* (2009), *Ecography* 32(3):369-373, [doi:10.1111/j.1600-0587.2008.05742.x](https://doi.org/10.1111/j.1600-0587.2008.05742.x); Guéguen *et al.* (2026), [doi:10.32614/CRAN.package.biomod2](https://doi.org/10.32614/CRAN.package.biomod2) |
| **`flexsdm`** | S. J. E. Velazco, M. B. Rose, A. F. A. de Andrade, I. Minoli & J. Franklin | Modern SDM/ESM modelling workflow (`fit_raf()`, `tune_raf()`, which fit `randomForest` models) whose bivariate `randomForest` fits can be compiled and projected identically through `bivrfexact` | Velazco *et al.* (2022), *Methods Ecol. Evol.* 13(8):1661-1669, [doi:10.1111/2041-210X.13874](https://doi.org/10.1111/2041-210X.13874); <https://CRAN.R-project.org/package=flexsdm> |
| **`disdat`** | R. J. Hijmans, R. Valavi & J. Elith | Open benchmark dataset (`GPL >= 3`) of 226 anonymised species across six regions used in the `01-interop-sdm-ecosystems` interoperability article | Elith *et al.* (2020), *Biodiversity Informatics* 15(2):69-80, [doi:10.17161/bi.v15i2.13384](https://doi.org/10.17161/bi.v15i2.13384); <https://CRAN.R-project.org/package=disdat> |
| **`fastshap`** | B. Greenwell | Established R reference for Monte Carlo interventional Shapley attribution; parity comparison target for closed-form exact `bivrf_shapley()` (archived on CRAN; maintained via GitHub / R-universe) | Greenwell (2024), [doi:10.32614/CRAN.package.fastshap](https://doi.org/10.32614/CRAN.package.fastshap); <https://github.com/bgreenwell/fastshap> |
| **`terra`** | R. J. Hijmans, A. Brown, A. M. Barbosa, E. Cordano, K. Dyba & M. D. Sumner | Spatial raster I/O, chunked `writeStart()`/`readValues()` streaming, and categorical factor-table decoding in `predict_biv_esm_raster()` and raster `bivrf_shapley()` | Hijmans *et al.* (2026), [doi:10.32614/CRAN.package.terra](https://doi.org/10.32614/CRAN.package.terra); <https://CRAN.R-project.org/package=terra> |
| **`Rcpp`** | D. Eddelbuettel, R. François, J. J. Allaire, K. Ushey *et al.* | R-to-C++17 interface (`LinkingTo`/`Imports`) powering compiled split-cell memoization, 2D IMOS lookup tables, and closed-form Shapley kernels | Eddelbuettel & François (2011), *J. Stat. Softw.* 40(8):1-18, [doi:10.18637/jss.v040.i08](https://doi.org/10.18637/jss.v040.i08); <https://CRAN.R-project.org/package=Rcpp> |
| **`testthat`**, **`knitr`**, **`rmarkdown`**, **`pkgdown`** | H. Wickham, Y. Xie, J. Bryan *et al.* | Automated unit testing, reproducible vignettes, and package documentation website infrastructure | <https://CRAN.R-project.org/package=testthat>; <https://pkgdown.r-lib.org/> |

---

## 2. Foundational Methodological & Scientific Literature

### Random Forests & Tree Ensembles
- Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5-32. [doi:10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324).
- Liaw, A. & Wiener, M. (2002). Classification and regression by randomForest. *R News*, 2(3), 18-22.
- Wright, M. N. & Ziegler, A. (2017). ranger: A fast implementation of random forests for high dimensional data in C++ and R. *Journal of Statistical Software*, 77(1), 1-17. [doi:10.18637/jss.v077.i01](https://doi.org/10.18637/jss.v077.i01).

### Ensembles of Small Models (ESMs) & Ensemble Forecasting
- Breiner, F. T., Guisan, A., Bergamini, A. & Nobis, M. P. (2015). Overcoming limitations of modelling rare species by using ensembles of small models. *Methods in Ecology and Evolution*, 6(10), 1210-1218. [doi:10.1111/2041-210X.12403](https://doi.org/10.1111/2041-210X.12403).
- Breiner, F. T., Nobis, M. P., Bergamini, A. & Guisan, A. (2018). Optimizing ensembles of small models for predicting the distribution of species with few occurrences. *Methods in Ecology and Evolution*, 9(4), 802-808. [doi:10.1111/2041-210X.12957](https://doi.org/10.1111/2041-210X.12957).
- Broennimann, O., Di Cola, V., & Guisan, A. (2026). *ecospat: Spatial Ecology Miscellaneous Methods*. CRAN R package. https://doi.org/10.32614/CRAN.package.ecospat
- Di Cola, V., Broennimann, O., Petitpierre, B., Breiner, F. T., D'Amen, M., Randin, C., Engler, R., Pottier, J., Pio, D., Dubuis, A., Pellissier, L., Mateo, R. G., Hordijk, W., Salamin, N. & Guisan, A. (2017). ecospat: An R package to support spatial analyses and modeling of species niches and distributions. *Ecography*, 40(6), 774-787. [doi:10.1111/ecog.02671](https://doi.org/10.1111/ecog.02671).
- Guéguen, M., Blancheteau, H., Lemaire-Patin, R., & Thuiller, W. (2026). *biomod2: Ensemble Platform for Species Distribution Modeling*. CRAN R package. https://doi.org/10.32614/CRAN.package.biomod2
- Thuiller, W., Lafourcade, B., Engler, R., & Araújo, M. B. (2009). BIOMOD - a platform for ensemble forecasting of species distributions. *Ecography*, 32(3), 369-373. https://doi.org/10.1111/j.1600-0587.2008.05742.x
- Velazco, S. J. E., Rose, M. B., de Andrade, A. F. A., Minoli, I., & Franklin, J. (2022). flexsdm: An R package for supporting a comprehensive and flexible species distribution modelling workflow. *Methods in Ecology and Evolution*, 13(8), 1661-1669. https://doi.org/10.1111/2041-210X.13874
- Elith, J., Graham, C., Valavi, R., Abegg, M., Bruce, C., Ferrier, S., Ford, A., Guisan, A., Hijmans, R. J., Huettmann, F., Lohmann, L., Loiselle, B., Moritz, C., Overton, J., Peterson, A. T., Phillips, S., Richardson, K., Williams, S., Wiser, S. K., Wohlgemuth, T., & Zimmermann, N. E. (2020). Presence-only and Presence-absence Data for Comparing Species Distribution Modeling Methods. *Biodiversity Informatics*, 15(2), 69-80. https://doi.org/10.17161/bi.v15i2.13384

### Interventional/Conditional Shapley Attribution, ALE & Response Curves
- Aas, K., Jullum, M., & Løland, A. (2021). Explaining individual predictions when features are dependent: More accurate approximations to Shapley values. *Artificial Intelligence*, 298, 103502. https://doi.org/10.1016/j.artint.2021.103502
- Apley, D. W., & Zhu, J. (2020). Visualizing the effects of predictor variables in black box supervised learning models. *Journal of the Royal Statistical Society Series B: Statistical Methodology*, 82(4), 1059-1086. https://doi.org/10.1111/rssb.12377
- Chen, H., Janizek, J. D., Lundberg, S., & Lee, S.-I. (2020). True to the model or true to the data? *arXiv preprint*, arXiv:2006.16234. https://doi.org/10.48550/arXiv.2006.16234
- Greenwell, B. (2024). *fastshap: Fast Approximate Shapley Values*. R package version 0.1.1. https://doi.org/10.32614/CRAN.package.fastshap
- Shapley, L. S. (1953). A value for n-person games. In H. W. Kuhn & A. W. Tucker (Eds.), *Contributions to the Theory of Games, Volume II* (pp. 307-317). Princeton University Press.
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems*, 30, 4765-4774.
- Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., Katz, R., Himmelfarb, J., Bansal, N., & Lee, S.-I. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2(1), 56-67. https://doi.org/10.1038/s42256-019-0138-9
- Janzing, D., Minorics, L., & Bloebaum, P. (2020). Feature relevance quantification in explainable AI: A causal problem. *Proceedings of Machine Learning Research*, 108, 2907-2916. https://proceedings.mlr.press/v108/janzing20a.html
- Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of Statistics*, 29(5), 1189-1232. https://doi.org/10.1214/aos/1013203451
- Elith, J., Ferrier, S., Huettmann, F., & Leathwick, J. (2005). The evaluation strip: A new and robust method for plotting predicted responses from species distribution models. *Ecological Modelling*, 186(3), 280-289. https://doi.org/10.1016/j.ecolmodel.2004.12.007

### Spatial Data, Parallel Computing & C++/R Infrastructure
- Dagum, L., & Menon, R. (1998). OpenMP: An industry standard API for shared-memory programming. *IEEE Computational Science and Engineering*, 5(1), 46-55. https://doi.org/10.1109/99.660313
- Eddelbuettel, D., & François, R. (2011). Rcpp: Seamless R and C++ integration. *Journal of Statistical Software*, 40(8), 1-18. https://doi.org/10.18637/jss.v040.i08
- Hijmans, R. J., Brown, A., Barbosa, A. M., Cordano, E., Dyba, K., & Sumner, M. D. (2026). *terra: Spatial Data Analysis*. R package version 1.9-67. https://doi.org/10.32614/CRAN.package.terra
- R Core Team (2026). *R: A Language and Environment for Statistical Computing*. R Foundation for Statistical Computing, Vienna, Austria.
