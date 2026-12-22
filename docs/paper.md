# Research questions, related work and limitations

Background for the EC3 2027 paper. Data sources: [README, Data](../README.md#data).
Results: [README, Results](../README.md#results).

## Research questions

1. How accurately can open data predict the yearly electricity and heat use of an
   urban block, and how much do other features add to floor area?
2. Does the accuracy hold in districts and urban structure types that the model
   has not seen?
3. Which features drive the predictions, and how can a city use the results for
   heat planning and CO₂ accounting?

| Question | Answered by |
|---|---|
| 1 | `random_split.csv`, `comparisons.csv` (floor area only, linear) |
| 2 | `district_cv.csv`, `structure_type_cv.csv`, `training_size_check.csv`, `errors_by_function.csv`, `district_check.csv` |
| 3 | `shap_importance.csv`, `shap_effects.csv`, `input_drop_test.csv`, `co2_*.csv` |

## Related work

| Study | Unit and area | Predicted | Learned from | Tested against |
|---|---|---|---|---|
| Kontokosta and Tull (2017) | 1.1 million buildings, New York | electricity and gas | metered use of 23,000 large buildings | buildings, zip codes |
| Ye et al. (2021) | 881 city blocks, Taipei | energy-use class | block consumption | blocks |
| Montazeri et al. (2024) | 110 residential buildings, Turin | hourly space heating | metered district heating | the same buildings |
| Khajedehi et al. (2025) | 3,438 buildings, Padova | heating and cooling demand | simulation, no training | full simulation |
| Segbers et al. (2024) | 408,000 buildings, Berlin | heating and hot water demand | simulation results | simulation results |
| This pipeline | 10,833 blocks, Berlin | yearly electricity and heat | metered use, 24 % of heat estimated | blocks, districts, city totals |

**Padova** (Khajedehi et al., 2025, doi:10.1016/j.scs.2025.106247): physics-based
simulation of the historic centre. Clustering buildings cuts the computational effort by up to
nearly 80 % with errors below 6 % against the full simulation. Not compared
with measured use. Needs envelope and system data; can test retrofits.

**Turin** (Montazeri et al., 2024, doi:10.18280/mmep.111003): process-driven model
against random forest and LightGBM for 110 buildings on district heating, hourly
2022–23. Machine-learning errors 5–10 %, with hourly measurements per building.

**This pipeline:** no envelope or system data, learns from measured use, covers
the whole city, yearly values per block. Cannot test retrofits or climate change.
Error ranges of the three studies are not directly comparable (units, time steps,
test designs differ).

## Limitations

- **Estimated heat:** oil, coal, wood and electric heating (24 % of heat) come from
  the heat plan (mean 2021–2023). Training without oil-heated or fully estimated
  blocks changes R² (log) by less than 0.01.
- **Open sources disagree:** heat plan 3.96 TWh oil in scope, energy balance
  3.19 TWh for all of Berlin; CO₂ at least 3 % too high if the balance is correct.
- **Gas** includes fuel for combined heat and power; no weather correction.
- **Missing blocks:** gas withheld for privacy (1,312), no electricity figure
  (1,699); these blocks may differ from the rest.
- **Building age** from 2016, residential buildings only, missing in 490 blocks in scope.
- **Floor area** is footprint × storeys; vacancy, attics and basements are ignored.
- **Plausibility limits** are set by us; the upper heat limit was set after
  inspecting large errors. With those blocks, heat R² (MWh) falls from 0.71 to 0.39.
- **Non-residential blocks:** median errors 26–49 %; the inputs do not describe
  processes inside the buildings.
- **Largest users** are underestimated: the largest 1 % are predicted at 44 %
  (electricity) and 60 % (heat) of their use.
- **District totals** are too low (85 % of the official gas and district heating),
  partly because log-scale predictions give medians; corrected for this, 91 %.
- **Spatial validation** only between Berlin districts; at equal training size,
  unseen districts cost 0.5–1 point of median error. No other city or year tested.
- **Uncertainty:** five seeds show only part of it.
