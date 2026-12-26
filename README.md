# ML screening of high-entropy alloy catalysts for oxygen evolution

### Overview
This project uses machine learning to look for high-entropy alloys (HEAs) that could catalyze the oxygen evolution reaction (OER), the slow half of splitting water into hydrogen and oxygen. The best-known OER catalysts rely on iridium and ruthenium, which are scarce and expensive, so the search here sticks to more common metals and also scores each alloy on sustainability.

The candidates are every equal-parts, five-element combination of Ti, V, Cr, Mn, Fe, Co, Ni, Cu, Zn, Al, Zr, Mo and W. That comes to 1,287 alloys with each element at 20 at%, and an ideal mixing entropy of about 1.61R.

### How far to trust the ranking
**The model does not predict the activity of real HEAs, so treat the list as a set of ideas to test and don't read it as a forecast.** On 87 published measurements of HEAs and four-metal alloys that weren't used for training, predicted and measured values are unrelated. The Spearman correlation is 0.01 for the literature model, -0.18 for the ACE-I model and -0.03 for the two combined. The average error is 40 mV, no better than the 39 mV you'd get by guessing the training median every time.

Part of the trouble is the data. Published values for the same five metals, CoCrFeMnNi, run from 199 to 363 mV, because surface area, substrate, loading, synthesis and added nonmetals like sulfur matter so much, and the model only knows which metals are present. The other part is that nearly all of the literature data has one to three metals and ACE-I stops at four, so predicting five is a long reach.

The test itself isn't perfect either. Many of its values are quoted from review papers, so a few could trace back to measurements that are also in the training data. That would make the model look better, and it still fails.

![Predicted against measured overpotential](figures/validation.png)

### Training data
The target is the measured overpotential in alkaline solution, where lower is better. Two datasets are used. They were measured at different current densities, so each one gets its own model.

| Dataset | What it is | Rows used | Pool elements covered |
|---|---|---|---|
| [InCrEDible-MaT-GO](https://github.com/ruiding-uchicago/InCrEDible-MaT-GO) | Text-mined literature values at 10 mA/cm² | 1,569 | All 13, but Zr has 2 rows and Al has 18 |
| [ACE-I](https://github.com/SantoshSuram-TRI/ACE-I) | Printed mixed-metal oxides at 3 mA/cm², all tested the same way | 1,447 | Mn, Fe, Co, Ni, Cu |
| [Water-Splitting-Dataset](https://github.com/wajih-un-noor/Water-Splitting-Dataset) | Published HEA and four-metal values at 10 mA/cm², for testing only | 87 | All but Zr |

DFT adsorption energies, which the earlier nitrogen reduction version was trained on, were left out because they describe bare metal surfaces, and these metals are expected to oxidize under OER conditions.

### Method
Each composition becomes a set of Magpie elemental descriptors from Matminer, and a random forest from scikit-learn is trained on each dataset. Each model's prediction is expressed as millivolts above or below its average over the candidates, and the two are combined into one activity score. The ACE-I model counts for more when an alloy contains more of the five elements it knows, up to half of the score.

Validation keeps all rows with the same metals together, so the model is never scored on a combination it has already seen. Cross-validation is repeated over 10 random splits, and the table gives the mean with the range of the correlation in parentheses. The baseline guesses the training median.

| Test | Scored on | n | MAE (mV) | Baseline MAE (mV) | Spearman |
|---|---|---|---|---|---|
| Literature, grouped cross-validation | Rows | 1,569 | 42.2 | 46.3 | 0.33 (0.31 to 0.35) |
| Literature, grouped cross-validation | Medians of sets with 4+ rows | 39 | 21.3 | 24.6 | 0.53 (0.45 to 0.60) |
| Literature, train on 1-2 metals and test on 3+ | Rows | 271 | 42.9 | 46.2 | 0.11 |
| Literature, train on 1-2 metals and test on 3+ | Medians of sets with 4+ rows | 15 | 24.7 | 30.6 | 0.47 |
| ACE-I, grouped cross-validation | Rows | 1,447 | 16.1 | 23.2 | 0.69 (0.56 to 0.77) |
| ACE-I, train on 1-2 metals and test on 3+ | Rows | 1,236 | 19.5 | 23.1 | 0.54 |

Sustainability comes from AlloySustainability (Gorsse et al., 2024), which gives nine economic, environmental and social indicators. The overall rank is half activity and half sustainability. Changing that split to 30/70 or 70/30 keeps 20 of the top 25 alloys, and changing the random seed keeps 23 or 24.

### Results
`HEA_OER_candidates_ranked.csv` has all 1,287 alloys. The top five overall are AlCuFeMnNi, CrCuFeMnNi, AlCrCuFeNi, AlCoFeMnNi and AlCoCuFeNi. Four of those contain Al, which has only 18 rows in the literature data, so they're flagged as `low_support`, as are 11 of the top 25. The best five without that flag are CrCuFeMnNi, CoFeMnNiTi, CoCuFeMnNi, CrFeMnNiTi and CoCrFeMnNi.

A few columns need explaining.

| Column | Meaning |
|---|---|
| `rank` | Overall rank on activity and sustainability. Blank for alloys with Zn |
| `activity_rank` | Rank on activity alone, for every alloy |
| `pred_eta10_mV`, `pred_acei_eta3_mV` | Predicted overpotential from the literature and ACE-I models |
| `pred_eta10_sd_mV`, `prob_top10pct` | How much the prediction moves when the training data is resampled. These don't include the failed HEA test, so they look more confident than they should |
| `low_support` | True if the alloy contains Zr or Al, which have fewer than 20 literature rows |
| `activity_score` | Combined prediction in mV relative to the average candidate. Lower is better |
| `sustainability_score`, `composite_score` | Lower is better for both |

### Comparing catalysts within the same paper
`within_paper_model.ipynb` tries to get around the disagreement between labs. It trains only on differences inside a single lab's work, then predicts which catalyst is better in a series it hasn't seen. The test uses 27 hand-picked series from published papers, listed in `within_paper_series.csv`, and training also uses the ACE-I oxides and a set of 70 [Fe-Co-Cr-Mn-Cu layered double hydroxides](https://github.com/CMCAILAB/Dataset-of-the-compositional-variations-in-high-entropy-FeCoCrMnCu-layered-double-hydroxides-LDHs-). Some of the series come from a [hydroxide collection](https://github.com/Sanschinu95/OER-Baseline-vs-Extended), and the rest are from the Water-Splitting-Dataset.

Eight more series were then read by hand from newer papers. They're in `within_paper_added.csv`, with the DOI and the table or figure behind each number. Values read off a plot are good to about 5 mV, and one series is quoted from another paper's comparison table.

**It isn't reliable yet.** The fairest check trains the model without the eight added series and then scores it on them, since nothing about the model could have been tuned to those papers. A coin flip gets 50%, and the model isn't clearly better than that.

| Fresh test on the added series | Series | Pairs | More-metals rule | Current literature model | Within-paper model |
|---|---|---|---|---|---|
| All pairs | 8 | 55 | 62% | 60% | 61% (p = 0.17) |
| Same number of metals | 6 | 16 | 50% | 57% | 57% (p = 0.32) |
| Same number, 4+ metals | 5 | 10 | 50% | 60% | 70% (p = 0.11) |

The second table pools all 35 series and holds out one at a time, with 95% ranges in parentheses.

| Pooled test | Series | Pairs | More-metals rule | Current literature model | Within-paper model |
|---|---|---|---|---|---|
| All pairs | 34 | 150 | 74% (67-82) | 63% (51-76) | 74% (62-85) |
| Both have 4+ metals | 15 | 45 | 67% (52-80) | 52% (34-70) | 56% (36-76) |
| Same number of metals | 21 | 47 | 50% | 57% (36-77) | 71% (55-86) |
| Same number, 4+ metals | 10 | 21 | 50% | 53% (23-80) | 75% (50-95) |

The 74% on all pairs is mostly a shortcut. Papers often add metals one at a time until they reach their best catalyst, so simply picking whichever has more metals does just as well. That rule can't rank alloys that all have five metals, so the same-number rows matter most.

The pooled 71% (p = 0.016) looks good, but it's flattering. Several kinds of model were tried on the original 27 series and this one was kept, and the advantage over the current model could still be zero. More series with the same number of metals are needed to settle it.

`HEA_OER_within_paper_scores.csv` has this model's scores for all 1,287 candidates, and they aren't part of the main ranking. Only 8 of its top 25 stayed there after the eight series were added, and the scores differ by about as much as their uncertainty. Tungsten is still in 14 of the top 25 on the strength of two series, so treat those with extra caution.

![Share of pairs ordered correctly](figures/within_paper_accuracy.png)

### Limitations
- The 495 alloys containing Zn have no sustainability score, because AlloySustainability has no zinc data and most of its indicators have no matching published value.
- The literature dataset lists elements without their ratios, so every training row is treated as an equal mix.
- The literature values come from papers' text, which probably favors each paper's best catalyst.
- The ACE-I file doesn't label its composition columns. The order used here was checked against a separate Ni-Co-Fe dataset and between plates, and the two plates that couldn't be confirmed were dropped.
- Ranks in the middle of the list are packed close together, and a new random seed moves a typical alloy by about 15 places on activity.
- Nothing here predicts whether an alloy forms a single phase, resists corrosion or can be made at all.

### Usage
Open `hea_notebook.ipynb` in Google Colab and run the cells in order, which takes a few minutes. It downloads the data, checks each file and writes the CSV, figures and violin plots. `requirements.txt` lists the versions behind the committed results. A test with older versions (scikit-learn 1.6.1) gave the same top five and 24 of the same top 25.

`HEA_NRR_candidates_ranked_sample.csv` is the output of the earlier nitrogen reduction version of this project and isn't used here.

## References
- Rohr et al., *Benchmarking the acceleration of materials discovery by sequential learning*, Chem. Sci. (2020), [doi:10.1039/C9SC05999G](https://doi.org/10.1039/C9SC05999G). Source of the ACE-I data
- *Unlocking New Insights for Electrocatalyst Design: A Unique Data Science Workflow Leveraging Internet-Sourced Big Data*, ACS Catal. 13, 13267-13281 (2023), [doi:10.1021/acscatal.3c01914](https://doi.org/10.1021/acscatal.3c01914). Source of the InCrEDible-MaT-GO data
- Gorsse et al., *Considering sustainability when searching for new high entropy alloys*, Sust. Mat. Tech. (2024)

## Author
Thomas M. Finan, University of Missouri, 2026
