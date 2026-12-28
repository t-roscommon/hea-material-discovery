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

Fifteen more series (121 measurements) were then read by hand from newer papers. They're in `within_paper_added.csv`, with the DOI and the table or figure behind each number. Values read off a plot are good to about 5 mV, and one series is quoted from another paper's comparison table.

**It isn't reliable yet, and it shouldn't be used to pick alloys.** The fairest check trains the model on the original data only and then scores it on all fifteen added series. A coin flip gets 50%. The model does a bit better than that and better than the current model, but on pairs with the same number of metals the result could still be luck.

| Fresh test on the added series | Series | Pairs | More-metals rule | Current literature model | Within-paper model |
|---|---|---|---|---|---|
| All pairs | 15 | 704 | 58% | 52% | 66% (p = 0.02) |
| Same number of metals | 13 | 244 | 50% | 45% | 62% (p = 0.08) |
| Same number, 4+ metals | 10 | 129 | 50% | 48% | 67% (p = 0.06) |
| Same number, different metals | 13 | 173 | 50% | 45% | 61% (p = 0.14) |

The second table pools all 42 series and holds out one at a time, with 95% ranges in parentheses.

| Pooled test | Series | Pairs | More-metals rule | Current literature model | Within-paper model |
|---|---|---|---|---|---|
| All pairs | 41 | 799 | 71% (64-78) | 60% (48-72) | 68% (56-79) |
| Both have 4+ metals | 20 | 377 | 62% (51-72) | 48% (34-63) | 58% (42-73) |
| Same number of metals | 28 | 275 | 50% | 51% (36-67) | 56% (41-71) |
| Same number, 4+ metals | 15 | 140 | 50% | 48% (27-69) | 62% (42-81) |
| Same number, different metals | 23 | 188 | 50% | 53% (36-70) | 59% (43-74) |

Papers often add metals one at a time until they reach their best catalyst, so simply picking whichever has more metals does well on all pairs. That rule can't rank alloys that all have five metals, so the same-number rows matter most. The last row leaves out pairs that differ only in their ratios, because the candidates all use equal parts.

An earlier version with 35 series scored 71% on pairs with the same number of metals. With more papers that fell to 56% (p = 0.20), so most of the earlier edge was probably luck. Adding the first eight papers to the training data didn't improve predictions for the next seven either (65% before, 62% after).

`HEA_OER_within_paper_scores.csv` has this model's scores for all 1,287 candidates, and they aren't part of the main ranking. Only 5 of its top 25 stayed there after the latest papers were added. Tungsten is in 22 of the top 25 on the strength of five series, and one of those has a huge spread (336 to 887 mV). The top alloy, Co-Cu-Mn-Ni-W, is the best sample from that paper, and 336 mV is an ordinary result.

![Share of pairs ordered correctly](figures/within_paper_accuracy.png)

### A test on 104 alloys from one robot
[FastCat](https://doi.org/10.11583/DTU.28494185) is a robot at the Technical University of Denmark that made and tested hundreds of hydroxide catalysts on nickel foam, using eight of the pool metals (Cr, Al, Fe, Co, Mn, Ni, Cu, Zn). `fastcat_oer.csv` holds the 162 runs its authors marked as trusted, covering 104 different alloys at 20 mA/cm2. The other runs were flagged as failed or possibly unreliable and were left out.

The table shows how well each method ranks those alloys, where 0 is no better than chance and 1 is perfect. The first two models never saw the data, and the third was always tested on metal combinations it hadn't seen.

| Alloys | Count | Fe+Co+Ni rule | Current literature model | Within-paper model | Trained on FastCat |
|---|---|---|---|---|---|
| All | 104 | 0.70 | 0.55 | 0.65 | 0.83 |
| 4+ metals | 84 | 0.75 | 0.50 | 0.61 | 0.79 |
| 4+ metals, all with Fe | 62 | 0.69 | 0.22 | 0.40 | 0.61 |
| 5 metals | 27 | 0.76 | 0.35 | 0.64 | 0.83 |

Both existing models carry over to a new lab, but neither beats the simple rule that more iron, cobalt and nickel is better. Most of what they get right is that iron helps. The model trained on FastCat does about as well as the rule, with a typical error of 24 mV. Adding FastCat to the within-paper training data made predictions for the other papers worse, so it's kept separate.

### Beating the simple rule
`fastcat_model.ipynb` is a second try that does beat the rule. It's still a random forest, but its inputs are simpler, mostly the amount of each metal, a few products of pairs and how tightly each metal holds oxygen. It also learns a little from 272 runs in `fastcat_flagged.csv` that the authors marked as possibly having an unstable reference electrode.

The biggest blind test trains on trusted runs only, then predicts 113 flagged alloys whose combination of metals the model has never seen.

| Blind test on flagged alloys | Count | Fe+Co+Ni rule | Earlier FastCat model | New model |
|---|---|---|---|---|
| All | 113 | 0.51 | 0.68 | 0.75 |
| 4+ metals | 44 | 0.31 | 0.39 | 0.61 |
| 4+ metals, all with Fe | 43 | 0.26 | 0.34 | 0.58 |

The gain over the rule is bigger than chance in all three rows, though the last two come from only 8 or 9 combinations of metals. A second test on 16 trusted alloys that were locked away beforehand was about a tie, and that's too few to say much. Nine approaches were compared before choosing this one, and neither test was used to choose it. All of this is still one lab's data.

`HEA_OER_fastcat_scores.csv` has this model's predictions for the 56 candidates made only from those eight metals. The best are Co-Cr-Fe-Ni-Zn, Co-Cr-Fe-Mn-Ni and Co-Fe-Mn-Ni-Zn, at 271 to 278 mV, which is too close to separate them. FastCat's own equal mix of nickel and iron measured about 240 mV, so none of them is expected to beat it. FastCat can't say anything about Ti, V, Zr, Mo or W.

![Predicted and measured overpotentials in the blind test](figures/fastcat_blind_test.png)

### Searching uneven ratios
`fastcat_model.ipynb` also scores 81,256 five-metal mixes with each metal at 5 to 35%, in steps of 5%. `HEA_OER_ratio_predictions.csv` keeps the best mix for each of the 56 metal combinations. These predictions were made in December 2026, so later papers can be used to check them.

| Rank | Mix (%) | Predicted (mV) | Gain over equal parts (mV) |
|---|---|---|---|
| 1 | Co10 Cr15 Fe35 Mn5 Ni35 | 254 | 19 |
| 2 | Co10 Cr15 Fe35 Ni35 Zn5 | 254 | 16 |
| 3 | Al5 Co10 Cr15 Fe35 Ni35 | 259 | 35 |
| 4 | Co20 Fe35 Mn5 Ni35 Zn5 | 261 | 16 |
| 5 | Al5 Co20 Fe35 Mn5 Ni35 | 263 | 36 |

Moving away from equal parts helps by 16 to 36 mV among the top five. All of them push iron and nickel to the 35% limit and cut the weakest metal to 5%, so the model is mostly asking for a three- or four-metal alloy. An earlier search limited to 10-30% gave 260 mV for its best mix. No mix is predicted to beat FastCat's 241 mV for equal nickel and iron. The model does tend to undersell good catalysts, though. In the blind test, alloys it predicted under 280 mV averaged 275 mV predicted and had a median of 261 mV measured. FastCat has trusted runs for only five mixes in this range, the best being Al10 Co10 Cr30 Fe25 Ni25 at 259 mV, so these are educated guesses.

The data does show a cocktail effect. Compared with the weighted average of their metals tested alone, FastCat's four-metal alloys typically do 36 mV better, five-metal alloys 58 mV and six-metal alloys 40 mV. Two four-metal alloys, Cr25 Fe25 Co5 Ni45 (230 mV) and Cr10 Fe40 Co10 Ni40 (235 mV), measured slightly better than equal nickel and iron, though each was tested once and the gap is within the usual scatter.

FastCat had already tested the top three metal combinations at other ratios. A [2026 paper](https://scispace.com/papers/revealing-local-coordination-modulated-oxygen-evolution-7spfaa8uc6h0) reports a Ni-Co-Zn-Fe-Cr hydroxide at 199 mV at 10 mA/cm2, with its best sample favoring iron over chromium. Those are the metals in the second pick, but it's a different lab and current density, so the numbers can't be compared directly.

### Replaying the robot
`fastcat_replay.ipynb` replays FastCat's experiments as a game. Each strategy picks an alloy, sees its overpotential, then picks again. The table shows the typical number of tests needed to find the best alloy, with the middle 80% of games in parentheses.

| Strategy | All 104 alloys | The robot's own 89 alloys |
|---|---|---|
| Random | 58 (10-94) | 53 (25-83) |
| Most Fe+Co+Ni first | 21 (17-25) | 35 (32-39) |
| Model | 40 (7-57) | 23 (21-25) |
| Model with a head start | 24 (7-37) | 50 (44-57) |

![Best overpotential found against the number of alloys tested, for four strategies](figures/fastcat_replay.png)

In the second game, every strategy starts with the robot's first 20 alloys. The model needed about three more tests to find the best one. The simple rule won the first game, though, so neither is the better choice every time. The model beat random picking in both. Giving it the robot's earlier flagged runs as a head start helped in the first game and hurt in the second.

The robot itself reached its best alloy on number 83 of 89, but that isn't a fair comparison. It had to come up with its mixes from scratch, while these strategies choose from a list it had already narrowed down. The model's inputs were also chosen using this same data, and there's only one best alloy to find, so luck plays a part.

The FastCat data is by Nis Fisker-Bødker and is shared under the MIT license.

### Trying other reactions
`other_reactions.ipynb` checks whether there's enough data to do the same thing for other reactions, and the short answer is no. None of them gets a candidate list.

Hydrogen evolution came closest. `hydrogen_series.csv` has 105 catalysts from 19 papers, all measured in alkaline solution, and each series was predicted without being used in training. The numbers are the share of pairs ordered correctly, where 0.50 is a coin flip, with 95% ranges in parentheses.

| Pairs compared | More metals | Literature model | Within-paper model |
|---|---|---|---|
| All 521 pairs (18 series) | 0.74 (0.66-0.83) | 0.45 (0.28-0.61) | 0.48 (0.33-0.62) |
| Same number of metals, 184 pairs (14 series) | 0.50 | 0.37 (0.20-0.54) | 0.45 (0.24-0.66) |

The models are no better than guessing on alloys with the same number of metals, which is the comparison a five-metal list needs. The largest set, [30 Cu-Mo-Ni-Co-Fe alloys](https://doi.org/10.1002/er.7849) from one lab, does show a big effect from molybdenum. Alloys with it had a median overpotential of 39 mV, against 184 mV for the six without. A model trained on part of that set picks up the difference but can't rank the 24 alloys that contain molybdenum.

`hydrogen_library.csv` adds 982 Co-Cr-Fe-Mo-Ni alloys that [one lab](https://doi.org/10.1039/D2TA01652D) made on three wafers. The paper has no table, so the values were read from its figures, to within about 1.4 points per metal and 2 microamps. The mix changes gradually across each wafer, so this is closer to three long gradients than 982 separate experiments.

| Share of pairs ranked correctly | All three wafers |
|---|---|
| Within-paper model, trained on other papers | 0.28 |
| Literature model | 0.65 |
| More cobalt is better | 0.87 |
| Less chromium is better | 0.90 |

The two simple rules come from this same data, and the paper points out both trends, so they aren't blind tests. Cobalt and chromium mostly change in opposite directions on the wafers, which makes it hard to say which one matters. More cobalt also goes with lower overpotentials in the 24 alloys with molybdenum above (correlation -0.47, p = 0.02), but one of the other papers got its best result by adding chromium. A linear model trained on two wafers ranks the third with 0.68 to 0.99 of pairs correct, so predicting new ratios of the same metals from the same lab looks workable. Adding these alloys to the training data didn't help with the other papers.

The 0.28 is below a coin flip because the within-paper model learned that molybdenum and chromium help, and on these wafers the opposite trend dominates. One wrong trend gets most of the pairs wrong, so it says little about how the model would do on another lab's alloys. Over the other papers it scores 0.48.

### Mapping one set of metals for hydrogen
`hydrogen_map.ipynb` fits a Gaussian process, a kind of smooth curve fit, to those 982 alloys and predicts 7,762 mixes inside the range that was tested. `HEA_HER_CoCrFeMoNi_map.csv` has all of them. Higher current means a better catalyst.

![Best predicted hydrogen current for each amount of cobalt and chromium](figures/hydrogen_map.png)

| Mix (%) | Predicted current (microamps) | 95% range |
|---|---|---|
| Best anywhere: Co54 Cr8 Fe16 Mo10 Ni12 | 50 | 42-59 |
| Best that wasn't tested: Co52 Cr10 Fe16 Mo14 Ni8 | 31 | 19-49 |
| Best with every metal at 5-35%: Co35 Cr8 Fe35 Mo6 Ni16 | 21 | 13-33 |
| Best with every metal at 10-30%: Co30 Cr12 Fe10 Mo18 Ni30 | 16 | 13-20 |
| Equal parts | 12 | 8-17 |

The best mix is almost the same as one the authors already made, which measured 50 microamps, and nothing untested is predicted to beat it. "Untested" means at least one metal differs by more than 4 points from every tested alloy. The best tested alloys sit at the edge of a wafer, so something better could exist outside the range, but the model can't say much there. Keeping every metal at 5-35% rules out the strong area, which starts at around 45% cobalt.

When the 127 best alloys were hidden, 80% of the model's top 127 picks were among them, against 13% for random picks and 76% for just picking the most cobalt. With a whole wafer hidden, it ranked 0.63, 0.97 and 0.75 of pairs correctly. The ranges are too narrow for mixes far from the tested ones: on hidden wafers, they held 69% to 96% of the real values.

- Oxygen reduction has 660 usable results, but only one of the 659 papers compares different sets of metals. A model trained on them misses by 35 mV on average, and always guessing the median misses by 36 mV.
- CO2 reduction has a good open dataset, [OCx24](https://arxiv.org/abs/2411.11783), but it's mostly silver, gold, palladium and zinc. Of its 212 compositions, the only two made entirely from this project's metals are pure copper and pure zinc.
- Polysulfide conversion, the reaction in lithium-sulfur batteries, has no shared yardstick like the overpotential at 10 mA/cm2. The supplements of 11 papers were checked, and they mostly report battery capacity for one or two catalysts. The most useful table has [calculated overpotentials for sulfides](https://doi.org/10.1021/jacs.6c02040) of single metals, which covers six of the 13 metals here and says nothing about mixtures.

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
