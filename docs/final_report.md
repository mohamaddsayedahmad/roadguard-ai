# RoadGuard AI: Road-Safety Risk Intelligence and Emergency-Response Optimisation for Lebanon

**Final research report** · Mohmad Ali · December 2026

Every number in this report comes from a script in this repository, run on the raw files
recorded in `data/raw/MANIFEST.json`. The source of each result is named beside it. No
crash record was invented, edited or filled in. All outputs are research estimates for
decision support. They do not guarantee future crashes, and they are not instructions for
emergency dispatch.

---

## Executive summary

Lebanon has no open, point-level record of road crashes. RoadGuard AI asks how far open
data and machine learning can go anyway. The data are: social-media crash reports (LOCR),
official monthly totals (ISF via CAS), OpenStreetMap roads and emergency stations, ERA5-Land
weather and Tari'ak traffic speeds. The study treats three problems separately, because
they need different data, formulations and metrics: **where and when crashes are likely**
(Task A), **how severe a crash is likely to be** (Task B), and **where ambulances should
wait** (Response).

**Main findings**

1. **The data support district-level forecasting, not road segments.** LOCR places each
   report at a named place and its caza (district), not at a crash point. So Task A
   forecasts crash reports for each of the 26 cazas each week. The stable reporting window
   is 2016-2019; after 2020 far fewer crashes are posted (Section 5.5).
2. **Weekly district forecasts beat the historical average on an unseen year.** On 2019,
   a negative binomial model lowers Poisson deviance by 7.3% against each district's
   historical mean (1.226 vs 1.322). The district's own recent history carries almost all
   of the signal. Previous-week weather and Tari'ak traffic speeds add nothing. Same-week
   weather, standing in for a perfect forecast, would add about 1%.
3. **The model transfers between regions, except to Beirut.** Fit on five governorates, it
   forecasts the sixth about as well as that district's own historical mean. Beirut is the
   exception: its road density lies far outside the other districts', and the model
   over-forecasts it by 77%.
4. **Fatal crashes can be ranked, modestly.** Among casualty crashes, a calibrated logistic
   model reaches PR-AUC 0.20 against a chance level of 0.08 on 2019. Its expected
   calibration error is 0.014. The riskiest tenth of crashes holds 30% of the fatal ones.
   Crash type and district dominate: truck-motorcycle and pedestrian crashes, and the rural
   Bekaa and North, are deadlier.
5. **Crashes concentrate in the city, deaths in the periphery.** Report-rate hot spots are
   Beirut, Matn and Baabda. Fatal-share hot spots are Hermel, Rashaya and Akkar. Districts
   with dense junctions report more crashes per road kilometre, but a smaller share of them
   are fatal.
6. **Better siting of ambulance bases could close most of the coverage gap.** Moving the 31
   OSM-mapped bases could raise severity-weighted demand within a 15-minute drive from 68%
   to 93-97%. This holds even with all speeds cut by 30% (87% vs 56% for the current
   sites). It rests on two assumptions: OSM shows only part of the real station network,
   and drive times use fixed speeds.
7. **The models carry over to recent years once reporting changes are modelled.** Trained
   on 2016-2019 plus 2021 to July 2023 (2020 left out), with a flag for the post-2020
   reporting level, and tested on July 2023 to July 2024: the severity model's PR-AUC rises
   from 0.245 to 0.340 against a model trained on 2016-2018 only, a clear gain. For weekly
   counts the change is within noise (deviance 1.369 vs 1.377). Models trained on 2021
   onward alone score best on that year, which shows that reporting habits have shifted.
8. **A working platform.** A versioned model store, a FastAPI service (13 endpoints) and a
   Streamlit dashboard serve all three products. 92 automated unit tests, a PostGIS schema
   test and CI check them.

**What it would take to go further:** current official crash records with locations
(ISF), the real station list and call logs (Lebanese Red Cross, Civil Defence), and a
prospective pilot. Section 9 and the [pilot proposal](pilot_pitch.md) set these out.

---

## Contents

1. Introduction
2. Data
3. Problem formulation
4. Methods
5. Results
6. The platform
7. Discussion
8. Limitations
9. Future work
10. Reproducibility
11. References

---

## 1. Introduction

Road crashes kill several hundred people in Lebanon every year (ISF counted 443 to 500 a
year in 2016-2018), and official figures
undercount them: WHO estimated 544 road deaths in 2021 against 378 officially reported.
Planners also lack the data to target them. The Internal Security Forces (ISF) publish
national monthly totals, not where each crash happened. Emergency services work under
severe financial strain, and no public analysis exists of where their bases sit relative
to crash demand.

**Research question.** Can geospatial, temporal, environmental and road-network features,
combined with machine learning, identify high-risk road segments in Lebanon and improve
emergency-response decisions, when evaluated on held-out time periods and held-out regions?

**Engineering principle.** Three problems are kept apart, each with its own unit, target,
data and metric, and never merged into one score:

| | Task A: risk | Task B: severity | Response |
|---|---|---|---|
| Question | How many crashes will a district report next week? | Given a casualty crash, how likely is it to be fatal? | Where should ambulances wait, and how fast would they arrive? |
| Unit | caza x ISO week | one casualty crash | demand place, candidate base |
| Output | expected count and 80% interval | probability and its drivers | coverage, drive times, simulated response |
| Main metric | Poisson deviance | PR-AUC, Brier, calibration | share of severity-weighted demand within 8 and 15 minutes |

**Contributions.**

* The first reproducible profile of LOCR against official ISF totals, which sets what the
  data can and cannot support.
* District-week risk forecasts, evaluated on an unseen year and on held-out regions, with
  an honest test of whether weather and traffic help.
* A test of the models on the most recent year (July 2023 to July 2024), with the change in
  reporting after 2020 modelled explicitly.
* A calibrated severity model with SHAP explanations.
* A district hot-spot and road-network analysis.
* An ambulance base location and dispatch simulation on a 2.3-million-node national road
  graph.
* An open platform (API and dashboard) that serves all of the above with versioned models.

---

## 2. Data

### 2.1 Sources

| Source | Content | Period | Use |
|---|---|---|---|
| LOCR (GEOAI group, CNRS Lebanon) | 22,183 crash reports from news and traffic-alert accounts, with place, caza, crash type, vehicles, injured and killed | 2015-02 to 2024-07 | Tasks A and B, analytics, response demand |
| CAS car accidents (ISF via Central Administration of Statistics) | national monthly crashes, injured, killed | 2007-01 to 2019-03 | validating LOCR; annual call volume |
| OpenStreetMap, Geofabrik | road network, 2016-01-01 snapshot | 2016 | road features (Tasks A, B, analytics) |
| OpenStreetMap, Geofabrik | road network, 2026-11-01 snapshot | 2026 | drive-time graph (Response) |
| OpenStreetMap via Overpass | ambulance, Red Cross and Civil Defence stations; hospitals | 2026 | current bases, hospitals |
| geoBoundaries LBN ADM2 | 26 caza polygons | current | spatial join, maps, neighbours |
| ERA5-Land (Copernicus) | hourly precipitation and temperature, one land grid point per caza | 2016-2019 and 2021 to Jul 2024 | weather features |
| Tari'ak (tari2ak.com) | 6,006,041 app speed points map-matched to OSM | Mar 2014 or Mar 2015 (the publisher states both) to Oct 2019 | traffic features |

Raw files are downloaded once, checksummed (SHA-256) and never overwritten. Each model
artifact records the checksums of the files it was built from.

### 2.2 What LOCR can and cannot support

The profile (`reports/research/locr_profile.md`) set the design of the whole project:

* **Time.** Each report has a post timestamp, which is not the crash time. In the 28.9% of
  reports that state a crash time, the post follows it by a median of 100 minutes. So the
  post time is a usable hour-of-day proxy (within 1-3 hours), but not an exact time.
* **Place.** Every report points to one of 3,133 named places, and so to its caza. That is
  a village or neighbourhood centroid, not the crash point and not a road. The place's
  cadastral code and the district polygon agree for 96.8% of reports.
* **Coverage changes over time.** One account (`tmclebanon`) supplies most reports, and
  it posts far less after 2020. The drop is a reporting change, not a fall in crashes, so
  **2016-2019 is the main window**. Section 5.5 tests whether the later years can be added
  when the change in reporting is modelled.
* **Under-reporting.** Monthly LOCR and ISF crash counts correlate only weakly (r = 0.36
  over 39 months). LOCR records 55.3% of the deaths ISF counted in 2016-2018.
* **Sparsity.** In 2016-2019, 66.9% of caza-weeks have at least one report. The median
  place sees 0.25 reports a year, far too few for place-level or segment-level forecasts.

**Decision.** Task A forecasts per caza per week. Segment-level work would first need
matching report text to OSM roads (68% of texts name a road), or finer data from the data
owners.

---

## 3. Problem formulation

**Task A (risk).** For caza *i* and ISO week *t*, the target Y(i,t) is the number of LOCR
reports posted that week. Every feature is known before the week starts:

* lags of 1, 2 and 4 weeks
* rolling means over 4, 13 and 52 weeks
* national counts of the previous weeks
* the caza's historical share of reports
* week-of-year harmonics
* 2016 road length, density and major-road share

Y is modelled as negative binomial (NB2): E[Y] = mu = exp(x'b) and Var[Y] = mu + alpha
mu^2. The forecast is mu, P(Y >= 1), and an 80% predictive interval from the fitted NB
distribution.

**Task B (severity).** The population is LOCR reports with at least one casualty, with
exact duplicate texts removed. Reports with no casualty are left out, because in LOCR "0
injured, 0 killed" also covers reports that simply do not state the outcome. The label is
fatal (at least one death) vs injury-only. The model estimates P(fatal | casualty crash,
X). The features are:

* post hour and weekday, and month
* crash category and vehicle counts
* whether the text names a road or a highway
* source account
* caza, and the caza's road density and major-road share
* ERA5-Land precipitation and temperature that day

The report text itself is never a feature, because it states the outcome.

**Response.** Demand points are the 2,292 LOCR places with casualty crashes in 2016-2019.
Each place gets a share of its caza's 2019 Task A forecast, in proportion to its past
casualty crashes. The severity weight multiplies that by the caza's smoothed fatal share,
which gives expected fatal crashes. Bases are chosen from 612 candidate sites:

* **p-median** minimises severity-weighted drive time.
* **Maximal covering location (MCLP)** maximises the weight within 8 or 15 minutes.

A discrete-event simulation then measures response times for a year of calls.

---

## 4. Methods

### 4.1 Task A: district-week forecasting

* **Panel:** 26 cazas x 195 weeks (2016-04-04 to 2019-12-23) = 5,070 caza-weeks. The
  first 13 weeks of 2016 serve only as history for the lags.
* **Splits, never shuffled:** train before 2018 (2,366 rows), validation 2018 (1,378),
  test 2019 (1,326). For the test, models are refit on train and validation.
* **Models:**
  * the caza's historical mean
  * the mean of the previous 4 weeks
  * a Poisson GLM
  * an NB2 GLM with alpha estimated by maximum likelihood

  The GLMs use standardised features, with history counts entering as log(1 + x).
* **Metrics:** MAE, RMSE, mean Poisson deviance (the primary metric), and PR-AUC and Brier
  score for "at least one report".
* **Context experiments:** weather of the previous week, Tari'ak speeds, both together,
  and same-week weather as an upper bound for a perfect weather forecast. Each change in
  deviance gets a 95% interval from 2,000 bootstrap resamples of whole weeks.
* **Geographic hold-out:** each of the six traditional governorates is held out in turn.
  The model is fit on 2016-2018 weeks of the other five, then forecasts the held-out
  cazas' 2019 weeks from their own count history.
* **Extended window:** the same models trained on 2016-2019 plus 2021 to July 2023 and
  tested on July 2023 to July 2024 (Section 5.5).

### 4.2 Task B: severity

* **Data:** 11,139 casualty crashes. Train 2016-2017 (5,359; 9.3% fatal), validation 2018
  (2,974; 6.9%), test 2019 (2,806; 7.9%).
* **Models:** L2 logistic regression and histogram gradient boosting, with settings chosen
  on 2018 by log loss (logistic C = 0.1; boosting lr 0.03, 8 leaves, 300 iterations).
  Both are refit on 2016-2018 for the test.
* **Metrics:** fatal crashes are rare, so the report leads with PR-AUC, Brier score and
  skill, log loss, and expected calibration error (ECE, 10 equal-size bins), not accuracy.
  It also gives precision and recall in the riskiest 10%, with 95% bootstrap intervals
  over crashes.
* **Explanation:** permutation SHAP on 1,000 test crashes for the boosting model. TreeSHAP
  was rejected because it is not additive for this model's native categorical splits
  (error 4.5 log-odds). The permutation values add up within 0.002. The served logistic
  model reports contributions as (z - training mean) x coefficient, grouped into readable
  factors.

### 4.3 Analytics: hot spots and road characteristics

* **Rates:** LOCR reports per 100 km of drivable road per year, and the fatal share of
  casualty crashes. Both are empirical-Bayes smoothed toward the national rate (Marshall,
  1991).
* **Hot spots:** Getis-Ord Gi* (Getis & Ord, 1992; Ord & Getis, 1995) with queen
  contiguity (50 m buffer) and 9,999 conditional permutations.
* **Road network:** class mix, junction density (nodes with three or more road ends),
  speed-limit tags, bridges and tunnels, and one-way share, from the OSM 2016 snapshot.
* **Association:**
  * Spearman correlations across the 26 cazas
  * a cross-sectional negative binomial model with road km x years as exposure (Cameron &
    Trivedi, 2013)
  * rate ratios per standard deviation of the Task A model

### 4.4 Response: base location and dispatch

* **Road graph:** the OSM 2026-11-01 drivable network, 2,316,357 nodes in the main
  connected component, with fixed ambulance speeds by road class (motorway 90 km/h,
  primary 55, residential 25). One-way restrictions are relaxed for ambulances. A
  sensitivity run multiplies every speed by 0.7.
* **Current bases:** 32 stations mapped in OSM (11 Red Cross, 11 fire or other EMS, 10
  Civil Defence), 31 distinct sites once snapped to the graph. 198 hospitals are not
  tagged `emergency=no`.
* **Candidates:** 612 sites: current bases, the 400 busiest crash places, and one road
  node per 8 km cell.
* **Solvers:**
  * MCLP is solved exactly as a mixed-integer program with HiGHS (`scipy.optimize.milp`;
    Church & ReVelle, 1974).
  * p-median uses a greedy start with vertex substitution (Hakimi, 1964; Teitz & Bart,
    1968).
* **Simulation:** one ambulance per base. Each call goes through a 2-minute dispatch
  delay, 15 minutes on scene, transport to the nearest hospital, 15 minutes handover, and
  return to base. Calls follow the demand weights and the LOCR hour-of-day profile. The
  volume is the ISF average of 3,766 injury crashes a year (2016-2018), also run at three
  and ten times that, with 5 replications each.

---

## 5. Results

### 5.1 Task A: weekly district forecasts

**Test year 2019** (`reports/experiments/risk_baselines_district_week_classic.md`):

| Model | MAE | RMSE | Poisson deviance | PR-AUC (any report) | Brier |
|---|---|---|---|---|---|
| Historical mean (per caza) | 1.335 | 1.982 | 1.322 | 0.941 | 0.117 |
| Mean of last 4 weeks | 1.359 | 1.976 | 2.303 | 0.941 | 0.126 |
| Poisson GLM | 1.326 | 1.959 | **1.225** | 0.948 | 0.117 |
| Negative binomial GLM | 1.330 | 1.978 | 1.226 | 0.948 | 0.117 |

These numbers use the current feature set, which includes national reports over the
previous 13 weeks (`national_roll_mean_13`, added with the extended window). The weather
and traffic experiment, the regional hold-out, the forecast drivers and the 2019 interval
and over-forecast checks below, and the figure that follows, were computed before that feature was added (the
GLMs then scored 1.239 and 1.241, 6.3% and 6.1% below the historical mean). They will be
re-run with the current features.

![Task A deviance by variant](../reports/figures/final/task_a_deviance_2019.png)

* **Both GLMs beat the historical mean** on deviance by about 7%, and on MAE and RMSE. The 4-week mean predicts
  zero after four quiet weeks, which the deviance punishes when a report then arrives.
* **What drives the forecast:** the 52-week rolling mean (rate ratio 2.38 per SD), the
  13-week mean (1.24) and last week's national count (1.19). A district's long-run level
  matters most, with a small adjustment for recent weeks.
* **Overdispersion is mild:** Pearson dispersion is 1.22 and NB alpha is 0.078.
* **Intervals are conservative:** 91% of 2019 caza-weeks fall inside the nominal 80%
  interval (2.4% below, 6.3% above).
* **The 2019 model over-forecasts 2019 slightly:** it predicts a mean of 3.03 reports
  per caza-week against 2.79 observed. LOCR's reporting volume was already easing in 2019.

![Weekly forecasts vs reported crashes, 2019](../reports/figures/final/task_a_forecasts_2019.png)

**Weather and traffic** (`reports/experiments/risk_context_features.md`):

* The inputs a weekly forecast would actually have, previous-week weather and Tari'ak
  speeds, change 2019 deviance by between -0.001 and +0.010, with every interval
  including zero.
* Same-week weather, which needs a perfect weather forecast, lowers it by 0.014 (95%
  interval -0.027 to -0.002), about 1.1%.
* No single weather term is clearly non-zero. Rain may mean more crashes per trip but
  fewer trips and fewer posts.

**Held-out regions** (`reports/experiments/risk_spatial_holdout.md`):

| Governorate held out | Cazas | Historical mean | NB fit on all regions | NB fit without this region |
|---|---|---|---|---|
| Beirut | 1 | 1.361 | 1.623 | 6.348 |
| Mount Lebanon | 6 | 1.573 | 1.475 | 1.569 |
| North | 7 | 1.145 | 1.108 | 1.141 |
| Bekaa | 5 | 1.092 | 1.046 | 1.060 |
| South | 3 | 1.323 | 1.340 | 1.371 |
| Nabatieh | 4 | 1.535 | 1.195 | 1.201 |
| **25 cazas without Beirut** | 25 | 1.321 | 1.225 | 1.265 |

* **Outside Beirut, the model transfers with a small, significant loss:** +0.040 deviance
  against the model fit on all regions, 95% interval [+0.012, +0.067].
* **It is then level with each district's own historical mean:** -0.056, interval [-0.124,
  +0.010].
* **Beirut fails:** its road density is 12 standard deviations above the other
  districts'. Fit without it, the model forecasts 23.1 reports a week against 13.0
  observed. With Beirut in training, the forecast is 15.8.
* **For a pilot**, any new area must be checked against the training range first.

### 5.2 Task B: severity of casualty crashes

**Test year 2019** (`reports/experiments/severity_fatal_vs_injury_classic.md`; intervals
are 95% bootstrap):

| Model | PR-AUC | ROC-AUC | Brier | Brier skill | ECE | Precision, top 10% | Recall, top 10% |
|---|---|---|---|---|---|---|---|
| Base rate (no skill) | 0.079 | 0.500 | 0.0732 | 0 | 0.014 | 0.089 | 0.112 |
| Logistic | 0.198 [0.160, 0.250] | 0.706 [0.671, 0.742] | 0.0692 | +5.4% | 0.014 | 0.238 | 0.300 |
| Gradient boosting | 0.198 [0.165, 0.250] | 0.720 [0.684, 0.755] | 0.0691 | +5.6% | 0.014 | 0.242 | 0.305 |

![Calibration of the severity models on 2019](../reports/figures/final/task_b_calibration_2019.png)

* **The models rank fatal crashes at 2.5 times the chance level** (PR-AUC), and their
  probabilities are well calibrated. In the riskiest tenth of 2019 crashes, 24% were
  fatal, against 8% overall.
* **The gain is real but modest** (Brier skill about 5%). Boosting is not better than
  logistic regression: every interval overlaps, so the simpler, more transparent model is
  the one served (on the extended window too, where boosting does worse; Section 5.5).
* **What drives severity.** On the 2019 test crashes:
  * The largest factors are district (mean |SHAP| 0.48 log-odds) and crash type (0.39),
    then post hour (0.23).
  * Truck-motorcycle (+1.13) and pedestrian (+0.78) crashes are the deadliest types, and
    vehicle-vehicle crashes the least (-0.43).
  * Posts between 03:00 and 06:00 are the most likely to be fatal (+0.79), consistent with
    night-time speed and fatigue. The hour is the post time, so read it as approximate.
  * The districts adding most are West Bekaa (+1.79), Hermel (+1.29), Bcharre (+1.21) and
    Baalbek (+1.10); Beirut adds least (-0.70).
  * Weather adds little.

![SHAP importance for severity](../reports/figures/analytics/severity_shap_importance.png)

### 5.3 Analytics: where crashes and deaths concentrate

From `reports/research/analytics_districts.md`, with 2016-2019 rates smoothed by empirical
Bayes:

| | Hot spots (Gi*) | Cold spots |
|---|---|---|
| Reports per 100 road km per year | Baabda (99%), Beirut (95%), Matn (95%) | Hasbaya (90%) |
| Fatal share of casualty crashes | Hermel (99%), Rashaya (95%), Akkar (90%) | Beirut (90%) |

<p class="pair"><img src="../reports/figures/analytics/hotspots_reports_rate.png" alt="Report-rate hot spots"> <img src="../reports/figures/analytics/hotspots_fatal_share.png" alt="Fatal-share hot spots"></p>

* **Two different maps of danger.** Greater Beirut has by far the most reported crashes
  per road kilometre (Beirut 154 per 100 km a year). Its fatal share is the lowest in the
  country, at 3.0%. West Bekaa (22.7%), Baalbek (19.6%) and Hermel (17.9%) have the
  highest fatal shares and some of the lowest report rates. A policy aimed at crash
  numbers points to the city; one aimed at deaths points to the periphery.
* **Road structure.** Across the 26 cazas, junctions per road km go with a higher report
  rate (Spearman +0.80) and a lower fatal share (-0.61). In the negative binomial
  cross-section, one SD more junction density goes with 3.4 times the report rate (95% CI
  1.6 to 7.5). A plausible reading: dense urban grids mean many low-speed crashes, while
  open rural roads mean fewer but faster ones. These are district-level associations,
  not effects of individual roads.
* **Gaps in the map data.** Speed limits are tagged on only 2.5% of OSM road km in 2016,
  and street lighting is not in the free extracts, so neither could be tested.

### 5.4 Response: ambulance bases

**Coverage of severity-weighted demand** (`reports/experiments/response_bases.md`):

| Plan | Bases | Within 8 min | Within 15 min | Mean min | 90th pct min | Within 15 min, speeds x0.7 |
|---|---|---|---|---|---|---|
| Current OSM-mapped bases | 31 | 50.0% | 68.0% | 13.4 | 33.0 | 56.1% |
| Same number, p-median | 31 | 81.7% | 93.5% | 4.6 | 11.8 | 86.6% |
| Same number, max 15-min coverage | 31 | 51.8% | 96.8% | 7.8 | 13.3 | 75.9% |
| Current + 16 new (max coverage) | 47 | 69.1% | 95.3% | 6.2 | 12.9 | 80.4% |
| 47 bases, p-median | 47 | 87.9% | 95.9% | 3.4 | 9.3 | 91.4% |

![Coverage as bases are added](../reports/figures/final/response_coverage_curve.png)

![Current vs optimised bases](../reports/figures/response/bases_current_vs_optimised.png)

* **Siting matters more than numbers.** With the same 31 bases, p-median siting raises
  15-minute coverage from 68% to 93% and cuts the mean drive from 13.4 to 4.6 minutes.
  Under 30% slower traffic it still reaches 87%, against 56% for the current sites.
* **Pick the objective that holds up.** Maximal 15-minute coverage scores highest at free
  flow (97%) but falls to 76% under congestion. It packs bases just inside the 15-minute
  edge. p-median is the more robust choice.
* **Diminishing returns.** Coverage rises steeply up to about 20 well-placed bases (92%
  within 15 minutes) and flattens after 30.
* **Simulation.** At the ISF crash volume, median response (call to arrival) falls from
  10.2 to 5.0 minutes, and the share within 15 minutes rises from 63% to 91%. Crash calls
  alone keep units busy less than 2% of the time. Queueing becomes visible only at ten times
  the volume (8% of calls queued at the current sites, 2% with 47 p-median bases), so
  real total workload must come from call logs.

**The central caveat.** OSM maps 32 stations, while the Lebanese Red Cross alone reports
47 EMS centres. "Current" therefore means "currently mapped", and the gains are upper
bounds over the mapped network. They must be recomputed on the official station list.

### 5.5 Recent years: training on 2016-2024 without 2020

LOCR runs to July 2024, but reporting changes sharply after 2019
(`reports/experiments/window_comparison.md`):

| Year | LOCR reports | of which `tmclebanon` | Fatal share of casualty crashes |
|---|---|---|---|
| 2016 | 3,132 | 2,298 | 10.2% |
| 2017 | 3,805 | 3,013 | 8.6% |
| 2018 | 4,300 | 3,790 | 6.9% |
| 2019 | 3,791 | 3,609 | 7.9% |
| 2020 | 2,461 | 2,290 | 9.9% |
| 2021 | 1,233 | 1,052 | 13.6% |
| 2022 | 576 | 392 | 19.6% |
| 2023 | 300 | 170 | 20.1% |
| 2024 (to July) | 715 | 265 | 12.0% |

Reports fall about tenfold between 2018 and 2023, and the crashes that still get posted are
more often fatal. Both are reporting changes (COVID-19 lockdowns, the economic crisis, the
2021 fuel shortage, fewer posts by the traffic-management account), not roads becoming ten
times safer.

**Design.** 2020 is left out of training and scoring; its counts still feed the lag
features of early 2021. Both models get a `reporting_regime` flag (1 from 2021 on), the
risk model also gets national reports over the past 13 weeks, and training weights give
2016-2019 and 2021-2024 equal total weight. Every variant is trained up to mid-July 2023
and scored on the same held-out year, **17 July 2023 to 21 July 2024** (1,378 caza-weeks;
727 casualty crashes, 13.2% fatal). The year windows live in `configs/model.yaml`, and
every training script takes `--window`.

| Training data | Risk: deviance | Risk: MAE | Risk: PR-AUC | Severity: PR-AUC | Severity: Brier | Severity: mean predicted fatal |
|---|---|---|---|---|---|---|
| 2016-2018 (the earlier served models) | 1.377 | 0.795 | 0.655 | 0.245 | 0.1131 | 7.7% |
| 2016-2019 | 1.368 | 0.782 | 0.659 | 0.218 | 0.1138 | 8.0% |
| 2016-2019 + 2021 to Jul 2023, flag and balanced weights (**served**) | 1.369 | 0.674 | 0.704 | 0.340 | 0.1013 | 12.9% |
| the same with 2021 also left out | 1.294 | 0.664 | 0.693 | 0.370 | 0.1001 | 17.4% |
| 2021 to Jul 2023 only | 1.273 | 0.629 | 0.728 | 0.384 | 0.0979 | 11.6% |

* **Severity gains clearly.** Against the 2016-2018 model, PR-AUC rises from 0.245 to
  0.340 (95% paired bootstrap interval of the change +0.055 to +0.148), ROC-AUC from 0.642
  to 0.765, and Brier falls (interval -0.017 to -0.007). The old model predicts 7.7% fatal
  on average where 13.2% were fatal; the new one predicts 12.9%. Logistic regression stays
  ahead of gradient boosting on this window (PR-AUC 0.340 vs 0.207).
* **Weekly counts gain within noise.** The served model's deviance is 1.369 against 1.377
  (interval of the change -0.119 to +0.099). MAE, PR-AUC and Brier improve. The plain
  mean of the last 4 weeks has the lowest MAE (0.554), because posting picked up from
  October 2023 faster than the quiet 2021-2023 years suggest: models that saw those years
  forecast 0.37 reports per caza-week against 0.67 observed.
* **The most recent years predict the most recent year best.** Models trained on 2021 to
  July 2023 alone score best in both tasks (risk deviance 1.273, interval of the change
  against the old model -0.218 to +0.008; severity PR-AUC 0.384). This is further evidence
  that reporting changed. The served model keeps 2016-2019 because it holds eight times
  more caza-weeks and every season and district many times over; the balanced weights move
  it most of the way toward the recent pattern.
* **Small test year.** 1,378 caza-weeks and 727 crashes, so the intervals matter more than
  the point values.

Analytics, the ambulance study and the regional hold-out stay on 2016-2019, where
reporting is stable.

---

## 6. The platform

All three products run in one open-source platform (see
`docs/getting_started_windows.md` and `docs/api.md`):

* **Versioned model store.** `pipelines/export_models.py` and `optimize_response.py` write
  `models/{risk,severity,analytics,response}/`. Each folder has a `metadata.json` with a
  version (`date-gitcommit`), training window, test metrics and raw-data checksums.
* **API (FastAPI).** It has 13 endpoints: `/risk-map`, `/predict/risk`,
  `/predict/severity`, `/districts`, `/explain/*`, `/dispatch/plans`, `/dispatch/simulate`
  and `/models`.
  * Requests and responses use typed schemas.
  * Errors are explicit: 404 for weeks outside the data, 422 for invalid input, and 503
    with the fix when a model is missing.
* **Served models.** The risk and severity models in the app use the extended window
  (Section 5.5); `export_models.py --window classic` rebuilds the 2016-2019 ones.
* **Dashboard (Streamlit).** It has eight pages: a command map, a data assistant ("Ask
  RoadGuard"), the weekly risk map with each district's history, hot spots and roads, a
  model explainer with a crash-severity what-if, a dispatch replay, ambulance coverage
  with a traffic slider and simulation, and model cards. Every page carries the data
  caveats.
* **Quality.** 92 unit tests run against toy artifacts built from random numbers and, where
  the files exist, against the real models (74 need no data); a PostGIS schema test runs
  against a live database; continuous integration runs on every change; ruff keeps the
  code clean.

<p class="pair"><img src="images/dashboard/risk.png" alt="Dashboard: risk forecast"> <img src="images/dashboard/response.png" alt="Dashboard: ambulance coverage"></p>

---

## 7. Discussion

**Can the approach identify high-risk areas?** Yes, at district level, and the two kinds
of risk point to different places:

* Weekly forecasts rank districts reliably out of sample.
* Hot-spot analysis separates where crashes are frequent (Greater Beirut) from where they
  are deadly (Bekaa, Hermel, Akkar).
* Road segments remain out of reach with the open data. The limit is location precision,
  not modelling.

**Do environmental and traffic features help?** Not for a weekly forecast that could be
deployed.

* A district's own reporting history explains almost all of the predictable variation.
* Weather helps only within the same week, and only by about 1%.
* Traffic speeds from a probe app add nothing.

This answers the project hypothesis, under temporal and regional hold-out: richer features
did not beat a well-specified count model at this resolution. The likely reason is that
weekly district counts mostly reflect slow-moving exposure and reporting habits, which the
count history already captures.

**Can it improve emergency-response decisions?** The location models show large potential
gains. Even under heavy congestion, better siting of the same number of bases outperforms
the current mapped layout. This is the most actionable result, and it does not depend on
the weakest data: it needs the road network and the station list, not crash points. It is
also the result most sensitive to the incomplete station list, which is why it is framed
as a pilot question, not a recommendation.

**Severity.** The model ranks fatal crashes modestly but honestly, with good calibration.
Its value is in explanation and planning, not individual triage:

* Pedestrian and truck-motorcycle crashes are deadlier.
* Early-morning crashes are deadlier.
* The rural periphery is deadlier.

---

## 8. Limitations

* **Reported, not actual, crashes.** LOCR is crowd-sourced from news and traffic-alert
  accounts. It is biased toward visible, urban, daytime crashes, and it records about 55%
  of the deaths ISF counted. Every model describes reported crashes.
* **District level only.** There are no crash coordinates or road ids, so there is no
  segment-level risk and no road-specific advice.
* **Mostly 2016-2019.** The stable LOCR window ends in 2019. The extended models add 2021
  to mid-2024, but far fewer crashes were posted then, so those years carry less
  information and reflect a different reporting pattern. The economic crisis, COVID-19
  and the 2024 conflict have changed travel, roads and emergency services. Analytics and
  the ambulance study describe 2016-2019 and need recalibration before any current use.
* **Post time, not crash time.** Hour features are accurate to within 1-3 hours.
* **Source effects.** Severity labels depend on what each account writes. The source is a
  model feature, so its terms reflect reporting, not danger.
* **Exposure.** No traffic volume exists, so rates use road length. A district with heavy
  traffic on few roads looks riskier per kilometre than it is per trip.
* **Rate denominator.** District rates divide by four years, but the panel starts in April
  2016 (3.75 years). Absolute rates are therefore about 6% low. Rankings, hot spots and
  correlations are unaffected.
* **Station gaps.** OSM maps 32 of the real stations; the Lebanese Red Cross alone reports
  47 EMS centres. The response gains are upper bounds over the mapped network.
* **Drive times.** Speeds are fixed by road class, and the congestion test is uniform. One
  ambulance per base is assumed. Crash calls are only part of the real EMS workload.
* **Correlation, not cause.** Rate ratios and SHAP values describe the models and the data,
  not causal effects of roads, hours or districts.
* **Small spatial sample.** With 26 districts, Gi* results at 90% are tentative, and
  cross-district correlations rest on 26 points.

---

## 9. Future work

In order of expected value:

1. **Official, located crash records.** ISF or municipal records with coordinates or road
   names, from 2019 onward. These would allow segment-level risk, a current model and a
   check on LOCR's biases. Requests to the data holders are being prepared.
2. **The real station network and call logs.** The Lebanese Red Cross and Civil Defence
   station lists, and anonymised call times and locations. These would let the response
   study start from the real layout and the real workload.
3. **Text-to-road matching.** 68% of LOCR texts name a road, bridge, tunnel or roundabout.
   Matching those names to OSM would give a segment-level subset for hot-spot work.
4. **Prospective evaluation.** Run the weekly forecasts in shadow mode during a pilot and
   score them week by week against what is recorded.
5. **Richer severity outcomes.** An ordinal outcome (none, minor, serious, fatal) where a
   source records it, and per-source calibration.
6. **Time-dependent travel times.** Traffic by hour from a routing provider or Tari'ak,
   and more than one unit per base, sized from call logs.
7. **Equity of coverage.** Report coverage by governorate and by rural vs urban areas, so
   that optimisation does not trade remote areas for dense ones.

---

## 10. Reproducibility

Everything is rebuilt from raw downloads with the pipelines in `pipelines/`, in the order
given in `docs/getting_started_windows.md`:

```
python pipelines/profile_locr.py
python pipelines/build_district_week.py
python pipelines/train_risk_baselines.py --window classic
python pipelines/train_risk_baselines.py
python pipelines/build_context_features.py
python pipelines/train_risk_context.py
python pipelines/evaluate_spatial_holdout.py
python pipelines/train_severity.py --window classic
python pipelines/train_severity.py
python pipelines/compare_windows.py
python pipelines/analytics_districts.py
python pipelines/optimize_response.py
python pipelines/export_models.py --window classic
python pipelines/report_figures.py
python pipelines/export_models.py
```

The commands with `--window classic` give the 2016-2019 results of Sections 5.1-5.2; the
others give the extended window of Section 5.5. `report_figures.py` draws the 2019 forecast
figure only from the classic risk model, so it runs before the final `export_models.py`
puts the extended models back in place for the app.

* **Determinism:** random seeds are fixed (bootstrap, permutations, simulation).
* **Models:** each artifact's `metadata.json` names the commit and raw-file checksums it
  came from.
* **Raw data:** downloads are refused if a file already exists, so earlier inputs cannot
  be replaced silently.
* **Tests:** `python -m pytest -m "not integration"` runs the automated checks.

---

## 11. References

**Data**

* Ghandour, A. J., et al. (2020). Analyzing factors associated with
  fatal road crashes: A machine learning approach. *International Journal of
  Environmental Research and Public Health*, 17(11), 4111.
  https://doi.org/10.3390/ijerph17114111
* Ghandour, A. J., et al. (2020). Allometric scaling of road accidents using social media
  crowd-sourced data. *Physica A*, 545, 123534.
  https://doi.org/10.1016/j.physa.2019.123534 (LOCR dataset:
  https://github.com/geoaigroup/locr-public)
* Muñoz-Sabater, J., et al. (2021). ERA5-Land: A state-of-the-art global reanalysis
  dataset for land applications. *Earth System Science Data*, 13, 4349-4383.
* OpenStreetMap contributors (2016, 2026). Lebanon extracts via Geofabrik. ODbL.
* Tari'ak Lebanon Traffic Dataset, tari2ak.com (Hugging Face
  `tari2ak/lebanon-traffic-dataset`). ODbL.
* Central Administration of Statistics, Lebanon. Car accidents 2007-2019 (ISF data), Open
  Data Lebanon.
* geoBoundaries. Lebanon ADM2 boundaries. https://www.geoboundaries.org

**Methods**

* Cameron, A. C., & Trivedi, P. K. (2013). *Regression Analysis of Count Data* (2nd ed.).
  Cambridge University Press.
* Church, R., & ReVelle, C. (1974). The maximal covering location problem. *Papers of the
  Regional Science Association*, 32(1), 101-118.
* Getis, A., & Ord, J. K. (1992). The analysis of spatial association by use of distance
  statistics. *Geographical Analysis*, 24(3), 189-206.
* Hakimi, S. L. (1964). Optimum locations of switching centers and the absolute centers
  and medians of a graph. *Operations Research*, 12(3), 450-459.
* Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model
  predictions. *Advances in Neural Information Processing Systems*, 30.
* Marshall, R. J. (1991). Mapping disease and mortality rates using empirical Bayes
  estimators. *Journal of the Royal Statistical Society, Series C*, 40(2), 283-294.
* Ord, J. K., & Getis, A. (1995). Local spatial autocorrelation statistics: Distributional
  issues and an application. *Geographical Analysis*, 27(4), 286-306.
* Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than
  the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLoS ONE*,
  10(3), e0118432.
* Teitz, M. B., & Bart, P. (1968). Heuristic methods for estimating the generalized vertex
  median of a weighted graph. *Operations Research*, 16(5), 955-961.
