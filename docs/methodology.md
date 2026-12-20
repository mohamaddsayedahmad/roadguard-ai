# Methodology (Week 1 draft)

> This is the plan written before the data were profiled. What was actually done, and
> why it changed (district-week units, fatal vs injury severity, base location instead of
> unit-by-unit dispatch), is in the [final report](final_report.md).

## Three separate problems
| | Task A: risk forecasting | Task B: severity | Task C: dispatch |
|---|---|---|---|
| Question | How many accidents on unit *i* in window *t*? | P(severity = k given an accident, X) | Which unit and route for incident *j*? |
| Unit | road segment (or locality/caza if locations are coarse) | accident event | incident x unit |
| Target | count Y(i,t) or Z(i,t) = 1[Y > 0] | ordinal class | assignment x(a,j) in {0,1} |
| Data | events + network + weather + traffic | events with severity | network + stations (no accident data needed) |
| Baselines | historical mean; Poisson; NB | majority class; multinomial logit | nearest unit by straight-line distance |
| Metrics | MAE, RMSE, Poisson deviance; PR-AUC, Brier | macro F1, per-class recall | mean and P90 simulated response time, coverage |

These are never merged into one score.

## Hypothesis
A model with temporal, environmental and road-network features beats a historical-count
baseline under temporal and geographic hold-out. It may be false; the ablation (A to E in
`configs/features.yaml`) tests it.

## Decisions pending data profiling (Week 3 checkpoint)
1. **Spatial unit for Task A.** Segment-level only if enough LOCR events carry a location
   precise enough to snap to a road (rule of thumb: within 50 m of one segment). Else use
   locality or caza and say so.
2. **Time window.** Hourly only if timestamps carry the hour; otherwise daily or weekly.
3. **Exposure term.** No traffic volume exists. Candidates: segment length, Tari'ak sample
   density (2014/15 to Oct 2019 only), WorldPop population. Each is a proxy; document it.
4. **Reporting bias.** LOCR comes from social media; compare monthly LOCR counts with CAS
   totals for the overlapping years (2015-2019) before trusting spatial patterns.

## Leakage rules
- History features use only events strictly before the window start.
- Weather from ERA5 stands in for a forecast; state this, and run one experiment that
  drops same-window weather.
- Splits: temporal (train earlier, test later), geographic (hold out cazas), and both.
  No random record-level split for headline numbers.
