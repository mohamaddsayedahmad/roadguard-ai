# Limitations (living document)

- **No official event-level accident records yet.** LOCR is crowd-sourced from social media.
  Coverage is uneven and biased toward visible, urban, daytime crashes.
- **Coarse locations.** LOCR posts are not geotagged. Segment-level claims need evidence that
  locations are precise enough.
- **Under-reporting.** WHO estimates 544 road deaths in 2021 against 378 reported. Any source
  undercounts; model outputs describe *reported* accidents.
- **Traffic data ends in 2019.** Tari'ak covers 2014/15 to Oct 2019, before the 2019 crisis,
  COVID and the 2024 conflict changed travel patterns.
- **CAS data are national aggregates.** They validate trends; they cannot train segment models.
- **Dispatch results are simulations.** They are not measured Lebanese emergency-service performance.
- **SHAP explains the model, not causes.**

## What this means for the app (as built)

- **District level, not road segments.** LOCR gives a named place and its caza for each
  report, not a crash point or road, so Task A forecasts crash reports per caza per week.
  The maps colour whole districts; they do not say which road is dangerous.
- **2016-2019 only.** The stable LOCR window ends in 2019, and Lebanon's roads, traffic and
  emergency services changed a lot after it. Forecasts for 2019 are honest out-of-sample
  tests, not forecasts of today.
- **Severity is fatal vs injury among reported casualty crashes.** About 8% are fatal. The
  model ranks crashes better than chance (PR-AUC 0.20 against 0.08) but is far from a
  triage tool. What-if results show how the model responds, not what would happen.
- **Ambulance bases come from OpenStreetMap.** OSM maps 31 bases; the Lebanese Red Cross
  says it runs 47 centres. Drive times use fixed speeds by road class with a traffic
  slider, not measured travel times.
