# RoadGuard AI: pilot proposal

**For the Lebanese Red Cross EMS, Civil Defence, or a municipality or union of
municipalities** · Mohmad Ali · December 2026

## The problem

Lebanon has no shared, located record of road crashes. Planners can't easily see:

* where crashes are frequent
* where they are deadly
* whether ambulances wait in the right places

Official figures are national monthly totals and undercount deaths.

## What RoadGuard already does

RoadGuard AI is an open-source research platform, built and tested on public data from
2016-2019, with the risk and severity models extended to July 2024 (crash reports from
LOCR, ISF totals, OpenStreetMap, ERA5-Land weather). It answers three separate questions:

| Tool | What it shows | Result on held-out data |
|---|---|---|
| **Weekly risk map** | Expected crash reports for each of the 26 districts next week, with a range | 7% better than each district's historical average on 2019 (Poisson deviance). About level with that average when a whole region is left out of training (Beirut excepted). |
| **Crash severity** | Probability that a casualty crash is fatal, and why | Ranks fatal crashes at 2.5 times chance (PR-AUC 0.20 vs 0.08), well calibrated. On the latest year (Jul 2023 - Jul 2024): PR-AUC 0.34 vs 0.13 by chance. Pedestrian and truck-motorcycle crashes, early-morning hours, and the Bekaa and North are the main risk factors. |
| **Ambulance coverage** | Drive-time coverage of crash demand from current and alternative base layouts, plus a dispatch simulation | Moving the 31 bases mapped in OpenStreetMap could raise demand within 15 minutes from 68% to 93%. With traffic 30% slower: from 56% to 87%. |

It runs as a web dashboard and an API on an ordinary laptop or a small server. There are
no licence fees.

<img src="images/dashboard/response.png" alt="Ambulance coverage page" width="100%">

## Why a pilot is needed

The results above come from public data with known gaps:

* **The station list is incomplete.** OpenStreetMap shows 32 stations; the Lebanese Red
  Cross alone reports 47 EMS centres.
* **Crash reports are coarse.** They come from social media and are located only to a
  village or neighbourhood. After 2019 far fewer crashes are posted, so recent years rest
  on thin data.

Before any of this informs a real decision, it must be recomputed on your data and
checked against your experience.

## Proposed pilot (12 weeks)

| Weeks | Step | Output |
|---|---|---|
| 1-2 | Agree scope and a data-sharing note; receive the station list and anonymised data | Signed note; data inventory |
| 3-5 | Rebuild the models on your data: current stations, call volumes, recent years | Recalibrated risk map and coverage study |
| 6-10 | Shadow mode: weekly risk maps and coverage reports beside normal operations, with no change to dispatch | Weekly briefings; forecast accuracy tracked each week |
| 11-12 | Joint review with your operations staff | Pilot report: what held up, what didn't, recommended next steps |

## What we would need from you

* **Red Cross or Civil Defence:**
  * the list of stations with coordinates and the number of ambulances at each
  * anonymised call records for 2022 onward: date and time, approximate location (village
    or road), call type, and dispatch, arrival and hospital times
* **A municipality:**
  * crash records or police reports with location, for its area
  * the local road network changes since 2019
* A contact person for about two hours a week, and access for 2-3 operations staff to
  review results.

**No names, phone numbers, medical details or other personal data are needed.** Data stay
on a machine you control. Raw files are checksummed and never altered. Results are shared
only with your agreement, and the work follows Lebanese personal-data law (Law No. 81 of
2018).

## What you would get

* A coverage study of your real station network:
  * which areas are beyond 8 and 15 minutes
  * where one moved or added base gains the most
  * how much congestion costs
* A weekly district risk map for planning patrols, awareness campaigns or standby units.
* A severity profile of crashes in your area, to target prevention (for example pedestrian
  or motorcycle-truck crashes).
* The full platform and its source code, which your team can keep running after the
  pilot.

## How we would judge success

* **Coverage.** The coverage computed for your real stations matches what your staff
  know, and the simulated response times are close to the logged ones.
* **Forecasts.** Weekly forecasts beat each district's historical average during the
  shadow weeks.
* **Usefulness.** Operations staff find at least one result useful for a real planning
  decision.

## Limits we will state up front

* RoadGuard supports planning; it does not dispatch ambulances or predict individual
  crashes.
* Results are only as complete as the data behind them.
* A recommendation to move a base needs your operational judgement.

**Contact:** Mohmad Ali · [email] · Source code and full report available on request
(`docs/final_report.md`).
