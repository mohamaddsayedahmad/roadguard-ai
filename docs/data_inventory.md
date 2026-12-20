# Data inventory

Last checked: 2026-12-05. Every claim below was checked against the source page on that
date. Items marked **To verify** need a hands-on download, because the source does not
publish the detail. Machine-readable version: `configs/data.yaml`.

## Summary: what this means for the plan

| Question | Answer today |
|---|---|
| Do we have public, **event-level** Lebanese accident data? | **Probably yes, coarse.** LOCR publishes a dataset zip (about 22,000 social-media-derived events since 2015). Locations come from text, not GPS, and the schema is undocumented. |
| Can we do **segment-level** risk forecasting (Task A)? | **Not yet established.** It depends on how many LOCR events can be geocoded to a specific road. If most resolve only to a town or district, Task A must be reframed at district/locality level, or wait for ISF / Red Cross records. |
| Can we do **severity** prediction (Task B)? | **Possibly.** The 2020 LOCR paper used 8,482 events (Feb 2015 to Feb 2019) with a fatal / not-fatal label (about 5% fatal) and a three-level injury field. Confirm the public zip has these. |
| Can we build the **road network** and **dispatch** simulation (Task C)? | **Yes.** OSM is complete enough for routing; it does not depend on accident data. |
| Traffic features? | **Yes for 2014/15 to October 2019 only** (the publisher gives the start as both 2014-03-20 and 2015-03-20). Tari'ak has 6 million speed points map-matched to OSM ways. It ends in October 2019. |
| Weather? | **Yes.** ERA5-Land hourly at about 9 km covers every period; CAS station data are monthly only. |

**Week 3 checkpoint test:** after inspecting the LOCR zip, report the share of events with
(a) a timestamp to the hour, (b) a location finer than district, (c) a severity field. Those
three numbers decide the spatial unit and the time window of Task A.

## Sources

### P0. LOCR: Lebanese Observatory for Crashes on Road
- **Owner:** GEOAI group (Dr. Ali J. Ghandour), National Center for Remote Sensing, CNRS Lebanon.
- **Access:** Public download link in the repository README: `https://geogroup.ai/project/locr/locr-dataset.zip`. No request form.
- **License:** Repository is GPL-3.0. No separate data license is stated. The README asks users to cite:
  1. Ghandour et al., "Analyzing Factors Associated with Fatal Road Crashes: A Machine Learning Approach", *IJERPH* 17(11), 2020. doi:10.3390/ijerph17114111
  2. Ghandour et al., "Allometric Scaling of Road Accidents using Social Media Crowd-sourced Data", *Physica A* 545, 2020. doi:10.1016/j.physa.2019.123534
- **Coverage:** 2015 onward. About 22,000 events from about 80,000 tweets and 30,000 posts as of May 2023 (project slides). A 2022 trend report exists.
- **Fields (from papers, not from the zip):** date, hour, day of week, crash type (vehicle-vehicle, vehicle-pedestrian, vehicle-motorcycle, vehicle-barrier, ...), injured count, fatalities, injury severity (none / minor / serious), road type (from OSM), location text.
- **Known limitations:** Social-media reporting bias toward urban, high-visibility crashes. Posts are not geotagged, so location precision is coarse; the project says fine-grained data is "not an objective". The 2020 paper reduced location to 10 K-means clusters. Possible duplicates across platforms.
- **To verify:** zip contents and schema, coordinate availability, last date, duplicate handling.
- **Next step:** download and profile the zip (Week 1 Day 5). In parallel, email the GEOAI group to ask about finer location fields and research collaboration.
- Links: [repo](https://github.com/geoaigroup/locr-public) · [project page](https://geogroup.ai/project/locr/) · [2022 report](https://geogroup.ai/project/locr/RoadCrashesReport2022.pdf) · [paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC7312085)

### P0. Tari'ak Lebanon Traffic Dataset
- **Owner:** Rami Khawandi, tari2ak.com.
- **Access:** Hugging Face `tari2ak/lebanon-traffic-dataset` is **gated**: log in, accept the conditions and share contact information. Same data is in GitHub `ramikay/lebanon-traffic-dataset` (Git LFS).
- **License:** ODbL-1.0. Attribute tari2ak.com. A public database derived from it must also be ODbL (share-alike).
- **Size:** about 554 MB; 6,006,041 points from 17,274 smartphones.
- **Period:** ends 2019-10-17. Start is stated as both 2014-03-20 and 2015-03-20; **to verify** from the data.
- **Schema:** see `docs/data_dictionary.md`. Velocity is m/s; coordinate is (lon, lat); time is Asia/Beirut; street is an OSM way id.
- **Limitations:** app users are not a random sample of traffic; no data after 2019; OSM way ids from 2019 may no longer exist in today's OSM (match by geometry as a fallback).

### P0. OpenStreetMap Lebanon
- **Access:** Geofabrik extract, `https://download.geofabrik.de/asia/lebanon-latest.osm.pbf`, updated daily. Or OSMnx via Overpass for smaller areas.
- **License:** ODbL-1.0, "(c) OpenStreetMap contributors".
- **Use:** road segments, highway class, `maxspeed` (sparse), intersections, network graph for routing, `amenity=hospital` / `emergency=ambulance_station` as a first station list.
- **Rule:** pin the snapshot date (`osm_snapshot` column) so results are reproducible.

### P1. CAS Car Accidents 2007-2019 (Open Data Lebanon)
- **Publisher:** Central Administration of Statistics, listed on Open Data Lebanon (published April 2020).
- **Content:** national monthly and yearly totals of accidents, injuries and fatalities. **Aggregates, not records.** Loads into `accident_aggregates`, never `accidents`.
- **License:** not stated. Attribute CAS.
- **Access note:** the direct storage link returned "access denied" from a script on 2026-12-05. Download through the page: <https://www.opendatalebanon.org/ar/data/car-accidents>.
- **Use:** long-run national trends, seasonality, and checking whether LOCR counts track official totals.

### P1. CAS Weather statistics (Open Data Lebanon)
- Monthly/yearly per station for Beirut airport, Beirut Golf, Zahle and Tripoli; temperature, rain, humidity, wind. Years shown as both 1998-2016 and 1996-2018. Too coarse for event-level features; useful to validate ERA5.
- <https://www.opendatalebanon.org/ar/data/weather>

### P1. ERA5-Land hourly (Copernicus)
- 0.1 degree (about 9 km), hourly, 1950 to about 5 days ago. Needs a free CDS account, accepting the licence on the dataset page, and an API key (`CDSAPI_KEY`).
- Licence: Copernicus licence, CC-BY 4.0 on the current CDS (**confirm** on the dataset page when you accept it).
- Leakage note: ERA5 is a reanalysis. For true forecasting experiments it stands in for a weather forecast; say so in the paper.

### P1. WHO Global Status Report on Road Safety 2023, Lebanon profile
- 378 reported deaths in 2021 vs WHO estimate 544 (95% CI 471-617). Use as national context and as evidence of under-reporting. [profile PDF](https://cdn.who.int/media/docs/default-source/country-profiles/road-safety/road-safety-2023-lbn.pdf)

### Other Lebanese sources found
- Save the Children, *Determining the Causes of Child Road Deaths and Injuries in Lebanon* (2015-2017 data), PDF on Open Data Lebanon. Context only.
- Hospital-based road traffic injury surveillance pilot in Bekaa (1,576 cases, 2013-2015), *Scientific Reports* 2024. Context for severity; data not public.
- AUB ScholarWorks: *Road Accidents in Lebanon from 1996-2015* thesis. Literature review.

### P2. Planned
- **Emergency stations:** OSM tags first, then verify with Lebanese Red Cross and Civil Defense.
- **Population exposure:** WorldPop (CC BY 4.0).
- **Partners for event-level records:** ISF, Lebanese Red Cross, CNRS, municipalities, universities (see blueprint 3.4).

## Licensing consequences
- OSM and Tari'ak are ODbL. If the project publishes a processed database built from them,
  that database must be ODbL too. Code stays MIT.
- LOCR: cite both papers; ask the authors before redistributing their records.
- Never commit any raw file to Git. DVC tracks files; `data/raw/MANIFEST.json` stores checksums.
