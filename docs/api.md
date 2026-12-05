# API

Run: `make api`, then open http://localhost:8000/docs.

| Method | Path | Status |
|---|---|---|
| GET | /health | live: version and disclaimer |
| GET | /sources | live: data source registry |
| GET | /roads | 501, Phase 2 |
| GET | /risk-map | 501, Phase 3 |
| POST | /predict/risk | 501, Phase 3 |
| POST | /predict/severity | 501, Phase 3 |
| POST | /explain | 501, Phase 4 |
| POST | /dispatch/simulate | 501, Phase 5 |
| GET | /models | 501, Phase 5 |

`/metrics` (Prometheus) arrives with monitoring in Phase 5.
