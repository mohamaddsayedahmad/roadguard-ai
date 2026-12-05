# Architecture

```mermaid
flowchart LR
  subgraph Sources
    LOCR[LOCR events]
    TAR[Tari'ak speeds]
    OSM[OSM Lebanon]
    WX[ERA5 / CAS weather]
    CAS[CAS national totals]
  end
  Sources --> RAW[(data/raw\nimmutable + SHA-256 manifest\nDVC)]
  RAW --> VAL[Validation and cleaning\nsrc/roadguard/ingestion, preprocessing]
  VAL --> DB[(PostgreSQL + PostGIS\nschema roadguard)]
  DB --> FE[Feature engineering\nleakage-safe]
  FE --> A[Task A risk]
  FE --> B[Task B severity]
  DB --> H[Hotspot analysis]
  DB --> C[Task C dispatch sim\nOSM graph]
  A & B & H --> MLF[MLflow registry]
  MLF --> API[FastAPI]
  C --> API
  API --> DASH[Streamlit dashboard]
  API --> AUD[(prediction_audit)]
```

Week 1 status: source registry, raw download with manifest, Tari'ak loader, PostGIS
schema, API skeleton (`/health`, `/sources`, planned endpoints return 501), dashboard
skeleton, CI. Everything else is planned.
