# Data

Nothing in this folder is committed except READMEs and `.gitkeep` files.

| Folder | Contents | Rule |
|---|---|---|
| raw/ | Files exactly as downloaded, one sub-folder per source | Immutable; checksums in `raw/MANIFEST.json`; track with DVC |
| interim/ | Cleaned, not yet joined | Reproducible from raw |
| processed/ | Model-ready tables | Reproducible from raw; **no synthetic rows** |
| external/ | Reference layers (admin boundaries, holidays) | Record source and licence |
| synthetic/ | Generated test data | Software tests only; never research evidence |

See `docs/data_inventory.md` for sources, licences and access steps.
