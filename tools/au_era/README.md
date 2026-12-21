# AU era picker prototype (phase 0)

Offline check of the era/family picker for Australian houses before it is wired into `buildings.plan()`.

    cd tools/au_era
    python3 fetch.py                 # Overture buildings + roads for the test suburbs into data/ (S3, not Azure)
    python3 validate.py               # all three sets (server/au_era.py itself)
    python3 validate.py hold          # 6 hold-out suburbs
    python3 validate.py blind         # 6 blind suburbs (expectations set before the first run)

Signals per house (neighbourhood medians within 120 m, own values at 25 %): footprint area, wall-to-wall gap to the
nearest building, street bend per km within 300 m, distance to the nearest centre scaled by its 1947 population
(small towns: distance barely counts). Each era band is a Gaussian centroid; the best score wins; the family
follows from band and state.
