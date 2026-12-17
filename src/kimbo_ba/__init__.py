"""kimbo_ba - pipeline for the Bachelor's thesis 'Unsupervised anomaly detection in building operational time series'.

AP1 (this version): bundle discovery, semantic roles, equipment units, cleaning, 15-minute grid,
valid unit-days, outdoor-temperature context and fault/alarm events.

Everything downstream (AP2-AP6) reads only the standard tables written by AP1:
    unit_catalog, unit_roles, unit_ts, unit_day, context_day, events
"""
