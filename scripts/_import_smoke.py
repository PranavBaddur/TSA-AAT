import importlib
mods = [
    "aat",
    "aat.data",
    "aat.eda",
    "aat.stationarity",
    "aat.features",
    "aat.models",
    "aat.validation",
    "aat.metrics",
    "aat.pipeline",
    "aat.report",
]
for m in mods:
    importlib.import_module(m)
print("IMPORT_OK")
