import importlib.util

mods = {
    "pandas": "pandas",
    "numpy": "numpy",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "statsmodels": "statsmodels",
    "sklearn": "scikit-learn",
    "reportlab": "reportlab",
    "pptx": "python-pptx",
    "tqdm": "tqdm",
    "packaging": "packaging",
}

missing = [pip for imp, pip in mods.items() if importlib.util.find_spec(imp) is None]
print(" ".join(missing))
