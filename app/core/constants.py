FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

# Strict, realistic input ranges (same as the original Flask project).
RANGES: dict[str, tuple[float, float]] = {
    "N": (0, 140),
    "P": (5, 145),
    "K": (5, 205),
    "temperature": (8.0, 43.0),
    "humidity": (20.0, 100.0),
    "ph": (3.5, 9.5),
    "rainfall": (20.0, 300.0),
}

UNITS = {"N": "kg/ha", "P": "kg/ha", "K": "kg/ha", "temperature": "°C",
         "humidity": "%", "ph": "", "rainfall": "mm"}

MODEL_NAMES = ["real", "synthetic", "hybrid"]
INT_FEATURES = ["N", "P", "K"]
