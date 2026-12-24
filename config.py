from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

KS_LIST = ["КС-15", "КС-16", "КС-17", "КС-19"]
TARGETS = ["P_in", "P_out"]
LAGS = [24, 48, 72, 168]