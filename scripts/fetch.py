import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from debtmodel import data
data.download(refresh="--refresh" in sys.argv)
p = data.build_panel(); p.to_csv(data.PANEL, index=False, float_format="%.8g")
print(p.groupby("iso")[["debt", "balance", "eff_rate", "fx_share"]].count())
