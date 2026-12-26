import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from debtmodel import data, ranges
data.download(refresh="--refresh" in sys.argv)
p = data.build_panel(); p.to_csv(data.PANEL, index=False, float_format="%.8g")
print(p.groupby("iso")[["debt", "balance", "eff_rate", "fx_share"]].count())

ranges.download(refresh="--refresh" in sys.argv)
e = ranges.build_errors(); e.to_csv(ranges.ERRORS, index=False, float_format="%.5g")
print(e.groupby("edition").iso.nunique())

from debtmodel import crisis_data
crisis_data.download(refresh="--refresh" in sys.argv)
c = crisis_data.build(); c.to_csv(crisis_data.PANEL, index=False, float_format="%.5g")
print(f"crisis panel: {c.iso.nunique()} countries, {c.start.sum()} crisis starts")
