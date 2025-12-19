.PHONY: data train app clean_figs

VENV?=
PY?=$(VENV)python
PIP?=$(VENV)pip

REQ=requirements.txt
DATA=data/processed/modeling_table.parquet

install:
	$(PIP) install -r $(REQ)

data: $(DATA)
$(DATA):
	$(PY) scripts/build_processed_full.py

train:
	$(PY) scripts/train_from_processed.py

app:
	$(PY) -m streamlit run app/interactive_app.py

clean_figs:
	$(PY) - <<"PY"
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
fig_dir = Path("figures")
items = [
    ('pipeline_schematic.png','Pipeline schematic'),
    ('calibration_survival.png','Calibration survival'),
    ('calibration_allstar.png','Calibration All-Star'),
    ('calibration_mvp.png','Calibration MVP'),
    ('roc_curves.png','ROC curves'),
    ('dashboard_example_active.png','Dashboard active'),
    ('dashboard_example_retired.png','Dashboard retired'),
    ('analog_radar_example.png','Analog radar'),
    ('projection_curve_example.png','Projection curve')
]
fig_dir.mkdir(exist_ok=True)
for fn,title in items:
    path = fig_dir/fn
    x = np.linspace(0,1,100)
    plt.figure(figsize=(5,3))
    plt.plot(x, np.sin(6*np.pi*x)*(1-x)+0.5, label=title)
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
print("Placeholders regenerated.")
PY
