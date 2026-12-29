# PATHOS: stress detection from wearable signals

Stress classification from physiological signals (WESAD) with a Streamlit dashboard. Research prototype, not a medical device.

## Setup

Requires Python 3.10 or newer.

```bash
git clone https://github.com/Rsign1279/projects-hardware-pathos.git
cd projects-hardware-pathos
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
streamlit run FINALAPP.py
jupyter notebook Pathos.ipynb
streamlit run Pathos_App.py
```

## Notes

- Request/download the WESAD dataset (https://archive.ics.uci.edu/dataset/465/wesad+wearable+stress+and+affect+detection) and place it in `WESAD/`.
- Run `Pathos.ipynb` to train and write `wesad_model.pkl` and `feature_names.pkl`.
- Then `streamlit run FINALAPP.py` (or `Pathos_App.py`). Live mode needs a serial sensor board.
- Not a medical device.

## Files

- `FINALAPP.py`
- `Pathos.ipynb`
- `Pathos_App.py`
- `utils/__init__.py`
- `utils/feature_extraction.py`
- `utils/inference.py`
- `utils/serial_parser.py`
