# NeuroHome

**Title:** An Agentic, Risk-Aware EEG-Based Smart Home Appliance Control System Using Confidence Gating and Dynamic Stopping.

> **Research & Safety Disclaimer:** NeuroHome is a software-only academic research prototype operating on offline EEG dataset replay (`.mat` files). It never connects to physical appliances, electrical circuits, or real door locks, and is not intended for clinical or real-home deployment.

---

## Project Structure

```text
Neurohome1/
├── Home-Appliance-Control-Dataset-main/   # Original extracted EEG dataset (unchanged)
├── backend/
│   ├── main.py                            # FastAPI entry point
│   ├── config.py                          # Configurable settings & paradigm metadata
│   ├── requirements.txt
│   ├── api/routes.py                      # REST API endpoints
│   ├── dataset/                           # Dataset scanner, .mat loader, inspector, report
│   ├── preprocessing/                     # Bandpass, notch, downsample, artifact handling, epoching, norm
│   ├── models/                            # EEGNet, ShallowConvNet, EEG-Conformer, CNN+BiLSTM, CNN+BiLSTM+Attention
│   ├── training/                          # Trainer, evaluator, calibration, metrics, model manager
│   ├── prediction/                        # Inference, confidence gating, dynamic stopping
│   ├── safety/                            # Independent deterministic risk engine & safety validator
│   ├── agent/                             # Tool-using NeuroHome Agent Orchestrator & SQLite memory
│   ├── simulator/                         # Software-only 5-appliance smart home simulator
│   ├── experiments/                       # Experiments A, B, C, D runner & metrics
│   ├── tests/                             # End-to-end verification tests
│   └── results/                           # Exported CSV & JSON outputs
├── frontend/                              # React + Vite + TypeScript UI
├── models/                                # Saved trained weights & preprocessing configs
├── database/                              # SQLite database (neurohome.db) & runtime settings
├── scripts/                               # CLI experiment runner
├── run_backend.bat
├── run_frontend.bat
├── run_all.bat
├── .env.example
├── .gitignore
└── README.md
```

---

## Dataset Overview (`Home-Appliance-Control-Dataset-main`)

- **Total Participants:** 84 (10 Air Conditioner, 14 Bluetooth Speaker, 15 Door Lock, 15 Electric Light, 30 TV)
- **Sampling Frequency:** 500 Hz (downsampled to 125 Hz during preprocessing; `-200 ms` to `+600 ms` ERP epochs)
- **Channels:** 25 rows in AirConditioner (24 named 10-20 channels + 1 aux), 31 rows in BluetoothSpeaker, Doorlock, ElectricLight, and TV
- **Trigger Codes:** `11` (Block start), `1..6` (Stimulus flash; code between `11` and `12` marks target stimulus), `12` (Stimulation start), `13` (Block end)

---

## Installation & Startup

### Backend Prerequisites
- Python 3.10+
- Packages listed in `backend/requirements.txt` (`fastapi`, `uvicorn`, `numpy`, `scipy`, `scikit-learn`, `pandas`, `h5py`, `torch`)

### Frontend Prerequisites
- Node.js 18+ and npm
```cmd
cd frontend
npm install
```

### Start the Application
Run both servers via:
```cmd
run_all.bat
```
Or separately:
```cmd
run_backend.bat
run_frontend.bat
```

- **Frontend:** http://localhost:5173
- **Backend:** http://localhost:8000
- **API Docs:** http://localhost:8000/docs

---

## Running Dataset Scan, Training, and Experiments via CLI

```cmd
python -m scripts.run_experiments --scan --appliance Doorlock --epochs 8 --debug
python -m scripts.run_experiments --appliance all --epochs 10
```

Run the end-to-end verification suite:
```cmd
python -m backend.tests.test_neurohome
```
