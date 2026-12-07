"""CLI helper script to inspect dataset, train models, and run Experiments A-D."""
from __future__ import annotations

import argparse
import json
from backend.config import APPLIANCE_METADATA, MODELS_DIR, load_settings
from backend.database.database import init_db
from backend.dataset.dataset_report import generate_dataset_report
from backend.experiments.experiment_runner import run_experiments
from backend.models.model_factory import MODEL_REGISTRY


def main() -> None:
    parser = argparse.ArgumentParser(description="NeuroHome Experiment & Training CLI")
    parser.add_argument("--appliance", default="all", help="Appliance name or 'all'")
    parser.add_argument("--models", default="all", help="Comma-separated model names or 'all'")
    parser.add_argument("--epochs", type=int, default=10, help="Training epochs")
    parser.add_argument("--debug", action="store_true", help="Fast debug subset mode")
    parser.add_argument("--scan", action="store_true", help="Run full dataset inspection first")
    parser.add_argument("--skip-trained", action="store_true", help="Skip models already trained in non-debug PyTorch mode")
    args = parser.parse_args()

    init_db()
    settings = load_settings()

    if args.scan:
        rep = generate_dataset_report(verify_all_files=True)
        print(f"Dataset scanned: {rep['total_participants']} participants, {rep['valid_eeg_files']} valid EEG files")

    targets = list(APPLIANCE_METADATA.keys()) if args.appliance == "all" else [args.appliance]
    requested_models = list(MODEL_REGISTRY.keys()) if args.models == "all" else [m.strip() for m in args.models.split(",") if m.strip()]

    for app in targets:
        models_to_run = []
        for m in requested_models:
            meta_file = MODELS_DIR / f"{app}_{m}_meta.json"
            if args.skip_trained and not args.debug and meta_file.exists():
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                    if not meta.get("debug_mode", True) and str(meta.get("runtime_engine", "")).startswith("pytorch"):
                        print(f"Skipping already-trained PyTorch model: {app}/{m}", flush=True)
                        continue
                except Exception:
                    pass
            models_to_run.append(m)

        if not models_to_run:
            continue

        print(f"\n=== Running Experiments A-D for {app} (models={models_to_run}, debug={args.debug}, epochs={args.epochs}) ===", flush=True)
        out = run_experiments(
            appliance=app,
            settings=settings,
            models_to_run=models_to_run,
            epochs=args.epochs,
            debug_mode=args.debug,
        )
        for r in out["results"]:
            print(
                f"  [{r['model_name']}] engine={r['runtime_engine']} "
                f"cmd_acc={r['experiment_a_baseline']['accuracy']:.4f} "
                f"f1={r['experiment_a_baseline']['f1_score']:.4f} "
                f"avg_trials={r['experiment_c_dynamic_stopping']['average_trials']:.2f} "
                f"false_act={r['experiment_d_complete_neurohome']['false_actuation_rate']:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
