# Entry 2 workflow

Use Python 3.12. This extension leaves Entry 1's model training functions unchanged.

1. Install MLflow and Ruff and check the dependency resolver. Freeze a pip lock after installation.
2. Run `make freeze` once. The date and fingerprints are recorded in config/config.yaml.
3. Commit every new source/config file and the dependency lock before training.
4. In a separate terminal, launch the local tracking server:

   `mlflow server --host 127.0.0.1 --port 5000 --workers 1 --backend-store-uri sqlite:///artifacts/entry2/mlflow.db --artifacts-destination artifacts/entry2/mlartifacts`

5. Export `MLFLOW_TRACKING_URI=http://127.0.0.1:5000` and run `make compare`.
   Inspect artifacts/entry2/comparison.json and forward/drift.csv, drift.png.
6. Use `python -m review_intel.entry2 register RUN_ID` for each passing forward model.
   `python -m review_intel.entry2 alias VERSION` changes the champion.
   `python -m review_intel.entry2 smoke` resolves that alias and loads the concrete model.
   `python -m review_intel.entry2 show` lists versions, metrics and aliases.
7. Attach the revised model card: `python -m review_intel.entry2 card VERSION docs/model_card.md`.
8. Run `make ci`. GitHub Actions also executes this on every push or pull request.

The P@300 threshold is provisional until you confirm the decision in ADR 002.
Use a known-bad fingerprint on a separate test branch to demonstrate a genuine
validation failure. Never replace the frozen fingerprint on main to make tests pass.
Do not commit data, artifacts or credentials.
