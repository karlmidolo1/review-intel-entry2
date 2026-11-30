# ARI3217 Task 16 — Entry 1 starter
Source: Amazon Fine Food Reviews, Kaggle SNAP (CC0), McAuley & Leskovec (2013). Model adapted from supplied notebook: identical date windows, seed, hashing, training-only TF-IDF, SGD logistic loss and validation alpha search. No new features. The label is a proxy (1–2 stars), not observed response need. User IDs pseudonymised with notebook salt; names dropped. Data and artifacts are local, not committed. Runtime dependencies are pinned to a stable Python 3.11/3.12-compatible stack, not the notebook's reported versions; compare the actual results rather than assuming exact reproduction. This starter is not the full semester project or verified Session 02 template.

## Run (from this directory)
```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
git init
git add .
git commit -m "Package given review triage model"
python -m pytest -q
python -m review_intel.train
python -m review_intel.batch
```
Training automatically attempts KaggleHub download. Alternatively download Reviews.csv from https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews and place it in data/raw/amazon_fine_food/Reviews.csv. Do not commit the dataset or artifacts. The batch CSV contains review text, for local use only. The prediction logs do not include review text or names.

## Container
```sh
docker build -t review-intel:entry1 .
docker image ls review-intel:entry1
docker run --rm -v "$PWD/artifacts:/app/artifacts" review-intel:entry1
```
Record image size and copy the measured metrics. The dashboard is a static local monitoring panel, not a live database dashboard. The container runs a batch; model and input are mounted from local artifacts. Fresh-clone rerun, commit, and comparison must be performed separately. The starter does not implement Postgres or a request-time endpoint; those are later/full project work unless your Session 02–04 materials require them now.
