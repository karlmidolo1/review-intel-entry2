# Review Intelligence Model Card
Model: review-intel, version 1
Owner: Karl Midolo
Status: Coursework prototype; not approved for production.

## Intended use
Rank reviews for a weekly customer service queue of 300 replies
when star ratings are unavailable. Staff can override the ranking
and make the final decision. When ratings are available, use them
directly: star-based ranking achieved 100% precision on this dataset.

## Data and model
Amazon Fine Food Reviews, version 2. Positive means one or two stars.
There were 393,606 distinct reviews after deduplication. The remaining
157,784 reviews outside the selected samples were unused.

Training: 2010-01-01 to 2012-01-01 (100,000 sampled reviews).
Validation: 2012-01-02 to 2012-04-01 (41,440 reviews).
Holdout: 2012-04-02 to 2012-10-21 (94,382 reviews).

The classifier uses hashed text unigrams and bigrams, TF-IDF and
logistic SGD. Ratings are labels, not model inputs. Seed: 3217.

## Performance
- AUPRC: 0.8311
- Mean weekly precision@300: 88.11%
- 95% weekly bootstrap interval: 87.25% to 88.86%
- Random ranking precision baseline: 16.07%
- Mean weekly recall@300: 51.14%

The holdout contains 29 weeks, averaging 3,255 reviews per week
(range 2,561 to 4,163). Precision and recall are calculated for
each weekly queue, not one queue for the entire holdout.

## Limitations and safeguards
Sarcasm, unusual wording and language differences may affect ranking.
Subgroup performance has not been evaluated. Low-ranked unhappy
customers may wait longer; staff should check the remaining queue.

User IDs are hashed during deduplication and removed from the model
data. Raw review records remain local and are excluded from Git.
Commercial licensing and data-protection requirements must be
confirmed before deployment.

## Monitoring
Measure monthly text-length PSI using decile bins defined on
training data. Raise an alert above 0.05. Observed PSI reached 0.0229.
Warn when weekly precision falls below 85%; investigate retraining
below 80% for two consecutive weeks. Calculate precision once
labels become available. Route alerts to the responsible ML engineer.

## Rollback and operation
Registry: review-intel. Current champion: version 1.
Only an authorised ML engineer should change the alias.
To restore the demonstrated working version:

python -m review_intel.entry2 alias 1
python -m review_intel.entry2 smoke

If scoring fails, use star-based prioritisation when available,
otherwise use a manual queue. Empty or unsupported text should be
reviewed manually. Production latency has not yet been assessed.

## Traceability
Python 3.12, scikit-learn 1.5.2, MLflow 3.17.2.
Dependency lock: requirements.txt.
Training commit: 5aa8d7a
MLflow run: dea9a04f8b8749829ae8036ceb3d0d2a

Data and holdout SHA-256 fingerprints: config/config.yaml.
