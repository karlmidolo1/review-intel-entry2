# Review Intelligence Model Card
Model: review-intel, version 1

## Intended use
Rank customer reviews for a retailer's weekly queue of 300 replies.
Customer service staff make the final decision.

## Data
Amazon Fine Food Reviews. After deduplication, 393,606
distinct reviews remained. The model was trained on 100,000
reviews, validated on 41,440 and tested on a frozen holdout
of 94,382 reviews starting on 2 April 2012.

## Performance
- AUPRC: 0.8311
- Precision@300: 88.11%
- 95% bootstrap interval: 87.25% to 88.86%
- Random ranking precision baseline: 16.07%
- Recall@300: 51.14%

## Limitations
Star ratings of one or two are a proxy for unhappy customers.
The model uses review text only and may misunderstand sarcasm.
Its historical dataset may not represent a modern retailer.
It should not automatically reply to customers.

## Monitoring
Monitor text-length PSI alongside model performance.
Raise an alert if PSI exceeds 0.05. Investigate retraining
if weekly precision@300 falls below 80% for two consecutive weeks.

## Rollback
Only an authorised ML engineer should change the champion alias.
A replacement must pass the frozen performance gate.

## Traceability
Training commit: 5aa8d7a
MLflow run: dea9a04f8b8749829ae8036ceb3d0d2a
