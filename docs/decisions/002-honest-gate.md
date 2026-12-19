# ADR 002: Honest review ranking gate

Status: provisional decision, documented before Entry 2 holdout evaluation.

The unchanged Entry 1 model ranks reviews for a weekly support queue of 300.
Prior Entry 1 results suggest an average weekly precision of about 0.88, with
an unhappy-review base rate near 0.16. The proposed minimum is precision@300
of 0.80 (roughly 240 unhappy reviews in a full 300-review queue).

ROC AUC describes discrimination over all thresholds, and average precision
summarises the entire ranking against the prevalence baseline. Neither directly
expresses the expected useful work in the team's limited queue.
Recall@300 is reported because high precision alone may leave many unhappy
reviews unanswered. The gate uses mean weekly precision rather than selecting
a threshold to maximise the held-out results.

The original temporal split is the frozen evaluation policy. A matched-size
random split is a diagnostic only, never a release gate. The alternative model
uses reviews from 2011 onward instead of 2010 onward, keeping the validation
and holdout dates and model selection method unchanged. This tests the tradeoff
between a more recent training distribution and longer historical coverage,
not a search for a passing threshold.

Uncertainty will be estimated by resampling whole weeks with replacement.
Before moving champion, compare the results, the baseline and both intervals,
and record your decision. If the gate fails, record the result honestly.
