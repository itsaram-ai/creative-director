# Human labels for judge agreement

`python -m evals.judge_agreement export` writes `to_label.csv` here: one row
per golden brief (standard and hard), with the pipeline's draft.

To label, copy it to `labels.csv` and, for each row, fill in:

- `human_relevance`, `human_hook_strength`, `human_audience_fit`,
  `human_groundedness`: 1-5, using the same rubric as `prompts/critic_v1.md`
- `human_verdict`: `pass` or `revise` (pass only if every score is at least 3
  and their mean is at least 3.5)
- `notes`: optional

Label blind: don't look at the critic's scores first. About 30 rows is
enough for a first kappa; label in one sitting so the bar stays the same.

Then run `python -m evals.judge_agreement score`. Commit `labels.csv` so the
result can be reproduced.
