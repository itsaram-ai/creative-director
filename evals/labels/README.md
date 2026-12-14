# Human labels for judge agreement

`python -m evals.judge_agreement export` (works locally on your subscription
after `claude login`) writes `to_label.csv` here: one row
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

## Easier route: no local setup

1. Add a repo secret (Settings, Secrets and variables, Actions):
   `CLAUDE_CODE_OAUTH_TOKEN`, the output of `claude setup-token`, to use your
   Claude subscription; or `ANTHROPIC_API_KEY` for API billing.
2. Actions tab, "Judge agreement", Run workflow, step `export`. Download the
   `to_label` artifact when it finishes.
3. Open `evals/labels/label.html` in a browser (double-click the file), load
   `to_label.csv`, and score each draft with the buttons or keys 1-5. Progress
   is saved in the browser. Click "Download labels.csv" at the end.
4. Commit the file as `evals/labels/labels.csv`, then run the workflow again
   with step `score`. Kappa and the bias probes appear in the run summary.

The page never shows the critic's scores, so the labels stay blind. The
labels have to be your own judgment: if someone (or a model) fills them in
for you, the kappa measures nothing.
