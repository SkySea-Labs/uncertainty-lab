# SkySea · Uncertainty Lab

**Can confidence calibration improve probability quality without improving a model's decisions? What happens after the data changes?**

A small, reproducible research exercise in confidence, calibration, distribution shift, and abstention. It uses **synthetic binary predictions**, five independent seeds, and Python's standard library. It needs no API key, GPU, downloaded dataset, or paid service.

This is a learning baseline, not evidence that a real AI system is safe. No neural model is trained here, and no research novelty is claimed. The useful work is learning to make claims that match an experiment.

## Run it

Use Python 3.10 or newer. From this repository's directory:

```bash
python3 run_experiment.py
python3 -m unittest discover -s tests -v
```

The default run takes a few seconds on a typical CPU. It writes small result files into `results/`; no packages need to be installed. On Windows, use `python` if that is the installed command.

Read the actual [experiment report](results/report.md), [per-seed measurements](results/metrics.csv), and [run metadata](results/metadata.json).

## Hypotheses, declared before interpreting results

1. Deliberately sharpening an already calibrated synthetic score will worsen probability quality without changing the predicted class.
2. A temperature fitted on a separate calibration sample will recover much of the original probability quality on held-out data from the same generator.
3. Calibration learned on that generator will not fully repair a change in the label-generating process.
4. Positive temperature scaling preserves confidence ordering in binary classification, so it cannot improve selective error at a fixed coverage. A fixed numerical confidence threshold can nevertheless retain a different number of examples.

The finite-sample ECE estimate need not improve on every seed. Examine the recorded values rather than rewriting a hypothesis after seeing them.

## Experimental design

For each of five seeds, make three independent samples with distinct SHA256-derived random-number streams:

| Split | Size | Use |
|---|---:|---|
| Calibration | 1,000 | Choose a temperature by minimizing binary negative log likelihood |
| In-distribution test | 4,000 | Evaluate once after fitting |
| Shifted test | 4,000 | Evaluate the same fitted temperature under changed label generation |

The fixed scoring function returns a logit `z ~ Normal(0, 2)` where 2 is the standard deviation. In the calibration and original test samples, labels follow `Bernoulli(sigmoid(z))`. The raw score is therefore calibrated in the population **by construction**.

In the shifted test sample, labels follow `Bernoulli(sigmoid(0.45*z - 0.8 + u))`, with independent `u ~ Normal(0, 1.4)`. The scoring function still sees only `z`. This makes the score less informative and changes the intercept. It is a deliberately designed concept shift, not a discovered real-world phenomenon.

Compare three scoring methods on identical examples:

| Method | Predicted positive-class probability | Purpose |
|---|---|---|
| Raw | `sigmoid(z)` | An analytically calibrated baseline on the original generator |
| Overconfident | `sigmoid(2.5*z)` | A controlled confidence distortion |
| Temperature scaled | `sigmoid(2.5*z/T)` | Fit `T > 0` using the calibration sample only |

The temperature search uses 201 log-spaced candidates from 0.25 to 8, plus 1. Its range and grid are fixed before test evaluation. Both test samples stay out of fitting. Do not tune a new method repeatedly against these same test seeds and call the resulting comparisons independent; introduce fresh seeds and a development split when extending the experiment.

## What the measurements mean

- **Accuracy:** fraction whose predicted class matches the label; a probability of 0.5 predicts class 1.
- **Brier score:** mean squared difference between predicted positive-class probability and the binary label. Lower is better.
- **Negative log likelihood (NLL):** binary log loss in natural-log units. Lower is better. The reporting function clips probabilities to `[1e-15, 1-1e-15]` for finite logs; fitting uses a stable logit-space formula.
- **Expected calibration error (ECE):** group top-label confidence `max(p, 1-p)` into ten equal-width bins on `[0,1]`. Average each occupied bin's absolute difference between mean confidence and accuracy, weighted by its count. The last bin includes 1. Binary confidences occupy only the upper half of this interval. ECE depends on binning and finite sample size; it is not a proof of calibration.
- **Coverage:** fraction of examples the system answers instead of abstaining.
- **Selective risk:** error rate among answered examples. We retain the highest-confidence examples at five predeclared coverages, rounding up the retained count and breaking ties by original row order.
- **Threshold behavior:** additionally report coverage and risk when answering only at confidence ≥0.9. Zero accepted examples have undefined risk, represented as a blank CSV value rather than zero.

Summaries report mean and sample standard deviation across independent seeds. The standard deviation is **not** a confidence interval. The report does not test statistical significance. The risk-coverage plot overlays the original and shifted data; all three methods have the same fixed-coverage curve because positive scaling preserves the ranking, aside from numerical saturation or exact ties.

## Files

```text
run_experiment.py                 Run, aggregate, and write results
src/uncertainty_lab/core.py       Generator, fitting, and metrics
tests/test_core.py               Metric boundaries and leakage/ranking checks
results/report.md                Readable measured results
results/metrics.csv              Every seed × split × method
results/summary.csv              Means and across-seed standard deviations
results/risk_coverage.csv        Selective error at predeclared coverages
results/calibration_bins.csv     Bin counts, confidence, and accuracy
results/metadata.json            Sizes, seeds, Python, source hashes, temperatures
results/risk_coverage.svg        Exact plot of the measured results
```

## Day 1 assignment

1. Run the experiment and tests.
2. Explain Brier score, calibration, coverage, and selective risk in your own words.
3. Read the results and write a 150-word note: what improved, what stayed unchanged, and what this experiment cannot establish.
4. Change one parameter in a separate commit, predict the result first, and compare it with the observation.
5. Commit the code, small result files, and your note. Describe this accurately as a synthetic baseline study.

Start your note with: **Question → prediction → method → observation → limitation → next experiment.**

## Next experiments

- **Day 2:** vary calibration-set size; use a fresh set of held-out seeds for conclusions.
- **Day 3:** vary the overconfidence multiplier; add an explicit underconfident baseline.
- **Day 4:** compare ECE estimates using 5, 10, 15, and 20 bins. Report instability rather than selecting the most flattering bin count.
- **Day 5:** sweep shift severity and separate intercept shift from unobserved noise.
- **Day 6:** add a naive constant-probability baseline and compare both accuracy and proper scoring rules.
- **Day 7:** write a compact research report with the strongest counterexample to your preferred interpretation.

Since you already have experience training models with PyTorch, treat this starter as a quick protocol check. Next, repeat the protocol on a small real classification dataset with a trained PyTorch baseline and fixed, disjoint training, validation, calibration, and final test splits. Use the validation split for architecture and training choices, the calibration split for temperature fitting, and the final test split only for the locked comparison. Document the dataset's license and provenance. Real tasks may require group-aware or time-based splits instead of random splits.

## Limits and responsible claims

This generator makes the calibration story unusually favorable and transparent. Its label shift is artificial. It does not model language generation, human preferences, adversaries, harmful outputs, deployment feedback, or all types of uncertainty. High confidence, low ECE, and strong average accuracy alone do not establish safety. Calibration does not reveal whether a task should be automated, and an abstention policy needs a meaningful human fallback in an actual application.

The starter implementation was drafted with ChatGPT assistance. Rerun it, inspect it, and record your own experimental decisions and findings before presenting the work as evidence of your skills.
