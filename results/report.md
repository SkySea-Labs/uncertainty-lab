# Experiment report

Synthetic demonstration only. These results do not establish real-world model safety.

## Measured results

Means ± sample standard deviations across seeds; all values are fractions, except NLL (nats).

| Split | Method | Accuracy | Brier ↓ | ECE ↓ | NLL ↓ |
|---|---|---:|---:|---:|---:|
| id_test | raw | 0.7836 ± 0.0067 | 0.1478 ± 0.0034 | 0.0101 ± 0.0043 | 0.4530 ± 0.0089 |
| id_test | overconfident | 0.7836 ± 0.0067 | 0.1633 ± 0.0053 | 0.1106 ± 0.0057 | 0.5845 ± 0.0193 |
| id_test | temperature_scaled | 0.7836 ± 0.0067 | 0.1481 ± 0.0032 | 0.0165 ± 0.0078 | 0.4541 ± 0.0081 |
| shifted_test | raw | 0.6128 ± 0.0083 | 0.2645 ± 0.0062 | 0.1665 ± 0.0099 | 0.7946 ± 0.0221 |
| shifted_test | overconfident | 0.6128 ± 0.0083 | 0.3195 ± 0.0080 | 0.2825 ± 0.0106 | 1.4413 ± 0.0599 |
| shifted_test | temperature_scaled | 0.6128 ± 0.0083 | 0.2636 ± 0.0104 | 0.1636 ± 0.0216 | 0.7912 ± 0.0479 |

## What the design allows us to conclude

- For this binary classifier, a positive temperature changes probabilities while preserving the predicted class and confidence ordering (apart from numerical ties). Consequently, accuracy and fixed-coverage selective risk are unchanged.
- Compare raw and temperature-scaled Brier/ECE with the overconfident baseline above. Calibration uses its own sample; any improvement is measured on held-out examples.
- The shifted labels depend partly on an unobserved variable and a changed intercept. A temperature fitted on the original calibration distribution cannot generally repair that shift.
- A confidence threshold of 0.9 is not a 90% accuracy guarantee. See metrics.csv for its measured coverage and error rate under each condition.
- These 5 synthetic seeds measure variability within this generator. They do not represent different real-world domains, models, users, or safety hazards.

![Risk versus coverage](risk_coverage.svg)

## Reproduce

```bash
python3 run_experiment.py --seeds 11 23 37 51 71 --calibration-size 1000 --test-size 4000
```

See metadata.json for sample sizes, source hashes, fitted temperatures, and Python version.
