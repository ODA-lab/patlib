# AST Letter: code and data

Scripts and results for "Escape barrier as a predictor of simulated droplet retention in horizontally opposed ultrasonic phased arrays".

- `code/`: main computation (field generation, retention, optimization, statistics, figures). Run order is in `code/run_all.sh`.
- `results/`: saved outputs (JSON, phases).
- `verification/`: additional checks used for the submitted version (penalized stiffness optimization, convergence and sensitivity checks, bootstrap intervals, robustness to element errors, figures).

Run the scripts from `code/` with `results/` copied next to them. Names in code: `lam_min` = κ_min, `dU_mm` = ΔU/(mg) in mm, `hold_rate` = retention.
