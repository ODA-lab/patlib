"""Statistics in Sect. 3.2: Spearman correlations and binomial logistic regression (AIC, leave-one-out).
Input: htraj.json (61 fields x 200 perturbations). Output: printed table."""
import json, numpy as np
from scipy import stats, optimize

rows = json.load(open("htraj.json"))["rows"]; K = 200
eq = [(r["eq"]["dU_mm"], r["eq"]["lam_min"], r["eq"]["hold_rate"]) for r in rows if r.get("eq")]
fx = [(r["fix"]["dU_mm"], r["fix"]["lam_min"], r["fix"]["hold_rate"]) for r in rows if r.get("fix")]
eq, fx = np.array(eq), np.array(fx)
print("equal kappa: n=%d retention %.1f-%.1f%%  rho(dU)=%.3f  rho(kappa)=%.3f" % (
    len(eq), eq[:, 2].min()*100, eq[:, 2].max()*100, stats.spearmanr(eq[:, 0], eq[:, 2])[0], stats.spearmanr(eq[:, 1], eq[:, 2])[0]))
print("a=0.3:       n=%d  rho(dU)=%.3f  rho(kappa)=%.3f" % (len(fx), stats.spearmanr(fx[:, 0], fx[:, 2])[0], stats.spearmanr(fx[:, 1], fx[:, 2])[0]))

y = np.round(fx[:, 2]*K)
def nll(beta, X, y):
    eta = X @ beta; return -np.sum(y*eta - K*np.logaddexp(0, eta))
def fit(X, y):
    return optimize.minimize(nll, np.zeros(X.shape[1]), args=(X, y), method="BFGS")
def full_ll(beta, X, y):  # binomial log-likelihood including the combinatorial term
    from scipy.special import gammaln
    return -nll(beta, X, y) + np.sum(gammaln(K+1) - gammaln(y+1) - gammaln(K-y+1))
one = np.ones(len(fx))
models = {"log kappa": np.c_[one, np.log(fx[:, 1])], "log dU": np.c_[one, np.log(fx[:, 0])],
          "both": np.c_[one, np.log(fx[:, 1]), np.log(fx[:, 0])]}
for name, X in models.items():
    r = fit(X, y); ll = full_ll(r.x, X, y); aic = 2*X.shape[1] - 2*ll
    loo = 0.0
    for i in range(len(y)):
        m = np.ones(len(y), bool); m[i] = False
        b = fit(X[m], y[m]).x; loo += full_ll(b, X[i:i+1], y[i:i+1])
    print("%-10s AIC %.1f  LOO log-lik %.1f  coef %s" % (name, aic, loo, np.round(r.x, 3)))
