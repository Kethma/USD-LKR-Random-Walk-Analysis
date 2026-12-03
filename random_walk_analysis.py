import sys, json
import numpy as np, pandas as pd
from statsmodels.tsa.stattools import adfuller, acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from scipy import stats

raw = pd.read_csv(sys.argv[1])
out = {}
out["raw_rows"] = len(raw)
out["blank_rows"] = int(raw.isna().all(axis=1).sum())
df = raw.dropna(how="all").copy()
out["missing_after_blank_drop"] = int(df.isna().sum().sum())
out["currencies"] = df["Currency"].unique().tolist()
df["Date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y")
out["dup_dates"] = int(df["Date"].duplicated().sum())
df = df.sort_values("Date").reset_index(drop=True)
out["n"] = len(df)
out["start"], out["end"] = str(df.Date.iloc[0].date()), str(df.Date.iloc[-1].date())
out["sell_lt_buy"] = int((df["Sell Rate"] < df["Buy Rate"]).sum())
df["Mid"] = (df["Buy Rate"] + df["Sell Rate"]) / 2
gaps = df.Date.diff().dt.days
out["gap_counts"] = gaps.value_counts().sort_index().head(8).to_dict()
out["max_gap_days"] = int(gaps.max())
out["max_gap_at"] = str(df.Date[gaps.idxmax()].date())
# identical consecutive mids (flat periods)
d = df["Mid"].diff()
out["zero_increments"] = int((d == 0).sum())

X = df["Mid"].values
dX = np.diff(X)
T = len(dX)
mu = dX.mean(); s = dX.std(ddof=1)
out.update(X0=X[0], XT=X[-1], T=T, mu=mu, sigma=s, sigma2=s**2,
           mu_check=(X[-1]-X[0])/T,
           t_mu=mu/(s/np.sqrt(T)),
           min_inc=dX.min(), min_inc_date=str(df.Date[np.argmin(dX)+1].date()),
           max_inc=dX.max(), max_inc_date=str(df.Date[np.argmax(dX)+1].date()),
           skew=stats.skew(dX), exkurt=stats.kurtosis(dX),
           mean_X=X.mean(), min_X=X.min(), max_X=X.max(),
           min_X_date=str(df.Date[np.argmin(X)].date()), max_X_date=str(df.Date[np.argmax(X)].date()))
# peg period
peg = df[(df.Date >= "2021-09-02") & (df.Date <= "2022-03-04")]
out["peg_n"] = len(peg); out["peg_unique_mid"] = peg.Mid.round(4).unique().tolist()[:5]
# share of variance from 2022
inc = pd.Series(dX, index=df.Date[1:])
out["frac_sq_2022"] = float((inc["2022"]**2).sum() / (inc**2).sum())
# regimes
def reg(a, b):
    x = inc[a:b]; return dict(n=len(x), mu=x.mean(), sd=x.std(ddof=1))
out["regimes"] = {"2016-2021 (pre-float)": reg("2016-01-01", "2022-03-06"),
                  "Mar 2022-Dec 2022 (crisis)": reg("2022-03-07", "2022-12-31"),
                  "2023-2026": reg("2023-01-01", "2026-12-31")}
# ADF
a1 = adfuller(X, regression="ct", autolag="AIC"); a2 = adfuller(dX, regression="c", autolag="AIC")
out["adf_level"] = dict(stat=a1[0], p=a1[1]); out["adf_diff"] = dict(stat=a2[0], p=a2[1])
# ACF
r = acf(dX, nlags=10, fft=False); out["acf_inc"] = r[1:].tolist()
r2 = acf(dX**2, nlags=10, fft=False); out["acf_sq"] = r2[1:].tolist()
out["acf_band"] = 1.96/np.sqrt(T)
lb = acorr_ljungbox(dX, lags=[10]); out["lb10"] = dict(Q=float(lb.lb_stat.iloc[0]), p=float(lb.lb_pvalue.iloc[0]))
lb2 = acorr_ljungbox(dX**2, lags=[10]); out["lb10_sq"] = dict(Q=float(lb2.lb_stat.iloc[0]), p=float(lb2.lb_pvalue.iloc[0]))
# Variance ratio: Var(X_{t+k}-X_t) / (k * Var(dX)), overlapping
vr = {}
for k in [1, 5, 10, 20, 60]:
    dk = X[k:] - X[:-k]
    vr[k] = float(np.var(dk - k*mu, ddof=1) / (k * s**2))
out["vr"] = vr
# Forecast check: last 250 obs, RW (no drift) vs drift, 1-step
Xa = X; h = 250
e_rw = Xa[-h:] - Xa[-h-1:-1]
e_dr = Xa[-h:] - (Xa[-h-1:-1] + mu)
out["rmse_rw"] = float(np.sqrt(np.mean(e_rw**2))); out["rmse_drift"] = float(np.sqrt(np.mean(e_dr**2)))
out["mae_rw"] = float(np.mean(np.abs(e_rw)))
# 250-day ahead interval from end
k = 250
out["fc250"] = dict(mean=X[-1]+k*mu, lo=X[-1]+k*mu-1.96*s*np.sqrt(k), hi=X[-1]+k*mu+1.96*s*np.sqrt(k), sd=s*np.sqrt(k))
# log returns quick
lr = np.diff(np.log(X)); out["logret_mu_pct"] = lr.mean()*100; out["logret_sd_pct"] = lr.std(ddof=1)*100
# histogram of increments
bins = [-np.inf, -2, -1, -0.5, -0.25, -0.05, 0.05, 0.25, 0.5, 1, 2, np.inf]
cnt = pd.cut(dX, bins).value_counts().sort_index()
out["hist"] = {str(k_): int(v) for k_, v in cnt.items()}
out["frac_within_025"] = float(np.mean(np.abs(dX) <= 0.25))
# normal comparison
out["frac_beyond_3sd"] = float(np.mean(np.abs(dX - mu) > 3*s)); out["normal_3sd"] = 0.0027
# Export series: weekly (last obs each week) for chart
w = df.set_index("Date")["Mid"].resample("W-FRI").last().dropna()
json.dump(dict(dates=[d.strftime("%Y-%m-%d") for d in w.index], mid=[round(v, 2) for v in w.values]),
          open(sys.argv[2] + "/weekly.json", "w"))
# Simulated paths from start using fitted params (seeded) for illustration
rng = np.random.default_rng(42)
sims = [ (X[0] + np.cumsum(mu + s*rng.standard_normal(T))).tolist() for _ in range(3)]
idx = list(range(0, T, 5))
json.dump(dict(actual=[round(X[i+1], 2) for i in idx], sims=[[round(p[i], 2) for i in idx] for p in sims],
               dates=[df.Date[i+1].strftime("%Y") for i in idx]), open(sys.argv[2] + "/sims.json", "w"))
df.to_csv(sys.argv[2] + "/cleaned_mid.csv", index=False)
print(json.dumps(out, indent=1, default=float))
