"""Analysis functions: anomaly detection (Isolation Forest + rule reasons), time-series forecasting, audit priority, report."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

REQUIRED = ["transaction_id","date","hour","barangay","collection_site","member_id","waste_type","weight_kg","points_awarded"]
POINT_RATE = {"Plastic":2.0,"Paper/Cardboard":1.0,"Metal":5.0,"Glass":1.5}   # points per kg (program rule assumed for prototype)
AUDIT_MIN, AUDIT_HIGH = 0.35, 0.65


def load_data(path):
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date","weight_kg","points_awarded"]).copy()
    df["month"] = df["date"].dt.to_period("M").dt.to_timestamp()
    return df.reset_index(drop=True)


def build_features(df):
    f = pd.DataFrame(index=df.index)
    f["weight_kg"] = df["weight_kg"]
    rate = df["waste_type"].map(POINT_RATE).fillna(df["points_awarded"].sum() / df["weight_kg"].sum())
    f["points_ratio"] = df["points_awarded"] / (df["weight_kg"] * rate)          # 1.0 = points match the rule
    med = df.groupby("waste_type")["weight_kg"].transform("median")
    mad = df.groupby("waste_type")["weight_kg"].transform(lambda s: (s - s.median()).abs().median()) + 1e-6
    f["weight_robust_z"] = (df["weight_kg"] - med) / (1.4826 * mad)
    f["same_day_tx"] = df.groupby(["member_id", df["date"].dt.date])["transaction_id"].transform("count")
    f["same_day_sites"] = df.groupby(["member_id", df["date"].dt.date])["collection_site"].transform("nunique")
    f["offhours"] = ((df["hour"] < 7) | (df["hour"] > 18)).astype(int)
    return f


def detect_anomalies(df, contamination=0.05, seed=42):
    """Isolation Forest on transaction features; adds anomaly_score (0-1, higher = more unusual), is_flagged, reason."""
    f = build_features(df)
    X = f[["weight_kg","points_ratio","weight_robust_z","same_day_tx","same_day_sites","offhours"]].to_numpy()
    iso = IsolationForest(n_estimators=200, contamination=contamination, random_state=seed).fit(X)
    raw = -iso.score_samples(X)
    out = df.copy()
    out["anomaly_score"] = (raw - raw.min()) / (raw.max() - raw.min() + 1e-12)
    out["is_flagged"] = iso.predict(X) == -1
    def why(r):
        rs = []
        if r.points_ratio > 1.25 or r.points_ratio < 0.8: rs.append("Points do not match weight")
        if r.weight_robust_z > 4: rs.append("Unusually heavy for waste type")
        if r.same_day_tx >= 3 or r.same_day_sites >= 2: rs.append("Repeated same-day / multi-site")
        if r.offhours: rs.append("Off-hours transaction")
        return "; ".join(rs) if rs else "Unusual combination of features"
    out["reason"] = [why(r) if fl else "" for r, fl in zip(f.itertuples(), out["is_flagged"])]
    return out


def evaluate_detection(scored, label_col="synthetic_fraud_label"):
    if label_col not in scored.columns:
        return None
    y, p = scored[label_col].astype(int), scored["is_flagged"].astype(int)
    tp, fp, fn = int(((y==1)&(p==1)).sum()), int(((y==0)&(p==1)).sum()), int(((y==1)&(p==0)).sum())
    prec = tp/(tp+fp) if tp+fp else 0.0; rec = tp/(tp+fn) if tp+fn else 0.0
    f1 = 2*prec*rec/(prec+rec) if prec+rec else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": int(((y==0)&(p==0)).sum()), "precision": prec, "recall": rec, "f1": f1}


def monthly_series(df, waste_type=None, value="weight_kg"):
    d = df if waste_type in (None, "All") else df[df["waste_type"] == waste_type]
    s = d.groupby("month")[value].sum()
    return s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="MS"), fill_value=0.0)


def _fit_predict(train, horizon):
    """Seasonal-index + linear-trend model: transparent and works with ~3 years of monthly data."""
    t = np.arange(len(train)); y = train.to_numpy(float)
    months = train.index.month
    n_full = len(train) >= 24
    if n_full:
        trend = np.polyval(np.polyfit(t, y, 1), t)
        idx = pd.Series(y / np.where(trend == 0, 1, trend)).groupby(months).mean()
        idx = idx / idx.mean()
        deseason = y / idx.reindex(months).to_numpy()
    else:
        idx = pd.Series(1.0, index=range(1, 13)); deseason = y
    coef = np.polyfit(t, deseason, 1)
    ft = np.arange(len(train), len(train) + horizon)
    fidx = pd.date_range(train.index[-1] + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")
    pred = np.polyval(coef, ft) * idx.reindex(fidx.month).fillna(1.0).to_numpy()
    fitted = np.polyval(coef, t) * idx.reindex(months).fillna(1.0).to_numpy()
    return pd.Series(np.maximum(pred, 0), index=fidx), float(np.std(y - fitted, ddof=1))


def forecast(series, horizon=6, holdout=6):
    """Returns forecast frame (with 80% band), and holdout metrics vs a seasonal-naive baseline."""
    pred, sd = _fit_predict(series, horizon)
    fc = pd.DataFrame({"forecast": pred, "lower": np.maximum(pred - 1.28 * sd, 0), "upper": pred + 1.28 * sd})
    metrics = None
    if len(series) >= holdout + 12:
        tr, te = series.iloc[:-holdout], series.iloc[-holdout:]
        p, _ = _fit_predict(tr, holdout)
        naive = pd.Series(tr.iloc[-12:].to_numpy()[:holdout], index=te.index)
        def mae(a, b): return float(np.mean(np.abs(a.to_numpy() - b.to_numpy())))
        def mape(a, b): return float(np.mean(np.abs(a.to_numpy() - b.to_numpy()) / np.maximum(a.to_numpy(), 1e-9)) * 100)
        metrics = {"model_mae": mae(te, p), "model_mape": mape(te, p), "naive_mae": mae(te, naive), "naive_mape": mape(te, naive), "holdout_months": holdout}
    return fc, metrics


def audit_priority(scored):
    """Barangay audit score (0-1): 50% flag rate, 30% share of flagged points, 20% share of members with >=2 flags."""
    g = scored.groupby("barangay")
    rate = g["is_flagged"].mean()
    fl = scored[scored["is_flagged"]]
    pts = fl.groupby("barangay")["points_awarded"].sum().reindex(rate.index, fill_value=0)
    pts_share = pts / pts.sum() if pts.sum() else pts
    mem = fl.groupby(["barangay","member_id"]).size().reset_index(name="n")
    rep = mem[mem["n"] >= 2].groupby("barangay").size().reindex(rate.index, fill_value=0)
    rep_share = rep / rep.sum() if rep.sum() else rep
    norm = lambda s: s / s.max() if s.max() > 0 else s
    score = 0.5 * norm(rate) + 0.3 * norm(pts_share) + 0.2 * norm(rep_share)
    out = pd.DataFrame({"transactions": g.size(), "flagged": g["is_flagged"].sum(), "flag_rate": rate,
                        "flagged_points": pts, "repeat_flagged_members": rep, "audit_score": score}).sort_values("audit_score", ascending=False)
    out["action"] = np.where(out.audit_score > AUDIT_HIGH, "Priority audit of flagged transactions",
                      np.where(out.audit_score > AUDIT_MIN, "Spot-check flagged transactions", "Routine monitoring"))
    return out.reset_index()


def capacity_plan(fc):
    """Months in the forecast above the forecast average by 10%+ are marked as peak (extra collection/storage)."""
    avg = fc["forecast"].mean()
    out = fc.copy(); out["peak"] = out["forecast"] > 1.10 * avg
    return out


def build_report_html(df, scored, metrics, scores, fc, fmetrics):
    f = lambda x: f"{x:,.1f}"
    top = scores.head(5)[["barangay","transactions","flagged","flag_rate","audit_score","action"]].to_html(index=False, float_format=lambda x: f"{x:.2f}")
    m = f"<p>Precision {metrics['precision']:.2f}, recall {metrics['recall']:.2f}, F1 {metrics['f1']:.2f} (synthetic labels).</p>" if metrics else ""
    fm = (f"<p>Holdout ({fmetrics['holdout_months']} months): model MAPE {fmetrics['model_mape']:.1f}% vs seasonal-naive {fmetrics['naive_mape']:.1f}%.</p>" if fmetrics else "")
    return f"""<html><body style='font-family:Arial'><h2>Recyclable Waste Trading: Summary Report (PROTOTYPE, synthetic data)</h2>
<p>Transactions: {len(df):,}; total weight {f(df.weight_kg.sum())} kg; flagged: {int(scored.is_flagged.sum())}.</p>
<h3>Anomaly detection</h3>{m}<h3>Audit priority by barangay</h3>{top}
<h3>Forecast of waste volume (kg)</h3>{fc[['forecast','lower','upper']].round(1).to_html()}{fm}
<p><i>Flagged transactions are for review by staff, not proof of fraud.</i></p></body></html>"""
