import pandas as pd, numpy as np
from scipy.signal import find_peaks
from paths import P

def season_of(dt):
    y = dt.year if dt.month >= 8 else dt.year - 1
    return y

def build_events(truth, prominence=0.20, distance=4):
    d = truth.copy()
    d["date"] = pd.to_datetime(d["date"])
    d["season"] = d["date"].map(season_of)
    rows = []
    for (loc, se), g in d.groupby(["location","season"]):
        g = g.sort_values("date")
        s = g["value"].rolling(3, center=True, min_periods=2).mean().to_numpy(float)
        dates = g["date"].to_numpy()
        if len(s) < 12 or not np.isfinite(np.nanmax(s)-np.nanmin(s)): continue
        amp = np.nanmax(s) - np.nanmin(s)
        if amp <= 0: continue
        pk,_ = find_peaks(s, prominence=prominence*amp, distance=distance)
        tr,_ = find_peaks(-s, prominence=prominence*amp, distance=distance)
        for i in pk: rows.append((loc, se, dates[i], "peak", s[i]))
        for i in tr: rows.append((loc, se, dates[i], "trough", s[i]))
    ev = pd.DataFrame(rows, columns=["location","season","event_date","type","level"])
    return ev


if __name__ == '__main__':
    truth = pd.read_csv(P('hub/target-data/target-hospital-admissions.csv'),
                        parse_dates=['date'])
    truth['location'] = truth.location.astype(str)
    ev = build_events(truth, prominence=0.20, distance=4)
    ev.to_csv(P('out/events.csv'), index=False)
    print('events', len(ev), '->', P('out/events.csv'))
