import numpy as np, pandas as pd

META = ["reference_date","target_end_date","location","horizon"]

def extract_file(path, truth, model):
    cols = ["reference_date","target","horizon","location","target_end_date","output_type","output_type_id","value"]
    if str(path).endswith(".parquet"):
        d = pd.read_parquet(path, columns=cols)
    else:
        # dtype=str keeps FIPS codes such as "01" intact. Without it, a file with no "US" row is parsed
        # as integers ("1"), the rows no longer match the truth locations ("01") and states with codes
        # below 10 silently disappear from that model's scores (affected 12 models in the original
        # cross-model table; see data_manifest.md).
        d = pd.read_csv(path, usecols=cols, dtype={"location": str})
    d = d[(d.target=="wk inc flu hosp") & (d.output_type=="quantile")]
    d = d[(d.horizon>=0) & (d.horizon<=3)]
    if d.empty: return None
    d["location"] = d["location"].astype(str)
    d["output_type_id"] = pd.to_numeric(d["output_type_id"], errors="coerce")
    d["value"] = pd.to_numeric(d["value"], errors="coerce")
    d = d.dropna(subset=["output_type_id","value"])
    d["reference_date"] = pd.to_datetime(d["reference_date"])
    d["target_end_date"] = pd.to_datetime(d["target_end_date"])
    piv = d.pivot_table(index=META, columns="output_type_id", values="value", aggfunc="first")
    if piv.empty: return None
    piv.columns = [float(c) for c in piv.columns]
    piv = piv.reset_index()

    t = truth.rename(columns={"date":"target_end_date","value":"y"})
    piv = piv.merge(t, on=["target_end_date","location"], how="left")
    qmap = {round(float(c),4): c for c in piv.columns if isinstance(c,(int,float)) and 0<c<1}
    levels = sorted(qmap)
    if 0.5 not in levels:
        raise ValueError(f"{path}: quantile forecasts without a 0.5 level (levels: {levels})")

    y  = piv["y"].to_numpy(float)
    med= piv[qmap[0.5]].to_numpy(float)
    width=np.zeros(len(piv)); pen_below=np.zeros(len(piv)); pen_above=np.zeros(len(piv)); K=0
    for lo in levels:
        if lo>=0.5: break
        hi=round(1.0-lo,4)
        if hi not in qmap: continue
        l=piv[qmap[lo]].to_numpy(float); u=piv[qmap[hi]].to_numpy(float)
        a=2*lo
        width += (a/2)*(u-l)
        with np.errstate(invalid="ignore"):
            pen_below += np.where(y<l, (l-y), 0.0)   # obs below lower bound: forecast too HIGH
            pen_above += np.where(y>u, (y-u), 0.0)   # obs above upper bound: forecast too LOW
        K+=1
    if K==0:
        raise ValueError(f"{path}: no symmetric central interval among the quantile levels {levels}")
    den=K+0.5
    w=width/den; pb=pen_below/den; pa=pen_above/den
    wis=0.5*np.abs(y-med)/den + w + pb + pa

    def band(lvl):
        lo,hi=round((1-lvl)/2,4), round(1-(1-lvl)/2,4)
        if lo not in qmap or hi not in qmap: return np.full(len(piv),np.nan), np.full(len(piv),np.nan)
        l=piv[qmap[lo]].to_numpy(float); u=piv[qmap[hi]].to_numpy(float)
        c=np.where(np.isfinite(y)&np.isfinite(l)&np.isfinite(u), ((l<=y)&(y<=u)).astype(float), np.nan)
        return c, u-l
    c50,w50=band(0.5); c80,w80=band(0.8); c90,w90=band(0.9); c95,w95=band(0.95)

    out=pd.DataFrame({"model":model,
        "reference_date":piv["reference_date"],"target_end_date":piv["target_end_date"],
        "location":piv["location"],"horizon":piv["horizon"],"y":y,"median":med,
        "wis":wis,"wis_width":w,"wis_pen_below":pb,"wis_pen_above":pa,
        "cov50":c50,"cov80":c80,"cov90":c90,"cov95":c95,
        "width50":w50,"width80":w80,"width90":w90,"width95":w95,
        "q25":piv[qmap[0.25]].to_numpy(float),"q75":piv[qmap[0.75]].to_numpy(float),
        "q05":piv[qmap[0.05]].to_numpy(float),"q95":piv[qmap[0.95]].to_numpy(float),
        **{f"q{int(round(l*1000)):03d}":piv[qmap[l]].to_numpy(float) for l in qmap}})
    return out
