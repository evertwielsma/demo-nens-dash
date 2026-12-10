"""Pure, UTC-based rainfall/inflow analysis; no Streamlit or API dependency."""
import numpy as np
import pandas as pd


def aggregate(period_start, period_end, output, rain, minutes=60,
              rain_unit='mm/5 min', max_gap_minutes=30, min_coverage=.8):
    """Integrate interval-ending inflow estimates by overlap; keep only full bins.

    Rain values are assumed to represent the preceding five minutes. Missing
    samples are not zero. Flow coverage is duration based; rain coverage is count
    based. No interpolation across long measurement gaps.
    """
    step = pd.Timedelta(minutes=minutes)
    start = pd.Timestamp(period_start).ceil(step)
    end = pd.Timestamp(period_end).floor(step)
    idx = pd.date_range(start, end, freq=step, inclusive='left') if end > start else pd.DatetimeIndex([], tz='UTC')
    result = pd.DataFrame(index=idx)
    result.index.name = 'time_utc'
    volumes = np.zeros(len(idx)); seconds = np.zeros(len(idx))
    if len(idx):
        rows = output[['time', 'vuldebiet_schatting', 'dt_s']].sort_values('time')
        for t, q, duration in rows.itertuples(index=False, name=None):
            if not np.isfinite(q) or q < 0 or not np.isfinite(duration) or not 0 < duration <= max_gap_minutes*60:
                continue
            a = max(start, t - pd.Timedelta(seconds=duration)); b = min(end, t)
            if b <= a: continue
            j = int((a-start)//step)
            while a < b and j < len(idx):
                stop = min(b, idx[j]+step); sec = (stop-a).total_seconds()
                volumes[j] += q*sec/3600; seconds[j] += sec
                a = stop; j += 1
    result['debiet_dekking'] = seconds / step.total_seconds()
    result['instroom_m3h'] = np.divide(volumes*3600, seconds, out=np.full(len(idx), np.nan), where=seconds>0)
    result.loc[result.debiet_dekking < min_coverage, 'instroom_m3h'] = np.nan
    pr = rain[['time','neerslag']].copy().drop_duplicates('time', keep='last')
    pr['neerslag'] = pd.to_numeric(pr.neerslag, errors='coerce')
    pr = pr[np.isfinite(pr.neerslag) & (pr.neerslag >= 0)]
    # Right-labelled 5-minute amounts -> left-labelled analysis bins.
    pr['bin'] = (pd.to_datetime(pr.time, utc=True)-pd.Timedelta(nanoseconds=1)).dt.floor(step)
    grouped = pr.groupby('bin').neerslag
    result['regen_dekking'] = grouped.count().reindex(idx, fill_value=0)/(minutes/5)
    result['neerslag_mm'] = grouped.sum(min_count=1).reindex(idx) / (12 if rain_unit=='mm/uur' else 1)
    # Partial rain sums would underestimate rainfall; require complete rain bins.
    result.loc[~np.isclose(result.regen_dekking, 1), 'neerslag_mm'] = np.nan
    return result


def lag_correlations(bins, minutes=60, max_lag_hours=24, min_pairs=24):
    """Positive lag means rain precedes inflow. Preserve missing time slots."""
    records=[]
    for lag in range(int(max_lag_hours*60/minutes)+1):
        pairs = pd.concat([bins.neerslag_mm.shift(lag), bins.instroom_m3h],axis=1).dropna()
        x,y = pairs.neerslag_mm,pairs.instroom_m3h
        valid = len(pairs)>=min_pairs and (x>0).sum()>=5 and x.nunique()>1 and y.nunique()>1
        records.append(dict(lag_minutes=lag*minutes,n=len(pairs),wet_bins=int((x>0).sum()),
                            pearson=x.corr(y) if valid else np.nan,
                            spearman=x.rank().corr(y.rank()) if valid else np.nan))
    return pd.DataFrame(records)


def analysis_inflow(output, status1, status2, has_p2, bit1=9, bit2=9, max_age_minutes=60):
    """Estimate inflow from pump-off intervals only, bounded linear interpolation.

    Status is assumed to persist until a new event. Unknown initial status is
    excluded. Both ends of the interval and all intermediate status changes
    must be off. Only nonnegative, unclipped level changes qualify.
    """
    out = output.sort_values('time').copy()
    t = pd.DatetimeIndex(out.time).asi8
    # Explicit ns conversion works on pandas versions with variable resolutions.
    t = pd.DatetimeIndex(out.time).to_numpy(dtype='datetime64[ns]').astype('int64')
    a = t - (out.dt_s.to_numpy()*1e9).astype('int64')
    valid = (out.debiet.to_numpy()>=0) & out['within_abba'].to_numpy() & (out.dt_s.to_numpy()<=30*60)
    for status, bit in [(status1,bit1)]+([(status2,bit2)] if has_p2 else []):
        if status.empty:
            valid[:] = False; break
        st = status.sort_values('time')
        times = pd.DatetimeIndex(st.time).to_numpy(dtype='datetime64[ns]').astype('int64')
        on = (st.value.to_numpy(dtype=np.int64)>>bit)&1
        left = np.searchsorted(times,a,side='right')-1
        right = np.searchsorted(times,t,side='left')-1
        # Any on-state between start (inclusive) and end (exclusive).
        cum = np.r_[0,np.cumsum(on)]
        valid &= (left>=0)&(right>=left)&((cum[np.maximum(right+1,0)]-cum[np.maximum(left,0)])==0)
    q = out.debiet.to_numpy(dtype=float)
    x,y = t[valid],q[valid]
    estimates = np.full(len(out),np.nan)
    if len(x):
        pos=np.searchsorted(x,t)
        exact=(pos<len(x)) & (x[np.minimum(pos,len(x)-1)]==t)
        estimates[exact]=y[pos[exact]]
        inside=(pos>0)&(pos<len(x))&~exact
        ix=np.flatnonzero(inside); l=pos[ix]-1; r=pos[ix]
        ok=(t[ix]-x[l]<=max_age_minutes*60*1e9)&(x[r]-t[ix]<=max_age_minutes*60*1e9)
        ix,l,r=ix[ok],l[ok],r[ok]
        estimates[ix]=y[l]+(y[r]-y[l])*(t[ix]-x[l])/(x[r]-x[l])
    out['vuldebiet_schatting']=estimates
    return out


def regression_indicators(pearson, slope, intercept, minutes):
    """Describe exploratory correlation and convert slope to equivalent area.

    Rain predictor is mm per bin; response is mean m³/h. Negative slopes
    have no physical interpretation as a connected area.
    """
    r = float(pearson)
    strength = ['zeer zwakke', 'zwakke', 'matige', 'sterke', 'zeer sterke'][min(4, int(abs(r)*5))]
    direction = 'positieve' if r > 0 else 'negatieve' if r < 0 else 'geen lineaire'
    description = f'{strength.capitalize()} {direction} samenhang' if r else 'Geen lineaire samenhang'
    return dict(interpretatie=description,
                effectief_oppervlak_m2=float(slope*minutes/60*1000) if slope>0 else np.nan,
                toename_bij_1_mm_pct=float(100*slope/intercept) if intercept>0 else np.nan)
