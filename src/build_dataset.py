"""
Build the 10-s clear-sky-index dataset from the NREL Oahu Solar Measurement Grid
(1-s GHI, 17 LI-200 stations; DOI 10.7799/1052451).

Usage:
    python src/build_dataset.py --zips <dir with YYYYMM.zip> --months 201007 201008 201009

Processing (fully deterministic):
  1. Raw daily file columns (no header, Campbell 'classic' format):
       sec, year, doy, hhmm(HST), GH_DH3, GH_DH4, GH_DH5, GH_DH10, GH_DH11, GH_DH9,
       GH_DH2, GH_DH1, GT_DH1, GH_AP6, GT_AP6, GH_AP1, GH_AP3, GH_AP5, GH_AP4,
       GH_AP7, GH_DH6, GH_DH7, GH_DH8
     (order = Pakbus 201..217 with the two tilted sensors inserted after DH1 and AP6).
     Tilted channels (GT_*) are discarded.
  2. Timestamp = file date + hhmm (HST) + sec (second within the minute, 0-59).
     HST = UTC-10, no DST. Duplicate timestamps are dropped (first kept).
  3. -99999 -> NaN; values < -10 W/m2 -> NaN; remaining negatives -> 0.
     Sensor-day outage: if a sensor's daily max < 0.2 x network median daily max,
     the whole sensor-day is set to NaN.
  4. 10-s block means over [t-10 s, t), labelled at the END of the block (t),
     so a value stamped t only uses information available at t. A block needs
     >= 8 valid seconds, otherwise NaN.
  5. Clear-sky GHI: pvlib Ineichen-Perez with a CONSTANT Linke turbidity TL = 3.0,
     a single point near the network centroid (21.3122 N, -158.0838 E), altitude 10 m, evaluated at the
     block centre (t-5 s). The pvlib monthly climatology gives TL ~ 4.7 here, which
     under-estimates clear-sky GHI at this maritime site (median kt ~ 1.1);
     TL = 3.0 puts the median network kt at 1.02-1.05 for zenith 40-70 deg.
     [hand-set approximation: the mean of the 17 NREL station coordinates in agent_task/data/stations.csv
      is 21.31234 N, -158.08406 E, about 30 m away; using it changes clear-sky GHI by < 0.004 % on
      September 2010 (zenith < 80 deg), using each station's own coordinates by < 0.1 %]
  6. kt = GHI / GHI_cs, clipped to [0, 2]. Rows with solar zenith >= 80 deg removed.
"""
import argparse, io, zipfile
from pathlib import Path
import numpy as np, pandas as pd, pvlib

RAW_COLS = ['sec', 'year', 'doy', 'hhmm',
            'DH3', 'DH4', 'DH5', 'DH10', 'DH11', 'DH9', 'DH2', 'DH1', 'DH1_T',
            'AP6', 'AP6_T', 'AP1', 'AP3', 'AP5', 'AP4', 'AP7', 'DH6', 'DH7', 'DH8']
SENSORS = ['DH1', 'DH2', 'DH3', 'DH4', 'DH5', 'DH6', 'DH7', 'DH8', 'DH9', 'DH10',
           'DH11', 'AP1', 'AP3', 'AP4', 'AP5', 'AP6', 'AP7']
LAT, LON, ALT, TZ = 21.3122, -158.0838, 10.0, 'Etc/GMT+10'   # HST; point near the network centroid, see note 5
ZEN_MAX, MIN_VALID_S, AGG, LINKE = 80.0, 8, '10s', 3.0


def read_day(raw: bytes, date: str) -> pd.DataFrame:
    d = pd.read_csv(io.BytesIO(raw), header=None, names=RAW_COLS)
    t0 = pd.Timestamp(date + ' 00:00:00', tz=TZ)
    secs = (d['hhmm'] // 100) * 3600 + (d['hhmm'] % 100) * 60 + d['sec']
    d.index = t0 + pd.to_timedelta(secs, unit='s')
    d = d[~d.index.duplicated()]
    g = d[SENSORS].astype(float)
    g = g.mask(g <= -99999).mask(g < -10).clip(lower=0)
    dmax = g.max()
    g.loc[:, dmax < 0.2 * dmax.median()] = np.nan          # sensor-day outage
    cnt = g.resample(AGG, closed='left', label='right').count()
    m = g.resample(AGG, closed='left', label='right').mean()
    return m.where(cnt >= MIN_VALID_S)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--zips', required=True)
    ap.add_argument('--months', nargs='+', required=True)
    ap.add_argument('--out', default='data/oahu_10s.parquet')
    a = ap.parse_args()

    days = []
    for mth in a.months:
        with zipfile.ZipFile(Path(a.zips) / f'{mth}.zip') as z:
            for name in sorted(z.namelist()):
                if name.endswith('.txt'):
                    s = Path(name).stem
                    days.append(read_day(z.read(name), f'{s[:4]}-{s[4:6]}-{s[6:8]}'))
    ghi = pd.concat(days).sort_index()

    loc = pvlib.location.Location(LAT, LON, tz=TZ, altitude=ALT)
    centre = ghi.index - pd.Timedelta('5s')
    zen = loc.get_solarposition(centre)['apparent_zenith'].to_numpy()
    cs = loc.get_clearsky(centre, model='ineichen', linke_turbidity=LINKE)['ghi'].to_numpy()

    out = pd.DataFrame(index=ghi.index)
    out['zenith'] = zen
    out['ghi_cs'] = cs
    for s in SENSORS:
        out[f'ghi_{s}'] = ghi[s]
    for s in SENSORS:
        out[f'kt_{s}'] = (ghi[s] / cs).clip(0, 2)
    out = out[out['zenith'] < ZEN_MAX]
    out.index.name = 'time_hst'
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(a.out)
    print(out.shape, out.index.min(), out.index.max())
    print('missing fraction per sensor:\n', out.filter(like='kt_').isna().mean().round(4))


if __name__ == '__main__':
    main()
