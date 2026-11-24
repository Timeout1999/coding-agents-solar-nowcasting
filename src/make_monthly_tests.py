"""
Monthly out-of-sample test sets for the seasonal-generalisation analysis.

Every month of the Oahu grid record that was NOT used for training (July-August 2010) is
processed exactly like the main data (src/build_dataset.py: same QC, 10-s means,
Ineichen TL = 3.0, zenith < 80 deg) and written as a test file in the same format as
private/test.csv.

    python src/make_monthly_tests.py --zips "raw zip data"
    -> data/monthly/oahu_10s_YYYYMM.parquet, eval_data/test_YYYY-MM.csv

Months (pre-specified, all reported):
  forward  : 2010-10 ... 2011-10   (13 months after the main test month)
  backward : 2010-03 ... 2010-06   (4 months before the training period; reported separately)
  2010-09 is the main test (private/test.csv) and is not rebuilt here.
  2011-01 reproduces eval_data/test_2011-01.csv byte for byte (see README).
The agents never saw any of these periods.
"""
import argparse, subprocess, sys
from pathlib import Path
import pandas as pd

FORWARD = ['201010', '201011', '201012', '201101', '201102', '201103', '201104', '201105',
           '201106', '201107', '201108', '201109', '201110']
BACKWARD = ['201003', '201004', '201005', '201006']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--zips', default='raw zip data')
    ap.add_argument('--months', nargs='+', default=FORWARD + BACKWARD)
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    Path('eval_data').mkdir(exist_ok=True)
    for m in a.months:
        csv = Path(f'eval_data/test_{m[:4]}-{m[4:]}.csv')
        if csv.exists() and not a.force:
            print('exists', csv); continue
        pq = Path(f'data/monthly/oahu_10s_{m}.parquet')
        subprocess.run([sys.executable, 'src/build_dataset.py', '--zips', a.zips, '--months', m,
                        '--out', str(pq)], check=True, stdout=subprocess.DEVNULL)
        d = pd.read_parquet(pq)
        d.index = d.index.strftime('%Y-%m-%d %H:%M:%S')
        d.index.name = 'time_hst'
        d.to_csv(csv, float_format='%.5f')
        print(csv, d.shape, d.index.min(), d.index.max(), flush=True)


if __name__ == '__main__':
    main()
