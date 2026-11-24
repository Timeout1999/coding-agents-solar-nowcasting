"""
Second (out-of-season) test set: January 2011, processed exactly like the main data
(src/build_dataset.py: same QC, 10-s means, Ineichen TL = 3.0, zenith < 80 deg).

    python src/make_winter_test.py --zips "raw zip data"
    -> data/oahu_10s_201101.parquet, eval_data/test_2011-01.csv

The agents never saw this period; it is used only to test seasonal generalisation
of the models they delivered (trained on July-August 2010).
"""
import argparse, subprocess, sys
from pathlib import Path
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--zips', default='raw zip data')
a = ap.parse_args()

pq = Path('data/oahu_10s_201101.parquet')
subprocess.run([sys.executable, 'src/build_dataset.py', '--zips', a.zips, '--months', '201101',
                '--out', str(pq)], check=True)
d = pd.read_parquet(pq)
d.index = d.index.strftime('%Y-%m-%d %H:%M:%S')
d.index.name = 'time_hst'
Path('eval_data').mkdir(exist_ok=True)
d.to_csv('eval_data/test_2011-01.csv', float_format='%.5f')
print('winter test', d.shape, d.index.min(), d.index.max())
