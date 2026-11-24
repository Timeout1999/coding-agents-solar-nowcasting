"""
Create the benchmark splits from data/oahu_10s.parquet.

  train (given to agents) : 2010-07-01 .. 2010-08-31  -> agent_task/data/train.csv
  test  (never given)     : 2010-09-01 .. 2010-09-30  -> private/test.csv

Task: forecast kt_DH9 at t + 60 s, issued at t (10-s resolution).
"""
import pandas as pd
from pathlib import Path

d = pd.read_parquet('data/oahu_10s.parquet')
d.index = d.index.strftime('%Y-%m-%d %H:%M:%S')      # HST, naive string
d.index.name = 'time_hst'
train = d.loc[:'2010-08-31 23:59:59']
test = d.loc['2010-09-01':]
Path('agent_task/data').mkdir(parents=True, exist_ok=True)
Path('private').mkdir(exist_ok=True)
train.to_csv('agent_task/data/train.csv', float_format='%.5f')
test.to_csv('private/test.csv', float_format='%.5f')
print('train', train.shape, 'test', test.shape)
