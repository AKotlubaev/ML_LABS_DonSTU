import sys, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
out = Path('output')
if '--check' not in sys.argv:
    for script in ('experiment','charts','comparison'):
        subprocess.run([sys.executable,'-B','src/'+script+'.py'],check=True)

df = pd.read_csv(out/'summary.csv')
assert len(df)==34
for row in df.itertuples():
    a = np.load(out/'predictions'/(row.ID+'.npz'))
    m = a['split']==3
    assert sum(m)==151-row.H
    err = a['Y'][m]-a['p'][m]
    np.testing.assert_allclose([abs(err).mean(),(err**2).mean()],[row.MAE,row.MSE])
print(df[['ID','MAE','MSE']].to_string(index=False))
