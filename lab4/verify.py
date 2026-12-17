from src.plots import records,out
from src.learn import *
from src.data4 import load,prepare
import csv
import sys

# При быстрой проверке используем метки из сохранённых результатов.
db = None if '--offline' in sys.argv else load()
with open(out/'summary.csv','w',encoding='utf-8-sig',newline='') as f:
    fields='task method acc precision recall f1 balanced hamming seconds params epoch hardware'.split()
    writer=csv.DictWriter(f,fields,extrasaction='ignore',delimiter=';')
    writer.writeheader()
    for t in range(4):
        rows = records(t)
        y = np.array(rows[0]['truth']) if db is None else prepare(db,t)[1][-1][1]
        assert len(y) == [10000,300,300,400][t]
        for k,r in enumerate(rows):
            p=np.array(r['pred'])
            assert np.array_equal(r['truth'],y)
            assert np.isclose(r['acc'],accuracy_score(y,p))
            assert np.isclose(r['hamming'],hamming_loss(y,p))
            a,b=groups(y,t),groups(p,t)
            assert np.isclose(r['balanced'],np.mean([balanced_accuracy_score(u,v) for u,v in zip(a,b)]))
            metrics=precision_recall_fscore_support(y if t==3 else a[0],p if t==3 else b[0],average='macro',zero_division=0)
            assert np.allclose(metrics[:3],[r[key] for key in ['precision','recall','f1']])
            for i,(u,v) in enumerate(zip(a,b)):
                assert np.array_equal(confusion_matrix(u,v),r['matrices'][i])
                if t>=2: assert (p[:,i*4:i*4+4].sum(1)==1).all()
            if k>=6:
                assert len(r['history'])==20 and np.isfinite(r['history']).all()
                assert np.argmax(np.array(r['history'])[:,4])+1==r['epoch']
                assert Path(f'models/{t}{k}.pt').exists()
            else: assert r['grid'][np.argmax(r['trials'])]==r['opt']
            writer.writerow(dict(r,task=t+1))
print('OK: 36 experiments, 45 confusion matrices, 12 training histories')
