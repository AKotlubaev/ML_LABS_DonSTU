import numpy as np
import pickle, tarfile, hashlib, urllib.request
from pathlib import Path
from sklearn.model_selection import train_test_split

def load():
    path = Path('data/cifar.tar.gz')
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        url = 'https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz'
        urllib.request.urlretrieve(url, path)
    if hashlib.md5(path.read_bytes()).hexdigest() != 'eb9058c3a382ffc7106e4002c42a8d85':
        raise ValueError('CIFAR-100: неверная контрольная сумма')
    with tarfile.open(path) as a:
        def read(name):
            return pickle.load(a.extractfile('cifar-100-python/'+name), encoding='latin1')
        return read('train'), read('test'), read('meta')

def prepare(db, task):
    train, test, meta = db
    names = ['other','large'] if task==0 else (
        ['chimpanzee','elephant','kangaroo'] if task<3 else
        ['whale','ray','cloud','rose'])
    def subset(part):
        fine = np.array(part['fine_labels'])
        coarse = np.array(part['coarse_labels'])
        if task==0:
            y = (coarse==11).astype(int)
            ids = np.arange(len(y))
        else:
            codes = [meta['fine_label_names'].index(n) for n in names]
            ids = np.flatnonzero(np.isin(fine,codes))
            y = np.array([codes.index(c) for c in fine[ids]])
        x = part['data'][ids].reshape(-1,3,32,32)
        if task==3:
            assert np.array_equal(coarse[ids],np.array([0,1,10,2])[y])
        return x,y
    x,y = subset(train)
    i,j = train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=12)
    if task==0:
        pos = i[y[i]==1]
        rng = np.random.default_rng(12)
        neg = rng.choice(i[y[i]==0],len(pos),replace=False)
        i = rng.permutation(np.r_[pos,neg])
    def encode(x,y):
        if task>=2:
            y = np.eye(len(names),dtype=int)[y]
            if task==3:
                y = np.c_[y,y[:,[0,1,3,2]]]
        return x.astype('float32')/127.5-1,y
    return names, [encode(x[i],y[i]),encode(x[j],y[j]),encode(*subset(test))]
