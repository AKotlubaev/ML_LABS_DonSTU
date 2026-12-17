import numpy as np
import json,time
from pathlib import Path
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
    precision_recall_fscore_support, hamming_loss, confusion_matrix)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (RandomForestClassifier, BaggingClassifier,
    HistGradientBoostingClassifier)
from sklearn.multioutput import MultiOutputClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

def decode(scores,task):
    if task<2:
        return scores.argmax(1)
    if task==2:
        return np.eye(3,dtype=int)[scores.argmax(1)]
    return np.concatenate([np.eye(4,dtype=int)[s.argmax(1)]
                           for s in np.split(scores,2,axis=1)],1)

def groups(y,t):
    if t<2: return [y]
    return [s.argmax(1) for s in np.split(y,1 if t==2 else 2,axis=1)]

def score(y,p,t):
    if t==0: return balanced_accuracy_score(y,p)
    return accuracy_score(y,p)

def save(t,k,name,y,p,start,**extra):
    a,b = groups(y,t),groups(p,t)
    precision,recall,f1,_ = precision_recall_fscore_support(
        y if t==3 else a[0],p if t==3 else b[0],average='macro',zero_division=0)
    result = dict(task=t,method=name,acc=accuracy_score(y,p),
        precision=precision,recall=recall,f1=f1,
        balanced=np.mean([balanced_accuracy_score(u,v) for u,v in zip(a,b)]),
        hamming=hamming_loss(y,p),seconds=time.perf_counter()-start,
        matrices=[confusion_matrix(u,v).tolist() for u,v in zip(a,b)],
        truth=y.tolist(),pred=p.tolist(),**extra)
    print(t,name,result['acc'],result['f1'],flush=True)
    Path(f'output/{t}{k}.json').write_text(json.dumps(result),encoding='utf8')

def classical(t,data):
    # Усреднение блоков 4 × 4, затем стандартизация по обучающей части.
    def features(x):
        return x.reshape(-1,3,8,4,8,4).mean((3,5)).reshape(len(x),192)
    scaler = StandardScaler().fit(features(data[0][0]))
    (x,y),(v,z),(test,truth) = [(scaler.transform(features(a)),b) for a,b in data]
    methods = [
        ('KNN',KNeighborsClassifier,'n_neighbors',[5,15,35]),
        ('SVM',SVC,'C',[1,5,20]),
        ('Tree',DecisionTreeClassifier,'max_depth',[5,10,None]),
        ('Forest',RandomForestClassifier,'max_depth',[6,12,None]),
        ('Bagging',BaggingClassifier,'n_estimators',[10,25,40]),
        ('Boost',HistGradientBoostingClassifier,'max_leaf_nodes',[7,15,31])]
    for k,(name,model,key,grid) in enumerate(methods):
        start = time.perf_counter()
        def predict(m,a):
            if t<2: return m.predict(a)
            if k==1:
                s = np.column_stack([e.decision_function(a) for e in m.estimators_])
            else:
                s = np.column_stack([q[:,1] for q in m.predict_proba(a)])
            return decode(s,t)
        trials = []
        best = -1
        for value in grid:
            args = {key:value}
            if k: args['random_state']=12
            if k==5: args['max_iter']=50
            m = model(**args)
            if t>=2 and k in (1,4,5): m = MultiOutputClassifier(m)
            m.fit(x,y)
            val = score(z,predict(m,v),t)
            trials.append(val)
            if val>best:
                winner,best,opt = m,val,value
        save(t,k,name,truth,predict(winner,test),start,
             param=key,grid=grid,trials=trials,opt=opt)

if __name__=='__main__':
    from src.data4 import load,prepare
    db=load()
    with threadpool_limits(4):
        for t in range(4): classical(t,prepare(db,t)[1])

