"""Обучение и независимая оценка. Индексы времени начинаются с нуля."""
from pathlib import Path
import copy, json, joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.optimize import curve_fit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, BaggingRegressor, GradientBoostingRegressor

torch.set_num_threads(1)
out = Path('output')
for folder in ['models','graphs','logs','predictions']:
    (out/folder).mkdir(exist_ok=True, parents=True)
# 1.1
data = pd.read_excel('data/Lab3_Dataset.xlsx', header=1).iloc[:,66:72]
data.columns = list('abcdey')
assert data.shape == (1000,6) and np.isfinite(data.values).all()
X = data.values[:,:5]
y = data.y.values

# 1.2
def samples(h):
    t = np.arange(len(y)-h)
    targets = np.column_stack([y[t+k] for k in range(1,h+1)])
    # Все элементы вектора ответа принадлежат одной части ряда.
    masks = [(t+1>=lo) & (t+h<hi) for lo,hi in
             [(0,700),(700,850),(850,1000)]]
    return t, targets, masks

# 1.3
corr = data.iloc[:700].corr()
aligned = pd.DataFrame(np.c_[X[:699],y[1:700]],columns=list('abcde')+['y+1']).corr()
j = np.argmax(abs(aligned.values[:-1,-1]))
corr.to_csv(out/'correlation.csv')
aligned.to_csv(out/'forecast_correlation.csv')

# 1.6
def quadratic(x,*params):
    # Аддитивная квадратичная поверхность по пяти координатам
    return params[0] + x @ params[1:6] + (x*x) @ params[6:]

def classic(name,x,z):
    if name == 'Curve':
        params,_ = curve_fit(quadratic,x,z,p0=np.zeros(11),method='trf')
        return params
    return name.fit(x,z)

def options():
    return {
        # 1.4
        'Simple':[LinearRegression()],
        # 1.5
        'Multiple':[LinearRegression()],
        'Curve':['Curve'],
        # 2.1
        'KNN':[KNeighborsRegressor(k,weights=w)
               for k in (3,10,30) for w in ('uniform','distance')],
        # 2.2
        'SVR':[SVR(C=c,kernel=k,epsilon=e) for k in ('rbf','linear')
               for c in (0.1,1,10) for e in (.01,.1)],
        # 2.3
        'Tree':[DecisionTreeRegressor(max_depth=d,random_state=12)
                for d in (3,6,10,None)],
        # 3.1
        'Forest':[RandomForestRegressor(n_estimators=n,max_depth=d,random_state=12)
                  for n in (40,100) for d in (4,10,None)],
        # 3.2
        'Bagging':[BaggingRegressor(n_estimators=n,max_samples=f,random_state=12)
                   for n in (30,60) for f in (.6,.9,1.)],
        # 3.3
        'Boost':[GradientBoostingRegressor(n_estimators=100,learning_rate=r,
                                          max_depth=d,random_state=12)
                 for d in (2,4) for r in (.05,.15)]
    }

def metrics(a,b):
    err = a-b
    r = np.corrcoef(a.ravel(),b.ravel())[0,1] if np.ptp(b)>1e-10 else np.nan
    return [abs(err).mean(),(err**2).mean(),r]

def train_net(name,x,z,h,setting,base):
    widths,act,loss,opt,lr = setting
    torch.manual_seed(12)
    layers = []
    size = 5
    for width in widths:
        layers.extend([nn.Linear(size,width),act()])
        size = width
    layers.append(nn.Linear(size,h))
    if name == 'SLP':
        layers.append(act())
    net = nn.Sequential(*layers)
    optimizer = opt(net.parameters(),lr=lr)
    criterion = loss()
    a,b,c = [torch.tensor(v,dtype=torch.float32) for v in (x,z,base)]
    tr,va,_ = masks
    history = []
    best = np.inf
    for epoch in range(1,401):
        optimizer.zero_grad()
        value = criterion(net(a[tr])+c[tr],b[tr])
        value.backward()
        optimizer.step()
        with torch.no_grad():
            row = [epoch]
            for m in (tr,va):
                pred = net(a[m])+c[m]
                err = (pred-b[m])*unit
                row.extend([criterion(pred,b[m]).item(),err.abs().mean().item(),
                            err.square().mean().item()])
            history.append(row)
            if row[-1]<best:
                best = row[-1]
                state = copy.deepcopy(net.state_dict())
                stop = epoch
            if epoch-stop>=65:
                break
    net.load_state_dict(state)
    return net, (net(a)+c).detach().numpy(), history, stop

# 4.1
architectures = {'SLP':[()],
                 # 4.2
                 'MLP':[(32,),(32,16)],
                 # 4.3
                 'Deep':[(64,32,16)], 'Residual':[(64,32,16)]}
settings = [(nn.ReLU,nn.MSELoss,torch.optim.Adam,.01),
            (nn.SiLU,nn.L1Loss,torch.optim.AdamW,.005),
            (nn.LeakyReLU,nn.MSELoss,torch.optim.RMSprop,.005)]
rows, trials, horizons = [],[],[]
for h in (1,7):
    t,Y,masks = samples(h)
    train,val,test = masks
    for scaled in (0,1):
        sx = StandardScaler(with_mean=bool(scaled),with_std=bool(scaled)).fit(X[t[train]])
        sy = StandardScaler(with_mean=bool(scaled),with_std=bool(scaled)).fit(y[:700,None])
        x = sx.transform(X[t])
        z = sy.transform(Y.reshape(-1,1)).reshape(Y.shape)
        unit = sy.scale_[0] if scaled else 1.
        methods = options() if h==1 else {}
        for name,widths in architectures.items():
            acts = settings if name!='SLP' else [(nn.Identity,*settings[0][1:]),
                   (nn.LeakyReLU,*settings[1][1:]),(nn.PReLU,*settings[2][1:])]
            methods[name] = [(w,*s) for w in widths for s in acts]
        for name,grid in methods.items():
            key = f'{name}_{h}_{scaled}'
            xx = x[:,[j]] if name=='Simple' else x
            best = np.inf
            for cfg in grid:
                history,stop,count = [],0,0
                if name in architectures:
                    base = sy.transform(y[t,None]) if name=='Residual' else np.zeros((len(t),1))
                    model,p,history,stop = train_net(name,x,z,h,cfg,base)
                    count = sum(v.numel() for v in model.parameters())
                    desc = ' '.join(getattr(v,'__name__',str(v)) for v in cfg)
                else:
                    model = classic(cfg,xx[train],z[train,0])
                    p = (quadratic(xx,*model) if name=='Curve' else model.predict(xx))[:,None]
                    desc = str(cfg).replace('\n',' ')
                pred = sy.inverse_transform(p.reshape(-1,1)).reshape(Y.shape).astype(float)
                score = metrics(Y[val],pred[val])[1]
                trials.append([key,desc,stop,score])
                if score<best:
                    best = score
                    winner = model,pred,history,stop,count,desc
            model,pred,history,stop,count,desc = winner
            joblib.dump((model,sx,sy),out/'models'/f'{key}.joblib')
            if history:
                pd.DataFrame(history,columns='epoch loss MAE MSE val_loss val_MAE val_MSE'.split()).to_csv(
                    out/'logs'/f'{key}.csv',index=False)
            np.savez(out/'predictions'/key,t=t,Y=Y,p=pred,split=np.select(masks,[1,2,3],0))
            # 5.4
            rows.append([key,name,h,scaled,*metrics(Y[test],pred[test]),best,count,stop,desc])
            for k in range(h):
                horizons.append([key,k+1,*metrics(Y[test,k],pred[test,k])])
            print(key,rows[-1][4:7],flush=True)

# 5.5
results = pd.DataFrame(rows,columns='ID Model H Scale MAE MSE r Val_MSE Params Epoch Setting'.split())
results.to_csv(out/'summary.csv',index=False)
with pd.ExcelWriter(out/'results_Comparison.xlsx',engine='openpyxl') as book:
    for label,table in [('Итоги',results),('По шагам',pd.DataFrame(horizons,columns='ID Step MAE MSE r'.split())),
                        ('Подбор',pd.DataFrame(trials,columns='ID Setting Epoch Val_MSE'.split()))]:
        table.to_excel(book,sheet_name=label,index=False)
        sheet = book.sheets[label]
        sheet.freeze_panes = 'B2'
        sheet.auto_filter.ref = sheet.dimensions
        for col in sheet.columns:
            sheet.column_dimensions[col[0].column_letter].width = min(90,max(14,max(len(str(c.value)) for c in col)+2))
        for row in list(sheet.rows)[1:]:
            for cell in row:
                if isinstance(cell.value,float):
                    cell.number_format = '0.000000'
# 5.6
print(results.groupby('H').MSE.agg(['min','max']))
