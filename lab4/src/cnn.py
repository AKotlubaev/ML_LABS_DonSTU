import torch
from torch import nn
import numpy as np
from src.learn import decode,score,save
from pathlib import Path
import time

def network(k,n):
    conv = nn.Conv2d
    if k==6:
        layers = [conv(3,16,5,2,2),nn.ReLU()]
    elif k==7:
        layers = [conv(3,24,3,1,1),nn.ReLU(),
                  conv(24,32,3,2,1),nn.ReLU(),
                  conv(32,48,3,2,1),nn.ReLU()]
    else:
        layers = []
        for a,b in [(3,32),(32,64),(64,128)]:
            layers.extend([conv(a,b,3,padding=1),nn.BatchNorm2d(b),
                           nn.ReLU(),nn.MaxPool2d(2)])
    base = nn.Sequential(*layers)
    width = base.eval()(torch.zeros(1,3,32,32)).numel()
    return nn.Sequential(base,nn.Flatten(),nn.Dropout(.3),nn.Linear(width,n))

def train(t,k,data):
    start = time.perf_counter()
    torch.manual_seed(12)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    hardware = torch.cuda.get_device_name() if device=='cuda' else 'CPU'
    print(hardware,flush=True)
    (x,y),(v,z),(test,truth) = data
    model = network(k,[2,3,3,8][t]).to(device)
    loss = nn.BCEWithLogitsLoss() if t==3 else nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001)
    def target(a):
        return torch.tensor(a,device=device,dtype=torch.long if t<2 else torch.float)
    X,Y,V,Z = target_float(x,device),target(y),target_float(v,device),target(z)
    @torch.no_grad()
    def infer(a):
        model.eval()
        return torch.cat([model(b) for b in a.split(256)])
    def predict(s):
        return decode(s.detach().cpu().numpy(),t)
    history = []
    best = -1
    file = Path(f'models/{t}{k}.pt')
    for epoch in range(20):
        model.train()
        for ids in torch.randperm(len(x),device=device).split(128):
            batch = X[ids]
            if torch.rand(1).item()<.5:
                batch = batch.flip(3)
            optimizer.zero_grad()
            cost = loss(model(batch),Y[ids])
            cost.backward()
            optimizer.step()
        a,b = infer(X),infer(V)
        pred = predict(b)
        quality = score(z,pred,t)
        history.append([loss(a,Y).item(),loss(b,Z).item(),
                        score(y,predict(a),1),score(z,pred,1),quality])
        if quality>best:
            best,chosen = quality,epoch+1
            torch.save(model.state_dict(),file)
    model.load_state_dict(torch.load(file,map_location=device,weights_only=True))
    p = predict(infer(target_float(test,device)))
    save(t,k,'CNN-'+str(k-5),truth,p,start,epoch=chosen,history=history,
         params=sum(p.numel() for p in model.parameters()),hardware=hardware)

def target_float(x,device):
    return torch.as_tensor(x,device=device)

if __name__=='__main__':
    from src.data4 import load,prepare
    db=load()
    for t in range(4):
        data=prepare(db,t)[1]
        for k in range(6,9): train(t,k,data)
