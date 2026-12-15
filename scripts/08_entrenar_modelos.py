"""Baseline temporal: LSTM, BiLSTM, GRU, TCN. Clasificación de clips completos."""
import argparse, json, random, copy, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, average_precision_score, confusion_matrix
ROOT=Path(__file__).resolve().parents[1]; BASE=ROOT/'datasets'/'fallvision'
class Model(nn.Module):
    def __init__(self,kind,n):
        super().__init__();self.kind=kind
        if kind=='TCN':
            self.convs=nn.ModuleList([nn.Conv1d(n if i==0 else 64,64,3,padding=2**i,dilation=2**i) for i in range(4)]);self.head=nn.Linear(64,1)
        else:
            self.rnn=(nn.GRU if kind=='GRU' else nn.LSTM)(n,64,num_layers=2,batch_first=True,dropout=.2,bidirectional=kind=='BiLSTM');self.head=nn.Linear(128 if kind=='BiLSTM' else 64,1)
    def forward(self,x,l):
        if self.kind=='TCN':
            mask=(torch.arange(x.size(1),device=x.device)[None,:]<l.to(x.device)[:,None])[:,None,:];z=x.transpose(1,2)
            for conv in self.convs: z=torch.relu(conv(z))*mask
            z=z.sum(2)/l.to(x.device)[:,None]
        else:
            packed=nn.utils.rnn.pack_padded_sequence(x,l.cpu(),batch_first=True,enforce_sorted=False);_,h=self.rnn(packed)
            if isinstance(h,tuple): h=h[0]
            z=torch.cat([h[-2],h[-1]],1) if self.kind=='BiLSTM' else h[-1]
        return self.head(z).squeeze(1)
def evaluate(model,loader,device,loss):
    model.eval(); ys=[]; ps=[]; total=0
    with torch.no_grad():
        for x,l,y in loader:
            z=model(x.to(device),l);total+=loss(z,y.to(device)).item()*len(y);ys.extend(y.tolist());ps.extend(z.sigmoid().cpu().tolist())
    return np.array(ys),np.array(ps),total/len(ys)
def metrics(y,p,threshold=.5):
    pred=p>=threshold;return dict(accuracy=accuracy_score(y,pred),precision=precision_score(y,pred,zero_division=0),recall=recall_score(y,pred,zero_division=0),f1=f1_score(y,pred,zero_division=0),pr_auc=average_precision_score(y,p),confusion=confusion_matrix(y,pred,labels=[0,1]).tolist())
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',type=Path,default=BASE/'dataset_baseline'/'dataset.npz');p.add_argument('--salida',type=Path,default=BASE/'modelos_baseline');p.add_argument('--modelos',nargs='+',choices=['LSTM','BiLSTM','GRU','TCN'],default=['LSTM','BiLSTM','GRU','TCN']);p.add_argument('--epochs',type=int,default=50);p.add_argument('--batch',type=int,default=64);p.add_argument('--patience',type=int,default=8);p.add_argument('--cpu',action='store_true');p.add_argument('--sin-mlflow',action='store_true');args=p.parse_args()
    if min(args.epochs,args.batch,args.patience)<1:p.error('Parámetros positivos requeridos')
    if not args.cpu and not torch.cuda.is_available():raise SystemExit('CUDA no disponible; usar --cpu solo si se desea')
    device=torch.device('cpu' if args.cpu else 'cuda');torch.set_num_threads(2);print('Dispositivo:',device)
    if not args.sin_mlflow:
        import mlflow
        mlflow.set_tracking_uri('sqlite:///'+(ROOT/'mlflow.db').resolve().as_posix());mlflow.set_experiment('FallVision-baseline')
    from contextlib import nullcontext
    with np.load(args.dataset,allow_pickle=False) as d: X=d['X']; L=d['lengths']; Y=d['y']; S=d['split']; names=d['features'].tolist()
    assert np.isfinite(X).all() and (L>0).all() and (L<=X.shape[1]).all()
    datasets={k:TensorDataset(torch.from_numpy(X[S==k]),torch.from_numpy(L[S==k]),torch.from_numpy(Y[S==k].astype('float32'))) for k in ['train','val','test']}
    for k in datasets:
        if len(set(Y[S==k]))!=2:raise ValueError('Partición sin ambas clases: '+k)
    # No scaler fit on validation/test. Inputs already geometric coordinates and binary masks.
    loaders={k:DataLoader(v,batch_size=args.batch,shuffle=False) for k,v in datasets.items()};args.salida.mkdir(parents=True,exist_ok=True);results=[]
    for kind in args.modelos:
        random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
        train=DataLoader(datasets['train'],batch_size=args.batch,shuffle=True,generator=torch.Generator().manual_seed(42))
        model=Model(kind,X.shape[-1]).to(device);opt=torch.optim.AdamW(model.parameters(),lr=.001);loss=nn.BCEWithLogitsLoss(pos_weight=torch.tensor((Y[S=='train']==0).sum()/(Y[S=='train']==1).sum(),dtype=torch.float32,device=device));best=-1;wait=0;start=time.time();history=[]
        with (nullcontext() if args.sin_mlflow else mlflow.start_run(run_name=kind)):
            if not args.sin_mlflow:mlflow.log_params(dict(model=kind,epochs=args.epochs,batch=args.batch,patience=args.patience,lr=.001,seed=42,features=len(names),label_scope='clip'))
            for epoch in range(1,args.epochs+1):
                model.train();total=0
                for x,l,y in train:
                    opt.zero_grad();z=model(x.to(device),l);err=loss(z,y.to(device));err.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();total+=err.item()*len(y)
                y,pred,vl=evaluate(model,loaders['val'],device,loss);m=metrics(y,pred);record=dict(epoch=epoch,train_loss=total/len(train.dataset),val_loss=vl,val_f1=m['f1'],val_pr_auc=m['pr_auc']);history.append(record);print(kind,record,flush=True)
                if not args.sin_mlflow:mlflow.log_metrics({k:v for k,v in record.items() if k!='epoch'},step=epoch)
                if m['pr_auc']>best+1e-6:best=m['pr_auc'];state=copy.deepcopy(model.state_dict());best_epoch=epoch;wait=0
                else:wait+=1
                if wait>=args.patience:break
            model.load_state_dict(state);y,pred,_=evaluate(model,loaders['val'],device,loss);threshold=max(np.linspace(.1,.9,81),key=lambda t:(metrics(y,pred,t)['f1'],-abs(t-.5)));val=metrics(y,pred,threshold)
            path=args.salida/(kind+'.pt');torch.save(dict(state_dict={k:v.cpu() for k,v in state.items()},kind=kind,n_features=len(names),features=names,threshold=float(threshold),fps=30,label_scope='clip'),path);pd.DataFrame(history).to_csv(args.salida/(kind+'_history.csv'),index=False)
            result=dict(model=kind,best_epoch=best_epoch,threshold=float(threshold),seconds=time.time()-start,**{'val_'+k:v for k,v in val.items() if k!='confusion'});results.append(result)
            if not args.sin_mlflow:mlflow.log_metrics({k:v for k,v in result.items() if k!='model'});mlflow.log_artifact(str(path))
    # Select model on validation only, then evaluate test once.
    winner=max(results,key=lambda r:r['val_pr_auc']);ck=torch.load(args.salida/(winner['model']+'.pt'),map_location=device,weights_only=True);model=Model(ck['kind'],ck['n_features']).to(device);model.load_state_dict(ck['state_dict']);y,pred,_=evaluate(model,loaders['test'],device,loss);test=metrics(y,pred,ck['threshold']);pd.DataFrame(results).to_csv(args.salida/'comparativa.csv',index=False);(args.salida/'resultado_test.json').write_text(json.dumps({'winner':winner,'test':test},indent=2));print('GANADOR',winner,'TEST',test)
if __name__=='__main__': main()
