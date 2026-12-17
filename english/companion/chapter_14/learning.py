"""T15 learned nonlinear features: explicit NumPy backprop and Adam."""
import argparse,csv,json,platform,time
from pathlib import Path
import numpy as np
from ..chapter_13.sr import dataset,scene,degrade,patches,targets,assemble,fit_linear,bilinear

def initialize(seed=1505,hidden=16):
    rng=np.random.default_rng(seed)
    return {'W1':rng.normal(0,.2,(10,hidden)),'W2':rng.normal(0,.01,(hidden+1,4))}

def augmented_dataset(seeds):
    high=[np.fliplr(scene(s)) if s%2 else scene(s) for s in seeds]
    return np.concatenate([patches(degrade(a)) for a in high]),np.concatenate([targets(a) for a in high])

def forward(x,model):
    h=np.tanh(x@model['W1']);f=np.column_stack([h,np.ones(len(x))]);out=x[:,4,None]+f@model['W2']
    return out,(h,f)

def loss_grad(x,y,model):
    out,(h,f)=forward(x,model);diff=out-y;g=2*diff/diff.size
    return float(np.mean(diff**2)),{'W2':f.T@g,'W1':x.T@((g@model['W2'][:-1].T)*(1-h*h))}

def train(x,y,vx,vy,seed=1505,freeze_features=False,epochs=180,patience=30):
    model=initialize(seed);initial={k:v.copy() for k,v in model.items()};m={k:np.zeros_like(v) for k,v in model.items()};v={k:np.zeros_like(a) for k,a in model.items()};rng=np.random.default_rng(seed+1);step=0;curve=[];best=None;best_loss=float('inf');stale=0
    for epoch in range(epochs):
        order=rng.permutation(len(x))
        for start in range(0,len(x),288):
            idx=order[start:start+288];_,grads=loss_grad(x[idx],y[idx],model);step+=1
            for key,g in grads.items():
                if freeze_features and key=='W1':continue
                m[key]=.9*m[key]+.1*g;v[key]=.999*v[key]+.001*g*g
                model[key]-=.003*(m[key]/(1-.9**step))/(np.sqrt(v[key]/(1-.999**step))+1e-8)
        tl,_=loss_grad(x,y,model);vl,_=loss_grad(vx,vy,model);curve.append({'epoch':epoch+1,'train_mse':tl,'validation_mse':vl})
        if vl<best_loss-1e-7:best_loss=vl;best={k:a.copy() for k,a in model.items()};stale=0;best_epoch=epoch+1
        else:stale+=1
        if stale>=patience:break
    return best,curve,{'selected_epoch':best_epoch,'validation_mse':best_loss,'feature_weight_change_l2':float(np.linalg.norm(best['W1']-initial['W1'])),'freeze_features':freeze_features,'optimizer_steps':step}

def experiment(output):
    output.mkdir(parents=True,exist_ok=True);x,y=dataset(range(100,120));vx,vy=dataset(range(200,205));start=time.perf_counter();model,curve,info=train(x,y,vx,vy);duration=time.perf_counter()-start
    frozen,_,frozen_info=train(x,y,vx,vy,freeze_features=True);ax,ay=augmented_dataset(range(100,120));augmented,_,augmentation_info=train(ax,ay,vx,vy);linear=fit_linear(x,y);rows=[]
    for seed in range(300,305):
        high=scene(seed)
        for kind,blur in [('matched',True),('no_blur',False)]:
            low=degrade(high,blur=blur);px=patches(low)
            for name,pred in [('nearest',np.repeat(np.repeat(low,2,0),2,1)),('bilinear',bilinear(low)),('linear',assemble(px@linear,low.shape)),('frozen_features',assemble(forward(px,frozen)[0],low.shape)),('paired_flip',assemble(forward(px,augmented)[0],low.shape)),('learned_features',assemble(forward(px,model)[0],low.shape))]:
                rows.append({'scene':seed,'degradation':kind,'method':name,'interior_linear_mse':float(np.mean((pred[2:-2,2:-2]-high[2:-2,2:-2])**2))})
    assert info['feature_weight_change_l2']>.01 and frozen_info['feature_weight_change_l2']==0
    assert curve[-1]['train_mse']<curve[0]['train_mse']
    checkpoint={'schema':'book-tanh-sr-v1','seed':1505,'input':'3x3 replicated scalar patch plus1, row-major; center index4','output':'center residual to00/01/10/11 phases; linear scalar','weights':{k:v.tolist() for k,v in model.items()},'selection':info}
    (output/'checkpoint.json').write_text(json.dumps(checkpoint,indent=2)+'\n')
    with (output/'learning-curve.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=curve[0]);w.writeheader();w.writerows(curve)
    report={'train_scenes':list(range(100,120)),'validation_scenes':list(range(200,205)),'test_scenes':list(range(300,305)),'configuration':{'hidden':16,'activation':'tanh','optimizer':'Adam','lr':.003,'batch':288,'max_epochs':180,'patience':30,'min_delta':1e-7,'dtype':'float64','loss':'mean all phase squared errors'},'selection':info,'frozen_ablation':frozen_info,'paired_flip_ablation':{'selection':augmentation_info,'transform':'mirror odd-seed HIGH scenes then recompute blur/even-phase LOW; same20 scene groups and patch count, optimizer/selection policy','fairness':'same maximum epochs/batch and stopping policy; observed selected epoch/update counts can differ'},'training_wall_seconds':duration,'runtime':{'python':platform.python_version(),'numpy':np.__version__,'platform':platform.platform()},'rows':rows,'limits':'synthetic scene family; no real-scene or sensor ground-truth claim'}
    (output/'training.json').write_text(json.dumps(report,indent=2)+'\n');print('Trained learned features:',info,'seconds',duration)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);experiment(p.parse_args().output)
