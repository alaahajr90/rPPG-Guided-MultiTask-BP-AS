"""Inference only. Place in calibration/stage3_paired_study/."""
import os, json, hashlib, gc
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
BASE=ROOT/'runs/corr_mae'
P4=ROOT/'runs/stage3_paired_study/P4_pair_10000'
DEST=ROOT/'runs/P4_heldout_ensemble'
os.environ.update(CAL_RUN_ROOT=str(BASE),CAL_WAVE='0',STAGE3_PAIRED_OUTPUT=str(P4),STAGE3_PAIR_ALPHA='1.0')
import numpy as np
import pandas as pd
import torch, h5py
from torch.utils.data import DataLoader
import data_stage3 as data
from config_stage3 import CLIP_LEN, STAGE2_FOLD_CHECKPOINT_NAME
from protocol_stage3 import load_frozen_protocol
from stage2_bridge import load_stage2_model
from model_stage3 import PulseBridgeStage3DualPathV7
from paired_sampler_v11 import PairedSubjectStateBatchSampler
from metrics_stage3 import regression_metrics
from io_utils import sha256_file, torch_load_full

def read(p): return json.loads(p.read_text())
def save(p,obj): p.write_text(json.dumps(obj,indent=2,allow_nan=False))
TARGETS=['sbp','dbp','stiffness']
KEY=['subject_id','state']
COLS=['pred_'+t for t in TARGETS]

def main():
    assert torch.cuda.is_available(), 'CUDA required'
    assert not DEST.exists(), 'Output exists; preserve it and use a new output directory.'
    contract=read(P4/'protocol/stage3_training_contract.json')
    assert contract['paired_loss']['overall_weight']==1.0
    a=contract['absolute_loss']; assert a['mae_weight']==1 and all(a[k]==0 for k in ['rmse_weight','ccc_weight','variance_log_std_weight']) and np.allclose(a['target_weights'],[1/3]*3)
    s2c=read(BASE/'stage2/protocol/stage2_training_contract.json')
    assert s2c['original_v3_loss_weights']==dict(corr=1.,wave=0.,derivative=0.,spectrum=0.,band=0.,std=0.,aux=0.)
    assert all(s2c['added_morphology_loss_weights'][k]==0 for k in ['normalized_d1_shape','normalized_d2_shape','multiscale_shape'])
    for name,sha in contract['code_sha256'].items(): assert sha256_file(Path(__file__).parent/name)==sha, name
    split,folds,_=load_frozen_protocol(); blind=set(map(str,split['blind_test_subjects']))
    paths=[]; audit=[]
    for f in range(1,11):
        name=f'fold_{f:02d}'; d=P4/'folds'/name
        s2=BASE/'stage2/folds'/name/'checkpoints'/STAGE2_FOLD_CHECKPOINT_NAME
        s3=d/'checkpoints/best.pt'
        assert sha256_file(s2)==contract['stage2_fold_checkpoint_sha256'][name]
        assert read(d/'COMPLETED.json')['contract']==contract
        z=torch_load_full(s3); assert z['contract']==contract and z['fold']==f and z['blind_used'] is False
        assert z['target_scaler']==read(d/'target_scaler.json'); del z
        paths.append((name,d,s2,s3)); audit.append(dict(fold=name,stage2_sha256=sha256_file(s2),stage3_sha256=sha256_file(s3),scalers={n:sha256_file(d/n) for n in ['target_scaler.json','amp_feature_scaler.json','phys_morph_feature_scaler.json']}))
    DEST.mkdir(parents=True)
    save(DEST/'frozen_protocol.json',dict(models=audit,ensemble='equal mean in native units',subjects=sorted(blind),bootstrap_n=2000,seed=42,training=False))
    refs,_,_=data.load_stage3_manifest(); refs=[r for r in refs if r.subject_id in blind]
    keys={(r.subject_id,r.state) for r in refs}; assert len(keys)==120 and {s for s,_ in keys}==blind
    assert all({st.lower() for s,st in keys if s==sid}=={'before','after'} for sid in blind)
    assert len({(r.subject_id,r.state,r.camera) for r in refs})==len(refs)
    device=torch.device('cuda'); torch.backends.cudnn.benchmark=False
    data.LATENT_CACHE_ROOT=DEST/'latent_cache'
    # Dummy targets are required by the existing dataset API; never passed to model.
    dummy={k:np.zeros(3,dtype=np.float32) for k in keys}
    frames=[]
    for name,d,s2,s3 in paths:
        print('INFERENCE',name,flush=True)
        wdir=DEST/'wave_cache'/name; ldir=DEST/'latent_cache'/name
        for p in (wdir,ldir): p.mkdir(parents=True)
        model=load_stage2_model(s2,device)
        with torch.inference_mode():
            for i,r in enumerate(refs):
                ix=data.selected_clip_indices(r.n_clips); waves=[]; features=[]
                with h5py.File(r.h5_path,'r') as h:
                    for group in np.array_split(ix,max(1,int(np.ceil(len(ix)/4)))):
                        x=np.stack([np.asarray(h['roi'][int(h['clip_starts'][j]):int(h['clip_starts'][j])+CLIP_LEN]).transpose(3,0,1,2) for j in group]).astype(np.float32)
                        f7=model.forward_late_features(torch.from_numpy(x).to(device))[-1]
                        waves.append(model.decoder(f7).cpu().numpy()); features.append(f7.cpu().numpy())
                common=dict(subject_id=r.subject_id,state=r.state,camera=r.camera,clip_indices=ix)
                for folder,key,val in [(wdir,'rppg',np.concatenate(waves)),(ldir,'f7',np.concatenate(features))]:
                    assert np.isfinite(val).all(); np.savez_compressed(folder/f'{i:05d}.npz',**common,**{key:val})
                if i%50==0: print(name,'CACHE',i,len(refs),flush=True)
        for folder in (wdir,ldir): save(folder/'CACHE_COMPLETE.json',dict(checkpoint_sha256=sha256_file(s2),recordings=len(refs),scale_to_01=False))
        del model; torch.cuda.empty_cache()
        sc=data.TargetScaler.from_state(read(d/'target_scaler.json'))
        amp=data.AmpFeatureScaler.from_state(read(d/'amp_feature_scaler.json'))
        phys=data.PhysMorphFeatureScaler(); q=read(d/'phys_morph_feature_scaler.json'); phys.mean=np.asarray(q['mean']); phys.std=np.asarray(q['std'])
        for scaler in (sc,amp,phys): assert np.isfinite(scaler.mean).all() and np.isfinite(scaler.std).all() and (scaler.std>0).all()
        ds=data.Stage3SubjectStateDataset(wdir,refs,dummy,sc,blind,amp,phys); assert len(ds)==120
        dl=DataLoader(ds,batch_sampler=PairedSubjectStateBatchSampler(ds,8,seed=42),collate_fn=data.subject_state_collate,num_workers=0)
        z=torch_load_full(s3); model=PulseBridgeStage3DualPathV7().to(device); model.load_state_dict(z['model'],strict=True); del z
        model.eval(); model.requires_grad_(False); rows=[]; corrected=0
        with torch.inference_mode():
            for w,p,l,a,h,m,c,_,__,meta in dl:
                out=model(w.to(device),p.to(device),m.to(device),c.to(device),l.to(device),a.to(device),h.to(device))
                out=model.apply_v19_coupled_sbp_correction(out,meta); corrected+=len(out['v19_sbp_corrections'])
                pred=sc.inverse_np(torch.stack([out[t] for t in TARGETS],1).cpu().numpy()); assert np.isfinite(pred).all()
                for info,v in zip(meta,pred): rows.append(dict(subject_id=info['subject_id'],state=info['state'],**dict(zip(COLS,map(float,v)))))
        df=pd.DataFrame(rows).sort_values(KEY); assert len(df)==120 and not df.duplicated(KEY).any() and set(map(tuple,df[KEY].values))==keys
        df.to_csv(DEST/f'{name}_predictions.csv',index=False); frames.append(df.set_index(KEY)); print(name,'DONE; corrected pairs:',corrected,flush=True)
        audit[int(name[-2:])-1]['corrected_pairs']=corrected
        del model,dl,ds; gc.collect(); torch.cuda.empty_cache()
    ensemble=pd.concat(frames).groupby(level=KEY).mean().reset_index(); assert len(ensemble)==120
    predfile=DEST/'ensemble_predictions_frozen.csv'; ensemble.to_csv(predfile,index=False)
    save(DEST/'prediction_lock.json',dict(sha256=sha256_file(predfile),models=audit,reference_labels_read=False))
    print('PREDICTIONS FROZEN; reading references for scoring only',flush=True)
    labels=data.read_labels_for_allowed_refs(refs,blind); assert set(labels)==keys
    for j,t in enumerate(TARGETS): ensemble['true_'+t]=[labels[(s,st)][j] for s,st in ensemble[KEY].values]
    ensemble.to_csv(DEST/'heldout_predictions_with_reference.csv',index=False)
    evaluate(ensemble)

def evaluate(df):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rng=np.random.default_rng(42); ids=sorted(df.subject_id.unique()); samples=rng.integers(0,60,size=(2000,60)); summary=[]; ci=[]
    for t,title,unit in [('sbp','Systolic BP','mmHg'),('dbp','Diastolic BP','mmHg'),('stiffness','Arterial stiffness','dataset-native scale')]:
        a=df.assign(state=df.state.str.lower()).set_index(KEY)
        y=np.array([[a.loc[(s,st),'true_'+t] for st in ['before','after']] for s in ids]); p=np.array([[a.loc[(s,st),'pred_'+t] for st in ['before','after']] for s in ids])
        for scope,Y,P in [('absolute',y,p),('change',y[:,1]-y[:,0],p[:,1]-p[:,0])]:
            met=regression_metrics(Y.ravel(),P.ravel()); summary.append(dict(target=t,scope=scope,n=Y.size,**met))
            vals=[regression_metrics(Y[ix].ravel(),P[ix].ravel()) for ix in samples]
            for k in ['mae','rmse','pearson_r','ccc','bias','std_ratio']:
                v=np.array([m[k] for m in vals]); v=v[np.isfinite(v)]; lo,hi=np.quantile(v,[.025,.975]) if len(v) else (np.nan,np.nan); ci.append(dict(target=t,scope=scope,metric=k,low=lo,high=hi,n=len(v)))
        m=regression_metrics(y.ravel(),p.ravel()); fig,ax=plt.subplots(1,2,figsize=(12,5),layout='constrained')
        for j,(st,marker) in enumerate([('Before','o'),('After','^')]):
            ax[0].scatter(y[:,j],p[:,j],marker=marker,alpha=.75,label=st); ax[1].scatter((y[:,j]+p[:,j])/2,p[:,j]-y[:,j],marker=marker,alpha=.75,label=st)
        lo=min(y.min(),p.min()); hi=max(y.max(),p.max()); pad=(hi-lo)*.05; ax[0].plot([lo-pad,hi+pad],[lo-pad,hi+pad],'k--'); ax[0].set(xlim=(lo-pad,hi+pad),ylim=(lo-pad,hi+pad),xlabel=f'Reference ({unit})',ylabel=f'Prediction ({unit})',title=title+': Reference vs Prediction'); ax[0].set_aspect('equal',adjustable='box'); ax[0].legend()
        ax[0].text(.03,.97,f"MAE={m['mae']:.2f} | r={m['pearson_r']:.3f}\nCCC={m['ccc']:.3f} | n=120",transform=ax[0].transAxes,va='top',bbox=dict(facecolor='white',alpha=.9))
        for k,style in [('bias','-'),('loa_low','--'),('loa_high','--')]: ax[1].axhline(m[k],color='gray' if style=='--' else 'black',linestyle=style)
        ax[1].set(xlabel=f'Mean of reference and prediction ({unit})',ylabel=f'Prediction - reference ({unit})',title=title+': Bland-Altman'); ax[1].text(.97,.97,f"Bias={m['bias']:.2f}\n95% LoA=[{m['loa_low']:.2f}, {m['loa_high']:.2f}]",transform=ax[1].transAxes,ha='right',va='top',bbox=dict(facecolor='white',alpha=.9))
        for ext in ['pdf','png']: fig.savefig(DEST/f'{t}_reference_prediction_bland_altman_P4.{ext}',dpi=300)
        plt.close(fig)
    pd.DataFrame(summary).to_csv(DEST/'heldout_metrics.csv',index=False); pd.DataFrame(ci).to_csv(DEST/'heldout_bootstrap_ci.csv',index=False)
    print(pd.DataFrame(summary)[['target','scope','mae','rmse','pearson_r','ccc','bias','std_ratio']].to_string(index=False)); print('TEST COMPLETE:',DEST,flush=True)

if __name__=='__main__': main()
