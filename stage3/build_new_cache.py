from config_stage3 import *
from data_stage3 import load_stage3_manifest, selected_clip_indices
from protocol_stage3 import load_frozen_protocol
from stage2_bridge import load_stage2_model
from io_utils import sha256_file
import torch, numpy as np, h5py, json, os

def main():
    split, folds, _ = load_frozen_protocol()
    dev=set(map(str,split['development_subjects'])); assert len(dev)==540
    refs,_,_=load_stage3_manifest(); refs=[r for r in refs if r.subject_id in dev]
    assert len(refs)==2777
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    device=torch.device('cuda')
    for f in folds['folds']:
        k=int(f['fold']); assert set(map(str,f['train_subjects'])) | set(map(str,f['val_subjects'])) == dev
        ck=STAGE2_FOLDS_ROOT/f'fold_{k:02d}/checkpoints'/STAGE2_FOLD_CHECKPOINT_NAME
        sha=sha256_file(ck); dirs=[root/f'fold_{k:02d}' for root in (CACHE_ROOT,LATENT_CACHE_ROOT)]
        meta={'checkpoint_sha256':sha,'recordings':len(refs),'scale_to_01':False}
        if all((d/'CACHE_COMPLETE.json').exists() and json.loads((d/'CACHE_COMPLETE.json').read_text())==meta and len(list(d.glob('*.npz')))==len(refs) for d in dirs): continue
        for d in dirs:
            d.mkdir(parents=True,exist_ok=True)
            for p in d.glob('*.npz'): p.unlink()
            (d/'CACHE_COMPLETE.json').unlink(missing_ok=True)
        model=load_stage2_model(ck,device)
        with torch.inference_mode():
            for i,r in enumerate(refs):
                ix=selected_clip_indices(r.n_clips); waves=[]; features=[]
                with h5py.File(r.h5_path,'r') as h:
                    for group in np.array_split(ix,max(1,int(np.ceil(len(ix)/4)))):
                        x=np.stack([np.asarray(h['roi'][int(h['clip_starts'][j]):int(h['clip_starts'][j])+CLIP_LEN]).transpose(3,0,1,2) for j in group]).astype(np.float32)
                        f7=model.forward_late_features(torch.from_numpy(x).to(device))[-1]
                        waves.append(model.decoder(f7).cpu().numpy()); features.append(f7.cpu().numpy())
                name=f'{i:05d}.npz'; common=dict(subject_id=r.subject_id,state=r.state,camera=r.camera,clip_indices=ix)
                for d,key,val in [(dirs[0],'rppg',np.concatenate(waves)),(dirs[1],'f7',np.concatenate(features))]:
                    if not np.isfinite(val).all(): raise RuntimeError('nonfinite cache')
                    np.savez_compressed(d/name,**common,**{key:val})
                if i%100==0: print(f'CACHE fold {k}: {i}/{len(refs)}',flush=True)
        for d in dirs: (d/'CACHE_COMPLETE.json').write_text(json.dumps(meta))
        del model; torch.cuda.empty_cache()
if __name__=='__main__': main()
