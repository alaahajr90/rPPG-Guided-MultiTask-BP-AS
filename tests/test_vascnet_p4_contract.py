"""P4 active-source data-free checks; no participant-level data."""
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]

class TestP4Source(unittest.TestCase):
    def test_selected_source_hashes(self):
        manifest=json.loads((ROOT/'provenance/VASCNET_P4_SOURCE_SHA256.json').read_text())
        self.assertEqual(manifest['selected_stage3_source'],'stage3_paired_study/')
        self.assertEqual(manifest['p4_pair_alpha'],1.0)
        for rel,sha in manifest['source_files_sha256'].items():
            with self.subTest(file=rel):
                p=ROOT/rel
                self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),sha)
                ast.parse(p.read_text(encoding='utf-8'),filename=str(p))

    def test_p4_effective_config_and_loss(self):
        code=r"""
import os,sys,torch
sys.path.insert(0,sys.argv[1])
import config_stage3 as cfg
assert cfg.V11_MAE_WEIGHT==1.0
assert (cfg.V11_RMSE_WEIGHT,cfg.V11_CCC_WEIGHT,cfg.V11_VARIANCE_WEIGHT)==(0.,0.,0.)
assert all(abs(x-1/3)<1e-12 for x in
  (cfg.V11_SBP_WEIGHT,cfg.V11_DBP_WEIGHT,cfg.V11_STIFFNESS_WEIGHT))
assert cfg.V14_PAIR_WEIGHT==1.0
assert cfg.V14_DELTA_HUBER_BETA==0.5
assert (cfg.K_FOLDS,cfg.EPOCHS,cfg.PATIENCE)==(10,180,28)
from losses_stage3 import DualPathLossV11
pred=dict(sbp=torch.tensor([1.,0.]),dbp=torch.tensor([0.,2.]),stiffness=torch.tensor([-1.,3.]))
y=torch.tensor([[0.,1.,0.],[0.,0.,1.]])
loss,_=DualPathLossV11()(pred,y)
expected=(torch.mean(torch.abs(pred['sbp']-y[:,0]))+
 torch.mean(torch.abs(pred['dbp']-y[:,1]))+
 torch.mean(torch.abs(pred['stiffness']-y[:,2])))/3
assert torch.allclose(loss,expected)
from paired_loss_v20 import paired_residual_d03_loss_v20
class Dummy:
    def predict_delta_from_pair(self,out,ib,ia,before,after):
        return torch.tensor([0.,0.,0.], requires_grad=True)
base=torch.tensor([1.,1.5],requires_grad=True)
dbp=torch.tensor([0.2,0.5],requires_grad=True)
stiffness=torch.tensor([0.0,0.5],requires_grad=True)
corr=torch.tensor(0.2,requires_grad=True)
o={'sbp':base,'sbp_base_v19':base,'dbp':dbp,'stiffness':stiffness,
   'v19_sbp_corrections':[(0,1,corr)]}
metas=[dict(subject_id='synthetic',state='Before'),dict(subject_id='synthetic',state='After')]
target=torch.tensor([[0.,0.,0.],[1.,1.,1.]])
pair_loss,parts,matched,_=paired_residual_d03_loss_v20(Dummy(),o,target,metas)
assert matched==1
assert torch.isfinite(pair_loss)
pair_loss.backward()
assert base.grad is None or bool((base.grad==0).all()), 'SBP pair residual leaked into base predictor'
assert corr.grad is not None and torch.isfinite(corr.grad)
"""
        env=os.environ.copy()
        env.update(CAL_RUN_ROOT='/tmp/rppg_vascnet_source_tests',CAL_WAVE='0',
                   STAGE3_PAIRED_OUTPUT='/tmp/rppg_vascnet_source_tests/stage3_p4',
                   STAGE3_PAIR_ALPHA='1.0')
        run=subprocess.run([sys.executable,'-c',code,str(ROOT/'stage3')],
                           env=env,capture_output=True,text=True)
        self.assertEqual(run.returncode,0,run.stderr)

    def test_ensemble_script_is_fold_frozen(self):
        source=(ROOT/'stage3/test_P4_ensemble.py').read_text()
        self.assertIn('for f in range(1,11)',source)
        self.assertIn('predfile=DEST',source)
        self.assertIn('prediction_lock.json',source)
        self.assertIn('STAGE3_PAIR_ALPHA=\'1.0\'',source)
        # no held-out evaluation is invoked by this test
