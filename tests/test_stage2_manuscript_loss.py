"""Stage 2 revised-paper objective (data-free, synthetic)."""
import hashlib
import json
import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('CAL_RUN_ROOT', '/tmp/rppg_vascnet_source_tests')
os.environ['CAL_WAVE'] = '0'
sys.path.insert(0, str(ROOT/'stage2'))
import config_stage2 as cfg
from losses_stage2 import RPPGPhysioCompositeLoss, pearson_per_sample
import torch

class TestStage2P4Loss(unittest.TestCase):
    def test_original_source_sha256(self):
        manifest=json.loads((ROOT/'provenance/VASCNET_P4_SOURCE_SHA256.json').read_text())
        for rel,sha in manifest['source_files_sha256'].items():
            if not rel.startswith('stage2/'):
                continue
            with self.subTest(file=rel):
                self.assertEqual(hashlib.sha256((ROOT/rel).read_bytes()).hexdigest(),sha)

    def test_active_corr_only_weights(self):
        self.assertEqual(cfg.W_CORR,1.)
        self.assertEqual(cfg.W_WAVE,0.)
        for name in ['W_DERIVATIVE','W_SPECTRUM','W_BAND','W_STD',
                     'W_MORPH_D1','W_MORPH_D2','W_MORPH_MULTISCALE','AUX_WEIGHT']:
            self.assertEqual(getattr(cfg,name),0.,name)
        self.assertEqual(cfg.K_FOLDS,10)
        self.assertEqual(cfg.EPOCHS,120)
        self.assertEqual(cfg.PATIENCE,18)
        self.assertFalse(cfg.SCALE_TO_01)

    def test_loss_is_exact_negative_pearson_and_gradients(self):
        torch.manual_seed(17)
        pred=torch.randn(2,128,requires_grad=True)
        target=torch.randn(2,128)
        aux=[torch.randn(2,128,requires_grad=True) for _ in range(3)]
        value,parts=RPPGPhysioCompositeLoss()(
            {'rppg':pred,'aux_rppg':aux},target,torch.tensor([24.,30.]))
        expected=(1.0-pearson_per_sample(pred,target)).mean()
        self.assertTrue(torch.allclose(value,expected,atol=1e-6))
        value.backward()
        self.assertTrue(bool(torch.isfinite(pred.grad).all()))
        for x in aux:
            self.assertTrue(x.grad is None or bool((x.grad==0).all()))

    def test_f7_contract(self):
        old=cfg.STAGE1_MODEL_PY
        try:
            cfg.STAGE1_MODEL_PY=ROOT/'stage1'/'model_stage1.py'
            from model_stage2 import Stage2RPPGModel
            model=Stage2RPPGModel().eval()
        finally:
            cfg.STAGE1_MODEL_PY=old
        with torch.no_grad():
            x=torch.randn(1,3,8,32,32)
            pred=model(x)
            f7=model.forward_late_features(x)[-1]
        self.assertEqual(tuple(pred['rppg'].shape),(1,8))
        self.assertEqual(tuple(f7.shape),(1,8,64))
