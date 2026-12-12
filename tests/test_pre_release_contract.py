from pathlib import Path
import ast
import json
import unittest
ROOT=Path(__file__).resolve().parents[1]
class TestVascNetRelease(unittest.TestCase):
    def test_all_python_parses(self):
        paths=list(ROOT.rglob('*.py'))
        self.assertGreaterEqual(len(paths),30)
        for f in paths:
            with self.subTest(path=str(f.relative_to(ROOT))):
                ast.parse(f.read_text(encoding='utf-8-sig'),filename=str(f))
    def test_revised_paper_title_and_scope(self):
        readme=(ROOT/'README.md').read_text()
        self.assertIn('rPPG-VascNet: Multi-Task Learning for Blood Pressure and Arterial Stiffness Estimation', readme)
        self.assertIn('P4',readme)
        self.assertIn('no full-development refit',readme.lower())
        self.assertNotIn('Final fitting described in manuscript: Stage 2 for 118 epochs',readme)
        self.assertTrue((ROOT/'preprocessing/qcv2/07_final_preflight_v2.py').is_file())
        self.assertTrue((ROOT/'stage1/model_stage1.py').is_file())
        self.assertTrue((ROOT/'stage2/model_stage2.py').is_file())
        self.assertTrue((ROOT/'stage3/model_stage3.py').is_file())
    def test_provenance_manifest_complete(self):
        info=json.loads((ROOT/'provenance/VASCNET_P4_SOURCE_SHA256.json').read_text())
        self.assertEqual(len([p for p in info['source_files_sha256'] if p.startswith('stage2/')]),12)
        self.assertEqual(len([p for p in info['source_files_sha256'] if p.startswith('stage3/')]),17)
