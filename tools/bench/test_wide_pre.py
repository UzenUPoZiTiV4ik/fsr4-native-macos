# SPDX-License-Identifier: MIT
import json
from pathlib import Path
import unittest

from wide_pre import widen, rg_projection


class WidePreTests(unittest.TestCase):
    def test_rg_projection(self):
        base = Path(__file__).resolve().parents[2] / 'build'
        caches = list(base.glob('fsr412_1080_di1_lm1_jm0_cs0_ae0_o1_up0_pc1_v*/pre.metal'))
        if not caches:
            self.skipTest('Stage a manual-exposure Lite cache first')
        for pre in caches:
            source = pre.read_text()
            prepare = pre.with_name('prepare_color.metal').read_text()
            result = rg_projection(source, prepare)
            self.assertNotIn('rw_reprojected_color', result)
            self.assertNotIn('r_prepared_color', result)
            self.assertEqual(result.count('r_input_color.read('), 4)
            self.assertIn('fsr412AcrossX', result)
            self.assertIn('projectWide(fsr412Local', result)
            with self.assertRaises(ValueError):
                rg_projection(source.replace('15392u', '30752u'), prepare)

    def test_mapping(self):
        # 256 feature vectors form 64 cells, each receiving 16 distinct bytes.
        for stride in (15392, 30752):
            expected = {y * stride + x * 16 + c for y in range(8)
                        for x in range(8) for c in range(16)}
            stores = [pair * 2 * stride + (cell >> 3) * stride + (cell & 7) * 16 + c
                      for pair in range(4) for cell in range(16) for c in range(16)]
            self.assertEqual(len(stores), len(expected))
            self.assertEqual(set(stores), expected)

    def test_staged_inventory(self):
        base = Path(__file__).resolve().parents[2] / 'build/pre-tensor-candidate'
        if not base.exists():
            self.skipTest('Stage the original tensor caches first')
        for model in (411, 412):
            for tier in (1080, 2160):
                cache, = base.glob(f'fsr{model}_{tier}_di1_lm1_jm0_cs0_ae0_o1*pc1*')
                manifest = json.loads((cache / 'bindings.json').read_text())
                source = (cache / ('pre.metal' if model == 411 else 'pre_tile.metal')).read_text()
                wide = widen(source, manifest)
                self.assertNotIn('mppSums', wide)
                self.assertEqual(wide.count('projectWide('), 2)
                self.assertIn('if (all(outputOrigin + 16u', wide)
                self.assertIn('ScratchBuffer._m0[', wide)
                self.assertEqual(wide.count('level(0.0), int2('), 9 if tier == 2160 or model == 412 else 0)
                with self.assertRaises(ValueError):
                    widen(source, dict(manifest, key=manifest['key'].replace('_lm1', '_lm0')))


if __name__ == '__main__':
    unittest.main()
