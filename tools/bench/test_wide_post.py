# SPDX-License-Identifier: MIT
import json
from pathlib import Path
import re
import unittest

from stage_wide_post import full, gaussian, lite


class WidePostTests(unittest.TestCase):
    def test_staged_inventory(self):
        root = Path(__file__).resolve().parents[2] / 'build'
        files = list(root.glob('fsr41[12]_*/post_wide.metal'))
        if not files:
            self.skipTest('Stage the wide POST cache first')
        for file in files:
            cache = file.parent
            manifest = json.loads((cache / 'bindings.json').read_text())
            pitch = '15360u' if '_1080_' in cache.name else '30720u'
            is_lite = manifest['version'] == '4.1.2'
            if is_lite:
                source = (cache / 'post_tile.metal').read_text()
                body, table = lite(source, pitch)
                self.assertEqual(table, (cache / 'post_wide.bin').read_bytes())
                self.assertEqual(len(table), 512)
                self.assertEqual([int(v) for v in re.findall(r'fsr412TapBase \+ (\d+)u', body)],
                                 [49*y+x for y in range(3) for x in range(3)])
                with self.assertRaises(ValueError):
                    lite(source.replace('_2842 = _2705;', '_2842 = 0;'), pitch)
            else:
                source = (cache / 'post_mpp.metal').read_text()
                body = full(source, pitch)
                self.assertNotIn('fsr411PostMppResult', body)
                self.assertLess(body.index('threadgroup_barrier'), body.index('if (origin.y >= rows)'))
                with self.assertRaises(ValueError):
                    full(source, '64u')
            if is_lite or pitch == '30720u':
                body = gaussian(body, is_lite)
                self.assertIn('const float2 skew', body)
            if is_lite and 'post_tile_inline' in manifest['kernels']:
                import sys
                sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
                from fsr412.optimization import inline_tile_color
                body = inline_tile_color(body, (cache / 'prepare_color.metal').read_text(), 'post')
            self.assertTrue(file.read_text().startswith(body))


if __name__ == '__main__':
    unittest.main()
