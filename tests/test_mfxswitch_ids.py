import unittest

from tools.installer import build_app


class UpscalerModelIDs(unittest.TestCase):
    def test_invalid_base_ids(self):
        for base in ("lossy2", "mfx.unassigned", None, [], build_app.FSR_FULL):
            with self.subTest(base=base), self.assertRaises(ValueError):
                build_app.validate_upscaler_models([
                    {"id": build_app.FSR_FULL, "derivedFrom": base}
                ])

    def test_base_need_not_be_installed(self):
        build_app.validate_upscaler_models([
            {"id": "custom", "derivedFrom": build_app.FSR_LITE}
        ])

    def test_reserved_namespace(self):
        with self.assertRaises(ValueError):
            build_app.validate_upscaler_models([{"id": "mfx.unassigned"}])
