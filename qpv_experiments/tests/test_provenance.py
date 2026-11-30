import unittest

from enreditto_timing.provenance import source_hashes, verify_source_hashes


class ProvenanceTests(unittest.TestCase):
    def test_both_packages_are_fingerprinted(self):
        hashes = source_hashes()
        self.assertIn("qpv/backends.py", hashes)
        self.assertIn("enreditto_timing/simulation.py", hashes)
        verify_source_hashes(hashes)

    def test_legacy_paths_are_resolved_but_changed_hashes_rejected(self):
        hashes = source_hashes()
        verify_source_hashes({"runtime.py": hashes["qpv/runtime.py"]})
        for prefix in ("ton/", "qpv/ton/", "qpv_research/ton/"):
            with self.subTest(prefix=prefix):
                verify_source_hashes({prefix + "model.py": hashes["enreditto_timing/timing_model.py"],
                                      prefix + "study.py": hashes["enreditto_timing/timing_study.py"]})
        verify_source_hashes({"qpv_research/provenance.py": hashes["enreditto_timing/provenance.py"]})
        with self.assertRaisesRegex(ValueError, "historical source differs"):
            verify_source_hashes({"ton/model.py": "changed-source"})
