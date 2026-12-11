"""Fault injection checks for coverage, summary arithmetic and flag semantics."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import copy
import hashlib
import json
import tempfile
import unittest
import zipfile
import verify_npt_efs_two_seeds_20261119 as v

ROOT = Path(__file__).resolve().parents[2]


class VerificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        candidates = [ROOT / 'artifacts/physical-study-20261117/npt_efs_two_seeds_snapshot_20261119.zip',
                      ROOT / 'results/npt_efs_two_seeds_snapshot_20261119.zip']
        path = next(p for p in candidates if p.exists())
        with zipfile.ZipFile(path) as z:
            manifest = json.loads(z.read('manifest.json')); cls.files = {n: z.read(n) for n in manifest}
        cls.protocol = json.loads(cls.files[v.PANEL + '/protocol.json'])
        cls.coverage = json.loads(cls.files[v.PANEL + '/coverage.json'])
        cls.snapshot = json.loads(cls.files['results/' + v.NAME + '/summary.json'])
        cls.group_key = 'velocity_replicates__LaMnO3__efs_seed29'
        cls.group_path = cls.coverage['groups'][cls.group_key]['path']
        cls.group = json.loads(cls.files[cls.group_path])

    def test_original_coverage(self):
        self.assertEqual(len(v.coverage_check(self.protocol, self.coverage, self.snapshot)), 63)

    def test_required_training_seed_cannot_be_omitted(self):
        c, s = copy.deepcopy(self.coverage), copy.deepcopy(self.snapshot)
        del c['groups'][self.group_key]; c['pending_groups'].append(self.group_key); c['completed_groups'] -= 1
        s['pending_groups'] = c['pending_groups']; s['completed_groups'] -= 1
        with self.assertRaises(AssertionError): v.coverage_check(self.protocol, c, s)

    def test_pending_original_group_cannot_disappear(self):
        c, s = copy.deepcopy(self.coverage), copy.deepcopy(self.snapshot)
        c['pending_groups'].pop(); s['pending_groups'] = c['pending_groups']
        with self.assertRaises(AssertionError): v.coverage_check(self.protocol, c, s)

    def test_joint_pass_does_not_imply_Q2_pass(self):
        row = next(r for r in self.group['rows'] if r['both_passed'] and not v.q2_pass(r))
        v.stage_flags(row)
        self.assertTrue(row['both_passed']); self.assertFalse(v.q2_pass(row))

    def test_inconsistent_joint_flag_rejected(self):
        row = copy.deepcopy(self.group['rows'][0]); row['both_passed'] = not row['both_passed']
        with self.assertRaises(AssertionError): v.stage_flags(row)

    def corrupted_summary(self, mutation):
        files = dict(self.files); c = copy.deepcopy(self.coverage); group = copy.deepcopy(self.group)
        mutation(group)
        files[self.group_path] = json.dumps(group).encode()
        c['groups'][self.group_key]['sha256'] = v.sha(files[self.group_path])
        files[v.PANEL + '/coverage.json'] = json.dumps(c).encode()
        parent = ROOT / 'tmp'; parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='npt_fault_test_', dir=parent) as scratch:
            assert Path(scratch).resolve().is_relative_to(parent.resolve())
            path = Path(scratch) / 'synthetic_fault.zip'
            with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
                for name, raw in files.items(): z.writestr(name, raw)
                z.writestr('manifest.json', json.dumps({n: v.sha(raw) for n, raw in files.items()}))
            # All container hashes are internally valid. The numerical check,
            # not a stale ZIP checksum, must reject the intentionally wrong sum.
            with self.assertRaises(AssertionError): v.verify(path, v.sha(path.read_bytes()))

    def test_wrong_mean_rejected_after_valid_rehash(self):
        def mutate(g): g['stage_comparisons'][0]['fields']['volume_A3_per_atom']['mean_of_three_means'] += .1
        self.corrupted_summary(mutate)

    def test_wrong_sample_SD_rejected_after_valid_rehash(self):
        def mutate(g): g['stage_comparisons'][0]['fields']['volume_A3_per_atom']['sample_SD_of_three_means'] += .1
        self.corrupted_summary(mutate)

    def test_nan_summary_rejected_after_valid_rehash(self):
        def mutate(g): g['stage_comparisons'][0]['fields']['volume_A3_per_atom']['mean_of_three_means'] = float('nan')
        self.corrupted_summary(mutate)

    def test_wrong_heating_cooling_difference_rejected(self):
        def mutate(g): g['within_cycle_heating_cooling'][0]['cooling_minus_heating']['volume_A3_per_atom'] += .1
        self.corrupted_summary(mutate)


if __name__ == '__main__': unittest.main(verbosity=2)
