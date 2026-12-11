"""Dispatch tests use temporary process/receipt fixtures, never real jobs."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import copy
import json
from pathlib import Path
import tempfile
import unittest

from dispatch_npt_remaining import (MD_REL, SYSTEMS, build_queue, dependency_state,
                                    process_state, sha, verify_tier)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class DispatchTests(unittest.TestCase):
    def test_all_156_cycles_are_partitioned_once(self):
        jobs = []
        for tier, count in [('pilot', 20), ('velocity_replicates', 22), ('dwell_check', 5), ('size_check', 5)]:
            for system in SYSTEMS:
                for i in range(count):
                    jobs.append(dict(key=f'{tier}__{system}__{i}', tier=tier, system=system, stages=list(range(7))))
        initial = [dict(tier='pilot', system=s) for s in SYSTEMS]
        initial.append(dict(tier='dwell_check', system='CsPbI3_black'))
        groups = build_queue(jobs, initial)
        self.assertEqual(sum(len(g['job_keys']) for g in groups), 91)
        self.assertEqual(sum(g['stages'] for g in groups), 637)
        self.assertEqual(len(groups), 8)
        self.assertEqual([g['system'] for g in groups if g['tier'] == 'size_check'], SYSTEMS)
        with self.assertRaises(ValueError): build_queue(jobs + [jobs[0]], initial)
        with self.assertRaises(ValueError): build_queue(jobs, initial + [initial[0]])
        with self.assertRaises(ValueError): build_queue(jobs[:-5], initial)
        with self.assertRaises(ValueError): build_queue(jobs + [dict(key='extra', tier='extra', system='SrMnO3', stages=[])], initial)

    def test_actual_process_and_command_are_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); p = root / '123'; p.mkdir()
            receipt = dict(pid=123, command=['python', 'scripts/worker.py', '--resume'])
            (p / 'cmdline').write_bytes(b'python\0scripts/worker.py\0--resume\0')
            (p / 'stat').write_text('123 (python worker) S 1 2 3')
            self.assertTrue(process_state(receipt, root)['live'])
            other = dict(receipt, command=['python', 'scripts/other.py', '--resume'])
            self.assertFalse(process_state(other, root)['live'])
            (p / 'stat').write_text('123 (python worker) Z 1 2 3')
            self.assertFalse(process_state(receipt, root)['live'])
            self.assertFalse(process_state(dict(receipt, pid=456), root)['live'])

    def test_dead_incomplete_dependency_stops_and_live_complete_still_waits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); proc = root / 'proc'; proc.mkdir()
            dep = dict(pid=123, command=['python', 'worker'], name='test', completion='result/completed.json',
                       kind='gpu_experiment', count_field='cases', expected_count=32, protocol_sha256='abc')
            with self.assertRaises(RuntimeError): dependency_state(dep, root, proc)
            save(root / dep['completion'], dict(cases=31, protocol_sha256='abc'))
            with self.assertRaises(ValueError): dependency_state(dep, root, proc)
            save(root / dep['completion'], dict(cases=32, protocol_sha256='abc'))
            self.assertFalse(dependency_state(dep, root, proc)['live'])
            p = proc / '123'; p.mkdir(); (p / 'cmdline').write_bytes(b'python\0worker\0')
            (p / 'stat').write_text('123 (python) R 1 2 3')
            state = dependency_state(dep, root, proc)
            self.assertTrue(state['live']); self.assertTrue(state['completed'])

    def make_tier(self, root):
        md = root / MD_REL
        stages = [dict(index=i, direction='heating', temperature_K=300+i*300) for i in range(2)]
        jobs = [dict(key='test_good', tier='pilot', system='SrMnO3', stages=stages),
                dict(key='test_failed', tier='pilot', system='SrMnO3', stages=stages)]
        save(md / 'protocol.json', dict(jobs=jobs)); protocol_hash = sha(md / 'protocol.json')
        receipts = []
        for stage in stages:
            folder = md / jobs[0]['key'] / f"stage_{stage['index']:02d}_{stage['direction']}_{stage['temperature_K']}K"
            save(folder / 'manifest.json', dict(chunks=['retained raw data']))
            save(folder / 'completed.json', dict(numerical_energy_check_passed=True, manifest_sha256=sha(folder / 'manifest.json')))
            receipts.append(dict(path=str((folder / 'completed.json').relative_to(root)), sha256=sha(folder / 'completed.json')))
        save(md / 'test_good/completed.json', dict(job_key='test_good', protocol_sha256=protocol_hash, stages=receipts))
        save(md / 'test_failed/failed.json', dict(job_key='test_failed', error='registered geometry guard'))
        outcomes = [dict(key=j['key'], terminal=terminal, sha256=sha(md / j['key'] / terminal))
                    for j, terminal in zip(jobs, ['completed.json', 'failed.json'])]
        finish = md / 'pilot__SrMnO3_completed.json'
        value = dict(outcomes=outcomes, protocol_sha256=protocol_hash); save(finish, value)
        return md, finish, value, receipts

    def test_failed_cycles_preserved_and_partial_or_duplicate_coverage_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); md, finish, value, receipts = self.make_tier(root)
            result = verify_tier(root, 'pilot', 'SrMnO3')
            self.assertEqual(result['successful_cycles'], 1)
            self.assertEqual(result['failed_cycles'], ['test_failed'])
            broken = copy.deepcopy(value); broken['outcomes'] = broken['outcomes'][:1]; save(finish, broken)
            with self.assertRaises(ValueError): verify_tier(root, 'pilot', 'SrMnO3')
            broken['outcomes'] *= 2; save(finish, broken)
            with self.assertRaises(ValueError): verify_tier(root, 'pilot', 'SrMnO3')
            save(finish, value)
            p = md / 'test_good/completed.json'; good = json.loads(p.read_text()); good['stages'].pop(); save(p, good)
            value['outcomes'][0]['sha256'] = sha(p); save(finish, value)
            with self.assertRaises(ValueError): verify_tier(root, 'pilot', 'SrMnO3')

    def test_raw_manifest_tampering_is_not_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); md, finish, value, receipts = self.make_tier(root)
            p = (root / receipts[0]['path']).with_name('manifest.json')
            save(p, dict(chunks=['different data']))
            with self.assertRaises(ValueError): verify_tier(root, 'pilot', 'SrMnO3')


if __name__ == '__main__':
    unittest.main()
