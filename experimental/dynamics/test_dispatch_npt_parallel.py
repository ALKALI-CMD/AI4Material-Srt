"""Resource boundary and PID-reuse checks for a scheduling-only handoff."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import tempfile
import unittest
import dispatch_npt_parallel_20261118 as d


class SchedulingChecks(unittest.TestCase):
    def setUp(self):
        self.small={'key':'small','tier':'velocity_replicates'}
        self.big={'key':'large','tier':'size_check'}

    def test_second_small_reserves_headroom(self):
        self.assertIsNone(d.admission([self.small],[self.small],49999))
        self.assertEqual(d.admission([self.small],[self.small],50000),self.small)

    def test_large_requires_exclusivity(self):
        self.assertIsNone(d.admission([self.big],[self.small],80000))
        self.assertIsNone(d.admission([self.small],[self.big],80000))
        self.assertIsNone(d.admission([self.big],[],67999))
        self.assertEqual(d.admission([self.big],[],68000),self.big)

    def test_two_worker_limit_and_queue_barrier(self):
        self.assertIsNone(d.admission([self.small],[self.small,self.small],80000))
        self.assertIsNone(d.admission([self.big,self.small],[self.small],80000))
        self.assertIsNone(d.admission([],[],80000))
        self.assertIsNone(d.admission([self.small],[],17999))

    def test_reused_pid_and_zombie_are_not_live(self):
        with tempfile.TemporaryDirectory(dir=d.ROOT/'results') as td:
            root=Path(td);p=root/'77';p.mkdir();cmd=['python','worker.py']
            (p/'cmdline').write_bytes(b'python\0worker.py\0')
            fields=['S']+['0']*18+['1234']+['0']*5
            (p/'stat').write_text('77 (python) '+' '.join(fields))
            receipt=dict(pid=77,command=cmd,start_ticks=1234)
            self.assertTrue(d.state(receipt,root)['live'])
            self.assertFalse(d.state(dict(receipt,start_ticks=1233),root)['live'])
            (p/'cmdline').write_bytes(b'python\0different.py\0')
            self.assertFalse(d.state(receipt,root)['live'])
            (p/'cmdline').write_bytes(b'python\0worker.py\0');fields[0]='Z'
            (p/'stat').write_text('77 (python) '+' '.join(fields))
            self.assertFalse(d.state(receipt,root)['live'])
            self.assertFalse(d.state(dict(pid=78,command=cmd),root)['live'])


if __name__=='__main__':unittest.main()
