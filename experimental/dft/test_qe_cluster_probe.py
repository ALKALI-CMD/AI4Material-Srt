"""Fail-closed interpretation of actual communication-probe result shapes."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import json
import tempfile
import unittest
import qe_cluster_probe_20261119 as probe


class ProbeResultTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.folder=Path(self.temp.name)
        self.rows=[dict(kind='mpi_collective',rank=i,size=2,sum=3,rounds=16,
            elements_per_round=131072,errors=0,total_errors=0) for i in [0,1]]
        self.receipts=[dict(rank=i,hostname=f'worker{i}',physical_host_fingerprint_sha256=f'node{i}',
            qe_dependencies={'no_missing_libraries':True},CUDA_VISIBLE_DEVICES='') for i in [0,1]]
    def tearDown(self):self.temp.cleanup()
    def evaluate(self,local=False,code=0,prefix=''):
        for i,r in enumerate(self.receipts):(self.folder/f'rank_{i:02d}.json').write_text(json.dumps(r))
        return probe.summarize(self.folder,prefix+'\n'.join(map(json.dumps,self.rows)),code,local)
    def test_observed_MPI_leading_NUL_is_counted(self):
        r=self.evaluate(prefix='\x00');self.assertTrue(r['passed']);self.assertEqual(r['leading_nul_prefix_bytes'],1)
    def test_two_workers_and_two_nodes(self):
        r=self.evaluate();self.assertTrue(r['passed']);self.assertTrue(r['distinct_physical_host_fingerprints_observed']);self.assertFalse(r['production_QE_numerical_validation_performed'])
    def test_local_preflight_is_not_cross_node_proof(self):
        for r in self.receipts:r.update(hostname='onehost',physical_host_fingerprint_sha256='one')
        r=self.evaluate(local=True);self.assertTrue(r['passed']);self.assertFalse(r['distinct_worker_hostnames_observed']);self.assertFalse(r['distinct_physical_host_fingerprints_observed'])
    def test_two_containers_can_share_one_physical_node(self):
        for r in self.receipts:r['physical_host_fingerprint_sha256']='same'
        r=self.evaluate();self.assertTrue(r['passed']);self.assertFalse(r['distinct_physical_host_fingerprints_observed'])
    def test_missing_physical_identity_stays_unknown(self):
        for r in self.receipts:r['physical_host_fingerprint_sha256']=None
        r=self.evaluate();self.assertTrue(r['passed']);self.assertFalse(r['distinct_physical_host_fingerprints_observed'])
    def test_duplicate_collective_rank_rejected(self):
        self.rows[1]['rank']=0;self.assertFalse(self.evaluate()['passed'])
    def test_missing_receipt_rejected(self):
        self.receipts.pop();self.assertFalse(self.evaluate()['passed'])
    def test_failed_allreduce_rejected(self):
        self.rows[1]['sum']=2;self.assertFalse(self.evaluate()['passed'])
    def test_payload_error_rejected(self):
        self.rows[0]['errors']=1;self.assertFalse(self.evaluate()['passed'])
    def test_global_error_rejected(self):
        self.rows[1]['total_errors']=1;self.assertFalse(self.evaluate()['passed'])
    def test_timeout_rejected(self):self.assertFalse(self.evaluate(code=124)['passed'])
    def test_gpu_exposure_rejected(self):
        self.receipts[0]['CUDA_VISIBLE_DEVICES']='0';self.assertFalse(self.evaluate()['passed'])
    def test_unavailable_QE_library_rejected(self):
        self.receipts[1]['qe_dependencies']['no_missing_libraries']=False;self.assertFalse(self.evaluate()['passed'])
    def test_same_worker_in_cluster_mode_rejected(self):
        for r in self.receipts:r['hostname']='same'
        self.assertFalse(self.evaluate()['passed'])


if __name__=='__main__':unittest.main()
