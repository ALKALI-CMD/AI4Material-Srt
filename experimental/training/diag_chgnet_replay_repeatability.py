"""Factorized same-host CHGNet inference repeatability diagnostic.

Keep the failed original replay intact. Compare both package environments,
default and deterministic float32, two repeats, all three selected checkpoints,
and all 30 test structures. No retraining or tolerance relaxation.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time

ROOT = Path('/GenSIvePFS/users/yzhding/srt')
BASE = ROOT / 'results/clean_checkpoint_replay_20261118'
ENV = ROOT / '.reproduction/clean_20261118'
OUT = ROOT / 'results/chgnet_replay_repeatability_20261118'
AUDIT = ROOT / 'results/clean_checkpoint_replay_audit_20261118/audit.json'
TASKS = ['energy_eV_per_atom', 'forces_eV_per_A', 'stress_GPa', 'magnetic_muB']
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
read = lambda p: json.loads(p.read_text())
now = lambda: datetime.datetime.now(datetime.timezone.utc).isoformat()


def dump(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def verify(protocol):
    assert sha(Path(__file__)) == protocol['source_sha256']
    assert sha(AUDIT) == protocol['failure_audit_sha256']
    assert sha(BASE / 'protocol.json') == protocol['replay_protocol_sha256']
    for name, digest in read(BASE / 'protocol.json')['copied_sha256'].items():
        assert sha(BASE / name) == digest


def register():
    audit = read(AUDIT)
    assert audit['independent_audit_completed'] and not audit['prediction_parity_passed']
    original = read(BASE / 'protocol.json')
    runs = [run for run in original['runs'] if run['variant'] == 'chgnet_efsm']
    assert len(runs) == 3
    OUT.mkdir(exist_ok=False)
    protocol = dict(at_utc=now(), runs=runs, repeats=2, frames_per_model=30,
        environments={'working': str(ROOT / '.venv-gpu/bin/python'), 'clean': str(ENV / 'venv/bin/python')},
        modes=['float32_default', 'float32_deterministic'], expected_predictions=720,
        source_sha256=sha(Path(__file__)), failure_audit_sha256=sha(AUDIT),
        replay_protocol_sha256=sha(BASE / 'protocol.json'),
        comparison_tolerances=original['comparison_tolerances']['chgnet'],
        score_absolute_tolerance=original['score_absolute_tolerances']['chgnet'],
        deterministic_acceptance='Require componentwise bit equality across repeats and environments; also report the unchanged original tolerances for every comparison. A new deterministic pass never changes the original failed replay.',
        controls='Same float32 weights, geometry, integer graph, original evaluator and test rows. Record both environments, package versions, all CHGNet Python/native extension hashes, graph hashes, exact canonical parameter bytes, and torch backend flags. Only deterministic-algorithm and required CUBLAS workspace settings differ between modes. Fix Python/NumPy/torch seeds to 1729 before each model repetition.',
        resources=dict(cuda_visible_devices='0', cpu_threads=2, min_free_gpu_MiB=24000),
        scope='Inference repeatability diagnosis on the same host, not retraining, independent hardware, physical accuracy, or replacement of historical results.')
    dump(OUT / 'protocol.json', protocol)
    verify(protocol)
    print(json.dumps(dict(registered=True, expected_predictions=720, protocol_sha256=sha(OUT/'protocol.json'))))


def tensor_hash(values):
    digest = hashlib.sha256()
    for key, value in sorted(values.items()):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(json.dumps([key, str(array.dtype), list(array.shape)]).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def condition(environment, mode):
    import gc
    import importlib.metadata as md
    import random
    import numpy as np
    import torch
    import atomlens
    import chgnet
    from pymatgen.core import Structure
    protocol = read(OUT / 'protocol.json')
    verify(protocol)
    assert environment in protocol['environments'] and mode in protocol['modes']
    assert Path(sys.prefix) == Path(protocol['environments'][environment]).parent.parent
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '0'
    deterministic = mode == 'float32_deterministic'
    assert os.environ.get('CUBLAS_WORKSPACE_CONFIG') == (':4096:8' if deterministic else None)
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float32)
    torch.use_deterministic_algorithms(deterministic)
    versions = {name: md.version(name) for name in read(ENV/'protocol.json')['installed_versions']}
    assert versions == read(ENV/'protocol.json')['installed_versions']
    package = Path(atomlens.__file__).resolve().parent
    for relative, digest in read(ENV/'protocol.json')['project_source_sha256'].items():
        if relative.startswith('src/atomlens/'):
            assert sha(package / relative[len('src/atomlens/'):]) == digest
    chgnet_path = Path(chgnet.__file__).resolve().parent
    module_hashes = {str(path.relative_to(chgnet_path)): sha(path) for path in sorted(chgnet_path.rglob('*'))
                     if path.is_file() and path.suffix in ('.py', '.so')}
    sys.path.insert(0, str(BASE / 'evaluation'))
    import evaluate_bounded_test as evaluator
    replay_protocol = read(BASE / 'protocol.json')
    rows = [json.loads(line) for line in (BASE/'reference/test.jsonl').read_text().splitlines() if line.strip()]
    assert len(rows) == 30
    folder = OUT / (environment + '__' + mode)
    folder.mkdir(exist_ok=False)
    runtime = dict(at_utc=now(), python=sys.version, prefix=sys.prefix, atomlens_path=str(package),
        chgnet_path=str(chgnet_path), package_versions=versions, chgnet_module_sha256=module_hashes,
        deterministic=torch.are_deterministic_algorithms_enabled(),
        cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
        torch_threads=torch.get_num_threads(), default_dtype=str(torch.get_default_dtype()),
        cuda_build=torch.version.cuda, cudnn_version=torch.backends.cudnn.version(),
        matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_allow_tf32=torch.backends.cudnn.allow_tf32, gpu=torch.cuda.get_device_name(0))
    dump(folder/'runtime.json', runtime)
    receipts = {}
    for repeat in range(2):
        for run in protocol['runs']:
            name = run['variant'] + '_seed' + str(run['seed']) + '__repeat' + str(repeat)
            while True:
                memory = subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True)
                if int(memory.strip().splitlines()[0]) >= protocol['resources']['min_free_gpu_MiB']:
                    break
                dump(folder/'status.json', dict(phase='waiting_for_GPU_headroom', model=name, pid=os.getpid(), at_utc=now()))
                time.sleep(30)
            random.seed(1729); np.random.seed(1729); torch.manual_seed(1729)
            calc, model = evaluator.restore(run, BASE/'data_root', rows[0]['formula'])
            assert all(x.dtype == torch.float32 for x in model.parameters())
            state_hash = tensor_hash(model.state_dict())
            output_rows = []
            graph_hashes = {}
            for index, row in enumerate(rows):
                dump(folder/'status.json', dict(phase='predicting', model=name, done=index, total=30, pid=os.getpid(), at_utc=now()))
                graph = model.graph_converter(Structure.from_dict(row['structure']))
                fields = ['atomic_number','atom_graph','bond_graph','directed2undirected','undirected2directed',
                          'atom_frac_coord','lattice','neighbor_image']
                graph_hashes[row['frame_id']] = tensor_hash({key: getattr(graph, key) for key in fields})
                del graph
                output_rows.append(evaluator.predict(run, calc, model, row, replay_protocol['scales']))
            assert tensor_hash(model.state_dict()) == state_hash
            prediction_file = folder / (name + '.jsonl')
            with prediction_file.open('x') as stream:
                for row in output_rows:
                    stream.write(json.dumps(row, allow_nan=False) + '\n')
            receipt = dict(run=run, repeat=repeat, frames=30, state_sha256=state_hash,
                           graph_sha256=graph_hashes, predictions_sha256=sha(prediction_file))
            dump(folder/(name+'.json'), receipt)
            receipts[name] = sha(folder/(name+'.json'))
            del calc, model; gc.collect(); torch.cuda.empty_cache()
    verify(protocol)
    dump(folder/'completed.json',dict(at_utc=now(), predictions=180, receipts_sha256=receipts,
                                     runtime_sha256=sha(folder/'runtime.json')))
    dump(folder/'status.json',dict(phase='complete',at_utc=now()))


def run():
    protocol = read(OUT/'protocol.json'); verify(protocol)
    outcomes = []
    for environment, interpreter in protocol['environments'].items():
        for mode in protocol['modes']:
            name = environment + '__' + mode
            env = dict(os.environ,CUDA_VISIBLE_DEVICES='0',PYTHONNOUSERSITE='1',
                       OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',
                       XDG_CACHE_HOME=str(ENV/'cache'),TORCH_HOME=str(ENV/'cache/torch'))
            for key in ['PYTHONPATH','PYTHONHOME','CUBLAS_WORKSPACE_CONFIG']:
                env.pop(key, None)
            if mode == 'float32_deterministic':
                env['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
            command = [interpreter,'-I',str(Path(__file__).resolve()),'--condition',environment,mode]
            dump(OUT/'status.json',dict(phase='running',condition=name,pid=os.getpid(),at_utc=now()))
            with (OUT/(name+'.log')).open('xb') as log:
                child = subprocess.Popen(command,cwd=OUT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                dump(OUT/(name+'_process.json'),dict(pid=child.pid,command=command,at_utc=now()))
                code = child.wait()
            outcomes.append(dict(condition=name,exit_code=code))
            if code != 0:
                dump(OUT/'status.json',dict(phase='needs_diagnosis',outcomes=outcomes,at_utc=now()))
                raise RuntimeError(name+' failed; preserve raw log')
    verify(protocol)
    dump(OUT/'completed.json',dict(at_utc=now(),conditions=outcomes,predictions=720,
        condition_completion_sha256={row['condition']:sha(OUT/row['condition']/'completed.json') for row in outcomes},
        protocol_sha256=sha(OUT/'protocol.json'),scope=protocol['scope']))
    dump(OUT/'status.json',dict(phase='complete',at_utc=now()))


def launch():
    verify(read(OUT/'protocol.json'))
    if (OUT/'launch.json').exists():
        raise FileExistsError('Already launched')
    command = [sys.executable,str(Path(__file__).resolve()),'--run']
    with (OUT/'worker.log').open('xb') as log:
        worker = subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    receipt = dict(pid=worker.pid,command=command,at_utc=now())
    dump(OUT/'launch.json',receipt); print(json.dumps(receipt))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--register',action='store_true')
    group.add_argument('--launch',action='store_true')
    group.add_argument('--run',action='store_true')
    group.add_argument('--condition',nargs=2)
    args = parser.parse_args()
    if args.register: register()
    elif args.launch: launch()
    elif args.run: run()
    else: condition(*args.condition)
