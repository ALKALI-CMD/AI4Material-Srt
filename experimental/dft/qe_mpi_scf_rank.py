"""Set a separate FFTW trace for each actual MPI rank, then exec frozen QE."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import json
import os
import socket
import sys

import diagnose_qe_mpi_scf_sensitivity_20261119 as panel


def configuration(p, case, parent):
    rank = int(parent['OMPI_COMM_WORLD_RANK'])
    size = int(parent['OMPI_COMM_WORLD_SIZE'])
    if size != case['MPI_ranks'] or not 0 <= rank < size:
        raise ValueError('MPI rank/world size differs from the registered case')
    folder = panel.ROOT / case['folder']
    if not folder.resolve().is_relative_to(panel.OUT.resolve()):
        raise ValueError('Rank output must stay inside this experiment')
    env = dict(parent)
    env.pop('ATOMLENS_QE_EIGEN_FLOOR', None)
    env.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               LD_PRELOAD=p['fftw_interposer'], ATOMLENS_FFTW_MODE='estimate',
               ATOMLENS_FFTW_LOG=str(folder / f'plans_rank{rank:03d}.jsonl'),
               TMPDIR=str(folder / 'tmp'), XDG_CACHE_HOME=str(folder / 'cache'))
    command = [p['executable'], '-nk', str(case['pools']), '-in', str(folder / 'input.in')]
    return rank, size, folder, env, command


def main(protocol, name):
    path = Path(protocol).resolve()
    if path != (panel.OUT / 'protocol.json').resolve():
        raise ValueError('Unexpected protocol location')
    p = panel.read(path); panel.verify(p)
    case = next(c for c in p['cases'] if c['name'] == name)
    rank, size, folder, env, command = configuration(p, case, os.environ)
    trace = Path(env['ATOMLENS_FFTW_LOG'])
    if trace.exists():
        raise FileExistsError('Existing rank trace retained; no implicit restart')
    stat = (Path('/proc') / str(os.getpid()) / 'stat').read_text().split(') ', 1)[1].split()
    keys = ['CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
            'LD_PRELOAD', 'ATOMLENS_FFTW_MODE', 'ATOMLENS_FFTW_LOG', 'HWLOC_COMPONENTS', 'TMPDIR', 'XDG_CACHE_HOME']
    receipt = dict(at_utc=panel.now(), pid=os.getpid(), start_ticks=int(stat[19]), rank=rank, size=size,
                   hostname=socket.gethostname(), qe_command=command,
                   protocol_sha256=panel.sha(path), input_sha256=panel.sha(folder / 'input.in'),
                   environment={k: env[k] for k in keys})
    with (folder / f'rank_{rank:03d}.json').open('x') as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
        stream.write('\n')
    os.execve(command[0], command, env)


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise ValueError('Expected protocol path and registered case name')
    main(*sys.argv[1:])
