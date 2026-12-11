"""Verify the completed original-source CUDA build without changing runtime jobs."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import datetime
import hashlib
import json
import os
import subprocess
import zipfile

ROOT = Path('/GenSIvePFS/users/yzhding/srt')
BASE = ROOT / '.physics-packages/qe_gpu_build_20261118_v2'
OUT = ROOT / 'results/qe_gpu_build_verified_20261118'
read = lambda p: json.loads(p.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    assert not OUT.exists()
    completed = read(BASE / 'completed.json')
    protocol = read(BASE / 'protocol.json')
    assert completed['compiled'] and not completed['numerical_parity_completed']
    assert sha(BASE / 'protocol.json') == completed['protocol_sha256']
    binary = Path(completed['executable'])
    assert sha(binary) == completed['executable_sha256']
    for name, field in [('original_source_sha256.json', 'source_manifest_sha256'),
                        ('external_archives_receipt.json', 'external_archives_receipt_sha256'),
                        ('runtime_environment.json', 'runtime_environment_sha256'),
                        ('build/CMakeCache.txt', 'cmake_cache_sha256')]:
        assert sha(BASE / name) == completed[field]
    source = BASE / 'source/q-e-qe-7.5'
    original = read(BASE / 'original_source_sha256.json')
    for name, digest in original.items():
        assert sha(source / name) == digest
    externals = read(BASE / 'external_archives_receipt.json')
    counts = {}
    for name, record in externals.items():
        assert record['requested_upstream_commit'] == protocol['external_revisions'][name]['commit']
        assert record['archive_url'] == protocol['external_revisions'][name]['archive_url']
        assert sha(BASE / 'archives' / (name + '.tar.gz')) == record['archive_sha256']
        manifest = BASE / (name + '_archive_content.json')
        assert sha(manifest) == record['content_manifest_sha256']
        content = read(manifest)
        for relative, identity in content.items():
            path = source / 'external' / name / relative
            if 'symlink' in identity:
                assert path.is_symlink() and os.readlink(path) == identity['symlink']
            else:
                assert sha(path) == identity['sha256']
        head = subprocess.check_output(['git', '-C', str(source / 'external' / name), 'rev-parse', 'HEAD'], text=True).strip()
        assert head == record['local_import_head']
        counts[name] = len(content)
    cache = (BASE / 'build/CMakeCache.txt').read_text()
    flags = {}
    for line in cache.splitlines():
        if line and not line.startswith(('#', '//')) and '=' in line and ':' in line:
            key, value = line.split('=', 1)
            flags[key.split(':', 1)[0]] = value
    expected = dict(QE_ENABLE_CUDA='ON', QE_ENABLE_OPENACC='ON', QE_ENABLE_OPENMP='ON',
                    QE_ENABLE_MPI='OFF', QE_ENABLE_MPI_GPU_AWARE='OFF', CMAKE_BUILD_TYPE='Release')
    for name, value in expected.items():
        assert flags[name] == value, (name, flags.get(name))
    env = dict(os.environ, **read(BASE / 'runtime_environment.json'))
    libraries = subprocess.check_output(['ldd', str(binary)], env=env, text=True)
    assert 'not found' not in libraries and 'libcudart' in libraries and 'libcufft' in libraries
    cpu = ROOT / '.physics-packages/qe-7.5/bin/pw.x'
    assert sha(cpu) == '1d66c7856f5d6b3cd9c66b8578e01512b16bbe907b4360e54234890712ccd6a1'
    launch = read(BASE / 'launch.json')
    proc = Path('/proc') / str(launch['pid'])
    assert not proc.exists() or not proc.joinpath('cmdline').read_bytes(), 'Build still active'
    OUT.mkdir()
    (OUT / 'linked_libraries_verified.txt').write_text(libraries)
    result = dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), build_verified=True,
                  executable_sha256=sha(binary), original_QE_files_verified=len(original),
                  external_files_verified=counts, required_CMake_flags=expected, cpu_binary_unchanged=True,
                  source_completion_sha256=sha(BASE / 'completed.json'),
                  scope='Original-source build and runtime library validation only. Local external Git import commits are not upstream commit identities. Numerical CPU/GPU comparisons are a separate live panel; no production reference or controlled speedup claim.')
    (OUT / 'audit.json').write_text(json.dumps(result, indent=2))
    files = [OUT / 'audit.json', OUT / 'linked_libraries_verified.txt', Path(__file__)]
    files += [BASE / name for name in ['protocol.json', 'completed.json', 'launch.json',
               'runtime_environment.json', 'original_source_sha256.json', 'external_archives_receipt.json',
               'external_revisions_ready.json', 'build/CMakeCache.txt', 'logs/configure.log',
               'logs/build_pw.log', 'logs/linked_libraries.log']]
    files += [BASE / (name + '_archive_content.json') for name in externals]
    with zipfile.ZipFile(OUT / 'audit_evidence.zip', 'x', zipfile.ZIP_DEFLATED) as z:
        manifest = {}
        for path in files:
            relative = str(path.relative_to(ROOT))
            z.write(path, relative)
            manifest[relative] = sha(path)
        z.writestr('manifest.json', json.dumps(manifest, indent=2))
    print(json.dumps(dict(**result, archive_sha256=sha(OUT / 'audit_evidence.zip'), archive_files=len(files))))


if __name__ == '__main__':
    main()
