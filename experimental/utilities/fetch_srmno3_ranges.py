"""Resumable verified HTTP ranges for the published SrMnO3 DFT/phonon archive."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import time

import requests
from evaluate_bounded_test import ROOT, dump, read, sha

URL = 'https://archive.materialscloud.org/api/records/g4bh1-ncn83/files/paper_SMO.tar.gz/content'
SIZE = 1088828150
MD5 = '3e19a75089834519ab7a31986e8af347'
CHUNK = 4*1024*1024
FOLDER = ROOT/'data/external/materialscloud_2019_0054'


def fetch(index):
    start = index*CHUNK
    end = min(start+CHUNK, SIZE)-1
    part = FOLDER/'ranges'/f'{index:04d}.bin'
    receipt = part.with_suffix('.json')
    expected = f'bytes {start}-{end}/{SIZE}'
    if part.exists() and receipt.exists():
        saved = read(receipt)
        if (saved['content_range'] != expected or part.stat().st_size != end-start+1 or
                sha(part) != saved['sha256']):
            raise ValueError('Saved range changed: '+str(index))
        return saved
    started = time.time()
    for attempt in range(1, 7):
        try:
            with requests.get(URL, headers={'Range':f'bytes={start}-{end}', 'Accept-Encoding':'identity'},
                              timeout=(15, 45), stream=True) as response:
                if response.status_code != 206 or response.headers.get('Content-Range') != expected:
                    raise ValueError(f'Incorrect range response: {response.status_code}, {response.headers.get("Content-Range")}')
                payload = response.content
                if len(payload) != end-start+1:
                    raise ValueError('Truncated range')
            temporary = part.with_suffix('.tmp'); temporary.write_bytes(payload); temporary.replace(part)
            saved = dict(index=index, bytes=len(payload), content_range=expected,
                         sha256=hashlib.sha256(payload).hexdigest(), attempts=attempt, seconds=time.time()-started)
            dump(receipt, saved)
            return saved
        except Exception:
            if attempt == 6:
                raise
            time.sleep(min(2*attempt, 10))


def main():
    FOLDER.mkdir(exist_ok=True)
    destination = FOLDER/'paper_SMO.tar.gz'
    if destination.exists():
        raise FileExistsError('Archive already exists; inspect published checksum before resuming')
    (FOLDER/'ranges').mkdir(exist_ok=True)
    protocol = dict(url=URL, source_record='https://archive.materialscloud.org/records/g4bh1-ncn83',
                    expected_bytes=SIZE, published_md5=MD5, chunk_bytes=CHUNK, workers=4,
                    script_sha256=sha(Path(__file__)))
    if (FOLDER/'range_protocol.json').exists():
        if read(FOLDER/'range_protocol.json') != protocol:
            raise ValueError('Saved range-download protocol differs')
    else:
        dump(FOLDER/'range_protocol.json', protocol)
    started = time.time(); completed = []
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(fetch, i) for i in range((SIZE+CHUNK-1)//CHUNK)]
            for future in as_completed(futures):
                completed.append(future.result())
                state = dict(phase='downloading', pid=os.getpid(), completed_chunks=len(completed),
                             total_chunks=len(futures), bytes=sum(v['bytes'] for v in completed),
                             expected_bytes=SIZE, seconds=time.time()-started)
                dump(FOLDER/'range_status.json', state); print(json.dumps(state), flush=True)
        digest = hashlib.md5(); full_sha = hashlib.sha256()
        temporary = destination.with_suffix('.assembling')
        with temporary.open('wb') as stream:
            for value in sorted(completed, key=lambda v:v['index']):
                payload = (FOLDER/'ranges'/f'{value["index"]:04d}.bin').read_bytes()
                digest.update(payload); full_sha.update(payload); stream.write(payload)
        if temporary.stat().st_size != SIZE or digest.hexdigest() != MD5:
            raise ValueError('Published archive checksum mismatch; preserve ranges for inspection')
        temporary.replace(destination)
        receipt = dict(**protocol, bytes=SIZE, md5=digest.hexdigest(), sha256=full_sha.hexdigest(),
                       seconds=time.time()-started, completed_unix=time.time(), accepted=True)
        dump(FOLDER/'download_receipt.json', receipt)
        dump(FOLDER/'range_status.json', dict(phase='complete', pid=os.getpid(), bytes=SIZE,
                                            md5=digest.hexdigest(), seconds=time.time()-started))
        print(json.dumps(receipt), flush=True)
    except Exception as exc:
        dump(FOLDER/'range_status.json', dict(phase='failed', pid=os.getpid(), error=repr(exc),
                                            completed_chunks=len(completed), seconds=time.time()-started))
        raise


if __name__ == '__main__':
    main()
