"""Reproduce the four tables from analysis 101 with path-redacted copies. Standard library only."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import hashlib
import json
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'original'
STUDY=Path('101_masking_research_status_v1')
SAVED=OLD/STUDY/'results/20261217T060543Z_c1891e3c'
A=Path('98_post_do_auc_replication_v1/results/20261210T045948Z_repeat_44781165/analysis/A')


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def run(tmp):
    with (ROOT/'provenance/original_files.csv').open(encoding='utf8',newline='') as f:
        manifest={row['source']:row for row in csv.DictReader(f)}
    receipt=read(SAVED/'receipt.json')
    evidence=read(OLD/A/'evidence.json')
    expected=dict(receipt['inputs_sha256'])
    for name, digest in evidence['output_sha256'].items():
        expected[(A/name).as_posix()]=digest
    for path,digest in expected.items():
        row=manifest[path]
        require(row['source_sha256']==digest, 'Original fingerprint mismatch '+path)
        require(sha(OLD/path)==row['copy_sha256'], 'Review copy mismatch '+path)
        (tmp/path).parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(OLD/path,tmp/path)
    # Historical receipts use workstation paths. Bind the disposable copy only to
    # independently checked review hashes. Never rewrite the archived receipts.
    for name in evidence['output_sha256']:
        evidence['output_sha256'][name]=manifest[(A/name).as_posix()]['copy_sha256']
    (tmp/A/'evidence.json').write_text(json.dumps(evidence), encoding='utf8')
    runner=tmp/STUDY/'reconcile.py'
    runner.parent.mkdir(exist_ok=True)
    require(sha(SAVED/'reconcile.py')==receipt['source_sha256'],'101 source mismatch')
    shutil.copyfile(SAVED/'reconcile.py',runner)
    subprocess.run([sys.executable,'-I','-B',str(runner)],check=True,cwd=tmp)
    out,=(runner.parent/'results').iterdir()
    for k,v in receipt['outputs_sha256'].items():
        require(sha(SAVED/k)==v and sha(out/k)==v,'101 table differs '+k)
        print('Matched',k,v)


if __name__=='__main__':
    with TemporaryDirectory(prefix='mask101_') as tmp:
        run(Path(tmp))
