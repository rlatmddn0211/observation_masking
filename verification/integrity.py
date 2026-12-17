"""Validate review-file hashes, portable links, historical case keys, outcomes and journal totals."""
import csv, hashlib, json, re
from pathlib import Path
from urllib.parse import unquote

root = Path(__file__).resolve().parents[1]


def need(condition, note):
    if not condition:
        raise ValueError(note)


def rows(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def manifest():
    with (root/'provenance/sha256.txt').open(encoding='utf8') as f:
        pairs = [line.rstrip('\n').split('  ',1) for line in f]
    hashes = {name: sha for sha, name in pairs}
    need(len(hashes)==len(pairs),'Duplicate names')
    count=0
    for name,sha in hashes.items():
        path=root/name
        need(path.resolve().is_relative_to(root) and path.is_file() and digest(path)==sha,name)
        if path.suffix!='.md':
            continue
        for link in re.findall(r'\]\(([^)\n]+)\)',path.read_text('utf-8-sig')):
            if link.startswith(('http://','https://','#')):
                continue
            target=(path.parent/unquote(link.split('#')[0])).resolve()
            need(target.is_relative_to(root) and target.exists(),(name,link))
            relative=target.relative_to(root).as_posix()
            need(relative == 'provenance/sha256.txt' or relative in hashes or
                 any(x.startswith(relative+'/') for x in hashes),(name,link))
            count+=1
    copies=list(rows(root/'provenance/original_files.csv'))
    for rec in copies:
        need(hashes[rec['path']]==rec['copy_sha256'],rec['path'])
        if rec['processing']=='exact':
            need(rec['source_sha256']==rec['copy_sha256'],rec['path'])
    for group in ('01_behavioral_observation','02_masking_pilot'):
        for rec in rows(root/group/'provenance.csv'):
            name=group+'/'+rec['file']
            need(hashes[name]==rec['published_sha256'],name)
    for rec in rows(root/'media/copies.csv'):
        need(hashes[rec['copy']]==rec['sha256'],rec['copy'])
    print('File hashes',len(hashes),'relative links',count,'original records',len(copies))


def records():
    s=root/'original'
    a=next(s.glob('96_*/results/*/analysis/through_1024000/case_results.csv'))
    b=next(s.glob('98_*/results/*/analysis/A/case_results.csv'))
    reference={}
    repeats=0
    for path in (a,b):
        for r in rows(path):
            if r['task'] not in ('DO','BP'):
                continue
            t=int(r['relative_step'])
            k=(r['parent'],r.get('future','F01') if t else '00',r['arm'],t,r['task'],r['physical_case_id'])
            if k in reference:
                need(t==0 and reference[k]==int(r['success_any']), k)
                repeats+=1
            reference[k]=int(r['success_any'])
    for rec in rows(root/'verification/source/episodes.csv'):
        t=int(rec['relative_step'])
        k=(rec['parent'],rec['future'] if t else '00',rec['arm'] if t else 'SHARED_START',t,rec['task_id'],rec['physical_case_id'])
        need(reference.pop(k)==int(rec['success_any']),k)
    need(not reference and repeats==256,'case coverage')
    print('Case keys and success_any match, shared initial rows',repeats)


def costs():
    folder=root/'04_repeatability'
    snap=json.loads((folder/'snapshot.json').read_text(encoding='utf8'))
    records=list(rows(folder/'cost_journals.csv'))
    need(len(records)==len({r['folder'] for r in records}), 'journal duplicate')
    for study,totals in snap['summary'].items():
        group=[r for r in records if r['study']==study]
        for key,total in totals.items():
            if key.startswith('completed_'):
                kind='parent' if key=='completed_parents' else 'continuation'
                found=sum(bool(r['receipt_sha256']) and r['kind']==kind for r in group)
            else:
                found=sum(int(r[key]) for r in group)
            need(found==total,(study,key,found,total))
    print('Journal receipts',len(records),'matched snapshot',snap['snapshot_utc'])


if __name__=='__main__':
    manifest()
    records()
    costs()
