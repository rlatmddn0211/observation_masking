"""Verify all 48 panel references and saved numeric events without the original PC."""
import csv, hashlib, json, subprocess, sys
from pathlib import Path
import numpy as np

media = Path(__file__).resolve().parent
root = media.parent
def read(file):
    with file.open(encoding='utf-8-sig', newline='') as fp:
        return list(csv.DictReader(fp))
def first(mask):
    return str(int(mask.argmax())+1) if mask.any() else ''
def digest(path):
    with path.open('rb') as fh:
        return hashlib.file_digest(fh,'sha256').hexdigest()

if not __debug__:
    raise RuntimeError('Enable Python assertions.')
original = {r['source']:r['sha256'] for r in read(media/'source_sha256.csv')}
for row in read(media/'copies.csv'):
    assert digest(root/row['copy'])==row['sha256'],row['copy']
    if row['source'] in original:
        assert row['source_sha256']==original[row['source']]
    if row['processing']=='byte_copy':
        assert row['source_sha256']==row['sha256']
new = {r['file']:r['sha256'] for r in json.loads((media/'render_receipt.json').read_text('utf8'))['clips']}
panels = read(root/'media_index.csv')
assert len(panels) == 48
assert len(set((r['video'],r['panel']) for r in panels)) == 48
assert len(set(r['motion'] for r in panels)) == 44
expected = {}
if '--labels' in sys.argv:
    expected = {(r['model'],r['seed'],r['condition'],r['step'],r['case_id']):r['success_any']
                for r in read(root/'verification/evaluations.csv')}
    assert len(expected)==17920
    official={r['sha256']:r for r in read(root/'verification/source/episodes.csv')}
cases={}
videos={}
for row in panels:
    assert original[row['trajectory']] == row['trajectory_sha256']
    key = tuple(row[j] for j in ('model','seed','condition','step','case_id'))
    if expected and row['seed']:
        assert expected[key]==row['success_any'], key
    vid = root/row['video']
    if vid not in videos:
        sha = digest(vid)
        assert sha==(original[row['video_source']] if row['video_source'] else new[vid.name])
        videos[vid]=(int(row['fps']),560 if row['fps']=='40' else 101)
    with np.load(root/row['motion'],allow_pickle=False) as z:
        q,hit,contact,dist=z['q'],z['success'],z['contact'],z['distance_mm']
        assert q.shape==(501,10) and hit.shape==contact.shape==dist.shape==(500,)
        if expected and row['seed']:
            rec=official[row['trajectory_sha256']]
            assert rec['physical_case_id']==row['physical_case_id']
            assert rec['success_step_hex']==np.packbits(hit,bitorder='big').tobytes().hex(), key
        initial=(row['physical_case_id'],q[0].tobytes(),z['goal'].tobytes(),z['rand_vec'].tobytes())
        assert initial==cases.setdefault(row['case_id'],initial)
        assert first(contact)==row['first_contact'] and int(contact.sum())==int(row['contact_samples'])
        assert first(hit)==row['first_success'] and int(hit.any())==int(row['success_any'])
        assert int(hit.sum())==int(row['success_steps']) and int(hit[-1])==int(row['success_final'])
        movement=(q[0,9]-q[1:,9])*1000
        assert float(row['max_joint_progress_mm'])==float(movement.max())
        if row['task']=='DO':
            assert first(dist<=30)==row['first_entry_30mm']
            assert round(float(dist.min()),5)==float(row['min_hand_handle_mm'])
        if row['task']=='DO' and first(contact) and int(first(contact))<=420:
            c=int(first(contact))-1
            delta=float(movement[c:c+81].max()-movement[c])
            assert float(row['after_contact_1s_open_mm'])==delta and int(row['after_contact_1s_ge_5mm'])==int(delta>=5)
        else:
            assert not row['after_contact_1s_open_mm'] and not row['after_contact_1s_ge_5mm']
assert len(videos)==14
print('48 panel entries, 44 trajectories, 14 media hashes, 500 steps per trajectory. Labels checked:',bool(expected))
if '--decode' in sys.argv:
    import imageio_ffmpeg
    for file,(fps,count) in videos.items():
        result=subprocess.check_output([imageio_ffmpeg.get_ffmpeg_exe(),'-nostdin','-v','error','-xerror',
            '-threads','2','-i',file,'-map','0:v:0','-fps_mode','passthrough','-threads','1',
            '-f','framecrc','-']).decode('utf8')
        assert f'1/{fps}' in result
        frames=[int(line.split(',')[2]) for line in result.splitlines() if not line.startswith('#')]
        assert frames==list(range(count)), file
        print(file.name, len(frames), 'frames')
