"""Extract only the pose, event and distance fields used by the review videos.
Usage: python media/extract_media.py LEGACY_ROOT NEW_EMPTY_DIRECTORY
"""
import csv, hashlib, json, shutil, sys
from pathlib import Path

import numpy as np

root, dst = map(Path, sys.argv[1:3])
media = dst/'media'
for folder in ('motions', 'clips', 'recordings'):
    (media/folder).mkdir(exist_ok=False, parents=True)
c81 = root/'81_basic_sac_observation_campaign_v1/results/20261102T085036Z_observation_8e858967'
c96 = root/'96_event_aligned_mask_confirmation_v1/results/20261204T060541Z_alignment_7df90628'
c98 = root/'98_post_do_auc_replication_v1/results/20261210T045948Z_repeat_44781165'
c99 = root/'99_mask_effect_source_analysis_v1/results/20261214T064742Z_mask_effect_ae06d6b0'
v103 = root/'103_masking_trajectory_viewer_v1/results/20261217T063413Z_09455a'
v104 = root/'104_masking_clips_v1/results/20261217T065326288338Z'
proof = {}

def record(p):
    rel = p.relative_to(root).as_posix()
    if rel not in proof:
        with p.open('rb') as f:
            proof[rel] = hashlib.file_digest(f, 'sha256').hexdigest()
    return proof[rel]

def load(p):
    record(p)
    return json.loads(p.read_text(encoding='utf-8-sig'))

def read(p):
    record(p)
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

cases = {(camp, r['initial_case_id']): r for camp in (c81,c96,c98)
         for r in load(camp/'evaluation_cases/manifest.json')['cases']}
assert record(c96/'evaluation_cases/manifest.json') == record(c98/'evaluation_cases/manifest.json')
labels = {(r['parent'],r.get('future','F01'),r['arm'],int(r['relative_step']),r['case']):r
          for p in (c96/'analysis/through_1024000/case_results.csv', c98/'analysis/A/case_results.csv')
          for r in read(p) if int(r['relative_step'])}
metrics = {r['trajectory_sha256']: r for r in read(c99/'do_case_phases.csv')}
receipt = load(v104/'receipt.json')
assert receipt['verified'] and record(v103/'masking_comparison.mp4') == receipt['sha256']
assert record(v104.parent.parent/'split.py') == receipt['script_sha256']
record(v103/'spec.json')
record(v103/'assets.json')
record(root/'98_post_do_auc_replication_v1/diagnose.py')
def first(mask):
    return int(mask.argmax())+1 if mask.any() else None

rows = []
def add(path, slot, model, seed, cond, k, case, reason, clip_source=None, known=None):
    task = case[:2]
    camp = c81 if seed == '' else c96 if seed=='F01' else c98
    key = (model,seed,cond,k,case)
    panel = cases[camp,case]
    initial = panel['initial_state']
    t = 1_000_000+k
    d = camp/'runs'/model if camp==c81 else camp/'segments'/f'{k:07}'/f'{model}_{seed}_{cond}'
    p = d/'evaluation_transitions'/f'{t}_{case}.npz'
    digest = record(p)
    meta = load(p.with_suffix('.json'))
    assert meta['trajectory']['sha256']==digest and meta['rows']==500
    physical = panel['physical_case_id']
    assert meta['physical_case_id']==physical and meta['initial_case_id']==case and meta['checkpoint_id']==t
    with np.load(p,allow_pickle=False) as z:
        assert np.array_equal(z['episode_step'], np.arange(1,501))
        assert np.allclose(np.diff(z['simulation_time']), .0125, atol=1e-9, rtol=0)
        assert np.allclose(z['obs_raw'][0],initial['observation'],rtol=0,atol=1e-8)
        assert np.allclose(z['goal'],initial['goal'],rtol=0,atol=1e-10)
        assert np.array_equal(z['qpos'][:,9], z['joint_position'])
        assert np.array_equal(z['success_step'], z['info_success'])
        assert np.isin(z['success_step'],[0,1]).all()
        q = np.vstack([initial['qpos'], z['qpos']])
        close = np.linalg.norm(z['next_obs_raw_actual'][:,:3]-z['object_pos'],axis=1)*1000
        contact = z['robot_object_contact_pairs']>0
        success = z['success_step'].astype(bool)
        packed = media/'motions'/(digest[:16]+'.npz')
        assert not packed.exists()
        np.savez_compressed(packed, q=q, rand_vec=initial['rand_vec'], goal=initial['goal'],
                            tcp=z['tcp'], obj=z['object_pos'], distance_mm=close,
                            contact=contact, success=success)
    mm = (q[0,9]-q[1:,9])*1000
    a = first(close<=30) if task=='DO' else None
    c = first(contact)
    advance = None
    if task=='DO' and c and c+80<=500:
        advance = float(mm[c-1:c+80].max()-mm[c-1])
    progress = int(advance>=5) if advance is not None else None
    hit = int(success.any())
    if digest in metrics:
        r = metrics[digest]
        assert [r[f] for f in ('first_approach_step','first_contact_step','contact_1s_ge_5mm','success_any')] == [
            '' if x is None else str(x) for x in (a,c,progress,hit)]
    if known:
        assert digest==known['trajectory']['sha256'] and hit==known['success']
        assert first(success)==known['first'] and c==known['first_contact']
        assert np.isclose(mm.max(),known['max_mm'])
    if k:
        lab=labels[key]
        assert physical==lab['physical_case_id'] and hit==int(lab['success_any'])
        assert p.name==lab['trajectory'].replace('\\','/').split('/')[-1]
    row = dict(video=path, panel=slot, model=model, seed=seed, condition=cond, step=k,
               train_step=t, task=task, case_id=case, physical_case_id=physical,
               source_run=camp.name, episode=meta['episode_id'], trajectory=p.relative_to(root).as_posix(),
               trajectory_sha256=digest, motion=packed.relative_to(dst).as_posix(),
               fps=40, frame_mapping='0-19:reset|20-519:t=frame-19|520-559:t=500', camera=task+'_close',
               rendering='103_to_104_copy' if known else 'offline_qpos',
               video_source=clip_source.relative_to(root).as_posix() if clip_source else '',
               selection=reason, first_entry_30mm=a, min_hand_handle_mm=round(float(close.min()),5) if task=='DO' else None,
               first_contact=c, contact_samples=int(contact.sum()), after_contact_1s_open_mm=advance,
               after_contact_1s_ge_5mm=progress, max_joint_progress_mm=float(mm.max()),
               first_success=first(success), success_any=hit, success_steps=int(success.sum()), success_final=int(success[-1]),
               checked_99=int(digest in metrics))
    rows.append(row)
    if camp==c81:
        vid=d/'videos'/f'{t}_{case}.mp4'
        v=load(vid.with_suffix('.json'))
        assert v['camera']=='corner' and v['fps']==20 and v['frame_to_episode_step']==list(range(0,501,5))
        record(vid)
        dest=media/'recordings'/f'{model}_{vid.name}'
        shutil.copyfile(vid,dest)
        rows.append(dict(row,video=dest.relative_to(dst).as_posix(),fps=20,frame_mapping='0-100:t=frame*5',
                         rendering='recording_81_copy',camera='corner',panel=1,video_source=vid.relative_to(root).as_posix()))
    return str(hit)

scenes = load(v103/'scenes.json')
for entry,scene in zip(receipt['clips'],scenes,strict=True):
    video = v104/'clips'/entry['file']
    assert record(video)==entry['sha256'] and entry['decoded_matching_frames']==560
    shutil.copyfile(video,media/'clips'/video.name)
    for slot,panel in enumerate(scene['panels'],1):
        add('media/clips/'+video.name,slot,scene['parent'],panel['future'],panel['arm'],
            scene['k']*1000,scene['case'],'사후 선택 · '+scene['title'],video,panel)
extra = [
    ('08_DO_R03_R05', '81에서 영상이 지정된 두 DO 사례의 출발 모델별 접근 비교', '0000',
     [(m,'','PRETRAIN',0,c) for c in ('DO_E00','DO_E01') for m in ('R03','R05')]),
    ('09_DO_R06_F01_F02_F03', '사후 선택 · R06 +256k에서 후속 시드별 반전과 동률', '100010',
     [('R06',f,a,256000,'DO_95E26') for a in ('POST','SHUFFLE') for f in ('F01','F02','F03')]),
    ('10_BP_R08_recovery', '사후 선택 · R08 F03에서 POST 관측 유지와 SHUFFLE 상실 후 회복', '111101',
     [('R08','F03',a,k,'BP_95E06') for a in ('POST','SHUFFLE') for k in (128000,256000,512000)])
]
for name,reason,expected,tracks in extra:
    bits = ''.join(add(f'media/clips/{name}.mp4',slot,*track,reason) for slot,track in enumerate(tracks,1))
    assert bits==expected, (name,bits)
with (dst/'media_index.csv').open('x',encoding='utf8',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
with (media/'source_sha256.csv').open('x',encoding='utf8',newline='') as f:
    writer=csv.writer(f,lineterminator='\n')
    writer.writerow(['source','sha256'])
    writer.writerows(sorted(proof.items()))
print(len(rows),'video panels;',len(proof),'source files')
