"""Reconcile existing masking evidence across the pilot, F01 and A. No policy or simulator imports."""
from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict, Counter
from statistics import mean
import csv, json, sys, time, hashlib, uuid, shutil, traceback

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
C93 = BASE/'93_do_masking_reference_repair_v1/results/20261124T021602Z_repair_41e4f569'
C94 = BASE/'94_do_masking_long_continuation_v1/results/20261127T070345Z_extended_48a49e05'
C96 = BASE/'96_event_aligned_mask_confirmation_v1/results/20261204T060541Z_alignment_7df90628'
C98 = BASE/'98_post_do_auc_replication_v1/results/20261210T045948Z_repeat_44781165'
C99 = BASE/'99_mask_effect_source_analysis_v1/results/20261214T064742Z_mask_effect_ae06d6b0'
A = C98/'analysis/A'
src = {}
def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def track(path):
    src[path.relative_to(BASE).as_posix()]=sha(path)
    return path
def read(path):
    return json.loads(track(path).read_text(encoding='utf-8-sig'))
def rows(path):
    with track(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))
def record(path,data):
    with path.open('x',encoding='utf-8') as f:
        json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)
def save(path,data):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(data[0]))
        w.writeheader()
        w.writerows(data)
def check(ok,msg):
    if not ok: raise ValueError(msg)
def labels(path,n):
    z={}
    for r in rows(path):
        k=(r['parent'],r.get('future','F01') if int(r['relative_step']) else '00',r['arm'],r['task'],int(r['relative_step'])//1000,r['physical_case_id'])
        check(k not in z and r['success_any'] in ('0','1'),'repeated key or missing label')
        z[k]=int(r['success_any'])
    check(len(z)==n,str(path))
    return z
def summarize(z,ts,n,cohort):
    cases=defaultdict(dict)
    for (p,f,a,t,k,i),v in z.items():
        cases[p,f,a,t,k][i]=v
    result=[]
    outcomes={}
    for p,f,a,t,k in sorted(cases):
        if k!=1024:continue
        base=cases[p,'00','SHARED_START',t,0]
        cols=[base]+[cases[p,f,a,t,s] for s in ts[1:]]
        check(all(c.keys()==base.keys() and len(c)==n for c in cols),'physical ID mismatch')
        pos=[sum(c.values()) for c in cols]
        def auc(end):
            return sum((ts[j]-ts[j-1])*(pos[j]+pos[j-1]) for j in range(1,ts.index(end)+1))*50/(n*end)
        losses={i for i in base if base[i] and not cols[-1][i]}
        retained=sum(all(c[i] for c in cols) for i in base)
        gained=sum(not base[i] and cols[-1][i] for i in base)
        rec=pos[0]-len(losses)-retained
        check(pos[-1]==retained+rec+gained and rec>=0,'partition')
        outcomes[p,f,a,t]=losses
        result.append(dict(cohort=cohort,parent=p,future=f,arm=a,task=t,n=n,initial=pos[0],at64=pos[ts.index(64)],at256=pos[ts.index(256)],at512=pos[ts.index(512)],
            at768=pos[-2],final=pos[-1],early_auc_pct=auc(512),auc_pct=auc(1024),always_success=retained,recovered_final=rec,lost=len(losses),gained=gained))
    return result,outcomes

def run(dest):
    t0=time.monotonic()
    for filename in ('src/mask.py','archive.npz','archive_plan.csv','evaluation_cases/manifest.json'):
        check(sha(track(C96/filename))==sha(track(C98/filename)),filename)
    for c in [C96,C98]:
        track(c/'seed_manifest.json')
        track(c/'protocol.json')
    for p in [BASE/'research_archive_through_93_ko.md', BASE/'97_event_aligned_mask_paper_scope_v1/report_ko.md',C93/'preparation.json',C93/'plan.json',C94/'plan.json',C93/'src/mask.py',C94/'src/mask.py',C99/'report_ko.md',C99/'FINAL_STATUS.json',C98/'r06_diagnostic_ko.md',C98/'preparation.json',C96/'input_receipt.json']:
        track(p)
    track(BASE/read(C96/'protocol.json')['source']['baseline_campaign']/'seed_manifest.json')
    check(read(A/'VERIFIED.json')['passed'],'A verification')
    check(all(sha(A/n)==h for n,h in read(A/'evidence.json')['output_sha256'].items()),'A analysis hash')
    z0=labels(C93/'analysis/case_results.csv',3200)
    z1=labels(C94/'analysis/through_1024000/case_results.csv',8320)
    check(z0.items()<=z1.items(),'93 carried into 94')
    z2=labels(C96/'analysis/through_1024000/case_results.csv',12800)
    z3=labels(A/'case_results.csv',18944)
    check({k:v for k,v in z2.items() if k[4]==0}=={k:v for k,v in z3.items() if k[4]==0},'shared start')
    grid=[0,64,128,256,512,768,1024]
    pilot,_=summarize(z1,[0,16,32]+grid[1:],16,'93-94')
    newer,losses=summarize(z2|z3,grid,32,'96 / 98A')
    check(len(pilot)==64 and len(newer)==160,'branch counts')
    for r in newer:r['cohort']='96' if r['future']=='F01' else '98A'
    save(dest/'branch_task.csv',pilot+newer)
    d={(r['parent'],r['future'],r['arm'],r['task']):r for r in newer}
    for r in rows(C99/'paired_contrasts.csv'):
        col='auc_pct' if r['end']=='1024000' else 'early_auc_pct'
        v=[d[r['parent'],r['future'],r[arm],r['task']][col] for arm in ['a','b']]
        check(abs(v[0]-v[1]-float(r['auc_delta_pp']))<1e-7,'99 AUC')
    for r in rows(A/'aucs.csv'):
        v=d[r['parent'],r['future'],r['arm'],r['task']]
        check(abs(v['auc_pct']-float(r['auc_0_1024']))<1e-8 and v['lost']==int(r['endpoint_loss']),'98 AUC')
    groups=defaultdict(list)
    for r in pilot+newer:
        groups[r['cohort'],r['future'] if r['cohort']!='93-94' else 'pilot_both',r['arm'],r['task']].append(r)
    summary=[]
    for (h,f,a,t),rr in sorted(groups.items()):
        check(len(rr)==4,'group size')
        fields = [col for col in rr[0] if col not in ('cohort','parent','future','arm','task')]
        summary.append(dict(cohort=h,future=f,arm=a,task=t,**{col:(mean if 'auc' in col else sum)(x[col] for x in rr) for col in fields}))
    save(dest/'summary.csv',summary)
    pair=[]
    for p in ['R06','R07','R08','R09']:
        for f in ['F01','F02','F03']:
            def both(a):return d[p,f,a,'DO'], d[p,f,a,'BP'],losses[p,f,a,'BP']
            do,bp,lp=both('POST')
            ds,bs,ls=both('SHUFFLE')
            check(bp['initial']==bs['initial']>0,'risk')
            pair.append(dict(parent=p,future=f,DO_early_pp=do['early_auc_pct']-ds['early_auc_pct'],DO_auc_pp=do['auc_pct']-ds['auc_pct'],
              DO_post_final=do['final'],DO_shuffle_final=ds['final'],BP_initial=bp['initial'],BP_post_loss=len(lp),BP_shuffle_loss=len(ls),
              BP_post_only_kept=len(ls-lp),BP_shuffle_only_kept=len(lp-ls),BP_loss_reduction_pp=100*(len(ls)-len(lp))/bp['initial']))
    save(dest/'post_shuffle.csv',pair)
    masks=rows(C99/'archive_mask_content.csv')
    check(len(masks)==len({r['archive_id'] for r in masks})==784,'archive')
    diagnostic={'overlap_frames':dict(Counter(r['overlap_frames'] for r in masks)),'shuffle_hides_event':sum(int(r['shuffle_hides_event_frame']) for r in masks)}
    for arm in ('post','shuffle'):
        diagnostic[arm]=dict(mean_distance_mm=mean(float(r[arm+'_distance_mm']) for r in masks),opening_travel_ge5=sum(float(r[arm+'_opening_travel_mm'])>=5 for r in masks))
    phase=defaultdict(list)
    combined=z2|z3
    for r in rows(C99/'do_case_phases.csv'):
        if r['parent']=='R06' and r['step']=='256000':
            check(int(r['success_any'])==combined[r['parent'],r['future'],r['arm'],'DO',256,r['physical_case_id']],'phase pairing')
            phase[r['future'],r['arm']].append(r)
    ph=[]
    for (f,a),rr in sorted(phase.items()):
        check(len({r['physical_case_id'] for r in rr})==32,'phase group')
        ph.append(dict(future=f,arm=a,contact=sum(bool(r['first_contact_step']) for r in rr),after_contact_n=sum(bool(r['contact_1s_ge_5mm']) for r in rr),
            opening_ge5=sum(float(r['contact_1s_ge_5mm'] or 0) for r in rr),success=sum(int(r['success_any']) for r in rr)))
    save(dest/'r06_256k.csv',ph)
    costs={'92_93':read(C93/'FINAL_STATUS.json')['costs'],'94':read(C94/'FINAL_STATUS.json')['costs'],'96':read(C96/'FINAL_STATUS.json')['actual_costs'],
         '98A':read(A/'VERIFIED.json')['costs'],'98_shared_technical':read(C98/'technical/COMPLETE.json')['technical_environment_transitions']}
    record(dest/'receipt.json',dict(execution='completed, closed data through A',scientific_scope='descriptive reanalysis, no B outcomes or new hypothesis test',
        source_sha256=sha(dest/'reconcile.py'),python=sys.version,inputs_sha256=src,outputs_sha256={x.name:sha(x) for x in dest.glob('*.csv')},
        prior_costs_not_charged_again=costs,archive=diagnostic,elapsed_s=time.monotonic()-t0,new_env_steps=0,model_loads=0,new_updates=0))
    print(dest,diagnostic)
if __name__=='__main__':
    dest=HERE/'results'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8])
    dest.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(__file__,dest/'reconcile.py')
    try: run(dest)
    except Exception:
        record(dest/'failed.json',dict(error=traceback.format_exc(),inputs=src))
        raise
