"""Read-only result tables of campaign 98, A only. Run after logs.py."""
from logs import *
from workbook import export
import zipfile

def run(out,logdir):
    start=time.monotonic()
    e=get(A/'evidence.json')
    v=get(A/'VERIFIED.json')
    assert v['passed'] and rh(A/'evidence.json')==v['evidence_sha256']
    assert all(rh(A/k)==h for k,h in e['output_sha256'].items())
    lc=get(logdir/'COMPLETE.json')
    assert lc['source_sha256']==rh(HOME/'logs.py')
    assert all(rh(logdir/k)==h for k,h in lc['hashes'].items())
    sources=get(ROOT/'preparation.json')['input_hashes']
    bank='evaluation_cases/manifest.json'
    assert rh(ROOT/bank)==sources[bank]
    panel={(r['task_id'],r['initial_case_id']):r['physical_case_id'] for r in get(ROOT/bank)['cases']}
    assert len(panel)==128==len(set(panel.values()))
    files=[(p,'00','SHARED_START',0,ROOT/'shared_start'/p) for p in PARENTS]
    files.extend((*c,t,ROOT/'segments'/f'{t:07d}'/name(c)) for c in CELLS for t in TIMES[1:])
    labels=csv_in('case_results')
    keys=['parent','future','arm','relative_step','task','case']
    lookup=labels.set_index(keys,verify_integrity=True).to_dict('index')
    raw={}
    for p,f,a,t,d in files:
        path=d/'evaluation.json'
        h=get(d/'COMPLETE.json')['evaluation_sha256'] if t else sources[path.relative_to(ROOT).as_posix()]
        assert rh(path)==h
        data=get(path)
        assert len(data)==128
        for r in data:
            assert (r['parent'],r['future'],r['arm'],r['relative_step'])==(p,f,a,t)
            assert r['checkpoint_id']==1000000+t and r['episode_complete'] and r['validity_status']=='valid' and r['episode_length']==500
            k=p,f,a,t,r['task_id'],r['initial_case_id']
            s=lookup[k]
            assert k not in raw and panel[k[-2:]]==r['physical_case_id']==s['physical_case_id']
            assert all(r[key]==s[key] for key in ('success_any','success_final'))
            assert (r['first_success_step'] or 0)==(0 if pd.isna(s['first_success_step']) else s['first_success_step'])
            assert (r['success_step_count']>0)==bool(s['success_any'])
            assert abs(r['episode_return']-s['episode_return'])<1e-8
            raw[k]=r
    assert len(lookup)==len(raw)==18944
    idx=['parent','future','arm','task']
    aucs=csv_in('aucs').set_index(idx,verify_integrity=True)
    curves=csv_in('learning_curves').set_index(keys[:-1],verify_integrity=True)
    pairs=csv_in('paired_effects')
    histories=[]; results=[]; tensor={}
    for p,f,a in CELLS:
        for task in TASKS:
            ids=sorted(i for t,i in panel if t==task)
            def key(t): return (p,f,a,t,task) if t else (p,'00','SHARED_START',0,task)
            batches=[[raw[key(t)+(i,)] for i in ids] for t in TIMES]
            z=np.array([[r['success_any'] for r in b] for b in batches],dtype=int)
            tensor[p,f,a,task]=z
            assert z.shape==(7,32)
            n=z.sum(axis=1)
            all_yes=z.cumprod(axis=0)
            rec=z[0]*z-all_yes
            lost=z[0]*(1-z)
            gain=(1-z[0])*z
            for j,t in enumerate(TIMES):
                c=curves.loc[key(t)]
                for col,arr in [('success_any',z),('all_observed_success',all_yes),('prior_loss_and_endpoint_success',rec),('endpoint_loss',lost),('initial_failure_endpoint_gain',gain)]:
                    assert c[col]==arr[j].sum() and all(lookup[key(t)+(i,)][col]==x for i,x in zip(ids,arr[j]))
                assert c.success_final==sum(r['success_final'] for r in batches[j])
            dif=np.diff(z,axis=0)
            g=(dif>0).sum(axis=0); l=(dif<0).sum(axis=0)
            assert np.array_equal(g-l,z[-1]-z[0])
            a1=n@[1,2,3,6,8,8,4]*100/(32*32)
            a0=n[:5]@[1,2,3,6,4]*100/(16*32)
            m=aucs.loc[p,f,a,task]
            same([a1,a0,n[-1],lost[-1].sum()],[m.auc_0_1024,m.auc_0_512,m.final_success,m.endpoint_loss])
            base=dict(parent=p,future=f,arm=a,task=task)
            for j,(i,r) in enumerate(zip(ids,batches[-1])):
                histories.append(dict(**base,case=i,**{f'z{t//1000}k':int(z[h,j]) for h,t in enumerate(TIMES)},all7=all_yes[-1,j],
                    recovered_final=rec[-1,j],lost_final=lost[-1,j],gained_final=gain[-1,j],gain_events=g[j],loss_events=l[j],
                    recovery_events=g[j]-(1-z[0,j])*z[:,j].max(),end1024=r['success_final'],first_step1024=r['first_success_step'],
                    success_steps1024=r['success_step_count'],return1024=r['episode_return'],physical_case_id=panel[task,i]))
            results.append(dict(**base,N=32,**{f'n{t//1000}k':x for t,x in zip(TIMES,n)},auc512_pct=a0,auc1024_pct=a1,
                all7=all_yes[-1].sum(),recovered_final=rec[-1].sum(),lost_final=lost[-1].sum(),gained_final=gain[-1].sum(),
                gain_events=g.sum(),loss_events=l.sum(),recovery_events=(g-(1-z[0])*z.max(axis=0)).sum(),end1024=c.success_final,
                mean_return1024=np.mean([r['episode_return'] for r in batches[-1]])))
    for x in pairs.itertuples():
        P=tensor[x.parent,x.future,'POST',x.task]
        C=tensor[x.parent,x.future,x.reference,x.task]
        assert np.array_equal(P[0],C[0])
        same([x.avoided_loss,x.extra_loss,x.auc_difference_pp,x.early_auc_difference_pp,x.POST_final_success,x.reference_final_success],
          [(P[0]*P[-1]*(1-C[-1])).sum(),(P[0]*C[-1]*(1-P[-1])).sum(),(P-C).sum(axis=1)@[1,2,3,6,8,8,4]*100/1024,
           (P-C)[:5].sum(axis=1)@[1,2,3,6,4]*100/512,P[-1].sum(),C[-1].sum()])
    checks=[]
    for ref,series in e['effects'].items():
        for metric,task,col in [('DO_AUC_POST_minus_reference','DO','auc_difference_pp'),('early_DO_AUC_POST_minus_reference','DO','early_auc_difference_pp'),('BP_loss_reference_minus_POST','BP','loss_reduction_pp')]:
            part=pairs[(pairs.task==task)&(pairs.reference==ref)]
            a=part.groupby('parent')[col].mean()
            same(a.mean(),series[metric]['equal_parent_mean'])
            for p in PARENTS:
                omit=a.drop(p).mean()
                same([a[p],omit],[series[metric]['parent_means'][p],series[metric]['leave_one_parent_out'][p]])
                checks.append(dict(reference=ref,metric=metric,parent=p,within_parent_pp=a[p],without_parent_pp=omit,equal_parent_mean_pp=a.mean()))
    rows=pd.DataFrame(results)
    summary=rows.groupby(['future','arm','task'],sort=False,as_index=False).agg({c:'mean' if c.startswith(('auc','mean')) else 'sum' for c in rows.columns[4:]})
    assert len(summary)==24 and len(rows)==96 and len(histories)==3072 and len(pairs)==64
    book=out/'A_98.xlsx'
    export(book,summary,rows,pd.DataFrame(histories),pairs,pd.DataFrame(checks),logdir)
    with zipfile.ZipFile(book) as archive: assert archive.testzip() is None
    write(out/'COMPLETE.json',dict(status='complete',campaign=str(ROOT),cohort='A',read_only=True,new_env_steps=0,new_policy_updates=0,
          labels=len(raw),files=len(files),branch_task_results=len(rows),histories=len(histories),pairs=len(pairs),log_folder=str(logdir),
          verified_analysis=v,evaluation_manifest_sha256=rh(ROOT/bank),log_receipt_sha256=rh(logdir/'COMPLETE.json'),
          sha256={p.name:rh(p) for p in out.iterdir()},table_seconds=time.monotonic()-start))
    print(book)
    print(summary.to_string(index=False))
if __name__=='__main__':
    dest=HOME/'results'/(stamp()+'_tables_'+uuid.uuid4().hex[:6])
    dest.mkdir(parents=True,exist_ok=False)
    for src in ('tables.py','logs.py','workbook.py'): shutil.copyfile(HOME/src,dest/src)
    try:
        path=Path(sys.argv[1]) if len(sys.argv)>1 else sorted((HOME/'results').glob('*_logs_*/COMPLETE.json'))[-1].parent
        run(dest,path)
    except Exception:
        write(dest/'FAILED.json',{'error':traceback.format_exc()})
        raise
