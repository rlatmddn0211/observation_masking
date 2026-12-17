"""98 A only. Read recorded evaluations and scalar logs without a policy or environment."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, csv, json, itertools, sys, time, traceback, shutil, uuid
from collections import Counter
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

HOME = Path(__file__).resolve().parent
ROOT = HOME.parent / '98_post_do_auc_replication_v1/results/20261210T045948Z_repeat_44781165'
A = ROOT / 'analysis/A'
TASKS = ('DO','BP','DC','PU')
PARENTS = ('R06','R07','R08','R09')
ARMS = {'F02':('BASE','FULL','SHUFFLE','POST'), 'F03':('SHUFFLE','POST')}
CELLS = [(p,f,a) for f in ARMS for p in PARENTS for a in ARMS[f]]
TIMES = (0,64000,128000,256000,512000,768000,1024000)
def stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
def rh(p):
    with p.open('rb') as fh:
        return hashlib.file_digest(fh,'sha256').hexdigest()
def get(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))
def write(p,x):
    with p.open('x',encoding='utf-8') as fh:
        json.dump(x,fh,ensure_ascii=False,indent=2,allow_nan=False)
def csv_in(name):
    return pd.read_csv(A/(name+'.csv'),dtype={'future':str})
def same(a,b):
    np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-10,equal_nan=True)
def name(c):
    return '_'.join(c)
def dump(out,filename,rows):
    df=pd.DataFrame(rows)
    path=out/(filename+'.csv')
    df.to_csv(path,index=False,encoding='utf-8-sig',mode='x')
    assert pd.read_csv(path,encoding='utf-8-sig').shape==df.shape
    return df
def make_log_summary(out):
    started=time.monotonic()
    lines=[]
    counts=Counter()
    paired={}
    final_history={}
    digest=hashlib.sha256()
    def readparts(loc,cols):
        parts=sorted(loc.glob('*.parquet'))
        assert parts
        x=[]
        for part in parts:
            with pa.memory_map(str(part),'r') as buf:
                digest.update(part.relative_to(ROOT).as_posix().encode())
                digest.update(hashlib.sha256(buf.read_buffer()).digest())
                buf.seek(0)
                x.append(pq.ParquetFile(buf).read(columns=cols,use_threads=False))
        counts[loc.name+'_files']+=len(parts)
        return pa.concat_tables(x)
    scalars=['env_step_total','actor_update_count','critic_update_count','actor_loss','critic_loss','alpha_used','alpha_after','alpha_loss','q1_mean','q2_mean','target_q_mean','log_probability_mean']
    cols=['split_role','task_id','episode_complete','episode_length','success_any','success_final','end_env_step']
    allstats=[]
    for p,f,a in CELLS:
        c=name((p,f,a))
        prev_alpha=None
        full=[]
        fullaux=[]
        for t in range(64000,1024001,64000):
            d=ROOT/'segments'/f'{t:07d}'/c
            m=get(d/'COMPLETE.json')
            assert (m['cohort'],m['cell'],m['status'],m['relative_step'],m['train'],m['eval'])==('A',c,'complete',t,64000,64000*(t in TIMES))
            assert rh(d/'checkpoint/COMPLETE.json')==m['checkpoint_sha256']
            assert get(ROOT/'launches'/f'{t:07d}_{c}'/'exit.json')['return_code']==0
            for j,k in [('continuation_train','train'),('evaluation','eval')]:
                raw=(d/'costs'/(j+'_control_journal.bin')).read_bytes()
                assert raw==b'IC'*m[k]
                counts[j]+=m[k]
            base=1000000+t-64000
            z=readparts(d/'update_scalars',scalars)
            ss={k:z[k].to_numpy() for k in scalars}
            assert all(np.isfinite(v).all() for v in ss.values())
            assert np.array_equal(ss['env_step_total'],base+np.arange(1,64001))
            assert np.array_equal(ss['actor_update_count'],ss['env_step_total']-1000)
            assert np.array_equal(ss['actor_update_count'],ss['critic_update_count'])
            if prev_alpha is not None:
                same(prev_alpha,ss['alpha_used'][0])
            prev_alpha=ss['alpha_after'][-1]
            counts['sac_update_rows']+=z.num_rows
            x=readparts(d/'episodes',cols)
            ep={k:x[k].to_numpy() for k in cols}
            use=ep['split_role']=='train'
            assert use.sum()==128 and ep['episode_complete'][use].all() and (ep['episode_length'][use]==500).all()
            assert np.array_equal(np.sort(ep['end_env_step'][use]),base+np.arange(500,64001,500))
            rec=dict(parent=p,future=f,arm=a,from_k_exclusive=(t-64000)//1000,to_k_inclusive=t//1000)
            for task in TASKS:
                mask=use & (ep['task_id']==task)
                assert mask.sum()==32
                rec['train_'+task+'_success_n32']=int(ep['success_any'][mask].sum())
                rec['train_'+task+'_end_n32']=int(ep['success_final'][mask].sum())
            counts['training_episodes']+=int(use.sum())
            amse=np.empty(0)
            if a!='BASE':
                aux=readparts(d/'aux_updates',['task','train_step','actor_update','mse_standardized','archive_indices'])
                amse=aux['mse_standardized'].to_numpy().astype(float)
                assert len(amse)==16000 and np.isfinite(amse).all() and (aux['task'].to_numpy()=='DO').all()
                draws=aux['archive_indices'].combine_chunks().values.to_numpy()
                assert len(draws)==128000 and draws.min()>=0 and draws.max()<784
                key=(p,f,t)
                sig=hashlib.sha256(aux['actor_update'].to_numpy().tobytes()+draws.tobytes()).hexdigest()
                assert paired.setdefault(key,sig)==sig
                counts['aux_update_rows']+=len(amse)
                fullaux.append(amse)
            loss=ss['critic_loss']
            full.append(loss.astype(float))
            rec.update(updates=len(loss),actor_mean=ss['actor_loss'].mean(dtype=float),critic_mean=loss.mean(dtype=float),
                       critic_median=np.median(loss),critic_p99=np.quantile(loss,.99),critic_max=loss.max(),
                       critic_max_at=int(ss['env_step_total'][np.argmax(loss)]-1000000),
                       alpha_initial=ss['alpha_used'][0],alpha_final=prev_alpha,alpha_mean=ss['alpha_used'].mean(dtype=float),
                       alpha_loss_mean=ss['alpha_loss'].mean(dtype=float),q1_mean=ss['q1_mean'].mean(dtype=float),
                       q2_mean=ss['q2_mean'].mean(dtype=float),target_q_mean=ss['target_q_mean'].mean(dtype=float),
                       log_probability_mean=ss['log_probability_mean'].mean(dtype=float),
                       aux_updates=len(amse),aux_mse_standardized=amse.mean() if len(amse) else None,
                       source=d.relative_to(ROOT).as_posix())
            lines.append(rec)
            if t==1024000:
                final_history[c]=(float(loss.mean(dtype=float)),float(np.median(loss)),float(loss.max()),float(prev_alpha))
        loss=np.concatenate(full)
        q=lines[-16:]
        agg=dict(parent=p,future=f,arm=a,updates=len(loss),critic_mean=loss.mean(),critic_median=np.median(loss),
                 critic_p99=np.quantile(loss,.99),critic_max=loss.max(),critic_max_at=int(loss.argmax()+1),alpha_final=prev_alpha,
                 aux_mse_standardized=np.concatenate(fullaux).mean() if fullaux else None)
        for k in ('actor_mean','alpha_mean','alpha_loss_mean','q1_mean','q2_mean','target_q_mean','log_probability_mean'):
            agg[k]=np.mean([r[k] for r in q])
        for task in TASKS:
            agg['train_'+task+'_success_n512']=sum(r['train_'+task+'_success_n32'] for r in q)
        allstats.append(agg)
        print('scalars',c,final_history[c],flush=True)
    assert len(lines)==384 and len(paired)==128
    assert counts['sac_update_rows']==counts['continuation_train']==24576000 and counts['evaluation']==9216000
    assert counts['aux_update_rows']==5120000 and counts['training_episodes']==49152
    dump(out,'training_64k',lines)
    dump(out,'training_1024k',allstats)
    return {**counts,'source_parquet_path_digest_chain':digest.hexdigest(),'paired_archive_draw_groups':len(paired),
            'log_read_seconds':time.monotonic()-started}

if __name__=='__main__':
    start=time.monotonic()
    out=HOME/'results'/(stamp()+'_logs_'+uuid.uuid4().hex[:6])
    out.mkdir(parents=True,exist_ok=False)
    print(out,flush=True)
    shutil.copyfile(Path(__file__),out/'logs.py')
    receipt={'source_sha256':rh(out/'logs.py'),'recorded_campaign':str(ROOT),'python':sys.version,
             'numpy':np.__version__,'pyarrow':pa.__version__,'pandas':pd.__version__,'new_env_steps':0,'new_policy_updates':0}
    try:
        receipt.update(make_log_summary(out))
    except Exception:
        write(out/'FAILED.json',{**receipt,'error':traceback.format_exc()})
        raise
    receipt.update(status='complete',hashes={p.name:rh(p) for p in out.glob('*.csv')},seconds=time.monotonic()-start)
    write(out/'COMPLETE.json',receipt)
    print('ok',receipt)
