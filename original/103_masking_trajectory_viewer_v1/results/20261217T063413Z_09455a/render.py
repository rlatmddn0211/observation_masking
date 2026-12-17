"""Render all 500 recorded samples in each comparison. No extrapolation, no new actions."""
from films import *

def render(out):
    start=time.monotonic()
    for p in ['films.py']:
        shutil.copyfile(DIR/p,out/p)
    snap={p.name:sha(p) for p in out.glob('*.py')}
    chapters=out/'chapters.ffmeta'
    sources=[]
    meta=[';FFMETADATA1','title=Meta-World   /   마스킹 연구 비교','comment=Recorded poses. Selected examples, not frequency estimates.']
    for n,(case,p,k,arms,title,note) in enumerate(SCENES):
        meta.extend(['[CHAPTER]','TIMEBASE=1/1000',f'START={n*14000}',f'END={(n+1)*14000}',f'title={n+1:02d}   {case[:2]}   {title}'])
    chapters.write_text('\n'.join(meta)+'\n',encoding='utf-8')
    for f in ['evaluation_cases/manifest.json','archive.npz','src/mask.py']:
        check(sha(C96/f)==sha(C98/f),f)
    for root in (C96,C98):
        for f in ['evaluation_cases/manifest.json','src/mask.py','protocol.json','analysis/through_1024000/case_results.csv' if root==C96 else 'analysis/A/case_results.csv']:
            sources.append(fileref(root/f))
    xml={p.relative_to(ASSETS).as_posix():sha(p) for p in sorted(ASSETS.rglob('*.xml'))} 
    assets=sorted(p for p in ASSETS.rglob('*') if p.is_file() and p.suffix.lower() in ('.png','.stl','.obj','.jpg','.xml','.msh'))
    h=hashlib.sha256()
    for p in assets:
        h.update((p.relative_to(ASSETS).as_posix()+' '+sha(p)+'\n').encode())
    save(out/'assets.json',dict(root=str(ASSETS),xml=xml,asset_count=len(assets),sorted_path_hashes_digest=h.hexdigest()))
    movie=out/'masking_comparison.mp4'
    temp=out/'encoding.mp4'
    args=[FF,'-hide_banner','-nostdin','-v','warning','-n','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','pipe:0',
          '-f','ffmetadata','-i',str(chapters),'-map','0:v','-map_chapters','1','-map_metadata','1','-an','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p',
          '-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709','-c:v','libx264','-preset','veryfast','-threads','3',
          '-crf','16','-g','40','-keyint_min','10','-force_key_frames','expr:gte(t,n_forced*14)','-movflags','+faststart',str(temp)]
    save(out/'spec.json',dict(sources=sources,code=snap,packages={v:packages.version(v) for v in ['numpy','mujoco','Pillow','metaworld','imageio-ffmpeg']},
         args=args,python=sys.version,stage='96 F01 and 98 A F02/F03 only',frame_rate=FPS,per_scene=PER,frame_map='0..19 initial, 20..519 steps 1..500, 520..559 hold 500',
         evaluation_dt=.0125,selection='posthoc matched contrasts, not a frequency estimate',environment_steps=0,policy_forwards=0,training_updates=0))
    scenes=[]
    with (out/'encoder.log').open('xb') as log:
        flags=getattr(subprocess,'CREATE_NO_WINDOW',0)|getattr(subprocess,'BELOW_NORMAL_PRIORITY_CLASS',0)
        proc=subprocess.Popen(args,stdin=subprocess.PIPE,stderr=log,creationflags=flags)
        try:
            for n in range(len(SCENES)):
                m,d,opt,cam,tracks,info=getscene(n)
                check(all(x['original_video'] is None for x in info['panels']),'unexpected video reference')
                save(out/f'scene_{n+1:02d}.json',info)
                scenes.append(info)
                for t in tracks:
                    print(t['info']['arm'],t['info']['first_contact'],t['info']['first'],t['info']['success_steps'],flush=True)
                with mj.Renderer(m,height=PH,width=PW) as rnd:
                    bg=background(tracks,info)
                    for k in range(501):
                        im=frame(bg,tracks,info,m,d,opt,cam,rnd,k)
                        if n==0 and k==79:im.save(out/'preview.jpg',quality=94)
                        raw=im.tobytes()
                        for _ in range(INTRO if k==0 else 41 if k==500 else 1):
                            proc.stdin.write(raw)
                        if k in [100,300,500]:print(n+1,k,round(time.monotonic()-start,1),flush=True)
        finally:
            proc.stdin.close()
            ret=proc.wait()
    check(ret==0,'encoding')
    check(temp.parent.resolve()==out.resolve() and not movie.exists(),'output')
    temp.rename(movie)
    for p in out.glob('*.py'):check(sha(p)==snap[p.name],'frozen source')
    save(out/'scenes.json',scenes)
    save(out/'rendered.json',dict(encoding='done',seconds=time.monotonic()-start,frames=PER*len(SCENES),size_bytes=movie.stat().st_size,
         sha256=sha(movie),max_error_m=max(max(t['max_object_tcp_error_m']) for v in scenes for t in v['panels']),new_steps=0))
    print('encoded',movie,flush=True)
if __name__=='__main__':
    out=folder('results',__file__)
    try:render(out)
    except Exception:
        save(out/'failed.json',dict(error=traceback.format_exc()));raise
