from films import *
out=folder('verification',__file__)
shutil.copyfile(DIR/'films.py',out/'films.py')
try:
    items=[]
    for i,k in enumerate([61,66,72,117,308,43,50]):
        m,d,opt,cam,tracks,info=getscene(i)
        items.append(info)
        with mj.Renderer(m,height=PH,width=PW) as rend:
            bg=background(tracks,info)
            test=frame(bg,tracks,info,m,d,opt,cam,rend,k)
            test.save(out/f'{i+1}.jpg',quality=93)
            if i in (0,5):frame(bg,tracks,info,m,d,opt,cam,rend,0).save(out/f'{i+1}_0.jpg',quality=93)
        print(info['case'],[x['first'] for x in info['panels']],flush=True)
    save(out/'verified.json',dict(scenes=items,sources={p.name:sha(p) for p in out.glob('*.py')}))
except Exception:
    save(out/'failed.json',dict(error=traceback.format_exc()));raise
