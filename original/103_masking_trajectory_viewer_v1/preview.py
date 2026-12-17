from visual import *
out=folder('verification',__file__)
try:
    for task,case,arm,when in [('DO','DO_95E04','POST',60),('BP','BP_95E00','FULL',60)]:
        w,h=720,360
        m,data,opt,i=scene(task,case,w,h)
        d=C96/'segments/0256000'/('R06_F01_'+arm)
        with np.load(d/'evaluation_transitions'/('1256000_'+case+'.npz')) as f:
            q=f['qpos']; errors=[]
            tcp=f['tcp']; obj=f['object_pos']
            for j in range(500):
                pose(m,data,q[j])
                o=data.body('drawer_link' if task=='DO' else 'button').xpos.copy()+[0,-.16 if task=='DO' else -.193,0]
                t=(data.site('leftEndEffector').xpos+data.site('rightEndEffector').xpos)*.5
                errors.append([np.linalg.norm(o-obj[j]),np.linalg.norm(t-tcp[j])])
            print(task,'avg/max',np.mean(errors,axis=0),np.max(errors,axis=0),'Q',q[:,9].min(),q[:,9].max(),i['goal'],flush=True)
            if task=='BP':when=np.argmax(q[:,9])
        with mj.Renderer(m,height=h,width=w) as rnd:
            canvas=Image.new('RGB',(2*w,3*h))
            start=time.monotonic()
            for a,(az,el,dist) in enumerate([(40,-23,.60),(138,-27,.58),(146,-12,.54)]):
                target=[i['rand_vec'][0],.665 if task=='DO' else .68,.124]
                cam=camera(target,az,el,dist)
                for b,idx in enumerate([0,when]):
                    pose(m,data,q[idx])
                    rnd.update_scene(data,camera=cam,scene_option=opt)
                    canvas.paste(Image.fromarray(rnd.render()),(b*w,a*h))
            canvas.save(out/(task+'.jpg'),quality=93)
            print('6 frames',time.monotonic()-start,flush=True)
    save(out/'complete.json',dict(env_steps=0,version=mj.__version__,inputs={p.name:sha(p) for p in out.glob('*.py')}))
except Exception:
    save(out/'failed.json',dict(error=traceback.format_exc()))
    raise
