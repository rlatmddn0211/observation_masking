"""Offline replay of saved kinematic poses. No environment, classifier or policy execution."""
from visual import *
import csv, functools, subprocess, platform, importlib.metadata as packages
import imageio_ffmpeg
from collections import Counter
ARMS=['BASE','FULL','SHUFFLE','POST']
def four(f):return [(f,arm) for arm in ARMS]
SCENES=[
 ('DO_95E04','R06',256,four('F01'),'POST만 성공한 사례','네 조건 모두 접촉했지만 POST만 목표에 도달했다.'),
 ('DO_95E22','R06',256,four('F02'),'SHUFFLE만 성공한 사례','POST는 약 146mm까지 열었고 SHUFFLE은 목표에 도달했다.'),
 ('DO_95E27','R06',256,four('F01'),'같은 초기조건  ·  F01','POST가 목표에 도달한 뒤 서랍이 다시 닫히는 과정을 볼 수 있다.'),
 ('DO_95E27','R06',256,four('F02'),'같은 초기조건  ·  F02','앞 장면과 같은 모델과 초기조건이다. BASE와 FULL에서 성공이 기록됐다.'),
 ('DO_95E27','R09',512,[(f,a) for f in ['F02','F03'] for a in ['SHUFFLE','POST']],'두 시드에서 갈린 결과','위는 F02, 아래는 F03이다. 왼쪽은 SHUFFLE, 오른쪽은 POST다.'),
 ('BP_95E07','R06',1024,four('F02'),'SHUFFLE에서 상실','시작 평가에서 성공한 사례다. SHUFFLE은 버튼과 접촉하지 못했다.'),
 ('BP_95E07','R07',1024,four('F02'),'POST에서 상실','같은 버튼 위치에서 출발 모델을 바꿨다. POST에서 접촉은 관측됐지만 성공하지 못했다.')]
EXPECTED=['0001','0010','0001','1100','0110','1101','1110']
ANNOT={'BASE':'기본 SAC','FULL':'가림 없는 보조학습','SHUFFLE':'가림 위치 재배치','POST':'최초 접근부터 가림'}
W,H=1920,1080
PW,PH=924,344
FPS,PER,INTRO=40,560,20
FF=imageio_ffmpeg.get_ffmpeg_exe()
def check(b,why):
    if not b:raise ValueError(why)
def fileref(p):
    return {'path':p.relative_to(BASE).as_posix(),'sha256':sha(p)}
@functools.lru_cache(None)
def index(f01):
    p=(C96/'analysis/through_1024000' if f01 else C98/'analysis/A')/'case_results.csv'
    with p.open(encoding='utf-8-sig',newline='') as fp:
        items=list(csv.DictReader(fp))
    entries={(x['parent'],int(x['relative_step'])//1000,x.get('future','F01') if int(x['relative_step']) else '00',x['arm'],x['case']):x for x in items}
    check(len(entries)==len(items),'duplicate label')
    return entries
def loadone(case,p,k,f,a):
    camp=C96 if f=='F01' else C98
    d=camp/'segments'/f'{k*1000:07d}'/f'{p}_{f}_{a}'
    ev=d/'evaluation.json'
    complete=js(d/'COMPLETE.json')
    check(sha(ev)==complete['evaluation_sha256'],'label provenance')
    row,=[r for r in js(ev) if r['initial_case_id']==case]
    label=index(f=='F01')[p,k,f,a,case]
    check(row['physical_case_id']==panel[case]['physical_case_id']==label['physical_case_id'],'physical identity')
    check(row['validity_status']=='valid' and row['episode_complete'] and row['episode_length']==500,'complete episode')
    path=Path(row['trajectory_ref'])
    check(path==Path(label['trajectory']) and path.parent==d/'evaluation_transitions','shard key')
    with np.load(path,allow_pickle=False) as z:
        q=z['qpos']; t=z['tcp']; obj=z['object_pos']; b=z['success_step'].astype(int); cnt=z['robot_object_contact_pairs']
        err=z['info_obj_to_target']
        check(np.array_equal(z['episode_step'],np.arange(1,501)),'step key')
        check(np.allclose(np.diff(z['simulation_time']),.0125,atol=1e-9,rtol=0),'clock')
        check(q.shape==(500,10) and np.isfinite(q).all(),'qpos')
        check(np.array_equal(q[:,9],z['joint_position']),'physical joint')
        check(np.allclose(z['goal'],panel[case]['initial_state']['goal'],atol=1e-10,rtol=0),'goal')
        check(np.allclose(z['obs_raw'][0],panel[case]['initial_state']['observation'],atol=1e-8,rtol=0),'reset observation')
        check(np.array_equal(z['info_success'],b),'success info')
    first=int(np.argmax(b))+1 if b.any() else None
    check(row['success_any']==int(label['success_any'])==int(b.any()) and row['first_success_step']==first and int(b.sum())==row['success_step_count'] and b[-1]==row['success_final']==int(label['success_final']),'label mismatch')
    check(int(label['initial_success'])==int(index(f=='F01')[p,0,'00','SHARED_START',case]['success_any']),'start label')
    if case.startswith('BP'):check(int(label['initial_success'])==1,'BP start')
    q=np.vstack([panel[case]['initial_state']['qpos'],q])
    mm=(q[0,9]-q[:,9])*1000
    spans=np.flatnonzero(np.diff(np.r_[0,b,0])).reshape((-1,2))
    info=dict(future=f,arm=a,initial_success=int(label['initial_success']),success=int(b.any()),first=first,end=int(b[-1]),
              success_steps=int(b.sum()),success_intervals=[[int(x)+1,int(y)] for x,y in spans],
              first_contact=int(np.argmax(cnt>0))+1 if np.any(cnt>0) else None,contact_steps=int((cnt>0).sum()),
              max_mm=float(mm[1:].max()),max_step=int(mm[1:].argmax())+1,final_mm=float(mm[-1]),min_error_mm=float(err.min()*1000),
              original_video=row.get('video_ref'),trajectory=fileref(path),evaluation=fileref(ev))
    return dict(q=q,tcp=t,obj=obj,mm=mm,b=np.r_[0,b],contact=np.r_[0,cnt>0],info=info)
def getscene(s,validate=True):
    case,p,k,arms,title,note=SCENES[s]
    task=case[:2]; do=task=='DO'
    tracks=[loadone(case,p,k,f,a) for f,a in arms]
    check(''.join(str(t['info']['success']) for t in tracks)==EXPECTED[s],'comparison ID')
    m,d,opt,initial=scene(task,case,PW,PH)
    if validate:
        for track in tracks:
            dist=[]
            for step in range(1,501):
                pose(m,d,track['q'][step])
                obj=d.body('drawer_link' if do else 'button').xpos+[0,-.16 if do else -.193,0]
                tcp=(d.site('leftEndEffector').xpos+d.site('rightEndEffector').xpos)*.5
                dist.append([np.linalg.norm(track['obj'][step-1]-obj),np.linalg.norm(track['tcp'][step-1]-tcp)])
            check(np.max(dist)<1e-8,'scene geometry')
            track['info']['max_object_tcp_error_m']=np.max(dist,axis=0).tolist()
    x,y,z=initial['rand_vec']
    cam=camera([x,.68 if do else .627,.126 if do else .116],31 if do else 25,-20 if do else -15,.495 if do else .535)
    info=dict(scene=s+1,case=case,parent=p,k=k,task=task,physical_case_id=panel[case]['physical_case_id'],title=title,note=note,
              start_sec=s*PER/FPS,panels=[t['info'] for t in tracks],camera=[cam.lookat.tolist(),cam.azimuth,cam.elevation,cam.distance])
    return m,d,opt,cam,tracks,info

FONTS=Path(os.environ['WINDIR'])/'Fonts'
@functools.lru_cache(None)
def font(size,face='kr'):
    return ImageFont.truetype(str(FONTS/({'kr':'malgunbd.ttf','light':'malgun.ttf','latin':'segoeuib.ttf','medium':'seguisb.ttf','mono':'consolab.ttf'}[face])),size)
INK='#F2F6F9'; BG='#0B111A'; GRAY='#A7B9C8'; PANEL='#172231'; GREEN='#63F2B6'; RED='#FF9989'; TEAL='#70D7F5'; RULE='#34465C'; BLANK='#233244'
def txt(draw,x,y,msg,sz,fg=INK,face='kr',anchor='lm'):
    draw.text((x,y),msg,font=font(sz,face),fill=fg,anchor=anchor)
def tag(draw,rect,msg,bg,fg,size=22):
    draw.rounded_rectangle(rect,8,fill=bg)
    txt(draw,(rect[0]+rect[2])//2,(rect[1]+rect[3])//2-1,msg,size,fg,anchor='mm')
def layout(pos):
    return 28+940*(pos%2),82+460*(pos//2)
def chart(track,do):
    # The trace is the full observed episode. Colour shows the original flag, not a threshold reconstruction.
    width,height=510,52
    top=212 if do else 90
    pts=[(5+i,round(46-v/top*40)) for i,v in enumerate(track['mm'])]
    im=Image.new('RGB',(width*2,height*2),PANEL)
    g=ImageDraw.Draw(im)
    g.line((10,92,1010,92),RULE,2)
    for j in range(1,501):
        a,b=pts[j-1],pts[j]
        g.line((2*a[0],2*a[1],2*b[0],2*b[1]), GREEN if track['b'][j] else '#9EB2C9',4)
    return im.resize((width,height),Image.Resampling.LANCZOS),pts
def background(tracks,info):
    im=Image.new('RGB',(W,H),BG)
    draw=ImageDraw.Draw(im)
    do=info['task']=='DO'
    n=info['scene']
    txt(draw,28,39,'%02d / 07'%n,26,TEAL,'mono')
    txt(draw,170,36,'서랍 열기' if do else '버튼 누르기',38)
    draw.line((415,22,415,57),RULE,2)
    txt(draw,448,37,info['title'],30)
    fs='F02 + F03' if n==5 else info['panels'][0]['future']
    txt(draw,1892,41,f"{info['parent']}   /   {fs}    +{info['k']:,}k     {info['case']}",27,GRAY,'mono','rm')
    for j,t in enumerate(tracks):
        x,y=layout(j); a=t['info']['arm'];ok=t['info']['success']
        draw.rounded_rectangle((x,y,x+PW-1,y+447),12,fill=PANEL)
        txt(draw,x+18,y+24,a,29,INK,'latin')
        desc=ANNOT[a] if n!=5 else t['info']['future']+'   ·   '+ANNOT[a]
        txt(draw,x+198,y+23,desc,21,GRAY)
        if ok:txt(draw,x+799,y+23,"첫 성공  %d 스텝"%t['info']['first'],20,GREEN,anchor='rm')
        tag(draw,(x+817,y+6,x+910,y+43),'성공' if ok else '실패','#154338' if ok else '#49272D',GREEN if ok else RED,23)
        txt(draw,x+17,y+418,'개방' if do else '눌림',21,GRAY)
        ch,t['points']=chart(t,do)
        im.paste(ch,(x+220,y+394))
    txt(draw,28,1033,'0.5×',31,TEAL,'latin')
    txt(draw,136,1034,'STEP',21,GRAY,'latin')
    txt(draw,541,1032,'저장 궤적 재구성',20,GRAY)
    draw.ellipse((1280,1025,1296,1041),GREEN)
    txt(draw,1308,1031,'현재 목표 충족',21,INK)
    draw.line((1505,1016,1505,1051),RULE,2)
    txt(draw,1890,1031,'한 번이라도 도달하면 성공',22,GRAY,anchor='rm')
    return im
def frame(bg,tracks,info,m,d,opt,cam,rnd,k):
    im=bg.copy()
    draw=ImageDraw.Draw(im)
    txt(draw,208,1035,'%03d / 500'%k,28,INK,'mono')
    txt(draw,395,1035,'%.2f s'%(k/80),27,GRAY,'mono')
    draw.rounded_rectangle((753,1029,1232,1037),4,BLANK)
    draw.rounded_rectangle((753,1029,754+round(478*k/500),1037),4,TEAL)
    for j,t in enumerate(tracks):
        x,y=layout(j)
        pose(m,d,t['q'][k])
        rnd.update_scene(d,camera=cam,scene_option=opt)
        im.paste(Image.fromarray(rnd.render()),(x,y+49))
        now=bool(t['b'][k])
        v=round(t['mm'][k],1)
        txt(draw,x+202,y+421,f'{v or 0:.1f} mm',26,GREEN if now else INK,'mono','rm')
        a,b=t['points'][k]
        cx=x+220+a; cy=y+394+b
        draw.line((cx,y+397,cx,y+443),INK,2)
        draw.ellipse((cx-5,cy-5,cx+5,cy+5),fill=GREEN if now else INK,outline=BG,width=1)
        tag(draw,(x+746,y+402,x+819,y+436),'접촉' if t['contact'][k] else '—', '#114A5C' if t['contact'][k] else BLANK,TEAL if t['contact'][k] else '#8B9BAC',19)
        tag(draw,(x+832,y+402,x+908,y+436),'도달' if now else ('미달' if k else '—'),'#0F4736' if now else BLANK,GREEN if now else '#B2C1D0',19)
    return im
