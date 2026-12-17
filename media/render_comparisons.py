"""Render selected saved poses without activating any environment or policy.
Uses MuJoCo scene geometry and pose projection only. No physics stepping.
"""
import csv, hashlib, importlib.util, json, os, subprocess, sys, time
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

MEDIA = Path(__file__).resolve().parent
ROOT = MEDIA.parent
ASSETS = Path(importlib.util.find_spec("metaworld").origin).parent/"assets"
WIDTH, HEIGHT, TILE_H = 1920,1080,344
INK, GREY, BLUE, TEAL, RED = '#F8FAFD','#A8BBCE','#75DCFF','#72F5BC','#FFA58C'
BG, BOX = '#0B111A','#172231'
HEAD = {
    8: ('서랍 열기    /    학습 출발점의 접근', '81     1M     ·     R03  /  R05', '각 행의 두 모델은 같은 손잡이 위치에서 시작했다.'),
    9: ('서랍 열기    /    세 후속 시드', 'R06     +256k     ·     DO_95E26', '사후 선정한 같은 물리 사례다. 세 열은 서로 다른 학습 시드다.'),
    10: ('버튼 누르기    /    관측된 유지와 회복', 'R08     F03     ·     BP_95E06', '사후 선정한 같은 물리 사례다. 세 열은 서로 다른 평가 시점이다.'),
}

@lru_cache(None)
def font(size):
    return ImageFont.truetype(os.environ.get('REVIEW_FONT','malgunbd.ttf'),size)

def text(d,x,y,label,size=24,color=INK,align='lm'):
    d.text((x,y),label,fill=color,font=font(size),anchor=align)

def track(row,width):
    with np.load(ROOT/row['motion'], allow_pickle=False) as z:
        a = {key:z[key] for key in z.files}
    do = row['task']=='DO'
    model = mj.MjModel.from_xml_path(str(ASSETS/'sawyer_xyz'/('sawyer_drawer.xml' if do else 'sawyer_button_press.xml')))
    model.body('drawer' if do else 'box').pos[:] = a['rand_vec']
    if do:
        model.site('goal').pos[:]=a['goal']
    model.vis.global_.offwidth,model.vis.global_.offheight = width,TILE_H
    model.vis.quality.shadowsize,model.vis.quality.offsamples=1024,2
    opt=mj.MjvOption()
    opt.sitegroup[:]=0
    opt.geomgroup[3:]=0
    opt.flags[mj.mjtVisFlag.mjVIS_JOINT]=0
    cam=mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:]=[a['rand_vec'][0], .68 if do else .627,.126 if do else .116]
    cam.azimuth,cam.elevation,cam.distance=(31,-20,.495) if do else (25,-15,.535)
    a.update(row=row,m=model,d=mj.MjData(model),opt=opt,cam=cam,
             disp=(a['q'][0,9]-a['q'][:,9])*1000,do=do)
    return a

def base(group,no,ncol,width):
    im=Image.new('RGB',(WIDTH,HEIGHT),BG)
    d=ImageDraw.Draw(im)
    if no in HEAD:
        title,meta,note=HEAD[no]
    else:
        r=group[0]['row']
        title='서랍 열기' if r['task']=='DO' else '버튼 누르기'
        meta=f"{r['model']}    +{int(r['step'])//1000}k    ·    {r['case_id']}"
        note=r['selection']
    text(d,30,40,title,34)
    text(d,1888,41,meta,26,BLUE,'rm')
    for i,a in enumerate(group):
        x,y=26+int(1884/ncol)*(i%ncol),82+463*(i//ncol)
        a['xy']=x,y
        r=a['row']
        d.rounded_rectangle((x,y,x+width-1,y+448),12,fill=BOX)
        name=r['model'] if no==8 else r['condition']
        caption=r['case_id'] if no==8 else r['seed'] if no!=10 else f"+{int(r['step'])//1000}k"
        text(d,x+16,y+23,name,26)
        text(d,x+164,y+23,caption,23,BLUE)
        hit=r['success_any']=='1'
        label='성공  ·  첫 도달 '+r['first_success'] if hit else '실패'
        text(d,x+width-16,y+23,label,21,TEAL if hit else RED,'rm')
    text(d,26,1037,'0.5×',28,BLUE)
    text(d,420,1035,note,21,GREY)
    text(d,1890,1035,'상단은 에피소드 결과    /    하단은 현재 상태',20,GREY,'rm')
    return im

def render(rows,out,no):
    ncol=2 if no<=8 else 3
    w=1884//ncol-16
    tracks=[track(r,w) for r in rows]
    image=base(tracks,no,ncol,w)
    target=out/(('review_' if no<8 else '') + Path(rows[0]['video']).name)
    proc=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-nostdin','-v','error','-n',
            '-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','40','-i','pipe:0','-an',
            '-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-colorspace','bt709',
            '-color_trc','bt709','-color_primaries','bt709','-c:v','libx264','-preset','veryfast',
            '-crf','18','-g','40','-threads','2','-movflags','+faststart',str(target)],stdin=subprocess.PIPE,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)|getattr(subprocess,'BELOW_NORMAL_PRIORITY_CLASS',0))
    err=0.
    try:
        # One graphics context per physical case. A given case's saved positions vary by arm.
        from contextlib import ExitStack
        with ExitStack() as stack:
            renders={}
            for a in tracks:
                case=a['row']['case_id']
                if case not in renders:
                    renders[case]=stack.enter_context(mj.Renderer(a['m'],height=TILE_H,width=w))
            for k in range(501):
                im=image.copy()
                canvas=ImageDraw.Draw(im)
                text(canvas,132,1036,f'STEP   {k:03d} / 500',24)
                for a in tracks:
                    x,y=a['xy']
                    model,d=a['m'],a['d']
                    d.qpos[:]=a['q'][k]
                    mj.mj_kinematics(model,d)
                    mj.mj_camlight(model,d)
                    mj.mj_fwdPosition(model,d)
                    if k:
                        physical=d.body('drawer_link' if a['do'] else 'button').xpos+[0,-.16 if a['do'] else -.193,0]
                        tcp=.5*(d.site('leftEndEffector').xpos+d.site('rightEndEffector').xpos)
                        err=max(err,float(np.linalg.norm(tcp-a['tcp'][k-1])),float(np.linalg.norm(physical-a['obj'][k-1])))
                        assert err<1e-8
                    rnd=renders[a['row']['case_id']]
                    rnd.update_scene(d,camera=a['cam'],scene_option=a['opt'])
                    im.paste(Image.fromarray(rnd.render()),(x,y+48))
                    text(canvas,x+16,y+419,('개방  ' if a['do'] else '눌림  ')+f"{round(a['disp'][k],1) or 0:.1f} mm",20)
                    if not k:
                        text(canvas,x+w-16,y+419,'시작',20,GREY,'rm')
                        continue
                    if a['do']:
                        distance=a['distance_mm'][k-1]
                        text(canvas,x+203,y+419,f'거리 {distance:.1f} mm',19,BLUE if distance<=30 else GREY)
                    if a['contact'][k-1]:
                        text(canvas,x+w-110,y+419,'접촉',20,BLUE,'rm')
                    hit=a['success'][k-1]
                    text(canvas,x+w-16,y+419,'도달' if hit else '미달',20,TEAL if hit else GREY,'rm')
                frame=im.tobytes()
                for _ in range(20 if k==0 else 41 if k==500 else 1):
                    proc.stdin.write(frame)
    finally:
        proc.stdin.close()
        status=proc.wait()
    assert status==0
    print(target.name,err,flush=True)
    return {'file':target.name, 'frames':560,'max_tcp_object_error_m':err,'sha256':hashlib.sha256(target.read_bytes()).hexdigest()}

if __name__=='__main__':
    out=Path(sys.argv[1])
    out.mkdir(parents=True,exist_ok=False)
    rows=list(csv.DictReader((ROOT/'media_index.csv').open(encoding='utf8')))
    started=time.monotonic()
    items=[]
    for n in range(1 if '--all' in sys.argv else 8,11):
        selected=[r for r in rows if r['video'].startswith(f'media/clips/{n:02d}_')]
        items.append(render(selected,out,n))
    (out/'receipt.json').write_text(json.dumps({'seconds':time.monotonic()-started,
           'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           'new_environment_steps':0,'clips':items},indent=2),encoding='utf8')
