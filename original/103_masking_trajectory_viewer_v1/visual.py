from pathlib import Path
import os, sys, json, time, datetime, hashlib, shutil, uuid, traceback
DIR=Path(__file__).resolve().parent
BASE=DIR.parent
C96=BASE/'96_event_aligned_mask_confirmation_v1/results/20261204T060541Z_alignment_7df90628'
C98=BASE/'98_post_do_auc_replication_v1/results/20261210T045948Z_repeat_44781165'
ASSETS=Path(sys.prefix)/'Lib/site-packages/metaworld/assets'
def js(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,x):
    with p.open('x',encoding='utf8') as f:json.dump(x,f,indent=2,ensure_ascii=False,allow_nan=False)
def folder(root,source):
    out=DIR/root/(datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:6])
    out.mkdir(parents=True,exist_ok=False)
    for p in set([Path(__file__),Path(source)]):shutil.copyfile(p,out/p.name)
    print(str(out),flush=True)
    return out
import numpy as np
import mujoco as mj
from PIL import Image, ImageDraw, ImageFont
panel={i['initial_case_id']:i for i in js(C98/'evaluation_cases/manifest.json')['cases']}
def scene(task,case,width=720,height=360):
    initial=panel[case]['initial_state']
    do=task=='DO'
    xml=ASSETS/'sawyer_xyz'/('sawyer_drawer.xml' if do else 'sawyer_button_press.xml')
    m=mj.MjModel.from_xml_path(str(xml))
    m.body('drawer' if do else 'box').pos[:]=initial['rand_vec']
    if do:m.site('goal').pos[:]=initial['goal']
    m.vis.global_.offwidth=width
    m.vis.global_.offheight=height
    m.vis.quality.shadowsize=1024
    m.vis.quality.offsamples=2
    opt=mj.MjvOption()
    opt.sitegroup[:]=0
    opt.geomgroup[3:]=0
    opt.flags[mj.mjtVisFlag.mjVIS_JOINT]=0
    data=mj.MjData(m)
    return m,data,opt,initial
def pose(m,data,q):
    data.qpos[:]=q
    mj.mj_kinematics(m,data)
    mj.mj_camlight(m,data)
    mj.mj_fwdPosition(m,data)
def camera(target,az,el,dist):
    cam=mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:]=target
    cam.azimuth=az
    cam.elevation=el
    cam.distance=dist
    return cam
