from visual import *
import cv2
out=Path(sys.argv[1]).resolve(strict=True)
assert out.parent==DIR/'results'
receipt=folder('verification',__file__)
try:
    shutil.copyfile(DIR/'viewer.template.html',receipt/'viewer.template.html')
    scenes=js(out/'scenes.json')
    movie=out/'masking_comparison.mp4'
    rendered=js(out/'rendered.json')
    assert sha(movie)==rendered['sha256'] and rendered['max_error_m']<=1e-8
    cv2.setNumThreads(1)
    cap=cv2.VideoCapture(str(movie),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    assert cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS)-40)<1e-6
    assert cap.get(cv2.CAP_PROP_FRAME_COUNT)==3920
    decoded=0
    badges=0
    for s in scenes:
        times=[{k for a,b in t['success_intervals'] for k in range(a,b+1)} for t in s['panels']]
        for j in range(560):
            ret=cap.grab()
            assert ret,(s['scene'],j)
            decoded+=1
            k=max(0,min(500,j-19))
            if j<20 or j>=520:
                if j not in {0,559}:continue
            ok,pic=cap.retrieve()
            assert ok and pic.shape==(1080,1920,3)
            for z in range(4):
                # Colour test inside the right edge of the live indicator and the fixed result badge.
                x=28+940*(z%2);y=82+460*(z//2)
                b,g,r=map(int,pic[y+418,x+901])
                b0,g0,r0=map(int,pic[y+23,x+898])
                assert (g-r>28)==(k in times[z]),(s['scene'],k,z,'flag',b,g,r)
                assert (g0>r0)==bool(times[z]),(s['scene'],k,z,'result',b0,g0,r0)
                badges+=1
    assert not cap.grab()
    cap.release()
    web_data=[{**{key:s[key] for key in ('scene','case','parent','k','task','title','note')},
               'panels':[{k:t[k] for k in ('future','arm','first')} for t in s['panels']]} for s in scenes]
    html=(receipt/'viewer.template.html').read_text(encoding='utf8').replace('__SCENE_DATA__',json.dumps(web_data,ensure_ascii=False))
    page=out/'watch.html'
    if page.exists():
        assert page.read_text(encoding='utf8')==html
    else:
        with page.open('x',encoding='utf8') as f:f.write(html)
    record=dict(movie=sha(movie),frames=decoded,verified_status_pairs=badges,duration=decoded/40,
                viewer=sha(page),poster=sha(out/'preview.jpg'),code={p.name:sha(p) for p in receipt.iterdir()},new_transitions=0)
    save(receipt/'verified.json',record)
    print(record,flush=True)
except Exception:
    save(receipt/'failed.json',dict(error=traceback.format_exc()));raise
