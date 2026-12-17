"""Filterable Excel tables. All values are static from A and retain source units."""
from logs import *
import xlsxwriter
def export(path,summary,rows,hist,pairs,lopo,logdir):
    if path.exists(): raise FileExistsError(path)
    with xlsxwriter.Workbook(str(path),{'strings_to_urls':False,'strings_to_formulas':False}) as book:
        book.set_properties({'title':'98 A | R06–R09 • F02 · F03','comments':'20261210T045948Z_repeat_44781165'})
        styles={}
        for key,font,size,fg,bg in [('title',True,15,'#FFFFFF','#112E46'),('sub',False,10,'#17354F','#E1EEF3'),('head',True,10,'#FFFFFF','#13665F'),('key',True,10,'#10334F','#EFF4F8'),('plain',False,10,'#17354F','#FFFFFF')]:
            styles[key]=book.add_format({'font_name':'Malgun Gothic','font_size':size,'bold':font,'bg_color':bg,'font_color':fg,'valign':'vcenter','indent':1})
        number=book.add_format({'num_format':'#,##0.0000;[Red]-#,##0.0000;0.0000','font_size':10,'font_name':'Calibri','font_color':'#193C51'})
        integer=book.add_format({'num_format':'#,##0','font_size':10,'font_name':'Calibri','font_color':'#193C51'})
        def sheet(key,title,desc,width):
            ws=book.add_worksheet(key)
            ws.hide_gridlines(2); ws.set_zoom(85); ws.set_tab_color('#128175' if '학습' not in key else '#426B92')
            ws.merge_range(0,0,0,width,'98  /  A     '+title,styles['title'])
            ws.merge_range(1,0,1,width,desc,styles['sub'])
            ws.set_row(0,34); ws.set_row(1,26); ws.set_default_row(18)
            ws.set_landscape(); ws.fit_to_pages(1,0); ws.repeat_rows(0,3)
            return ws
        def data(key,title,desc,df,freeze):
            ws=sheet(key,title,desc,len(df.columns)-1)
            ws.write_row(3,0,list(df.columns),styles['head']); ws.set_row(3,26)
            ws.freeze_panes(4,freeze); ws.autofilter(3,0,3+len(df),len(df.columns)-1)
            for j,col in enumerate(df.columns):
                numeric=pd.api.types.is_numeric_dtype(df[col])
                width=max(13,len(col)+5)
                if not numeric: width=max(width,min(76,int(df[col].astype(str).str.len().max())+3))
                ws.set_column(j,j,width,integer if pd.api.types.is_integer_dtype(df[col]) else number if numeric else None)
            for i,record in enumerate(df.itertuples(index=False,name=None),4):
                for j,val in enumerate(record):
                    if pd.isna(val):continue
                    ws.write(i,j,val,styles['key'] if j<freeze else None)
        overview=sheet('읽는 법','최종 결과   |   R06–R09   •   F02 / F03','20261210T045948Z_repeat_44781165     /     A만 집계     /     기록된 평가와 업데이트의 수치 표',1)
        overview.set_column(0,0,30); overview.set_column(1,1,134)
        info=[('과제','DO 서랍 열기  ·  BP 버튼 누르기  ·  DC 서랍 닫기  ·  PU 물체 밀기'),
              ('후속 난수','F02는 BASE · FULL · SHUFFLE · POST, F03은 SHUFFLE · POST. 부모 4개에서 24개 분기.'),
              ('평가','부모별 과제당 동일한 32개 물리 사례. 시작 평가 512건 공유, 후속 평가 18,432건. 에피소드당 500스텝.'),
              ('조건별 · 분기별','N은 평가 분모. n0k … n1024k는 해당 추가 학습 시점에 에피소드 중 1회 이상 성공한 수. end1024는 +1024k의 마지막 스텝 성공 수.'),
              ('auc512_pct · auc1024_pct','추가 0–512k 및 0–1024k의 정규화 사다리꼴 면적(%). 평가 사이 간격을 반영. 대비 단위는 %p.'),
              ('all7 · recovered_final','시작 성공 중 7회 관측 모두 성공한 수와 중간 실패 관측 후 최종에 성공한 수.'),
              ('lost_final · gained_final','시작 성공 중 최종 실패한 수와 시작 실패 중 최종 성공한 수.'),
              ('gain_events · loss_events','인접 평가 사이 0→1 및 1→0 횟수. recovery_events는 이전에 성공한 적 있는 이력의 0→1 횟수.'),
              ('조건 대비 · 제외 평균','AUC 차이는 POST−대조. BP 상실률 차이는 대조−POST이며 시작 성공을 분모로 계산. 부모 안 시드 평균 후 부모 동일 가중.'),
              ('시점별 원표 · 사례 이력','z는 관측 시점별 성공 여부. +0은 최초 평가를 공통 사용. 3,072개 이력에서 같은 물리 사례가 반복됨.'),
              ('개방 집계 · 개방 사례','DO의 +128k 및 +256k 평가. 접근은 손–손잡이 30 mm 이내. 사건 후 80스텝 내 5 mm 이상 개방의 분모는 해당 측정 가능 사례.'),
              ('학습 전체 · 학습 64k','train 열은 훈련 에피소드의 수치. 결정적 평가와 구분. critic_mean은 해당 범위 모든 업데이트 평균. alpha_final은 구간 끝 값.'),
              ('공란','측정 대상이 없거나 해당 계산이 정의되지 않은 항목. BASE에는 보조학습이 없음.'),
              ('입력',str(A)),('독립 검산','VERIFIED.json   /   384개 구간 · 18,944개 평가 라벨 · 64개 과제별 대비 · 128개 표집 대응 검산')]
        for i,(k,v) in enumerate(info,3):
            overview.set_row(i,28); overview.write(i,0,k,styles['key']);overview.write(i,1,v,styles['plain'])
        data('조건별','시드 · 조건 · 과제별 결과','부모 4개 합산  /  과제별 N = 128  /  n은 성공 건수  /  AUC 단위 %',summary,3)
        data('분기별','24분기 × 4과제','각 행 N = 32  /  시점은 추가 학습 전이 수  /  AUC 단위 %',rows,4)
        data('조건 대비','부모 · 시드별 대응 차이','POST−대조의 AUC 차이와 대조−POST의 상실률 차이  /  단위 %p',pairs,5)
        data('제외 평균','부모 평균과 해당 부모를 제외한 평균','단위 %p. SHUFFLE 대비는 F02 · F03, FULL 및 BASE 대비는 F02.',lopo,2)
        data('시점별 원표','전체 평가 시점','+0은 SHARED_START. relative_step은 추가 학습 전이 수.',csv_in('learning_curves'),4)
        data('사례 이력','7회 평가 성공 이력','0 실패 · 1 성공. first_step1024는 +1024k 평가 에피소드 중 최초 성공 스텝.',hist,5)
        data('개방 집계','DO 접근 · 접촉 · 개방','추가 128k와 256k. measured 열은 해당 사건 후 진행량의 측정 분모.',csv_in('phase_counts'),4)
        data('개방 사례','DO 개별 사례','개방 거리 단위 mm. 해당 사건이나 후속 측정이 없으면 공란.',csv_in('phase_case_metrics'),4)
        for key,fn,desc in [('학습 전체','training_1024k.csv','분기별 1,024,000 업데이트. 과제당 훈련 에피소드 512개.'),('학습 64k','training_64k.csv','분기별 16구간. 64,000 업데이트마다 과제당 훈련 에피소드 32개.')]:
            data(key,'학습 로그   /   '+fn,desc,pd.read_csv(logdir/fn),3)
