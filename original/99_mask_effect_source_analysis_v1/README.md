# POST와 SHUFFLE의 학습 영향 분해

96번의 F01 완료 기록과 98번의 F02·F03 중간 기록을 분석했다. 공통 평가 범위는 추가 학습 0–512k이고, 96번의 0–1,024k는 별도로 보고한다. 새 학습·평가·모델 실행 비용은 0이다.

[한국어 결과 보고서](results/20261214T064742Z_mask_effect_ae06d6b0/report_ko.md) · [완료 영수증](results/20261214T064742Z_mask_effect_ae06d6b0/FINAL_STATUS.json) · [독립 검산](results/20261214T064742Z_mask_effect_ae06d6b0/verification/20261214T065241Z_6964c7ce/verification.json)

프로젝트 루트에서 첫 명령을 실행하면 새로운 분석 폴더가 생긴다. 두 번째 명령은 이 보고서의 고정 분석을 검산한다. 새 분석을 검산할 때는 두 번째 명령에 출력 폴더를 전달한다. Python 3.12.0, NumPy 2.2.4, PyArrow 21.0.0을 사용했다.

```powershell
.\13_e0_e3_autonomous_queue_v1\.venv\Scripts\python.exe -B .\99_mask_effect_source_analysis_v1\analyze.py
python -B .\99_mask_effect_source_analysis_v1\verify.py .\99_mask_effect_source_analysis_v1\results\20261214T064742Z_mask_effect_ae06d6b0
```

원본 위치와 해시는 실행 폴더의 `input_receipt.csv`와 검산 영수증에 있다. 분석 구간은 코드에 고정되어 있으며 실시간 상태는 읽은 시점의 값으로 기록한다.
