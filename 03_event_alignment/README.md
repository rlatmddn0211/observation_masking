# 03 · 손잡이 접근 시점에 맞춘 가림이 버튼 누르기 성공을 보존했나?

[파일럿](../02_masking_pilot/)의 POST에서 BP 결과가 학습 기간에 따라 달라졌다. 95번은 **같은 길이와 위치 분포에서 접근 사건에 맞추는 것 자체가 도움이 된다면 POST에서 SHUFFLE보다 BP 기존 성공 상실이 적을 것**이라는 가설을 정했다.

| 기록 | 역할과 다음 결정 |
|---|---|
| 95 · `20261204T053221Z_f72be8bf` | [계획](../original/95_event_aligned_mask_confirmation_design_v1/protocol.json)과 [창 적격성](../original/95_event_aligned_mask_confirmation_design_v1/preparation/20261204T053221Z_f72be8bf/OFFLINE_STATUS.json)을 고정했다. 파일럿의 1,032개 중 경계 때문에 248개가 빠졌다. R01·R02·R04에서 243·362·179창을 사용했다. |
| 96 · `20261204T060541Z_alignment_7df90628` | R06–R09를 각각 1M까지 학습하고 F01에서 BASE·FULL·SHUFFLE·POST를 +1,024k까지 비교했다. 16분기, 12,800평가. [최종 보고서](../original/96_event_aligned_mask_confirmation_v1/results/20261204T060541Z_alignment_7df90628/analysis/through_1024000/report_ko.md) |
| 97 · 2026-12-08, 별도 학습 실행 없음 | [+768k까지의 검토](../original/97_event_aligned_mask_paper_scope_v1/report_ko.md)에서 보조학습과 사건 정렬을 분리해 비교할 필요를 설명했다. 최종 평가는 [96 완료 기록](../original/96_event_aligned_mask_confirmation_v1/results/20261204T060541Z_alignment_7df90628/FINAL_STATUS.json)을 사용한다. |

## 사전 지정 BP 비교

| 출발 모델 | 시작 성공 /32 | BASE 상실 | FULL 상실 | SHUFFLE 상실 | POST 상실 |
|---|---:|---:|---:|---:|---:|
| R06 | 31 | 0 | 0 | 1 | 0 |
| R07 | 32 | 0 | 0 | 1 | 4 |
| R08 | 32 | 12 | 12 | 12 | 3 |
| R09 | 32 | 6 | 0 | 1 | 8 |
| 합계 | 127 | 18 | 12 | 15 | 15 |

기존 성공의 최종 상실은 두 가림 조건에서 각각 15/127이다. 모델별 분모 31·32·32·32에 동일한 가중치를 준 상실률 차이 SHUFFLE−POST는 **+0.0252%p**다. 단순 합계의 차이 0과 모순되지 않는다. 양의 방향인 모델은 2/4이고, R08을 제외하면 −9.34%p다. 사전에 지정한 +5%p, 3개 이상 양수, 어느 한 모델을 제외해도 양수라는 진행 기준을 충족하지 못했다. [판정 근거](../original/96_event_aligned_mask_confirmation_v1/results/20261204T060541Z_alignment_7df90628/analysis/through_1024000/evidence.json)

## 사후에 확인한 DO 비교

| 조건 | 전체 DO AUC | DO 최종 성공 /128 | BP 최종 성공 /128 |
|---|---:|---:|---:|
| BASE | 22.71% | 50 | 110 |
| FULL | 8.72% | 39 | 116 |
| SHUFFLE | 18.24% | 42 | 113 |
| POST | 30.66% | 48 | 113 |

POST의 DO AUC는 SHUFFLE보다 12.43%p 높았지만, 마지막 성공 수는 BASE보다 2건 적었다. R06에서 AUC 차이가 +40.04%p이고, R07에서는 −4.98%p였다. 이 차이가 다른 후속 시드에서도 나타나는지 보려고 [98번](../04_repeatability/)에서 DO AUC를 주 지표로 고정했다. [전체 대응표](../original/101_masking_research_status_v1/results/20261217T060543Z_c1891e3c/post_shuffle.csv)

![96번 네 과제 성공률](../original/96_event_aligned_mask_confirmation_v1/results/20261204T060541Z_alignment_7df90628/analysis/through_1024000/learning_curves.png)

[기술 검증](../original/96_event_aligned_mask_confirmation_v1/results/20261204T060541Z_alignment_7df90628/technical/COMPLETE.json) · [학습과 평가](../original/96_event_aligned_mask_confirmation_v1/results/20261204T060541Z_alignment_7df90628/src/run.py) · [물리 초기조건](../original/96_event_aligned_mask_confirmation_v1/results/20261204T060541Z_alignment_7df90628/evaluation_cases/manifest.json) · [사례별 결과](../original/96_event_aligned_mask_confirmation_v1/results/20261204T060541Z_alignment_7df90628/analysis/through_1024000/case_results.csv)
