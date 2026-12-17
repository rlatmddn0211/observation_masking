# 04 · 같은 모델의 새 후속 시드와 새 모델에서 차이가 반복됐나?

[98번 설계](../original/98_post_do_auc_replication_v1/results/20261210T045948Z_repeat_44781165/protocol.json) · 실행 `20261210T045948Z_repeat_44781165`. POST가 SHUFFLE보다 DO의 전체 정규화 AUC를 높인다는 가설을 새 후속 난수에서 확인한다. 96에서 발견한 F01 차이는 동기 자료로 분리했다. 원래 +0 평가 512행을 재사용했다.

## 98A · R06–R09의 1M 상태에서 다시 출발

F02에는 BASE·FULL·SHUFFLE·POST, F03에는 SHUFFLE·POST가 있다. 네 모델에서 24분기, 분기당 1,024k, 384개 학습 구간과 새 평가 18,432회를 완료했다. [완료 검증](../original/98_post_do_auc_replication_v1/results/20261210T045948Z_repeat_44781165/analysis/A/VERIFIED.json) · [한국어 보고서](../original/98_post_do_auc_replication_v1/results/20261210T045948Z_repeat_44781165/analysis/A/report_ko.md)

| 모델 | F02 DO AUC 차이 | F03 DO AUC 차이 | 두 시드 평균 | F02 BP 상실 P / S | F03 BP 상실 P / S |
|---|---:|---:|---:|---:|---:|
| R06 | −5.47 | −14.94 | −10.21 | 0 / 26 | 2 / 4 |
| R07 | +24.61 | −3.81 | +10.40 | 3 / 0 | 0 / 0 |
| R08 | 0.00 | +1.17 | +0.59 | 0 / 4 | 7 / 11 |
| R09 | −6.54 | −41.41 | −23.97 | 0 / 13 | 0 / 0 |
| 동일 가중 평균 또는 건수 합 | +3.15 | −14.75 | **−5.80** | 3 / 43 | 9 / 15 |

DO 차이는 POST−SHUFFLE, 단위는 %p다. BP는 시작 성공에서 최종 실패한 건수로, P는 POST, S는 SHUFFLE이다. 시드마다 R06에서 각 31건, 나머지 모델에서는 각 32건이 시작 성공이다. [대응 원표](../original/101_masking_research_status_v1/results/20261217T060543Z_c1891e3c/post_shuffle.csv)

- **DO**에서 8개 모델·시드 쌍 중 POST가 높은 쌍은 2개, 같은 쌍은 1개, 낮은 쌍은 5개다. R09를 평균에서 제외하면 +0.26%p로 바뀐다. F02의 POST−BASE는 −0.90%p, POST−FULL은 +8.20%p다. [모델 제외 결과](../original/98_post_do_auc_replication_v1/results/20261210T045948Z_repeat_44781165/analysis/A/evidence.json)
- **BP**에서 상실률 SHUFFLE−POST는 모델 동일 가중으로 +18.32%p다. R06 F02의 26건 차이가 가장 크고 R07 F02에서는 반대다. 시작 성공 254이력 중 POST는 전 시점 성공 198건, 중간 실패 후 최종 성공 44건, 최종 실패 12건이다. SHUFFLE은 144건, 52건, 58건이다. [분기별 이력](../verification/branches.csv)
- [99–101의 행동 분석](../05_behavioral_analysis/)은 같은 평가를 이용해 어느 행동 구간과 학습 시점에서 차이가 있었는지 정리한다.

![98A 과제별 학습 곡선](../original/98_post_do_auc_replication_v1/results/20261210T045948Z_repeat_44781165/analysis/A/learning_curves.png)

## 98B · 별도 초기화 R10–R13, F04

B는 A와 함께 계획했다. 출발 모델을 바꿔도 같은 경향이 보이는지 확인한다. 네 모델 각각 1M을 먼저 학습한 후, 모델마다 SHUFFLE·POST 두 분기를 +1,024k 학습하는 계획이다. 기존 평가 패널을 공유한다. [시드](../original/98_post_do_auc_replication_v1/results/20261210T045948Z_repeat_44781165/seed_manifest.json) · [실행 계획](../original/98_post_do_auc_replication_v1/results/20261210T045948Z_repeat_44781165/execution_plan.csv)

**2026-12-17 16:08:58 한국시간 기준** R10–R12의 초기 학습과 +0 평가가 완료됐다. R13 원장에는 학습 전이 563,203개가 완료로 기록돼 있었다. 4개 모델 합계 학습 3,563,203전이, 시작 평가 192,000전이다. F04의 후속 학습 구간은 0/128개였다. 이 시점에 B의 조건별 효과는 미측정이다. [시각과 상태](snapshot.json) · [개별 원장 해시](cost_journals.csv)

## 실행과 비용

| 단계 | 초기 학습 | 후속 학습 | 평가 | 기술 검사 |
|---|---:|---:|---:|---:|
| 96 | 4,000,000 | 16,384,000 | 6,400,000 | 36,000 |
| 98A | 0 | 24,576,000 | 9,216,000 | 98 공통 42,000 |
| 98B 시점 기록 | 3,563,203 | 0 | 192,000 | 공통 검사 재계상 없음 |

원장의 I와 C는 발행과 완료를 뜻한다. 저장소에 넣은 [원장 표](cost_journals.csv)는 각 제어 원장의 상대경로, 읽은 시각, 바이트 해시, 발행·완료 수, 완료 파일과 체크포인트 해시를 담는다. 진행 중 원장은 그 시각에 읽은 접두부의 해시다. 연구 실행 비용과 이번 저장소 작성 비용은 따로 센다.

[98 첫 시도](../original/98_post_do_auc_replication_v1/results/20261210T045717Z_repeat_8d3cd2fd/QUEUE_FAILED.json) `20261210T045717Z_repeat_8d3cd2fd`는 기술 검사 시작 중 import 오류로 환경 전이 전에 멈췄다. 경로와 실행 ID가 다른 [수정본의 기술 검증](../original/98_post_do_auc_replication_v1/results/20261210T045948Z_repeat_44781165/technical/COMPLETE.json)을 보존했다.

[마스킹](../original/98_post_do_auc_replication_v1/results/20261210T045948Z_repeat_44781165/src/mask.py) · [학습 제어](../original/98_post_do_auc_replication_v1/results/20261210T045948Z_repeat_44781165/src/run.py) · [평가](../original/98_post_do_auc_replication_v1/results/20261210T045948Z_repeat_44781165/src/runtime96.py) · [분석](../original/98_post_do_auc_replication_v1/results/20261210T045948Z_repeat_44781165/src/report98.py) · [사례표](../original/98_post_do_auc_replication_v1/results/20261210T045948Z_repeat_44781165/analysis/A/case_results.csv)
