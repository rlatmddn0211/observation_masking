# 05 · 가려진 정보와 접촉 후 행동

**접근에 맞춘 마스크는 실제로 큰 서랍 이동을 가렸을까?** 같은 DO 보조 자료에서 가려진 내용과 평가 중 동작을 나누어 살폈다. 모두 96과 98A에서 나온 기록이다.

| 분석과 실행 ID | 출발 질문과 예상 | 확인 범위와 다음 판단 |
|---|---|---|
| 99 · `20261214T064742Z_mask_effect_ae06d6b0` | 가린 개방 경험이나 접촉 이후의 진행이 성능 차이와 함께 나타날까? | 세 시드의 공통 평가는 +512k까지다. F01의 평가만 +1,024k까지 있었다. [당시 보고서](../original/99_mask_effect_source_analysis_v1/results/20261214T064742Z_mask_effect_ae06d6b0/report_ko.md) |
| 100 · `20261217T050711Z_logs_f5ac48`, `20261217T051125Z_tables_0276b0` | 훈련 구간별 로그와 최종 평가의 순서가 같을까? | 완료된 98A의 24개 분기를 [64k 단위 384행](../original/100_stage_a_final_tables_v1/results/20261217T050711Z_logs_f5ac48/training_64k.csv)과 [결과 통합 문서](../original/100_stage_a_final_tables_v1/results/20261217T051125Z_tables_0276b0/A_98.xlsx)로 정리했다. |
| 101 · `20261217T060543Z_c1891e3c` | 짧은 관측에서 본 차이가 전체 기간에도 남을까? | 93–94, 96 F01, 98A F02·F03의 [분기별 결과](../original/101_masking_research_status_v1/results/20261217T060543Z_c1891e3c/branch_task.csv)와 [대응표](../original/101_masking_research_status_v1/results/20261217T060543Z_c1891e3c/post_shuffle.csv)를 대조했다. 새 부모에 대한 판단은 98B가 별도로 필요하다. |

## 무엇을 가렸나?

[784개 창](../original/99_mask_effect_source_analysis_v1/results/20261214T064742Z_mask_effect_ae06d6b0/archive_mask_content.csv)에서 가린 여덟 프레임의 평균 손–손잡이 거리는 POST 24.81mm, SHUFFLE 30.37mm였다. 가린 동안 개방 방향 이동의 합이 5mm 이상인 창은 **3개와 4개**였다. 두 방법의 가림 시작점은 264창에서 같았고 172창은 두 프레임, 348창은 전혀 겹치지 않았다. SHUFFLE도 실제 사건 프레임을 348창에서 가렸다. [자료별 검산](../original/101_masking_research_status_v1/results/20261217T060543Z_c1891e3c/receipt.json)

F02의 +256–512k 훈련에서 평균 보조 예측 MSE는 FULL 0.00634, SHUFFLE 0.00549, POST 0.00672였다. 같은 기간 DO 훈련 에피소드의 성공 수는 각각 89·127·139/512였다. 예측 오차와 과제 성공을 같은 지표로 쓸 수 없었다. [학습 로그](../original/99_mask_effect_source_analysis_v1/results/20261214T064742Z_mask_effect_ae06d6b0/learning_logs.csv) · [훈련 에피소드](../original/99_mask_effect_source_analysis_v1/results/20261214T064742Z_mask_effect_ae06d6b0/training_episodes.csv)

## 어느 행동 구간에서 차이가 났나?

**사후 선정한 R06 +256k**를 같은 32개 물리 초기조건에서 비교했다. 아래 칸은 모두 POST / SHUFFLE 순서다.

| 후속 시드 | 30mm 진입 (각 32) | 접촉 (각 32) | 접촉 뒤 1초 이내 5mm 추가 개방 (측정 가능 분모) | 공식 성공 (각 32) |
|---|---:|---:|---:|---:|
| F01 | 26 / 13 | 32 / 31 | 28/32 · 0/31 | 24 / 0 |
| F02 | 21 / 18 | 32 / 32 | 11/32 · 7/32 | 4 / 7 |
| F03 | 25 / 13 | 32 / 31 | 7/32 · 6/31 | 2 / 6 |

[96의 R06 진단](../original/98_post_do_auc_replication_v1/results/20261210T045948Z_repeat_44781165/r06_diagnostic_ko.md) · [98A 측정값](../original/98_post_do_auc_replication_v1/results/20261210T045948Z_repeat_44781165/analysis/A/phase_counts.csv) · [101의 R06 표](../original/101_masking_research_status_v1/results/20261217T060543Z_c1891e3c/r06_256k.csv) · [같은 물리 사례 영상](../media/clips/09_DO_R06_F01_F02_F03.mp4)

30mm는 손과 손잡이의 기하학적 거리다. 접촉은 제어 스텝 말단에서 기록한 로봇과 대상 물체의 접촉 쌍으로 확인한다. 추가 개방은 첫 접촉 때의 관절 위치에서 이후 80스텝 이내 최대 개방까지의 차이다. 80스텝이 남은 경우만 분모에 넣는다. 공식 성공은 에피소드 어디에서든 성공 플래그가 한 번 이상 켜졌는지로 판단한다.

F02와 F03에서 POST는 5mm 추가 개방 건수가 더 많았지만 공식 성공은 더 적었다. 첫 접촉 시점의 물리 상태가 같다고 보장할 수 없고, 개방 이후 다시 닫는 경로도 있다. 어떤 학습 업데이트가 차이를 만들었는지는 이 대응으로 식별되지 않는다.

## 기록 간 차이

- 99에서 세 시드 공통 +512k까지의 DO AUC 차이는 +12.94, +2.78, −12.11%p다. 101의 +1,024k 값은 +12.43, +3.15, −14.75%p다. [시드별 두 구간을 나란히 보기](../verification/by_seed.csv)
- 101의 [첫 시도](../original/101_masking_research_status_v1/results/20261217T060536Z_ecd3085a/failed.json)는 집계 중 문자열에 합계를 적용해 멈췄다. [수정된 코드](../original/101_masking_research_status_v1/results/20261217T060543Z_c1891e3c/reconcile.py)로 만든 표 네 개를 [검토용 실행기](../verification/recheck_101.py)로 다시 만들 수 있다.
- 영상에 나온 30mm 진입과 행동 차이는 실제 평가의 일부다. 같은 초기조건에서 출발하더라도 이후 상태는 서로 달라진다. 보조학습이 다른 과제의 행동을 바꾼 경로는 아직 확인되지 않았다.
