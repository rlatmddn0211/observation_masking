# 파일의 출처와 독립 검산

## 검산을 시작하는 순서

GitHub의 특정 커밋을 체크아웃한 뒤 저장소 루트에서 실행한다. Windows에서는 짧은 상위 경로를 권장한다. 원본은 Windows와 Python 3.12.0에서 기록했다. 파일 줄바꿈을 자동 변환하면 해시가 달라져 저장소에서 줄바꿈 변환을 끄도록 설정했다.

```sh
python -B verification/integrity.py
python -B verification/check.py --compare-101 original/101_masking_research_status_v1/results/20261217T060543Z_c1891e3c/branch_task.csv
python -B verification/recheck_101.py
python -B 02_masking_pilot/check_pilot.py
```

기본 검산에는 표준 라이브러리만 쓴다. 81번 수치와 영상을 검사할 때는 별도의 환경에 [검산 의존성](../verification/requirements-review.txt)을 설치한다.

```sh
python -m pip install -r verification/requirements-review.txt
python -B 01_behavioral_observation/check_observations.py
python -B media/check_media.py --labels --decode
```

[검산표 추출과 재생성](../verification/) · [저장 자세 재구성](../media/) · [출발 모델과 학습 스텝별 비용](../04_repeatability/cost_journals.csv)

- `integrity.py`는 [해시 목록](sha256.txt) 자체를 제외한 배포 파일의 SHA-256과 문서 상대 링크, 사본 출처표, 당시 발표 표와 평가 사본의 물리 사례 키·성공 여부, 원장 합계를 확인한다. 저장소 신원은 Git 커밋 전체 SHA로 따로 고정한다.
- `check.py`는 평가 시점마다 500개 성공 플래그의 OR를 계산하고 고유 에피소드에서 17,920행으로 확장한다. 공통 +0의 연결로 늘어난 2,304행은 추가 평가가 아니다. 검산에 사용한 [발표 대비](../verification/source/reported_contrasts.csv)와 [96·98A의 입력 신원](../verification/source/inputs.csv)을 확인할 수 있다.
- `recheck_101.py`는 101번이 읽은 모든 원본의 해시를 [복사 기록](original_files.csv)과 대조하고 사본 해시도 따로 검사한다. 그 뒤 임시 폴더에서만 98A의 출력 해시 참조를 경로가 정리된 사본에 연결한다. 원래 101번 분석 코드는 그대로 두며, 결과 CSV 4개의 바이트 해시를 원래 영수증과 비교한다.
- 81번의 800개 DO 평가 및 2,500개 훈련 에피소드에서 추출한 정보와 93–94 공통 3,200행은 각 폴더의 독립 검산 코드로 확인한다. [01 출처](../01_behavioral_observation/provenance.csv) · [02 출처](../02_masking_pilot/provenance.csv)
- 영상은 [복사·생성별 해시](../media/copies.csv)와 [원자료 보관 목록](../media/source_sha256.csv)을 참조한다. 검토용 비교본을 다시 만들 때 필요한 추가 라이브러리와 글꼴은 [영상 안내](../media/)에 있다.

## 실제 구현을 찾는 방법

`original/` 아래에서는 원 프로젝트의 번호별 상대 배치를 유지한다. 각 실행의 `src/`를 우선한다. 상위 작업용 스크립트와 실행 시점에 복사된 코드는 버전과 경로가 다를 수 있다. 원본 위치는 개인 폴더를 제외한 프로젝트 기준이다.

| 내용 | 자료 |
|---|---|
| 기본 SAC와 과제 | [학습기](../original/98_post_do_auc_replication_v1/results/20261210T045948Z_repeat_44781165/src/baseline81/practice_allocation/learning.py) · [환경](../original/98_post_do_auc_replication_v1/results/20261210T045948Z_repeat_44781165/src/baseline81/practice_allocation/environment.py) · [설정](../original/98_post_do_auc_replication_v1/results/20261210T045948Z_repeat_44781165/src/baseline81/configs/learner.json) · [평가](../original/98_post_do_auc_replication_v1/results/20261210T045948Z_repeat_44781165/src/baseline81/evaluation.py) |
| 92–94 | [92 구현](../original/92_do_masking_pilot_v1/worker.py) · [93의 실제 가림](../original/93_do_masking_reference_repair_v1/results/20261124T021602Z_repair_41e4f569/src/mask.py) · [94 연장](../original/94_do_masking_long_continuation_v1/results/20261127T070345Z_extended_48a49e05/src/longrun.py) |
| 95–96 | [계획](../original/95_event_aligned_mask_confirmation_design_v1/protocol.json) · [창 배열](../original/96_event_aligned_mask_confirmation_v1/results/20261204T060541Z_alignment_7df90628/archive.npz) · [실행](../original/96_event_aligned_mask_confirmation_v1/results/20261204T060541Z_alignment_7df90628/src/run.py) · [분석](../original/96_event_aligned_mask_confirmation_v1/results/20261204T060541Z_alignment_7df90628/src/report96.py) |
| 98 | [실행 계획](../original/98_post_do_auc_replication_v1/results/20261210T045948Z_repeat_44781165/execution_plan.csv) · [가림](../original/98_post_do_auc_replication_v1/results/20261210T045948Z_repeat_44781165/src/mask.py) · [보조 예측](../original/98_post_do_auc_replication_v1/results/20261210T045948Z_repeat_44781165/src/worker.py) · [실행](../original/98_post_do_auc_replication_v1/results/20261210T045948Z_repeat_44781165/src/run.py) · [당시 검산](../original/98_post_do_auc_replication_v1/results/20261210T045948Z_repeat_44781165/src/verify98.py) |
| 99–101 | [분해](../original/99_mask_effect_source_analysis_v1/results/20261214T064742Z_mask_effect_ae06d6b0/executed_analysis.py) · [로그](../original/100_stage_a_final_tables_v1/results/20261217T050711Z_logs_f5ac48/logs.py) · [통합 표](../original/100_stage_a_final_tables_v1/results/20261217T051125Z_tables_0276b0/tables.py) · [재집계](../original/101_masking_research_status_v1/results/20261217T060543Z_c1891e3c/reconcile.py) |
| 103–104 | [실제 렌더링](../original/103_masking_trajectory_viewer_v1/render.py) · [영상 분할](../original/104_masking_clips_v1/split.py) · [검토본 생성기](../media/render_comparisons.py) |

[96 실행 환경](../original/96_event_aligned_mask_confirmation_v1/results/20261204T060541Z_alignment_7df90628/technical/runtime.json)과 [98 실행 환경](../original/98_post_do_auc_replication_v1/results/20261210T045948Z_repeat_44781165/technical/runtime.json)에 기록된 핵심 패키지는 NumPy 2.2.4, PyTorch 2.5.1+cu121, Gymnasium 1.2.3, MuJoCo 3.5.0, Meta-World 3.0.0, Stable-Baselines3 2.7.1이다. [81번 기본 설정과 의존성](../original/81_basic_sac_observation_campaign_v1/baseline_manifest.json)도 보존했다.

## 공개 범위와 누락

- 이 검토본은 비공개 저장소에 보관한다. 89–91의 개별 원본 폴더를 현 작업 트리에서 찾지 못했다. [보존 요약 발췌](../original/research_archive_through_93_ko.md)와 81의 저장 수치에서 확인 가능한 부분을 다시 계산했다. 91의 별도 실행 ID는 확인하지 못했다.
- [원본 표](original_files.csv)의 `source_sha256`은 원 파일, `copy_sha256`은 배포 파일을 가리킨다. `exact`는 동일 바이트, `excerpt`는 발췌, 나머지는 절대경로 정리·문서 링크 조정·통합 문서 재포장이다. 과거 실행 영수증 속 해시는 당시 원본을 가리킨다. 원 경로가 없는 항목의 보관 ID는 로컬 파일을 여는 링크로 쓰지 않는다.
- 개인 경로, 인증 자료, 가상환경, 전체 replay, 모델 가중치와 체크포인트, 물리 복원 파일, 전체 훈련 로그 및 대용량 원본 궤적은 제외했다. 보조 입력으로 실제 사용한 작은 고정 관측 창 배열과 저장 결과에서 추출한 수치 사본은 포함한다. 원본 전체에서 다시 추출하려면 별도 보관된 원자료가 필요하다. 전체 학습이나 정책 재평가는 이 검토본만으로 재실행할 수 없다.
- 103번의 98초 통합본은 같은 내용을 7개 클립으로 제공하므로 해시와 코드만 남겼다. 98B는 원장 시점까지만 실렸다. 99의 중간 로그 및 97의 연구 구상은 해당 시점의 기록이며 최종 판단에는 96과 98A의 완료 결과를 우선한다.
- 파일 정리 과정에서 경로·레이블·해시를 검산하고 기존 영상을 분리하거나 저장된 자세로 다시 그렸다. 새 학습, 환경 전이, 정책 추론 및 모델 재평가는 0회다. 전체 학습을 외부 PC에서 재현하는 검증은 수행하지 않았다.
