# 평가 원본에서 DO 학습 곡선과 BP 상실을 검산하는 방법

여기서는 **96의 F01과 98A의 F02·F03**을 다룬다. 두 연구에서 같은 R06–R09와 같은 과제별 32개 물리 사례를 사용했다. 고유 출발 모델은 4개다. 98B의 R10–R13과 93·94의 파일럿은 이 표에서 제외했다. 99–101은 기존 기록을 다시 분석한 자료다.

## 다른 PC에서 확인하기

저장소 루트에서 Python 3.12 표준 라이브러리로 실행할 수 있다. 환경, GPU, 모델 파일, 네트워크가 필요 없다.

```sh
python -B verification/check.py
python -B verification/check.py --output rebuilt
```

첫 명령은 [500스텝 성공 이력](source/episodes.csv)을 풀어 모든 행을 다시 계산하고, 아래 표와 수록된 96·98A의 공식 요약값을 대조한다. 하나라도 어긋나면 오류를 낸다. 둘째 명령은 같은 계산을 새 폴더에 저장한다. 이미 존재하는 폴더에는 쓰지 않는다. CSV의 줄 끝은 LF 기준이며 원본 비교 시 CRLF도 허용한다.

[101번의 기존 집계표](../original/101_masking_research_status_v1/results/20261217T060543Z_c1891e3c/branch_task.csv)와도 대조할 수 있다. 두 과제의 80행에서 양쪽에 공통으로 존재하는 13개 수치 열을 대조했다. 1,040개 값이 모두 일치했다.

```sh
python -B verification/check.py --compare-101 original/101_masking_research_status_v1/results/20261217T060543Z_c1891e3c/branch_task.csv
```

| 파일 | 내용 |
|---|---|
| [evaluations.csv](evaluations.csv) | 지정한 일곱 열. 40개 분기 × 7시점 × 2과제 × 32사례 = 17,920행 |
| [shared_starts.csv](shared_starts.csv) | 공통 +0 평가 256건의 출처. `source_line`은 헤더를 1행으로 센 `source/episodes.csv` 행 번호 |
| [branches.csv](branches.csv) | 모델·시드·조건·과제별 80행. 시점별 성공 수, 전체 및 초기 AUC, 기존 성공의 상실·유지·회복, 초기 실패의 최종 획득 |
| [paired.csv](paired.csv) | 같은 모델과 시드의 POST 및 각 대조 조건 차이 |
| [by_seed.csv](by_seed.csv) | 4개 출발 모델을 같은 비중으로 평균한 시드별 차이 |
| [contrasts.csv](contrasts.csv) | 96과 98A를 분리한 전체 대비. 98A의 BASE·FULL 비교는 F02만 사용 |

### 같은 평가가 여러 행이 되는 경우

`seed`는 후속 난수 묶음 ID이며 `step`은 1,000,000 전이의 출발점에서 더 학습한 전이 수다. `task`는 DO(서랍 열기) 또는 BP(버튼 누르기)다. [cases.csv](source/cases.csv)에서 `case_id`와 물리 식별자를 대응시킬 수 있다.

**모든 `step=0` 행은 공유 시작값이다.** 모델·과제·사례별 시작 평가 한 건을 F01 네 조건, F02 네 조건 및 F03 두 조건에 연결했다. 원자료에서 `future=00`, `arm=SHARED_START`인 96번 평가 256건이 2,560행으로 펼쳐진다. 이 중 추가 복사 2,304행을 빼면 고유 에피소드는 15,616건이다. +0 이후에는 모델·시드·조건·시점·과제·사례의 조합이 원자료와 일대일로 대응한다. F03에 BASE와 FULL은 없다.

## 무엇을 계산했나

- 각 에피소드의 `success_any`는 행동 뒤 반환된 1–500번째 공식 성공값 중 한 번이라도 1이면 1이다. 처음부터 끝까지 500개를 사용하고, 초기 상태의 별도 판정은 넣지 않는다. 마지막 스텝의 성공은 `success_final`로 따로 둔다.
- 시점별 성공 수를 32로 나누고, 실제 시점 간격으로 사다리꼴 면적을 합해 전체 길이로 나눈다. 전체 AUC의 0·64·128·256·512·768·1024k 가중치는 각각 1·2·3·6·8·8·4를 32로 나눈 값이다. 초기 AUC는 0–512k만 사용한다. AUC 단위는 %, 두 조건 차이는 %p다.
- DO는 **POST AUC − 대조 AUC**를 본다. BP는 **대조 상실률 − POST 상실률**을 본다. 상실률의 분모는 출발 시 성공한 물리 사례 수이고 분자는 그중 마지막 시점에 실패한 수다. 분모가 0이면 빈칸이다. `all_observed_success`는 일곱 관측 지점 모두 성공한 수다. `recovered_at_end`는 처음과 끝에 성공하고 중간에 한 번 이상 실패한 수다. 시점 사이의 상태는 알 수 없다.
- 98A는 같은 모델에서 F02·F03 차이를 평균한 뒤 4개 모델을 동일 가중한다. F01은 96의 원래 BP 비교와 사후 DO 비교로 분리한다. 96과 98A의 공통 사례를 독립 평가 패널로 보지 않는다.

## 검산 결과

| 범위 | DO 전체 AUC 차이 | BP 최종 상실 POST | BP 최종 상실 SHUFFLE | BP 상실률 차이 |
|---|---:|---:|---:|---:|
| 96 F01 | +12.4268%p | 15/127 | 15/127 | +0.0252%p |
| 98A F02·F03 | −5.7983%p | 12/254 | 58/254 | +18.3216%p |

98A의 DO 차이는 F02에서 +3.1494%p, F03에서 −14.7461%p였다. BP의 표 안 숫자는 합계이며 차이는 모델별 상실률의 평균이다. 출발 시 성공 수가 R06은 31건, 나머지 세 모델은 각각 32건이어서 두 방식에 작은 차이가 생긴다. 98A의 254건은 같은 127건을 두 시드에 대응한 이력 수다.

## 사본의 출처와 재추출

| 연구 | 원본 실행 ID | 출처와 변환 |
|---|---|---|
| 96 | `20261204T060541Z_alignment_7df90628` | 공통 시작 256건과 F01 후속 평가 6,144건 |
| 98A | `20261210T045948Z_repeat_44781165` | F02·F03 후속 평가 9,216건. 96에서 재사용한 시작 행은 대조 후 한 번만 수록 |

[inputs.csv](source/inputs.csv)에 244개 `evaluation.json`, 두 패널 manifest, 두 `case_results.csv`, 두 `evidence.json`의 원본 경로와 SHA-256을 남겼다. 두 패널의 manifest 해시가 같다. [reported_contrasts.csv](source/reported_contrasts.csv)는 기존 `evidence.json`의 비교값을 옮긴 것이다. 당시 공식 대비가 없었던 96 DO AUC 칸은 비워 뒀다.

[episodes.csv](source/episodes.csv)는 원본의 식별자, 성공 지표 및 성공 플래그 500개를 보존한 사본이다. `study`로 해당 실행 폴더를 찾고 그 아래 `trajectory`를 이어 붙이면 원본 NPZ의 위치가 된다. `sha256`은 이 NPZ의 바이트 해시, `sidecar_sha256`은 확장자를 `.json`으로 바꾼 메타데이터의 해시다. `success_step_hex`는 원래 순서대로 첫 값을 최상위 비트로 배치한 63바이트를 16진수 126글자로 표기했다. 끝 4비트는 0으로 채웠다. 원본의 관측·행동 전체와 정책은 이 성공 검산용 사본에서 제외했다.

원 실행 폴더를 보유한 경우에만 [extract.py](extract.py)로 사본을 다시 만들 수 있다. 추출 환경은 Python 3.12.0 및 NumPy 2.2.4였다. `ARCHIVE_ROOT`는 원래 번호별 폴더가 있는 상위 경로로 바꾼다. 원본 경로를 기록한 문자열에서는 상대경로 뒷부분만 대조한다.

```sh
python -B verification/extract.py ARCHIVE_ROOT fresh_source
python -B verification/check.py --source fresh_source
```

추출 시 각 저장 NPZ의 해시를 해당 JSON과 비교했다. 제어 스텝 1–500의 순서, 유효성 및 시간 제한 종료, `success_step`과 `info_success` 일치, 공식 성공 OR·마지막 값·첫 도달·성공 스텝 수를 검산했다. 원본이 없는 PC에서는 에피소드당 500개, 총 7,808,000개의 수록 플래그부터 계산할 수 있다. 원본 NPZ 해시를 다시 확인하려면 해당 아카이브가 필요하다. 새 학습, 정책 추론, 환경 실행은 수행하지 않았다.

