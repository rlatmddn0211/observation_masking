# 로봇이 손잡이에 접근할 때 관측을 가리면 무엇이 달라질까?

[두 로봇 정책](01_behavioral_observation/)의 서랍 열기 성공률은 모두 0%였다. 같은 16개 상황에서 한 정책은 **16번 모두** 로봇 손을 손잡이 3cm 이내로 가져갔고, 다른 정책은 **한 번도** 그 거리까지 접근하지 못했다.

**손잡이에 처음 접근한 순간의 관측을 가리면 서랍 열기를 더 빨리 배울까?**

Meta-World에서 하나의 SAC 정책으로 서랍 열기(DO)·닫기(DC), 물체 밀기(PU), 버튼 누르기(BP)를 함께 학습했다. 이때 다음 1초 동안 서랍이 얼마나 더 열릴지 예측하는 **보조 과제에서만 관측을 가렸다.** 행동 선택과 평가에는 전체 관측을 사용했다.

| 분석 질문 | 어떻게 비교했나 |
| --- | --- |
| [가리는 것 자체가 도움이 될까?](02_masking_pilot/) | 기본 SAC, 전체 관측을 쓰는 보조학습, 일부 관측을 가린 보조학습을 비교했다. |
| [언제 가리느냐가 중요할까?](#실제로-가린-입력) | 첫 접근부터 0.1초를 가린 **POST**와 가리는 길이는 같고 시작 시점만 표본 간에 섞은 **SHUFFLE**을 비교했다. |
| [다른 과제에도 영향이 있을까?](03_event_alignment/) | 버튼 누르기에 성공했던 사례를 다시 평가해 성공을 유지하거나 잃거나 되찾는 과정을 추적했다. |

[같은 네 모델에서 두 시드로 반복한 결과](#먼저-보는-결과), 학습 기간 동안의 서랍 열기 평균 성공률(정규화 AUC)은 POST가 SHUFFLE보다 한 시드에서 **3.15%p 높고**, 다른 시드에서 **14.75%p 낮았다**. 버튼 누르기에서 처음에 성공했다가 최종 평가에서 실패한 경우는 두 시드를 합쳐 254건 중 POST 12건, SHUFFLE 58건이었다.

[연구 흐름과 지표](00_research_overview/) · [평가 17,920행](verification/evaluations.csv) · [비교 영상 10편](#비교-영상) · [다른 PC에서 검산하기](verification/) · [원본과 사본의 해시](provenance/original_files.csv)

## 비교 영상

**09 · 같은 서랍에서 후속 시드에 따라 달라진 결과**

위쪽은 POST, 아래쪽은 SHUFFLE이다. 왼쪽부터 F01, F02, F03이다. 영상은 저장된 시뮬레이션 자세를 재구성했다. **성공**은 500스텝 중 한 번이라도 공식 성공 조건에 도달했다는 뜻이다.

https://github.com/user-attachments/assets/d38b52f9-870e-44fa-8de7-0f28b8d848cf

R06 · +256k · DO_95E26 · 14초 · 0.5배속 · [원본 MP4](media/clips/09_DO_R06_F01_F02_F03.mp4)

첫 열에서는 POST만, 둘째 열에서는 SHUFFLE만 성공했다. 셋째 열에서는 두 조건 모두 실패했다. R06의 +256k 비교는 결과를 확인한 뒤 선택했다.

**다른 장면은 제목을 펼쳐 재생할 수 있다.** 각 영상은 14초다. [장면별 측정값](media/) · [화면과 원본 궤적 대응표](media_index.csv)

<details>
<summary><b>08 · DO · R03과 R05는 손잡이에 얼마나 가까이 갔나?</b></summary>

R03과 R05 · 기본 학습 1M · DO_E00과 DO_E01

https://github.com/user-attachments/assets/0aeb2edf-1b54-4387-9f98-2a28ab4f97f7

왼쪽 R03과 오른쪽 R05를 비교한다. 두 사례에서 R03만 30mm 이내에 진입했고 접촉은 두 모델 모두에서 관측됐다.
[원본 MP4](media/clips/08_DO_R03_R05.mp4)

</details>

<details>
<summary><b>10 · BP · 계속 성공한 경우와 상실 후 회복한 경우</b></summary>

R08 · F03 · +128k, +256k, +512k · BP_95E06

https://github.com/user-attachments/assets/fb9adf0b-0120-4ee8-87ee-92084152aaf6

위쪽 POST는 세 번 모두 성공했다. 아래쪽 SHUFFLE은 성공, 실패, 성공 순이다. 각 칸은 서로 다른 학습 시점의 평가다.
[원본 MP4](media/clips/10_BP_R08_recovery.mp4)

</details>

<details>
<summary><b>01 · DO · POST만 서랍을 연 사례</b></summary>

R06 · F01 · +256k · DO_95E04

https://github.com/user-attachments/assets/543d70d7-5d84-4b9d-95e1-3e36096aaabf

네 조건 모두 서랍에 접촉했고 POST만 성공했다.
[원본 MP4](media/clips/01_DO_POST_only.mp4)

</details>

<details>
<summary><b>02 · DO · SHUFFLE만 서랍을 연 사례</b></summary>

R06 · F02 · +256k · DO_95E22

https://github.com/user-attachments/assets/89e70340-d021-4d0a-b763-e6ad83542179

같은 출발 모델에서 SHUFFLE만 성공한 반대 사례다. 01번과는 초기조건도 다르다.
[원본 MP4](media/clips/02_DO_SHUFFLE_only.mp4)

</details>

<details>
<summary><b>03 · DO · 열었다가 다시 닫힌 서랍</b></summary>

R06 · F01 · +256k · DO_95E27

https://github.com/user-attachments/assets/55675157-536c-4a32-a895-4ed3fed6befc

POST가 중간에 성공한 뒤 서랍이 다시 닫혔다. 마지막 프레임에서 성공 조건을 벗어나도 에피소드의 공식 기록은 성공이다.
[원본 MP4](media/clips/03_DO_F01_POST_reclosed.mp4)

</details>

<details>
<summary><b>04 · DO · 03번과 같은 서랍에서 BASE와 FULL만 성공</b></summary>

R06 · F02 · +256k · DO_95E27

https://github.com/user-attachments/assets/1ffbf3fd-6337-4eae-92fa-8b869655b98d

03번과 같은 출발 모델과 물리 초기조건이다. 후속 시드를 바꾼 이 실행에서는 두 가림 조건 모두 실패했다.
[원본 MP4](media/clips/04_DO_F02_BASE_FULL.mp4)

</details>

<details>
<summary><b>05 · DO · 후속 시드에 따라 뒤바뀐 결과</b></summary>

R09 · F02와 F03 · +512k · DO_95E27

https://github.com/user-attachments/assets/70aff6ce-4b5b-4044-b187-8c6758b896d8

왼쪽은 SHUFFLE, 오른쪽은 POST다. 위쪽 F02에서는 POST만, 아래쪽 F03에서는 SHUFFLE만 성공했다.
[원본 MP4](media/clips/05_DO_F02_F03_reversal.mp4)

</details>

<details>
<summary><b>06 · BP · SHUFFLE에서만 기존 성공 상실</b></summary>

R06 · F02 · +1,024k · BP_95E07

https://github.com/user-attachments/assets/912715f5-a593-41c2-b8ed-111bf2682073

추가 학습 전에는 성공했다. 마지막 평가에서는 SHUFFLE만 실패했다.
[원본 MP4](media/clips/06_BP_SHUFFLE_loss.mp4)

</details>

<details>
<summary><b>07 · BP · POST에서만 기존 성공 상실</b></summary>

R07 · F02 · +1,024k · BP_95E07

https://github.com/user-attachments/assets/5abb7aa2-8a14-4902-8fb9-7d4420e59e73

06번과 같은 물리 초기조건에서 출발 모델이 다르다. 마지막 평가에서는 POST만 실패했다.
[원본 MP4](media/clips/07_BP_POST_loss.mp4)

</details>

## 먼저 보는 결과

**서랍 열기에서는 후속 시드에 따라 차이의 방향이 바뀌었다.** 같은 네 출발 모델에 새 시드 두 개를 적용한 98A에서 POST의 DO 학습 곡선 면적은 SHUFFLE보다 평균 5.80%p 작았다. 마지막 평가 한 시점의 성공 수는 POST가 더 많았다. BP에서는 시작할 때 성공한 사례를 POST가 더 많이 지켰지만, 그 차이도 모델과 시드에 따라 달랐다.

| 실험과 후속 시드 | DO AUC 차이, POST−SHUFFLE | DO 최종 성공, POST / SHUFFLE | BP 기존 성공 중 최종 상실, POST / SHUFFLE |
|---|---:|---:|---:|
| 96 · F01, DO 사후 분석 | +12.43%p | 48 / 42 (각 128) | 15 / 15 (각 127) |
| 98A · F02 | +3.15%p | 45 / 11 (각 128) | 3 / 43 (각 127) |
| 98A · F03 | −14.75%p | 36 / 53 (각 128) | 9 / 15 (각 127) |
| **98A 공식 집계 · F02와 F03** | **−5.80%p** | **81 / 64 (각 256)** | **12 / 58 (각 254)** |

AUC는 +0부터 +1,024k까지 일곱 평가점의 성공률을 실제 간격에 맞춰 적분한 평균이다. 96의 주 지표는 BP 상실이었다. 98A의 주 지표는 DO AUC다. F01은 98A 평균에 들어가지 않는다. BP의 254건은 같은 초기 성공 127건을 두 미래에 연결한 수다. 과제별 고유 물리 사례는 32개이고, 출발 모델은 R06–R09 네 개다. [원 논리와 측정 범위](04_repeatability/) · [모델별 대응표](verification/paired.csv) · [98B 시점 기록](04_repeatability/snapshot.json)

## 실제로 가린 입력

아래는 32프레임 중 첫 30mm 진입이 16번인 예다. 한 칸은 제어 프레임 하나다. `█`은 가린 현재 물리 관측이다.

```text
창 안 번호     0       8       16      24    31
실제 진입      ················▲···············
FULL          ································
POST          ················████████········
SHUFFLE 예    ········████████················
```

- **BASE**는 기본 SAC, **FULL**은 같은 SAC에 32프레임 창이 끝난 뒤 1초간의 서랍 순개방량을 예측하는 보조학습을 추가한 조건이다.
- **POST**는 손과 손잡이가 처음 30mm 안에 들어온 프레임부터 8프레임을 가린다. **SHUFFLE**은 같은 자료 제공 모델의 창들 사이에서 가림 시작 위치를 섞어 배정한다. 784창 중 264창은 POST와 가림 위치가 같다. 행동 순서는 유지한다.
- 실제 행동 선택, 일반 SAC 업데이트, 평가에는 온전한 관측을 사용한다. 보조 입력에서도 행동, 목표, 과제 표시, 실제 접근 시점 표시는 남긴다. 가린 물리 관측이 다음 프레임에 이력으로 복제되면 그 복제본도 가린다. 초기 파일럿에는 접근 직전 8프레임을 가리는 PRE가 있었다. [실제 구현](original/98_post_do_auc_replication_v1/results/20261210T045948Z_repeat_44781165/src/mask.py) · [모든 조건](00_research_overview/)

## 질문별로 찾아보기

| 순서 | 질문 | 근거 |
|---|---|---|
| [00 · 연구 개요](00_research_overview/) | 무엇을 고정하고 무엇을 바꿨나? | 용어, 측정식, 연구 계보 |
| [01 · 행동 관찰](01_behavioral_observation/) | 30mm 진입과 실제 접촉은 얼마나 겹치나? | 89–92, 81의 저장 기록 재검산 |
| [02 · 파일럿](02_masking_pilot/) | 같은 분기를 길게 학습하면 차이가 유지되나? | 93–94, PRE와 POST |
| [03 · 사건에 맞춘 가림](03_event_alignment/) | 가림 위치를 맞추면 BP를 덜 잃나? | 95–97, F01 |
| [04 · 반복성](04_repeatability/) | 같은 모델에서 시드를 바꿔도 결과가 이어지나? | 98A와 새 출발 모델 98B 분리 |
| [05 · 행동 분석](05_behavioral_analysis/) | 접근·접촉 뒤 어느 지표에서 차이가 보이나? | 99–101, 같은 기록의 재분석 |

## 다른 PC에서 확인하기

이 커밋을 체크아웃한 저장소 루트에서 Python 3.12로 실행한다. 아래 세 명령은 표준 라이브러리만 사용한다.

```sh
python -B verification/integrity.py
python -B verification/check.py --compare-101 original/101_masking_research_status_v1/results/20261217T060543Z_c1891e3c/branch_task.csv
python -B verification/recheck_101.py
```

첫 명령은 파일 해시와 상대 링크를 확인한다. 둘째 명령은 평가 에피소드 15,616개의 500스텝 성공 기록을 풀어 공식 성공 여부를 다시 집계한다. 셋째 명령은 101번 분석 코드로 네 표를 재생성해 원래 해시와 비교한다. [검산 방법](verification/) · [코드·실행 환경·누락 자료](provenance/) · [저장 자세로 영상 만들기](media/)

98B는 원장을 읽은 시각의 진행 기록만 포함한다. 99–101은 후속 분석이며 독립된 추가 실험으로 세지 않는다. 이 자료로 가림 위치의 일반적인 우위, 인과 기전이나 재사용 가능한 공통 동작을 확정할 수 없다.
