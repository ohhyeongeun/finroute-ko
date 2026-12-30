# GPU 검증 · vLLM, 재학습, QLoRA

2026-12-30, GTX 1060 6GB(드라이버 582.78, WSL2 Ubuntu) 한 대에서 실행했다. 당시 기본 정책은 [RECHECK.md](RECHECK.md)의 보강 정책이었다. 2026-12-31에 [새 가중치와 정책](NORMAL-REVIEW2.md)으로 vLLM만 [다시 실행](#새-가중치)했다.

## vLLM

[verify_vllm.py](verify_vllm.py)가 실제 `VllmRouter`로 새 문장 380건을 처리해 저장된 CPU 기록과 비교한다. [결과](vllm-result.json):

| 항목 | 값 |
|---|---:|
| 기록과 같은 판정 | 380 / 380 |
| 모델 점수로 판정한 문의 | 287 (나머지 93건은 위험 분류기가 먼저 검토로 보냄) |
| CPU 기록과의 확률 차이 최댓값 | 0.016 |
| 요청당 처리 시간 p50 / p95 | 88 / 115ms |
| 같은 PC의 CPU 라우터 p50 / p95 (40건) | 367 / 402ms |

`ENGINE=vllm`으로 띄운 HTTP API도 60건 모두 기록과 일치했다. 특수 토큰은 검토로, 빈 입력은 422로 처리했다.

**GTX 1060에서는 vLLM을 그대로 쓸 수 없다.** vLLM 0.9.2에 포함된 자체 커널은 이 세대(compute capability 6.1)를 지원하지 않는다. `verify_vllm.py`는 이런 GPU에서만 다음처럼 바꿔 실행한다.

- vLLM 연산을 vLLM에 들어 있는 torch 구현(`forward_native`)으로 돌린다.
- KV 캐시 기록을 같은 배치의 torch 코드로 바꾼다. 토큰을 하나만 생성하므로 기록한 캐시를 다시 읽지 않는다.
- `enforce_eager`로 쓰지 않는 디코딩 그래프 생성을 끈다.

따라서 이 결과는 모델 병합, 프롬프트, 6개 후보 점수, 정책 판정, API가 맞물려 동작함을 보여 준다. vLLM 원래 커널, V1 엔진, 더 새로운 vLLM 버전과 동시 요청 처리량은 확인하지 않았다. `engine.py`를 직접 실행하면 이 GPU에서는 실패한다.

### 새 가중치

현재 기본값인 `fp_normal.pt`와 `policy.normal()`로 같은 GPU에서 1,500건(confirm4·5·6)을 처리해 CPU 기록과 비교했다. [결과](vllm-normal-result.json):

| 항목 | 값 |
|---|---:|
| 기록과 같은 판정 | 1,498 / 1,500 |
| 모델 점수로 판정한 문의 | 586 (나머지 914건은 위험 분류기가 먼저 검토로 보냄) |
| CPU 기록과의 확률 차이 최댓값 | 0.011 |
| `ENGINE=vllm` HTTP API | 90 / 90 일치 |

다른 2건은 CPU에서 자동 분류됐지만 GPU에서는 검토로 갔다. 두 문장의 CPU 점수는 임계값 0.36보다 각각 0.00004, 0.0001 높았을 뿐이어서 두 환경의 작은 점수 차이로 판정이 바뀌었다. 하나는 CPU가 맞힌 로그인 문의이고, 다른 하나는 CPU가 송금으로 잘못 분류한 로그인 문의다. 임계값에 이만큼 가까운 문의는 실행 환경에 따라 판정이 달라질 수 있으며, 자동 분류 쪽으로 바뀔 수도 있다.

위에 적은 GTX 1060의 제약은 이 실행에도 똑같이 적용됐다. 처리 시간은 대부분의 문의가 모델까지 가지 않아 380건 표와 비교할 수 없다.

## 재학습 주기

`engine.py` → `features_v3.py` → `general.py` → `cycle.py --batch feedback.json`을 저장소 고정 버전으로 처음부터 실행했다. 이 과정은 CPU를 쓴다.

| 검증 | 기존 | 후보 |
|---|---:|---:|
| 정답 (20건) | 17 | 15 |
| 정상 정답 | 8 | 8 |
| 위험 누락 | 0 | 1 |
| 일반 문항 정답 (18문항) | 3 | 4 |

후보는 기준을 통과하지 못했고 승격되지 않았다. 새 후보가 실제로 승격된 사례는 여전히 없다.

## GPU QLoRA

`gpu_train.py`가 64초에 끝났고 최대 GPU 메모리는 1.0GB였다. 정답은 검증 13/20, 시험 28/50, 대조쌍 14/30이다. 실행 가능 여부만 확인했으며 이 어댑터는 라우터에 쓰지 않는다.

## 재현

~~~bash
python engine.py                    # 저장소 고정 버전 환경
pip install vllm==0.9.2 scikit-learn==1.8.0 peft bitsandbytes "transformers<4.54"  # 별도 GPU 환경, Python 3.12
python verify_vllm.py
# 380건 기록: python engine.py --adapter fp_sft90.pt 다음에 python verify_vllm.py --policy denial
~~~
