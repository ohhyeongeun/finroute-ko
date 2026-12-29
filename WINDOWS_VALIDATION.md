# Windows CPU 검증 추가 기록

- Python 3.12.10에서 scikit-learn 1.8.0, NumPy 2.3.5, SciPy 1.18.1 설치 및 실행 완료. PyTorch 2.16.0+cpu, Transformers 4.57.3 설치 및 import 확인. torch.cuda.is_available() == False.
- 기존 36건 저장 예측 일치, 추가 단위 테스트 5/5 및 파일럿 비교는 FOLLOWUP.md 참조.
- 100,000 합성 문장 재생성 및 scenarios.audit() 실행. 40개 원문 × 각 2,500건, 정규화 중복 검사 통과. 감사 및 개수 집계를 합쳐 4.79초 측정(한 번, Windows CPU). 의미상 중복을 검출하거나 새로운 상황 10만 건임을 의미하지 않는다.
- 재현: `python -c "from scenarios import audit,generate; from collections import Counter; audit(); c=Counter(x['source'] for x in generate()); print(sum(c.values()),len(c),min(c.values()),max(c.values()))"`.
- 다음 작업: 동일 PC에서 실제 Qwen LoRA 재추론 및 저장 확률/판정 비교. GPU QLoRA 및 vLLM 실측은 이 PC에서 검증할 수 없다. 기존 fix/windows-tests-and-ci와 fix/stack-holdout-guard 브랜치에는 이미 Windows 스냅샷 허용 오차 수정이 있으므로 겹치는 패치를 만들지 않는다. 사용자의 병합/릴리스 금지 지시 유지.

## Windows Qwen LoRA 재실행 결과

동일 Qwen 모델 리비전, 입력 지문 및 어댑터 SHA-256 일치. 실제 모델 다운로드 및 단건 추론을 완료했다. 원자료는 [windows-replay-v02.json](windows-replay-v02.json), 재검증 및 비교 결과는 [windows-followup-results.json](windows-followup-results.json)에 보존했다.

| 분할 | 건수 | 이전 최고점 라벨 일치 | 확률 최대 절대 차이 | Windows LoRA p95 ms |
|---|---:|---:|---:|---:|
| 기존 | 36 | 36 | 2.26498e-5 | 3890.98 |
| 검증 | 20 | 20 | 1.36495e-5 | 2717.90 |
| v0.2 시험 | 50 | 50 | 2.29776e-5 | 2747.99 |
| 대조 시험 | 72 | 72 | 2.35438e-5 | 3160.75 |

같은 Windows PC, CPU 2스레드에서 TF-IDF p95는 두 시험 각각 4.50ms, 4.59ms(재실행 값). 별도 시작한 단건 반복의 측정이며 캐시/부하 등의 차이를 보장하지 않는다. 검증 목표 50%에서 모든 6개 모델/규칙 조합의 50·72건 판정 건수는 FOLLOWUP.md와 동일했다. 새 원자료는 기존 Linux 파일을 덮어쓰지 않는다. GPU와 vLLM은 미검증.

전체 단위 테스트 22건 실행, 20건 통과 및 2건 실패. test_challenge_snapshot과 test_recorded가 이항 신뢰구간 부동소수점의 마지막 자리 차이(예: 0.2658613472773966 vs 0.2658613472773967)로 실패했다. 기존 fix/windows-tests-and-ci의 허용 오차 패치 확인. 아직 본 재실행에서 해당 패치 적용 후 전체 통과를 확인하지 않았다. 새 5건 모두 통과.

재분석 명령 (다운로드 불필요): `python followup_eval.py --replay windows-replay-v02.json --output windows-followup-results-new.json`. 추론을 다시 수행하려면 역사적 replay-v02.json을 보존한 별도 작업 디렉터리에서 `python replay_scores.py`를 실행한다. windows-followup-results.json은 최초 Windows 실측 버전의 결과이며 fixture 해시는 그 당시 파일 바이트 기준이다.

### 후속 스냅샷 검사

fix/windows-tests-and-ci@d374645c6d8ae694ac0eaa144d08e2e2c34eaebe의 snapshot.py/test_issue1.py/test_v2.py를 별도 경로에서 사용해 동일 역사적 원자료 및 followup 테스트를 재실행했다. 22/22 통과(9.644초). 코드 병합 없이 확인했으며, 부동소수점 허용 오차 외 라벨과 건수는 정확 일치를 검사한다.
