# Windows CPU 검증 추가 기록

- Python 3.12.10에서 scikit-learn 1.8.0, NumPy 2.3.5, SciPy 1.18.1 설치 및 실행 완료. PyTorch 2.16.0+cpu, Transformers 4.57.3 설치 및 import 확인. torch.cuda.is_available() == False.
- 기존 36건 저장 예측 일치, 추가 단위 테스트 5/5 및 파일럿 비교는 FOLLOWUP.md 참조.
- 100,000 합성 문장 재생성 및 scenarios.audit() 실행. 40개 원문 × 각 2,500건, 정규화 중복 검사 통과. 감사 및 개수 집계를 합쳐 4.79초 측정(한 번, Windows CPU). 의미상 중복을 검출하거나 새로운 상황 10만 건임을 의미하지 않는다.
- 재현: `python -c "from scenarios import audit,generate; from collections import Counter; audit(); c=Counter(x['source'] for x in generate()); print(sum(c.values()),len(c),min(c.values()),max(c.values()))"`.
- 다음 작업: 동일 PC에서 실제 Qwen LoRA 재추론 및 저장 확률/판정 비교. GPU QLoRA 및 vLLM 실측은 이 PC에서 검증할 수 없다. 기존 fix/windows-tests-and-ci와 fix/stack-holdout-guard 브랜치에는 이미 Windows 스냅샷 허용 오차 수정이 있으므로 겹치는 패치를 만들지 않는다. 사용자의 병합/릴리스 금지 지시 유지.
