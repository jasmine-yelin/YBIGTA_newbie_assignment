
## 1. 정답률 비교


| Prompting 기법 | 0-shot | 3-shot | 5-shot |
|---|---|---|---|
| Direct Prompting | [30]% | [52]% | [54]% |
| CoT Prompting | [0]% | [58]% | [50]% |
| My Prompting (CoT + Self-Verification) | [60]% | [74]% | [66]% |

결과 파일:
- `direct_prompting_0.txt`, `direct_prompting_3.txt`, `direct_prompting_5.txt`
- `CoT_prompting_0.txt`, `CoT_prompting_3.txt`, `CoT_prompting_5.txt`
- `My_prompting_0.txt`, `My_prompting_3.txt`, `My_prompting_5.txt`


---

## 2. CoT Prompting이 Direct Prompting보다 좋을 수 있는 이유

# [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models] (Wei et al., 2022) 논문을 주되게 참고함. 

Direct Prompting은 모델에게 최종 답만 바로 출력하도록 요구하는 반면, Chain-of-Thought(CoT) Prompting은 정답에 도달하기까지의 중간 추론 과정을 few-shot 예시 안에 함께 제공한다 (Wei et al., 2022). 이 차이가 두 프롬프팅 기법간 성능 격차로 이어지는 이유는 세가지로 정리할 수 있다:

1. **문제를 단계로 나누어 풀이**: 수학 문제는 여러 단계를 거쳐 풀리며, 이러한 인간의 사고방식을 Chain of Thought 프롬프팅이 Direct Prompting보다 더욱 잘 모방한다. Direct Prompting은 문제와 답을 한번에 매핑하지만, CoT는 문제를 여러 단계로 나누어 풀이하도록 유도한다. 
2. **의미 이해 정확도 향상**: 논문의 오류 분석에 따르면, Direct Prompting은 문제의 조건을 방정식으로 바로 압축해야 하므로 의미를 잘못 해석하는 오류(semantic understanding error)가 잦다. 반면, CoT는 자연어로 각 조건을 명시적으로 서술하여 이런 실수를 효과적으로 줄인다.
3. **해석 가능성**: CoT는 모델이 어떤 경로로 답에 도달했는지 보여주므로, 오답이 나왔을 때 어느 단계에서 잘못됐는지 확인이 쉬우나, Direct Prompting은 사고 과정이 감추어져 있기에, 어디서 오류가 발생했는지 이해하고 디버깅하기가 쉽지 않다. 

다만 논문은 CoT의 효과가 대형 모델(대략 100B 파라미터 이상)에서 두드러지는 "emergent" 능력이라고 보고했고, 소형 모델은 오히려 CoT가 성능을 해치기도 한다고 밝혔다. 이 시사점은 본 실험(과제) 결과를 뒷받침한다. 소형 모델에서 prompting을 수행했기에, 0 shot CoT 에서는 0% 정확도를 보여주었으며, 3 shot -> 5 shot 으로 더 많은 example을 제공했음에도 정확도가 오히려 떨어짐을 보였다. 

---

## 3. My Prompting 기법 설명 및 CoT 대비 개선 근거

**기법 이름**: CoT + Self-Verification (검산형 Chain-of-Thought)

**구성 요소**
- 기존 `construct_CoT_prompt`는 `math_train`의 원본 `solution` 필드(HuggingFace MATH 데이터셋의 LaTeX 원문)를 그대로 few-shot 예시로 사용했다. 이 텍스트는 길이가 들쭉날쭉하고 서술 스타일이 통일되어 있지 않아, 모델이 참고하기에 노이즈가 있을 수 있다.
- #2 속 참고한 논문에 따르면, LaMDA가 GSM8K에서 틀린 답 50개를 사람이 직접 하나씩 분석했을때, 오답의 약 46%가 논리는 맞는데 사소한 계산 실수때문에 오답이 발생했으며, 나머지 54%는 근본적으로 LLM이 문제를 잘못 이해한 경우였다. LLM 작동 로직을 변경시킬 수 없으므로, 가장 빠르게 정확도를 올리는 방법은 계산실수를 검산을 통햊 줄이는 것이다. 
- My Prompting은 5개의 수학 문제 풀이 예시를 단계별로 쪼개어 제공 (CoT prompting)뿐만 아니라, 마지막에 검산 단계 (verification) 단계까지 추가하여, 인간 수학자가 하듯이 자기 검증을 한 번 더 하도록 요구하였다. 
- 검산 단계까지 추가한 풀이 예시를 직접 추가하여, 정확도가 개선될 것을 기대할 수 있다. 
- 더불어, 모델에게 역할을 지시하는 지시문(description)에서도 "최종 답을 내기 전에 반드시 각 계산을 다시 검산"할 것을 명시적으로 요구한다.

**CoT보다 나을 것으로 기대하는 근거**
1. **계산 실수(calculator error) 감소**: 논문 Appendix D.2 분석에 따르면, LaMDA의 CoT 오답 중 8%는 추론 과정 자체는 맞지만 단순 계산 실수 때문에 틀렸고, 22%는 한 단계가 누락된 경우였다. 즉 오답의 상당 부분이 "논리는 맞는데 계산/누락 실수"였다는 뜻이다. My Prompting은 예시 안에 명시적 검산 단계를 넣어, 모델이 스스로 같은 실수를 찾아 고치도록 유도한다.
2. **Prompt Engineering의 영향력**: 논문 Appendix A.2는 같은 CoT라도 예시를 작성한 사람(annotator)에 따라 정답률이 크게 달라진다는 것을 보였다(예: Coin Flip 과제에서 annotator A는 99.6%, annotator C는 71.4%). 이는 예시의 품질과 일관성이 CoT 성능에 직접적인 영향을 준다는 뜻이며, My Prompting은 이 부분을 통제해 원본 데이터셋의 지저분한 solution 텍스트보다 더 깨끗하고 일관된 형식을 제공한다.
3. **명시적 단계 번호 매기기**: "Step 1, Step 2, ..." 형식으로 강제함으로써 논문에서 지적한 "one step missing" 오류(중간 단계 하나를 건너뛰는 실수)를 줄이는 효과를 기대할 수 있다.

---

## 4. 종합 결론

CoT prompting은 0-shot에서 0% 정확도를 보였다. Direct Prompting에 비해 매우 낮은 수치이며 같은 CoT prompting 3-shot과 5-shot에 비해서도 현저히 낮은 정확도이기에, 0-shot의 결과를 이상치로 이해하였다. 

CoT 3-shot에서 5-shot로 갈수록 오히려 정확도가 감소하였다. 이는 few-shot 예시가 모델의 추론 방식을 특정 패턴으로 제한하거나, 제공된 예시가 테스트 문제와 충분히 유사하지 않아 일반화 성능을 저하시켰기 때문으로 해석할 수 있다. 

반면, Self-Verification을 추가한 프롬프트는 모델이 자신의 추론을 한 번 더 검토하도록 유도하여 가장 높은 정확도를 달성하였다.

세 가지 Prompting 기법간 우열을 따지면, My prompting(CoT+자기검증 절차 추가) > Direct prompting > CoT prompting이라고 볼 수 있다. Self-verification 절차 없는 일반적인 CoT는 어떠한 problem-solution이 training set에서 뽑히느냐에 따라 정확도가 많이 달라져, 세션마다 정확도 편차가 어느정도 있음으로 이해할 수 있다. Direct Prompting은 더 낮은 정확도를 보이지만, 0-3-5 shot간 편차가 심하지 않으며, 더 많이 학습할 수록 정직하게 성능이 선형적으로 개선된다. 마지막으로, CoT에 검산 코드를 추가하여, 계산 실수를 줄인 my prompting의 경우, 훨씬 높은 정확도와 일관성을 보여주었다. 