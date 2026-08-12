# RAG 과제 Report

## 1. 개요

Wikipedia 3,200개 passage corpus를 대상으로 BM25(키워드), Vector(임베딩), Hybrid(RRF) 세 가지 검색 방식을 구현하고, Solar LLM 기반 RAG 파이프라인을 완성했다. 이 문서는 (1) 임베딩 벡터 검색 방법(코사인 유사도 / 내적 / L2 Norm)을 바꿔가며 결과가 어떻게 달라지는지, (2) 키워드 검색과 벡터 검색의 장단점을 정리한다.

## 2. 구현 요약

| 컴포넌트 | 구현 내용 |
|---|---|
| 임베딩 | `solar-embedding-1-large-passage/query`, 4096차원, API 키 여러 개로 병렬 처리 |
| BM25 | Elasticsearch `wiki-bm25` 인덱스, `match` 쿼리 |
| Vector | Pinecone 인덱스, 쿼리 임베딩으로 유사도 검색 |
| Hybrid | Elasticsearch `wiki-hybrid` 인덱스, BM25 + kNN을 RRF(rank_constant=60)로 결합 |
| LLM | Solar (`solar-mini`), context 유무에 따라 RAG/No-RAG 프롬프트 분기 |

## 3. 실험 1: 벡터 검색 유사도 방법 비교

### 3.1 실험 방법

Pinecone은 인덱스 생성 시점에 `metric`을 고정하며(`cosine` / `dotproduct` / `euclidean` 중 택1), 기존 인덱스의 metric은 변경할 수 없다. 따라서 metric별로 별도의 인덱스를 만들어 동일한 임베딩을 upsert한 뒤 같은 질의로 비교해야 한다.

**진행 순서:**
1. Pinecone에서 인덱스를 3개 생성 (`ragsession-cosine`, `ragsession-dotproduct`, `ragsession-euclidean`), metric만 다르게 설정
2. `.env`의 `PINECONE_INDEX` 값을 바꿔가며 `ingest/pinecone/ingest.py`의 `ingest()`를 3번 실행 (동일 임베딩 upsert)
3. 동일한 질의 셋으로 `retrievers/pinecone/retriever.py`의 `search()`를 각 인덱스에 대해 실행하고 top-k 결과·점수를 기록

> 참고: L2(Euclidean) 거리는 값이 작을수록 유사, cosine/dotproduct는 값이 클수록 유사 — 점수 스케일이 다르므로 절대값이 아니라 **순위(ranking)**를 기준으로 비교한다.

### 3.2 테스트 질의

- `Who suggested Lincoln grow a beard?` (README 기준 정답: 11세 소녀 Grace Bedell)
- [TODO: 질의 2 추가]
- [TODO: 질의 3 추가]

### 3.3 결과

| 질의 | Metric | Top-1 결과 (id / 요약) | Score | 정답 포함 순위 |
|---|---|---|---|---|
| Who suggested Lincoln grow a beard? | cosine | [TODO: 실행 후 채우기] | | |
| Who suggested Lincoln grow a beard? | dotproduct | [TODO] | | |
| Who suggested Lincoln grow a beard? | euclidean | [TODO] | | |

### 3.4 관찰 및 분석

[TODO: 세 metric 간 순위/점수가 얼마나 달라졌는지, 정규화된 임베딩(unit vector)이라면 cosine과 dotproduct 결과가 이론상 동일한 순위를 내는지 등을 실행 후 작성]

- 이론적 배경: Solar 임베딩이 L2-정규화되어 있다면, `cosine similarity == dot product`이므로 두 metric의 **순위는 동일**하게 나와야 한다. Euclidean distance 역시 정규화된 벡터에서는 `‖a-b‖² = 2 - 2·cos(a,b)`로 cosine과 단조 관계이므로 순위는 이론상 같다. 실제로 순위가 달라진다면 임베딩이 정규화되지 않았거나, 근사 인덱싱(ANN)의 오차 때문일 가능성이 크다 — 실행 결과로 확인 필요.

## 4. 실험 2: 키워드 검색 vs 벡터 검색

### 4.1 장단점 비교

| | 키워드 검색 (BM25) | 벡터 검색 (Vector) |
|---|---|---|
| **강점** | 고유명사·숫자·코드 등 정확한 용어 매칭에 강함 / 계산 비용이 낮고 빠름 (임베딩 불필요) / 왜 매칭됐는지 해석이 쉬움 (용어 일치) / 인프라가 가벼움 | 동의어·패러프레이즈 등 의미적 유사성을 포착 / 질의와 문서의 표현이 달라도(어휘 불일치) 검색 가능 / 자연어 질문 형태의 질의에 강함 |
| **약점** | 어휘 불일치(vocabulary mismatch)에 취약 — 같은 의미라도 단어가 다르면 못 찾음 / 문맥·의미 이해 불가 / 오타·동의어 처리에 별도 전처리 필요 | 정확한 숫자·고유명사·짧은 키워드 매칭에 약함 (임베딩이 세부 정보를 뭉갬) / 임베딩 계산·벡터DB 비용 발생 / 결과 해석이 어려움 (블랙박스) / 임베딩 모델의 편향에 영향받음 |
| **적합한 상황** | 정확한 용어/코드/ID 검색, 저비용 대규모 검색 | 자연어 질의, 의미 기반 탐색, 다국어 검색 |

### 4.2 Hybrid(RRF)가 필요한 이유

두 방식은 서로 다른 실패 모드를 가지므로, RRF로 순위를 결합하면 한쪽이 놓친 결과를 다른 쪽이 보완한다. 예를 들어 질의에 고유명사가 포함되면 BM25가 강하고, 질의가 패러프레이즈된 자연어 문장이면 Vector가 강하다 — Hybrid는 두 경우 모두에서 안정적인 순위를 낸다.

[TODO: 실제 Search Playground에서 동일 질의에 대해 BM25/Vector/Hybrid 결과를 캡처해서 구체적 사례로 보강]

## 5. RAG 답변 품질 비교 (No RAG vs RAG)

질의: `Who suggested Lincoln grow a beard?`

| 방식 | 답변 | 비고 |
|---|---|---|
| No RAG | [TODO: 실행 후 채우기] | 컨텍스트 없이 모델 사전지식만으로 답변 |
| BM25 RAG | [TODO] | |
| Vector RAG | [TODO] | |
| Hybrid RAG | [TODO] | |

기대 결과: No RAG는 정답("11-year-old Grace Bedell")을 모르거나 부정확하게 답할 가능성이 높고, RAG 세 방식은 검색된 컨텍스트를 근거로 정확히 답해야 한다.

## 6. 결론

[TODO: 실행 결과를 반영하여 1~2문단으로 요약 — 어떤 검색 방식이 이 데이터셋/질의 유형에 가장 적합했는지, metric 변경이 실제로 결과에 영향을 줬는지]

## 7. 실행 스크린샷

[TODO: Streamlit Data Management / Search Playground / RAG Test 탭 캡처 첨부]
