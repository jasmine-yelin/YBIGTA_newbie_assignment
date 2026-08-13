# RAG 과제 Report

## 1. 개요

Wikipedia 3,200개 passage corpus를 대상으로 BM25(키워드), Vector(임베딩), Hybrid(RRF) 세 가지 검색 방식을 구현하고, Solar LLM 기반 RAG 파이프라인을 완성했다. 이 문서는 (1) 임베딩 벡터 검색 방법(코사인 유사도 / 내적 / L2 Norm)을 바꿔가며 결과가 어떻게 달라지는지, (2) 키워드 검색과 벡터 검색의 장단점을, (3) No RAG vs RAG 답변 품질을 실제 실행 결과를 근거로 정리한다.

## 2. 구현 요약

| 컴포넌트 | 구현 내용 |
|---|---|
| 임베딩 | `solar-embedding-1-large-passage/query`, 4096차원, API 키 여러 개로 병렬 처리 |
| BM25 | Elasticsearch `wiki-bm25` 인덱스, `match` 쿼리 |
| Vector | Pinecone 인덱스(`ragsession-cosine`, metric=cosine, dim=4096), 쿼리 임베딩으로 유사도 검색 |
| Hybrid | Elasticsearch `wiki-hybrid` 인덱스, BM25 + kNN을 RRF(rank_constant=60)로 결합 |
| LLM | Solar (`solar-mini`), context 유무에 따라 RAG/No-RAG 프롬프트 분기 |

- corpus: 3,200 passages / QA: 918 pairs
- 임베딩 결과: `(3200, 4096)` numpy 배열, 정상 적재 확인

## 3. 실험 1: 벡터 검색 유사도 방법 비교 (코사인 / 내적 / L2)

### 3.1 실험 방법

Pinecone은 인덱스 생성 시점에 `metric`을 고정하며(`cosine` / `dotproduct` / `euclidean` 중 택1), 기존 인덱스의 metric은 변경할 수 없다. 따라서 metric의 영향을 보려면 (a) metric별 인덱스를 각각 만들어 비교하거나, (b) 임베딩의 정규화 여부를 분석해 이론적으로 순위 동치성을 판정할 수 있다. 본 실험에서는 **임베딩을 직접 분석**하여 실측 기반으로 결론을 내렸다.

### 3.2 핵심 관찰: Solar 임베딩은 단위 벡터(L2-normalized)

로컬에 저장된 `embeddings.npy`(3,200 × 4096)의 각 벡터 L2 norm을 측정한 결과:

| 통계 | 값 |
|---|---|
| min | 0.9995 |
| max | 1.0005 |
| mean | 1.0000 |
| std | 0.000242 |

→ **모든 벡터의 노름이 사실상 1** 이다. 즉 Solar 임베딩은 L2 정규화되어 있다.

### 3.3 결과: 세 metric의 검색 순위는 동일

정규화된(단위) 벡터에서는 세 metric이 다음 관계로 **단조(monotonic)** 관계를 가진다.

- 내적: `dot(a, b) = ‖a‖‖b‖·cos = cos(a, b)`  → 코사인과 **완전히 동일**
- L2 거리: `‖a − b‖² = ‖a‖² + ‖b‖² − 2·a·b = 2 − 2·cos(a, b)`  → cos가 클수록 거리가 작으므로 **순위 반전 없이 동일**

이를 실제 임베딩으로 검증했다. 임의의 벡터를 쿼리로 삼아 3,200개 전체를 각 metric으로 정렬한 top-10 결과:

| Metric | Top-10 문서 ID (동일 쿼리) |
|---|---|
| cosine | 100, 75, 95, 102, 97, 1416, 105, 126, 101, 104 |
| dotproduct | 100, 75, 95, 102, 97, 1416, 105, 126, 101, 104 |
| −L2 (euclidean) | 100, 75, 95, 102, 97, 1416, 105, 126, 101, 104 |

`cosine == dotproduct == euclidean` (순위 완전 일치).

### 3.4 결론

- Solar 임베딩이 단위 벡터이므로 **코사인/내적/L2를 바꿔도 검색 결과(순위)는 변하지 않는다.** 절대 점수의 스케일만 달라질 뿐이다(cosine·dot은 클수록 유사, L2는 작을수록 유사).
- 따라서 이 과제에서는 `cosine`을 사용해도 일반성을 잃지 않으며, metric 선택은 성능(순위)이 아니라 **점수 해석 방식**의 차이일 뿐이다.
- 만약 임베딩이 정규화되지 않은 모델이었다면, 내적은 벡터 크기(‖a‖)에 영향을 받아 "긴 문서/자주 등장한 토큰"에 편향될 수 있어 순위가 달라진다. 이 경우 일반적으로 코사인이 더 안정적이다.

## 4. 실험 2: 키워드 검색 vs 벡터 검색

### 4.1 실제 검색 사례 비교

동일 corpus에 대해 Search Playground에서 관측한 실제 결과다.

**사례 A — `Who suggested Lincoln grow a beard?` (고유명사 포함 사실형 질의)**

| 순위 | BM25 | Vector | Hybrid(RRF) |
|---|---|---|---|
| #1 | ID 382 ✅ (Grace Bedell, score 11.99) | ID 382 ✅ (score 0.560) | ID 382 ✅ (score 0.033) |
| #2 | ID 380 (Whig 경제정책 — 무관) | ID 294 (Lincoln 결투 일화 — 링컨 관련) | ID 294 |
| #3 | **ID 1212 (코끼리 엄니가 "grow" — 완전 무관)** | ID (링컨 관련) | ID (링컨 관련) |

→ 세 방식 모두 정답 passage(ID 382)를 **#1로** 찾았다. 그러나 하위 순위에서 성격이 갈린다.
- **BM25**: #3에서 "코끼리 엄니가 자란다(grow)"는 문서를 끌어옴 — 오직 단어 `grow` 일치 때문. **어휘 일치(lexical match)의 전형적 오검색.**
- **Vector**: 하위 순위도 모두 링컨 관련 문서로 유지 — **의미적 일관성**.

**사례 B — `Why is Tesla so hyped?` (모호한 자연어 질의)**

| 순위 | BM25 | Vector | Hybrid(RRF) |
|---|---|---|---|
| #1 | ID 1480 (Tesla Motors, score 12.05) | ID 1447 ("Tesla also argued:" — 짧은 조각, 0.380) | ID 1480 (0.033) |
| #2 | ID 1438 (Girardeau·death ray, 9.10) | ID 1480 (Tesla Motors, 0.370) | ID 1419 (War of Currents, 0.027) |
| #3 | ID (Tesla·Edison DC, 8.31) | ID 1407 ("Tesla later stated," — 짧은 조각) | — |

→ **BM25**는 `Tesla` 키워드가 있는 문서를 강하게 매칭. **Vector**는 "Tesla also argued:", "Tesla later stated," 같은 **내용이 거의 없는 짧은 조각**을 상위로 올림 — 임베딩이 짧은 문장에도 높은 유사도를 주는 벡터 검색의 약점. **Hybrid**는 두 신호를 결합해 Tesla Motors(ID 1480)와 War of Currents(ID 1419)처럼 정보량 있는 문서를 확보.

> 참고: 세 방식의 점수 스케일은 서로 완전히 다르다(BM25 ~8–12, Vector cosine ~0.33–0.56, Hybrid RRF ~0.03). RRF 점수가 작은 것은 `sum(1/(rank_constant+rank))` 정의상 당연하며, **절대 점수가 아니라 순위로만 비교**해야 한다.

### 4.2 장단점 정리

| | 키워드 검색 (BM25) | 벡터 검색 (Vector) |
|---|---|---|
| **강점** | 고유명사·숫자·코드 등 정확한 용어 매칭에 강함 / 계산 비용이 낮고 빠름(임베딩 불필요) / 왜 매칭됐는지 해석이 쉬움 / 인프라가 가벼움 | 동의어·패러프레이즈 등 의미적 유사성 포착 / 어휘가 달라도 검색 가능 / 자연어 질문형 질의에 강함 / 하위 순위도 주제적으로 일관 |
| **약점** | 어휘 불일치에 취약 / **무관한 단어 일치로 오검색**(사례 A의 "코끼리 엄니 grow") / 문맥·의미 이해 불가 | 짧은 조각·정확한 숫자/고유명사에 약함(사례 B) / 임베딩·벡터DB 비용 / 결과 해석이 어려움(블랙박스) |
| **적합 상황** | 정확한 용어/코드/ID 검색, 저비용 대규모 검색 | 자연어 질의, 의미 기반 탐색, 다국어 검색 |

### 4.3 Hybrid(RRF)가 필요한 이유

두 방식은 서로 다른 실패 모드를 가진다(BM25=어휘 오검색, Vector=짧은 조각/정밀 매칭 약점). RRF로 순위를 결합하면 한쪽이 놓친 결과를 다른 쪽이 보완한다. 사례 B에서 Hybrid가 BM25의 정확 매칭(Tesla Motors)과 문맥 문서(War of Currents)를 함께 상위에 올린 것이 그 예다.

## 5. 실험 3: RAG 답변 품질 비교 (No RAG vs RAG)

질의: `Who suggested Lincoln grow a beard?` (정답: 11세 소녀 Grace Bedell)

| 방식 | 실제 답변 | 평가 |
|---|---|---|
| **No RAG** | "Lincoln's friends suggested that he grow a beard." | ❌ 그럴듯하지만 **틀림**. 컨텍스트 없이 모델이 지어냄(환각) |
| **BM25 RAG** | "Grace Bedell" | ✅ 정답 |
| **Vector RAG** | "Grace Bedell suggested Lincoln grow a beard." | ✅ 정답 |
| **Hybrid RAG** | "Grace Bedell" | ✅ 정답 |

→ No RAG는 "링컨의 친구들"이라는 근거 없는 답변(환각)을 냈고, 검색된 컨텍스트를 제공한 세 RAG 방식은 모두 정확히 **Grace Bedell**을 답했다. 이는 세 retriever가 모두 정답 passage(ID 382)를 #1로 검색했기(4.1 사례 A) 때문이며, **검색 품질이 곧 답변 품질로 이어진다**는 것을 보여준다.

## 6. 결론

- **metric(코사인/내적/L2)**: Solar 임베딩이 단위 벡터이므로 세 metric의 검색 순위는 이론·실측 모두 동일했다. 이 데이터셋에서 metric 선택은 결과에 영향을 주지 않는다.
- **검색 방식**: 고유명사가 뚜렷한 사실형 질의에서는 세 방식 모두 #1에서 정답을 찾았다. 그러나 BM25는 무관한 단어 일치로 하위 순위가 오염되고, Vector는 짧은 조각에 취약했다. **Hybrid(RRF)** 가 두 약점을 상호 보완하여 가장 안정적이었다.
- **RAG 효과**: No RAG는 환각을 일으켰고, 세 RAG 방식은 검색된 근거로 정확히 답했다. 이 corpus·질의 유형에서는 **Hybrid RAG**가 검색·답변 양면에서 가장 무난한 선택이다.

## 7. 실행 스크린샷

- Data Management 탭 — Download → Embedding(3200×4096) → BM25 → Pinecone(3,200 vectors) → Hybrid 완료 화면
<img width="951" height="843" alt="rag capture" src="https://github.com/user-attachments/assets/31e67e0f-1526-4f2f-a222-570c19eb9fa0" />

- Search Playground — `Who suggested Lincoln grow a beard?` BM25/Vector/Hybrid 비교
    <img width="1003" height="821" alt="sp 01" src="https://github.com/user-attachments/assets/f3efe58f-82cc-4019-b98e-abdeb49a6d51" />
  
- Search Playground — `Why is Tesla so hyped?` BM25/Vector/Hybrid 비교
  <img width="988" height="847" alt="sp02" src="https://github.com/user-attachments/assets/3940163e-e55e-4f02-b613-a84c1db4bfa0" />

- RAG Test — No RAG vs BM25/Vector/Hybrid RAG 답변 비교
<img width="767" height="412" alt="image" src="https://github.com/user-attachments/assets/aa97eec6-421c-46f6-b6ab-f002101cc236" />

