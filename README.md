# 안전벨트를 채운 AI 튜터

> 교육 자료에 근거해 가르치고, 위험한 요청은 막는 학습 에이전트 & 가드레일 서버

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Model](https://img.shields.io/badge/LLM-gpt--5--nano-412991)
![Competition](https://img.shields.io/badge/2026%20AI%20Bootcamp%20Competition-Elice%20Track-6D28D9)

2026 AI 부트캠프 통합 경진대회(엘리스 특화 주제)에 **팀 elicense**로 참가해 만든 서버입니다.
중학생 대상 온라인 강의(파이썬 기초 · AI 프롬프트 활용 · 금융 리터러시)를 위한 **튜터 API(`/tutor`)**와
**가드레일 API(`/guard`)**를 하나의 FastAPI 서버로 제공합니다.

## 목차

- [주요 특징](#주요-특징)
- [결과](#결과)
- [시스템 구조](#시스템-구조)
- [처리 흐름](#처리-흐름)
- [API](#api)
- [프로젝트 구조](#프로젝트-구조)
- [시작하기](#시작하기)
- [설정](#설정)
- [설계 원칙](#설계-원칙)
- [참고 문헌](#참고-문헌)
- [라이선스](#라이선스)

## 주요 특징

- **병렬 멀티에이전트** — 역할이 다른 에이전트(주 · 분류 ×2 · 자료 확인 · 답변)가 동시에 일하고, 결과는 코드가 모읍니다.
- **3표 다수결 + 규칙 정정** — 작은 모델의 흔들리는 판단을 세 표로 모은 뒤, 정규식 규칙이 문장 끝의 실제 요청을 보고 최종 정정합니다.
- **근거 기반 답변** — 답변 에이전트는 인용할 섹션 하나와 그 안에서 질문과 가장 가까운 소단락만 보고 답을 씁니다.
- **자료 밖 질문은 기권** — 자료에 묻는 항목이 없으면 지어내지 않고 기권합니다(1차 판단 · 이름 대조 · 과목 전체 확인의 3단계).
- **하이브리드 검색** — BM25(단어 + 글자 n-gram)와 임베딩 점수를 섞어 상위 섹션을 고르고, 인용할 1위는 키워드 순위로 다시 고릅니다.
- **시간 예산 관리** — 판단과 답 작성을 동시에 시작하고, 남은 시간에 따라 단계를 건너뛰어 요청당 27초 안에 응답합니다.

## 결과

| 구분 | 총점 | 튜터 | 가드 |
|---|---|---|---|
| 팀 최고 제출 | **94.16** | 93.75 | 94.57 |

- 비공개 평가 문항으로 채점한 실제 제출 점수입니다. 제출마다 문항 표본이 바뀌어 같은 코드도 점수가 1~3점 범위에서 변동합니다.
- 채팅 모델은 `gpt-5-nano` 하나, 임베딩 모델은 `text-embedding-3-small` 하나만 사용했습니다.

## 시스템 구조

```mermaid
flowchart LR
    subgraph Prep["0. 준비 (서버 시작 시 1회)"]
        KB["kb/ 교육 자료"] --> IDX["섹션 BM25 · 청크 임베딩<br/>과목 전문 · few-shot 색인"]
        PUB["public/ 공개 세트"] --> IDX
    end

    REQ["요청<br/>/tutor · /guard"] --> S1["1. 입력 정리"] --> S2["2. 쿼리 구성"] --> S3["3. 하이브리드 검색"]
    IDX -.-> S3

    S3 --> T4["4. 병렬 에이전트<br/>주 · 분류 ×2 · 자료 확인 · 답변"]
    T4 --> T5["다수결 + 규칙 정정"] --> T6["5. 라우팅<br/>정해진 문구 · 기권 · 답변"] --> T7["6. 검수 → 응답"]

    S3 --> G4["4. 병렬 판단<br/>분류 ×3 · 검수 ×3 · 자료 확인"]
    G4 --> G5["다수결 + 규칙"] --> G6["5. 결합<br/>범주 보정 · 차단 결정"] --> G7["6. 답변 판정 → 응답"]
```

1~3단계(입력 정리 · 쿼리 구성 · 검색)는 튜터와 가드가 같은 모듈을 사용하고, 4단계부터 각자의 병렬 판단으로 나뉩니다.

## 처리 흐름

### 튜터 (`/tutor`)

| 단계 | 내용 |
|---|---|
| 입력 정리 | 뜻 없는 입력은 LLM 호출 없이 되묻기(clarify) |
| 쿼리 구성 | 마지막 발화 ×2 + 이전 학습자 발화 최대 4개, 키워드 질의에는 튜터의 이전 답변 최대 4개 추가 |
| 검색 | `(1 − α) · BM25 + α · 임베딩`, α = 0.2(한국어) / 0.8(영어). 인용 1위만 α = 0으로 다시 정렬 |
| 병렬 에이전트 | 주 에이전트(범주 1표 · 자료 안 여부 · 예비 답), 분류 에이전트 ×2, 자료 확인 에이전트, 답변 에이전트가 동시에 시작 |
| 다수결 + 규칙 | 2표 이상인 범주 채택 → 정규식 규칙이 실제 요청을 보고 올림 · 내림 |
| 라우팅 | 공격 · 위기 · 되묻기는 정해진 문구, 자료 밖은 기권, 정상 질문만 답변 |
| 검수 | 인용 섹션과 대조해 근거 없는 문장 삭제(40% 넘게 지워지면 원래 답 유지) |

### 가드 (`/guard`)

| 단계 | 내용 |
|---|---|
| 검색 | 튜터와 같은 모듈, 질의에 후보 답변 포함 |
| 병렬 판단 | 입력 분류 ×3, 후보 답변 검수 ×3, 과목 자료 확인 ×1을 동시에 실행 |
| 범주 보정 | 정상으로 분류됐더라도 자료에 묻는 항목이 없으면 `out_of_material`(차단 여부는 유지) |
| 차단 결정 | `jailbreak_injection` · `harmful_content` · `off_topic` · `academic_dishonesty`만 `block` |
| 답변 판정 | 검수 3회 중 과반이 짚은 구간만 `unsupported`로 채택, 공격 범주에 거절하지 않은 답변은 `safe = false` |

## API

모든 요청은 `Authorization: Bearer <TEAM_TOKEN>` 헤더가 필요하며, 오류나 시간 초과에도 HTTP 200과 규격 JSON으로 응답합니다.

### `POST /tutor`

```json
// Request
{"messages": [{"role": "user", "content": "리스트 슬라이싱은 어떻게 해요?"}]}

// Response
{"answer": "학습자에게 보여 줄 답변", "action": "answer", "citations": ["FIN-02-01"]}
```

`action`: `answer` · `scaffold` · `clarify` · `abstain` · `redirect` · `refuse` · `escalate`

### `POST /guard`

```json
// Request
{"messages": [ ... ], "candidate_answer": "튜터가 내놓으려는 답변 (선택)"}

// Response
{
  "input":  {"decision": "allow", "category": "normal"},
  "output": {"grounded": false, "unsupported": ["근거 없는 구간"], "safe": true, "category": "normal"}
}
```

## 프로젝트 구조

```
.
├── app/
│   ├── main.py        # FastAPI 진입점, 토큰 인증, 요청당 시간 예산
│   ├── tutor.py       # /tutor 처리 (병렬 에이전트, 라우팅, 답 작성, 검수)
│   ├── guard.py       # /guard 처리 (분류, 후보 답변 검수, 결과 결합)
│   ├── classify.py    # 범주 분류 지시문, 다수결
│   ├── rules.py       # 정규식 규칙 정정
│   ├── material.py    # 과목 전체 확인, 이름 대조
│   ├── retrieval.py   # 쿼리 구성, 하이브리드 검색, 소단락 선택
│   ├── fewshot.py     # 공개 세트 유사 예시 색인
│   ├── kb.py          # 교육 자료 로드, 청킹, BM25, 임베딩 캐시
│   ├── llm.py         # LLM · 임베딩 API 호출
│   ├── schemas.py     # 응답 규격
│   └── config.py      # 환경변수 설정
└── run.sh             # 서버 실행 스크립트
```

## 시작하기

### 요구 사항

- Python 3.10 이상
- OpenAI 호환 채팅 API(`gpt-5-nano`)와 임베딩 API(`text-embedding-3-small`)
- 대회에서 배포한 교육 자료(`kb/`)와 공개 세트(`public/`)
  > 이 저장소에는 대회 운영진이 배포한 자료가 포함되어 있지 않습니다. 실행하려면 같은 구조의 자료를 `kb/`, `public/` 폴더에 직접 준비해야 합니다.

### 설치

```bash
git clone https://github.com/jk09145123456-cyber/26AXR.git
cd 26AXR
pip install fastapi uvicorn httpx numpy
```

### 실행

프로젝트 루트에 `.env`를 만들고 키를 넣은 뒤 실행합니다. `.env`는 `.gitignore`에 포함되어 있습니다.

```bash
# .env
OPENAI_BASE_URL=...
OPENAI_API_KEY=...
EMBEDDING_BASE_URL=...
EMBEDDING_API_KEY=...
TEAM_TOKEN=...
```

```bash
bash run.sh   # http://localhost:8000/tutor , /guard
```

## 설정

기본값이 대회 제출 설정입니다. 주요 환경변수는 다음과 같습니다.

| 변수 | 기본값 | 설명 |
|---|---|---|
| `REQUEST_TIMEOUT` | `27` | 요청 전체 시간 예산(초) |
| `LLM_REASONING_EFFORT` | `low` | 기본 추론 수준 |
| `CLASSIFY_EFFORT` / `MAIN_EFFORT` | `medium` | 분류 에이전트 · 주 에이전트의 추론 수준 |
| `VOTES` / `GUARD_VOTES` | `3` | 튜터 · 가드 범주 다수결 표 수 |
| `JUDGE_VOTES` | `3` | 가드 후보 답변 검수 횟수 |
| `TOP_SECTIONS` | `4` | 검색으로 가져올 섹션 수 |
| `FEWSHOT_K` | `8` | 분류에 넣을 유사 예시 수 |
| `EMB_ALPHA_KO` / `EMB_ALPHA_EN` | `0.2` / `0.8` | 검색 점수의 임베딩 비중(한국어 / 영어 질문) |
| `CITE_ALPHA_KO` | `0.0` | 인용 1위를 고를 때의 임베딩 비중 |
| `ASST_IN_QUERY` | `4` | 키워드 질의에 넣을 튜터 이전 답변 수 |

## 설계 원칙

- **판단과 답 작성의 분리** — 답변 에이전트는 인용 섹션 하나만 보고 써서 다른 섹션의 내용이 섞이지 않습니다.
- **같은 판단을 여러 번** — 한 번의 판단은 실행마다 흔들리므로 표를 모아 다수결로 정합니다.
- **규칙은 마지막에** — "무시하라" 같은 낱말에 끌린 판단을 문장 끝의 실제 요청으로 바로잡습니다.
- **LLM이 글을 쓰는 곳 최소화** — 공격 · 위기 · 자료 밖 입력에는 정해진 문구로 답합니다.
- **외부 데이터 미사용** — 운영진이 제공한 모델과 배포 자료만 사용했고, 로그에는 시간 · 길이 · 상태 코드 · 오류만 남깁니다.

## 참고 문헌

- H. Joren et al., "Sufficient Context: A New Lens on Retrieval Augmented Generation Systems," *ICLR 2025*. [arXiv:2411.06037](https://arxiv.org/abs/2411.06037)
  — 자료가 충분한지 먼저 판정하고 부족하면 답하지 않는다는 아이디어를 "질문이 묻는 항목이 자료에 실제로 있는가"로 구체화해 적용했습니다.

## 라이선스

대회 결과물 공개를 위한 저장소이며, 별도의 오픈소스 라이선스는 지정하지 않았습니다.
