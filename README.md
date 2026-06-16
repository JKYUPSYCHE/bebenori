# BebeNori

서울시 공공 키즈카페 데이터를 바탕으로, 사용자 쿼리에 맞는 장소를 추천하는 RAG 기반 프로젝트입니다.

## 공개 범위 안내

이 Repository는 포트폴리오 및 코드 리뷰 목적의 공개용 아카이브입니다.

- 원본/전처리 데이터(`01_data_prep/outputs/`)는 외부 서비스 리뷰 데이터가 포함될 수 있어 저장소에 포함하지 않습니다.
- Chroma 벡터 DB(`02_model_logic/chroma_db/`)는 데이터로부터 재생성되는 산출물이므로 포함하지 않습니다.
- OpenAI API 키는 포함하지 않습니다.
- 프로젝트 당시 사용하던 지원기관 제공 API 키는 현재 사용할 수 없으므로, 이 저장소만으로는 앱을 바로 실행할 수 없습니다.

## 개요

- 장소 메타데이터, 리뷰 청크, 발달 정보를 결합해 추천 컨텍스트를 구성합니다.
- 사용자 쿼리에서 지역과 나이 표현을 최대한 추출해 검색과 설명에 반영합니다.
- 최종 추천 문구는 OpenAI 모델이 생성합니다.

## 프로젝트 구조

```text
BebeNori/
├── .env
├── .gitignore
├── README.md
├── requirements.txt
├── test_run.py                     # 단일 질의 테스트 진입점
├── 01_data_prep/
│   ├── data_collection.ipynb       # 수집 노트북
│   ├── preprocessing.ipynb         # 전처리 노트북
│   ├── data_loader.py              # 공용 로더 / 표준 스키마 변환
│   └── outputs/                    # 데이터 산출물, GitHub 미포함
│       ├── raw/
│       │   ├── places.csv
│       │   ├── place_features.csv
│       │   ├── review_docs.csv
│       │   └── baby_development.csv
│       └── preprocessed/
│           ├── places.csv
│           ├── place_features.csv
│           ├── review_docs.csv
│           └── baby_development.csv
├── 02_model_logic/
│   ├── backend_core.py             # RAG 엔진 / Chroma 생성·로드
│   ├── prompt_templates.py         # 메인/후속 질문 프롬프트
│   ├── followup_resolver.py        # 꼬리질문 intent 분기 / 대상 장소 해석
│   └── chroma_db/                  # 벡터 DB 산출물, GitHub 미포함
│       ├── chroma.sqlite3
│       ├── index_manifest.json     # 데이터/코드 fingerprint
│       └── <vector index files>
├── 03_evaluation/
│   ├── evaluate_cli.py             # 배치 평가 CLI
│   ├── model_comparison.py         # 생성 모델 비교 실행 스크립트
│   ├── dashboard.py                # 평가 결과 대시보드
│   ├── eval_history_*.json         # 평가 결과 로그, GitHub 미포함
│   └── model_comparison_*.json     # 모델 비교 결과 로그, GitHub 미포함
└── 04_app/
    ├── main_entry.py               # Streamlit 앱 진입점
    ├── ui_components.py            # 채팅/사이드바 UI 컴포넌트
    └── style.css                   # 앱 스타일
```

## 실행 환경

- Python 3.9 또는 3.10
- 권장: Python 3.10

## 설치

예시: conda 환경 생성

```bash
conda create -n bebenori python=3.10
conda activate bebenori
pip install -r requirements.txt
```

기존 환경을 쓴다면 `pip install -r requirements.txt`만 실행하면 됩니다.

## 환경 변수

프로젝트 루트에 `.env` 파일을 만들고 OpenAI API 키를 넣어야 합니다. 공개 저장소에는 API 키를 포함하지 않습니다.

```env
OPENAI_API_KEY=your_openai_api_key_here
```

## 필요한 데이터 파일

아래 파일들이 있어야 바로 실행됩니다. 공개 저장소에는 포함하지 않으므로, 실행하려면 별도로 준비해야 합니다.

- `01_data_prep/outputs/preprocessed/places.csv`
- `01_data_prep/outputs/preprocessed/place_features.csv`
- `01_data_prep/outputs/preprocessed/review_docs.csv`
- `01_data_prep/outputs/raw/baby_development.csv`

## 빠른 실행

단일 질문 테스트:

```bash
python -u test_run.py
```

질문은 `test_run.py` 안의 `user_query` 값을 바꿔서 테스트하면 됩니다.

평가 CLI 실행:

```bash
python -u 03_evaluation/evaluate_cli.py
```

## 동작 방식

1. `data_loader.py`가 장소, feature, 리뷰, 발달 데이터를 읽어 통합합니다.
2. `backend_core.py`가 장소별 텍스트를 임베딩해 Chroma DB를 사용합니다.
3. 사용자 쿼리로 유사한 장소를 검색합니다.
4. 검색된 장소의 정보와 리뷰를 컨텍스트로 묶습니다.
5. OpenAI 모델이 해당 컨텍스트 안에서만 추천 답변을 생성합니다.

## 참고

- 첫 실행 시 임베딩 모델 다운로드 때문에 시간이 조금 걸릴 수 있습니다.
- `chroma_db`가 이미 있으면 재사용하고, 없으면 새로 생성합니다.
- `.env`는 민감정보가 포함되므로 저장소에 올리지 않는 것이 좋습니다.
