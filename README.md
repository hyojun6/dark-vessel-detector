# AIS 기반 의심 선박 탐지 모델

AIS(자동선박식별장치) 원문 데이터를 분석하여 밀수·불법 조업·제재 회피 등 의심 활동을 보이는 선박을 자동으로 탐지하는 **비지도 학습 기반 이상 탐지 시스템**.

> 부산소프트웨어마이스터고등학교 인공지능 프로그래밍 프로젝트<br>
> 제작: 3408 양효준, 3411 제성주

## 개요

선박은 의무적으로 AIS를 켜고 위치를 송신해야 하지만, 불법 활동을 할 때는 AIS를 끄고 운항하는 사례가 많다. 본 프로젝트는 5,677척 / 2,800만 행 규모의 부산 인근 AIS 항적에서 정상 패턴을 학습한 뒤, 통계적으로 벗어난 항적을 0~100점의 위험도로 점수화한다.

- **알고리즘**: Isolation Forest (비지도 이상 탐지)
- **구조**: 시간대(3) × 선종(4) × 통합(1) = 총 13개 개별 모델
- **출력**: 0~100 위험도 점수 + 4단계 등급 (정상/주의/중위험/고위험)
- **하이브리드 점수**: 통계적 이상치(60%) + 도메인 규칙 점수(40%) + 다기준 동시 발동 보너스

## 5가지 의심 기준

| # | 기준 | 정상 행동 | 의심 행동 |
|---|------|----------|----------|
| 1 | AIS 갭 빈도 | 30초~2분 간격 보고 | 1시간 이상 침묵 다수 |
| 2 | 영해선 근처 소실 | 공해/항구에서 갭 | 해안 22.2km(12해리) 이내 갭 |
| 3 | 텔레포트 | 갭 동안 정상 속도 이동 | 실제 이동 ÷ 기대 이동 > 3배 |
| 4 | 항로 직선성 | 자연스러운 곡선 | 영해선 평행 완벽 직선 |
| 5 | 저속 이동 | 항구 정박 / 정상 운항 | 공해에서 장시간 0~2노트 |

## 위험도 산출 공식

```
최종 점수 = 0.6 × IF_백분위 + 0.4 × max(5기준 점수) + 보너스
보너스   = (동시 발동 기준 수 - 1) × 5
등급     = 정상(<35) / 주의(35~55) / 중위험(55~75) / 고위험(≥75)
```

## 설치

```bash
git clone https://github.com/사용자명/저장소명.git
cd 저장소명
pip install -r requirements.txt
```

## 사용법

### 1. 모델 학습

로컬 실행:
```bash
python train_model.py /path/to/ais_data_root
```

Google Colab 실행:
- `colab_train.ipynb`를 Colab에서 열고 셀을 순서대로 실행

### 2. 의심 선박 예측

```bash
python predict_vessel.py path/to/vessel.dat
```

### 3. 데모 테스트 (제공된 합성 데이터)

```bash
python predict_vessel.py suspicious_vessel.dat   # 고위험 예상
python predict_vessel.py moderate_vessel.dat     # 중위험 예상
python predict_vessel.py normal_vessel.dat       # 정상 예상
```

## 프로젝트 구조

```
.
├── ais_parser.py            # AIS 원문(.dat) 파서
├── ais_features.py          # 5가지 위험 기준 Feature 추출
├── train_model.py           # 모델 학습 (Isolation Forest + 캘리브레이션)
├── predict_vessel.py        # 의심 선박 판별 + 시각화
├── colab_train.ipynb        # Colab 학습 노트북
├── generate_test_vessels.py # 합성 테스트 데이터 생성
├── suspicious_vessel.dat    # 데모: 의심선박 합성 데이터
├── moderate_vessel.dat      # 데모: 중간 위험도 합성 데이터
├── normal_vessel.dat        # 데모: 정상선박 합성 데이터
└── requirements.txt
```

## 기술적 도전과 해결

### Colab 9GB RAM 제약에서 2,800만 행 처리

- `float64 → float32` 다운캐스트 → 메모리 50% 절감
- `SHIP_TYPE_CAT`을 `category` dtype으로 변환 → 약 1.3GB 절감
- 200개 파일 단위 배치 파싱 → 누적 concat 회피
- `pyarrow` zero-copy 병합 → 피크 RAM 감소

### `free(): corrupted unsorted chunks` 커널 크래시 해결

장시간 학습 중 glibc 힙 손상 에러가 발생. 세 가지 원인을 식별하고 해결:

1. **pyproj.Transformer thread race** — 글로벌 인스턴스를 여러 스레드가 동시 호출 시 PROJ C 라이브러리에서 race condition 발생 → `threading.local()`로 스레드별 독립 인스턴스
2. **ProcessPoolExecutor fork** — Linux 기본 fork 방식이 C 확장 라이브러리 힙 상태를 복제 → `mp_context='spawn'`으로 변경
3. **shapely.contains_xy concurrent 호출** — 동일 prepared geometry에 여러 스레드 동시 접근 시 GEOS R-tree 캐시 충돌 → ThreadPoolExecutor 제거, 순차 처리 전환

## 기술 스택

- **언어**: Python 3.10+
- **머신러닝**: scikit-learn (Isolation Forest, StandardScaler)
- **데이터 처리**: pandas, numpy, pyarrow
- **AIS 디코딩**: pyais
- **지리 연산**: shapely, geopandas, pyproj, haversine
- **저장 포맷**: parquet, joblib pkl
- **실행 환경**: Google Colab (무료 T4 GPU 인스턴스, 9GB RAM)

## 한계와 향후 개선

- 비지도 학습 특성상 정량적 정확도 검증이 어려움 — 실제 적발 선박 라벨로 supervised 검증 필요
- 부산 인근 해역 데이터만 학습 → 다른 지역 적용 시 재학습 필요
- 향후 위성 SAR 영상과 결합하여 "AIS는 꺼져 있지만 위성에 잡힌 선박" 탐지 가능
- 시계열 트랜스포머로 갭 동안의 이동 경로 예측 모델 확장 가능

## 라이선스

학습용 프로젝트 — 자유롭게 참고 가능.
