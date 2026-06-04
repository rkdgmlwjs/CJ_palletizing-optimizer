# 🏭 Random Palletizing Algorithm
> CJ 미래기술챌린지 2025 — 물리 시뮬레이션 환경 기반 랜덤 팔레타이징 알고리즘

---

## 📋 Overview

다양한 크기와 질량의 박스가 무작위 순서로 공급되는 환경에서, 제한된 버퍼를 활용해 **적재 효율을 최대화**하는 팔레타이징 알고리즘 구현 프로젝트입니다.

- **시뮬레이션 환경**: NVIDIA Isaac Sim 5.1 기반 물리 엔진
- **핵심 목표**: 적재율 최대화 + 물리적 안정성 확보 + 버퍼 최소 사용

---

## 📁 Project Structure

```
submission.zip
├── main.py                   # 실행 진입점 (필수)
├── buffer_manager.py         # 버퍼 처리 유틸리티 (제공 파일)
├── algorithm.py              # 핵심 알고리즘 구현
├── visualize.py              # 결과 시각화 도구 (제공 파일)
├── config/
│   ├── algorithm_config.yaml # 기본 설정 파일
│   └── *.yaml                # 추가 설정 파일 (선택)
├── src/                      # 사용자 모듈 (선택)
│   └── ...
└── README.md
```

---

## ⚙️ Setup

### 1. NVIDIA Isaac Sim 설치

[NVIDIA 공식 홈페이지](https://developer.nvidia.com/isaac-sim)에서 Isaac Sim 5.1을 설치합니다.

```bash
# palletizing_simulator 코드를 Isaac Sim 내부에 복사
cp -r palletizing_simulator/ <isaac_sim_path>/
```

### 2. Python 패키지 설치

```bash
pip install -r requirements.txt
```

> ⚠️ **주의**: `requirements.txt`에 명시된 패키지만 사용 가능합니다. 외부 패키지 사용 시 평가 환경에서 채점 불가.

---

## 🚀 Usage

```bash
python main.py
```

실행 결과는 JSON 파일로 자동 생성됩니다.

### 결과 시각화

```bash
python visualize.py
```

---

## 📦 Input / Output

### Input (박스 데이터, JSON)

| 필드 | 설명 |
|------|------|
| `box_id` | 박스 고유 ID |
| `W` × `L` × `H` | 크기 (mm), 각각 170~320 / 170~320 / 130~260 |
| `mass` | 질량 (kg), 0.5~6.0 |

### Output (적재 결과, JSON)

| 필드 | 설명 |
|------|------|
| `box_id` | 박스 고유 ID |
| `x`, `y`, `z` | 적재 위치 (박스 centroid 기준, mm) |
| `rotation` | 방향 (`0°` 또는 `90°`) |

> 팔레트 좌하단 모서리 = `(0, 0, 0)` 기준

---

## 🏗️ Constraints

| 항목 | 제한 |
|------|------|
| 팔레트 크기 | 1,000 × 1,200 mm |
| 최대 적재 높이 | 1,250 mm |
| 버퍼 최대 크기 | 20개 (적을수록 가산점) |
| 처리 시간 | 데이터셋 1개 기준 최대 90초 |
| AI 모델 | ONNX 형식만 허용 |

---

## 📊 Scoring

```
최종 점수 (max 120점) = 적재율 점수 (max 100점) + 버퍼 가산점 (max 20점)
```

**버퍼 가산점**

| 버퍼 사용 수 | 추가 점수 |
|------------|---------|
| 0개 (미사용) | +20점 |
| 1개 | +19점 |
| ... | ... |
| 20개 | +0점 |

**Fail 조건** (해당 팔레트 0점 처리)
- 박스가 팔레트 영역 이탈
- 최대 높이(1,250mm) 초과
- 박스 드랍 또는 붕괴

---

## 🗓️ Schedule

| 일정 | 날짜 |
|------|------|
| 참가 신청 | 5/26(화) ~ 6/19(금) |
| 과제 수행 | 6/22(월) ~ 7/16(목) |
| 최종 발표 | 7/20(월) |
| 시상식 | 7/31(금) |

---

## 🔗 Links

- 대회 홈페이지: https://teschallenge.cjlogistics.com