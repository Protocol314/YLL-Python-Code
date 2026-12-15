# YLL-Python-Code

![Python](https://img.shields.io/badge/language-Python-3776ab) ![Colab](https://img.shields.io/badge/training-Google%20Colab-f9ab00) ![YOLO26n](https://img.shields.io/badge/vision-YOLO26n-2563eb) ![NCNN](https://img.shields.io/badge/export-NCNN%20320px-16a085)

YOLO26n 기반 객체 검출·의미 분할을 학습하고 2D LiDAR 관측과 연결하는 YLL 프로젝트의 Colab 노트북과 Python 코드다. 프로젝트 전체 구성과 Raspberry Pi 실행 절차는 [YLL 저장소](https://github.com/Protocol314/YLL)에서 확인할 수 있다.

[YLL-Visual](https://github.com/Protocol314/YLL-Visual)에서 실험 장치 구성과 카메라·LiDAR 탐지 과정을 3D로 살펴볼 수 있다.

## Pi 4B 현장 검증 결과

2026-12-14에 AI OFF·ON을 각각 20초간 측정했다. 15 Hz 미리보기와 브라우저 표시 경로 개선 후 Chrome 표시 평균은 OFF 8.80 → 13.60 FPS, ON 8.35 → 13.60 FPS였고 두 구간 모두 10 FPS 기준을 충족했다.

첫 세 현장 bag의 `/scan`, 카메라 영상, `CameraInfo`는 저장본과 재생본의 메시지 수·원본 헤더가 일치했다. Pi에서 동일 영상 15장씩 비교한 결과 현재 YOLO 모델은 두 표적 장면에서 객체 박스를 생성하지 않았다. 독립 표적 보정과 B0–B4 실측 비교는 대기 중이다.

Windows 자동 계측 도구는 Pi의 카메라 원본 수신률, JPEG 생성률, 브라우저 표시율과 YOLO 분석 결과 발행률을 함께 기록한다. Pi 대시보드는 웹 자산과 설정 파일이 포함된 전체 YLL 저장소에서 실행한다. [Windows 자동 계측 절차](https://github.com/Protocol314/YLL/blob/main/docs/13_PI_WEEKEND_RUNBOOK.md#windows에서-20초-offon-자동-계측)

약 3 m 실내 장면을 별도로 20초씩 측정했을 때 Chrome 표시율은 AI OFF 9.25 FPS, AI ON 9.50 FPS였다. [별도 20초 시험 상세 집계](https://github.com/Protocol314/YLL/blob/main/results/summaries/bench/pi_20261214_dashboard_20s.json)

[현장 검증 상세](docs/23_PI_FIELD_RESULTS.md) · [수치 요약 JSON](results/summaries/bench/pi_20261214_field_results.json)

[실험 장치 사진](https://github.com/Protocol314/YLL#실험-장치-사진)에서 LiDAR·카메라 확대와 Raspberry Pi를 포함한 전체 구성을 볼 수 있다.

## Colab에서 실행

Colab에서 **파일 → 노트북 열기 → GitHub**를 선택하고 `Protocol314/YLL-Python-Code`에서 아래 노트북을 연다. Google Drive에 사본을 저장한 뒤 첫 설정 셀의 Drive 경로와 원본 파일 이름을 확인하고 위에서부터 순서대로 실행한다.

| 노트북 | 역할 | 실행 환경 |
| --- | --- | --- |
| [기존 장애물 검출 실행본](notebooks/YLL_colab_train_obstacles.ipynb) | Open Images 일부로 `person`·`obstacle` 검출기를 학습하고 평가한다. 실제 Colab에서 교체한 ⑧ NCNN·ONNX 내보내기와 ⑨ 인계 기록 코드를 포함한다. | GPU |
| [Open Images 14만 장 준비](notebooks/YLL_colab_openimages_140k_dataset.ipynb) | Open Images V7에서 119,000장 학습·21,000장 검증 분할을 만들고 Drive에 `yll_140k.zip`을 저장한다. | CPU |
| [14만 장 본학습 및 재개](notebooks/YLL_colab_yolo26n_140k_finetune.ipynb) | 초기 `best.pt`에서 미세 조정한다. 세션이 끊기면 같은 `RUN_NAME`과 설정으로 다시 열어 Drive의 `last.pt`에서 이어서 실행한다. | GPU |
| [16종 검출·5종 의미 분할 추가학습](notebooks/YLL_colab_yolo26n_scene_finetune.ipynb) | COCO 2017 객체 검출과 ADE20K·COCO-Stuff 의미 분할을 각각 준비하고 학습·검증한다. 완료한 가중치를 Pi용 320px NCNN으로 내보낼 수 있다. | CPU 준비 후 GPU 학습 |

- 초기 장애물 노트북의 ③ 설치와 ⑧ 변환은 [YLL 전체 저장소](https://github.com/Protocol314/YLL)의 설정·패키지·테스트·도구를 참조한다.
- 추가학습은 작업마다 `TASK`를 선택하고 CPU에서 `ACTION="prepare"`, GPU에서 `"train"`을 실행한다. 중단한 실행은 같은 `RUN_ID`와 준비 묶음으로 `"resume"`을 선택한다. 완료된 실행은 `"evaluate"`로 확인하고, ⑨에서 내보내려면 ①의 `EXPORT_NCNN=True`를 지정한다.
- 원본 이미지 ZIP, 시작 가중치와 학습 결과는 각 노트북에 지정한 Drive 경로에서 관리한다. 다운로드와 로컬 복원에 필요한 여유 공간을 먼저 확인한다. 데이터와 모델을 이용할 때는 각 원본의 이용 조건과 [Ultralytics 라이선스](https://www.ultralytics.com/license)를 확인한다.

## Python 코드

- [`scripts/colab/`](scripts/colab) 아래에는 코드 셀을 실행 순서대로 옮긴 `.py` 네 개가 있다. 셀 경계는 `# %%`로 표시했다. 초기 실행본의 `%pip` 명령은 해당 Python 인터프리터의 `pip` 호출로 옮겼다. Drive 마운트와 셀 간 상태를 사용하는 학습에는 Colab 노트북을 사용한다.
- [`src/yll/`](src/yll)은 센서·영상 처리와 결합 로직, [`tools/`](tools)는 벤치마크·모델 변환·Pi 측정용 Python 도구다. Pi 실행에는 전체 YLL 저장소의 웹 자산과 설정 파일, Raspberry Pi 4B의 Ubuntu 22.04 arm64·ROS 2 Humble 환경이 필요하다. [Pi 실행 절차](https://github.com/Protocol314/YLL/blob/main/docs/13_PI_WEEKEND_RUNBOOK.md)
- [yll-code](https://yll-code.jtech-co.workers.dev/)는 전체 YLL의 소스와 커밋 내역을 보여주는 공개 웹페이지다.

## 확인된 평가 범위

![객체 검출과 의미 분할의 20 Epoch 검증 곡선](https://raw.githubusercontent.com/Protocol314/YLL/1e68bbd861f775b3e3a81c47827e5850685d1bee/results/summaries/colab/scene_v2_train50k01/training_curves.png)

그래프는 512px 학습 중 공개 검증 기록이다. 각 모델의 학습 50,000장·검증 2,000장을 사용했다. 아래는 PyTorch `best.pt`의 별도 공개 검증 결과다.

| 모델·지표 | 512px | 320px |
| --- | ---: | ---: |
| 객체 검출 mAP50–95 | 0.3240 | 0.2617 |
| 의미 분할 mIoU | 0.6630 | 0.6300 |

[평가 기록과 그래프 원본](https://github.com/Protocol314/YLL#학습-결과) · [학습·검증 기록](https://github.com/Protocol314/YLL/blob/main/docs/11_COLAB_HANDOFF.md)

## Raspberry Pi 4B에 배치한 모델

Pi 4B에는 아래 두 학습 실행의 `best.pt`를 각각 **320×320 FP32 NCNN**으로 변환해 배치했다.

| 모델 | 원본 가중치 | 출력 | NCNN 파일 |
| --- | --- | --- | --- |
| YOLO26n 객체 검출 (`detect`) | `detect_train50k01/weights/best.pt` | 사람·차량·생활 물체 등 16개 클래스의 경계 상자와 신뢰도 | [검출 모델](https://github.com/Protocol314/YLL/tree/main/models/scene_v2/detect) · [Hugging Face 모델 카드](https://huggingface.co/JTech-Dev/yll-scene-v2-detect) |
| YOLO26n-sem 의미 분할 (`semantic`) | `semantic_train50k01/weights/best.pt` | 기타·벽·바닥·도로·보도의 5개 픽셀 클래스 | [의미 분할 모델](https://github.com/Protocol314/YLL/tree/main/models/scene_v2/semantic) · [Hugging Face 모델 카드](https://huggingface.co/JTech-Dev/yll-scene-v2-semantic) |

| 객체 검출 | 의미 분할 |
| --- | --- |
| [![Hugging Face에서 YLL 객체 검출 모델 열기](docs/images/yll-scene-v2-detect-og.png)](https://huggingface.co/JTech-Dev/yll-scene-v2-detect) | [![Hugging Face에서 YLL 의미 분할 모델 열기](docs/images/yll-scene-v2-semantic-og.png)](https://huggingface.co/JTech-Dev/yll-scene-v2-semantic) |

### 시스템 순서도

![RGB 카메라의 객체 검출·표면 분할과 RPLIDAR C1의 원본 스캔이 융합 처리와 로컬 웹 대시보드로 이어지는 순서도](https://raw.githubusercontent.com/Protocol314/YLL/19039a4824d59da348be93730e9e4c5fcfe4c8c9/docs/diagrams/yll-system-architecture.png)

### AI ON/OFF 실측 화면

2026-12-14 Pi 실기기 시험에서 AI ON으로 같은 카메라 프레임에 객체 박스와 벽 마스크를 표시했다. AI OFF로 전환해 이미 시작된 추론이 끝난 뒤 6초 동안 두 모델의 새 추론 호출은 각각 0회였으며, 카메라 미리보기는 25회, LiDAR 관측은 12회 갱신됐다. AI를 켜자 두 모델의 추론이 재개됐다. [Pi 실행과 전환 시험](https://github.com/Protocol314/YLL/blob/main/docs/13_PI_WEEKEND_RUNBOOK.md#ai-전환-확인) · [AI ON/OFF 캡처](https://github.com/Protocol314/YLL#pi-대시보드-실측) · [Pi 계측 기록](https://github.com/Protocol314/YLL/blob/main/results/summaries/bench/pi_20261214_scene_v2_dual.json) · [모델 명세](https://github.com/Protocol314/YLL/blob/main/docs/16_YLL_VISION_MODELS.md)

| AI ON · 객체 검출과 의미 분할 | AI OFF · 원본 카메라 영상 |
| --- | --- |
| ![AI ON 화면의 의자와 테이블 검출 박스, 벽·바닥 분할 마스크](https://raw.githubusercontent.com/Protocol314/YLL/a6bee0d8f63de4becbe86cb73b19976904c1007d/results/summaries/bench/pi_20261214_dashboard/ai-on.png) | ![AI OFF 화면의 같은 실내 장면 원본 영상과 수신 상태](https://raw.githubusercontent.com/Protocol314/YLL/a6bee0d8f63de4becbe86cb73b19976904c1007d/results/summaries/bench/pi_20261214_dashboard/ai-off.png) |
| 표시 9.6 FPS · 검출 5개(의자 4개·테이블 1개) · 추론 1.3 FPS | 표시 10.5 FPS · 분석 창 닫힘 |

두 캡처는 약 3 m 거리에서 촬영한 같은 실내 장면이다. FPS는 각 캡처 순간의 화면 표시값이다.
