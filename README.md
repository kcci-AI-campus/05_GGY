# 05_GGY

서울상공회싀소 AI시스템반도체 설계2기 9/21~9/29 박스탐지 프로젝트 
온보드코드, 사용한 모델

## 프로젝트

### 📦 박스 탐지 및 파손 판별 시스템 (1차 팀 프로젝트, 2026.09.21 ~ 09.29)
라즈베리파이에서 움직임이 감지되면 전후 영상을 저장하고, 박스를 탐지한 뒤 파손 여부를 판별하는 온보드 시스템입니다.

- 📁 [프로젝트 폴더](<./1차 팀 프로젝트(박스탐지 모델)/>)
- 🧩 온보드 코드
  - [`main.py`](<./1차 팀 프로젝트(박스탐지 모델)/on_Board_code/main.py>) — 전체 실행, CPU·RAM·GPU 사용량 측정
  - [`motion_save_moduel.py`](<./1차 팀 프로젝트(박스탐지 모델)/on_Board_code/motion_save_moduel.py>) — 움직임 감지 및 전후 영상 저장
  - [`video_box_detect_module.py`](<./1차 팀 프로젝트(박스탐지 모델)/on_Board_code/video_box_detect_module.py>) — 영상 구간별 박스 탐지와 파손 판별 연동
  - [`box_detect_onboard_module.py`](<./1차 팀 프로젝트(박스탐지 모델)/on_Board_code/box_detect_onboard_module.py>) — 박스 탐지 모델 추론 (letterbox, 양자화 처리)
  - [`damage_detect_module.py`](<./1차 팀 프로젝트(박스탐지 모델)/on_Board_code/damage_detect_module.py>) — 파손 판별 모델 추론 (softmax 확률)
- 🧠 [사용 모델](<./1차 팀 프로젝트(박스탐지 모델)/learning_model/>) — `box_26_320.tflite` (박스 탐지), `damage_detect_v2_float32.tflite` (파손 판별)
