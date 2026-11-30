# 개발·실험 도구

저장소 루트의 `tools/`에는 촬영 자료 준비, 기하 정합, 변화 비교와 결과 검토에 쓰인 도구가 있다. 각 실행에 필요한 입력과 환경은 아래 문서에서 확인할 수 있다.

| 작업 | 실행 코드 | 입력·결과 안내 |
|---|---|---|
| 분할 메시와 원본 RGB의 변화 후보 검토 | [SimSaC 작업 코드](mesh_simsac/) | [입력 ZIP·모델 환경·실행 절차](mesh_simsac/README.md) · [개발 뷰어](../apps/autotour360/README.md) |
| Dorm2·Dorm3 메시 비교 | [Dorm 메시 비교 실행](run_dorm_mesh_comparison.py) | [정합 기준과 결과 해석](../docs/dorm-mesh-comparison-20261019.md) |
| Rescan·Bonn에서 표면 변화 비교 | [Rescan 입력 준비](prepare_rescan_pair.py) · [고정 설정으로 Bonn 비교](run_frozen_indoor_transfer.py) | [비교 조건과 재현 명령](../docs/residual-roi-comparison-20261016.md) |
| 실제 전후 점군에서 변화 영역 확인 | [변화 근거 데모 생성](build_change_evidence_demo.py) | [원본 점군·거리 측정·검증 범위](../docs/change-evidence-demo.md) |

Dorm4·Dorm5의 복원, 관측 지점 선정, 변화 탐지, 뷰어를 차례로 실행하려면 통합 프로그램의 실행 안내를 따른다. 이미 계산한 Dorm5 결과를 보려면 최종 데모를 연다. [전체 파이프라인](../통합파일/code/README.md) · [최종 데모](../통합파일/README.md)
