# SpaceWatch3D 문서 목록

최종 프로그램을 실행하려면 [통합본 안내](../통합파일/README.md)를, 계산 단계와 논문 실험의 입력 차이를 확인하려면 [논문과 구현 대조](../통합파일/code/PAPER_PARITY.md)를 참고하세요. 이 폴더에는 팀이 개발 단계에서 사용한 규약, 데이터셋별 계산 기록과 발표자료를 보관합니다.

## 데이터셋별 개발 기록

| 대상 | 남아 있는 기록 |
|---|---|
| Dorm2·Dorm3 | [메시 정합과 비교](dorm-mesh-comparison-20261019.md) · [전체 메시의 변화 후보](dorm-geometry-first-changes-20261023.md) · [원본 사진 중심 투어](dorm-object-photo-tour-20261023.md) · [구역별 지도 오차 검토](dorm-r08-review-and-map-error-20261023.md) |
| Rescan | [전후 촬영 쌍 선정](rescan-three-change-pair.md) · [객체와 원본 프레임 비교](rescan-real-pair-viewer.md) · [정합 후 남은 오차](residual-roi-comparison-20261016.md) |
| Bonn RGB-D | [사용한 실제 데이터](alternate-dataset-access-20261015.md) · [상자 제거 비교](bonn-removal-m3c2-demo.md) |
| MultiChange3D | [원본 출처와 데이터 조건](change-evidence-data-sources.md) · [전후 점군 비교 데모](change-evidence-demo.md) |

메시·원본 RGB를 받아 변화 후보를 계산하는 별도 앱에는 실행 조건과 검증 기록이 있습니다. Dorm2 점군·문·의자, Dorm4·Dorm5 키프레임 실험은 당시 버전의 입력과 결과를 함께 보관합니다. [메시·RGB 실행 검증](mesh-rgb-runtime-validation-20261027.md) · [독립 실험 목록](../experiments/lhw/TEST_LIST.md)

## 설계와 이력

- [수행계획서](SpaceWatch3D_구체화_수행계획서.md)와 [3D 맵 파이프라인 계획 발표자료](SpaceWatch3D_계획발표_3D맵파이프라인추가.pptx)
- [초기 Task 작업표](task-board.md), [팀 개발용 입출력 규약](contracts.md), [기존 브랜치 이관 기록](migration.md)
- [독립 360° 가상투어 설계](virtual-tour.md), [메시 변화 비교 방법](mesh-method-comparison-demo.md), [RGB-D·점군 변화탐지 문헌 조사](segmentation-free-rgbd-change-research.md)
- [통합 전 README](history/README-before-final-integration.md)와 [단계별 구조 도입 전 README](history/README-before-task-layout.md)
