# SpaceWatch3D 기여 안내

작업을 시작할 때 먼저 실행할 프로그램을 선택합니다. 최종 데모 화면과 계산 코드는 `통합파일/`에 있고, 개별 단계와 독립 앱을 개발하던 코드는 저장소 최상위의 `src/`, `apps/`, `tools/`에 있습니다. 두 위치의 뷰어와 변화탐지 코드에는 서로 다른 버전이 포함되어 있습니다.

| 작업 | 수정할 위치 | 결과를 확인할 곳 |
|---|---|---|
| 최종 Dorm5 데모 화면과 사진 표시 | [데모 서버](통합파일/demo.py), [통합 뷰어](통합파일/code/apps/autotour360/), [데모 자료](통합파일/demo/) | 데모를 열어 해당 지점의 사진·표시·원본 전환 확인 |
| 최종 계산 단계와 연결 | [통합 계산 코드](통합파일/code/README.md), [설정](통합파일/code/configs/) | 해당 환경에서 실행한 단계의 출력과 [검증 기록](통합파일/evidence/) |
| 단계별 API, 합성 입력, 독립 뷰어, 변화 비교 도구 | [팀 개발 패키지](src/spacewatch3d/), [독립 앱](apps/autotour360/), [도구](tools/) | 공통 규약, 해당 단계 또는 뷰어의 테스트 |
| 독립 실험과 재현 자료 | [실험 디렉터리](experiments/), [기술 문서](docs/README.md) | 사용한 코드 버전·촬영 회차·입력·검증 결과 |

## 최종본 변경 확인

저장소 최상위에서 다음 명령으로 데모 서버의 동작을 검사하고 브라우저 화면을 확인할 수 있습니다. 데모는 Python 3.10 이상의 표준 라이브러리만 사용합니다.

```bash
python3 통합파일/test_demo.py
python3 -B tools/check_final_viewer.py
python3 통합파일/demo.py --port 8766
```

[로컬 Dorm5 데모](http://127.0.0.1:8766/pipeline.html?capture=dorm5#tour)에서 변경한 기능을 확인합니다. 선정 지점이나 변화탐지를 수정했다면 입력 프레임·카메라 자세·결과의 관계를 기록합니다. 표시만 수정했다면 원본 영상과 계산 결과를 확인할 수 있는 자료를 남깁니다. 최종 배포 파일을 교체할 때는 배포 버전, 파일 목록·체크섬과 해당 검증 기록도 함께 갱신합니다. [배포 정보](통합파일/RELEASE.json) · [파일 목록](통합파일/MANIFEST.json)

전체 계산은 서버의 모델과 단계별 Python 환경을 사용합니다. 재실행한 단계, 출처를 확인해 재사용한 입력, 아직 확인하지 못한 범위를 PR에 적습니다. 시험 명령과 필요한 외부 자원은 [전체 계산 안내](통합파일/code/README.md)를 따릅니다.

## 팀 개발 패키지 변경 확인

저장소 최상위에서 아래 명령을 실행합니다. 특정 단계만 확인할 때는 `check-fixtures --task 5a`처럼 작업 번호를 지정합니다.

```bash
python -m pip install -e ".[test]"
python -m spacewatch3d check-fixtures
python -m unittest discover -s tests -v
```

각 단계는 `TaskRequest(inputs, output_dir, config)`를 받아 자기 출력 manifest의 경로를 반환합니다. 모델은 해당 단계의 실행 함수에서 불러옵니다. 입력은 읽기 전용으로 쓰고 출력은 실행별 경로에 저장합니다. Python·CUDA 요구 사항이 다른 단계는 각자 호환되는 환경에서 실행합니다.

공통 API·스키마를 바꿀 때는 영향을 받는 단계와 변경 내용을 협의하고 규약 문서·예제·테스트를 함께 갱신합니다. 독립 앱은 앱 디렉터리의 실행법과 테스트를 따릅니다. [입출력 규약](docs/contracts.md) · [작업별 패키지](src/spacewatch3d/tasks/) · [AUTO TOUR 360](apps/autotour360/README.md)

## 브랜치와 변경 기록

최신 `main`에서 작업 브랜치를 만들고 한 PR에 서로 관련된 변경을 담습니다. 기존 작업을 가져올 때는 원래 브랜치·커밋과 옮긴 범위를 남깁니다. PR에는 입력 예제, 재현 명령, 실행 환경과 모델 버전, 관측한 결과 및 한계를 적습니다. [기존 브랜치 이관 기록](docs/migration.md)

팀 개발 환경에서 실제 입력·결과·가중치·외부 코드는 각각 [data/](data/), [outputs/](outputs/), [weights/](weights/), [third_party/](third_party/)에서 관리합니다. 공용 저장소에 포함할 결과물은 출처·버전과 재현 또는 접근 방법을 기록합니다. 실험용 패치와 수치는 적용한 시점의 코드와 함께 보존합니다.

기존 병렬 개발 절차와 규약 변경 시 협의 범위, Task별 점검 명령은 [단계별 개발 방법](docs/team-development.md)에 있다.
