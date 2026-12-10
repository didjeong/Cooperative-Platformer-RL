# Cooperative Platformer RL

PICO PARK의 협동 기믹에서 착안해 만든 강화학습 프로젝트입니다. 네 에이전트가 D1 레이저 구간을 건너고, 리프트에 함께 탑승해 하차한 뒤, 4층 탑으로 D2를 넘어 스위치를 밟아 전원 탈출하는 것이 목표입니다. 학습과 평가에는 Python 환경과 CUDA 시뮬레이터를 사용했습니다.

[4인 완주 영상](demo/clear.mp4) · [프로젝트 보고서 PPT](<report/드디어게살버거비법을손에넣었다_프로젝트 보고서.pptx>)

## 4인 전체 맵 플레이

레포를 내려받은 컴퓨터의 프로젝트 루트에서 Python 3.12로 실행합니다.

**Linux / macOS**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m rl_platformer.browser
```

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m rl_platformer.browser
```

게임은 기본 브라우저에서 열립니다. 브라우저가 자동으로 열리지 않으면 터미널에 표시된 주소를 열고, 플레이 중에는 터미널을 켜둡니다. 종료는 터미널에서 `Ctrl+C`입니다.

`1`–`4`로 캐릭터를 선택하고 방향키 또는 `A`, `D`로 이동합니다. `Space`는 점프, `R`은 초기화입니다. 화면 아래 버튼으로도 조작할 수 있습니다.

Pygame 데스크톱 창에서 플레이하려면 위 브라우저 실행 명령의 `-m rl_platformer.browser`를 `-m rl_platformer --room map`으로 바꿉니다.

## 최종 Actor 다운로드

각 파일에 최종 정책의 Actor 가중치와 정책을 불러오는 데 필요한 설정을 담았습니다. Actor 하나당 파라미터는 154,382개이고 파일 크기는 약 0.60 MiB입니다.

| 체크포인트 | 용도 |
| --- | --- |
| [Approach](models/approach.pt) | D1 통과, 팀 집결과 리프트 상승, 하차 후 D2 앞 이동 |
| [Dismount](models/dismount.pt) | 최종 정책의 리프트 하차 |
| [D2 tower](models/d2-tower.pt) | 최종 정책의 D2 탑·점프·완주 |

## 최종 정책 평가 및 시연

훈련과 평가에는 Python 3.12, PyTorch 2.11.0+cu129, `requirements.txt`의 Gymnasium, NumPy, PettingZoo를 사용했습니다. 최종 정책의 4인 스폰 평가는 Linux, NVIDIA GPU, CUDA Toolkit의 `nvcc`가 필요합니다. 프로젝트 루트에서 위 Linux 명령으로 `.venv`를 만들고, 시스템의 GPU와 CUDA에 맞는 PyTorch를 `.venv/bin/python -m pip`로 같은 환경에 설치한 뒤 아래 명령을 실행합니다.

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m rl_platformer.train_d2_sft \
  models/approach.pt models/dismount.pt runs/final-evaluation \
  --evaluate-checkpoint models/d2-tower.pt
```

행동 시드 10301로 원래 스폰에서 100판을 평가합니다. 판당 최대 6,000틱이며, 결과는 `runs/final-evaluation/spawn-evaluation.json`과 `runs/final-evaluation/replay.json`에 저장됩니다. 다시 평가할 때는 새 출력 디렉토리를 지정합니다.

새 평가에서 생성한 대표 에피소드는 MP4로 변환할 수 있습니다. Pygame을 설치하고 `ffmpeg`를 PATH에 추가한 환경에서 실행합니다. [정책으로 행동을 생성하는 코드](rl_platformer/train_d2_sft.py) · [리플레이 렌더링 코드](rl_platformer/replay.py)

```bash
.venv/bin/python -m rl_platformer.replay \
  runs/final-evaluation/replay.json --output replay.mp4
```

## 학습 실행

아래 명령은 최종 구성에 사용한 학습 단계와 체크포인트 입력을 순서대로 연결합니다. 위 평가 절차에서 준비한 Linux·CUDA 환경의 `.venv`를 사용하고, 프로젝트 루트에서 실행합니다. 출력 경로의 `runs/fit-final`은 실행마다 새 이름을 사용합니다. 초반 PPO 결과와 시간제로 저장하는 D2 후보는 실행 환경과 학습 진행에 따라 달라질 수 있습니다. 발표에 사용한 성능을 확인할 때는 위의 저장된 모델 평가 명령을 사용합니다.

### 1. 1인 사전학습과 4인 전이

첫 명령은 100판 평가에서 완주율 90%에 도달하거나 시간 한도를 채우면 종료합니다. 4인 학습은 첫 명령이 만든 체크포인트의 Actor로 초기화하고 Critic과 옵티마이저를 새로 만듭니다.

```bash
run_dir=runs/fit-final
.venv/bin/python -m rl_platformer.train --output "$run_dir/solo" \
  --device cuda --simulator cuda --scenario solo-camera \
  --actor-architecture camera-attention --reward-mode personal-coins \
  --seed 1 --hidden-size 256 --d1-approach-points 20 \
  --envs 8192 --rollout-steps 64 --minibatch-size 8192 --epochs 4 \
  --eval-every-episodes 8192 --eval-episodes 100 --target-clear-rate 0.9 \
  --save-every 10000000 --wall-seconds 43080

.venv/bin/python -m rl_platformer.train --output "$run_dir/team" \
  --device cuda --simulator cuda --scenario team-camera --reward-mode personal-coins \
  --init-actor "$run_dir/solo/latest.pt" --seed 1 --hidden-size 256 \
  --envs 32768 --rollout-steps 64 --minibatch-size 65536 --epochs 4 \
  --eval-every-episodes 32768 --eval-episodes 100 --save-every 10000000 \
  --episodes 1028248
```

발표 실험은 4인 학습 도중 GPU를 옮겨 `--resume`으로 이어갔습니다. 위 예제는 같은 PPO 설정으로 기록된 최종 학습판 수를 목표로 한 번에 실행합니다. 두 명령은 각각 `latest.pt`와 `metrics.jsonl`을 저장합니다. [MAPPO 학습 코드](rl_platformer/train.py)

### 2. 리프트 접근과 하차 학습

4인 MAPPO 체크포인트에서 접근 시연을 만들고 집결과 상승을 학습합니다. 이어서 접근 Actor로 리프트 정상 상태를 모으고, 앞 캐릭터부터 2틱 간격으로 뛰는 하차 시연을 만들어 하차 Actor를 학습합니다. 하차 명령은 재학습 시 PyTorch 결정론 옵션을 사용합니다. [접근 시연 코드](rl_platformer/lift_approach.py) · [하차 시연 코드](rl_platformer/lift_handoff.py) · [시작 배치 계획](scripts/lift-sft/plan.json)

```bash
.venv/bin/python -m rl_platformer.lift_imitation \
  "$run_dir/team/latest.pt" scripts/lift-sft/plan.json "$run_dir/approach" \
  --from-approach --seed 17 --prior-weight 2 --action-balance-power 0.20 --updates 1600

.venv/bin/python -m rl_platformer.reproduce_lift_handoff \
  "$run_dir/approach/actor.pt" "$run_dir/dismount" --deterministic
```

### 3. D2 탑 쌓기와 탈출 학습

접근·하차 Actor로 D2 앞에 집결한 상태를 수집하고, 탑 쌓기부터 탈출까지 성공한 시연으로 D2 Actor를 학습합니다. 8,000회 비교 후 16,000회 체크포인트를 만들고, 그 상태에서 미니배치 시드 24로 최대 5,220초 동안 이어갑니다. 접근·하차를 이미 학습한 상태에서 시작할 경우 아래 변수에 `models/approach.pt`와 `models/dismount.pt`를 지정할 수 있습니다. [D2 시연 코드](rl_platformer/d2_demonstrations.py)

```bash
approach="$run_dir/approach/actor.pt"
dismount="$run_dir/dismount/diagnostic-actor.pt"
.venv/bin/python -m rl_platformer.train_d2_sft "$approach" "$dismount" "$run_dir/d2-8000" \
  --updates 8000
.venv/bin/python -m rl_platformer.train_d2_sft "$approach" "$dismount" "$run_dir/d2-16000" \
  --updates 16000 --compare-to "$run_dir/d2-8000/actor.pt"
.venv/bin/python -m rl_platformer.train_d2_sft "$approach" "$dismount" "$run_dir/d2-final" \
  --continue-from "$run_dir/d2-16000/actor.pt" --wall-seconds 5220 --continuation-seed 24
```

`$run_dir/d2-final/actor.pt`에는 검증으로 고른 후보가 저장됩니다. `local-evaluation.json`은 D2 시작 검증 결과를, `spawn-evaluation.json`은 원래 스폰에서 100판을 실행한 결과를 담습니다. 새 정책을 평가할 때는 최종 정책 평가 명령에 이번에 학습한 Actor 세 개를 전달합니다.

## 코드 구성

`rl_platformer/`에 환경, MAPPO, Actor 구조, 시연 학습, 평가가 있습니다. `scripts/lift-sft/`에는 리프트 SFT 시작 배치와 해당 리플레이가 있습니다.
