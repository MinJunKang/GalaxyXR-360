# GalaxyXR-360

Galaxy XR(Android XR)에서 보는 **360° 영상·사진 콘텐츠 생성 파이프라인**과 재생 앱 **Calm 360**.
134개 테마(힐링·바다·우주·SF·사막·시골·쥐라기·중세·판타지·도시·동물·축제·장난감과 음식 나라)로 소리가 있는 8K 360° mp4를 만듭니다. 작업 목록은 파노라마 영상 344편, 파노라마 사진 106편입니다.

> 상태: 새 파이프라인(아래 첫 부분)으로 388편을 모두 만들었고 (2026-12-30), 제주 풍력발전기 영상 한 편(`jobs/jeju_wind_night_20261230/`)과 바다거북·돌고래·물고기 등 새 테마의 영상 61편(`jobs/new_scenes_20261231/`)을 더했습니다 (2026-12-31). 처음 파이프라인은 비교용으로 남겨 두었습니다. 처음 파이프라인의 영상 단계(A14B → CubeComposer → SeedVR2 8K)는 샘플만 확인했습니다.

## 파이프라인

### 새 파이프라인: 8K mp4 두 종류 (소리 포함, 끊김 없이 반복)

아래에서 타입 1은 앱의 **파노라마 사진**, 타입 2는 **파노라마 영상**입니다.

| 종류 | 내용 | 규격 |
|---|---|---|
| 타입 1 | 360° 이미지 + 생성된 소리 | 8192×4096, 24fps, HEVC, 소리 60초 반복 |
| 타입 2 | 움직이는 물체가 있는 360° 영상 + 생성된 소리 | 7680×3840, 24fps, 8.5~12.75초, 끝이 처음으로 이어져 끊김 없이 반복, HEVC 100 Mb/s |

| 단계 | 모델 / 처리 | 바꾼 것 | 스크립트 |
|---|---|---|---|
| 장면 | 53개 테마의 새 장면 106개 (`<테마>_p3`, `_p4`)와 추가한 35개 테마의 장면 70개 (`_p1`, `_p2`, 타입 2만) | - | `content/new_scenes.py`, `content/extra_scenes.py`, `scripts/pano_jobs.py` |
| 움직임 설명 | 360° 이미지를 한 장씩 보고 쓴 글 (282편 중 279편. 나머지 3편은 Qwen이 짧은 설명을 늘려 씀). H3는 쓰인 대로 움직이므로 약하게 쓰면 사진처럼 멈추고, 꽃잎·눈·부서지는 파도를 쓰면 눈앞에 얼룩이 생기거나 깜박임 | (새 단계) | `content/moves.py` |
| 360° 이미지: 풍경, 실내, 도시 | iris-360 | FLUX 3 + outpaint LoRA | `scripts/pano_image_iris.py` |
| 360° 이미지: 우주, 물속, 동물, 장난감과 음식 나라 | FLUX 3 klein → FLUX.2 outpaint LoRA (기존 방식) | - | `scripts/flux3_gen.py`, `scripts/photo360_flux2.py` |
| 뒤쪽 이음매 수리 | outpaint LoRA로 만든 사진은 보는 사람 바로 뒤에 세로 이음매가 남음. 그 자리 ±16°를 FLUX.2 klein으로 다시 그림. 그래도 띠가 남던 사진은 `jobs/heal_tries.json`에 적힌 폭과 시드를 씀 | (새 단계) | `scripts/heal_seam.py` |
| 타입 1 8K | Kandinsky ImageSR 2.0 | SeedVR2 ×4 | `scripts/pano_photo8k.py` |
| 타입 1 소리 | LTX-2.3 (60초 고리), CLAP으로 가장 맞는 것 선택 | HunyuanVideo-Foley | `scripts/sound_ltx.py`, `scripts/photo8k_sound.py` |
| 타입 2 영상 + 소리 | MiniMax-H3 33B + Turbo LoRA (8스텝), 360° 이미지 한 장이 첫 프레임이자 마지막 프레임, 가로와 시간 모두 고리. 몇 프레임 사이에 밝기가 뛰면 고르게 하고, 장면이 바뀌거나 거의 안 움직이거나 깜박이면 다른 시드로 다시 | Wan2.2 + CubeComposer + RIFE + Foley | `scripts/pano_video_h3.py` |
| 타입 2 고르기와 수리 | 자동 검사는 돛, 군중, 눈처럼 빠르게 움직이는 좋은 영상도 많이 떨어뜨리므로 마지막은 눈으로 고름. 예전 시도가 더 나으면 되살리고, 작은 결함(깜박이는 창, 튀는 물결, 날아가는 얼룩)은 다시 만들지 않고 그 자리만 고침 | (새 단계) | `scripts/look_clip.py`, `scripts/restore_take.py`, `scripts/repair_clip.py` |
| 타입 2 8K | 몇 프레임(최대 8)만 나타나는 크고 흐린 얼룩을 지우고(또렷하게 움직이는 작은 물체는 남김, `--spot-policy tracked`) 밝기 변화를 고르게 함. 끝과 처음이 만나는 곳은 튀지 않게 잇고, 그 앞뒤에서 멈춰 있던 움직임은 보통 속도로 줄이고, 소리도 이어지게 함. 그다음 FlashVSR+ (turbo), 세로 띠 4개, CLAP 소리 검사, 인코딩 | SeedVR2 | `scripts/pano_upscale.py`, `scripts/post_video.py` |
| 타입 2 소리 교체 | H3의 소리가 장면과 맞지 않는 영상(CLAP 0.25 미만)만 LTX-2.3으로 다시 만들어 더 맞는 쪽을 씀 | (새 단계) | `scripts/resound.py` |

#### 설치 (한 번)

스크립트의 경로가 `/workspace/code/pano_xr`로 고정되어 있으니 이 저장소를 그 자리에 두거나 심볼릭 링크를 겁니다. `ffmpeg`(libx265), `uv`, conda, `nvcc`, `python3`의 `huggingface_hub`가 필요합니다. conda가 `/opt/conda`가 아니면 `export CONDA=<conda 실행 파일>`, 가중치를 받을 때는 약관에 동의한 계정의 `HF_TOKEN`이 필요합니다.

```
bash setup/setup_flux3.sh;    bash setup/download_flux3.sh; bash setup/download_f2k9.sh      # FLUX. H3, LTX-2.3, Kandinsky도 이 환경(env_flux3)에서 실행
bash setup/setup_foley.sh;    bash setup/download_foley.sh                                  # CLAP 소리 검사 (env_foley)
bash setup/setup_upgrade.sh;  bash setup/download_upgrade.sh                                # 새 모델 (약 300 GB)
```

#### 실행

```
export CUDA_VISIBLE_DEVICES=0
env_flux3/bin/python scripts/pano_jobs.py                                    # 장면 → jobs/pano_photos.json, jobs/pano_videos.json (결과가 이미 들어 있음)

# 1. 새 360° 이미지 177장 → out/pano_iris
env_flux3/bin/python scripts/flux3_gen.py generate jobs/photo_src_r5_captions.json out/photo_src_r5          # 우주, 물속, 동물 25장: 정면 이미지
env_flux3/bin/python scripts/photo360_flux2.py jobs/photo360_r5_jobs.json out/photo360_r5                    #   360°로 펼치기, 장면마다 두 장
env_flux3/bin/python scripts/heal_seam.py --pick jobs/photo360_r5_selection.json --out out/pano_iris         #   고른 한 장의 이음매 수리
env_flux3/bin/python scripts/flux3_gen.py generate jobs/photo_src_r6_captions.json out/photo_src_r6          # 추가한 테마의 동물, 물속, 장난감과 음식 나라 43장과 다시 만든 태양계 1장: 같은 방법
env_flux3/bin/python scripts/photo360_flux2.py jobs/photo360_r6_jobs.json out/photo360_r6
env_flux3/bin/python scripts/heal_seam.py --pick jobs/photo360_r6_selection.json --out out/pano_iris         #   여기까지 끝난 다음에 아래로
env_iris/bin/python scripts/pano_image_iris.py                                                               # 나머지 81장
env_iris/bin/python scripts/pano_image_iris.py --jobs jobs/extra_photos.json                                 # 추가한 테마의 나머지 27장

# 2. 처음 파이프라인으로 만든 사진 106장(out/drive_photos/<이름>.png)의 이음매 수리 → out/pano_joined. 이 사진은 저장소에 없음(아래 설명). 없으면 건너뛰고, 타입 2는 177편(_v3, _v4 106편, 추가한 테마 70편, solar_system_v1)만 만들어짐
env_flux3/bin/python scripts/heal_seam.py

# 3. 8K mp4. 멈췄다 다시 시작해도 되고, 끝난 것은 건너뜀. 뒤에 이름을 쉼표로 붙이면 그 장면만
scripts/run_photos.sh 0                                                      # 타입 1 → out/mp4/photo/<테마>_p3.mp4, _p4.mp4
scripts/run_videos.sh 0 0/2 &  scripts/run_videos.sh 1 1/2 &                 # 타입 2 → out/mp4/video/<테마>_v1.mp4 … _v4.mp4 (_v1, _v2는 2번, _v3, _v4는 1번 이미지에서 시작. 추가한 테마의 _v1, _v2와 solar_system_v1은 1번 이미지)
env_flux3/bin/python scripts/resound.py                                      # 영상이 끝난 다음, 소리가 맞지 않는 것만 교체
```

- `out/drive_photos/`에는 이미 만들어 둔 `<테마>_p1.png`, `_p2.png`를 넣습니다 (8192×4096, 2048×1024 모두 됨). 처음부터 만들려면 `flux3_gen.py generate`로 `jobs/photo_src_captions.json`, `_r2_`, `_r3_`를 `out/photo_src`, `out/photo_src_r2`, `out/photo_src_r3`에 만들고, `photo360_flux2.py jobs/photo360_jobs.json out/photo360`이 장면마다 만든 두 장(`__s0`, `__s1`) 중 하나를 골라 넣습니다. 우리가 어느 장을 골랐는지는 기록이 없어 _v1, _v2는 똑같은 사진에서 시작하지 않을 수 있습니다.
- 타입 2는 GPU 한 장에서 H3(93 GB)와 8K 업샘플링(40 GB)이 동시에 돌아 140 GB급 GPU(H200)가 필요하고, 한 편에 약 18분, 시드를 바꿔 다시 만드는 장면은 30분에서 1시간 남짓 걸립니다. GPU가 여러 장이면 같은 목록을 나눠 만듭니다(`scripts/take_job.py`).
- 시드를 바꿔 가며 세 번 만들어도 검사를 통과하지 못한 장면은 mp4가 나오지 않고, `logs/videos_gpu*.txt`(가장 늦게 끝난 GPU의 기록) 끝에 `REFUSED <이름>`으로 남습니다. 이때는 눈으로 고릅니다. 처음 올린 282편 가운데 자동 검사를 통과한 것은 189편이고, 나머지 93편은 이렇게 골랐습니다.
  1. `scripts/look_clip.py strip 그림.jpg <이름> out/pano_h3/tries/<이름>_*.mp4`로 지금 필름과 예전 시도를 나란히 봅니다 (`jump`, `sharp`는 수치, `worst`는 가장 튀는 자리).
  2. 지금 필름이 괜찮으면 `out/pano_h3/<이름>.json`의 `"ok"`를 `true`로 바꾸고, 예전 시도가 더 나으면 `scripts/restore_take.py <이름>:<시드>`로 되살립니다.
  3. 한 자리만 나쁘면 `scripts/repair_clip.py`로 그 자리만 고칩니다. 둘 다 아니면 json을 지우고 `pano_video_h3.py --only <이름> --seed_add 6000`으로 다시 만듭니다.
  4. `run_videos.sh`를 한 번 더 돌립니다. 이미 8K로 나온 것은 `out/mp4/video/<이름>.*`를 먼저 치웁니다.
- 움직임 설명은 화면의 큰 면 하나가 크게 움직이는 문장으로 시작하는 것이 가장 잘 됩니다 (예: "Great clouds sail quickly over the whole sky…").
- `jobs/film_takes.json`에 올린 343편(제주 영상 제외)의 실제 시드, `push`, 작업 목록과 다른 움직임·소리 설명, 소리 교체 여부, 수리 내용이 있습니다. 수리한 50편은 `scripts/repair_clip.py recorded <이름>`이 같은 수리를 차례로 다시 합니다. 일찍 만든 94편(`"text": "before_v3"`)은 지금과 조금 다른 프롬프트로 만들었습니다.
- 난수 시드는 작업 목록에 들어 있고, 다시 만든 장면의 시드는 `jobs/film_takes.json`에 있습니다. 라이브러리 버전이나 GPU가 다르면 결과가 조금 다를 수 있습니다.
- `scripts/pano_video_ltx.py`는 LTX-2.3만으로 타입 2를 만드는 다른 방법입니다. 움직임이 H3보다 작아서 쓰지 않지만, 소리 생성과 H3 스크립트가 이 파일의 함수를 씁니다.
- 헤드셋에 넣을 폴더: `env_flux3/bin/python scripts/build_content.py` → `deliver/content/`

아래 두 표는 처음 파이프라인입니다. 스크립트는 그대로 있지만 CubeComposer, SeedVR2, Practical-RIFE(RIFE 4.25), Real-ESRGAN x2plus의 코드와 가중치는 위 설치에 들어 있지 않아 따로 받아야 합니다 (CubeComposer 환경은 `setup/setup_env2.sh`).

### 360° 영상 (7680×3840, 30fps, HEVC, 소리 포함)

| 단계 | 모델 / 처리 | 스크립트 |
|---|---|---|
| 1. 첫 이미지 | FLUX 3 Image Klein (distilled), 2048×1152, 수평·정면·왜곡 없는 90° 시야 | `scripts/flux3_gen.py` |
| 2. 원본 영상 | Wan2.2 I2V A14B, 1280×720, 16fps, 81프레임 구간 2개를 이어 10초, 40스텝 | `scripts/pers_gen_a14b.py` |
| 3. 360° 변환 | CubeComposer (3K/4K), **30스텝 이상**, 프레임 수는 window 길이의 배수 | `scripts/cube_custom.py` |
| 4. 8K 업샘플링 | SeedVR2 (360° 좌우 이어 붙이기) | `scripts/seedvr_pano.py` |
| 5. 30fps + 반복 | RIFE 4.25 보간, 끝↔처음 크로스페이드 | `scripts/post_video.py` |
| 6. 소리 | HunyuanVideo-Foley (장면별 텍스트 + 금지 소리), CLAP 자동 검사 후 재생성 | `scripts/run_foley.py`, `scripts/clap_check.py` |
| 7. 인코딩 | HEVC Main, High tier L6.0, 100 Mb/s(최대 150), Spherical Video V1 메타데이터 | `scripts/post_video.py` |

### 360° 사진 (8192×4096, GPano JPEG + 반복 환경음)

| 단계 | 모델 / 처리 | 스크립트 |
|---|---|---|
| 1. 정면 원본 | FLUX 3 Image Klein | `scripts/flux3_gen.py` |
| 2. 360° 펼치기 | FLUX.2 klein base 9B + 360 ERP outpaint LoRA, 2048×1024 | `scripts/photo360_flux2.py` |
| 3. 8K 업샘플링 | SeedVR2 ×4 | `scripts/seedvr_pano.py` |
| 4. 소리 | HunyuanVideo-Foley, 사진별 소리 설명 + CLAP 검사, 끊김 없는 반복 | `scripts/photo_audio.py` |
| 미리보기 | 8K 사진 + 소리 → 360° HEVC 정지 영상 | `scripts/photo8k_sound.py` |

## 폴더

```
content/   새 장면 (new_scenes.py, extra_scenes.py), 사진별 움직임 (moves.py, photo_motions.py), 처음 테마·프롬프트 (themes*.py), 검수 반영본 (video_r*.py, photo_r*.py), 소리 설명 (sounds.py, photo_sounds.py)
jobs/      생성 작업 목록 (pano_photos.json, pano_videos.json, 처음 것은 videos_v2.json, photo360_jobs.json)과 검수로 확정된 선택 (*_selection.json, *_captions.json), 올린 영상의 시드와 수리 기록 (film_takes.json)
scripts/   파이프라인 스크립트
tests/     얼룩 제거와 프롬프트 규칙 시험: CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 env_flashvsr/bin/python -m unittest discover -s tests -p test_video_detail_policy.py
docs/      작은 움직임과 흐림을 조사한 기록 (2026-12-26)
setup/     환경 설치·모델 다운로드 스크립트 (경로는 개발 서버 기준)
app/       Galaxy XR 재생 앱 Calm 360 (Kotlin, Jetpack XR SceneCore 1.0.0, Media3)
```

## 앱 Calm 360

- 360° 영상·사진을 SceneCore `SurfaceEntity` 구(sphere)에 띄워 Full Space에서 재생합니다.
- ✋ 손으로 보는 방향 조절: 360° 화면이나 제어판 패드를 집고 어느 방향(대각선 포함)으로든 끌면 그 방향으로 회전(쿼터니언 자유 회전), 30° 회전, 정면 복귀, 수평 맞추기 / 수평 유지.
- 목록은 **파노라마 영상**과 **파노라마 사진**으로 나뉩니다. 왼쪽 칸에서 종류와 장르의 체크를 해제하면 목록에서 빠지고, 다시 켜도 그대로 기억합니다. 소리를 넣은 사진은 mp4지만(`<테마>_pN.mp4`) 사진으로, 움직이는 것(`<테마>_vN.mp4`)은 영상으로 나눕니다.
- 🔂 한 편 반복 / 🔁 전체 반복(30초·1분·3분·5분 간격) / ▶ 전체 연속 재생(체크된 것만).
- 콘텐츠는 APK에 넣지 않습니다. 앱이 세 곳을 찾아 합칩니다:
  1. 헤드셋에서 내려받은 파일(Download 등): 사진·동영상·오디오 접근 허용 후 MediaStore로 찾고, 가로:세로 2:1인 360° 사진·영상만 목록에 올립니다.
  2. `📂 폴더 추가`로 고른 폴더(하위 폴더 포함, 권한 유지).
  3. 예전 방식인 `adb push` 폴더 `/sdcard/Android/media/com.panocalm.xr/content/` + `manifest.json`.
- 사진의 소리는 같은 이름의 오디오 파일입니다 (`forest_morning_p1.jpg` + `forest_morning_p1.m4a`). 파일 이름 앞부분으로 테마 이름과 분류를 붙입니다.
- 빌드: `cd app && gradle assembleRelease` (compileSdk 36, AGP 8.10.1, JDK 17). `local.properties`의 `sdk.dir`은 직접 지정하세요.

## 외부 코드와 모델

이 저장소에는 모델 가중치와 외부 저장소 코드가 들어 있지 않습니다. 아래를 각자 받아 쓰고, **각 라이선스를 확인하세요** (일부는 비상업 전용입니다).

| 구성 요소 | 출처 | 라이선스 (확인한 것) |
|---|---|---|
| FLUX 3 Image Klein | black-forest-labs/flux-3-image-klein | FLUX Kommunity License (비상업 기준, 조건부 예외) |
| FLUX.2 klein base 9B | black-forest-labs/FLUX.2-klein-base-9B | FLUX Non-Commercial License |
| 360 ERP outpaint LoRA | nomadoor/flux-2-klein-9B-360-erp-outpaint-lora | FLUX Non-Commercial License v2.1 |
| Wan2.2 I2V A14B | Wan-AI/Wan2.2-I2V-A14B | 모델 카드 확인 |
| CubeComposer | TencentARC/CubeComposer (GitHub, HF) | License Terms of CubeComposer (EU 사용 불가 명시) |
| SeedVR2 | ByteDance-Seed/SeedVR2, numz/ComfyUI-SeedVR2_VideoUpscaler | Apache-2.0 |
| HunyuanVideo-Foley | tencent/HunyuanVideo-Foley | Tencent Hunyuan Community License (**EU, 영국, 한국에는 적용되지 않음**) |
| CLAP | laion/larger_clap_general | 모델 카드 확인 |
| RIFE 4.25 | hzwer/Practical-RIFE | 저장소 확인 |
| iris-360 | speridlabs/iris-360 | 비상업 전용 (자체 라이선스 + FLUX Non-Commercial License v2.1), AI 생성 표시 필요 |
| Kandinsky ImageSR 2.0 | kandinskylab/kandinsky-image-sr | MIT |
| LTX-2.3 | Lightricks/LTX-2.3 | LTX-2 Community License (연 매출 1,000만 달러 미만 무료, AI 생성 표시) |
| MiniMax-H3 | MiniMaxAI/MiniMax-H3 | Community License: **EU, 영국, 한국, 미국 제외**, 별도 허가 필요. 상업 제품은 화면에 "MiniMax H3" 표시 |
| H3 Turbo LoRA | lightx2v/Minimax-h3-Turbo | MiniMax-H3와 같음 |
| FlashVSR+ | OpenImagingLab/FlashVSR_Plus (GitHub), ruchangyao/FlashVSR_plus (HF) | Apache-2.0 |
| Spatial Media Metadata | google/spatial-media | 저장소 확인 |

`scripts/cube_custom.py`는 CubeComposer를 공식 테스트셋이 아닌 **임의의 원근 영상**에 쓰기 위한 실행기입니다. 공식 `remap_perspective_to_equirectangular`의 마스크가 이 용도에서는 전체를 1로 돌려주어서, 학습 때와 같은 방식(equi2pers 샘플 마스크 + blur 31/σ1 + 0.05 임계값)으로 마스크를 만들고, 고정 카메라용 샘플링 그리드를 GPU에서 한 번만 계산합니다.

## 참고한 기기 사양

Galaxy XR 디스플레이는 한쪽 눈 3552×3840, 가로 시야각 약 109°입니다. 360° 콘텐츠를 패널 선명도에 맞추려면 가로 약 12K가 필요하고, 8K(7680/8192)는 약 21–23 px/°입니다.
