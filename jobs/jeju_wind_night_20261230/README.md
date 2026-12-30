# 제주 풍력발전기 밤바다

사진의 파란 조명을 참고한 텍스트 장면으로 360° 파노라마와 영상·바람·파도 소리를 생성한다. 사진 자체를 모델의 이미지 입력으로 사용하지는 않는다. 아래 명령은 저장소에 설명된 모델과 환경이 준비된 서버에서 실행한다.

```bash
export CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
env_iris/bin/python scripts/pano_image_iris.py --jobs jobs/jeju_wind_night_20261230/photos.json --no_enhance
env_flux3/bin/python scripts/pano_video_h3.py --jobs jobs/jeju_wind_night_20261230/videos.json
env_flashvsr/bin/python scripts/pano_upscale.py --jobs jobs/jeju_wind_night_20261230/videos.json --only jeju_wind_night_v1
```

최종 명령의 `--only`는 자동 검사를 통과하지 않은 결과도 처리한다. 이 경우 생성 JSON의 `ok`와 실제 결과를 확인해야 한다. 생성 프롬프트는 터빈 회전을 요청하지만 모델이 이를 정확히 구현한다고 보장하지 않는다.

날개 흐림을 줄이는 비교 후보는 별도 출력으로 생성한다. 시드와 모션 지시, motion push가 기본 후보와 다르므로 결과는 직접 비교해야 한다.

```bash
env_flux3/bin/python scripts/pano_video_h3.py --jobs jobs/jeju_wind_night_20261230/videos_sharp.json --out out/jeju_wind_night_sharp --seed_add 1000
```

두 번째 병렬 비교는 같은 명령의 출력 경로를 `out/jeju_wind_night_sharp_b`, `--seed_add`를 `7000`으로 바꾼다. 선택된 시드는 결과 JSON에 저장된다.

첫 원본의 움직임 보존 비교본은 별도 경로에 저장한다. 얼룩 제거를 끄기 때문에 흐린 잡음도 남을 수 있다.

```bash
env_flashvsr/bin/python scripts/pano_upscale.py --jobs jobs/jeju_wind_night_20261230/videos.json --only jeju_wind_night_v1 --out out/jeju_wind_night_sr2 --spot-policy off --temporal-compression 2
```
