# 새 파노라마 영상 61편 (2026-12-31)

바다거북·돌고래·물고기를 비롯해 이전에 없었거나 적었던 테마의 8K 360° 영상(7680×3840, 소리 포함, 끝과 처음이 이어지는 8.5~11.75초)이다. 글에서 그림을 만들고, 그 그림을 움직이게 한 뒤 8K로 키운다. 아래 명령은 저장소에 설명된 모델과 환경이 준비된 서버에서 실행한다.

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1; J=jobs/new_scenes_20261231
env_iris/bin/python scripts/pano_image_iris.py --jobs $J/photos.json                               # 360° 그림
env_flux3/bin/python scripts/photo360_flux2.py $J/outpaint.json out/photo360_new --seeds 1         # 또는 넓은 사진에서 360°로 확장
env_flux3/bin/python scripts/heal_seam.py --pick $J/src.json --out out/pano_iris --deg 24 --seed 2 # 뒤쪽 이음새 정리
env_flux3/bin/python scripts/repair_clip.py picture out/pano_iris/이름_p1.png …                     # 이음새 양쪽의 옅은 색 차이 제거 (그림마다 한 번)
env_flux3/bin/python scripts/pano_video_h3.py --jobs $J/videos.json --fresh_list                   # 움직임과 소리
env_flux3/bin/python scripts/repair_clip.py recorded 이름 …                                         # 수리 기록이 있는 30편만
env_flashvsr/bin/python scripts/pano_upscale.py --jobs $J/videos.json --only 이름,이름               # 8K mp4
```

- `scenes.py`: 장면과 그림 설명. `moves.json`: 그림을 본 뒤에 쓴 움직임 설명. `videos.json`: 둘을 합친 작업 목록이며, `pano_video_h3.py`는 이 파일을 읽는다.
- `--fresh_list`를 주면 영상 한 편이 끝날 때마다 `videos.json`이 바뀌었는지 보고, 바뀌었으면 멈춘다. 다시 실행하면 새 목록으로 이어 간다.
- 표의 시드와 `push`, 수리 내용은 `jobs/film_takes.json`에 있다. 영상이 한 프레임에서 튀는 곳은 `scripts/repair_clip.py jumps 이름`으로 찾아 `melt`, `gap`, `tone`, `end`로 고쳤다.
- `pano_upscale.py --only`는 자동 검사를 통과하지 못한 영상도 처리한다. 자동 검사는 빛이 크게 바뀌는 좋은 영상도 거르므로 눈으로 보고 골라야 한다.

| 이름 | 장면 | 시드 |
|---|---|---|
| `deep_vent_v1` | 심해 열수 분출구 | 9172 |
| `star_dragon_v1` | 태양계를 거느린 별의 용 | 9173 |
| `sea_turtle_v1` | 햇살 산호초의 바다거북 | 10100 |
| `dolphin_pod_v1` | 푸른 바다의 돌고래 떼 | 9101 |
| `fish_vortex_v1` | 정어리 떼의 소용돌이 | 12102 |
| `sea_turtle_v2` | 하얀 모래밭의 바다거북 가족 | 10104 |
| `reef_fish_v1` | 노란 물고기 떼가 도는 산호 언덕 | 9104 |
| `dolphin_pod_v2` | 노을 바다를 달리는 돌고래 | 9155 |
| `clownfish_garden_v1` | 흰동가리가 사는 말미잘 정원 | 10106 |
| `cenote_v1` | 빛기둥이 내리는 세노테 | 9107 |
| `sunken_city_v1` | 바닷속 고대 도시 | 9108 |
| `sunken_city_v2` | 바닷속 용궁 | 9109 |
| `dolphin_pod_v3` | 돌고래 엄마와 아기 | 9110 |
| `fish_vortex_v2` | 전갱이 떼의 거대한 탑 | 9111 |
| `orca_fjord_v1` | 피오르의 범고래 가족 | 9112 |
| `sea_turtle_v3` | 수면으로 오르는 바다거북 | 9113 |
| `reef_fish_v2` | 얕은 석호의 열대어 정원 | 9114 |
| `jurassic_sea_v1` | 수장룡이 헤엄치는 바다 | 9115 |
| `sailing_yacht_v1` | 지중해를 가르는 돛단배 | 9116 |
| `han_river_v1` | 무지개 분수 다리의 밤 | 10117 |
| `korean_palace_v1` | 연못 위 누각의 가을 | 10119 |
| `great_falls_v1` | 이구아수 대폭포 | 9120 |
| `venice_canal_v1` | 노을 지는 물의 도시 | 15122 |
| `iceberg_bay_v1` | 푸른 빙산의 석호 | 10123 |
| `summer_classroom_v1` | 커튼 날리는 여름 교실 | 9124 |
| `night_funfair_v1` | 회전목마와 관람차의 밤 | 13125 |
| `dino_lake_v1` | 목 긴 공룡들의 호수 | 9126 |
| `water_villa_v1` | 에메랄드 바다의 수상 가옥 | 11127 |
| `steppe_yurt_v1` | 초원의 하얀 게르 | 9128 |
| `lighthouse_island_v1` | 노을 파도 속의 등대 | 9129 |
| `fog_bridge_v1` | 안개 바다 위의 붉은 다리 | 9130 |
| `lake_camping_v1` | 호숫가 모닥불 캠핑 | 9131 |
| `sea_cave_v1` | 푸른 바다 동굴 | 9132 |
| `tea_field_v1` | 안개 걷히는 녹차밭 | 9133 |
| `infinity_pool_v1` | 도시 불빛 위의 하늘 수영장 | 9134 |
| `old_rooftop_v1` | 빨래 날리는 옥상의 노을 | 9135 |
| `hill_tram_v1` | 바다가 보이는 언덕 전차길 | 12136 |
| `manta_ray_v1` | 만타가오리의 비행 | 9158 |
| `beluga_bay_v1` | 흰고래 벨루가의 인사 | 10159 |
| `seahorse_garden_v1` | 해마가 사는 해초밭 | 9160 |
| `undersea_bedroom_v1` | 바닷속 유리 침실 | 10161 |
| `elephant_sunset_v1` | 노을 물가의 코끼리 가족 | 10163 |
| `panda_forest_v1` | 대숲의 판다 | 9164 |
| `koi_garden_v1` | 비단잉어 연못 정원 | 10165 |
| `santorini_v1` | 산토리니의 하얀 마을 | 10166 |
| `tulip_windmill_v1` | 튤립밭과 풍차 | 10167 |
| `jungle_treehouse_v1` | 비 내리는 정글 트리하우스 | 9168 |
| `hanok_rain_v1` | 비 오는 한옥 마루 | 9169 |
| `rice_terrace_v1` | 하늘을 담은 계단식 논 | 11170 |
| `puppy_meadow_v1` | 아기 강아지들의 꽃밭 | 10171 |
| `clownfish_garden_v2` | 분홍 말미잘 언덕의 흰동가리 | 9137 |
| `jurassic_sea_v2` | 어룡과 암모나이트의 바다 | 9138 |
| `cenote_v2` | 폭포가 흐르는 세노테 연못 | 9139 |
| `sailing_yacht_v2` | 노을 속의 목조 범선 | 10140 |
| `sea_train_v2` | 바다 위의 작은 기차역 | 12141 |
| `korean_palace_v2` | 봄밤의 고궁과 청사초롱 | 10142 |
| `barley_field_v2` | 황금 들녘의 원두막 | 9143 |
| `great_falls_v2` | 노을빛 폭포 절벽 | 9145 |
| `night_funfair_v2` | 바닷가 놀이공원의 노을 | 9147 |
| `water_villa_v2` | 달빛 아래 수상 가옥 | 9148 |
| `lighthouse_island_v2` | 별밤을 비추는 등대 | 9151 |
