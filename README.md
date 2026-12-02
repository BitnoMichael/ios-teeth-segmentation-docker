# CrossTooth_CVPR2025 — Docker-образ для HF Jobs

Репозиторий для сборки образа, в котором работает инференс модели
**"3D Dental Model Segmentation with Geometrical Boundary Preserving"** (CVPR 2025)
из [XiShuFan/CrossTooth_CVPR2025](https://github.com/XiShuFan/CrossTooth_CVPR2025).

Образ собирается в GitHub Actions и публикуется в **Docker Hub**, дальше его можно
запускать как **Hugging Face Job** на GPU (`hf jobs run --flavor t4-small ...`).

---

## Что внутри образа

| Компонент | Версия | Комментарий |
|---|---|---|
| OS | Ubuntu 20.04 | как рекомендует upstream |
| Python | 3.8 | из requirements.txt upstream |
| PyTorch | 1.13.1+cu117 | ровно как в upstream `requirements.txt` |
| torchvision | 0.14.1+cu117 | нужен `dataset/data.py` (transforms) |
| CUDA runtime | 11.7.1 | базовый образ `nvidia/cuda` |
| pointops | из POSTECH-CVLab/point-transformer | собрано из исходников, см. ниже |
| vedo / VTK | 2023.4.4 / 9.2.6 | чтение PLY-сканов |
| numpy / einops | 1.23.5 / 0.6.1 | |
| веса | `models/PTv1/point_best_model.pth` | уже лежат в репозитории модели |

Тяжёлые тренировочные зависимости upstream (`spconv`, `flash-attn`, `torch-points3d`,
`open3d`, `pymeshlab`, `wandb`) **не ставятся** — для `predict.py` они не нужны.

## Главная сложность: pointops

В репозитории модели **нет** зависимости `pointops`, на которую завязана сеть:

```python
from models.PointTransformer.libs.pointops.functions import pointops
```

`pointops` — это CUDA-расширение (KNN-query, farthest point sampling, grouping,
interpolation) из [POSTECH-CVLab/point-transformer](https://github.com/POSTECH-CVLab/point-transformer).
Сборщик образа делает это сам:

1. клонирует point-transformer на зафиксированном коммите
   (`10d43ab5…`, там лежат `lib/pointops/{setup.py,src}` — сами CUDA-ядра);
2. компилирует `lib/pointops` в wheel (`pip wheel . --no-deps --no-build-isolation`)
   в builder-стадии с `nvcc` из `nvidia/cuda:*-devel`;
3. ставит собранное расширение (`pointops_cuda`) в рантайм-стадию;
4. подкладывает свою python-обёртку в `models/PointTransformer/libs/pointops/functions/pointops.py`
   — путь, который ожидает модель.

Сборка `pointops` занимает ~5–10 минут.

### Важная деталь про API pointops

Оригинальный репозиторий `POSTECH-CVLab/pointops` (из которого в
point-transformer когда-то был submodule) **больше не доступен**, а в текущем
`point-transformer` python-API обёртки отличается от того, на котором написана
модель CrossTooth:

| | upstream point-transformer | CrossTooth (нужно) |
|---|---|---|
| `queryandgroup(...)` | возвращает только `grouped` | возвращает кортеж `(grouped, idx)` |

Модель использует именно второй вариант:

```python
x_k, idx = pointops.queryandgroup(feat=x_k, xyz=p, ..., use_xyz=True, idx=None)
x_v, _    = pointops.queryandgroup(feat=x_v, xyz=p, ..., use_xyz=False, idx=idx)
```

Поэтому в образе лежит **собственная обёртка** (`vendor/pointops/`): это копия
upstream-файла, в которой (а) `queryandgroup` возвращает кортеж `(grouped, idx)`
и (б) временные тензоры создаются на устройстве входных данных, а не через
`torch.cuda.FloatTensor`. CUDA-ядра при этом — оригинальные, из point-transformer,
то есть на GPU числа не меняются.

### Поддерживаемые GPU

`TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6"` — то есть:

| GPU | sm | HF flavor | Работает |
|---|---|---|---|
| Tesla T4 | 7.5 | `t4-small`, `t4-medium` | ✅ |
| A10G | 8.6 | `a10g-small` | ✅ |
| A100 | 8.0 | `a100-large` | ✅ |
| L4 / L40S | 8.9 | `l4x1` | ❌ CUDA 11.7 не знает sm_89 |

Для L4 нужен форк с `cu118`/`cu124` — параметры вынесены в `configs/versions.env`
и `Dockerfile` (`--build-arg`), но сам вариант `cu118` не собирался и не тестировался.

## Быстрый старт

### 1. Сборка и публикация образа

```bash
git clone <this-repo> && cd crosstooth-docker
cp .env.example .env        # вписать DOCKERHUB_USERNAME (нужен только для Docker Hub)
```

Пуш в `main` (или тег `v*`) запускает workflow `.github/workflows/docker-publish.yml`.
Workflow публикует образ **в `ghcr.io` без каких-либо secrets** — используется
автоматический `GITHUB_TOKEN`:

```
ghcr.io/<owner>/crosstooth-cvpr2025:<tag>   # + тег с SHA коммита и :latest
```

Если в репозитории заведены secrets `DOCKERHUB_USERNAME` / `DOCKERHUB_TOKEN`,
образ дополнительно пушится в Docker Hub (`docker.io/<user>/crosstooth-cvpr2025`).
На PR workflow только собирает образ, не пуша.

> Образ в реестре должен быть **public** — HF Jobs тянет его анонимно.

Собрать локально:

```bash
./scripts/build_local.sh          # или make build
```

### 2. Запуск локально

```bash
docker run --gpus all -v "$PWD/data:/data" \
  ghcr.io/<owner>/crosstooth-cvpr2025:latest \
  --case /data/scan.ply --save_path /data/mask.ply
```

Если скана нет — образ приедет с примером `YBSESUN6_upper.ply`, и можно просто
запустить без аргументов:

```bash
docker run --gpus all ghcr.io/<owner>/crosstooth-cvpr2025:latest
```

### 3. Запуск как Hugging Face Job

```bash
pip install -U huggingface_hub
hf auth login

hf jobs run \
  --name crosstooth-demo \
  --flavor t4-small \
  --timeout 30h \
  --secrets HF_TOKEN \
  ghcr.io/<owner>/crosstooth-cvpr2025:latest -- \
  --case /data/scan.ply --save_path /data/mask.ply
```

или через helper-скрипт:

```bash
DOCKERHUB_USERNAME=<user> ./scripts/hf_job_run.sh t4-small
```

Файл результата остаётся внутри контейнера. Чтобы забрать его наружу, положите
вход/выход на persistent storage HF и смонтируйте его в джобу
(`--volume hf://buckets/<user>/<bucket>:/app/checkpoints`), либо пусть образ сам
зальёт маску в датасет-репозиторий (переменные `HF_UPLOAD_REPO` и `HF_TOKEN`).

### 4. Один скрипт: сканы → job → маски

`scripts/hf_job_submit.sh` делает весь цикл сам: создаёт HF-бакет, заливает в него
сканы, запускает job с этим бакетом, смонтированным в `/data`, ждёт завершения
и складывает маски локально.

```bash
./scripts/hf_job_submit.sh scan_upper.stl scan_lower.stl       # t4-small, ./masks
FLAVOR=a10g-small OUT_DIR=./masks ./scripts/hf_job_submit.sh scans/*.stl
WAIT=0 ./scripts/hf_job_submit.sh scan.stl                     # только запустить
```

Внутри контейнера это выглядит так:

```
/data/in/<scan>.stl   -> децимация до 16k граней -> predict.py
/data/out/<scan>_mask.ply   (маска на вершинах исходного скана)
```

Настройки — переменными окружения: `HF_BUCKET`, `HF_NAMESPACE`, `IMAGE`,
`FLAVOR`, `TIMEOUT`, `DECIMATE_FACES`, `MASK_REPROJECT`, `OUT_DIR`, `WAIT`.
Повторный запуск идемпотентен: уже готовые маски в бакете образ пропускает
(`skip (exists)`), так что прерванную пачку можно просто перезапустить.

### 5. Проверка образа

```bash
docker run --gpus all docker.io/<user>/crosstooth-cvpr2025:latest selftest
```

`selftest` проверяет импорты, `pointops` и делает один forward pass сети.

## Проверка без Docker (CPU)

`tests/smoke_test.sh` гоняет настоящий `predict.py` на CPU-фолбэке pointops —
это же используется в `make test`:

```bash
PYTHON=python3 ./tests/smoke_test.sh          # 16k точек по умолчанию
PYTHON=python3 NUM_POINTS=4096 ./tests/smoke_test.sh   # быстрее
```

Скрипт скачивает зафиксированные исходники, применяет патчи и проверяет, что
маска реально построилась. Дополнительно можно сверить её с эталонной маской,
которая лежит в репозитории модели (`YBSESUN6_upper_mask.ply` — это ровно
вывод `predict.py` для приложенного скана):

```bash
python tests/compare_masks.py build/out/YBSESUN6_upper_mask.ply \
                              build/crosstooth/YBSESUN6_upper_mask.ply
```

Фактический результат локального прогона (CPU-фолбэк, 16000 точек):

```
[compare] ours:      15999 faces, 14 distinct colours
[compare] reference: 15999 faces, 14 distinct colours
[compare] colour overlap: 0.998   total variation: 0.002
[compare] distinct colours only in ours: 0
```

То есть CPU-фолбэк воспроизводит результат эталона (расхождение ~0.2% — из-за
незафиксированной перестановки точек в `predict.py`).

## Структура репозитория

```
Dockerfile                       multi-stage: builder (nvcc + pointops) -> runtime
requirements-inference.txt       только рантайм-зависимости (без spconv/flash-attn)
configs/versions.env             все версии и зафиксированные коммиты (single source of truth)
vendor/pointops/                 device-aware python-обёртка pointops (см. ниже)
cpu_backend/pointops_cuda.py     чистый PyTorch-фолбэк pointops (CPU)
docker/entrypoint.sh             точка входа: --case / --save_path / --backend
docker/selftest.sh               проверка образа
scripts/build_local.sh           локальная сборка
scripts/run_local.sh             локальный запуск
scripts/fetch_sources.sh         скачать зафиксированные исходники в ./build
scripts/patch_model.py           единичный патч upstream (device-aware offset)
scripts/hf_job_run.sh            запуск HF Job (низкоуровневый)
scripts/hf_job_submit.sh         сканы -> бакет -> job -> маски (весь цикл)
scripts/reproject_mask.py        маска с упрощённого меша -> на исходный скан
scripts/upload_result.py         выгрузка маски в датасет-репозиторий Hub
tests/smoke_test.sh              end-to-end тест без Docker (CPU-фолбэк)
tests/compare_masks.py           сверка маски с эталоном из репозитория модели
```

## Где берутся веса

В образ **вшиты** веса из репозитория модели: Dockerfile клонирует CrossTooth
на зафиксированном коммите `a637a9d3…`, и `models/PTv1/point_best_model.pth`
(26 МБ) едет вместе с образом. В рантайме ничего не докачивается.

Если веса лежат в HF-бакете и подключаются монтированием, entrypoint сам найдёт
их — порядок приоритета:

1. `--pretrain_model_path` / переменная `CKPT_PATH`;
2. каталог `$CKPT_DIR` (по умолчанию `/app/checkpoints`) — туда обычно
   монтируется бакет: `--volume hf://buckets/<user>/<bucket>:/app/checkpoints`;
   берётся первый найденный `*.pth` / `*.pt` / `*.ckpt` (глубина до 3);
3. вшитая копия `/app/models/PTv1/point_best_model.pth` — фолбэк.

Аналогично с датасетом: каталог скана задаётся через `--case` (файл или
каталог — тогда включается batch-режим, все `*.ply` обрабатываются подряд,
готовые маски пропускаются) или через `DATASET_DIR` (по умолчанию
`/app/Dataset_900`).

```bash
hf jobs run --flavor t4-small --timeout 30h --secrets HF_TOKEN \
  --volume hf://datasets/<user>/<dataset>:/app/Dataset_900 \
  --volume hf://buckets/<user>/<checkpoints>:/app/checkpoints \
  ghcr.io/<owner>/crosstooth-cvpr2025:latest \
  --case /app/Dataset_900 --save_path /app/checkpoints/masks
```

## Децимация: 16 000 граней и обратное проецирование маски

`predict.py` строит по одной точке на **грань** и берёт только первые
`--num_points` (16 000) строк сетки: `ToothData.__getitem__` перемешивает
`np.arange(num_points)`, то есть случайный порядок первых 16 000 граней файла.
Поэтому реальный скан на 200–400k граней нельзя подавать как есть — сеть видит
угол модели, а всё остальное возвращается фоном (класс 0). 16 000 — это
**жёсткий потолок** сети: больше граней молча игнорируется, меньше —
добивается нулями.

Раньше скан приводился к 16 000 граней **случайной выборкой граней**. Такие
грани не образуют поверхность: сеть видит дырки и изолированные треугольники,
соседние грани одного зуба получают разные классы, и маска получается
«крапчатой» — ровно то, из-за чего контуры зубов рвались и расползались.

Теперь используется **квадрическая децимация** (edge collapse с
квадрической метрикой, `fast_simplification`): получается настоящий меш на
16k граней — связный, равномерный по размеру треугольников, с минимальным
отклонением от исходной поверхности (`scripts/stl_to_ply.py --decimate`).

Так как маска предсказывается на упрощённом меше, её вершины — **не** вершины
исходного скана. `scripts/reproject_mask.py` переносит цвета граней обратно:
строит KD-дерево по центрам 16 000 граней маски и красит каждую грань
исходного скана цветом ближайшей размеченной грани. На выходе — PLY с
вершинами и гранями **исходного** скана и цветами по граням (тот формат,
который ждут вьюеры, в том числе WL3dViewer: матчинг вершин по позиции).

Проверено на реальном скане (нижняя челюсть, 233 406 граней):

```
[stl_to_ply] 118447 vertices, 233406 faces
[stl_to_ply] decimate pass 1: 233406 -> 15999 faces
[stl_to_ply] decimated -> 8137 vertices, 15995 faces
[stl_to_ply] wrote ... in 2.4s
[reproject] mask faces: 16000 (17 colours)
[reproject] scan faces: 233406 (distance to the nearest labelled mask face: mean 0.213 mm, max 1.282 mm)
```

Отключить проецирование (оставить маску на упрощённом меше) — `--no-reproject`
или `MASK_REPROJECT=0`; отключить децимацию — `--decimate 0`. Старое поведение
(случайная выборка граней) осталось только для отладки:
`stl_to_ply.py --method random`.

## Что изменено относительно upstream

Модель и веса — **без изменений**. Правки минимальные и только для того, чтобы
образ собирался и запускался:

1. **`scripts/patch_model.py`** — в `models/PTv1/point_transformer_seg.py` строка
   `n_o = torch.cuda.IntTensor(n_o)` заменена на
   `n_o = torch.tensor(n_o, dtype=torch.int32, device=o.device)`.
   На GPU поведение идентично, но сеть больше не жёстко привязана к CUDA.
2. **`vendor/pointops/functions/pointops.py`** — python-обёртка pointops:
   (а) `queryandgroup` возвращает кортеж `(grouped, idx)`, как ожидает модель
   CrossTooth (в актуальном point-transformer обёртка возвращает только `grouped`);
   (б) временные тензоры создаются на устройстве входных данных, а не через
   `torch.cuda.FloatTensor`. На GPU числа те же; побочный эффект — возможность
   запустить сеть на CPU.
3. **`cpu_backend/pointops_cuda.py`** — реализация API `pointops_cuda` на чистом
   PyTorch (те же сигнатуры и семантика, что у CUDA-ядра: квадратные евклидовы
   расстояния, соседи по возрастанию, classic FPS). Используется только при
   `POINT_OPS_BACKEND=cpu`.

## CPU-фолбэк

Нужен, чтобы прогонять пайплайн без GPU (в том числе в CI на CPU-flavor):

```bash
docker run -e POINT_OPS_BACKEND=cpu \
  docker.io/<user>/crosstooth-cvpr2025:latest \
  --backend cpu --case /data/scan.ply --save_path /data/mask.ply
```

На GPU численно идентичен CUDA-версии, но заметно медленнее (KNN считается через
`torch.cdist` вместо CUDA-ядра).

## Ограничения и известные риски

* CUDA 11.7 / torch 1.13 — стек 2022 года. Это сознательный выбор (совпадает с
  upstream `requirements.txt`), но он же ограничивает список GPU (нет L4) и
  требует `python3.8`. Сборка под `cu118`/`cu124` делается правкой
  `configs/versions.env` + `--build-arg`, но не проверялась.
* `pip install` внутри образа тянет `nvidia-*-cu11` wheel'ы с PyPI — при сборке
  нужен доступ к `pypi.org` и `download.pytorch.org`.
* В `pytorch/pytorch` образах используется `python3.9`; здесь взят системный
  `python3.8` из Ubuntu 20.04, как в upstream.
* Репозиторий модели не содержит LICENSE — проверьте условия использования
  кода и весов перед публикацией своего образа.
* Датасет для обучения в upstream не опубликован, поэтому образ умеет только
  инференс.

## Полезные ссылки

* Модель: <https://github.com/XiShuFan/CrossTooth_CVPR2025>
* pointops: <https://github.com/POSTECH-CVLab/point-transformer>
* HF Jobs: <https://huggingface.co/docs/hub/jobs>
"# ios-teeth-segmentation-docker" 
