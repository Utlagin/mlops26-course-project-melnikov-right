# Предсказание цены на жильё Airbnb

Курсовой проект по ML/DL Ops. Берём данные Inside Airbnb и учим модель предсказывать цену `price` по параметрам объявления: координатам, числу гостей, спален, кроватей, району, типу жилья и так далее. Задача регрессии.

Модель обучается в Docker-контейнере, потом второй контейнер поднимает API, и по нему можно получить предсказание обычным HTTP-запросом.

## Откуда данные

Файл лежит в Yandex Object Storage: бакет `mlops26-course-bucket`, ключ `prepared/listings.csv`. В нём около 20 тысяч строк. Скачивать ничего вручную не нужно, код читает файл из S3 сам через boto3.

## Что где лежит

- `01_read_data.ipynb` - читаем данные из S3, а если S3 недоступен, берём локальную копию `data/train.csv`
- `01_training.ipynb` - обучаем модель и смотрим метрики на тесте
- `02_pipeline.ipynb` - то же самое, но в виде одного sklearn Pipeline, в конце он сохраняется в `model.pkl`
- `src/train.py` - обучение для Docker, делает то же, что `02_pipeline.ipynb`
- `src/api.py` - API на FastAPI (`/health` и `/predict`)
- `docker/` - два Dockerfile, для обучения и для API
- `compose.yaml` - запускает оба контейнера и связывает их общим томом
- `requirements.txt` - библиотеки для ноутбуков
- `requirements-train.txt`, `requirements-api.txt` - библиотеки для контейнеров
- `example_request.json` - пример запроса к API
- `.env.example` - какие переменные окружения нужны

## Ключи от S3

В репозитории ключей нет, и коммитить их нельзя. Они передаются так.

Для Docker нужен файл `.env` в корне проекта (он в `.gitignore`). Скопируйте `.env.example` и впишите свои значения:

    AWS_ACCESS_KEY_ID=ваш_ключ
    AWS_SECRET_ACCESS_KEY=ваш_секрет
    S3_BUCKET=mlops26-course-bucket
    S3_KEY=prepared/listings.csv

Для ноутбуков нужен файл `secretkeys.py` в корне (тоже в `.gitignore`):

    KEY_ID = "ваш_ключ"
    ACCESS_KEY = "ваш_секрет"

## Как запустить ноутбуки

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python -m notebook

Ячейки запускаются сверху вниз. `02_pipeline.ipynb` в конце создаёт файл `model.pkl`, в Git он не попадает.

## Как запустить в Docker

Понадобятся Docker Desktop и файл `.env` из раздела выше. Дальше одна команда:

    docker compose up --build

Сначала запустится контейнер `train`: он прочитает данные из S3, обучит модель, положит `model.pkl` в общий том `model_data` и завершится. Только после этого стартует `api`, достанет модель из того же тома и начнёт слушать порт 8000.

## Попробовать API

Проверить, что сервис жив:

    curl http://localhost:8000/health

Получить предсказание. В Windows PowerShell:

    curl.exe -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d "@example_request.json"

В Linux и macOS:

    curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d @example_request.json

В ответ придёт JSON с оценкой цены:

    {"price": <число>}

Остановить всё: `docker compose down`.

## Эксперименты в MLflow

Ноутбук `03_mlflow.ipynb` обучает Pipeline два раза с разными параметрами (100 деревьев с глубиной 10 и 200 деревьев без ограничения глубины). Для каждого запуска записываются гиперпараметры, метрики на тесте и сам Pipeline. Сравнение запусков выводится в конце ноутбука через `mlflow.search_runs()`. Данные хранятся локально в `mlflow.db`, отдельный сервер не нужен.

Дополнительно: `pip install mlflow`.

## Тесты

Тесты лежат в `tests/` и работают без S3, Docker и полного обучения: данные маленькие, S3 подменён.

    pip install -r requirements-test.txt
    pytest

Те же тесты запускает GitHub Actions (`.github/workflows/tests.yml`) при каждом push и pull request.

## Streamlit-приложение

Приложение показывает статистику и графики по CSV с предсказаниями и сравнивает две выборки: базовую и новую. По умолчанию берутся готовые примеры из `data_samples/`, так что ни S3, ни API для запуска не нужны. Свои файлы можно загрузить в боковой панели (нужна колонка `prediction`, колонка `price` необязательна, с ней считаются MAE и RMSE).

    pip install -r requirements-app.txt
    streamlit run app.py

Примеры в `data_samples/` сделал скрипт `make_predictions.py`: он берёт `model.pkl` (его создаёт `02_pipeline.ipynb`) и тестовую часть данных. В «новую» выборку попали объекты на 4 и более гостей.
