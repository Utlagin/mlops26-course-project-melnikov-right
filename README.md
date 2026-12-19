# mlops26-course-project-melnikov-right

Курсовой проект по ML/DL Ops. Данные: Inside Airbnb (листинги), целевая переменная `price`.

## Структура

- `01_read_data.ipynb` - чтение данных из S3 с запасным чтением локальной копии
- `.gitignore` - исключает ключи, данные и окружение

## Данные

CSV лежит в S3 (Yandex Object Storage): bucket `mlops26-course-bucket`, key `prepared/listings.csv`.
Локальная копия кладётся в `data/train.csv` (в Git не хранится).

## Настройка

1. Создать окружение и установить зависимости:

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install boto3 pandas notebook

2. Создать в корне файл `secretkeys.py` (в Git не попадает) с переменными:

    KEY_ID = "..."
    ACCESS_KEY = "..."

3. Запустить Jupyter и выполнить ноутбук сверху вниз:

    python -m notebook
