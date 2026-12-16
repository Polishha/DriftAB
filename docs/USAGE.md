# Запуск и проверка сервиса

Команды выполняются из корня проекта в Bash или Zsh. Для автоматической демонстрации выполните `bash run.sh`. Ниже описан ручной запуск тех же шагов.

## 1. Окружение

Нужны Python 3.11 и системная библиотека OpenMP для LightGBM. На macOS можно установить их через Homebrew.

```bash
brew install python@3.11 libomp
```

Если окружение ещё не создано, выполните команды ниже. При наличии `uv` первую строку можно заменить на `uv venv --seed --python 3.11 .venv`.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-airflow.txt
```

Для воспроизведения точных версий проверенного окружения на Linux x86-64 можно установить `python -m pip install -r requirements-linux.lock`. Для запуска без Airflow достаточно `requirements.txt`. Версии библиотек зафиксированы для совместимости. В MLflow 2.17.2 используется [API стадий](https://mlflow.org/docs/2.17.2/model-registry.html), поэтому при переходах возможен FutureWarning. Для промежуточных моделей PyCaret возможны предупреждения о незаданной сигнатуре. Исходная и итоговая модели записываются с примером входных данных.

## 2. Параметры

Значения по умолчанию приведены в [файле настроек](../.env.example). Для изменения скопируйте его в `.env`. Если нужны несколько независимых экспериментов, задавайте каждому свой каталог `DRIFT_HOME` и оставляйте локальный MLflow по умолчанию.

| Переменная | Значение | Назначение |
|---|---:|---|
| DRIFT_THRESHOLD | 0.20 | Строгий порог PSI |
| STAGING_ACCURACY, STAGING_RECALL | 0.85 | Минимум на независимой проверке для каждого показателя |
| B_PERCENT | 50 | Процент новых запросов в B |
| MIN_PER_ARM | 250 | Минимальный размер группы |
| MIN_GAIN | 0.02 | Минимальный абсолютный прирост Accuracy |
| MAX_RECALL_DROP | 0.02 | Допустимая потеря Recall |
| ALPHA | 0.05 | Уровень значимости |
| PORT | 5050 | Порт интерактивного Flask API |

При первом запуске ключ администратора создаётся локально в `$DRIFT_HOME/admin.key`. Если переменная `ADMIN_TOKEN` задана, используйте её вместо файла. Не публикуйте ключ, рабочие базы и `.env`. Стенд рассчитан на локальную работу в одном процессе. Не открывайте его порты в интернет.

## 3. Запуск с Airflow

Для двух проверочных запусков выполните следующие команды после установки зависимостей.

```bash
source .venv/bin/activate
export DRIFT_HOME="$PWD/.runtime/airflow-demo"
bash tools/airflow_demo.sh
```

Команда `airflow dags test` выполняет DAG локально. Даты 1 и 2 января 2026 года служат логическими идентификаторами сценариев. Фактическое время HTTP-запросов в UTC записано в журнале. Скрипт проверяет состояния задач в локальной базе Airflow. Незавершённый или пропущенный этап во втором сценарии приводит к ошибке проверки.

Для ежедневной работы в отдельном каталоге можно запустить планировщик.

```bash
export AIRFLOW_HOME="$PWD/.airflow"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export DRIFT_HOME="$PWD/.runtime/daily"
airflow db migrate
python -m pipeline.cli init --shift 1
airflow dags unpause drift_ab
airflow scheduler
```

DAG использует расписание `@daily` в UTC, `catchup=False` и один активный запуск. Перед следующей проверкой источник должен обновить `current.csv`, `valid.csv` и `ab.csv` в рабочем каталоге. У каждой строки есть уникальный id, признаки px00–px63 и метка y. Нужны непересекающиеся выборки. В учебной демонстрации новые партии готовит команда init. После успешной смены модели повторная проверка той же партии даёт PSI = 0, так как эталон обновляется.

## 4. Запуск без планировщика

Единый запуск в чистом каталоге выполняет контроль, обучение, регистрацию, HTTP-тест и анализ.

```bash
source .venv/bin/activate
DRIFT_HOME="$PWD/.runtime/cli-demo" python -m pipeline.cli demo
```

Для интерактивной проверки в отдельном окружении оставьте кандидата в Staging.

```bash
export DRIFT_HOME="$PWD/.runtime/manual"
python -m pipeline.cli init --shift 1
python -m pipeline.cli monitor
python -m pipeline.cli train
python -m pipeline.cli stage
python app.py
```

Переходите к обучению и тесту только при `CONTINUE=1` от предыдущей проверки. При обычном запуске это контролирует DAG.

## 5. Проверка маршрутизации

В другом терминале из корня проекта проверьте состояние и установите распределение A/B 70/30. Затем верните 50/50 до начала измерений.

```bash
export DRIFT_HOME="$PWD/.runtime/manual"
KEY="$(cat "$DRIFT_HOME/admin.key")"
curl -sS http://127.0.0.1:5050/health
curl -sS -X POST http://127.0.0.1:5050/traffic \
  -H "X-Admin-Token: $KEY" -H "Content-Type: application/json" \
  -d '{"b_percent":30}'
curl -sS -X POST http://127.0.0.1:5050/traffic \
  -H "X-Admin-Token: $KEY" -H "Content-Type: application/json" \
  -d '{"b_percent":50}'
```

Для отправки реального примера из тестового набора выполните код ниже. Он использует тот же идентификатор, что и последующее воспроизведение. Повторно размеченный объект не будет добавлен в выборку.

```bash
source .venv/bin/activate
python - <<'PY'
import requests
from pipeline import config as c
from pipeline.data import load

row = load("ab").iloc[0]
url = "http://127.0.0.1:5050"
payload = dict(user_id=str(row.name), features=row[c.FEATURES].tolist())
response = requests.post(url + "/predict", json=payload, timeout=30)
response.raise_for_status()
pred = response.json()
print(pred)
label = dict(user_id=pred["user_id"], experiment=pred["experiment"], truth=int(row.y))
feedback = requests.post(url + "/feedback", json=label,
                         headers={"X-Admin-Token": c.token()}, timeout=10)
feedback.raise_for_status()
print(feedback.json())
PY
```

| Метод и путь | Что делает |
|---|---|
| GET /health | Возвращает текущие версии, идентификатор эксперимента и долю B |
| POST /predict | Принимает user_id и список features из 64 чисел от 0 до 16. Возвращает группу, версию, вероятность класса 1 и метку |
| POST /feedback | Принимает experiment, user_id и truth. Нужен ключ администратора |
| POST /traffic | Меняет целое значение b_percent от 0 до 100 для новых участников. Нужен ключ администратора |

Повтор одного id с теми же данными вернёт исходный прогноз. Изменённые признаки для занятого id и повторная разметка дают 409, некорректный ввод даёт 400, отсутствие ключа на защищённых маршрутах даёт 403. В измеряемом эксперименте нельзя добавлять посторонние id. Проверка перед анализом сравнивает множество идентификаторов с отложенной выборкой. Изменение пропорций может привести к недостаточному размеру одной из групп. При отсутствии одной из групп анализ остановится.

## 6. Завершение теста

Остановите интерактивный сервер сочетанием Ctrl+C. В первом терминале с тем же DRIFT_HOME выполните команды ниже. Replay самостоятельно создаёт локальный сервер на свободном порту и останавливает его после обработки запросов.

```bash
python -m pipeline.cli replay
python -m pipeline.cli analyze
python -m pipeline.cli status
python tools/verify_results.py "$DRIFT_HOME/export"
mlflow ui --backend-store-uri "sqlite:///$DRIFT_HOME/mlflow.db" --host 127.0.0.1 --port 5000
```

В [MLflow](http://127.0.0.1:5000) откройте эксперимент digits-automl и реестр digits-parity. Исходные параметры, результаты кросс-валидации и версии доступны в локальной базе. Для просмотра эксперимента после первого `bash run.sh` используйте `export DRIFT_HOME="$PWD/.runtime"` перед запуском MLflow. После повторного запуска используйте каталог из последней строки вывода, убрав окончание `/export`.

## 7. Проверки

```bash
python -m pytest -q
python tools/verify_results.py
python tools/check_model.py
```

В полном окружении проходят 18 тестов. При установке без Airflow тест структуры DAG пропускается. Первый скрипт независимо сверяет PSI, маршрутизацию, матрицы ошибок, ROC-AUC, χ² и значения в MLflow. Второй воспроизводит вероятности и прогнозы сохранённой модели на 284 объектах группы B. Загружайте pickle только из доверенной копии.

Для воспроизведения отказа в выпуске используйте отдельный рабочий каталог и более строгий минимум прироста.

```bash
MIN_GAIN=0.50 DRIFT_HOME="$PWD/.runtime/reject" python -m pipeline.cli demo
```

При таком пороге прирост 30,41 п. п. недостаточен. Версия 1 сохраняет стадию Production, а версия 2 получает Archived.
