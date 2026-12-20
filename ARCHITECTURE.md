# Архитектура adaptive-autoscaler

Схемы ниже описывают **текущее состояние кода (as-is)**. Проект пока представляет собой исследовательский стенд прогнозирования нагрузки: он готовит минутный ряд, обучает и сравнивает несколько моделей, сохраняет прогнозы и графики. Контура масштабирования, симулятора нагрузки и онлайн-инференса в коде ещё нет.

Обозначения: сплошная стрелка — поток данных или вызов; пунктир — зависимость/использование. Блоки с пометкой «заготовки» не подключены к пайплайну.

## 1. Контекст — минимально

```mermaid
flowchart LR
    raw["Azure trace<br/>data/AzureLLMInferenceTrace_conv.csv"]
    notebook["data_analysis/data_analisys.ipynb<br/>очистка, EDA, агрегация"]
    ts["data/processed/azure_timeseries_1min.csv<br/>RequestCount, 1 минута"]
    experiment["forecasting/train.py<br/>обучение и оценка"]
    artifacts["artifacts/{timestamp}/<br/>модели, метрики, прогнозы, графики"]

    raw --> notebook --> ts --> experiment --> artifacts
```

Ноутбук запускается отдельно и вручную. `train.py` не запускает его, а читает уже сохранённый минутный ряд. `replot.py` использует готовые артефакты и перерисовывает только графики.

## 2. Один эксперимент — минимально

```mermaid
flowchart LR
    load["load_data()"] --> split["split_series()<br/>train · val · test"]
    split --> select["select_k()<br/>MovingAverage на val"]
    select --> fit["fit() + save()<br/>6 моделей"]
    fit --> walk["walk_forward()<br/>test, horizon = step = 15"]
    walk --> metrics["compute_metrics()<br/>MAE · RMSE · sMAPE"]
    metrics --> report["summarize()<br/>save_run() · make_plots()"]
```

Валидация используется только для выбора `k` у скользящего среднего. SARIMA подбирает `p`, `q`, `K` и `d` внутри `fit()` по AIC на `train`; LightGBM и LSTM используют последние 1440 минут `train` как внутреннюю валидацию для early stopping. Итоговые метрики считаются на `test`.

## 3. Компоненты — подробно

```mermaid
flowchart TB
    classDef data fill:#edf3ff,stroke:#5577d8,color:#13213f
    classDef core fill:#f4efff,stroke:#7459d1,color:#21173b
    classDef model fill:#eaf8ef,stroke:#2d9860,color:#10281a
    classDef feature fill:#fff7df,stroke:#c89617,color:#3a2900
    classDef output fill:#fff0e2,stroke:#d77b20,color:#3a2105
    classDef plot fill:#e9f8f8,stroke:#2f9c9c,color:#0d2a2a
    classDef stub fill:#f3f3f3,stroke:#9b9b9b,stroke-dasharray:5 4,color:#666

    subgraph DATA["Данные"]
        raw["Azure trace CSV<br/>TIMESTAMP · ContextTokens · GeneratedTokens"]
        notebook["data_analisys.ipynb<br/>очистка · EDA · агрегация 1 мин"]
        clean["azure_requests_clean.csv"]
        ts["azure_timeseries_1min.csv<br/>10 080 минут · RequestCount"]
        raw --> notebook
        notebook --> clean
        notebook --> ts
    end

    train_cli["python forecasting/train.py"] --> run

    subgraph CORE["Оркестрация · forecasting/train.py"]
        cfg["HORIZON=15 · STEP=15 · VAL_SIZE=1440<br/>TEST_SIZE=1440 · SEASON=1440<br/>K_CANDIDATES=(5, 15, 30, 60)"]
        run["run_experiment()"]
        load["load_data()"]
        split["split_series()"]
        select["select_k()"]
        build["build_models()<br/>6 моделей"]
        fit["fit(train)<br/>save(models/name.pkl)"]
        walk["walk_forward()"]
        summarize["summarize()<br/>MAE / seasonal_naive"]
        save["save_run()"]
        make_plots["make_plots()"]
        cfg -.-> run
        run --> load
        load --> split
        run --> select
        run --> build
        run --> fit
        run --> walk
        run --> summarize
        run --> save
        run --> make_plots
        select -.->|"walk_forward(MA(k), val)"| walk
        summarize -.->|"таблица summary"| save
    end

    subgraph MODELS["Модели · forecasting/models/"]
        base["BaseForecaster<br/>fit · predict · save/load · _check_inputs"]
        naive["NaiveModel"]
        seasonal["SeasonalNaiveModel"]
        ma["MovingAverageModel<br/>имя ma_k"]
        sarima["SarimaModel<br/>ADF · Fourier · AIC"]
        lgbm["LightGBMModel<br/>direct multi-horizon"]
        lstm["LSTMModel<br/>direct multi-horizon"]
        features["features.py<br/>lags · rolling · calendar · h"]
        naive --> base
        seasonal --> base
        ma --> base
        sarima --> base
        lgbm --> base
        lstm --> base
        lgbm -.->|"признаки"| features
    end

    subgraph OUT["Артефакты · artifacts/{timestamp}/"]
        rundir["Каталог прогона"]
        meta["run_meta.json"]
        metrics["metrics.csv"]
        summary["summary.csv"]
        predictions["predictions.csv"]
        actual["test_actual.csv"]
        models["models/*.pkl"]
        images["plots/*.png"]
        rundir --> meta
        rundir --> metrics
        rundir --> summary
        rundir --> predictions
        rundir --> actual
        rundir --> models
        rundir --> images
    end

    subgraph VIEW["Визуализация"]
        pconf["plot_config.py<br/>стили · цвета · подписи"]
        pforecast["plot_forecast.py<br/>overview + zoom"]
        pquality["plot_quality.py<br/>сетка метрик"]
        replot["replot.py"]
        pconf -.-> pforecast
        pconf -.-> pquality
        replot --> pforecast
        replot --> pquality
    end

    replot_cli["python forecasting/replot.py {run}"] --> replot

    subgraph STUBS["Заготовки · не подключены"]
        simulator["simultaor/load_generator.py<br/>class Generator: pass"]
        foundation["foundation_model.py<br/>пустой файл"]
        burst["data/BurstGPT_1.csv<br/>не используется"]
    end

    ts -->|"RequestCount"| load
    run -->|"создаёт список классов"| base
    fit -->|"fit(train)"| base
    walk -->|"predict(history, 15)"| base
    select -.->|"k"| ma
    fit -->|"models/*.pkl"| rundir
    save -->|"CSV + JSON"| rundir
    make_plots --> pforecast
    make_plots --> pquality
    pforecast --> images
    pquality --> images
    replot -->|"load_run()"| rundir

    class raw,notebook,clean,ts data
    class cfg,run,load,split,select,build,fit,walk,summarize,save,make_plots,train_cli core
    class base,naive,seasonal,ma,sarima,lgbm,lstm model
    class features feature
    class rundir,meta,metrics,summary,predictions,actual,models,images output
    class pconf,pforecast,pquality,replot,replot_cli plot
    class simulator,foundation,burst stub
```

Масштаб текущего кода и данных:

- 10 080 минут = 7 суток; разбиение — 7 200 / 1 440 / 1 440 минут (`train` / `val` / `test`).
- На тесте 96 окон на модель (шаг 15 минут при горизонте 15 минут), 6 моделей → 576 строк метрик и 8 640 строк прогнозов на один прогон.
- В каталог прогона сохраняются 6 pickle-моделей и 3 PNG-графика: качество, обзор прогноза и увеличенные окна.

## 4. Модели и контракт `BaseForecaster` — подробно

```mermaid
classDiagram
    direction TB

    class BaseForecaster {
        <<base>>
        +name
        +fit(train) BaseForecaster
        +predict(history, horizon) ndarray
        +save(path) None
        +load(path) BaseForecaster
        #_check_inputs(history, horizon, min_length, require_datetime)
    }

    class NaiveModel {
        +name
        +predict(history, horizon) ndarray
    }

    class SeasonalNaiveModel {
        +name
        +season
        +predict(history, horizon) ndarray
    }

    class MovingAverageModel {
        +name
        +k
        +predict(history, horizon) ndarray
    }

    class SarimaModel {
        +name
        +season
        +k_grid
        +max_p
        +max_q
        +order
        +fourier_k
        +fit(train) SarimaModel
        +predict(history, horizon) ndarray
        -_select_d(series) int
        -_fourier(index) DataFrame
    }

    class LightGBMModel {
        +name
        +horizon
        +fit(train) LightGBMModel
        +predict(history, horizon) ndarray
    }

    class LSTMModel {
        +name
        +window
        +horizon
        +hidden_size
        +num_layers
        +fit(train) LSTMModel
        +predict(history, horizon) ndarray
    }

    class _LSTMNet {
        <<nn.Module>>
        +forward(x) Tensor
    }

    class FeaturesModule {
        <<module>>
        +build_feature_frame(series) DataFrame
        +add_target_calendar(df, target_index) DataFrame
        +make_training_table(series, horizon) tuple
    }

    BaseForecaster <|-- NaiveModel
    BaseForecaster <|-- SeasonalNaiveModel
    BaseForecaster <|-- MovingAverageModel
    BaseForecaster <|-- SarimaModel
    BaseForecaster <|-- LightGBMModel
    BaseForecaster <|-- LSTMModel
    LSTMModel *-- _LSTMNet : использует
    LightGBMModel ..> FeaturesModule : признаки

    note for BaseForecaster "Общий контракт: fit(train), predict(history, horizon).<br/>Это не ABC; save/load работают через pickle."
    note for SarimaModel "SARIMAX + Fourier-признаки.<br/>predict() вызывает extend() для новой истории."
    note for LightGBMModel "Direct multi-horizon: отдельная строка на каждый h."
    note for LSTMModel "Окно 180 минут, 15 выходов.<br/>После обучения инференс переносится на CPU."
```

| Модель | Обучение | Прогноз | Ключевая особенность |
|---|---|---|---|
| `NaiveModel` | Нет | Последнее значение на все 15 минут | Базовый ориентир |
| `SeasonalNaiveModel` | Нет | Повтор последних суток (1440 минут) | Суточная сезонность |
| `MovingAverageModel` | Нет | Рекурсивное среднее последних `k` значений | `k` выбирается `select_k()` на `val` из `{5, 15, 30, 60}` |
| `SarimaModel` | Да | SARIMAX с лагами; состояние расширяется новыми наблюдениями | `d` по ADF; перебор `p`, `q` и числа Fourier-гармоник `K` по AIC |
| `LightGBMModel` | Да | 15 независимых direct-прогнозов | Лаги 1–1440, rolling 15/60, календарь таргета и признак `h`; early stopping на последнем дне `train` |
| `LSTMModel` | Да | 15 выходов LSTM за один проход | Окно 180 минут, ранняя остановка на последнем дне `train` |

Наивные модели и скользящее среднее не имеют обучаемых параметров, поэтому их `fit()` ничего не делает. SARIMA сохраняет состояние фильтра и обновляет его в `predict()`, поэтому pickle-файл сохраняется до walk-forward. LightGBM и LSTM не переобучаются между окнами теста.

## 5. Walk-forward — подробно

```mermaid
sequenceDiagram
    autonumber
    actor U as Пользователь
    participant T as train.py
    participant D as load_data / split_series
    participant K as select_k
    participant M as BaseForecaster
    participant W as walk_forward
    participant A as Артефакты

    U->>T: python forecasting/train.py
    T->>D: DATA_PATH
    D-->>T: series
    T->>D: split_series(val=1440, test=1440)
    D-->>T: train, val, test
    T->>K: select_k(series, train, val)
    loop k ∈ {5, 15, 30, 60}
        K->>W: walk_forward(MA(k), val, origin=len(train))
        loop окна валидации
            W->>M: predict(history, 15)
            M-->>W: 15 прогнозов
        end
        W-->>K: средний MAE
    end
    K-->>T: selected_k
    T->>T: build_models(k): 6 моделей
    loop каждая из 6 моделей
        T->>M: fit(train)
        T->>M: save(models/name.pkl)
    end
    loop каждая из 6 моделей
        T->>W: walk_forward(model, test, origin=len(train)+len(val))
        loop 96 окон: origin = 0, 15, ..., 1425
            W->>M: predict(history до origin, 15)
            M-->>W: 15 прогнозов
            W->>W: MAE/RMSE/sMAPE окна и 15 строк прогноза
        end
        W-->>T: metric_rows, pred_rows
    end
    T->>T: summarize(): средние метрики и MAE / seasonal_naive
    T->>A: save_run() + make_plots()
    A-->>U: artifacts/{timestamp}/
    Note over M,W: Модели обучаются один раз на train.<br/>SARIMA обновляет фильтр через extend() внутри predict().
```

Каждый origin получает историю строго до момента прогноза и 15 будущих минут `test`. Метрики считаются отдельно для каждого окна, затем усредняются в `summary.csv`. При шаге, равном горизонту, окна идут встык и покрывают тестовый день без пропусков. Поскольку SARIMA меняет внутреннее состояние в `predict()`, порядок вызовов для неё существенен; это единственная модель с накоплением состояния между окнами.

## 6. Вариант проще — по назначению компонентов

Здесь нет имён функций, классов и параметров: только зоны ответственности, результат каждой части и основные связи. Этот вариант показывает тот же проект, что и подробные схемы выше, но ближе к объяснению для команды или презентации.

### 6.1. Функциональная карта

```mermaid
flowchart TB
    subgraph DATA["Данные"]
        raw["Исходные обращения к LLM<br/>время, входные и выходные токены"]
        prep["Очистка и разведка<br/>проверка данных, графики, анализ сезонности"]
        clean["Очищенный журнал запросов<br/>для анализа и проверок"]
        minute["Минутный ряд нагрузки<br/>число запросов за каждую минуту"]
        raw --> prep
        prep --> clean
        prep --> minute
    end

    subgraph MODELS["Модели"]
        library["Шесть способов прогноза<br/>от простых ориентиров до нейросети"]
    end

    subgraph RUN["Эксперимент"]
        split["Разбиение истории<br/>обучение · проверка · тест"]
        tune["Настройка скользящего среднего<br/>выбор окна на проверочном дне"]
        learn["Подготовка моделей<br/>настройка шести вариантов на общих данных"]
        forecast["Прогноз по окнам<br/>каждые 15 минут — на 15 минут вперёд"]
        evaluate["Оценка<br/>ошибка каждого окна"]
        summary["Сводка<br/>средние результаты по моделям"]
        split -->|"проверочный день"| tune
        split -->|"обучающие дни"| learn
        split -->|"тестовый день"| forecast
        tune -->|"выбранное окно"| forecast
        learn -->|"подготовленные модели"| forecast
        forecast --> evaluate
        evaluate --> summary
    end

    subgraph OUT["Результаты"]
        tables["Таблицы прогона<br/>метрики, прогнозы, факт, параметры"]
        saved["Сохранённые модели<br/>версии для повторного использования"]
        charts["Графики<br/>качество и прогноз против факта"]
        redraw["Перерисовать графики<br/>без повторного обучения"]
    end

    subgraph FUTURE["Пока не подключено"]
        simulator["Симулятор нагрузки<br/>не реализован"]
        foundation["Foundation-модель<br/>не реализована"]
        burst["BurstGPT<br/>не используется"]
    end

    minute --> split
    library -->|"набор для сравнения"| learn
    learn -->|"сохранённые версии"| saved
    forecast -->|"прогнозы и факт"| tables
    evaluate -->|"метрики окон"| tables
    summary -->|"сводные метрики"| tables
    forecast -->|"прогнозы и факт"| charts
    summary -->|"сводка"| charts
    tables -->|"чтение результатов"| redraw
    redraw -->|"новые PNG"| charts
```

Очищенный журнал запросов сохраняется ноутбуком, но обучение использует только минутный ряд. Модели показаны одним блоком, чтобы не перегружать карту; их состав и различия — на следующей схеме. Результаты можно только перечитать и перерисовать: обратной связи от графиков или прогнозов к данным и обучению нет.

### 6.2. Модели крупным планом

```mermaid
flowchart LR
    subgraph SIMPLE["Простые ориентиры"]
        last["Последнее значение<br/>нагрузка считается неизменной"]
        season["Повтор прошлых суток<br/>та же минута предыдущего дня"]
        average["Скользящее среднее<br/>сглаживает последние минуты, окно подбирается на проверке"]
    end

    subgraph LEARNED["Обучаемые модели"]
        stat["Статистическая модель<br/>тренд, инерция и суточный цикл"]
        boost["Градиентный бустинг<br/>нелинейные связи лагов, окон и времени"]
        neural["Рекуррентная нейросеть<br/>последовательность последних минут"]
    end

    compare["Единое сравнение<br/>один тестовый день · один горизонт"]
    result["Итог<br/>средние ошибки, таблицы и графики"]

    last --> compare
    season --> compare
    average --> compare
    stat --> compare
    boost --> compare
    neural --> compare
    compare --> result
```

Простые ориентиры задают понятную планку: если сложная модель не лучше повтора вчерашнего дня или скользящего среднего, её усложнение не оправдано. Три обучаемые модели получают одну и ту же обучающую историю и сравниваются на одном тестовом дне. После настройки они не переобучаются между окнами прогноза.

## 7. Границы текущей архитектуры

- Подготовка данных не автоматизирована: очистка, EDA и агрегация находятся в ноутбуке, а `train.py` ожидает готовый CSV.
- `foundation_model.py` пуст, `simultaor/load_generator.py` содержит только `class Generator: pass`; `BurstGPT_1.csv` в пайплайне не используется.
- Прогнозы не передаются в контур принятия решений: нет расчёта целевого числа реплик, политики масштабирования, симулятора или онлайн-сервиса.
- `load_run()` умеет восстанавливать модели из pickle, но `replot.py` использует только табличные артефакты и заново строит графики.
- В проекте нет README, файла зависимостей, упаковки и тестов; запуск рассчитан на ручной вызов скриптов из корня проекта.

```text
forecasting/            пайплайн обучения, оценки и визуализации
  models/               реализации моделей и общий BaseForecaster
data_analysis/          ручная подготовка данных и EDA
data/                   исходные и обработанные CSV
artifacts/              результаты запусков (модели, метрики, прогнозы, графики)
simultaor/              заготовка симулятора
```
