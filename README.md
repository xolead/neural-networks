# Прогноз давления КС — MVP

## Установка
pip install -r requirements.txt

## Данные
Положите в data/:
  КС-15P_in_out.csv, КС-16P_in_out.csv,
  КС-17P_in_out.csv, КС-19P_in_out.csv
(разделитель `;`, колонки DateTime, P_in, P_out; `,` в числах — ок)

## Запуск прогноза
python run.py
# или на конкретную дату:
python run.py --date 2023-06-01
Результат: output/predictions_YYYY-MM-DD.csv
(96 строк = 4 КС × 24 часа × 2 давления)

## UI
streamlit run app.py

## Оценка качества (backtest за 30 дней)
python evaluate.py

## Дополнительно: метрики train / val / test
python report_metrics.py

## Что делает модель
Одна LightGBM-модель на P_in и одна на P_out, КС — категориальный признак.
Признаки:
- календарь: hour, dayofweek, is_weekend, month
- лаги P_in/P_out: 24/48/72/168 ч (все кратны суткам → нет утечки)
- среднее/std за предыдущие сутки
- кросс-КС: P_in/P_out других КС на t-24

## Ограничения MVP
- ГРС, Автоплан, погода не используются (легко добавить в build_features)
- Если в CSV только чётные часы — они интерполируются при загрузке
- Модель учится на всех КС сразу, датасет может быть большим
