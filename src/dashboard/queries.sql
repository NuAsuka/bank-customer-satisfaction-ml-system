-- Панель показателей Redash.
-- Каждый блок начинается с "-- query: имя" и вставляется в Redash отдельным запросом.

-- query: Карточки
-- title: Карточки текущей порции
WITH latest AS (
    SELECT max(batch_review_id) AS batch_review_id
      FROM staging.metrics_history
), current AS (
    SELECT metric, value
      FROM staging.metrics_history
     WHERE batch_review_id = (SELECT batch_review_id FROM latest)
), previous AS (
    SELECT metric, value
      FROM staging.metrics_history
     WHERE batch_review_id = (
         SELECT max(batch_review_id)
           FROM staging.metrics_history
          WHERE batch_review_id < (SELECT batch_review_id FROM latest)
     )
), values AS (
    SELECT c.metric,
           CASE WHEN c.metric IN ('negative_share', 'quarantine_share', 'share_gap')
                THEN c.value * 100 ELSE c.value END AS current_value,
           CASE WHEN c.metric IN ('negative_share', 'quarantine_share', 'share_gap')
                THEN p.value * 100 ELSE p.value END AS previous_value,
           CASE WHEN c.metric IN ('negative_share', 'quarantine_share', 'share_gap')
                THEN (c.value - p.value) * 100 ELSE c.value - p.value END AS delta
      FROM current c
      LEFT JOIN previous p USING (metric)
     WHERE c.metric IN ('negative_share', 'quarantine_share', 'predictions', 'roc_auc', 'f2', 'share_gap')
)
SELECT v.metric,
       v.current_value,
       v.previous_value,
       v.delta,
       CASE
           WHEN v.metric IN ('negative_share', 'quarantine_share', 'share_gap')
               THEN (CASE WHEN v.delta > 0 THEN '+' ELSE '' END)
                    || replace(to_char(v.delta, 'FM9990.00'), '.', ',') || ' п. п.'
           WHEN v.metric = 'predictions'
               THEN (CASE WHEN v.delta > 0 THEN '+' ELSE '' END)
                    || replace(to_char(v.delta, 'FM999999'), '.', ',')
           ELSE (CASE WHEN v.delta > 0 THEN '+' ELSE '' END)
                || replace(to_char(v.delta, 'FM0.00000'), '.', ',')
       END AS delta_text
  FROM values v
 ORDER BY array_position(
     ARRAY['negative_share', 'quarantine_share', 'predictions', 'roc_auc', 'f2', 'share_gap'],
     v.metric
 );

-- query: Динамика доли негатива и карантина
-- title: Динамика доли негатива и карантина
SELECT b.batch_review_id,
       b.file_name,
       b.period_end,
       max(m.value) FILTER (WHERE m.metric = 'negative_share') AS negative_share,
       max(m.value) FILTER (WHERE m.metric = 'quarantine_share') AS quarantine_share,
       max(m.value) FILTER (WHERE m.metric = 'negative_share_delta') AS negative_share_delta
  FROM staging.metrics_history m
  JOIN etl.review_batches b USING (batch_review_id)
 GROUP BY b.batch_review_id, b.file_name, b.period_end
 ORDER BY b.batch_review_id;

-- query: Динамика качества модели
-- title: Динамика качества модели
SELECT b.batch_review_id,
       b.file_name,
       b.period_end,
       max(m.value) FILTER (WHERE m.metric = 'roc_auc') AS roc_auc,
       max(m.value) FILTER (WHERE m.metric = 'f2') AS f2
  FROM staging.metrics_history m
  JOIN etl.review_batches b USING (batch_review_id)
 GROUP BY b.batch_review_id, b.file_name, b.period_end
 ORDER BY b.batch_review_id;

-- query: Динамика PSI
-- title: Динамика PSI
SELECT b.batch_review_id,
       b.file_name,
       b.period_end,
       max(m.value) FILTER (WHERE m.metric = 'psi_platform') AS psi_platform,
       max(m.value) FILTER (WHERE m.metric = 'psi_words') AS psi_words
  FROM staging.metrics_history m
  JOIN etl.review_batches b USING (batch_review_id)
 GROUP BY b.batch_review_id, b.file_name, b.period_end
 ORDER BY b.batch_review_id;

-- query: Качество модели
-- title: Качество модели текущей порции
WITH latest AS (
    SELECT max(batch_review_id) AS batch_review_id
      FROM staging.metrics_history
)
SELECT CASE metric
           WHEN 'roc_auc' THEN 'ROC-AUC'
           WHEN 'pr_auc' THEN 'PR-AUC'
           WHEN 'f2' THEN 'F2-мера'
           WHEN 'precision' THEN 'Точность'
           WHEN 'recall' THEN 'Полнота'
           WHEN 'brier' THEN 'Brier'
           WHEN 'actual_negative_share' THEN 'Фактическая доля негатива'
           WHEN 'predicted_negative_share' THEN 'Прогнозная доля негатива'
           WHEN 'share_gap' THEN 'Расхождение долей'
       END AS "Показатель",
       CASE
           WHEN metric IN ('actual_negative_share', 'predicted_negative_share')
               THEN replace(to_char(value * 100, 'FM9990.00'), '.', ',') || ' %'
           WHEN metric = 'share_gap'
               THEN replace(to_char(value * 100, 'FM9990.00'), '.', ',') || ' п. п.'
           ELSE replace(to_char(value, 'FM0.000'), '.', ',')
       END AS "Значение"
  FROM staging.metrics_history
 WHERE batch_review_id = (SELECT batch_review_id FROM latest)
   AND metric IN ('roc_auc', 'pr_auc', 'f2', 'precision', 'recall', 'brier',
                  'actual_negative_share', 'predicted_negative_share', 'share_gap')
 ORDER BY array_position(
     ARRAY['roc_auc', 'pr_auc', 'f2', 'precision', 'recall', 'brier',
           'actual_negative_share', 'predicted_negative_share', 'share_gap'],
     metric
 );

-- query: Качество данных
-- title: Качество данных текущей порции
WITH latest AS (
    SELECT max(batch_review_id) AS batch_review_id
      FROM staging.metrics_history
)
SELECT CASE metric
           WHEN 'rows_loaded' THEN 'Загружено строк'
           WHEN 'rows_clean' THEN 'Прошло проверки'
           WHEN 'rows_quarantine' THEN 'В карантине'
           WHEN 'quarantine_share' THEN 'Доля карантина'
           WHEN 'labeled_rows' THEN 'С размеченной эмоцией'
           WHEN 'labeled_share' THEN 'Доля разметки'
           WHEN 'psi_platform' THEN 'PSI площадки'
           WHEN 'psi_words' THEN 'PSI числа слов'
       END AS "Показатель",
       CASE
           WHEN metric IN ('rows_loaded', 'rows_clean', 'rows_quarantine', 'labeled_rows')
               THEN replace(to_char(value, 'FM9G999'), ',', ' ')
           WHEN metric IN ('quarantine_share', 'labeled_share')
               THEN replace(to_char(value * 100, 'FM9990.00'), '.', ',') || ' %'
           ELSE replace(to_char(value, 'FM0.000'), '.', ',')
       END AS "Значение"
  FROM staging.metrics_history
 WHERE batch_review_id = (SELECT batch_review_id FROM latest)
   AND metric IN ('rows_loaded', 'rows_clean', 'rows_quarantine', 'quarantine_share',
                  'labeled_rows', 'labeled_share', 'psi_platform', 'psi_words')
 ORDER BY array_position(
     ARRAY['rows_loaded', 'rows_clean', 'rows_quarantine', 'quarantine_share',
           'labeled_rows', 'labeled_share', 'psi_platform', 'psi_words'],
     metric
 );

-- query: Предупреждения
-- title: Предупреждения о нарушении порогов
WITH latest AS (
    SELECT max(batch_review_id) AS batch_review_id
      FROM staging.metrics_history
), metrics AS (
    SELECT metric, value
      FROM staging.metrics_history
     WHERE batch_review_id = (SELECT batch_review_id FROM latest)
), batch AS (
    SELECT status
      FROM etl.review_batches
     ORDER BY batch_review_id DESC
     LIMIT 1
), run AS (
    SELECT stage, status, message
      FROM etl.run_log
     WHERE batch_review_id = (SELECT batch_review_id FROM latest)
     ORDER BY run_id DESC
     LIMIT 1
), raw AS (
    SELECT 'critical' AS severity, 'roc_auc' AS metric, value,
           'ROC-AUC ниже 0,95' AS message
      FROM metrics WHERE metric = 'roc_auc' AND value < 0.95
    UNION ALL
    SELECT 'critical', 'f2', value, 'F2-мера ниже 0,95'
      FROM metrics WHERE metric = 'f2' AND value < 0.95
    UNION ALL
    SELECT 'warning', 'psi_platform', value, 'PSI площадки в интервале 0,1-0,25'
      FROM metrics WHERE metric = 'psi_platform' AND value >= 0.1 AND value <= 0.25
    UNION ALL
    SELECT 'critical', 'psi_platform', value, 'PSI площадки выше 0,25, требуется переобучение'
      FROM metrics WHERE metric = 'psi_platform' AND value > 0.25
    UNION ALL
    SELECT 'warning', 'psi_words', value, 'PSI числа слов в интервале 0,1-0,25'
      FROM metrics WHERE metric = 'psi_words' AND value >= 0.1 AND value <= 0.25
    UNION ALL
    SELECT 'critical', 'psi_words', value, 'PSI числа слов выше 0,25, требуется переобучение'
      FROM metrics WHERE metric = 'psi_words' AND value > 0.25
    UNION ALL
    SELECT 'warning', 'quarantine_share', value, 'Доля карантина выше 8,3 %'
      FROM metrics WHERE metric = 'quarantine_share' AND value > 0.083
    UNION ALL
    SELECT 'warning', 'negative_share_delta', value, 'Рост доли негатива больше 5 п. п.'
      FROM metrics WHERE metric = 'negative_share_delta' AND value > 0.05
    UNION ALL
    SELECT 'warning', 'share_gap', value, 'Расхождение прогнозной и фактической доли больше 5 п. п.'
      FROM metrics WHERE metric = 'share_gap' AND value > 0.05
    UNION ALL
    SELECT 'critical', 'batch_status', NULL::numeric, 'Последняя порция не завершена: ' || status
      FROM batch WHERE status <> 'done'
    UNION ALL
    SELECT 'critical', 'run_status', NULL::numeric,
           'Последний запуск: ' || stage || ' ' || status || ' ' || coalesce(message, '')
      FROM run WHERE status <> 'success'
)
SELECT CASE severity WHEN 'critical' THEN 'Критично' ELSE 'Предупреждение' END AS "Уровень",
       CASE metric
           WHEN 'roc_auc' THEN 'ROC-AUC'
           WHEN 'f2' THEN 'F2-мера'
           WHEN 'psi_platform' THEN 'PSI площадки'
           WHEN 'psi_words' THEN 'PSI числа слов'
           WHEN 'quarantine_share' THEN 'Доля карантина'
           WHEN 'negative_share_delta' THEN 'Рост доли негатива'
           WHEN 'share_gap' THEN 'Расхождение долей'
           WHEN 'batch_status' THEN 'Статус порции'
           WHEN 'run_status' THEN 'Статус запуска'
       END AS "Показатель",
       CASE
           WHEN value IS NULL THEN ''
           WHEN metric IN ('quarantine_share')
               THEN replace(to_char(value * 100, 'FM9990.00'), '.', ',') || ' %'
           WHEN metric IN ('negative_share_delta', 'share_gap')
               THEN replace(to_char(value * 100, 'FM9990.00'), '.', ',') || ' п. п.'
           ELSE replace(to_char(value, 'FM0.000'), '.', ',')
       END AS "Значение",
       message AS "Сообщение"
  FROM raw
 ORDER BY CASE severity WHEN 'critical' THEN 0 ELSE 1 END, metric;

-- query: Очередь действий
-- title: Объекты, требующие действий
WITH latest AS (
    SELECT max(batch_review_id) AS batch_review_id
      FROM staging.ml_predictions
), current_model AS (
    SELECT model_version
      FROM staging.ml_predictions
     ORDER BY scored_at DESC
     LIMIT 1
)
SELECT p.id_client AS "Клиент",
       to_char(p.review_dttm, 'DD.MM.YYYY HH24:MI') AS "Дата отзыва",
       c.review_source AS "Площадка",
       regexp_replace(left(c.review_text, 110), '[[:space:]]+', ' ', 'g')
           || CASE WHEN length(c.review_text) > 110 THEN '…' ELSE '' END AS "Текст отзыва",
       replace(to_char(p.review_emotion_prob, 'FM9990.00'), '.', ',') AS "Вероятность",
       p.review_emotion_predict AS "Прогноз"
  FROM staging.ml_predictions p
  JOIN staging.review_clean c USING (id_client, review_dttm)
 WHERE p.batch_review_id = (SELECT batch_review_id FROM latest)
   AND p.model_version = (SELECT model_version FROM current_model)
   AND p.review_emotion_prob >= 0.42
 ORDER BY p.review_emotion_prob DESC
 LIMIT 25;

-- query: Топ продуктов
-- title: Топ продуктов по прогнозному негативу
WITH latest AS (
    SELECT max(batch_review_id) AS batch_review_id
      FROM staging.ml_predictions
), current_model AS (
    SELECT model_version
      FROM staging.ml_predictions
     ORDER BY scored_at DESC
     LIMIT 1
)
SELECT coalesce(t.product, 'не определено') AS "Продукт",
       count(*) AS "Отзывов",
       replace(to_char(avg(CASE WHEN p.review_emotion_predict = 'Негативный' THEN 1.0 ELSE 0.0 END) * 100,
                       'FM9990.00'), '.', ',') AS "Доля негатива, %",
       sum(CASE WHEN p.review_emotion_prob >= 0.42 THEN 1 ELSE 0 END) AS "В очереди"
  FROM staging.ml_predictions p
  JOIN staging.training_set t USING (id_client, review_dttm)
 WHERE p.batch_review_id = (SELECT batch_review_id FROM latest)
   AND p.model_version = (SELECT model_version FROM current_model)
 GROUP BY t.product
HAVING count(*) >= 30
 ORDER BY avg(CASE WHEN p.review_emotion_predict = 'Негативный' THEN 1.0 ELSE 0.0 END) DESC;

-- query: Журнал запусков
-- title: Техническое состояние запусков
SELECT run_id AS "Запуск",
       CASE stage
           WHEN 'load' THEN 'загрузка'
           WHEN 'features' THEN 'признаки'
           WHEN 'quality' THEN 'проверка качества'
           WHEN 'scoring' THEN 'предсказания'
           WHEN 'train' THEN 'обучение модели'
           WHEN 'rollback' THEN 'откат модели'
           WHEN 'kpi' THEN 'показатели'
           ELSE stage
       END AS "Стадия",
       CASE status
           WHEN 'success' THEN 'успешно'
           WHEN 'failed' THEN 'ошибка'
           ELSE status
       END AS "Статус",
       rows_in AS "Принято",
       rows_out AS "Записано",
       rows_rejected AS "Отклонено",
       model_version AS "Модель",
       to_char(started_at, 'DD.MM HH24:MI') AS "Начало",
       round(extract(epoch FROM (finished_at - started_at))::numeric, 2) AS "Секунды"
  FROM etl.run_log
 ORDER BY run_id DESC
 LIMIT 15;
