"""
Создание запросов, визуализаций и дашборда Redash из queries.sql.

Запуск:
    REDASH_URL=http://127.0.0.1:5000 \
    REDASH_API_KEY=... \
    REDASH_DATA_SOURCE_ID=1 \
    python -m src.dashboard.provision
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import requests

QUERIES = Path(__file__).with_name("queries.sql")

# Сетка дашборда в этой версии Redash шестиколоночная.
GRID_COLUMNS = 6

CHARTS = {
    "Динамика доли негатива и карантина": {
        "x": "file_name",
        "series": [("negative_share", 0), ("quarantine_share", 1)],
        "unused": ["batch_review_id", "period_end", "negative_share_delta"],
        "y_titles": ["Доля негатива", "Доля карантина"],
    },
    "Динамика качества модели": {
        "x": "file_name",
        "series": [("roc_auc", 0), ("f2", 0)],
        "unused": ["batch_review_id", "period_end"],
    },
    "Динамика PSI": {
        "x": "file_name",
        "series": [("psi_platform", 0), ("psi_words", 0)],
        "unused": ["batch_review_id", "period_end"],
    },
}

# имя, подпись, номер строки запроса (с единицы), суффикс, знаков после запятой, формат подсказки
COUNTERS = [
    ("Доля негатива", "Доля негатива", 1, " %", 2, "0,0.00"),
    ("Доля карантина", "Доля карантина", 2, " %", 2, "0,0.00"),
    ("Предсказаний", "Предсказаний", 3, "", 0, "0,0"),
    ("ROC-AUC", "ROC-AUC", 4, "", 3, "0,0.000"),
    ("F2-мера", "F2-мера", 5, "", 3, "0,0.000"),
    ("Расхождение долей", "Расхождение долей", 6, " п. п.", 2, "0,0.00"),
]

# имя запроса, сколько строк на страницу таблицы
TABLES = {
    "Качество модели": 15,
    "Качество данных": 15,
    "Предупреждения": 15,
    "Очередь действий": 15,
    "Топ продуктов": 15,
    "Журнал запусков": 15,
}

# имя, колонка, строка, ширина, высота
WIDGETS = [
    ("Доля негатива", 0, 0, 2, 4),
    ("Доля карантина", 2, 0, 2, 4),
    ("Предсказаний", 4, 0, 2, 4),
    ("ROC-AUC", 0, 4, 2, 4),
    ("F2-мера", 2, 4, 2, 4),
    ("Расхождение долей", 4, 4, 2, 4),
    ("Предупреждения", 0, 8, 6, 5),
    ("Динамика доли негатива и карантина", 0, 13, 3, 9),
    ("Динамика качества модели", 3, 13, 3, 9),
    ("Динамика PSI", 0, 22, 3, 9),
    ("Топ продуктов", 3, 22, 3, 9),
    ("Качество модели", 0, 31, 3, 12),
    ("Качество данных", 3, 31, 3, 12),
    ("Очередь действий", 0, 43, 6, 10),
    ("Журнал запусков", 0, 53, 6, 8),
]


def blocks() -> dict[str, str]:
    text = QUERIES.read_text(encoding="utf-8")
    result = {}
    for block in re.split(r"(?m)^-- query: ", text)[1:]:
        lines = block.splitlines()
        name = lines[0].strip()
        body = "\n".join(lines[1:])
        body = re.sub(r"(?m)^-- title: .*\n", "", body, count=1).strip()
        result[name] = body
    return result


class Redash:
    def __init__(self, url: str, key: str, data_source_id: int):
        self.url = url.rstrip("/")
        self.headers = {"Authorization": f"Key {key}"}
        self.data_source_id = data_source_id

    def get(self, path, **kwargs):
        response = requests.get(f"{self.url}{path}", headers=self.headers, timeout=30, **kwargs)
        response.raise_for_status()
        return response.json()

    def post(self, path, payload):
        response = requests.post(f"{self.url}{path}", headers=self.headers, json=payload, timeout=60)
        response.raise_for_status()
        return response.json()

    def delete(self, path):
        response = requests.delete(f"{self.url}{path}", headers=self.headers, timeout=30)
        response.raise_for_status()

    def queries(self) -> dict[str, dict]:
        return {query["name"]: query for query in self.get("/api/queries", params={"page_size": 100})["results"]}

    def query(self, query_id: int) -> dict:
        return self.get(f"/api/queries/{query_id}")

    def ensure_query(self, name: str, sql: str) -> dict:
        payload = {"name": name, "query": sql, "data_source_id": self.data_source_id, "options": {"parameters": []}}
        existing = self.queries().get(name)
        if existing:
            return self.post(f"/api/queries/{existing['id']}", payload)
        return self.post("/api/queries", payload)

    def ensure_chart(self, query: dict, spec: dict) -> int:
        mapping = {spec["x"]: "x"}
        mapping.update({name: "y" for name, _ in spec["series"]})
        mapping.update({name: "unused" for name in spec.get("unused", [])})
        options = {
            "globalSeriesType": "line",
            "legend": {"enabled": True},
            "xAxis": {"type": "-", "labels": {"enabled": True}},
            "series": {"stacking": None},
            "sortX": True,
            "columnMapping": mapping,
            "seriesOptions": {
                name: {"type": "line", "yAxis": axis, "zIndex": index}
                for index, (name, axis) in enumerate(spec["series"])
            },
        }
        if spec.get("y_titles"):
            options["yAxis"] = [
                {"type": "linear", "title": {"text": title}}
                for title in spec["y_titles"]
            ]
            options["yAxis"][1]["opposite"] = True
        existing = next(
            (v for v in query.get("visualizations", [])
             if v["name"] == "График" or v["type"] == "LINE"),
            None,
        )
        payload = {"type": "CHART", "name": "График", "options": options}
        if existing:
            return self.post(f"/api/visualizations/{existing['id']}", payload)["id"]
        payload["query_id"] = query["id"]
        return self.post("/api/visualizations", payload)["id"]

    def ensure_table(self, query: dict, items_per_page: int) -> int:
        options = {"itemsPerPage": items_per_page}
        existing = next((v for v in query.get("visualizations", []) if v["type"] == "TABLE"), None)
        payload = {"type": "TABLE", "name": "Таблица", "options": options}
        if existing:
            return self.post(f"/api/visualizations/{existing['id']}", payload)["id"]
        payload["query_id"] = query["id"]
        return self.post("/api/visualizations", payload)["id"]

    def ensure_counter(self, query: dict, name: str, label: str, row: int, suffix: str,
                       decimals: int, tooltip_format: str) -> int:
        options = {
            "counterColName": "current_value",
            "targetColName": "delta_text",
            "rowNumber": row,
            "targetRowNumber": row,
            "counterLabel": label,
            "stringDecimal": decimals,
            "stringDecChar": ",",
            "stringThouSep": " ",
            "stringSuffix": suffix,
            "tooltipFormat": tooltip_format,
        }
        existing = next(
            (v for v in query.get("visualizations", [])
             if v["type"] == "COUNTER" and v["name"] == name),
            None,
        )
        payload = {"type": "COUNTER", "name": name, "options": options}
        if existing:
            return self.post(f"/api/visualizations/{existing['id']}", payload)["id"]
        payload["query_id"] = query["id"]
        return self.post("/api/visualizations", payload)["id"]

    def dashboard(self, name: str) -> dict:
        for dashboard in self.get("/api/dashboards", params={"page_size": 100})["results"]:
            if dashboard["name"] == name and not dashboard.get("is_archived"):
                return self.get(f"/api/dashboards/{dashboard['slug']}")
        return self.post("/api/dashboards", {"name": name})

    def clear_widgets(self, dashboard: dict) -> None:
        for widget in dashboard.get("widgets", []):
            self.delete(f"/api/widgets/{widget['id']}")


def position(col: int, row: int, width: int, height: int) -> dict:
    return {
        "position": {
            "col": col,
            "row": row,
            "sizeX": width,
            "sizeY": height,
            "minSizeX": 1,
            "maxSizeX": GRID_COLUMNS,
            "minSizeY": 1,
            "maxSizeY": 1000,
            "autoHeight": False,
        }
    }


def main() -> None:
    url = os.environ.get("REDASH_URL", "http://127.0.0.1:5000")
    key = os.environ.get("REDASH_API_KEY")
    if not key:
        sys.exit("нужен REDASH_API_KEY")
    data_source_id = int(os.environ.get("REDASH_DATA_SOURCE_ID", "1"))

    redash = Redash(url, key, data_source_id)
    created = {}
    for name, sql in blocks().items():
        query = redash.ensure_query(name, sql)
        created[name] = query
        print(f"query {name}: {query['id']}")

    visualizations = {}
    keep = {}
    for name, query in created.items():
        fresh = redash.query(query["id"])
        kept = set()
        if name in CHARTS:
            kept.add(redash.ensure_chart(fresh, CHARTS[name]))
        if name in TABLES:
            kept.add(redash.ensure_table(fresh, TABLES[name]))
        if name == "Карточки":
            for counter_name, label, row, suffix, decimals, tooltip_format in COUNTERS:
                kept.add(redash.ensure_counter(fresh, counter_name, label, row, suffix, decimals, tooltip_format))
        keep[name] = kept

    for name, query in created.items():
        fresh = redash.query(query["id"])
        for visualization in fresh.get("visualizations", []):
            if visualization["id"] not in keep[name]:
                redash.delete(f"/api/visualizations/{visualization['id']}")
                print(f"removed visualization {visualization['id']} ({name})")

    for name, query in redash.queries().items():
        if name not in created:
            redash.delete(f"/api/queries/{query['id']}")
            print(f"removed query {name}")

    for name, query in created.items():
        fresh = redash.query(query["id"])
        for visualization in fresh.get("visualizations", []):
            if visualization["type"] == "COUNTER":
                visualizations[visualization["name"]] = visualization["id"]
            elif visualization["type"] == "CHART":
                visualizations[name] = visualization["id"]
            elif visualization["type"] == "TABLE":
                visualizations[name] = visualization["id"]

    dashboard = redash.dashboard("ML project panel")
    redash.clear_widgets(dashboard)
    for name, col, row, width, height in WIDGETS:
        redash.post(
            "/api/widgets",
            {
                "dashboard_id": dashboard["id"],
                "visualization_id": visualizations[name],
                "width": width,
                "options": position(col, row, width, height),
            },
        )
        print(f"widget {name}: {width}x{height} at {col},{row}")

    refreshed = redash.get(f"/api/dashboards/{dashboard['slug']}")
    redash.post(
        f"/api/dashboards/{dashboard['id']}",
        {"is_draft": False, "version": refreshed["version"]},
    )
    print(f"dashboard: {url}/dashboard/{dashboard['slug']}")


if __name__ == "__main__":
    main()
