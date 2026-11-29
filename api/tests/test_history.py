import csv
import io
from datetime import datetime

import pytest

from tests.conftest import make_image, upload


def _seed(client):
    """3 red (AnnualCrop) + 2 green (Forest) predictions."""
    for color in [(255, 0, 0)] * 3 + [(0, 255, 0)] * 2:
        upload(client, make_image(color))


def test_list_newest_first_with_paging(client):
    _seed(client)
    page = client.get("/predictions", params={"limit": 2, "offset": 0}).json()
    assert page["total"] == 5
    assert len(page["items"]) == 2
    ids = [p["id"] for p in page["items"]]
    assert ids == sorted(ids, reverse=True)

    last = client.get("/predictions", params={"limit": 2, "offset": 4}).json()
    assert len(last["items"]) == 1


def test_filter_by_label(client):
    _seed(client)
    page = client.get("/predictions", params={"label": "Forest"}).json()
    assert page["total"] == 2
    assert {p["label"] for p in page["items"]} == {"Forest"}


def test_limit_validation(client):
    assert client.get("/predictions", params={"limit": 0}).status_code == 422
    assert client.get("/predictions", params={"limit": 101}).status_code == 422


def test_get_and_delete(client):
    created = upload(client, make_image()).json()
    assert client.get(f"/predictions/{created['id']}").json()["label"] == "AnnualCrop"

    assert client.delete(f"/predictions/{created['id']}").status_code == 204
    assert client.get(f"/predictions/{created['id']}").status_code == 404
    assert client.delete(f"/predictions/{created['id']}").status_code == 404


def test_created_at_is_timezone_aware(client):
    created = upload(client, make_image()).json()
    # regression: sqlite dropped tzinfo and the UI showed UTC as local time
    fetched = client.get(f"/predictions/{created['id']}").json()
    assert datetime.fromisoformat(fetched["created_at"]).tzinfo is not None


def _parse_csv(response):
    return list(csv.reader(io.StringIO(response.text)))


def test_export_csv_has_header_and_all_rows(client):
    _seed(client)
    res = client.get("/predictions/export.csv")
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("text/csv")
    assert "attachment" in res.headers["content-disposition"]
    assert ".csv" in res.headers["content-disposition"]

    rows = _parse_csv(res)
    assert rows[0] == [
        "id",
        "filename",
        "label",
        "confidence",
        "top_k",
        "model_name",
        "latency_ms",
        "created_at",
    ]
    assert len(rows) == 1 + 5
    # newest first, same order as /predictions
    ids = [int(r[0]) for r in rows[1:]]
    assert ids == sorted(ids, reverse=True)
    assert rows[1][2] == "Forest"
    assert rows[1][5] == "tiny_test_model"


def test_export_csv_ignores_paging_but_respects_label(client):
    _seed(client)
    rows = _parse_csv(client.get("/predictions/export.csv", params={"label": "Forest"}))
    assert len(rows) == 1 + 2
    assert {r[2] for r in rows[1:]} == {"Forest"}
    # label filter shows up in the suggested file name
    disposition = client.get("/predictions/export.csv", params={"label": "Forest"}).headers[
        "content-disposition"
    ]
    assert "_Forest_" in disposition


def test_export_csv_empty_history_only_header(client):
    rows = _parse_csv(client.get("/predictions/export.csv"))
    assert len(rows) == 1


def test_export_csv_top_k_and_timestamp_format(client):
    created = upload(client, make_image((255, 0, 0))).json()
    row = _parse_csv(client.get("/predictions/export.csv"))[1]
    first_label, first_prob = row[4].split(";")[0].split(":")
    assert first_label == created["top_k"][0]["label"]
    assert float(first_prob) == pytest.approx(created["top_k"][0]["probability"], abs=1e-4)
    # tz-aware ISO timestamp, so spreadsheets/pandas don't guess the zone
    assert datetime.fromisoformat(row[7]).tzinfo is not None


def test_export_csv_quotes_commas_and_blocks_formula_injection(client):
    upload(client, make_image(), name="=SUM(1+1),evil.png")
    row = _parse_csv(client.get("/predictions/export.csv"))[1]
    # comma stays inside one cell and the leading = is neutralised
    assert row[1] == "'=SUM(1+1),evil.png"


def test_export_csv_route_not_shadowed_by_id_route(client):
    # regression guard: "/predictions/{id}" must not capture "export.csv"
    assert client.get("/predictions/export.csv").status_code != 422
    assert client.get("/predictions/999").status_code == 404
