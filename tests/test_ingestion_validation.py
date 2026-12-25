from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def device_headers():
    return {
        "x-device-id": "5",
        "x-device-key": "example-device-key",
    }


@pytest.fixture
def valid_payload():
    return {
        "sensor_id": 4,
        "readings": [
            {
                "reading": 5.24,
                "captured_at": datetime.now(timezone.utc).isoformat(),
            },
        ],
    }


@pytest.fixture
def mock_ingestion():
    with patch(
        "app.sensor.routes.ingest_readings", new_callable=AsyncMock
    ) as mocked_function:
        yield mocked_function


WATER_LEVEL_ENDPOINT = "/api/sensors/readings/water-level"


def assert_validation_error(body: dict, error_type: str, loc: list):
    assert body["status"] == "error"
    assert body["message"] == "Invalid request data"

    errors = body["data"]

    assert len(errors) == 1
    assert errors[0]["type"] == error_type
    assert errors[0]["loc"] == loc


def test_health_endpoint(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_missing_sensor_id_water_level_ingestion_endpoint(
    client,
    device_headers,
    valid_payload,
    mock_ingestion,
):
    del valid_payload["sensor_id"]

    response = client.post(
        WATER_LEVEL_ENDPOINT,
        json=valid_payload,
        headers=device_headers,
    )

    assert response.status_code == 422

    body = response.json()

    assert_validation_error(
        body,
        "missing",
        ["body", "sensor_id"],
    )

    mock_ingestion.assert_not_called()


def test_empty_readings_list_water_level_ingestion_endpoint(
    client,
    device_headers,
    valid_payload,
    mock_ingestion,
):
    valid_payload["readings"] = []

    response = client.post(
        WATER_LEVEL_ENDPOINT,
        headers=device_headers,
        json=valid_payload,
    )

    assert response.status_code == 422

    body = response.json()

    assert_validation_error(
        body,
        "too_short",
        ["body", "readings"],
    )

    mock_ingestion.assert_not_called()


def test_non_numeric_reading_list_water_level_ingestion_endpoint(
    client,
    device_headers,
    valid_payload,
    mock_ingestion,
):
    valid_payload["readings"][0]["reading"] = "hello-world"

    response = client.post(
        WATER_LEVEL_ENDPOINT,
        headers=device_headers,
        json=valid_payload,
    )

    assert response.status_code == 422

    body = response.json()

    assert_validation_error(
        body,
        "float_parsing",
        ["body", "readings", 0, "reading"],
    )

    mock_ingestion.assert_not_called()


def test_missing_capture_timestamp_water_level_ingestion_endpoint(
    client,
    device_headers,
    valid_payload,
    mock_ingestion,
):
    del valid_payload["readings"][0]["captured_at"]

    response = client.post(
        WATER_LEVEL_ENDPOINT,
        headers=device_headers,
        json=valid_payload,
    )

    assert response.status_code == 422

    body = response.json()

    assert_validation_error(
        body,
        "missing",
        ["body", "readings", 0, "captured_at"],
    )

    mock_ingestion.assert_not_called()


def test_old_capture_timestamp_water_level_ingestion_endpoint(
    client,
    device_headers,
    valid_payload,
    mock_ingestion,
):
    valid_payload["readings"][0]["captured_at"] = (
        datetime.now(timezone.utc) - timedelta(hours=7)
    ).isoformat()

    response = client.post(
        WATER_LEVEL_ENDPOINT,
        headers=device_headers,
        json=valid_payload,
    )

    assert response.status_code == 422

    body = response.json()

    assert_validation_error(
        body,
        "value_error",
        ["body", "readings", 0, "captured_at"],
    )
    assert (
        body["data"][0]["msg"]
        == "Value error, captured_at is older than 6h buffer window"
    )

    mock_ingestion.assert_not_called()


def test_future_capture_timestamp_water_level_ingestion_endpoint(
    client,
    device_headers,
    valid_payload,
    mock_ingestion,
):
    valid_payload["readings"][0]["captured_at"] = (
        datetime.now(timezone.utc) + timedelta(minutes=5)
    ).isoformat()

    response = client.post(
        WATER_LEVEL_ENDPOINT,
        headers=device_headers,
        json=valid_payload,
    )

    assert response.status_code == 422

    body = response.json()

    assert_validation_error(
        body,
        "value_error",
        ["body", "readings", 0, "captured_at"],
    )
    assert (
        body["data"][0]["msg"]
        == "Value error, captured_at is in the future - check device clock"
    )

    mock_ingestion.assert_not_called()


def test_excess_readings_water_level_ingestion_endpoint(
    client,
    device_headers,
    valid_payload,
    mock_ingestion,
):
    valid_payload["readings"] = [
        {
            "reading": i,
            "captured_at": (
                datetime.now(timezone.utc) - timedelta(seconds=30)
            ).isoformat(),
        }
        for i in range(401)
    ]

    response = client.post(
        WATER_LEVEL_ENDPOINT,
        headers=device_headers,
        json=valid_payload,
    )

    assert response.status_code == 422

    body = response.json()

    assert_validation_error(
        body,
        "too_long",
        ["body", "readings"],
    )

    mock_ingestion.assert_not_called()


def test_valid_water_level_ingestion_endpoint(
    client,
    device_headers,
    valid_payload,
    mock_ingestion,
):
    mock_ingestion.return_value = (1, 1)

    response = client.post(
        WATER_LEVEL_ENDPOINT, headers=device_headers, json=valid_payload
    )

    assert response.status_code == 201

    body = response.json()

    assert body["status"] == "success"

    data = body["data"]

    assert data == {"received": 1, "inserted": 1}

    mock_ingestion.assert_awaited_once()

    arguments = mock_ingestion.await_args.kwargs

    assert arguments["esp32_id"] == int(device_headers["x-device-id"])
    assert arguments["device_key"] == device_headers["x-device-key"]
    assert arguments["reading_sensor_id"] == valid_payload["sensor_id"]
    assert len(arguments["readings"]) == 1
    assert arguments["readings"][0].reading == valid_payload["readings"][0]["reading"]
    assert arguments["readings"][0].captured_at == datetime.fromisoformat(
        valid_payload["readings"][0]["captured_at"]
    )


def test_missing_device_id_header(
    client,
    device_headers,
    valid_payload,
    mock_ingestion,
):
    del device_headers["x-device-id"]

    response = client.post(
        WATER_LEVEL_ENDPOINT,
        headers=device_headers,
        json=valid_payload,
    )

    assert response.status_code == 422

    body = response.json()

    assert_validation_error(
        body,
        "missing",
        ["header", "x-device-id"],
    )

    mock_ingestion.assert_not_called()


def test_missing_device_key_header(
    client,
    device_headers,
    valid_payload,
    mock_ingestion,
):
    del device_headers["x-device-key"]

    response = client.post(
        WATER_LEVEL_ENDPOINT,
        headers=device_headers,
        json=valid_payload,
    )

    assert response.status_code == 422

    body = response.json()

    assert_validation_error(
        body,
        "missing",
        ["header", "x-device-key"],
    )

    mock_ingestion.assert_not_called()
