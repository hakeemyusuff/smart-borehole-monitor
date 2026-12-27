import asyncio
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, Mock, call, patch

import pytest

from app.sensor.models import SensorStatus, SensorType
from app.sensor.schemas import ReadingIn
from app.sensor.services import ingest_readings


@pytest.fixture
def valid_arguments():
    return {
        "esp32_id": 8,
        "reading_sensor_id": 4,
        "device_key": "example-device-key",
        "readings": [
            ReadingIn(
                reading=5.24,
                captured_at=datetime.now(timezone.utc),
            )
        ],
    }


@pytest.fixture
def session_and_result():
    session = Mock()
    query_result = Mock()

    session.exec = AsyncMock(return_value=query_result)
    session.commit = AsyncMock()

    return session, query_result


@pytest.fixture
def mock_authentication():
    with patch(
        "app.sensor.services._authenticate_device", new_callable=AsyncMock
    ) as mocked_function:
        yield mocked_function


def test_ingestion_rejects_non_existent_sensor(
    session_and_result,
    mock_authentication,
    valid_arguments,
):
    session, query_result = session_and_result

    device = Mock()
    device.borehole_id = 5

    mock_authentication.return_value = device
    query_result.first.return_value = None

    with pytest.raises(ValueError, match="Reading Sensor not found"):
        asyncio.run(
            ingest_readings(
                esp32_id=valid_arguments["esp32_id"],
                reading_sensor_id=valid_arguments["reading_sensor_id"],
                device_key=valid_arguments["device_key"],
                readings=valid_arguments["readings"],
                expected_type=SensorType.PRESSURE_TRANSDUCER,
                session=session,
            )
        )

    mock_authentication.assert_awaited_once()
    session.exec.assert_awaited_once()
    query_result.first.assert_called_once()
    session.add.assert_not_called()
    session.commit.assert_not_called()


def test_ingestion_rejects_sensor_from_another_borehole(
    session_and_result,
    mock_authentication,
    valid_arguments,
):
    session, query_result = session_and_result

    producing_sensor = Mock()
    producing_sensor.borehole_id = 9
    producing_sensor.type = SensorType.PRESSURE_TRANSDUCER
    esp32 = Mock()
    esp32.borehole_id = 5

    query_result.first.return_value = producing_sensor
    mock_authentication.return_value = esp32

    with pytest.raises(
        ValueError,
        match="Sensor does not belong to this device's borehole",
    ):
        asyncio.run(
            ingest_readings(
                esp32_id=valid_arguments["esp32_id"],
                reading_sensor_id=valid_arguments["reading_sensor_id"],
                device_key=valid_arguments["device_key"],
                readings=valid_arguments["readings"],
                expected_type=SensorType.PRESSURE_TRANSDUCER,
                session=session,
            )
        )

    mock_authentication.assert_awaited_once()
    session.exec.assert_awaited_once()
    query_result.first.assert_called_once()
    session.add.assert_not_called()
    session.commit.assert_not_called()


def test_ingestion_rejects_incorrect_sensor_type(
    session_and_result,
    mock_authentication,
    valid_arguments,
):
    session, query_result = session_and_result

    producing_sensor = Mock()
    producing_sensor.borehole_id = 5
    producing_sensor.type = SensorType.FLOW_METER
    esp32 = Mock()
    esp32.borehole_id = 5

    query_result.first.return_value = producing_sensor
    mock_authentication.return_value = esp32

    with pytest.raises(
        ValueError,
        match="Endpoint expected pressure_transducer, got flow_meter",
    ):
        asyncio.run(
            ingest_readings(
                esp32_id=valid_arguments["esp32_id"],
                reading_sensor_id=valid_arguments["reading_sensor_id"],
                device_key=valid_arguments["device_key"],
                readings=valid_arguments["readings"],
                expected_type=SensorType.PRESSURE_TRANSDUCER,
                session=session,
            )
        )

    mock_authentication.assert_awaited_once()
    session.exec.assert_awaited_once()
    query_result.first.assert_called_once()
    session.add.assert_not_called()
    session.commit.assert_not_called()


def test_ingestion_accepts_authorised_sensor(
    session_and_result,
    mock_authentication,
    valid_arguments,
):
    session, query_result = session_and_result
    insertion_result = Mock()

    producing_sensor = Mock()
    producing_sensor.id = valid_arguments["reading_sensor_id"]
    producing_sensor.borehole_id = 5
    producing_sensor.status = SensorStatus.INACTIVE
    producing_sensor.type = SensorType.PRESSURE_TRANSDUCER
    esp32 = Mock()
    esp32.id = valid_arguments["esp32_id"]
    esp32.borehole_id = 5
    esp32.status = SensorStatus.INACTIVE

    query_result.first.return_value = producing_sensor
    insertion_result.all.return_value = [101]
    mock_authentication.return_value = esp32

    session.exec.side_effect = [query_result, insertion_result]

    received, inserted = asyncio.run(
        ingest_readings(
            esp32_id=valid_arguments["esp32_id"],
            reading_sensor_id=valid_arguments["reading_sensor_id"],
            device_key=valid_arguments["device_key"],
            readings=valid_arguments["readings"],
            expected_type=SensorType.PRESSURE_TRANSDUCER,
            session=session,
        )
    )

    now = datetime.now(timezone.utc)

    assert received == len(valid_arguments["readings"])
    assert inserted == 1
    assert producing_sensor.status == SensorStatus.ACTIVE
    assert esp32.status == SensorStatus.ACTIVE
    assert abs(now - esp32.last_seen) < timedelta(seconds=5)
    assert abs(now - producing_sensor.last_seen) < timedelta(seconds=5)

    mock_authentication.assert_awaited_once()
    assert session.exec.await_count == 2
    query_result.first.assert_called_once()
    insertion_result.all.assert_called_once()
    assert session.add.call_args_list == [
        call(producing_sensor),
        call(esp32),
    ]
    session.commit.assert_awaited_once()
