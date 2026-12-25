import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

from app.auth.services import hash_password
from app.sensor.services import _authenticate_device
from app.sensor.models import SensorType
from datetime import datetime, timezone


@pytest.fixture
def session_and_result():
    session = Mock()
    query_result = Mock()
    
    session.exec = AsyncMock(return_value=query_result)
    
    return session, query_result

def test_authenticate_non_existent_device(session_and_result):
    session, query_result = session_and_result
    device_id = 4
    device_key = "example-key"
    
    query_result.first.return_value = None
    
    with pytest.raises(ValueError, match="Invalid device credentials"):
        asyncio.run(_authenticate_device(device_id, device_key, session))
    
    session.exec.assert_awaited_once()
    query_result.first.assert_called_once()


def test_authenticate_device_without_stored_key(session_and_result):
    session, query_result = session_and_result

    device_id = 4
    device_key = "example-device-key"
    device = Mock()
    device.id = 4
    device.device_key = None
    
    query_result.first.return_value = device

    with pytest.raises(ValueError, match="Invalid device credentials"):
        asyncio.run(_authenticate_device(device_id, device_key, session))

    session.exec.assert_awaited_once()
    query_result.first.assert_called_once()


def test_authenticate_device_with_incorrect_key(session_and_result):
    session, query_result = session_and_result
    
    device_id = 4
    correct_key = "example-device-key"
    incorrect_key = "wrong-device-key"
    
    device = Mock()
    device.id = 4
    device.device_key = hash_password(correct_key)
    
    query_result.first.return_value = device
    
    with pytest.raises(ValueError, match="Invalid device credentials"):
        asyncio.run(_authenticate_device(device_id, incorrect_key, session))
        
    
    session.exec.assert_awaited_once()
    query_result.first.assert_called_once()
        
        
def test_authenticate_device_with_correct_key(session_and_result):
    session, query_result = session_and_result
        
    device_id = 4
    correct_key = "example-device-key"
    
    device = Mock()
    device.id = 4
    device.device_key = hash_password(correct_key)
    
    query_result.first.return_value = device
    
    esp32 = asyncio.run(_authenticate_device(device_id, correct_key, session))
    
    
    assert esp32 is device
    
    session.exec.assert_awaited_once()
    query_result.first.assert_called_once()