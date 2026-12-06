import pytest
from unittest.mock import AsyncMock, patch
import httpx
from syntera_mcp.client import DataMateClient

@pytest.mark.asyncio
async def test_get_data_success():
    with patch('syntera_mcp.client.httpx.AsyncClient') as mock_client_class:
        mock_instance = AsyncMock()
        mock_client_class.return_value = mock_instance
        
        mock_response = AsyncMock()
        mock_response.json.return_value = {"result": "success"}
        mock_response.raise_for_status.return_value = None
        mock_instance.get.return_value = mock_response
        
        client = DataMateClient()
        result = await client.get_data("test query")
        
        assert result == {"result": "success"}
        mock_instance.get.assert_called_once_with("/data", params={"q": "test query"})

@pytest.mark.asyncio
async def test_get_data_http_error():
    with patch('syntera_mcp.client.httpx.AsyncClient') as mock_client_class:
        mock_instance = AsyncMock()
        mock_client_class.return_value = mock_instance
        
        mock_response = AsyncMock()
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError("error", request=AsyncMock(), response=AsyncMock())
        mock_instance.get.return_value = mock_response
        
        client = DataMateClient()
        with pytest.raises(httpx.HTTPStatusError):
            await client.get_data("test query")

@pytest.mark.asyncio
async def test_client_close():
    with patch('syntera_mcp.client.httpx.AsyncClient') as mock_client_class:
        mock_instance = AsyncMock()
        mock_client_class.return_value = mock_instance
        
        client = DataMateClient()
        await client.close()
        
        mock_instance.aclose.assert_called_once()
