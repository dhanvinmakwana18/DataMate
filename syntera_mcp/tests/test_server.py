import pytest
from unittest.mock import AsyncMock, patch, MagicMock
from syntera_mcp.server import list_tools, call_tool
from mcp.types import Tool, TextContent

@pytest.mark.asyncio
async def test_list_tools():
    tools = await list_tools()
    assert len(tools) == 1
    assert tools[0].name == "query_datamate"

@pytest.mark.asyncio
async def test_call_tool_query_datamate():
    with patch('syntera_mcp.server.datamate_client') as mock_client, \
         patch('syntera_mcp.server.nemotron') as mock_nemotron:
         
        mock_client.get_data = AsyncMock(return_value={"raw": "data"})
        mock_nemotron.process_data = MagicMock(return_value={"processed": "data"})
        
        result = await call_tool("query_datamate", {"query": "test"})
        
        assert len(result) == 1
        assert isinstance(result[0], TextContent)
        assert result[0].text == "{'processed': 'data'}"
        
        mock_client.get_data.assert_called_once_with("test")
        mock_nemotron.process_data.assert_called_once_with({"raw": "data"})

@pytest.mark.asyncio
async def test_call_tool_missing_query():
    with pytest.raises(ValueError, match="Query is required"):
        await call_tool("query_datamate", {})

@pytest.mark.asyncio
async def test_call_tool_unknown_tool():
    with pytest.raises(ValueError, match="Unknown tool: invalid_tool"):
        await call_tool("invalid_tool", {})

@pytest.mark.asyncio
async def test_call_tool_query_datamate_error():
    with patch('syntera_mcp.server.datamate_client') as mock_client:
        mock_client.get_data = AsyncMock(side_effect=Exception("API failure"))
        
        result = await call_tool("query_datamate", {"query": "test"})
        
        assert len(result) == 1
        assert isinstance(result[0], TextContent)
        assert result[0].text == "Error: API failure"
