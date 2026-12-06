# Syntera MCP Brain

The Model Context Protocol (MCP) server for Syntera DataMate.
This server allows frontier LLM clients (Claude Desktop, Cursor, Continue) to natively call DataMate's autonomous data science pipelines.

## Setup

1. Install dependencies:
```bash
pip install -e .
```

2. Add your API keys to `.env`:
```bash
DATAMATE_API_URL=http://localhost:8000
DATAMATE_API_KEY=your_key
NEMOTRON_API_KEY=your_key
```

3. Add to Claude Desktop (`claude_desktop_config.json`):
```json
{
  "mcpServers": {
    "syntera-brain": {
      "command": "python",
      "args": ["-m", "syntera_mcp"]
    }
  }
}
```
