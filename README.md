
# MCP Research Server Demo

This repository contains a demo implementation of an **MCP (Model Context Protocol) server and clients**, based on a Deeplearning.ai course.

The original code has been **modified to work with OpenAI models and the ChatGPT tool schema**, instead of Anthropic’s implementation.

## Overview

The MCP server exposes a set of tools that allow a language model to:

- Search and retrieve papers from **arXiv**
- Extract structured information from papers

These tools can be invoked by ChatGPT via the MCP protocol to summarize the papepr or for research-oriented tasks.

## Project Structure

- `research_server.py` – MCP server exposing arXiv-related tools
- `mcp_chatbot.py` – MCP Client that connect to the local research_server and to a couple of extra MCP servers
- `server_config.json` – Config json with details of the MCP servers.
- Dependencies are managed with **uv**


## Prerequisites

- Python 3.11
- Node.js to run the MCP inspector
- Uv as a package manager.

## Setup

### Create the virtual environment and install depencies

```bash
uv init
uv sync
```

### Create a .env file with the openai-key

### Activate the virtual enviroment (on MAC)
```bash
source .venv/bin/activate 
```

# Add new packages
```bash
uv add [package_name]
```

#  Run the mcp server inspector
```bash
npx @modelcontextprotocol/inspector uv run research_server.py
```

#  Run the client
```bash
uv run mcp_chatbot.py
```