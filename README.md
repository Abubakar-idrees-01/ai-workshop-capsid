# AI Workshop (Capsid)

Workspace for an AI agents workshop. Starts with a minimal agent: Claude, two tools, and a hand-written agent loop.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then put your Anthropic API key in .env
```

## Run

```bash
python agent.py "What is 17.5% of 2340, and what time is it?"
```

## How `agent.py` works

1. **Tools**: plain Python functions (`calculator`, `get_current_time`).
2. **Tool descriptions**: JSON schemas that tell Claude what each tool does.
3. **Agent loop**: send the task, and if Claude asks for a tool, run it and send back the result. Repeat until Claude gives a final answer.

To add a tool, write the function, add it to `TOOL_FUNCTIONS` and describe it in `TOOLS`.
