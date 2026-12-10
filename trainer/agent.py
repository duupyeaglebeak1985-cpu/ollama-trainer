import json

from .tools import TOOLS, execute_tool

MAX_STEPS = 8

SYSTEM_PROMPT = (
    "You are an agent being trained to use tools. You have tools for arithmetic, safe "
    "Python expression evaluation, text analysis, fact lookup (run list_datasets to see "
    "available datasets), file access, unit conversion, date arithmetic, base conversion "
    "and sorting. Answer the user's request. Whenever a tool can compute or look up the "
    "answer, call the tool instead of answering from memory. Once you have the "
    "information you need, reply with a short final answer that includes the concrete "
    "result."
)


def run_agent(client, model, messages, emit, max_steps=MAX_STEPS):
    tools_used = []
    for step in range(1, max_steps + 1):
        emit("status", f"Running agent - step {step}")
        response = client.chat(model, messages, TOOLS)
        message = response.get("message", {})
        messages.append(message)
        content = message.get("content") or ""
        if content:
            emit("assistant", content)
        calls = message.get("tool_calls") or []
        if not calls:
            return content, tools_used
        for call in calls:
            function = call.get("function", {})
            name = function.get("name", "")
            args = function.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            emit("tool_call", f"tool call -> {name}({json.dumps(args, ensure_ascii=False)})")
            tools_used.append(name)
            try:
                result = execute_tool(name, args)
            except Exception as exc:
                result = f"Tool error: {exc}"
            emit("tool_result", f"tool result -> {result}")
            messages.append({"role": "tool", "content": str(result)})
    emit("status", "Stopped: maximum number of tool steps reached.")
    return "", tools_used
