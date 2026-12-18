# Databricks notebook source
# DBTITLE 1,One OBO token for an LLM and an MCP
# MAGIC %md
# MAGIC ## One OBO token for an LLM and an MCP
# MAGIC
# MAGIC The token from the OBO exchange (Path 3 in `02_sp_obo_auth_patterns`, or `02c_obo_entra_id`) works for every
# MAGIC service behind AI Gateway. Only the URL changes:
# MAGIC
# MAGIC | Service | URL |
# MAGIC |---|---|
# MAGIC | LLM (Model Service) | `https://<workspace>/ai-gateway/mlflow/v1/chat/completions` |
# MAGIC | MCP service | `https://<workspace>/ai-gateway/mcp-services/<catalog>.<schema>.<service>` |
# MAGIC
# MAGIC This notebook gives an LLM the tools of the built-in Atlassian connector (`system.ai.atlassian`) and runs a
# MAGIC tool-calling loop. Every LLM call and every tool call runs as the signed-in user, so per-user grants, rate
# MAGIC limits, guardrails and usage tracking apply to both. The connector reaches Atlassian with the user's own Atlassian
# MAGIC account; it never sees the Databricks token.
# MAGIC
# MAGIC Prerequisites:
# MAGIC - An OBO token for the user (from either notebook above).
# MAGIC - `EXECUTE` on the Model Service and the MCP service. Every user has it on `system.ai` by default.
# MAGIC - The user has signed in to Atlassian once for this connector. If they haven't, the first tool call stops with
# MAGIC   error `-32006`, and the cell prints the sign-in link.

# COMMAND ----------

# DBTITLE 1,Configuration
import json

import requests
from openai import OpenAI

WORKSPACE_URL = "https://<your-workspace>.cloud.databricks.com"
MODEL = "system.ai.claude-sonnet-5-5"  # or a Model Service you created, e.g. "main.my_team.chat"
MCP_SERVICE = "system.ai.atlassian"
MCP_URL = f"{WORKSPACE_URL}/ai-gateway/mcp-services/{MCP_SERVICE}"

# The user's Databricks token from the OBO exchange. Not an SP token: that would run every call as the SP.
user_access_token = "<PASTE_THE_OBO_TOKEN_HERE>"

me = requests.get(f"{WORKSPACE_URL}/api/2.0/preview/scim/v2/Me",
                  headers={"Authorization": f"Bearer {user_access_token}"})
me.raise_for_status()
print("Token runs as:", me.json()["userName"])

# COMMAND ----------

# DBTITLE 1,MCP over the gateway, with its error codes
# MAGIC %md
# MAGIC ### MCP calls and the gateway's error codes
# MAGIC
# MAGIC The calls below are plain JSON-RPC over HTTP, so the gateway's errors stay visible. When the gateway stops a
# MAGIC tool call, it returns one of these codes:
# MAGIC
# MAGIC | Code | Meaning | What to do |
# MAGIC |---|---|---|
# MAGIC | `-32006` | The user hasn't signed in to the provider yet. The error has **no sign-in link** | Send the user to `https://<workspace>/mcp-service-login?name=<service>`, once per user |
# MAGIC | `-32007` | No permission on the MCP service | Grant `EXECUTE` on the service to the user or a group |
# MAGIC | `-32003` | Blocked by a service policy (guardrail) | Check the service's policies |
# MAGIC | `-32042` | A service policy returned ASK: the call needs the user's approval | Show the user the approval URL from `error.data.elicitations[].url`, then retry the call |

# COMMAND ----------

# DBTITLE 1,MCP helpers
class GatewayStop(Exception):
    """The gateway stopped an MCP call: sign-in needed, no permission, blocked, or approval needed."""

    def __init__(self, code, message, url=None):
        super().__init__(f"[{code}] {message}" + (f"\n  -> {url}" if url else ""))
        self.code, self.url = code, url


def mcp_rpc(method: str, params: dict) -> dict:
    r = requests.post(
        MCP_URL,
        json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params},
        headers={"Authorization": f"Bearer {user_access_token}",  # the same token as the LLM calls
                 "Accept": "application/json, text/event-stream"},
    )
    body = r.text
    if body.lstrip().startswith(("event:", "data:")):  # Streamable HTTP may answer as server-sent events
        body = next(line[5:] for line in body.splitlines() if line.startswith("data:"))
    msg = json.loads(body)
    if "error" in msg:
        err = msg["error"]
        urls = [e["url"] for e in (err.get("data") or {}).get("elicitations", []) if e.get("url")]
        if err.get("code") == -32006 and not urls:
            urls = [f"{WORKSPACE_URL}/mcp-service-login?name={MCP_SERVICE}"]
        raise GatewayStop(err.get("code"), err.get("message", ""), urls[0] if urls else None)
    return msg["result"]


def mcp_call(name: str, arguments: dict) -> str:
    result = mcp_rpc("tools/call", {"name": name, "arguments": arguments})
    return " ".join(c.get("text", "") for c in result.get("content", []))


# The connector exposes about 20 read-only tools. Built-in connectors can't be narrowed at the gateway (tool
# selection only applies to MCP services you register), so pick the tools the LLM sees here.
ALLOWED_TOOLS = {"getAccessibleAtlassianResources", "searchJiraIssuesUsingJql"}
tools = [{"type": "function",
          "function": {"name": t["name"], "description": t.get("description", ""), "parameters": t["inputSchema"]}}
         for t in mcp_rpc("tools/list", {})["tools"] if t["name"] in ALLOWED_TOOLS]
print("Tools for the LLM:", [t["function"]["name"] for t in tools])

# COMMAND ----------

# DBTITLE 1,Tool-calling loop, as the user
llm = OpenAI(api_key=user_access_token, base_url=f"{WORKSPACE_URL}/ai-gateway/mlflow/v1")


def text_of(content) -> str:
    """A string, or a list of parts (reasoning + text) when Claude reasons before answering."""
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if p.get("type") == "text")
    return content or ""


messages = [
    {"role": "system", "content": "Use the Jira tools to answer. Get the cloudId first. Be brief."},
    {"role": "user", "content": "Which Jira issues are assigned to me, and what status is each in?"},
]
while True:
    msg = llm.chat.completions.create(model=MODEL, max_tokens=1024, tools=tools,
                                      messages=messages).choices[0].message
    if not msg.tool_calls:
        break
    messages.append(msg.model_dump(exclude_none=True))
    for call in msg.tool_calls:  # each tool call goes through the gateway as the user
        print("Tool call:", call.function.name, call.function.arguments)
        try:
            output = mcp_call(call.function.name, json.loads(call.function.arguments or "{}"))
        except GatewayStop as stop:
            if stop.code in (-32006, -32042):  # needs the user: sign in or approve, then rerun this cell
                raise
            output = f"The gateway stopped this tool call: {stop}"  # let the LLM explain the denial
        messages.append({"role": "tool", "tool_call_id": call.id, "content": output})

print(text_of(msg.content))
