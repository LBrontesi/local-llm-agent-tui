"""Shared data structures for the agent's tools.

Here we define the "shapes" that every tool uses to talk to the agent loop in
agent.py:
- `Tool`: the complete description of a tool (name, description, arguments
  schema and function to run).
- `ToolResult`: the STRUCTURED result of a tool call.

This is the same pattern as the "Pi" framework (which uses AgentTool objects
with an explicit schema and structured results), adapted to Python. The
existing tools in tools.py remain plain functions; this module is the model
for anyone who wants to create new tools with the richer structure.
"""

from dataclasses import dataclass, field
from typing import Callable


@dataclass
class ToolResult:
    """Structured result of a tool call.

    Unlike a plain string, the result also carries CONTEXT information that
    the loop can use without confusing it with the text sent to the model:

    - `content`:   the text the model (LLM) will read. It is the ONLY thing
                   sent to the model as the tool's response.
    - `details`:   additional metadata (e.g. the query used, the number of
                   results). They serve logging/debugging, and are NOT sent
                   to the model.
    - `is_error`:  True if the call failed. This way the loop immediately
                   distinguishes an error from a real result, without having
                   to interpret the text. (Equivalent of Pi's error flag.)
    """

    content: str
    details: dict = field(default_factory=dict)
    is_error: bool = False


@dataclass
class Tool:
    """Complete description of a tool (the equivalent of Pi's AgentTool).

    Fields:
    - `name`:        the name the model uses to invoke the tool.
    - `description`: what the model reads to understand WHEN to use it.
    - `parameters`:  the EXPLICIT JSON schema of the arguments. By writing it
                     by hand we control exactly which arguments the tool
                     accepts, which are mandatory and the description of each:
                     we don't let the harness infer it from the type hints.
    - `func`:        the Python function that does the real work.
    - `requires_confirmation`: if True, the loop should ask the user for
                     confirmation before running (not used by the loop yet,
                     but it is Pi's control model).
    """

    name: str
    description: str
    parameters: dict
    func: Callable
    requires_confirmation: bool = False

    def to_schema(self) -> dict:
        """Convert the Tool into the JSON schema the DeepSeek API expects.

        DeepSeek (like OpenAI) wants a dict with this shape:

            {
                "type": "function",
                "function": {
                    "name": ...,
                    "description": ...,
                    "parameters": {...},
                },
            }

        This method builds that dict from the Tool's fields, so agent.py can
        add the tool to the `tools=` list without duplicating the description
        by hand.
        """
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }
