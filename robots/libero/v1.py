"""LIBERO-PRO evaluation without cross-episode experience."""
from __future__ import annotations

from functools import wraps
from pathlib import Path

from robots.libero import prompt_bundle
from robots.libero.prompts import system
from rpent.context.prompt_utils import Numbered
from rpent.envs.prompt_bundle import PromptBundle
from rpent.tools import common

MEMORY = Path("resources/libero/memory/MEMORY.md")


def prepare_resources(output_dir: Path) -> None:
    memory = output_dir / MEMORY
    memory.parent.mkdir(parents=True)
    memory.touch(exist_ok=False)


def _system_prompt():
    prompt = prompt_bundle.system_prompt()
    del prompt["PROVEN LEVERS & LESSONS — libero_10_task seed-0 sweep solved 9/10 (READ THIS)"]
    prompt["ROLE AND EVALUATION"] = system.ROLE_AND_EVALUATION.split(" Use the PROVEN LEVERS", 1)[0]
    rules = system.RULES.replace("and the relevant memory/guides BEFORE your first\n  primitive", "before your first primitive")
    prompt["RULES (NON-NEGOTIABLE)"] = rules.replace(
        "Do NOT infer the task from object names, from sibling\n   recipes, or by guessing a task_map index — those caused wrong-task runs in the\n   past.",
        "Use the current task language to select the target.",
    )
    prompt["LOCALIZATION — how to get an object's world xyz WITHOUT GT coords"] = (
        system.LOCALIZATION.split("\n\nALWAYS apply", 1)[0]
        + "\n\nDetermine manipulation offsets from the current observations and verify visually."
    )
    prompt["KEY HYPERPARAMETERS"] = "\n".join(
        line for line in system.KEY_HYPERPARAMETERS.splitlines()
        if not line.startswith("- BOWL:")
    )
    # Replace the three baseline steps that read the memory index, guides with
    # historical strategies, and reference trajectories. Reuse live execution.
    prompt["WORKFLOW"] = Numbered((
        f"Read the empty `{MEMORY.as_posix()}` placeholder. Use the current episode's "
        "task language, observations, and tool responses to plan and execute.",
        *system.WORKFLOW_STEPS[3:],
    ))
    return prompt


def _user_prompt():
    prompt = prompt_bundle.user_prompt()
    prompt["BEGIN"] = (
        f"Read `{MEMORY.as_posix()}`, then call `view_env_state({{\"step\": 0}})` "
        "and inspect `agentview_high.png`. Localize the target, then plan and execute."
    )
    return prompt


PROMPTS = PromptBundle(system=_system_prompt, user=_user_prompt)


def scope_file_tools(toolkit, output_dir: Path) -> None:
    """Keep the same MCP file tools, scoped to the current episode."""
    root = output_dir.resolve()

    def scoped(handler, *, write: bool):
        @wraps(handler)
        def call(path: str = "", **kwargs):
            target = (root / path).resolve()
            if not target.is_relative_to(root):
                return {"error": "Path is outside this episode's output directory."}
            relative = target.relative_to(root)
            if relative.parts and relative.parts[0] == ".codex":
                return {"error": "Codex session files are internal."}
            if write and (not relative.parts or relative.parts[0] == "resources"):
                return {"error": "The episode's resource directory is read-only."}
            return handler(path=str(target), **kwargs)

        return call

    descriptions = {
        "read_text_file": "Read a UTF-8 file from this episode, including the empty memory placeholder.",
        "list_dir": "List files in this episode's output directory or a subdirectory.",
        "write_text_file": "Save a working recipe or final audit in this episode's output directory.",
    }
    for spec in common.TOOLS_SPEC:
        name = spec["name"]
        if name in descriptions:
            toolkit.add_tool(
                name,
                {**spec, "description": descriptions[name]},
                scoped(common.TOOL_HANDLERS[name], write=name == "write_text_file"),
            )
