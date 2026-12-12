"""Benchmark report serializer enforcing required provenance and metadata headers."""
import json
import os
import platform
import subprocess
import sys
from importlib import metadata
from typing import Any, Dict, List

REQUIRED_REPORT_FIELDS = (
    "code_revision",
    "dataset_version",
    "dataset_size",
    "annotation_status",
    "model_id",
    "runtime_config",
    "environment",
    "metric_definitions",
    "results",
    "failure_cases",
    "known_limitations",
    "reproduction_commands",
)


def get_git_revision() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def collect_environment_info() -> Dict[str, Any]:
    packages: Dict[str, str] = {}
    for pkg in ("spacy", "ginza", "ja-ginza", "Janome", "faster-whisper", "fastapi", "pydantic", "requests"):
        try:
            packages[pkg] = metadata.version(pkg)
        except Exception:
            packages[pkg] = "not-installed"
    return {
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "machine": platform.machine(),
        "processor": platform.processor(),
        "packages": packages,
    }


def validate_report_dict(report: Dict[str, Any]) -> List[str]:
    return [field for field in REQUIRED_REPORT_FIELDS if field not in report]


def _render_markdown(report: Dict[str, Any], title: str) -> str:
    env_val = report["environment"]
    env_summary = (
        f"`{env_val.get('os', '')}` | Python `{env_val.get('python', '')}`"
        if isinstance(env_val, dict)
        else f"`{env_val}`"
    )
    lines = [
        f"# {title}",
        "",
        "## Provenance & Configuration",
        f"- **Code revision**: `{report['code_revision']}`",
        f"- **Dataset version**: `{report['dataset_version']}`",
        f"- **Dataset size**: `{json.dumps(report['dataset_size'], ensure_ascii=False)}`",
        f"- **Annotation status**: `{json.dumps(report['annotation_status'], ensure_ascii=False)}`",
        f"- **Model / Component ID**: `{report['model_id']}`",
        f"- **Runtime config**: `{json.dumps(report['runtime_config'], ensure_ascii=False)}`",
        f"- **Environment**: {env_summary}",
        "",
        "## Metric Definitions",
    ]
    metric_defs = report["metric_definitions"]
    if isinstance(metric_defs, dict):
        for name, desc in metric_defs.items():
            lines.append(f"- `{name}`: {desc}")
    else:
        lines.append(f"- `{metric_defs}`")
    lines.extend(["", "## Results", "```json", json.dumps(report["results"], indent=2, ensure_ascii=False), "```", ""])

    lines.append("## Representative Failure Cases")
    if not report["failure_cases"]:
        lines.append("- None recorded in this run.")
    else:
        for case in report["failure_cases"][:15]:
            lines.append(f"- `{json.dumps(case, ensure_ascii=False)}`")

    lines.extend(["", "## Known Limitations"])
    for item in report["known_limitations"]:
        lines.append(f"- {item}")

    lines.extend(["", "## Reproduction Commands", "```bash"])
    lines.extend(report["reproduction_commands"])
    lines.append("```")
    return "\n".join(lines) + "\n"


def write_benchmark_report(
    report_dict: Dict[str, Any],
    json_path: str,
    md_path: str,
    title: str,
) -> None:
    """Validates F09.1 headers and writes both JSON and Markdown benchmark reports."""
    missing = validate_report_dict(report_dict)
    if missing:
        raise ValueError(f"Benchmark report missing required F09.1 header fields: {missing}")

    os.makedirs(os.path.dirname(os.path.abspath(json_path)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(md_path)), exist_ok=True)

    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump(report_dict, jf, indent=2, ensure_ascii=False)
    with open(md_path, "w", encoding="utf-8") as mf:
        mf.write(_render_markdown(report_dict, title))
