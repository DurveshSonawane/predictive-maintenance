"""Execute the existing project notebook from a fresh Jupyter kernel."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile

from jupyter_client import KernelManager


PROJECT_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK_PATH = PROJECT_ROOT / "data/notebooks/main.ipynb"


def execute_notebook(notebook_path: str | Path = NOTEBOOK_PATH) -> list[dict]:
    """Run every code cell in order, refresh outputs, and save the same notebook."""
    path = Path(notebook_path)
    notebook = json.loads(path.read_text(encoding="utf-8"))
    kernel_manager = KernelManager()
    ipython_directory = tempfile.TemporaryDirectory(prefix="c5sir_ipython_")
    kernel_manager.kernel_spec.argv = [
        sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"
    ]
    kernel_manager.start_kernel(
        cwd=str(PROJECT_ROOT),
        env={
            **os.environ,
            "IPYTHONDIR": ipython_directory.name,
            "PYTHONPATH": os.pathsep.join(
                item
                for item in (
                    str(PROJECT_ROOT),
                    str(PROJECT_ROOT / ".venv/Lib/site-packages"),
                    os.environ.get("PYTHONPATH", ""),
                )
                if item
            ),
        },
    )
    client = kernel_manager.client()
    errors = []
    try:
        client.start_channels()
        client.wait_for_ready(timeout=60)
        execution_count = 0
        for cell_index, cell in enumerate(notebook.get("cells", [])):
            if cell.get("cell_type") != "code":
                continue
            execution_count += 1
            source = "".join(cell.get("source", []))
            msg_id = client.execute(source, allow_stdin=False, stop_on_error=False)
            outputs = []
            while True:
                message = client.get_iopub_msg(timeout=180)
                if message.get("parent_header", {}).get("msg_id") != msg_id:
                    continue
                kind = message["msg_type"]
                content = message["content"]
                if kind == "stream":
                    outputs.append({"output_type": "stream", "name": content["name"], "text": content["text"]})
                elif kind in ("display_data", "execute_result"):
                    output = {"output_type": kind, "data": content["data"], "metadata": content.get("metadata", {})}
                    if kind == "execute_result":
                        output["execution_count"] = content.get("execution_count")
                    outputs.append(output)
                elif kind == "error":
                    error = {
                        "output_type": "error",
                        "ename": content["ename"],
                        "evalue": content["evalue"],
                        "traceback": content.get("traceback", []),
                    }
                    outputs.append(error)
                    errors.append({"cell_index": cell_index, "ename": error["ename"], "evalue": error["evalue"]})
                elif kind == "status" and content.get("execution_state") == "idle":
                    break
            cell["execution_count"] = execution_count
            cell["outputs"] = outputs
            print(f"Executed code cell {cell_index} (execution {execution_count})")
        path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    finally:
        client.stop_channels()
        kernel_manager.shutdown_kernel(now=True)
        ipython_directory.cleanup()
    if errors:
        raise RuntimeError(f"Notebook execution had {len(errors)} error(s): {errors}")
    return errors


def main() -> None:
    execute_notebook()
    print(f"Clean-kernel notebook execution succeeded: {NOTEBOOK_PATH}")


if __name__ == "__main__":
    main()
