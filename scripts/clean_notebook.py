"""Strip generated notebook outputs for Git; leave working notebooks unchanged."""
import json
import sys

notebook = json.load(sys.stdin)
notebook.get("metadata", {}).pop("widgets", None)
for cell in notebook.get("cells", []):
    if cell.get("cell_type") == "code":
        cell["outputs"] = []
        cell["execution_count"] = None
    cell.get("metadata", {}).pop("execution", None)
    cell.get("metadata", {}).pop("trusted", None)
json.dump(notebook, sys.stdout, indent=1, ensure_ascii=False)
sys.stdout.write("\n")
