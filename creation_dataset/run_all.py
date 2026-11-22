"""Exécute les notebooks du FiveK dans l’ordre, de l’exploration à la fusion."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from jupyter_client import KernelManager


NOTEBOOK_DIR = Path(__file__).resolve().parent
PROJECT_DIR = NOTEBOOK_DIR.parent
REPORT_DIR = PROJECT_DIR / "DATASET" / "fivek_notebooks_executes"
STEPS = (
    ("01_exploration_et_preparation_fivek.ipynb", "", ""),
    (
        "02_generation_dataset_fivek.ipynb",
        "",
        """
if (premiere_photo, derniere_photo) != (1, 5000):
    raise ValueError("Régler la plage du notebook 02 de 1 à 5 000.")
if len(dataset_fivek) != 25000 or not erreurs_generation.empty:
    raise ValueError("Mesures incomplètes. Consulter les erreurs du notebook 02 exécuté.")
""",
    ),
    (
        "03_visualisation_detections_fivek.ipynb",
        "oneformer-corpus-",
        """
if bilan_oneformer["photos_analysees"] != 5000:
    raise ValueError("OneFormer doit avoir analysé les 5 000 photos.")
""",
    ),
    (
        "04_fusion_dataset_fivek.ipynb",
        "",
        """
if len(dataset_final) != 25000 or dataset_final["photo_id"].nunique() != 5000:
    raise ValueError("Le dataset final doit contenir 25 000 paires sur 5 000 photos.")
""",
    ),
)


def run_cell(client, source, outputs):
    def on_output(message):
        kind = message["msg_type"]
        content = message["content"]
        if kind == "stream":
            stream = sys.stderr if content["name"] == "stderr" else sys.stdout
            print(content["text"], end="", file=stream, flush=True)
            outputs.append({"output_type": kind, **content})
        elif kind in ("display_data", "execute_result"):
            output = {"output_type": kind, "data": content["data"], "metadata": content["metadata"]}
            if kind == "execute_result":
                output["execution_count"] = content["execution_count"]
            outputs.append(output)

    reply = client.execute_interactive(source, allow_stdin=False, output_hook=on_output)["content"]
    if reply["status"] != "ok":
        detail = "\n".join(reply.get("traceback", []))
        raise RuntimeError(detail or reply.get("evalue") or "La cellule a échoué.")
    return reply["execution_count"]


def run_notebook(filename, section, validation):
    notebook = json.loads((NOTEBOOK_DIR / filename).read_text(encoding="utf-8"))
    if section:
        notebook["cells"] = [cell for cell in notebook["cells"] if cell["id"].startswith(section)]
    cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    if not cells:
        raise RuntimeError(f"Aucune cellule à exécuter dans {filename}.")

    manager = KernelManager(kernel_name="python3")
    # Le calcul utilise le même Python que run_all.py.
    manager.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
    manager.start_kernel(cwd=NOTEBOOK_DIR)
    client = manager.client()
    try:
        client.start_channels()
        client.wait_for_ready(timeout=60)
        for number, cell in enumerate(cells, 1):
            print(f"  Cellule {number}/{len(cells)}", flush=True)
            cell["outputs"] = []
            cell["execution_count"] = run_cell(client, "".join(cell["source"]), cell["outputs"])

        destination = REPORT_DIR / filename
        with TemporaryDirectory(dir=REPORT_DIR) as temporary:
            partial = Path(temporary) / filename
            partial.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            partial.replace(destination)
        print(f"  Notebook exécuté · {destination}", flush=True)
        if validation:
            run_cell(client, validation, [])
    except KeyboardInterrupt:
        manager.interrupt_kernel()
        raise
    finally:
        client.stop_channels()
        manager.shutdown_kernel()


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    for number, (filename, section, validation) in enumerate(STEPS, 1):
        print(f"\n[{number}/{len(STEPS)}] {filename}", flush=True)
        try:
            run_notebook(filename, section, validation)
        except KeyboardInterrupt:
            print(f"\nExécution interrompue dans {filename}.", file=sys.stderr)
            return 130
        except (OSError, RuntimeError) as error:
            print(f"Arrêt dans {filename}\n{error}", file=sys.stderr)
            return 1
    print(f"\nDataset validé · {PROJECT_DIR / 'DATASET' / 'fivek_final'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
