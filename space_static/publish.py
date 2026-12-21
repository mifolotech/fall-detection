"""Prépare et publie la démo statique (navigateur) sur Hugging Face Spaces.

Rassemble dans outputs/space_static_build/ les fichiers de space_static/ et
quelques vidéos d'exemple du UR Fall Detection Dataset (depuis videos/).

    python space_static/publish.py            # prépare seulement
    python space_static/publish.py --serve    # prépare puis teste en local (http://localhost:8000)
    python space_static/publish.py --upload   # prépare puis publie sur Hugging Face

Pour publier, connecte-toi d'abord une fois :  hf auth login
Si tu modifies fall_logic.py (Python), reporte la même modification dans fall_logic.js.
"""
import argparse
import functools
import http.server
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "space_static")
BUILD = os.path.join(ROOT, "outputs", "space_static_build")
REPO_ID = "mifolotech/fall-detection"
FILES = ["index.html", "style.css", "app.js", "fall_logic.js", "README.md"]
EXAMPLES = ["fall-05-cam0.mp4", "fall-02-cam0.mp4", "adl-01-cam0.mp4", "fall-01-cam0.mp4"]


def build():
    if os.path.exists(BUILD):
        shutil.rmtree(BUILD)
    os.makedirs(os.path.join(BUILD, "examples"))
    for name in FILES:
        shutil.copy2(os.path.join(SRC, name), BUILD)
    for name in EXAMPLES:
        src = os.path.join(ROOT, "videos", name)
        if not os.path.exists(src):
            raise SystemExit(f"Vidéo d'exemple manquante : {src}")
        shutil.copy2(src, os.path.join(BUILD, "examples", name))
    print(f"Démo prête dans {BUILD}")


def serve(port=8000):
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=BUILD)
    print(f"Ouvre http://localhost:{port} dans ton navigateur (Ctrl+C pour arrêter)")
    http.server.ThreadingHTTPServer(("127.0.0.1", port), handler).serve_forever()


def upload():
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(REPO_ID, repo_type="space", space_sdk="static", exist_ok=True)
    api.upload_folder(folder_path=BUILD, repo_id=REPO_ID, repo_type="space",
                      commit_message="Update fall detection demo",
                      delete_patterns=["*.js", "*.html", "*.css", "examples/*"])
    print(f"Publié : https://huggingface.co/spaces/{REPO_ID}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--serve", action="store_true", help="Tester en local après la préparation")
    parser.add_argument("--upload", action="store_true", help="Publier sur Hugging Face après la préparation")
    args = parser.parse_args()
    build()
    if args.upload:
        upload()
    if args.serve:
        serve()
