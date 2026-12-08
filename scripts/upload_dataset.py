"""Upload the recordings to a PRIVATE Hugging Face dataset repo.

Only the session folders (wav + metadata.csv + skipped.json) go up. The repo
is created private if it does not exist. Re-running uploads only what changed.

Usage:
    python scripts/upload_dataset.py [--dir data/recordings] [--session 3]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_env  # noqa: E402


def main():
    env = load_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=env["RECORDINGS_DIR"])
    ap.add_argument("--session", type=int, help="upload only this session number")
    args = ap.parse_args()
    if not env.get("HF_TOKEN") or not env.get("HF_USER"):
        sys.exit("Put HF_TOKEN and HF_USER in .env first (see .env.example).")

    from huggingface_hub import HfApi

    api = HfApi(token=env["HF_TOKEN"])
    repo = env["HF_DATASET_REPO"]
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    info = api.repo_info(repo, repo_type="dataset")
    if not info.private:
        sys.exit(f"{repo} is PUBLIC on Hugging Face. Make it private before uploading a person's voice.")

    root = Path(args.dir)
    sessions = sorted(root.glob("session_*"))
    if args.session:
        sessions = [s for s in sessions if s.name == f"session_{args.session:02d}"]
    if not sessions:
        sys.exit(f"No session folders in {root}")
    for s in sessions:
        n = len(list(s.glob("*.wav")))
        print(f"uploading {s.name} ({n} clips) ...")
        api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(s), path_in_repo=s.name,
                          allow_patterns=["*.wav", "metadata.csv", "skipped.json"],
                          commit_message=f"{s.name}: {n} clips")
    print(f"done -> https://huggingface.co/datasets/{repo} (private)")


if __name__ == "__main__":
    main()
