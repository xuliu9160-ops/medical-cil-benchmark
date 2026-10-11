import json
import os
import subprocess
import time
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

TOKEN = os.environ.get("ZENODO_TOKEN")
if not TOKEN:
    raise SystemExit("ERROR: ZENODO_TOKEN is not set")

ROOT = Path("raw")
ROOT.mkdir(parents=True, exist_ok=True)

with open("radchestct_record.json") as f:
    record = json.load(f)

files = record["files"]

WORKERS = int(os.environ.get("RAD_WORKERS", "4"))

total_files = len(files)
total_bytes = sum(f["size"] for f in files)

lock = threading.Lock()
done_files = 0
done_bytes = 0
failed = []
start_time = time.time()


def download_one(info):
    global done_files, done_bytes

    name = info["key"]
    expected_size = info["size"]
    url = info["links"]["self"]

    final_path = ROOT / name
    part_path = ROOT / (name + ".part")

    # Already complete
    if final_path.exists() and final_path.stat().st_size == expected_size:
        status = "SKIP"
    else:
        # A previous .part might already be complete
        if part_path.exists() and part_path.stat().st_size == expected_size:
            part_path.rename(final_path)
            status = "DONE"
        else:
            cmd = [
                "curl",
                "--config", "-",
                "--fail",
                "--location",
                "--silent",
                "--show-error",
                "--retry", "10",
                "--retry-delay", "5",
                "--retry-all-errors",
                "--connect-timeout", "30",
                "--continue-at", "-",
                "--output", str(part_path),
                url,
            ]

            # Pass authentication through stdin rather than command-line args.
            config = f'header = "Authorization: Bearer {TOKEN}"\n'

            result = subprocess.run(
                cmd,
                input=config,
                text=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )

            if result.returncode != 0:
                return name, False, result.stderr.strip()

            if not part_path.exists():
                return name, False, "download finished but .part file is missing"

            actual_size = part_path.stat().st_size
            if actual_size != expected_size:
                return name, False, (
                    f"size mismatch: expected {expected_size}, got {actual_size}"
                )

            part_path.rename(final_path)
            status = "DONE"

    with lock:
        done_files += 1
        done_bytes += expected_size

        elapsed = max(time.time() - start_time, 1)
        pct = 100 * done_bytes / total_bytes
        speed_mbps = (done_bytes * 8 / elapsed) / 1e6

        print(
            f"[{done_files}/{total_files}] "
            f"{pct:6.2f}%  "
            f"{status:4s}  "
            f"{name}  "
            f"avg={speed_mbps:.1f} Mb/s",
            flush=True,
        )

    return name, True, None


print(f"Files: {total_files}")
print(f"Total size: {total_bytes / 1e9:.2f} GB")
print(f"Workers: {WORKERS}")
print()

with ThreadPoolExecutor(max_workers=WORKERS) as executor:
    futures = [executor.submit(download_one, f) for f in files]

    for future in as_completed(futures):
        name, ok, err = future.result()
        if not ok:
            with lock:
                failed.append((name, err))
                print(f"FAILED: {name}: {err}", flush=True)

print()
print("========== FINAL SUMMARY ==========")
print("Total files:", total_files)
print("Completed/skipped:", done_files)
print("Failed:", len(failed))

if failed:
    print("\nFailed files:")
    for name, err in failed:
        print(name, "->", err)
    raise SystemExit(1)

print("Download completed successfully.")
