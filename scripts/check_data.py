"""5-second sanity check before `make prepare`: is EDGAR-CORPUS reachable, and does the SEC answer?"""

import sys

import requests
import yaml

from peersearch.data.edgar import HF_REPO

cfg = yaml.safe_load(open(sys.argv[1] if len(sys.argv) > 1 else "configs/default.yaml"))
try:
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    files = fs.glob(f"datasets/{HF_REPO}@refs%2Fconvert%2Fparquet/year_2020/**/*.parquet")
    print(f"[ok] EDGAR-CORPUS parquet branch: {len(files)} files for 2020, e.g. {files[:1]}")
except Exception as e:  # noqa: BLE001
    print(f"[!!] parquet branch failed ({e}); prepare will fall back to `datasets` loading script")

ua = cfg["data"]["sec_user_agent"]
r = requests.get("https://data.sec.gov/submissions/CIK0000320193.json", headers={"User-Agent": ua}, timeout=20)
print(f"[{'ok' if r.ok else '!!'}] SEC API status {r.status_code}: {r.json().get('name') if r.ok else r.text[:100]}"
      f" SIC={r.json().get('sic') if r.ok else '-'}")
if "your_email" in ua:
    print("[!!] put your real e-mail into data.sec_user_agent in the config")
