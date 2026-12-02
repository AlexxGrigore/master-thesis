"""Resume two interrupted pilot groups while the clean group finishes."""
from concurrent.futures import ThreadPoolExecutor
import json
import time
import gain_core_pilot as pilot

if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(pilot.launch, ("p50", "real_photos")))
    path = pilot.OUT / "clean.json"
    while not path.exists() or len(json.loads(path.read_text())) < 49:
        time.sleep(2)
    pilot.report()
