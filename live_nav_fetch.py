from pathlib import Path
import requests
import pandas as pd

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)

schemes = {
    "125497": "HDFC Top 100 Direct",
    "119551": "SBI Bluechip",
    "120503": "ICICI Bluechip",
    "118632": "Nippon Large Cap",
    "119092": "Axis Bluechip",
    "120841": "Kotak Bluechip",
}

all_rows = []
for code, expected_name in schemes.items():
    url = f"https://api.mfapi.in/mf/{code}"
    print(f"Fetching {code} ({expected_name})...")
    try:
        resp = requests.get(url, timeout=20)
        resp.raise_for_status()
        data = resp.json()
        actual_name = data.get("meta", {}).get("scheme_name", "Unknown")
        df = pd.DataFrame(data.get("data", []))
        df["amfi_code"] = code
        df["scheme_name"] = actual_name
        out_path = RAW_DIR / f"live_nav_{code}.csv"
        df.to_csv(out_path, index=False)
        all_rows.append(df)
        print(f"  Actual API name: {actual_name}")
        print(f"  Saved {len(df)} rows -> {out_path}\n")
    except Exception as e:
        print(f"  Failed for {code}: {e}\n")

if all_rows:
    combined = pd.concat(all_rows, ignore_index=True)
    combined_path = RAW_DIR / "live_nav_combined.csv"
    combined.to_csv(combined_path, index=False)
    print(f"Saved combined file: {combined_path} ({len(combined)} rows)")
