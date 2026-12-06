"""Resume a Kaggle file with parallel HTTP ranges."""

from __future__ import annotations

import argparse
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def plan_ranges(total: int, start: int, workers: int) -> list[tuple[int, int]]:
    """Split the remaining byte range into balanced, contiguous chunks."""
    if start > total:
        raise ValueError("start exceeds total")
    remaining = total - start
    if remaining <= 0:
        return []
    n = min(max(workers, 1), remaining)
    boundaries = [
        start + math.ceil(i * remaining / n)
        for i in range(n + 1)
    ]
    return [(boundaries[i], boundaries[i + 1] - 1) for i in range(n)]


def _fetch_range(url: str, headers: dict[str, str], lo: int, hi: int, dest: Path) -> int:
    import requests

    expected = hi - lo + 1
    last_error = None
    for attempt in range(1, 4):
        try:
            request_headers = dict(headers)
            request_headers["Range"] = f"bytes={lo}-{hi}"
            with requests.get(
                url, headers=request_headers, stream=True, timeout=120
            ) as response:
                if response.status_code != 206:
                    raise RuntimeError(
                        f"range request returned HTTP {response.status_code}, expected 206"
                    )
                written = 0
                with dest.open("wb") as out:
                    for chunk in response.iter_content(1024 * 1024):
                        if chunk:
                            out.write(chunk)
                            written += len(chunk)
                if written != expected:
                    raise RuntimeError(
                        f"range {lo}-{hi} wrote {written}, expected {expected}"
                    )
            return written
        except Exception as exc:
            last_error = exc
            if attempt < 3:
                time.sleep(2**attempt)
    raise RuntimeError(f"range {lo}-{hi} failed: {last_error}") from last_error


def _signed_url(competition: str, file_name: str) -> tuple[str, dict[str, str], int]:
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.competitions.types.competition_api_service import (
        ApiDownloadDataFileRequest,
    )

    api = KaggleApi()
    api.authenticate()
    with api.build_kaggle_client() as client:
        request = ApiDownloadDataFileRequest()
        request.competition_name = competition
        request.file_name = file_name
        response = client.competitions.competition_api_client.download_data_file(request)
        url = response.request.url
        headers = dict(response.request.headers)
        total = int(response.headers["Content-Length"])
        response.close()
    return url, headers, total


def download(
    competition: str,
    file_name: str,
    out_path: Path,
    workers: int = 8,
) -> dict:
    url, headers, total = _signed_url(competition, file_name)
    existing = out_path.stat().st_size if out_path.exists() else 0
    if existing > total:
        raise RuntimeError(f"existing file is larger than remote: {existing}>{total}")
    ranges = plan_ranges(total, existing, workers)
    if not ranges:
        return {"path": str(out_path), "bytes": total, "workers": 0}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    part_paths = [
        out_path.with_suffix(out_path.suffix + f".part{i:02d}")
        for i in range(len(ranges))
    ]
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=len(ranges)) as pool:
        futures = {
            pool.submit(_fetch_range, url, headers, lo, hi, part_paths[i]): (
                i,
                lo,
                hi,
            )
            for i, (lo, hi) in enumerate(ranges)
        }
        for future in as_completed(futures):
            i, lo, hi = futures[future]
            written = future.result()
            print(
                f"[download] part={i} range={lo}-{hi} bytes={written} "
                f"elapsed={time.time() - t0:.1f}s",
                flush=True,
            )

    with out_path.open("ab") as out:
        for part_path in part_paths:
            with part_path.open("rb") as part:
                while True:
                    chunk = part.read(8 * 1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
    final_size = out_path.stat().st_size
    if final_size != total:
        raise RuntimeError(f"final size {final_size}, expected {total}")
    for part_path in part_paths:
        part_path.unlink()
    return {
        "path": str(out_path),
        "bytes": final_size,
        "workers": len(ranges),
        "seconds": round(time.time() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--competition", required=True)
    ap.add_argument("--file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    print(
        download(
            args.competition,
            args.file,
            Path(args.out),
            workers=args.workers,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
