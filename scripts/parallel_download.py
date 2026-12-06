"""Download large HTTP files with resumable, parallel byte ranges."""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlparse

CHUNK_SIZE = 8 * 1024 * 1024


def plan_ranges(total: int, start: int, workers: int) -> list[tuple[int, int]]:
    """Split the remaining bytes into contiguous, balanced ranges."""
    if total < 0:
        raise ValueError("total must be non-negative")
    if not 0 <= start <= total:
        raise ValueError("start must be between zero and total")
    remaining = total - start
    if remaining == 0:
        return []
    count = min(max(workers, 1), remaining)
    boundaries = [start + (i * remaining) // count for i in range(count + 1)]
    return [(boundaries[i], boundaries[i + 1] - 1) for i in range(count)]


def _probe(url: str, timeout: int = 60) -> tuple[int, str | None, bool]:
    import requests

    with requests.get(
        url,
        headers={"Range": "bytes=0-0"},
        stream=True,
        timeout=timeout,
        allow_redirects=True,
    ) as response:
        etag = response.headers.get("ETag")
        if response.status_code == 206:
            content_range = response.headers.get("Content-Range", "")
            match = re.fullmatch(r"bytes 0-0/(\d+)", content_range)
            if not match:
                raise RuntimeError(
                    f"unexpected Content-Range from {url}: {content_range!r}"
                )
            return int(match.group(1)), etag, True
        if response.status_code == 200:
            length = response.headers.get("Content-Length")
            if length is None:
                raise RuntimeError(f"missing Content-Length from {url}")
            return int(length), etag, False
        raise RuntimeError(
            f"range probe returned HTTP {response.status_code} for {url}"
        )


def _download_part(
    url: str,
    etag: str | None,
    lo: int,
    hi: int,
    part_path: Path,
    retries: int,
    timeout: int,
) -> int:
    import requests

    expected = hi - lo + 1
    existing = part_path.stat().st_size if part_path.exists() else 0
    if existing > expected:
        raise RuntimeError(
            f"{part_path} is larger than its range: {existing}>{expected}"
        )
    if existing == expected:
        return expected

    current = lo + existing
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            headers = {"Range": f"bytes={current}-{hi}"}
            if etag and not etag.startswith("W/"):
                headers["If-Range"] = etag
            with requests.get(
                url,
                headers=headers,
                stream=True,
                timeout=timeout,
                allow_redirects=True,
            ) as response:
                if response.status_code != 206:
                    raise RuntimeError(
                        f"range {current}-{hi} returned HTTP "
                        f"{response.status_code}, expected 206"
                    )
                content_range = response.headers.get("Content-Range", "")
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
                if not match:
                    raise RuntimeError(f"unexpected Content-Range: {content_range!r}")
                got_lo, got_hi, _ = (int(value) for value in match.groups())
                if (got_lo, got_hi) != (current, hi):
                    raise RuntimeError(
                        f"server returned range {got_lo}-{got_hi}, "
                        f"expected {current}-{hi}"
                    )
                written = existing
                with part_path.open("ab") as out:
                    for chunk in response.iter_content(CHUNK_SIZE):
                        if not chunk:
                            continue
                        out.write(chunk)
                        written += len(chunk)
                if written != expected:
                    raise RuntimeError(
                        f"range {lo}-{hi} has {written} bytes, expected {expected}"
                    )
            return expected
        except Exception as exc:
            last_error = exc
            existing = part_path.stat().st_size if part_path.exists() else 0
            if existing > expected:
                raise
            current = lo + existing
            if attempt < retries:
                time.sleep(min(2**attempt, 20))
    raise RuntimeError(f"range {lo}-{hi} failed after {retries} attempts: {last_error}")


def _hash_file(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def download(
    url: str,
    out_path: Path,
    workers: int = 16,
    retries: int = 5,
    timeout: int = 120,
    expected_size: int | None = None,
    expected_md5: str | None = None,
    expected_sha256: str | None = None,
) -> dict:
    """Download ``url`` to ``out_path`` and verify optional digests."""
    total, etag, supports_ranges = _probe(url, timeout=timeout)
    if expected_size is not None and total != expected_size:
        raise RuntimeError(f"remote size {total}, expected {expected_size}")
    if out_path.exists() and out_path.stat().st_size == total:
        print(f"[download] already complete: {out_path}", flush=True)
        return {
            "path": str(out_path),
            "bytes": total,
            "workers": 0,
            "resumed": True,
        }
    if not supports_ranges:
        raise RuntimeError(f"server does not support byte ranges: {url}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    parts_dir = out_path.parent / f".{out_path.name}.parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    ranges = plan_ranges(total, 0, workers)
    part_paths = [
        parts_dir / f"part-{index:03d}-{lo}-{hi}"
        for index, (lo, hi) in enumerate(ranges)
    ]
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=len(ranges)) as pool:
        futures = {
            pool.submit(
                _download_part,
                url,
                etag,
                lo,
                hi,
                part_paths[index],
                retries,
                timeout,
            ): (index, lo, hi)
            for index, (lo, hi) in enumerate(ranges)
        }
        for future in as_completed(futures):
            index, lo, hi = futures[future]
            written = future.result()
            print(
                f"[download] part={index + 1}/{len(ranges)} "
                f"range={lo}-{hi} bytes={written} "
                f"elapsed={time.time() - t0:.1f}s",
                flush=True,
            )

    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp_path.open("wb") as out:
        for part_path in part_paths:
            with part_path.open("rb") as part:
                shutil.copyfileobj(part, out, length=CHUNK_SIZE)
    actual_size = tmp_path.stat().st_size
    if actual_size != total:
        raise RuntimeError(f"assembled file has {actual_size} bytes, expected {total}")
    if expected_md5 is not None:
        actual = _hash_file(tmp_path, "md5")
        if actual.lower() != expected_md5.lower():
            raise RuntimeError(f"md5 mismatch: got {actual}, expected {expected_md5}")
    if expected_sha256 is not None:
        actual = _hash_file(tmp_path, "sha256")
        if actual.lower() != expected_sha256.lower():
            raise RuntimeError(
                f"sha256 mismatch: got {actual}, expected {expected_sha256}"
            )
    os.replace(tmp_path, out_path)
    shutil.rmtree(parts_dir)
    return {
        "path": str(out_path),
        "bytes": total,
        "workers": len(ranges),
        "seconds": round(time.time() - t0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--expected-size", type=int)
    parser.add_argument("--expected-md5")
    parser.add_argument("--expected-sha256")
    args = parser.parse_args()
    out_path = args.out or Path(urlparse(args.url).path).name
    result = download(
        args.url,
        out_path,
        workers=args.workers,
        retries=args.retries,
        timeout=args.timeout,
        expected_size=args.expected_size,
        expected_md5=args.expected_md5,
        expected_sha256=args.expected_sha256,
    )
    print(result, flush=True)


if __name__ == "__main__":
    main()
