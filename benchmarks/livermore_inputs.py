"""Fetch or verify the two original WAV members used in the Livermore replay."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time, timezone
import hashlib
import json
from pathlib import Path

from aircraft_doppler.example import CLIPS, stage, verify


CATALOGUES = (
    (
        date(2026, 5, 17),
        177_352,
        "d29fb193d0ae54f4f74da4c8186bb11e861d32e4d62332b9abc20a7495d0af47",
    ),
    (
        date(2026, 5, 18),
        124_713,
        "bbdc5046a0456e62f95c3f1bbd3bff52ab31651d7f08ca4facc4050f660c1c5e",
    ),
)


def verify_catalogues():
    from benchmarks.livermore_archive import fetch

    def receipt(clock):
        rows, response_bytes, digest = fetch(clock)
        return clock[1], len(rows), digest, response_bytes

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = []
        for day, expected_count, expected_digest in CATALOGUES:
            midnight = datetime.combine(day, time.min, timezone.utc).timestamp()
            shards = list(pool.map(receipt, ((midnight, hour) for hour in range(24))))
            canonical = [shard[:3] for shard in shards]
            digest = hashlib.sha256(json.dumps(canonical, separators=(",", ":")).encode()).hexdigest()
            count = sum(shard[1] for shard in shards)
            if (count, digest) != (expected_count, expected_digest):
                raise ValueError(
                    f"{day}: indexed track inputs differ from the frozen receipt "
                    f"({count} rows, SHA-256 {digest})"
                )
            results.append({
                "date_utc": str(day),
                "shards": len(shards),
                "rows_including_hourly_overlap": count,
                "response_bytes": sum(shard[3] for shard in shards),
                "canonical_row_manifest_sha256": digest,
            })
        return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/livermore-input"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true", help="Verify local WAVs without network access")
    mode.add_argument("--check-archive", action="store_true", help="Also verify both UTC days of regional ADS-B receipts")
    args = parser.parse_args()

    fetched = 0 if args.verify_only else stage(args.output)
    clips = [verify(args.output / name, sha256, frames) for name, sha256, frames in CLIPS]
    report = {"clips": clips, "archive_bytes_fetched": fetched}
    if args.check_archive:
        report["archive_receipts"] = verify_catalogues()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
