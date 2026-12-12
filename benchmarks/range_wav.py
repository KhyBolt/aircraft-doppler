"""Extract an exact PCM time window from a remote ZIP using bounded reads."""

import argparse
import hashlib
import json
from pathlib import Path
import wave
from zipfile import ZipFile

from aircraft_doppler.example import RangeFile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("member")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--duration", type=int, default=300)
    parser.add_argument("--max-mib", type=int, default=256)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.offset < 0 or args.duration < 1 or args.max_mib < 1:
        parser.error("Use nonnegative offsets and positive duration and transfer cap")
    remote = RangeFile(args.url, args.max_mib * 2**20)
    with ZipFile(remote) as archive:
        info = archive.getinfo(args.member)
        with archive.open(info) as member, wave.open(member, "rb") as source:
            rate = source.getframerate()
            metadata = {
                "url": args.url, "member": info.filename, "member_crc32": f"{info.CRC:08x}",
                "member_compressed_bytes": info.compress_size, "member_bytes": info.file_size,
                "compression_method": info.compress_type, "sample_rate_hz": rate,
                "member_duration_s": source.getnframes() / rate,
                "offset_s": args.offset, "duration_s": args.duration,
            }
            if args.output is not None:
                count = args.duration * rate
                if (args.offset + args.duration) * rate > source.getnframes():
                    raise ValueError("Requested window extends beyond the WAV")
                source.setpos(args.offset * rate)
                args.output.parent.mkdir(parents=True, exist_ok=True)
                temporary = args.output.with_suffix(".partial")
                try:
                    with wave.open(str(temporary), "wb") as out:
                        out.setparams(source.getparams())
                        out.setnframes(count)
                        for start in range(0, count, rate):
                            samples = source.readframes(min(rate, count - start))
                            if len(samples) != min(rate, count - start) * source.getsampwidth() * source.getnchannels():
                                raise ValueError("Source WAV ended before the fixed window")
                            out.writeframesraw(samples)
                    with temporary.open("rb") as saved:
                        metadata["excerpt_sha256"] = hashlib.file_digest(saved, "sha256").hexdigest()
                    temporary.replace(args.output)
                finally:
                    temporary.unlink(missing_ok=True)
    metadata["archive_bytes_fetched"] = remote.fetched
    if args.output is not None:
        args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
