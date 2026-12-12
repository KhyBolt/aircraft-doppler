"""Bounded acquisition of the two public Livermore example recordings."""
from http.client import HTTPException
import io
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import tempfile
from urllib.request import Request, urlopen
import wave
from zipfile import BadZipFile, ZipFile

from .artifacts import file_sha256


ARCHIVE = "https://zenodo.org/api/records/24075029/files/raw_flight_data.zip/content"
ARCHIVE_BYTES = 132_352_360
TRANSFER_LIMIT = 32 * 2**20
CLIPS = (
    (
        "N9393T_R02_2026-05-17T22-03-02.336Z.wav",
        "7834bad6d620df2143b396325fd861d6581d5ad25dd9bcfa997eb953d13a65f5",
        6_599_424,
    ),
    (
        "N86LP_R01_2026-05-17T22-20-09.578Z.wav",
        "a19c78d9d147a6e8b4b2c495bd344787363875ea411e3af21b59490517832495",
        5_493_505,
    ),
)


class RangeFile(io.RawIOBase):
    def __init__(self, url, max_bytes):
        self.url = url
        self.max_bytes = max_bytes
        self.fetched = 0
        self.position = 0
        self.buffer = b""
        self.buffer_start = 0
        self.size = None
        self.block(0, 1)

    def block(self, start, stop):
        length = stop - start
        if self.fetched + length > self.max_bytes:
            raise ValueError(f"Remote read would exceed the {self.max_bytes:,}-byte cap")
        request = Request(self.url, headers={
            "Range": f"bytes={start}-{stop - 1}",
            "Accept-Encoding": "identity",
            "User-Agent": "Aircraft-Doppler-Benchmark/1.0",
        })
        with urlopen(request, timeout=30) as response:
            interval = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",
                                    response.headers.get("Content-Range", ""))
            if response.status != 206 or not interval:
                raise ValueError("Archive server did not honor the bounded byte range")
            first, last, size = map(int, interval.groups())
            if first != start or last != stop - 1 or self.size not in (None, size):
                raise ValueError("Archive server returned a different range or file size")
            data = response.read(length + 1)
        if len(data) != length:
            raise ValueError("Archive byte range was truncated")
        self.size = size
        self.fetched += length
        return data

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        origin = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}
        position = origin[whence] + offset
        if position < 0:
            raise OSError("Cannot seek before the archive")
        self.position = position
        return self.position

    def read(self, size=-1):
        stop = self.size if size < 0 else min(self.size, self.position + size)
        if self.position >= stop:
            return b""
        parts = []
        while self.position < stop:
            buffer_stop = self.buffer_start + len(self.buffer)
            if not self.buffer_start <= self.position < buffer_stop:
                self.buffer_start = self.position
                buffer_stop = min(self.size, max(stop, self.position + 4 * 2**20))
                self.buffer = self.block(self.position, buffer_stop)
            end = min(stop, buffer_stop)
            parts.append(self.buffer[self.position - self.buffer_start:end - self.buffer_start])
            self.position = end
        return b"".join(parts)


def verify(path, expected_sha256, expected_frames):
    actual_sha256 = file_sha256(path)
    if actual_sha256 != expected_sha256:
        raise ValueError(f"{path.name}: unexpected WAV SHA-256 {actual_sha256}")
    with wave.open(str(path), "rb") as source:
        sample_count = source.getnframes()
        sample_rate_hz = source.getframerate()
        channels = source.getnchannels()
    if (sample_count, sample_rate_hz, channels) != (expected_frames, 48_000, 1):
        raise ValueError(f"{path.name}: unexpected WAV format")
    return {
        "filename": path.name,
        "sha256": actual_sha256,
        "sample_rate_hz": sample_rate_hz,
        "sample_count": sample_count,
        "channels": channels,
    }


def stage(output):
    output.mkdir(parents=True, exist_ok=True)
    missing = [clip for clip in CLIPS if not (output / clip[0]).is_file()]
    if not missing:
        return 0

    if sys.stderr.isatty():
        print("Downloading the example audio from Zenodo and checking its SHA-256 hashes…",
              file=sys.stderr, flush=True)
    archive_file = RangeFile(ARCHIVE, TRANSFER_LIMIT)
    if archive_file.size != ARCHIVE_BYTES:
        raise ValueError("Unexpected Zenodo archive size")
    with ZipFile(archive_file) as archive:
        for name, sha256, frames in missing:
            members = [
                member for member in archive.infolist()
                if not member.is_dir() and PurePosixPath(member.filename).name == name
            ]
            if len(members) != 1:
                raise ValueError(f"Expected one ZIP member named {name}, found {len(members)}")
            member, = members
            if member.file_size > TRANSFER_LIMIT:
                raise ValueError(f"{name}: ZIP member exceeds the extraction limit")
            with tempfile.TemporaryDirectory(dir=output) as temporary:
                path = Path(temporary) / name
                with archive.open(member) as source, path.open("wb") as destination:
                    shutil.copyfileobj(source, destination, length=2**20)
                verify(path, sha256, frames)
                path.replace(output / name)
    return archive_file.fetched


def example_inputs(folder):
    """Download and verify the public audio. Flight data uses the ordinary locator."""
    if folder.exists() and any(folder.iterdir()):
        raise ValueError("Choose a new or empty directory for the example")
    folder.mkdir(parents=True, exist_ok=True)
    audio = folder / "audio"
    with tempfile.TemporaryDirectory(dir=folder) as working:
        staged = Path(working) / "audio"
        try:
            stage(staged)
        except (BadZipFile, EOFError, HTTPException, wave.Error) as error:
            raise ValueError("Unable to read the published audio archive. Retry the example download.") from error
        (staged / "SOURCE.txt").write_text(
            "Praveen Pathak, Aeroplane data full analysis and raw files, v2\n"
            "https://doi.org/10.5281/zenodo.24075029\n"
            "Unmodified WAV files. CC BY 4.0, https://creativecommons.org/licenses/by/4.0/\n",
            encoding="utf-8")
        staged.rename(audio)
    return dict(audio=audio / CLIPS[0][0], second_audio=audio / CLIPS[1][0],
                start_utc="2026-05-17T22:03:02.336Z", second_start_utc="2026-05-17T22:20:09.578Z",
                area_center=(37.693388889, -121.820361111, 90.), tracks=None, save_tracks=True)
