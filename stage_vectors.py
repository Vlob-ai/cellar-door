"""Stream only the prefix needed for the first 100k GloVe 840B entries."""
import pathlib, struct, subprocess, zlib
import numpy as np

from settings import ASSETS as root
root.mkdir(parents=True, exist_ok=True)
url = "https://downloads.cs.stanford.edu/nlp/data/glove.840B.300d.zip"
vectors = np.empty((100000, 300), dtype="<f2")
words = []
decoder = zlib.decompressobj(-15)
tail = b""
with subprocess.Popen(["curl.exe", "-fsS", "--max-time", "1800", "--range",
                       "0-167772159", "--max-filesize", "167772160", url],
                      stdout=subprocess.PIPE) as proc:
    try:
        stream = proc.stdout
        header = stream.read(30)
        assert header[:4] == b"PK\x03\x04" and header[8:10] == b"\x08\x00", header
        name, extra = struct.unpack("<HH", header[26:])
        assert stream.read(name) == b"glove.840B.300d.txt"
        stream.read(extra)
        while len(words) < len(vectors):
            chunk = stream.read(262144)
            if not chunk:
                raise IOError(f"Archive prefix ended at {len(words)} rows")
            lines = (tail + decoder.decompress(chunk)).split(b"\n")
            tail = lines.pop()
            for line in lines:
                fields = line.rsplit(b" ", 300)
                assert len(fields) == 301
                vectors[len(words)] = fields[1:]
                words.append(fields[0].decode("utf8"))
                if len(words) % 10000 == 0:
                    print(len(words), flush=True)
                if len(words) == len(vectors):
                    break
    finally:
        if proc.poll() is None:
            proc.terminate()
assert np.isfinite(vectors).all() and len(set(words)) == len(words)
np.save(root / "glove840b.npy", vectors)
(root / "glove840b.txt").write_text("\n".join(words)+"\n", encoding="utf8", newline="\n")
