#!/usr/bin/env python3

"""Download the sample dump used by the pyharm examples and integration tests.

The file lives on Harvard Dataverse as part of the dataset cited in the
documentation (doi:10.7910/DVN/XZECPF).  This script fetches it directly via
the Dataverse file-access API into the repository root, where the tests and
examples expect it.  Safe to re-run: existing complete files are skipped.
"""

import os
import sys
import urllib.request

# Harvard Dataverse: dataset doi:10.7910/DVN/XZECPF, datafile id 12137142
DATAFILE_URL = "https://dataverse.harvard.edu/api/access/datafile/12137142"
FNAME = "sample_dump_SANE_a+0.94_MKS_0900.h5"
EXPECTED_SIZE = 302010648  # bytes, from the Dataverse manifest


def main(path=None):
    outdir = path or os.path.dirname(os.path.abspath(__file__ + "/.."))
    fname = os.path.join(outdir, FNAME)

    if os.path.exists(fname) and os.path.getsize(fname) == EXPECTED_SIZE:
        print(f"Already present and correct size: {fname}")
        return 0

    print(f"Downloading {FNAME} ({EXPECTED_SIZE/1e6:.0f} MB)...")
    tmp = fname + ".part"
    # NB: Dataverse's CDN rejects urllib's default UA with 403; send a
    # plain browser-ish one.
    req = urllib.request.Request(
        DATAFILE_URL, headers={"User-Agent": "pyharm-get-sample-dump/1.0"})
    with urllib.request.urlopen(req) as resp, open(tmp, "wb") as out:
        done = 0
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if done % (32 << 20) < (1 << 20):
                print(f"  {done/1e6:.0f}/{EXPECTED_SIZE/1e6:.0f} MB", flush=True)

    if os.path.getsize(tmp) != EXPECTED_SIZE:
        print("Download size mismatch; aborting.", file=sys.stderr)
        os.remove(tmp)
        return 1
    os.rename(tmp, fname)
    print(f"Wrote {fname}")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
