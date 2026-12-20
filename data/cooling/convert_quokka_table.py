#!/usr/bin/env python3
"""Convert a resampled cooling table of Quokka (HDF5, group `tab1`) to Honghu's text format.

Quokka's tables (extern/cooling/*_resampled*.h5) are written by
extern/cooling/resample_grackle_cooling_tables.py. Honghu reads them as they are after
`using HDF5` (a weak dependency); this converter makes the CSV copy that the default
table is, which reads without an HDF5 library. The format is the CSV layout of
Quokka's DataTable::CSVReader (ten header lines, then for each output Nx[1] rows of Nx[0]
values), preceded by comment lines `# key = value` for the attributes that the CSV layout
has no line for (`cloudy_H_mass_fraction`, `include_pe`, the source file). An output
name ending in `.gz` is written gzip-compressed, with no name or time stamp in its
header, so the same table gives the same bytes; Honghu's default table is one.

Only the outputs Honghu reads are kept: `cooling_rate` and `temperature`.

usage: convert_quokka_table.py IN.h5 OUT.csv[.gz]
"""
import contextlib
import gzip
import io
import os
import sys

import h5py
import numpy as np

KEEP = ("cooling_rate", "temperature")


def strings(a):
    return [s.decode() if isinstance(s, bytes) else str(s) for s in a]


@contextlib.contextmanager
def _open_out(dst):
    if not dst.endswith(".gz"):
        with open(dst, "w") as o:
            yield o
        return
    # filename="" and mtime=0: reproducible bytes, as `gzip -n` writes them
    with open(dst, "wb") as f, gzip.GzipFile(filename="", mode="wb", compresslevel=9,
                                             mtime=0, fileobj=f) as z, \
            io.TextIOWrapper(z, encoding="ascii", newline="\n") as o:
        yield o


def main(src, dst):
    with h5py.File(src, "r") as f:
        g = f["tab1"]
        a = g.attrs
        assert int(a["Ndim"]) == 2, "only 2D tables (rho, eint) are supported"
        nx = [int(v) for v in a["Nx"]]
        outs = strings(a["output_names"])
        units = strings(a["output_units"])
        idx = [outs.index(k) for k in KEEP]
        data = np.asarray(g["data"])  # (Nout, Nx[0], Nx[1]), row-major
        with _open_out(dst) as o:
            o.write(f"# source = {os.path.basename(src)}\n")
            o.write(f"# cloudy_H_mass_fraction = {float(a['cloudy_H_mass_fraction']):.17g}\n")
            o.write(f"# include_pe = {int(a['include_pe'])}\n")
            o.write("2\n")
            o.write(f"{nx[0]},{nx[1]}\n")
            o.write(f"{len(idx)}\n")
            o.write(",".join(strings(a["input_names"])) + "\n")
            o.write(",".join(outs[i] for i in idx) + "\n")
            o.write(",".join(strings(a["input_units"])) + "\n")
            o.write(",".join(units[i] for i in idx) + "\n")
            o.write(",".join(f"{v:.17g}" for v in a["xlo"]) + "\n")
            o.write(",".join(f"{v:.17g}" for v in a["xhi"]) + "\n")
            o.write(",".join(strings(a["spacing"])) + "\n")
            for i in idx:
                for i2 in range(nx[1]):
                    o.write(",".join(f"{v:.17g}" for v in data[i, :, i2]) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
