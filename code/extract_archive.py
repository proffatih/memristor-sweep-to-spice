"""
extract_archive.py - unpack an archive (here: the RAR5 file of the perovskite
data set) with the system libarchive through ctypes, for systems without
bsdtar/unrar. Regular files only; paths that would leave the target folder
are skipped.

    python3 -I extract_archive.py <archive> <empty target folder>
"""
import ctypes
import ctypes.util
import os
import sys


def main(src, dst):
    lib = ctypes.util.find_library("archive")
    if not lib:
        sys.exit("libarchive not found: install libarchive (or bsdtar) and retry")
    la = ctypes.CDLL(lib)
    vp = ctypes.c_void_p
    la.archive_read_new.restype = vp
    la.archive_read_support_filter_all.argtypes = [vp]
    la.archive_read_support_format_all.argtypes = [vp]
    la.archive_read_open_filename.argtypes = [vp, ctypes.c_char_p, ctypes.c_size_t]
    la.archive_read_next_header.argtypes = [vp, ctypes.POINTER(vp)]
    la.archive_entry_pathname.argtypes = [vp]
    la.archive_entry_pathname.restype = ctypes.c_char_p
    la.archive_entry_filetype.argtypes = [vp]
    la.archive_entry_filetype.restype = ctypes.c_uint
    la.archive_read_data.argtypes = [vp, vp, ctypes.c_size_t]
    la.archive_read_data.restype = ctypes.c_ssize_t
    la.archive_error_string.argtypes = [vp]
    la.archive_error_string.restype = ctypes.c_char_p
    dst = os.path.realpath(dst)
    a = la.archive_read_new()
    la.archive_read_support_filter_all(a)
    la.archive_read_support_format_all(a)
    if la.archive_read_open_filename(a, src.encode(), 10240) != 0:
        sys.exit(la.archive_error_string(a))
    e, buf, n = vp(), ctypes.create_string_buffer(1 << 16), 0
    while la.archive_read_next_header(a, ctypes.byref(e)) == 0:
        name = la.archive_entry_pathname(e).decode("utf-8", "replace")
        out = os.path.realpath(os.path.join(dst, name))
        if not out.startswith(dst + os.sep) or la.archive_entry_filetype(e) != 0o100000:
            continue
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "wb") as fh:
            while True:
                r = la.archive_read_data(a, buf, len(buf))
                if r < 0:
                    sys.exit(f"{name}: {la.archive_error_string(a)}")
                if r == 0:
                    break
                fh.write(buf.raw[:r])
        n += 1
    print(n, "files extracted to", dst)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
