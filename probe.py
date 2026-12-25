"""What can a program do to a file that this process holds open with all sharing modes?"""
import ctypes, mmap, msvcrt, os, platform, shutil, sys, tempfile
from ctypes import wintypes
from pathlib import Path

k = ctypes.WinDLL("kernel32", use_last_error=True)
k.CreateFileW.restype = wintypes.HANDLE
k.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                          wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
print(platform.version(), sys.version)

def hold(path):
    h = k.CreateFileW(str(path), 0x80000000, 7, None, 3, 0x80, None)
    assert h != wintypes.HANDLE(-1).value, ctypes.get_last_error()
    return open(msvcrt.open_osfhandle(h, os.O_RDONLY | os.O_BINARY), "rb")

def append(path):
    with open(path, "ab") as f: f.write(b"more")
def write(path, *_):
    with open(path, "wb") as f: f.write(b"other")

OPS = {
    "os.replace": lambda p, new: os.replace(new, p),
    "Path.rename away": lambda p, new: p.rename(p.with_suffix(".old")),
    "unlink": lambda p, new: p.unlink(),
    "unlink, rename": lambda p, new: (p.unlink(), new.rename(p)),
    "unlink, write": lambda p, new: (p.unlink(), write(p)),
    "rmtree": lambda p, new: shutil.rmtree(p.parent),
    "rename directory": lambda p, new: p.parent.rename(p.parent.with_name("renamed")),
    "write in place": write,
    "append in place": lambda p, new: append(p),
    "shutil.copy over": lambda p, new: shutil.copy(new, p),
    "shutil.move over": lambda p, new: shutil.move(new, p),
}
for state in ("closed", "open", "mapped", "mapped, handle closed"):
    print("---", state)
    for name, op in OPS.items():
        root = Path(tempfile.mkdtemp())
        d = root / "dir"; d.mkdir()
        p, new = d / "data.bin", root / "new.bin"
        p.write_bytes(b"old " * 100000); new.write_bytes(b"new")
        f = m = None
        if state != "closed": f = hold(p)
        if state.startswith("mapped"): m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        if state == "mapped, handle closed": f.close()
        try: op(p, new); r = "ok"
        except OSError as e: r = f"{type(e).__name__} {e.winerror}"
        kept = ""
        if state == "open": f.seek(0); kept = f.read() == b"old " * 100000
        if m is not None:
            kept = m[:] == b"old " * 100000
        print(f"{name:20} {r:28} contents kept: {kept}")
