"""Can a process give up its open files when a program wants to replace them?"""
import ctypes, mmap, msvcrt, os, platform, shutil, subprocess, sys, tempfile, threading, time
from ctypes import wintypes
from pathlib import Path

k = ctypes.WinDLL("kernel32", use_last_error=True)
k.CreateFileW.restype = wintypes.HANDLE
k.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                          wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
k.CloseHandle.argtypes = [wintypes.HANDLE]
k.CreateEventW.restype = wintypes.HANDLE
k.CreateEventW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.BOOL, ctypes.c_void_p]
k.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]

class OVERLAPPED(ctypes.Structure):
    _fields_ = [("Internal", ctypes.c_void_p), ("InternalHigh", ctypes.c_void_p),
                ("Offset", wintypes.DWORD), ("OffsetHigh", wintypes.DWORD), ("hEvent", wintypes.HANDLE)]
class IN(ctypes.Structure):
    _fields_ = [("v", wintypes.WORD), ("n", wintypes.WORD), ("level", wintypes.DWORD), ("flags", wintypes.DWORD)]
class OUT(ctypes.Structure):
    _fields_ = [("v", wintypes.WORD), ("n", wintypes.WORD), ("old", wintypes.DWORD), ("new", wintypes.DWORD),
                ("flags", wintypes.DWORD), ("access", wintypes.DWORD), ("share", wintypes.WORD)]
k.DeviceIoControl.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD,
                              ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p, ctypes.c_void_p]
print(platform.version())

def create(path, flags):
    h = k.CreateFileW(str(path), 0x80000000, 7, None, 3, flags, None)
    assert h != wintypes.HANDLE(-1).value, ctypes.get_last_error()
    return h

class Pin:
    def __init__(self, path):
        self.reader = open(msvcrt.open_osfhandle(create(path, 0x80), os.O_RDONLY | os.O_BINARY), "rb")
        self.h = create(path, 0x40000000)
        self.ov = OVERLAPPED(); self.ov.hEvent = k.CreateEventW(None, True, False, None)
        self.i, self.o = IN(1, ctypes.sizeof(IN), 1 | 2, 1), OUT(1, ctypes.sizeof(OUT))
        ok = k.DeviceIoControl(self.h, 0x90240, ctypes.byref(self.i), ctypes.sizeof(self.i),
                               ctypes.byref(self.o), ctypes.sizeof(self.o), None, ctypes.byref(self.ov))
        self.granted = not ok and ctypes.get_last_error() == 997
        self.error = ctypes.get_last_error()
        self.saved = None
        if self.granted:
            threading.Thread(target=self.wait, daemon=True).start()
    def wait(self):
        k.WaitForSingleObject(self.ov.hEvent, 0xFFFFFFFF)
        self.reader.seek(0); self.saved = self.reader.read()
        self.reader.close(); k.CloseHandle(self.h)
    def contents(self):
        if self.saved is not None: return self.saved
        self.reader.seek(0); return self.reader.read()

def write(path, *_):
    with open(path, "wb") as f: f.write(b"other")
def append(path, *_):
    with open(path, "ab") as f: f.write(b"other")
def other(code): return lambda p, new: subprocess.run([sys.executable, "-c", code, str(p), str(new)], check=True, stderr=subprocess.DEVNULL)

OPS = {
    "os.replace": lambda p, new: os.replace(new, p),
    "os.replace, process": other("import os,sys; os.replace(sys.argv[2], sys.argv[1])"),
    "rename away": lambda p, new: p.rename(p.with_suffix(".old")),
    "unlink": lambda p, new: p.unlink(),
    "unlink, write": lambda p, new: (p.unlink(), write(p)),
    "rmtree": lambda p, new: shutil.rmtree(p.parent),
    "rename directory": lambda p, new: p.parent.rename(p.parent.with_name("renamed")),
    "rename 2 directories": lambda p, new: p.parent.parent.rename(p.parent.parent.with_name("renamed")),
    "write in place": write,
    "write, process": other("import sys; open(sys.argv[1], 'wb').write(b'x')"),
    "append in place": append,
    "shutil.copy over": lambda p, new: shutil.copy(new, p),
    "shutil.move over": lambda p, new: shutil.move(new, p),
    "read": lambda p, new: p.read_bytes(),
    "read, process": other("import sys; open(sys.argv[1], 'rb').read()"),
    "copy away": lambda p, new: shutil.copy(p, new),
    "touch": lambda p, new: os.utime(p),
}
for n in (1, 2):
    print("--- pins:", n)
    for name, op in OPS.items():
        root = Path(tempfile.mkdtemp())
        d = root / "a" / "b"; d.mkdir(parents=True)
        p, new = d / "data.bin", root / "new.bin"
        old = b"old " * 1000000
        p.write_bytes(old); new.write_bytes(b"new")
        pins = [Pin(p) for _ in range(n)]
        t = time.perf_counter()
        try: op(p, new); r = "ok"
        except (OSError, subprocess.CalledProcessError) as e: r = f"{type(e).__name__} {getattr(e, 'winerror', '')}"
        t = time.perf_counter() - t
        time.sleep(0.2)
        print(f"{name:22} granted {[(x.granted, x.error) for x in pins]} {r:20} {t:.3f} s, gave up {[x.saved is not None for x in pins]}, kept {all(x.contents() == old for x in pins)}", flush=True)
