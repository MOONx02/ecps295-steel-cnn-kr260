import os, fcntl, ctypes, mmap

class Alloc(ctypes.Structure):
    _fields_ = [("len", ctypes.c_uint64), ("fd", ctypes.c_uint32),
                ("fd_flags", ctypes.c_uint32), ("heap_flags", ctypes.c_uint64)]

IOC = 0xC0184800
heap = open("/dev/dma_heap/reserved", "rb", buffering=0)
a = Alloc(len=8192, fd=0, fd_flags=os.O_RDWR | os.O_CLOEXEC, heap_flags=0)
fcntl.ioctl(heap.fileno(), IOC, a)
print("fd", a.fd)
m = mmap.mmap(a.fd, a.len)
m[:] = b"\x00" * a.len
# pagemap
vaddr = ctypes.addressof(ctypes.c_char.from_buffer(m))
print("vaddr attempt skipped for mmap object")

# Try DRI dumb buffer
import array, struct
dri = open("/dev/dri/card0", "r+b", buffering=0)
# DRM_IOCTL_MODE_CREATE_DUMB = IOWR('d', 0xB2, struct)
# struct drm_mode_create_dumb { height, width, bpp, flags, handle, pitch, size }
# On zocl this may allocate CMA

# Check bootargs / relaxed
print("bootargs:", open("/proc/cmdline").read())