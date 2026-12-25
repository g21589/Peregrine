//! Open files that give way to other programs.
//!
//! Windows refuses to replace an open file, or to rename a directory with an open file in it. A
//! program that does so works with Polars, which closes files after reading them. So the files
//! here have an [opportunistic lock]: Windows tells their owner about the attempt, and lets the
//! program wait until the file is closed. By then, its contents are in memory.
//!
//! [opportunistic lock]: https://learn.microsoft.com/en-us/windows/win32/fileio/opportunistic-locks

use std::fs::File;
use std::io::{self, Read, Seek};
use std::mem;
use std::os::windows::fs::OpenOptionsExt;
use std::os::windows::io::AsRawHandle;
use std::path::Path;
use std::ptr::null_mut;
use std::sync::{Arc, OnceLock, PoisonError, RwLock, Weak};

use bytes::Bytes;
use polars_error::{PolarsResult, polars_err};
use windows_sys::Win32::Foundation::{ERROR_IO_PENDING, HANDLE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::Storage::FileSystem::{
    BY_HANDLE_FILE_INFORMATION, FILE_FLAG_OVERLAPPED, GetFileInformationByHandle,
};
use windows_sys::Win32::System::IO::{
    CreateIoCompletionPort, DeviceIoControl, GetQueuedCompletionStatus, OVERLAPPED,
};
use windows_sys::Win32::System::Ioctl::{
    FSCTL_REQUEST_OPLOCK, OPLOCK_LEVEL_CACHE_HANDLE, OPLOCK_LEVEL_CACHE_READ,
    REQUEST_OPLOCK_CURRENT_VERSION, REQUEST_OPLOCK_INPUT_BUFFER, REQUEST_OPLOCK_INPUT_FLAG_REQUEST,
    REQUEST_OPLOCK_OUTPUT_BUFFER,
};
use windows_sys::Win32::System::Threading::INFINITE;

use super::{Contents, Version, changed_error};

#[derive(Debug)]
pub(super) struct OpenFile {
    state: RwLock<State>,
}

#[derive(Debug)]
enum State {
    Open {
        file: File,
        /// Tells other programs to wait as long as it is open.
        lock: Option<Lock>,
    },
    InMemory(Bytes),
    /// Another program wrote to the file.
    Changed,
    /// The contents could not be read when another program needed the file.
    Lost(String),
}

/// A second handle of the file, which has the lock.
#[derive(Debug)]
struct Lock {
    _file: File,
    version: Version,
}

impl From<File> for OpenFile {
    fn from(file: File) -> Self {
        let state = State::Open { file, lock: None };
        Self {
            state: RwLock::new(state),
        }
    }
}

impl OpenFile {
    /// Fails if the file system has no such locks, which is the case for network drives.
    pub(super) fn open_locked(path: &Path) -> io::Result<(Arc<Self>, FileId, Version)> {
        let file = File::open(path)?;
        let lock = File::options()
            .read(true)
            .custom_flags(FILE_FLAG_OVERLAPPED)
            .open(path)?;
        let id = FileId::of_file(&file)?;
        let version = Version::of_file(&file)?;
        let out = Arc::new(Self::from(file));
        {
            // Holding this makes a program that needs the file wait for the end of this block.
            let mut state = out.state.write().unwrap();
            request_lock(&lock, Arc::downgrade(&out))?;
            // The path could have been given to another file, or written to, in the meantime.
            if FileId::of_file(&lock)? != id || Version::of_file(&lock)? != version {
                return Err(io::Error::other("the file was changed while opening it"));
            }
            let State::Open { lock: slot, .. } = &mut *state else {
                unreachable!()
            };
            *slot = Some(Lock {
                _file: lock,
                version,
            });
        }
        Ok((out, id, version))
    }

    /// Calls `read` with the contents. The file stays open until it returns.
    pub(super) fn read<T>(
        &self,
        read: impl FnOnce(Contents<'_>) -> PolarsResult<T>,
    ) -> PolarsResult<T> {
        match &*self.state.read().unwrap_or_else(PoisonError::into_inner) {
            State::Open { file, .. } => read(Contents::File(file)),
            State::InMemory(bytes) => read(Contents::Memory(bytes)),
            State::Changed => Err(changed_error()),
            State::Lost(message) => Err(polars_err!(
                ComputeError: "cannot read a file that another program has replaced: {message}"
            )),
        }
    }

    /// Lets other programs delete the file, but not replace it. It stays open.
    pub(super) fn unlock(&self) {
        let mut state = self.state.write().unwrap_or_else(PoisonError::into_inner);
        if let State::Open { lock, .. } = &mut *state {
            *lock = None;
        }
    }

    /// Closes the file for another program, which waits for that unless it writes to the file.
    fn release(&self, is_written: bool) {
        let mut state = self.state.write().unwrap_or_else(PoisonError::into_inner);
        let State::Open {
            file,
            lock: Some(lock),
        } = &*state
        else {
            return;
        };
        let read = || -> PolarsResult<Bytes> {
            let mut bytes = Vec::new();
            let len = lock.version.len as usize;
            bytes.try_reserve_exact(len).map_err(io::Error::other)?;
            let mut file = file;
            file.rewind()?;
            file.take(len as u64).read_to_end(&mut bytes)?;
            lock.version.check(file)?;
            Ok(bytes.into())
        };
        *state = if is_written {
            State::Changed
        } else {
            match read() {
                Ok(bytes) => State::InMemory(bytes),
                Err(err) => State::Lost(err.to_string()),
            }
        };
    }
}

/// A request for a lock. Windows completes it once a program needs the file, or once the file is
/// closed.
#[repr(C)]
struct Request {
    /// Has to come first, as the address of this field identifies the request.
    overlapped: OVERLAPPED,
    input: REQUEST_OPLOCK_INPUT_BUFFER,
    output: REQUEST_OPLOCK_OUTPUT_BUFFER,
    file: Weak<OpenFile>,
}

fn request_lock(lock: &File, file: Weak<OpenFile>) -> io::Result<()> {
    let handle = lock.as_raw_handle() as HANDLE;
    // SAFETY: Both handles are open.
    if unsafe { CreateIoCompletionPort(handle, completion_port()?, 0, 0) }.is_null() {
        return Err(io::Error::last_os_error());
    }

    let request = Box::into_raw(Box::new(Request {
        // SAFETY: These are plain structures of integers and pointers.
        overlapped: unsafe { mem::zeroed() },
        input: REQUEST_OPLOCK_INPUT_BUFFER {
            StructureVersion: REQUEST_OPLOCK_CURRENT_VERSION as u16,
            StructureLength: size_of::<REQUEST_OPLOCK_INPUT_BUFFER>() as u16,
            RequestedOplockLevel: OPLOCK_LEVEL_CACHE_READ | OPLOCK_LEVEL_CACHE_HANDLE,
            Flags: REQUEST_OPLOCK_INPUT_FLAG_REQUEST,
        },
        output: unsafe { mem::zeroed() },
        file,
    }));
    // SAFETY: The buffers live until the request completes, see `wait_for_programs`.
    let is_complete = unsafe {
        DeviceIoControl(
            handle,
            FSCTL_REQUEST_OPLOCK,
            (&raw const (*request).input).cast(),
            size_of::<REQUEST_OPLOCK_INPUT_BUFFER>() as u32,
            (&raw mut (*request).output).cast(),
            size_of::<REQUEST_OPLOCK_OUTPUT_BUFFER>() as u32,
            null_mut(),
            &raw mut (*request).overlapped,
        )
    } != 0;
    if is_complete {
        // The other thread gets this request.
        return Ok(());
    }
    let error = io::Error::last_os_error();
    if error.raw_os_error() == Some(ERROR_IO_PENDING as i32) {
        return Ok(());
    }
    // SAFETY: The request failed, so Windows does not use it anymore.
    drop(unsafe { Box::from_raw(request) });
    Err(error)
}

/// The port that gets all completed requests.
fn completion_port() -> io::Result<HANDLE> {
    static PORT: OnceLock<Result<usize, i32>> = OnceLock::new();
    let port = PORT.get_or_init(|| {
        let last_error = || {
            io::Error::last_os_error()
                .raw_os_error()
                .unwrap_or_default()
        };
        // SAFETY: These arguments create a new port.
        let port = unsafe { CreateIoCompletionPort(INVALID_HANDLE_VALUE, null_mut(), 0, 1) };
        if port.is_null() {
            return Err(last_error());
        }
        let port = port as usize;
        std::thread::Builder::new()
            .name("peregrine-files".into())
            .spawn(move || wait_for_programs(port as HANDLE))
            .map_err(|err| err.raw_os_error().unwrap_or_default())?;
        Ok(port)
    });
    match port {
        Ok(port) => Ok(*port as HANDLE),
        Err(code) => Err(io::Error::from_raw_os_error(*code)),
    }
}

fn wait_for_programs(port: HANDLE) {
    loop {
        let (mut n_bytes, mut key, mut overlapped) = (0, 0, null_mut());
        // SAFETY: The port stays open until the process ends.
        unsafe {
            GetQueuedCompletionStatus(port, &mut n_bytes, &mut key, &mut overlapped, INFINITE)
        };
        if overlapped.is_null() {
            return;
        }
        // SAFETY: Only `request_lock` uses this port, and it does so once for each request.
        let request = unsafe { Box::from_raw(overlapped.cast::<Request>()) };
        // This is `None` if the request is complete because the file was closed.
        if let Some(file) = request.file.upgrade() {
            // Programs that replace, delete or rename the file leave the right to cache reads.
            let is_written = request.output.NewOplockLevel & OPLOCK_LEVEL_CACHE_READ == 0;
            file.release(is_written);
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct FileId {
    volume: u32,
    index: (u32, u32),
}

impl FileId {
    pub(super) fn of_file(file: &File) -> io::Result<Self> {
        // SAFETY: This is a plain structure of integers.
        let mut info: BY_HANDLE_FILE_INFORMATION = unsafe { mem::zeroed() };
        // SAFETY: The handle is open, and `info` is valid for writes.
        if unsafe { GetFileInformationByHandle(file.as_raw_handle() as HANDLE, &mut info) } == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(Self {
            volume: info.dwVolumeSerialNumber,
            index: (info.nFileIndexHigh, info.nFileIndexLow),
        })
    }
}
