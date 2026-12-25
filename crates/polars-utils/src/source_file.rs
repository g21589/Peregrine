//! Files that are read again after the call that opened them returned.
//!
//! A deferred DataFrame holds a file instead of its decoded contents. Polars would have read
//! the file once, so later changes to that file must not show. An open handle keeps the
//! contents alive when the file is deleted or replaced. On Windows, it would be in the way of
//! programs that replace the file, so it is closed when one of them does, see `windows.rs`. The
//! remaining danger is a write in place:
//!
//! * Peregrine itself never does that to a pinned file. See [`replace_if_pinned`].
//! * If another program does it, reads fail instead of returning other data.

use std::any::Any;
use std::fs::File;
use std::io;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::SystemTime;

use bytes::Bytes;
use polars_error::{PolarsError, PolarsResult, polars_ensure, polars_err};

use crate::io::_limit_path_len_io_err;

#[cfg(windows)]
mod windows;

#[cfg(not(windows))]
use self::other::{FileId, OpenFile};
#[cfg(windows)]
use self::windows::{FileId, OpenFile};

/// A file to scan, which can be pinned to its contents at the time of opening. Clones share the
/// open file.
#[derive(Debug, Clone)]
pub struct SourceFile {
    file: Arc<OpenFile>,
    pin: Option<Arc<Pin>>,
}

/// Where the contents of a [`SourceFile`] are.
#[derive(Debug, Clone, Copy)]
pub enum Contents<'a> {
    File(&'a File),
    /// Another program needed the file, so it was closed. This only happens on Windows.
    Memory(&'a Bytes),
}

#[derive(Debug)]
struct Pin {
    id: FileId,
    version: Version,
    cache: Arc<FileCache>,
    #[cfg(windows)]
    file: Arc<OpenFile>,
}

/// Changes when a program writes to a file.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Version {
    len: u64,
    modified: SystemTime,
}

impl Version {
    fn of_file(file: &File) -> io::Result<Self> {
        let metadata = file.metadata()?;
        Ok(Self {
            len: metadata.len(),
            modified: metadata.modified()?,
        })
    }

    fn check(&self, file: &File) -> PolarsResult<()> {
        if Self::of_file(file)? != *self {
            return Err(changed_error());
        }
        Ok(())
    }
}

fn changed_error() -> PolarsError {
    polars_err!(
        ComputeError:
        "a file was changed while a DataFrame that was read from it is still in use\n\n\
        Peregrine reads large files when their data is needed. Write to a new file \
        and rename it, or set `PEREGRINE_DEFER_MIN_MB=inf` to read files at once."
    )
}

/// Lets the engine keep data with files that were pinned together, such as decoded columns.
pub type FileCache = OnceLock<Box<dyn Any + Send + Sync>>;

static PINS: Mutex<Vec<Weak<Pin>>> = Mutex::new(Vec::new());

/// Pinned files stay open. This leaves room for the files that the program opens itself.
fn max_pinned_files() -> usize {
    const MAX_PINNED_FILES: usize = 4096;

    #[cfg(unix)]
    {
        let mut limit = std::mem::MaybeUninit::<libc::rlimit>::uninit();
        // SAFETY: `limit` is valid for writes, and initialized if the call succeeds.
        if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, limit.as_mut_ptr()) } == 0 {
            let limit = unsafe { limit.assume_init() }.rlim_cur;
            return MAX_PINNED_FILES.min(usize::try_from(limit / 2).unwrap_or(usize::MAX));
        }
    }
    MAX_PINNED_FILES
}

impl From<File> for SourceFile {
    fn from(file: File) -> Self {
        Self {
            file: Arc::new(file.into()),
            pin: None,
        }
    }
}

#[cfg(not(windows))]
impl std::ops::Deref for SourceFile {
    type Target = File;

    fn deref(&self) -> &File {
        &self.file.0
    }
}

impl SourceFile {
    /// Opens files that are read as one table. Fails if too many files would be open.
    pub fn open_pinned<P: AsRef<Path>>(paths: &[P]) -> PolarsResult<Vec<Self>> {
        let mut pins = PINS.lock().unwrap();
        pins.retain(|pin| pin.strong_count() > 0);
        let max_files = max_pinned_files();
        polars_ensure!(
            pins.len() + paths.len() <= max_files,
            ComputeError: "cannot keep more than {max_files} files open"
        );

        let cache = Arc::new(FileCache::new());
        let open = |path: &Path| {
            let (file, id, version) = OpenFile::open_locked(path)?;
            let pin = Arc::new(Pin {
                id,
                version,
                cache: cache.clone(),
                #[cfg(windows)]
                file: file.clone(),
            });
            io::Result::Ok(Self {
                file,
                pin: Some(pin),
            })
        };
        let files = paths
            .iter()
            .map(|path| open(path.as_ref()).map_err(|e| _limit_path_len_io_err(path.as_ref(), e)))
            .collect::<PolarsResult<Vec<_>>>()?;
        pins.extend(files.iter().flat_map(|file| &file.pin).map(Arc::downgrade));
        Ok(files)
    }

    pub fn is_pinned(&self) -> bool {
        self.pin.is_some()
    }

    /// The cache of the files that were pinned together with this one.
    pub fn cache(&self) -> Option<&Arc<FileCache>> {
        self.pin.as_ref().map(|pin| &pin.cache)
    }

    /// The number of bytes in this file.
    pub fn size(&self) -> PolarsResult<u64> {
        match &self.pin {
            Some(pin) => Ok(pin.version.len),
            None => self.read(|contents| match contents {
                Contents::File(file) => Ok(file.metadata()?.len()),
                Contents::Memory(bytes) => Ok(bytes.len() as u64),
            }),
        }
    }

    /// Reads from this file with the given function, which must not call this again.
    ///
    /// Fails if this file is pinned and was written to, so that the data that was read is known
    /// to be the data that was pinned.
    pub fn read<T>(&self, read: impl FnOnce(Contents<'_>) -> PolarsResult<T>) -> PolarsResult<T> {
        self.file.read(|contents| {
            let out = read(contents)?;
            if let (Contents::File(file), Some(pin)) = (contents, &self.pin) {
                pin.version.check(file)?;
            }
            Ok(out)
        })
    }
}

/// Call this before opening `path` to overwrite it. If a pinned file is there, this removes it
/// from the directory, so that the pin keeps the old contents and the caller creates a new file.
pub(crate) fn replace_if_pinned(path: &Path) -> io::Result<Replaced> {
    let mut pins = PINS.lock().unwrap();
    pins.retain(|pin| pin.strong_count() > 0);
    if pins.is_empty() {
        return Ok(Replaced(None));
    }
    let Ok(file) = File::open(path) else {
        // There is no such file, or the caller will get the same error.
        return Ok(Replaced(None));
    };
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Ok(Replaced(None));
    }
    let id = FileId::of_file(&file)?;
    let pins: Vec<Arc<Pin>> = pins.iter().filter_map(Weak::upgrade).collect();
    let pins: Vec<_> = pins.iter().filter(|pin| pin.id == id).collect();
    if pins.is_empty() {
        return Ok(Replaced(None));
    }
    // The files can stay open, as they do not prevent this.
    #[cfg(windows)]
    pins.iter().for_each(|pin| pin.file.unlock());
    // Keep symbolic links to the file intact.
    std::fs::remove_file(std::fs::canonicalize(path)?)?;
    Ok(Replaced(Some(metadata.permissions())))
}

/// The permissions of a file that [`replace_if_pinned`] removed.
#[must_use]
pub(crate) struct Replaced(Option<std::fs::Permissions>);

impl Replaced {
    pub(crate) fn restore_permissions(self, file: &File) -> io::Result<()> {
        match self.0 {
            Some(permissions) => file.set_permissions(permissions),
            None => Ok(()),
        }
    }
}

/// Open files do not get in the way of other programs here.
#[cfg(not(windows))]
mod other {
    use std::fs::File;
    use std::io;
    use std::path::Path;
    use std::sync::Arc;

    use polars_error::PolarsResult;

    use super::{Contents, Version};

    #[derive(Debug)]
    pub(super) struct OpenFile(pub(super) File);

    impl From<File> for OpenFile {
        fn from(file: File) -> Self {
            Self(file)
        }
    }

    impl OpenFile {
        pub(super) fn open_locked(path: &Path) -> io::Result<(Arc<Self>, FileId, Version)> {
            let file = File::open(path)?;
            let (id, version) = (FileId::of_file(&file)?, Version::of_file(&file)?);
            Ok((Arc::new(Self(file)), id, version))
        }

        pub(super) fn read<T>(
            &self,
            read: impl FnOnce(Contents<'_>) -> PolarsResult<T>,
        ) -> PolarsResult<T> {
            read(Contents::File(&self.0))
        }
    }

    #[cfg(unix)]
    #[derive(Debug, PartialEq, Eq)]
    pub(super) struct FileId {
        device: u64,
        inode: u64,
    }

    #[cfg(unix)]
    impl FileId {
        pub(super) fn of_file(file: &File) -> io::Result<Self> {
            use std::os::unix::fs::MetadataExt;

            let metadata = file.metadata()?;
            Ok(Self {
                device: metadata.dev(),
                inode: metadata.ino(),
            })
        }
    }

    /// These platforms have no file system that can replace files.
    #[cfg(not(unix))]
    #[derive(Debug, PartialEq, Eq)]
    pub(super) struct FileId;

    #[cfg(not(unix))]
    impl FileId {
        pub(super) fn of_file(_file: &File) -> io::Result<Self> {
            Err(io::ErrorKind::Unsupported.into())
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Seek, Write};

    use super::*;
    use crate::io::create_file;

    fn try_read(file: &SourceFile) -> PolarsResult<String> {
        file.read(|contents| {
            let mut out = String::new();
            match contents {
                Contents::File(mut file) => {
                    file.rewind()?;
                    file.read_to_string(&mut out)?;
                },
                Contents::Memory(bytes) => _ = bytes.as_ref().read_to_string(&mut out)?,
            }
            Ok(out)
        })
    }

    fn read(file: &SourceFile) -> String {
        try_read(file).unwrap()
    }

    fn pin(path: &Path) -> SourceFile {
        SourceFile::open_pinned(&[path]).unwrap().pop().unwrap()
    }

    fn temp_path(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("peregrine-pin-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(name)
    }

    #[test]
    fn own_writes_keep_the_pinned_contents() {
        let path = temp_path("own");
        std::fs::write(&path, "old").unwrap();
        let pinned = pin(&path);

        create_file(&path).unwrap().write_all(b"new").unwrap();

        assert_eq!(std::fs::read_to_string(&path).unwrap(), "new");
        assert_eq!(read(&pinned), "old");
    }

    #[test]
    fn deleted_file_stays_readable() {
        let path = temp_path("deleted");
        std::fs::write(&path, "old").unwrap();
        let pinned = pin(&path);
        std::fs::remove_file(&path).unwrap();
        assert_eq!(read(&pinned.clone()), "old");
    }

    #[test]
    fn number_of_pinned_files_is_limited() {
        let path = temp_path("many");
        std::fs::write(&path, "old").unwrap();
        assert!(SourceFile::open_pinned(&vec![&path; max_pinned_files() + 1]).is_err());
        let files = SourceFile::open_pinned(&[&path, &path]).unwrap();
        assert!(Arc::ptr_eq(
            files[0].cache().unwrap(),
            files[1].cache().unwrap()
        ));
        assert!(!Arc::ptr_eq(
            files[0].cache().unwrap(),
            pin(&path).cache().unwrap()
        ));
    }

    #[test]
    fn foreign_write_is_detected() {
        let path = temp_path("foreign");
        std::fs::write(&path, "old").unwrap();
        let pinned = pin(&path);
        std::fs::write(&path, "newer").unwrap();
        assert!(try_read(&pinned).is_err());
        // A file that is not pinned is not checked.
        let file = SourceFile::from(File::open(&path).unwrap());
        std::fs::write(&path, "newest").unwrap();
        assert_eq!(read(&file), "newest");
    }

    #[test]
    fn other_programs_can_replace_or_move_the_file() {
        type Change = fn(&Path, &Path) -> io::Result<()>;
        let changes: [Change; 5] = [
            |path, new| std::fs::rename(new, path),
            |path, _| std::fs::rename(path, path.with_extension("moved")),
            |path, _| std::fs::remove_file(path),
            |path, _| std::fs::remove_dir_all(path.parent().unwrap()),
            |path, _| {
                let directory = path.parent().unwrap();
                std::fs::rename(directory, directory.with_extension("moved"))
            },
        ];
        for (i, change) in changes.into_iter().enumerate() {
            let (directory, new) = (temp_path(&format!("dir-{i}")), temp_path("new"));
            std::fs::create_dir(&directory).unwrap();
            let path = directory.join("file");
            std::fs::write(&path, "old").unwrap();
            std::fs::write(&new, "new").unwrap();
            let pinned = [pin(&path), pin(&path)];
            change(&path, &new).unwrap();
            assert_eq!(pinned.each_ref().map(read), ["old", "old"]);
        }
    }

    /// The function that Python uses to replace files, unlike Rust.
    #[cfg(windows)]
    #[test]
    fn file_is_closed_for_other_programs() {
        use std::os::windows::ffi::OsStrExt;

        use windows_sys::Win32::Storage::FileSystem::{MOVEFILE_REPLACE_EXISTING, MoveFileExW};

        let (path, new) = (temp_path("replaced"), temp_path("replacement"));
        std::fs::write(&path, "old").unwrap();
        std::fs::write(&new, "new").unwrap();
        let pinned = pin(&path);
        assert!(pinned.read(|c| Ok(matches!(c, Contents::File(_)))).unwrap());

        let wide =
            |path: &Path| -> Vec<u16> { path.as_os_str().encode_wide().chain([0]).collect() };
        let (from, to) = (wide(&new), wide(&path));
        // SAFETY: Both are strings that end with a zero.
        let ok = unsafe { MoveFileExW(from.as_ptr(), to.as_ptr(), MOVEFILE_REPLACE_EXISTING) };
        assert_ne!(ok, 0, "{}", io::Error::last_os_error());

        assert_eq!(std::fs::read_to_string(&path).unwrap(), "new");
        assert_eq!(read(&pinned), "old");
        assert!(
            pinned
                .read(|c| Ok(matches!(c, Contents::Memory(_))))
                .unwrap()
        );
    }

    #[cfg(unix)]
    #[test]
    fn replacing_keeps_links_and_permissions() {
        use std::os::unix::fs::PermissionsExt;

        let (path, link) = (temp_path("target"), temp_path("link"));
        std::fs::write(&path, "old").unwrap();
        std::fs::set_permissions(&path, PermissionsExt::from_mode(0o640)).unwrap();
        let _ = std::fs::remove_file(&link);
        std::os::unix::fs::symlink(&path, &link).unwrap();
        let pinned = pin(&link);

        create_file(&link).unwrap().write_all(b"new").unwrap();

        assert!(std::fs::symlink_metadata(&link).unwrap().is_symlink());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "new");
        let mode = std::fs::metadata(&path).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o640);
        assert_eq!(read(&pinned), "old");
    }
}
