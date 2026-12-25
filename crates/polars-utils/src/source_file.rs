//! Files that are read again after the call that opened them returned.
//!
//! A deferred DataFrame holds a file instead of its decoded contents. Polars would have read
//! the file once, so later changes to that file must not show. An open handle keeps the
//! contents alive when the file is deleted or replaced. The remaining danger is a write in
//! place:
//!
//! * Peregrine itself never does that to a pinned file. See [`replace_if_pinned`].
//! * If another program does it, reads fail instead of returning other data.

use std::any::Any;
use std::fs::{File, Metadata};
use std::io;
use std::ops::Deref;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::SystemTime;

use polars_error::{PolarsResult, polars_bail, polars_ensure};

use crate::io::_limit_path_len_io_err;

/// A file to scan, which can be pinned to its contents at the time of opening. Clones share the
/// open file.
#[derive(Debug, Clone)]
pub struct SourceFile {
    file: Arc<File>,
    pin: Option<Arc<Pin>>,
}

#[derive(Debug)]
struct Pin {
    id: FileId,
    len: u64,
    modified: SystemTime,
    cache: Arc<FileCache>,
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
            file: Arc::new(file),
            pin: None,
        }
    }
}

impl Deref for SourceFile {
    type Target = File;

    fn deref(&self) -> &File {
        &self.file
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
            let file = File::open(path)?;
            let metadata = file.metadata()?;
            let pin = Arc::new(Pin {
                id: FileId::of_file(&file, &metadata)?,
                len: metadata.len(),
                modified: metadata.modified()?,
                cache: cache.clone(),
            });
            io::Result::Ok(Self {
                file: Arc::new(file),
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

    /// Fails if this file is pinned and was written to. Call this after reading, so that the
    /// data that was read is known to be the data that was pinned.
    pub fn check_unchanged(&self) -> PolarsResult<()> {
        if let Some(pin) = &self.pin {
            let metadata = self.file.metadata()?;
            if metadata.len() != pin.len || metadata.modified()? != pin.modified {
                polars_bail!(
                    ComputeError:
                    "a file was changed while a DataFrame that was read from it is still in use\n\n\
                    Peregrine reads large files when their data is needed. Write to a new file \
                    and rename it, or set `PEREGRINE_DEFER_MIN_MB=inf` to read files at once."
                );
            }
        }
        Ok(())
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
    let id = FileId::of_file(&file, &metadata)?;
    let is_pinned = |pin: &Weak<Pin>| pin.upgrade().is_some_and(|pin| pin.id == id);
    if !metadata.is_file() || !pins.iter().any(is_pinned) {
        return Ok(Replaced(None));
    }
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

#[cfg(unix)]
#[derive(Debug, PartialEq, Eq)]
struct FileId {
    device: u64,
    inode: u64,
}

#[cfg(unix)]
impl FileId {
    fn of_file(_file: &File, metadata: &Metadata) -> io::Result<Self> {
        use std::os::unix::fs::MetadataExt;
        Ok(Self {
            device: metadata.dev(),
            inode: metadata.ino(),
        })
    }
}

#[cfg(windows)]
#[derive(Debug, PartialEq, Eq)]
struct FileId(same_file::Handle);

#[cfg(windows)]
impl FileId {
    fn of_file(file: &File, _metadata: &Metadata) -> io::Result<Self> {
        same_file::Handle::from_file(file.try_clone()?).map(Self)
    }
}

/// Other platforms have no file system that can replace files.
#[cfg(not(any(unix, windows)))]
#[derive(Debug, PartialEq, Eq)]
struct FileId;

#[cfg(not(any(unix, windows)))]
impl FileId {
    fn of_file(_file: &File, _metadata: &Metadata) -> io::Result<Self> {
        Err(io::ErrorKind::Unsupported.into())
    }
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Seek, Write};

    use super::*;
    use crate::io::create_file;

    fn read(mut file: &File) -> String {
        let mut out = String::new();
        file.rewind().unwrap();
        file.read_to_string(&mut out).unwrap();
        out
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
        pinned.check_unchanged().unwrap();
    }

    #[test]
    fn deleted_file_stays_readable() {
        let path = temp_path("deleted");
        std::fs::write(&path, "old").unwrap();
        let pinned = pin(&path);
        std::fs::remove_file(&path).unwrap();
        assert_eq!(read(&pinned), "old");
        pinned.clone().check_unchanged().unwrap();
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
        assert!(pinned.check_unchanged().is_err());
        // A file that is not pinned is not checked.
        SourceFile::from(File::open(&path).unwrap())
            .check_unchanged()
            .unwrap();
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
