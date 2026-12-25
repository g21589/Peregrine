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
use std::sync::{Arc, Mutex, Weak};
use std::time::SystemTime;

use polars_error::{PolarsResult, polars_bail};

use crate::io::_limit_path_len_io_err;

/// A file to scan, which can be pinned to its contents at the time of opening.
#[derive(Debug)]
pub struct SourceFile {
    file: File,
    pin: Option<Arc<Pin>>,
}

/// Shared by all handles to the same pinned file.
pub struct Pin {
    id: FileId,
    len: u64,
    modified: SystemTime,
    /// Lets the engine keep data with the file, such as decoded columns.
    pub cache: Mutex<Option<Box<dyn Any + Send>>>,
}

impl std::fmt::Debug for Pin {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Pin").field("id", &self.id).finish()
    }
}

static PINS: Mutex<Vec<Weak<Pin>>> = Mutex::new(Vec::new());

impl From<File> for SourceFile {
    fn from(file: File) -> Self {
        Self { file, pin: None }
    }
}

impl Deref for SourceFile {
    type Target = File;

    fn deref(&self) -> &File {
        &self.file
    }
}

impl SourceFile {
    pub fn open_pinned(path: &Path) -> PolarsResult<Self> {
        let with_path = |err| _limit_path_len_io_err(path, err);
        let file = File::open(path).map_err(with_path)?;
        let metadata = file.metadata().map_err(with_path)?;
        let pin = Arc::new(Pin {
            id: FileId::of_file(&file, &metadata).map_err(with_path)?,
            len: metadata.len(),
            modified: metadata.modified().map_err(with_path)?,
            cache: Mutex::new(None),
        });

        let mut pins = PINS.lock().unwrap();
        pins.retain(|pin| pin.strong_count() > 0);
        pins.push(Arc::downgrade(&pin));
        drop(pins);

        Ok(Self {
            file,
            pin: Some(pin),
        })
    }

    pub fn try_clone(&self) -> io::Result<Self> {
        Ok(Self {
            file: self.file.try_clone()?,
            pin: self.pin.clone(),
        })
    }

    pub fn pin(&self) -> Option<&Arc<Pin>> {
        self.pin.as_ref()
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

    fn temp_path(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("peregrine-pin-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(name)
    }

    #[test]
    fn own_writes_keep_the_pinned_contents() {
        let path = temp_path("own");
        std::fs::write(&path, "old").unwrap();
        let pinned = SourceFile::open_pinned(&path).unwrap();

        create_file(&path).unwrap().write_all(b"new").unwrap();

        assert_eq!(std::fs::read_to_string(&path).unwrap(), "new");
        assert_eq!(read(&pinned), "old");
        pinned.check_unchanged().unwrap();
    }

    #[test]
    fn deleted_file_stays_readable() {
        let path = temp_path("deleted");
        std::fs::write(&path, "old").unwrap();
        let pinned = SourceFile::open_pinned(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(read(&pinned), "old");
        pinned.try_clone().unwrap().check_unchanged().unwrap();
    }

    #[test]
    fn foreign_write_is_detected() {
        let path = temp_path("foreign");
        std::fs::write(&path, "old").unwrap();
        let pinned = SourceFile::open_pinned(&path).unwrap();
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
        let pinned = SourceFile::open_pinned(&link).unwrap();

        create_file(&link).unwrap().write_all(b"new").unwrap();

        assert!(std::fs::symlink_metadata(&link).unwrap().is_symlink());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "new");
        let mode = std::fs::metadata(&path).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o640);
        assert_eq!(read(&pinned), "old");
    }
}
