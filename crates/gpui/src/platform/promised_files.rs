//! Files that another application offers in a drag before they are on disk, such as an attachment of
//! a mail or a file in an archive. They are written into a folder of their own after the drop, and
//! the window gets their paths like those of any other files.
use crate::{ExternalPaths, FileDropEvent, Pixels, Point};
use std::{
    cell::Cell,
    collections::{HashMap, HashSet},
    fs::{self, File},
    io::{self, Write},
    path::{Path, PathBuf},
    time::{Duration, SystemTime},
};
use uuid::Uuid;

const FOLDER_PREFIX: &str = "gpui-drop-";

/// How long dropped files stay. An application can still read them after a restart, for example to
/// go on with an upload.
const KEPT_FOR: Duration = Duration::from_secs(7 * 24 * 60 * 60);

/// The most bytes that GPUI writes for one drop, so that a source that never ends doesn't fill the
/// disk.
const MAX_BYTES: u64 = 8 << 30;

/// What the source says about a file before the drop.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct PromisedFile {
    /// Its name. A file in a folder has the path from the outermost one.
    pub name: String,
    /// Whether it is a folder.
    pub is_directory: bool,
}

/// The files of one drag. Nothing is on disk before [`PromisedFiles::create_folder`], and all of it
/// is removed again unless [`PromisedFiles::deliver`] hands it to the window.
#[derive(Debug)]
pub struct PromisedFiles {
    folder: PathBuf,
    /// Where each file goes in the folder. A file whose name can't be used has no path.
    files: Vec<Option<(PathBuf, bool)>>,
    bytes_left: Cell<u64>,
    is_delivered: bool,
}

/// A file that is written with what the source sends.
#[derive(Debug)]
pub struct PromisedFileWriter<'a> {
    file: File,
    bytes_left: &'a Cell<u64>,
    is_empty: bool,
}

impl PromisedFileWriter<'_> {
    /// Whether nothing has been written yet.
    pub fn is_empty(&self) -> bool {
        self.is_empty
    }
}

impl Write for PromisedFileWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let left = self.bytes_left.get().checked_sub(bytes.len() as u64);
        let left = left.ok_or(io::ErrorKind::FileTooLarge)?;
        let written = self.file.write(bytes)?;
        self.bytes_left.set(left + (bytes.len() - written) as u64);
        self.is_empty &= written == 0;
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}

impl PromisedFiles {
    /// The most files that are taken from one drag. The names of others are ignored.
    pub const MAX_FILES: usize = 4096;

    /// Finds a place for the files, unless none of them has a name that can be used.
    pub fn new(offered: impl IntoIterator<Item = PromisedFile>) -> Option<Self> {
        Self::new_in(&std::env::temp_dir(), offered)
    }

    fn new_in(parent: &Path, offered: impl IntoIterator<Item = PromisedFile>) -> Option<Self> {
        let mut files = Vec::<Option<(PathBuf, bool)>>::new();
        // The number that the next file with the same name gets.
        let mut taken = HashMap::<String, usize>::new();
        let key = |path: &Path| path.to_string_lossy().to_lowercase();
        for PromisedFile { name, is_directory } in offered.into_iter().take(Self::MAX_FILES) {
            let path = relative_path(&name, cfg!(windows)).map(|path| {
                // Two attachments of a mail can have the same name.
                let mut free = path.clone();
                while !is_directory && taken.contains_key(&key(&free)) {
                    let number = taken.entry(key(&path)).or_insert(2);
                    free = numbered(&path, *number);
                    *number += 1;
                }
                taken.entry(key(&free)).or_insert(2);
                free
            });
            files.push(path.map(|path| (path, is_directory)));
        }
        files.iter().any(Option::is_some).then(|| Self {
            folder: parent.join(format!("{FOLDER_PREFIX}{}", Uuid::new_v4())),
            files,
            bytes_left: Cell::new(MAX_BYTES),
            is_delivered: false,
        })
    }

    /// Lowers the number of bytes that GPUI writes for this drop.
    pub fn limit_bytes(&self, most: u64) {
        self.bytes_left.set(self.bytes_left.get().min(most));
    }

    /// The folder that the source or [`PromisedFiles::create_file`] writes to.
    pub fn folder(&self) -> &Path {
        &self.folder
    }

    /// Where the files will be, without those inside of other offered folders.
    pub fn paths(&self) -> ExternalPaths {
        let mut paths = ExternalPaths::default();
        let mut known = HashSet::new();
        for outermost in self
            .files
            .iter()
            .flatten()
            .filter_map(|(path, _)| path.iter().next())
        {
            if known.insert(outermost) {
                paths.0.push(self.folder.join(outermost));
            }
        }
        paths
    }

    /// Creates the folder, which only this user can open.
    pub fn create_folder(&self) -> io::Result<()> {
        if let Some(parent) = self.folder.parent() {
            remove_old_folders(parent, SystemTime::now());
        }
        cfg_select! {
            unix => {
                use std::os::unix::fs::DirBuilderExt as _;
                fs::DirBuilder::new().mode(0o700).create(&self.folder)
            }
            _ => fs::create_dir(&self.folder),
        }
    }

    /// Creates the file that was offered at `index`. There is nothing to write for a folder or a
    /// file whose name can't be used.
    pub fn create_file(&self, index: usize) -> io::Result<Option<PromisedFileWriter<'_>>> {
        let Some(Some((path, is_directory))) = self.files.get(index) else {
            return Ok(None);
        };
        let path = self.folder.join(path);
        if *is_directory {
            fs::create_dir_all(path)?;
            return Ok(None);
        }
        if let Some(folder) = path.parent() {
            fs::create_dir_all(folder)?;
        }
        Ok(Some(PromisedFileWriter {
            file: File::create_new(path)?,
            bytes_left: &self.bytes_left,
            is_empty: true,
        }))
    }

    /// Whether all offered files are where they should be.
    pub fn is_written(&self) -> bool {
        let mut files = self.files.iter().flatten();
        files.all(|(path, _)| self.folder.join(path).exists())
    }

    /// The events after the source has written what it wants to. An archive manager writes files
    /// other than the one it offered, so the folder decides which files there are.
    pub fn deliver(mut self, position: Point<Pixels>) -> Vec<FileDropEvent> {
        let promised = self.paths();
        let mut paths = match written_paths(&self.folder) {
            Ok(paths) => paths,
            Err(error) => {
                log::error!("could not read the folder of dropped files: {error}");
                Vec::new()
            }
        };
        if paths.is_empty() {
            return vec![FileDropEvent::Exited];
        }
        let promised_paths = promised.paths().iter().enumerate();
        let places: HashMap<_, _> = promised_paths.map(|(at, path)| (path, at)).collect();
        let place = |path: &PathBuf| places.get(path).copied().unwrap_or(usize::MAX);
        paths.sort_by_cached_key(|path| (place(path), path.clone()));
        self.is_delivered = true;
        let paths = ExternalPaths(paths.into());
        let submit = FileDropEvent::PromiseSubmit {
            position,
            paths: paths.clone(),
        };
        if paths == promised {
            return vec![submit];
        }
        // Elements may have kept the paths that were dragged over them.
        vec![FileDropEvent::Exited, submit]
    }
}

impl Drop for PromisedFiles {
    fn drop(&mut self) {
        if self.is_delivered {
            return;
        }
        if let Err(error) = fs::remove_dir_all(&self.folder)
            && error.kind() != io::ErrorKind::NotFound
        {
            log::warn!("could not remove {:?}: {error}", self.folder);
        }
    }
}

fn written_paths(folder: &Path) -> io::Result<Vec<PathBuf>> {
    fs::read_dir(folder)?
        .map(|entry| Ok(entry?.path()))
        .collect()
}

/// Windows never empties its folder for temporary files, so each drop removes what is left of old
/// ones.
fn remove_old_folders(parent: &Path, now: SystemTime) {
    let Ok(entries) = fs::read_dir(parent) else {
        return;
    };
    for entry in entries.flatten() {
        let is_ours = entry
            .file_name()
            .to_string_lossy()
            .strip_prefix(FOLDER_PREFIX)
            .is_some_and(|id| Uuid::try_parse(id).is_ok());
        if !is_ours {
            continue;
        }
        let modified = entry.metadata().and_then(|metadata| metadata.modified());
        let age = modified.ok().and_then(|at| now.duration_since(at).ok());
        if age.is_some_and(|age| age > KEPT_FOR)
            && let Err(error) = fs::remove_dir_all(entry.path())
        {
            log::debug!("could not remove {:?}: {error}", entry.path());
        }
    }
}

/// The name of another file with the same name, `a (2).txt`.
fn numbered(path: &Path, number: usize) -> PathBuf {
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    let extension = path.extension().map(|it| it.to_string_lossy());
    let dot = if extension.is_some() { "." } else { "" };
    let extension = extension.unwrap_or_default();
    path.with_file_name(format!("{stem} ({number}){dot}{extension}"))
}

/// The path that the source gave a file, which can't lead out of the folder.
fn relative_path(name: &str, is_windows: bool) -> Option<PathBuf> {
    let is_separator = |it: char| it == '/' || is_windows && it == '\\';
    let names = name.split(is_separator);
    let path = names
        .filter_map(|name| file_name(name, is_windows))
        .collect::<PathBuf>();
    (!path.as_os_str().is_empty()).then_some(path)
}

/// The name without what a file system refuses or understands as something else than a name.
fn file_name(name: &str, is_windows: bool) -> Option<String> {
    const LONGEST: usize = 255;

    let is_reserved = |it: char| it.is_control() || is_windows && r#"<>:"|?*"#.contains(it);
    let mut name = name.replace(is_reserved, "_");
    if is_windows {
        name.truncate(name.trim_end_matches(['.', ' ']).len());
        let stem = name.split('.').next().unwrap_or_default().trim_end();
        let stem = stem.to_ascii_uppercase();
        let port = ["COM", "LPT"]
            .iter()
            .find_map(|port| stem.strip_prefix(port));
        let is_port = port.is_some_and(|number| {
            let mut number = number.chars();
            number.next().is_some_and(|it| "123456789¹²³".contains(it)) && number.next().is_none()
        });
        if is_port || ["CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"].contains(&stem.as_str()) {
            name.insert(0, '_');
        }
    }
    if name.is_empty() || name == "." || name == ".." {
        return None;
    }
    if name.len() > LONGEST {
        let extension = Path::new(&name).extension().and_then(|it| it.to_str());
        let extension = extension.map(|it| format!(".{it}")).unwrap_or_default();
        let extension = if extension.len() < 32 {
            extension
        } else {
            String::new()
        };
        name.truncate(name.floor_char_boundary(LONGEST - extension.len()));
        name.push_str(&extension);
    }
    Some(name)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A folder for the folders of a test.
    struct Parent(PathBuf);

    impl Parent {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!("gpui-promised-{}", Uuid::new_v4()));
            fs::create_dir(&path).unwrap();
            Self(path)
        }

        fn promise(&self, names: &[&str]) -> PromisedFiles {
            let files = names.iter().map(|name| PromisedFile {
                name: name.trim_end_matches('/').to_owned(),
                is_directory: name.ends_with('/'),
            });
            PromisedFiles::new_in(&self.0, files).unwrap()
        }

        fn is_empty(&self) -> bool {
            fs::read_dir(&self.0).unwrap().next().is_none()
        }
    }

    impl Drop for Parent {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }

    fn names(paths: &ExternalPaths) -> Vec<&str> {
        let names = paths.paths().iter();
        names
            .map(|path| path.file_name().unwrap().to_str().unwrap())
            .collect()
    }

    fn write(files: &PromisedFiles, index: usize, bytes: &[u8]) {
        let file = files.create_file(index).unwrap();
        file.unwrap().write_all(bytes).unwrap();
    }

    #[test]
    fn a_name_can_not_lead_out_of_the_folder() {
        for (name, unix, windows) in [
            ("a cat.png", Some("a cat.png"), Some("a cat.png")),
            ("../../etc/passwd", Some("etc/passwd"), Some("etc/passwd")),
            ("/etc/./passwd", Some("etc/passwd"), Some("etc/passwd")),
            (r"..\a.txt", Some(r"..\a.txt"), Some("a.txt")),
            (r"C:\a.txt", Some(r"C:\a.txt"), Some("C_/a.txt")),
            ("a.txt:hidden", Some("a.txt:hidden"), Some("a.txt_hidden")),
            ("a\nb", Some("a_b"), Some("a_b")),
            ("nul.txt", Some("nul.txt"), Some("_nul.txt")),
            ("COM1", Some("COM1"), Some("_COM1")),
            ("CON .tar.gz", Some("CON .tar.gz"), Some("_CON .tar.gz")),
            ("aux/lpt9.txt", Some("aux/lpt9.txt"), Some("_aux/_lpt9.txt")),
            ("conout$", Some("conout$"), Some("_conout$")),
            (r"\\server\a", Some(r"\\server\a"), Some("server/a")),
            (
                "COM10 console",
                Some("COM10 console"),
                Some("COM10 console"),
            ),
            ("a. .", Some("a. ."), Some("a")),
            ("..", None, None),
            ("", None, None),
        ] {
            let path = |is_windows| relative_path(name, is_windows);
            assert_eq!(path(false), unix.map(PathBuf::from), "{name}");
            assert_eq!(path(true), windows.map(PathBuf::from), "{name}");
        }
        let long = format!("{}.pdf", "ё".repeat(200));
        let short = file_name(&long, false).unwrap();
        assert!(short.len() <= 255 && short.ends_with("ё.pdf"));
    }

    #[test]
    fn files_and_folders_are_delivered_as_they_were_offered() {
        let parent = Parent::new();
        let files = parent.promise(&["b.txt", "..", "photos/", "photos/a.png", "B.txt", "a.txt"]);
        let expected = ["b.txt", "photos", "B (2).txt", "a.txt"];
        let promised = files.paths();
        assert_eq!(names(&promised), expected);
        assert!(parent.is_empty());

        files.create_folder().unwrap();
        for index in [0, 3, 4, 5] {
            write(&files, index, format!("{index}").as_bytes());
        }
        for index in [1, 2, 6] {
            assert!(files.create_file(index).unwrap().is_none());
        }
        let position = Point::default();
        let [FileDropEvent::PromiseSubmit { paths, .. }] = &files.deliver(position)[..] else {
            panic!("the files were not delivered");
        };
        assert_eq!(*paths, promised);
        assert_eq!(fs::read(&paths.paths()[2]).unwrap(), b"4");
        let photo = paths.paths()[1].join("a.png");
        assert_eq!(fs::read(photo).unwrap(), b"3");
    }

    #[test]
    fn many_files_with_one_name_get_names_of_their_own() {
        let parent = Parent::new();
        let files = parent.promise(&vec!["a.txt"; PromisedFiles::MAX_FILES + 9]);
        let paths = files.paths();
        assert_eq!(paths.paths().len(), PromisedFiles::MAX_FILES);
        assert_eq!(names(&paths)[..3], ["a.txt", "a (2).txt", "a (3).txt"]);
        let files = parent.promise(&["a.txt", "a (2).txt", "A.txt"]);
        assert_eq!(names(&files.paths()), ["a.txt", "a (2).txt", "A (3).txt"]);
    }

    #[test]
    fn the_source_can_write_other_files_than_it_offered() {
        let parent = Parent::new();
        let files = parent.promise(&["xds.txt"]);
        files.create_folder().unwrap();
        for name in ["b", "a"] {
            fs::write(files.folder().join(name), name).unwrap();
        }
        let events = files.deliver(Point::default());
        let [
            FileDropEvent::Exited,
            FileDropEvent::PromiseSubmit { paths, .. },
        ] = &events[..]
        else {
            panic!("unexpected events: {events:?}");
        };
        assert_eq!(names(paths), ["a", "b"]);
    }

    #[test]
    fn nothing_stays_on_disk_without_a_delivery() {
        let parent = Parent::new();
        let files = parent.promise(&["a.txt"]);
        files.create_folder().unwrap();
        write(&files, 0, b"the source stops here");
        drop(files);
        assert!(parent.is_empty());

        let files = parent.promise(&["a.txt"]);
        files.create_folder().unwrap();
        let events = files.deliver(Point::default());
        assert!(matches!(events[..], [FileDropEvent::Exited]));
        assert!(parent.is_empty());
    }

    #[test]
    fn a_source_that_never_ends_does_not_fill_the_disk() {
        let parent = Parent::new();
        let files = parent.promise(&["a.txt", "b.txt"]);
        files.limit_bytes(100_000);
        files.limit_bytes(200_000);
        files.create_folder().unwrap();
        write(&files, 0, &[7; 60_000]);
        // The limit is for the whole drop.
        let mut file = files.create_file(1).unwrap().unwrap();
        let error = io::copy(&mut io::repeat(7), &mut file).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::FileTooLarge);
        drop(file);
        let written = fs::metadata(files.folder().join("b.txt")).unwrap();
        assert!(written.len() <= 40_000);
        drop(files);
        assert!(parent.is_empty());
    }

    #[test]
    fn old_folders_are_removed() {
        let parent = Parent::new();
        let files = parent.promise(&["a.txt"]);
        files.create_folder().unwrap();
        write(&files, 0, b"a");
        files.deliver(Point::default());
        let other = parent.0.join(format!("{FOLDER_PREFIX}of-another-program"));
        fs::create_dir(&other).unwrap();
        let count = || fs::read_dir(&parent.0).unwrap().count();

        remove_old_folders(&parent.0, SystemTime::now());
        assert_eq!(count(), 2);
        remove_old_folders(&parent.0, SystemTime::now() + 2 * KEPT_FOR);
        assert_eq!(count(), 1);
        assert!(other.exists());
    }

    #[cfg(unix)]
    #[test]
    fn other_users_can_not_read_the_files() {
        use std::os::unix::fs::PermissionsExt as _;

        let parent = Parent::new();
        let files = parent.promise(&["a.txt"]);
        files.create_folder().unwrap();
        let mode = fs::metadata(files.folder()).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o700);
    }
}
