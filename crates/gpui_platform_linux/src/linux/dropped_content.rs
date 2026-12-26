//! Images, text and files without a path that another application drags over a window.
#[cfg(feature = "x11")]
use gpui::BackgroundExecutor;
use gpui::{
    ClipboardEntry, ClipboardItem, ExternalContent, ExternalContentKinds, FileDropEvent, Image,
    ImageFormat, Pixels, Point, PromisedFile, PromisedFiles,
};
#[cfg(feature = "x11")]
use std::{
    path::{Path, PathBuf},
    time::Duration,
};

use super::platform::is_utf8_plain_text;

const OCTET_STREAM: &str = "application/octet-stream";
/// The X11 name of a file that a source offers without having it on disk. The name of the file is
/// in a property of the source window.
#[cfg(feature = "x11")]
pub(super) const DIRECT_SAVE: &str = "XdndDirectSave0";

/// How to understand the bytes of an offered type.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) enum ContentFormat {
    Image(ImageFormat),
    Text,
    Latin1Text,
}

impl ContentFormat {
    /// What a source sent, unless it is empty.
    pub(super) fn entry(self, bytes: Vec<u8>) -> Option<ClipboardEntry> {
        if bytes.is_empty() {
            return None;
        }
        let text = match self {
            Self::Image(format) => return Some(Image::from_bytes(format, bytes).into()),
            Self::Text => match String::from_utf8(bytes) {
                Ok(text) => text,
                Err(error) => String::from_utf8_lossy(error.as_bytes()).into_owned(),
            },
            Self::Latin1Text => bytes.into_iter().map(char::from).collect(),
        };
        ExternalContent::text_entry(&text)
    }
}

/// Who writes a file that is offered without a path.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum FileSource {
    /// The source, into the folder that it gets from the window.
    #[cfg(feature = "x11")]
    DirectSave,
    /// GPUI, with the bytes that the source sends.
    Contents,
}

/// What to read after a drop, each part with the type to ask for.
#[derive(Debug)]
pub(super) enum DragContent<T> {
    /// It is empty if there is nothing to read.
    Entries(Vec<(T, ContentFormat)>),
    /// One file, or whatever its source writes instead, and the ways to get it.
    File(PromisedFiles, Vec<(T, FileSource)>),
}

impl<T> Default for DragContent<T> {
    fn default() -> Self {
        Self::Entries(Vec::new())
    }
}

impl<T> DragContent<T> {
    /// Chooses among the offered types. A window that accepts images gets one as an image. Anything
    /// else that the source offers as a file is one, even if text comes with it.
    pub(super) fn choose(
        types: &[impl AsRef<str>],
        file_name: Option<&str>,
        accepted: ExternalContentKinds,
        to_type: impl Fn(usize) -> T,
    ) -> Self {
        let entries = choose_content(types, file_name, accepted);
        if !content_kinds(&entries).image
            && let Some((files, sources)) = promised_file(types, file_name)
        {
            let sources = sources.into_iter();
            return Self::File(files, sources.map(|(at, it)| (to_type(at), it)).collect());
        }
        let entries = entries.into_iter();
        Self::Entries(entries.map(|(at, format)| (to_type(at), format)).collect())
    }

    pub(super) fn is_empty(&self) -> bool {
        match self {
            Self::Entries(entries) => entries.is_empty(),
            Self::File(..) => false,
        }
    }

    /// The type that the window accepts first.
    #[cfg(feature = "wayland")]
    pub(super) fn first_type(&self) -> Option<&T> {
        match self {
            Self::Entries(entries) => entries.first().map(|(name, _)| name),
            Self::File(_, sources) => sources.first().map(|(name, _)| name),
        }
    }

    pub(super) fn enter_event(&self, position: Point<Pixels>) -> FileDropEvent {
        match self {
            Self::Entries(entries) => FileDropEvent::ContentEntered {
                position,
                kinds: content_kinds(entries),
            },
            Self::File(files, _) => FileDropEvent::PromiseEntered {
                position,
                paths: files.paths(),
            },
        }
    }
}

/// The events after all entries have been read.
pub(super) fn deliver_entries(
    entries: Vec<ClipboardEntry>,
    position: Point<Pixels>,
) -> Vec<FileDropEvent> {
    vec![if entries.is_empty() {
        FileDropEvent::Exited
    } else {
        let item = ClipboardItem { entries };
        FileDropEvent::ContentSubmit { position, item }
    }]
}

/// How often to look for files that a source writes later than it says.
#[cfg(feature = "x11")]
const SAVE_POLL_INTERVAL: Duration = Duration::from_millis(200);
/// How often in a row nothing has to change until the source is done.
#[cfg(feature = "x11")]
const SAVE_QUIET_POLLS: usize = 10;
/// How long the source can take, for example to ask for the password of an archive.
#[cfg(feature = "x11")]
const SAVE_POLLS: usize = 5 * 60 * 10;

/// Waits for a source that has only begun to write, as Engrampa does. It unpacks after the drag is
/// over and never tells when it is done, so this waits until the folder stops changing. Returns
/// whether it did.
#[cfg(feature = "x11")]
pub(super) async fn wait_for_saved_files(
    files: &PromisedFiles,
    executor: &BackgroundExecutor,
) -> bool {
    let mut seen = Vec::new();
    let mut quiet_polls = 0;
    for _ in 0..SAVE_POLLS {
        executor.timer(SAVE_POLL_INTERVAL).await;
        let folder = files.folder().to_owned();
        let found = executor.spawn(async move {
            let mut found = Vec::new();
            list_files(&folder, &mut found);
            found.sort();
            found
        });
        let found = found.await;
        quiet_polls = if found == seen { quiet_polls + 1 } else { 0 };
        if quiet_polls >= SAVE_QUIET_POLLS && !found.is_empty() {
            return true;
        }
        seen = found;
    }
    false
}

/// The files in the folder and in those inside of it, with their sizes.
#[cfg(feature = "x11")]
fn list_files(folder: &Path, found: &mut Vec<(PathBuf, u64)>) {
    let entries = std::fs::read_dir(folder).into_iter().flatten().flatten();
    for entry in entries {
        let Ok(metadata) = entry.metadata() else {
            continue;
        };
        if metadata.is_dir() {
            list_files(&entry.path(), found);
        }
        found.push((entry.path(), metadata.len()));
    }
}

/// Whether the source has delivered anything, which it is told.
pub(super) fn has_delivered(events: &[FileDropEvent]) -> bool {
    !matches!(events, [] | [.., FileDropEvent::Exited])
}

/// The kinds of the chosen types.
fn content_kinds<T>(content: &[(T, ContentFormat)]) -> ExternalContentKinds {
    let is_image = |(_, format): &(T, ContentFormat)| matches!(format, ContentFormat::Image(_));
    ExternalContentKinds {
        image: content.iter().any(is_image),
        text: !content.iter().all(is_image),
    }
}

/// The name of a file whose bytes are offered as `type_name`. The type has it as a quoted parameter,
/// unless the source gives it elsewhere as `file_name`.
fn offered_file_name(type_name: &str, file_name: Option<&str>) -> Option<String> {
    let parameter = type_name.strip_prefix(OCTET_STREAM)?;
    let Some(name) = parameter.strip_prefix(";name=") else {
        let file_name = file_name.filter(|_| parameter.is_empty());
        return file_name.map(str::to_owned);
    };
    let Some(quoted) = name
        .strip_prefix('"')
        .and_then(|name| name.strip_suffix('"'))
    else {
        return Some(name.to_owned());
    };
    let mut name = String::new();
    let mut characters = quoted.chars();
    while let Some(character) = characters.next() {
        let is_escape = character == '\\';
        name.extend(if is_escape {
            characters.next()
        } else {
            Some(character)
        });
    }
    Some(name)
}

/// A file that the source has not on disk, or not where the window can read it.
fn promised_file(
    types: &[impl AsRef<str>],
    file_name: Option<&str>,
) -> Option<(PromisedFiles, Vec<(usize, FileSource)>)> {
    let mut sources = Vec::new();
    #[cfg(feature = "x11")]
    if file_name.is_some() {
        let saved = types.iter().position(|name| name.as_ref() == DIRECT_SAVE);
        sources.extend(saved.map(|at| (at, FileSource::DirectSave)));
    }
    let contents = types.iter().enumerate().find_map(|(at, name)| {
        let name = offered_file_name(name.as_ref(), file_name)?;
        sources.push((at, FileSource::Contents));
        Some(name)
    });
    let name = contents.or_else(|| file_name.map(str::to_owned))?;
    if sources.is_empty() {
        return None;
    }
    let files = PromisedFiles::new([PromisedFile {
        name,
        is_directory: false,
    }]);
    Some((files?, sources))
}

/// Chooses what to read after a drop, at most one image and then one text, with the same preferences
/// as for a paste. Returns the indices of the types. `file_name` belongs to a file that is offered as
/// `application/octet-stream`, if the type has no name of its own.
fn choose_content(
    types: &[impl AsRef<str>],
    file_name: Option<&str>,
    accepted: ExternalContentKinds,
) -> Vec<(usize, ContentFormat)> {
    let image = || {
        let of_mime_type = types
            .iter()
            .enumerate()
            .filter_map(|(index, name)| Some((index, ImageFormat::from_mime_type(name.as_ref())?)));
        let of_mime_type = ExternalContent::preferred_image(of_mime_type);
        // Chromium offers the image of a web page as a file.
        of_mime_type.or_else(|| {
            types.iter().enumerate().find_map(|(index, name)| {
                let file_name = offered_file_name(name.as_ref(), file_name)?;
                let (_, extension) = file_name.rsplit_once('.')?;
                Some((index, ImageFormat::from_extension(extension)?))
            })
        })
    };
    let text = || {
        let find = |is_wanted: &dyn Fn(&str) -> bool| {
            types
                .iter()
                .position(|name| is_wanted(name.as_ref().trim()))
        };
        let utf8 = find(&|name| name == "text/plain;charset=utf-8" || name == "UTF8_STRING")
            .or_else(|| find(&is_utf8_plain_text))
            .or_else(|| find(&|name| name.eq_ignore_ascii_case("text/plain")));
        let latin1 = || find(&|name| name == "STRING").map(|at| (at, ContentFormat::Latin1Text));
        utf8.map(|at| (at, ContentFormat::Text)).or_else(latin1)
    };
    let image = accepted.image.then(image).flatten();
    let image = image.map(|(index, format)| (index, ContentFormat::Image(format)));
    let text = accepted.text.then(text).flatten();
    image.into_iter().chain(text).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: ExternalContentKinds = ExternalContentKinds {
        image: true,
        text: true,
    };

    fn image(format: ImageFormat) -> ContentFormat {
        ContentFormat::Image(format)
    }

    #[test]
    fn an_image_comes_before_its_text_and_other_types_are_left_alone() {
        let firefox = [
            "text/x-moz-url",
            "text/html",
            "text/plain",
            "image/jpeg",
            "image/png",
            "text/plain;charset=utf-8",
        ];
        let expected = [(4, image(ImageFormat::PNG)), (5, ContentFormat::Text)];
        assert_eq!(choose_content(&firefox, None, ALL), expected);
        for (kinds, expected) in [
            ((true, false), &expected[..1]),
            ((false, true), &expected[1..]),
            ((false, false), &[]),
        ] {
            let (image, text) = kinds;
            let accepted = ExternalContentKinds { image, text };
            let chosen = choose_content(&firefox, None, accepted);
            assert_eq!(chosen, expected);
            assert_eq!(content_kinds(&chosen), accepted);
        }
        let other = ["text/uri-list", "text/html", "application/octet-stream"];
        assert_eq!(choose_content(&other, None, ALL), []);
    }

    #[test]
    fn an_offered_file_is_an_image_if_its_name_says_so() {
        let wayland = [r#"application/octet-stream;name="a cat.JPG""#, "text/html"];
        let expected = [(0, image(ImageFormat::JPEG))];
        assert_eq!(choose_content(&wayland, None, ALL), expected);
        let x11 = ["XdndDirectSave0", OCTET_STREAM];
        let expected = [(1, image(ImageFormat::WEBP))];
        assert_eq!(choose_content(&x11, Some("cat.webp"), ALL), expected);
        for name in ["setup.exe", "png", ""] {
            assert_eq!(choose_content(&x11, Some(name), ALL), [], "{name}");
        }
    }

    #[test]
    fn an_offered_file_that_is_no_image_for_the_window_is_a_file() {
        let choose = |types: &[&str], name: Option<&str>, accepted| {
            let content = DragContent::choose(types, name, accepted, |at| at);
            let event = content.enter_event(Point::default());
            match (content, event) {
                (DragContent::File(_, sources), FileDropEvent::PromiseEntered { paths, .. }) => {
                    let [path] = paths.paths() else {
                        panic!("one file is offered");
                    };
                    let name = path.file_name().unwrap().to_str().unwrap().to_owned();
                    Some((name, sources.into_iter().map(|(at, _)| at).collect()))
                }
                (DragContent::Entries(_), FileDropEvent::ContentEntered { .. }) => None,
                (content, event) => panic!("{content:?} enters as {event:?}"),
            }
        };
        let none = ExternalContentKinds::default();
        let file = |name: &str, sources: &[usize]| Some((name.to_owned(), sources.to_vec()));

        let chrome = [
            "text/html",
            r#"application/octet-stream;name="a \"cat\".png""#,
            "text/plain",
        ];
        let name = r#"a "cat".png"#;
        assert_eq!(choose(&chrome, None, none), file(name, &[1]));
        assert_eq!(choose(&chrome, None, ALL), None);
        let document = [r#"application/octet-stream;name="a.pdf""#, "text/plain"];
        assert_eq!(choose(&document, None, ALL), file("a.pdf", &[0]));

        let thunderbird = [OCTET_STREAM, "XdndDirectSave0", "text/plain"];
        let expected = file("a.pdf", &[1, 0]);
        assert_eq!(choose(&thunderbird, Some("a.pdf"), ALL), expected);
        let archive = ["XdndDirectSave0"];
        assert_eq!(choose(&archive, Some("a.pdf"), none), file("a.pdf", &[0]));
        assert_eq!(choose(&archive, Some(".."), none), None);
        assert_eq!(choose(&archive, None, none), None);
        for other in ["text/plain", OCTET_STREAM, "application/octet-stream2"] {
            assert_eq!(choose(&[other], None, none), None, "{other}");
        }
    }

    #[test]
    fn text_is_decoded_as_its_type_says() {
        let text = |types: &[&str], bytes: &[u8]| {
            let [(_, format)] = choose_content(types, None, ALL).try_into().unwrap();
            format.entry(bytes.to_vec())
        };
        let entry = |text: &str| Some(ClipboardEntry::from(text.to_owned()));
        assert_eq!(text(&["STRING"], b"\xe9"), entry("é"));
        assert_eq!(text(&["STRING", "UTF8_STRING"], "é".as_bytes()), entry("é"));
        assert_eq!(text(&["text/plain"], b"a\r\nb\0"), entry("a\nb"));
        assert_eq!(text(&["text/plain"], b"a\xff"), entry("a\u{fffd}"));
        assert_eq!(text(&["text/plain"], b""), None);
        assert_eq!(text(&["text/plain"], b"\0"), None);
    }
}
