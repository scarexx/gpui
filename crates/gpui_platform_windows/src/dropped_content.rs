//! Images, text and files without a path that another application drags over a window.
use anyhow::{Context as _, Result};
use gpui::{
    BackgroundExecutor, ClipboardImagePreferences, ClipboardItem, ExternalContent,
    ExternalContentKinds, FileDropEvent, ImageFormat, Pixels, Point, PromisedFile, PromisedFiles,
    Task,
};
use gpui_util::ResultExt as _;
use std::io::{self, Write};
use windows::{
    Win32::{
        Foundation::{E_FAIL, S_OK},
        Storage::FileSystem::FILE_ATTRIBUTE_DIRECTORY,
        System::{
            Com::{
                COINIT_MULTITHREADED, CoTaskMemFree, DATADIR_GET, DVASPECT_CONTENT, FORMATETC,
                IDataObject, STGMEDIUM, STREAM_SEEK_SET, TYMED_HGLOBAL, TYMED_ISTREAM,
            },
            Ole::{CF_UNICODETEXT, DROPEFFECT_COPY, DROPEFFECT_NONE, ReleaseStgMedium},
        },
        UI::Shell::{FD_ATTRIBUTES, FD_FILESIZE, IDataObjectAsyncCapability},
    },
    core::{AgileReference, Interface as _},
};

use crate::{
    clipboard::{
        FILE_CONTENTS_FORMAT, FILE_DESCRIPTORS_FORMAT, LockedGlobal, image_entry, image_format,
        order_images, utf16_text,
    },
    util::ComApartment,
};

const MAX_FORMATS: usize = 256;

/// The most bytes of all files that are copied while the window waits.
const MAX_BYTES_DURING_DROP: u64 = 1 << 30;

/// What a drag offers besides files on disk.
pub(crate) enum Dropped {
    Content(DroppedContent),
    Files(OfferedFiles),
}

impl Dropped {
    /// Chooses among the offered formats without asking for a file, an image or a text. A window
    /// that accepts images gets a single one as an image. All else that the source offers as files
    /// are files, even if text comes with them.
    pub(crate) fn choose(data: &IDataObject, accepted: ExternalContentKinds) -> Option<Self> {
        let formats = offered_formats(data);
        let files = offered_files(data, &formats);
        let content = DroppedContent::choose(&formats, &files, accepted);
        if content.image.is_none() || files.len() > 1 {
            let sizes = files.iter().map(|file| file.size).collect();
            let files = files.into_iter().map(|file| file.file);
            if let Some(files) = PromisedFiles::new(files) {
                return Some(Self::Files(OfferedFiles { files, sizes }));
            }
        }
        (!content.kinds().is_empty()).then_some(Self::Content(content))
    }

    pub(crate) fn enter_event(&self, position: Point<Pixels>) -> FileDropEvent {
        match self {
            Self::Content(content) => FileDropEvent::ContentEntered {
                position,
                kinds: content.kinds(),
            },
            Self::Files(files) => FileDropEvent::PromiseEntered {
                position,
                paths: files.files.paths(),
            },
        }
    }
}

/// Files that the source has not on disk, such as attachments of a mail or files in a ZIP folder.
#[derive(Debug)]
pub(crate) struct OfferedFiles {
    files: PromisedFiles,
    sizes: Vec<Option<u64>>,
}

/// The events after a drop of files.
pub(crate) enum Received {
    Now(Vec<FileDropEvent>),
    /// The source waits until it hears of the end of the operation.
    Later(Task<Vec<FileDropEvent>>, AsyncOperation),
}

/// Lets a source go on while its files are copied.
pub(crate) struct AsyncOperation(IDataObjectAsyncCapability);

impl AsyncOperation {
    fn start(data: &IDataObject) -> Option<(AgileReference<IDataObject>, Self)> {
        let source: IDataObjectAsyncCapability = data.cast().ok()?;
        // SAFETY: OLE lends a live data object.
        if !unsafe { source.GetAsyncMode() }.ok()?.as_bool() {
            return None;
        }
        let data = AgileReference::new(data).log_err()?;
        // SAFETY: As above, and `finish` ends the operation.
        unsafe { source.StartOperation(None) }.log_err()?;
        Some((data, Self(source)))
    }

    pub(crate) fn finish(self, is_delivered: bool) {
        let (result, effect) = if is_delivered {
            (S_OK, DROPEFFECT_COPY)
        } else {
            (E_FAIL, DROPEFFECT_NONE)
        };
        // SAFETY: `start` started the operation on this thread.
        unsafe { self.0.EndOperation(result, None, effect.0) }.log_err();
    }
}

impl OfferedFiles {
    /// Copies the files. Most sources lend `data` only during the drop, so the window waits. Those
    /// that can wait themselves, such as Explorer and browsers, are read on another thread.
    pub(crate) fn receive(
        self,
        data: &IDataObject,
        position: Point<Pixels>,
        executor: &BackgroundExecutor,
    ) -> Received {
        let Some((data, operation)) = AsyncOperation::start(data) else {
            return Received::Now(self.copy_during_drop(data, position));
        };
        let copied = executor.spawn(async move {
            let data = ComApartment::new(COINIT_MULTITHREADED)
                .and_then(|apartment| Ok((apartment, data.resolve()?)));
            match data.log_err() {
                // The apartment is dropped last, after the data object is released.
                Some((_apartment, data)) => self.copy(&data, position),
                None => vec![FileDropEvent::Exited],
            }
        });
        Received::Later(copied, operation)
    }

    fn copy_during_drop(self, data: &IDataObject, position: Point<Pixels>) -> Vec<FileDropEvent> {
        let sizes = self.sizes.iter().flatten();
        let size = sizes.fold(0_u64, |sum, size| sum.saturating_add(*size));
        if size > MAX_BYTES_DURING_DROP {
            log::error!("the dropped files have {size} bytes, too many to wait for");
            return vec![FileDropEvent::Exited];
        }
        self.files.limit_bytes(MAX_BYTES_DURING_DROP);
        self.copy(data, position)
    }

    fn copy(self, data: &IDataObject, position: Point<Pixels>) -> Vec<FileDropEvent> {
        match self.write(data).log_err() {
            Some(()) => self.files.deliver(position),
            None => vec![FileDropEvent::Exited],
        }
    }

    fn write(&self, data: &IDataObject) -> Result<()> {
        self.files.create_folder()?;
        for (index, size) in self.sizes.iter().enumerate() {
            if let Some(mut file) = self.files.create_file(index)? {
                let contents = format_etc(*FILE_CONTENTS_FORMAT as u16, index as i32);
                copy(data, &contents, *size, &mut file)
                    .with_context(|| format!("could not copy the dropped file {index}"))?;
            }
        }
        Ok(())
    }
}

/// Whether the window gets files, which the source is told.
pub(crate) fn has_delivered(events: &[FileDropEvent]) -> bool {
    matches!(events, [.., FileDropEvent::PromiseSubmit { .. }])
}

/// What to read after a drop: at most one image and then one text.
#[derive(Clone, Default)]
pub(crate) struct DroppedContent {
    image: Option<(FORMATETC, ImageFormat)>,
    text: Option<FORMATETC>,
}

impl DroppedContent {
    fn choose(formats: &[u16], files: &[OfferedFile], accepted: ExternalContentKinds) -> Self {
        let image = || {
            let best = best_image(formats).map(|(id, format)| (format_etc(id, -1), format));
            // Chromium offers the image of a web page as a file, which a bitmap can't replace.
            if best
                .as_ref()
                .is_some_and(|(_, format)| *format != ImageFormat::BMP)
            {
                return best;
            }
            image_file(files).or(best)
        };
        let text = CF_UNICODETEXT.0;
        Self {
            image: accepted.image.then(image).flatten(),
            text: (accepted.text && formats.contains(&text)).then(|| format_etc(text, -1)),
        }
    }

    fn kinds(&self) -> ExternalContentKinds {
        ExternalContentKinds {
            image: self.image.is_some(),
            text: self.text.is_some(),
        }
    }

    /// Asks the source for the content. OLE only lends `data` during a call, so this waits.
    pub(crate) fn read(self, data: &IDataObject) -> Option<ClipboardItem> {
        let image = self.image.and_then(|(from, format)| {
            let bytes = read(data, &from)?;
            image_entry(u32::from(from.cfFormat), format, &bytes)
        });
        let text = self
            .text
            .and_then(|from| ExternalContent::text_entry(&utf16_text(&read(data, &from)?)));
        let entries: Vec<_> = image.into_iter().chain(text).collect();
        (!entries.is_empty()).then_some(ClipboardItem { entries })
    }
}

fn format_etc(id: u16, index: i32) -> FORMATETC {
    FORMATETC {
        cfFormat: id,
        ptd: std::ptr::null_mut(),
        dwAspect: DVASPECT_CONTENT.0,
        lindex: index,
        tymed: (TYMED_HGLOBAL.0 | TYMED_ISTREAM.0) as u32,
    }
}

fn offered_formats(data: &IDataObject) -> Vec<u16> {
    let mut formats = Vec::new();
    // SAFETY: OLE lends a live data object. `Next` fills one format at a time, whose device
    // description, if any, belongs to the caller.
    unsafe {
        let Ok(offered) = data.EnumFormatEtc(DATADIR_GET.0 as u32) else {
            return formats;
        };
        let mut format = [FORMATETC::default()];
        while formats.len() < MAX_FORMATS && offered.Next(&mut format, None) == S_OK {
            CoTaskMemFree(Some(format[0].ptd as *const _));
            formats.push(format[0].cfFormat);
        }
    }
    formats
}

/// The image that a paste would take too.
fn best_image(formats: &[u16]) -> Option<(u16, ImageFormat)> {
    let images = formats.iter().map(|id| u32::from(*id));
    let mut images: Vec<_> = images
        .filter_map(|id| Some((id, image_format(id)?)))
        .collect();
    order_images(&mut images, Some(&ClipboardImagePreferences::default()));
    let (id, format) = images.into_iter().next()?;
    Some((u16::try_from(id).ok()?, format))
}

/// The first image among the files.
fn image_file(files: &[OfferedFile]) -> Option<(FORMATETC, ImageFormat)> {
    files.iter().enumerate().find_map(|(index, offered)| {
        let (_, extension) = offered.file.name.rsplit_once('.')?;
        let format = ImageFormat::from_extension(extension)?;
        let contents = *FILE_CONTENTS_FORMAT as u16;
        Some((format_etc(contents, index as i32), format))
    })
}

struct OfferedFile {
    file: PromisedFile,
    size: Option<u64>,
}

fn offered_files(data: &IDataObject, formats: &[u16]) -> Vec<OfferedFile> {
    let [descriptors, contents] =
        [*FILE_DESCRIPTORS_FORMAT, *FILE_CONTENTS_FORMAT].map(|id| id as u16);
    if !formats.contains(&descriptors) || !formats.contains(&contents) {
        return Vec::new();
    }
    let descriptors = read(data, &format_etc(descriptors, -1));
    descriptors.map_or_else(Vec::new, |bytes| read_descriptors(&bytes))
}

/// Reads a `FILEGROUPDESCRIPTORW`: the number of files, then a `FILEDESCRIPTORW` for each.
fn read_descriptors(bytes: &[u8]) -> Vec<OfferedFile> {
    const DESCRIPTOR_SIZE: usize = 592;
    const FLAGS_OFFSET: usize = 0;
    const ATTRIBUTES_OFFSET: usize = 36;
    const SIZE_OFFSETS: [usize; 2] = [64, 68];
    const NAME_OFFSET: usize = 72;

    let Some((count, files)) = bytes.split_first_chunk() else {
        return Vec::new();
    };
    let count = u32::from_le_bytes(*count) as usize;
    let files = files.chunks_exact(DESCRIPTOR_SIZE).take(count);
    files
        .take(PromisedFiles::MAX_FILES)
        .map(|file| {
            let field = |at: usize| {
                let bytes = file[at..].first_chunk();
                bytes.map_or(0, |bytes| u32::from_le_bytes(*bytes))
            };
            let has = |flag: i32| field(FLAGS_OFFSET) & flag as u32 != 0;
            let attributes = field(ATTRIBUTES_OFFSET);
            let [high, low] = SIZE_OFFSETS.map(|at| u64::from(field(at)));
            OfferedFile {
                file: PromisedFile {
                    name: utf16_text(&file[NAME_OFFSET..]),
                    is_directory: has(FD_ATTRIBUTES.0)
                        && attributes & FILE_ATTRIBUTE_DIRECTORY.0 != 0,
                },
                size: has(FD_FILESIZE.0).then_some(high << 32 | low),
            }
        })
        .collect()
}

/// Bytes that are kept in memory, up to a limit.
struct Kept(Vec<u8>);

impl Write for Kept {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() > ExternalContent::MAX_BYTES - self.0.len() {
            return Err(io::ErrorKind::FileTooLarge.into());
        }
        self.0.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn read(data: &IDataObject, format: &FORMATETC) -> Option<Vec<u8>> {
    let mut bytes = Kept(Vec::new());
    copy(data, format, None, &mut bytes).ok()?;
    (!bytes.0.is_empty()).then_some(bytes.0)
}

fn copy(
    data: &IDataObject,
    format: &FORMATETC,
    size: Option<u64>,
    target: &mut impl Write,
) -> Result<()> {
    // SAFETY: The data object is live, and the caller of `GetData` owns the medium. Its `tymed` says
    // which field of the union is set, and nothing uses it after its release.
    unsafe {
        let mut medium = data.GetData(format)?;
        let result = copy_medium(&medium, size, target);
        ReleaseStgMedium(&mut medium);
        result
    }
}

/// # Safety
/// `medium` has to be what `IDataObject::GetData` returned.
unsafe fn copy_medium(
    medium: &STGMEDIUM,
    size: Option<u64>,
    target: &mut impl Write,
) -> Result<()> {
    if medium.tymed == TYMED_HGLOBAL.0 as u32 {
        // SAFETY: The type of the medium says that this field is set.
        let locked = LockedGlobal::lock(unsafe { medium.u.hGlobal }).context("no memory")?;
        let bytes = locked.as_bytes();
        // Windows can allocate more than the source has asked for.
        let size = size.map_or(bytes.len(), |size| size.min(bytes.len() as u64) as usize);
        return Ok(target.write_all(&bytes[..size])?);
    }
    anyhow::ensure!(medium.tymed == TYMED_ISTREAM.0 as u32, "unknown medium");
    // SAFETY: The type of the medium says that this field is set.
    let stream = unsafe { medium.u.pstm.as_ref() }.context("no stream")?;
    // Sources often leave the stream at its end, where they finished writing. One that can't seek
    // is read from where it is.
    // SAFETY: The stream is live, and its new position isn't asked for.
    let _ = unsafe { stream.Seek(0, STREAM_SEEK_SET, None) };
    let mut chunk = vec![0; 64 * 1024];
    loop {
        let mut read = 0;
        // SAFETY: `chunk` is writable for as many bytes as the stream may write.
        let result = unsafe {
            stream.Read(
                chunk.as_mut_ptr().cast(),
                chunk.len() as u32,
                Some(&mut read),
            )
        };
        result.ok()?;
        if read == 0 {
            return Ok(());
        }
        target.write_all(chunk.get(..read as usize).context("too many bytes")?)?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clipboard::image_format_id;
    use windows::Win32::{
        System::{
            Com::{STGMEDIUM_0, STREAM_SEEK_END},
            Ole::{CF_DIB, CF_DIBV5},
        },
        UI::Shell::SHCreateMemStream,
    };

    #[test]
    fn a_stream_is_read_from_its_start() {
        // SAFETY: The memory stream is live for all calls, and the medium is released once.
        let bytes = unsafe {
            let stream = SHCreateMemStream(Some(b"image")).unwrap();
            stream.Seek(0, STREAM_SEEK_END, None).unwrap();
            let mut medium = STGMEDIUM {
                tymed: TYMED_ISTREAM.0 as u32,
                u: STGMEDIUM_0 {
                    pstm: std::mem::ManuallyDrop::new(Some(stream)),
                },
                pUnkForRelease: std::mem::ManuallyDrop::new(None),
            };
            let mut bytes = Vec::new();
            copy_medium(&medium, None, &mut bytes).unwrap();
            ReleaseStgMedium(&mut medium);
            bytes
        };
        assert_eq!(bytes, b"image");
    }

    #[test]
    fn the_image_is_chosen_as_for_a_paste() {
        let png = image_format_id(&ImageFormat::PNG).unwrap() as u16;
        let bitmaps = [CF_UNICODETEXT.0, CF_DIB.0, CF_DIBV5.0];
        assert_eq!(best_image(&bitmaps), Some((CF_DIBV5.0, ImageFormat::BMP)));
        assert_eq!(
            best_image(&[CF_DIBV5.0, png]),
            Some((png, ImageFormat::PNG))
        );
        assert_eq!(best_image(&[CF_UNICODETEXT.0]), None);
    }

    #[test]
    fn files_are_read_within_the_descriptors() {
        let mut bytes = 3_u32.to_le_bytes().to_vec();
        for (name, flags, attributes) in [("notes.txt", 0x40, 0x10), ("a cat.PNG", 4, 0x10)] {
            let mut file = vec![0; 592];
            let mut write = |at: usize, bytes: &[u8]| {
                file[at..at + bytes.len()].copy_from_slice(bytes);
            };
            write(0, &u32::to_le_bytes(flags));
            write(36, &u32::to_le_bytes(attributes));
            write(64, &1_u32.to_le_bytes());
            write(68, &2_u32.to_le_bytes());
            let name: Vec<u8> = name.encode_utf16().flat_map(u16::to_le_bytes).collect();
            write(72, &name);
            bytes.extend(file);
        }
        let files = |bytes: &[u8]| {
            let files = read_descriptors(bytes).into_iter();
            files
                .map(|it| (it.file.name, it.file.is_directory, it.size))
                .collect::<Vec<_>>()
        };
        let notes = ("notes.txt".to_owned(), false, Some((1 << 32) + 2));
        let folder = ("a cat.PNG".to_owned(), true, None);
        let expected = [notes, folder];
        assert_eq!(files(&bytes), expected);
        assert_eq!(files(&bytes[..600]), expected[..1]);
        assert!(files(&bytes[..3]).is_empty());
        bytes[0] = 1;
        assert_eq!(files(&bytes), expected[..1]);
    }
}
