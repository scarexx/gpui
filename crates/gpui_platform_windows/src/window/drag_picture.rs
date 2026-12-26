//! Shows the picture of a drag at the pointer, over the desktop and every window whose drop target
//! supports pictures.
use anyhow::{Context as _, Result};
use gpui::DragPicture;
use windows::Win32::{
    Foundation::{COLORREF, POINT, SIZE},
    Graphics::Gdi::{BITMAPINFO, BITMAPINFOHEADER, CreateDIBSection, DIB_RGB_COLORS, DeleteObject},
    System::Com::{CLSCTX_INPROC_SERVER, CoCreateInstance, IDataObject},
    UI::Shell::{CLSID_DragDropHelper, IDragSourceHelper, SHDRAGIMAGE},
};

pub(super) fn attach(data: &IDataObject, picture: &DragPicture) -> Result<()> {
    // SAFETY: The window thread has initialized OLE.
    let helper: IDragSourceHelper =
        unsafe { CoCreateInstance(&CLSID_DragDropHelper, None, CLSCTX_INPROC_SERVER)? };
    let image = drag_image(picture)?;
    // SAFETY: The bitmap is live and filled. The helper owns it from here if the call succeeds.
    if let Err(error) = unsafe { helper.InitializeFromBitmap(&image, data) } {
        // SAFETY: The bitmap is still ours after a failed call, and no DC has selected it.
        unsafe {
            let _ = DeleteObject(image.hbmpDragImage.into());
        }
        return Err(error.into());
    }
    Ok(())
}

fn drag_image(picture: &DragPicture) -> Result<SHDRAGIMAGE> {
    let pixels = picture
        .to_premultiplied_bgra()
        .context("the picture of a drag has no pixels")?;
    let DragPicture { image: _, bounds } = picture;
    let (cx, cy) = (bounds.size.width.0, bounds.size.height.0);
    let info = BITMAPINFO {
        bmiHeader: BITMAPINFOHEADER {
            biSize: size_of::<BITMAPINFOHEADER>() as u32,
            biWidth: cx,
            // A negative height means that the rows go from top to bottom.
            biHeight: -cy,
            biPlanes: 1,
            biBitCount: 32,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut bits = std::ptr::null_mut();
    // SAFETY: `info` describes the bitmap, and `bits` receives its memory.
    let bitmap = unsafe { CreateDIBSection(None, &info, DIB_RGB_COLORS, &mut bits, None, 0)? };
    // SAFETY: The bitmap has `cy` rows of `cx` pixels of 4 bytes, without padding, which is the
    // length of `pixels`. Nothing else uses its memory yet.
    unsafe { std::ptr::copy_nonoverlapping(pixels.as_ptr(), bits.cast(), pixels.len()) };
    Ok(SHDRAGIMAGE {
        sizeDragImage: SIZE { cx, cy },
        ptOffset: POINT {
            x: bounds.origin.x.0.saturating_neg(),
            y: bounds.origin.y.0.saturating_neg(),
        },
        hbmpDragImage: bitmap,
        crColorKey: COLORREF(u32::MAX),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{Bounds, DevicePixels, ImageFrame, RenderImage, point, size};
    use windows::Win32::Graphics::Gdi::{
        CreateCompatibleDC, DIBSECTION, DeleteDC, GetObjectW, GetPixel, SelectObject,
    };

    #[test]
    fn the_picture_of_a_drag_keeps_its_place_at_the_pointer() -> Result<()> {
        let frame = ImageFrame::from_bgra(
            1,
            2,
            vec![200, 100, 50, 128, 10, 20, 30, 255],
            Default::default(),
        )?;
        let image = drag_image(&DragPicture {
            image: RenderImage::from_frames([frame]).into(),
            bounds: Bounds::new(point(-3, -6), size(6, 8)).map(DevicePixels),
        })?;
        assert_eq!((image.ptOffset.x, image.ptOffset.y), (3, 6));
        assert_eq!((image.sizeDragImage.cx, image.sizeDragImage.cy), (6, 8));

        let bitmap = image.hbmpDragImage;
        let mut section = DIBSECTION::default();
        let length = size_of::<DIBSECTION>() as i32;
        // SAFETY: The bitmap is live, and the output has room for a `DIBSECTION`. The selection is
        // put back before the DC and the bitmap go.
        let top = unsafe {
            let output = std::ptr::from_mut(&mut section).cast();
            assert_eq!(GetObjectW(bitmap.into(), length, Some(output)), length);
            let dc = CreateCompatibleDC(None);
            let selected = SelectObject(dc, bitmap.into());
            let top = GetPixel(dc, 0, 0);
            SelectObject(dc, selected);
            DeleteDC(dc).ok()?;
            top
        };
        assert_eq!(top, COLORREF(0x643219));
        // SAFETY: The bitmap of 6 by 8 pixels of 4 bytes is live.
        let pixels = unsafe { std::slice::from_raw_parts(section.dsBm.bmBits.cast::<u8>(), 192) };
        assert_eq!(pixels[..4], [100, 50, 25, 128]);
        assert_eq!(pixels[188..], [10, 20, 30, 255]);
        // SAFETY: The shell never got the bitmap, and no DC has it selected.
        unsafe { DeleteObject(bitmap.into()).ok()? };
        Ok(())
    }
}
