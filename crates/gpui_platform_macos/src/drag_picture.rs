//! The picture of a drag that leaves a window, as AppKit shows it at the pointer.
use gpui::DragPicture;
use objc2::{AnyThread, rc::Retained};
use objc2_app_kit::NSImage;
use objc2_core_graphics::{
    CGBitmapContextCreate, CGBitmapContextCreateImage, CGColorSpace, CGImageAlphaInfo,
    CGImageByteOrderInfo, kCGColorSpaceSRGB,
};
use objc2_foundation::{NSPoint, NSRect, NSSize};

/// The image of `picture` and its frame around the pointer, in points with the origin at the
/// bottom. `scale` is the number of device pixels per point.
pub(crate) fn drag_image(
    picture: &DragPicture,
    pointer: NSPoint,
    scale: f32,
) -> Option<(Retained<NSImage>, NSRect)> {
    let mut pixels = picture.to_premultiplied_bgra()?;
    let DragPicture { image: _, bounds } = picture;
    let (columns, rows) = (bounds.size.width.0 as usize, bounds.size.height.0 as usize);
    // SAFETY: `pixels` holds `rows` rows of `columns` 4-byte pixels and outlives the context. The
    // image keeps a copy of them.
    let image = unsafe {
        let space = CGColorSpace::with_name(Some(kCGColorSpaceSRGB))?;
        let context = CGBitmapContextCreate(
            pixels.as_mut_ptr().cast(),
            columns,
            rows,
            8,
            columns * 4,
            Some(&space),
            CGImageAlphaInfo::PremultipliedFirst.0 | CGImageByteOrderInfo::Order32Little.0,
        )?;
        CGBitmapContextCreateImage(Some(&context))?
    };
    let points = |pixels: i32| f64::from(pixels) / f64::from(scale);
    let size = NSSize::new(points(bounds.size.width.0), points(bounds.size.height.0));
    let origin = NSPoint::new(
        pointer.x + points(bounds.origin.x.0),
        pointer.y - points(bounds.origin.y.0) - size.height,
    );
    let image = NSImage::initWithCGImage_size(NSImage::alloc(), &image, size);
    Some((image, NSRect::new(origin, size)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{Bounds, DevicePixels, ImageFrame, RenderImage, point, size};
    use objc2_app_kit::NSGraphicsContext;

    #[test]
    fn the_picture_of_a_drag_keeps_its_place_at_the_pointer() {
        let pixels = vec![200, 100, 50, 128, 10, 20, 30, 255];
        let frame = ImageFrame::from_bgra(1, 2, pixels, Default::default()).unwrap();
        let picture = DragPicture {
            image: RenderImage::from_frames([frame]).into(),
            bounds: Bounds::new(point(-4, -6), size(6, 8)).map(DevicePixels),
        };
        let (image, frame) = drag_image(&picture, NSPoint::new(100., 50.), 2.).unwrap();
        assert_eq!(
            frame,
            NSRect::new(NSPoint::new(98., 49.), NSSize::new(3., 4.))
        );
        assert_eq!(image.size(), frame.size);

        let mut shown = [0u8; 6 * 8 * 4];
        // SAFETY: `shown` holds 8 rows of 6 pixels of 4 bytes and outlives the context.
        unsafe {
            let space = CGColorSpace::with_name(Some(kCGColorSpaceSRGB)).unwrap();
            let context = CGBitmapContextCreate(
                shown.as_mut_ptr().cast(),
                6,
                8,
                8,
                24,
                Some(&space),
                CGImageAlphaInfo::PremultipliedFirst.0 | CGImageByteOrderInfo::Order32Little.0,
            )
            .unwrap();
            NSGraphicsContext::saveGraphicsState_class();
            NSGraphicsContext::setCurrentContext(Some(
                &NSGraphicsContext::graphicsContextWithCGContext_flipped(&context, false),
            ));
            image.drawInRect(NSRect::new(NSPoint::new(0., 0.), NSSize::new(6., 8.)));
            NSGraphicsContext::restoreGraphicsState_class();
        }
        assert_eq!(shown[..4], [100, 50, 25, 128]);
        assert_eq!(shown[188..], [10, 20, 30, 255]);
    }
}
