use super::*;
use crate::{BgraImage, ImageFrame, size};
use std::time::Duration;

fn picture(image: BgraImage, width: i32, height: i32) -> DragPicture {
    let frame = ImageFrame {
        image,
        delay: Duration::ZERO,
    };
    DragPicture {
        image: Arc::new(RenderImage::from_frames([frame])),
        bounds: Bounds::new(point(-1, -2), size(width, height)).map(DevicePixels),
    }
}

#[test]
fn a_drag_picture_is_stretched_and_premultiplied() {
    let pixels = vec![200, 100, 50, 128, 10, 20, 30, 255];
    let straight = BgraImage::from_bgra(1, 2, pixels.clone()).unwrap();
    let premultiplied = BgraImage::keep_premultiplied(1, 2, pixels).unwrap();
    let (top, plain, bottom) = ([100, 50, 25, 128], [200, 100, 50, 128], [10, 20, 30, 255]);
    let same_size = picture(straight.clone(), 1, 2).to_premultiplied_bgra();
    assert_eq!(same_size.unwrap().as_chunks().0, [top, bottom]);
    let same_size = picture(premultiplied, 1, 2).to_premultiplied_bgra();
    assert_eq!(same_size.unwrap().as_chunks().0, [plain, bottom]);
    let larger = picture(straight, 2, 3).to_premultiplied_bgra().unwrap();
    assert_eq!(larger.as_chunks().0, [top, top, top, top, bottom, bottom]);
}

#[test]
fn a_smaller_drag_picture_shows_the_average_of_its_pixels() {
    let row = [[0, 0, 0, 255], [255, 255, 255, 255], [90, 90, 90, 0]];
    let image = BgraImage::from_bgra(3, 2, [row, row].concat().concat()).unwrap();
    let smaller = picture(image.clone(), 1, 1).to_premultiplied_bgra();
    assert_eq!(smaller.unwrap(), [85, 85, 85, 170]);
    let narrower = picture(image, 2, 1).to_premultiplied_bgra().unwrap();
    assert_eq!(
        narrower.as_chunks().0,
        [[0, 0, 0, 255], [128, 128, 128, 128]]
    );
}

#[test]
fn a_drag_picture_without_a_usable_size_shows_nothing() {
    let image = BgraImage::from_bgra(1, 1, vec![255; 4]).unwrap();
    for (width, height) in [(0, 1), (1, 0), (-1, 1), (4097, 1), (1, i32::MAX)] {
        let picture = picture(image.clone(), width, height);
        assert!(!picture.can_be_shown());
        assert_eq!(picture.to_premultiplied_bgra(), None);
    }
    let mut empty = picture(image, 1, 1);
    empty.image = Arc::new(RenderImage::from_frames([]));
    assert!(!empty.can_be_shown());
    assert_eq!(empty.to_premultiplied_bgra(), None);
}

#[test]
fn only_the_picture_of_files_goes_to_the_platform() {
    let image = BgraImage::from_bgra(1, 1, vec![255; 4]).unwrap();
    let picture = picture(image, 1, 1);
    let files = FileDragPaths::new([(PathBuf::from("/tmp/photo.jpg"), false)]);
    assert_eq!(ExternalDragPayload::Files(files.clone()).picture(), None);
    let entries = files.entries().to_vec();
    let files = files.with_picture(picture.clone());
    assert_eq!(files.entries(), entries);
    assert_eq!(ExternalDragPayload::Files(files).picture(), Some(&picture));
    let text = ExternalDragPayload::Text(TextDrag::new("text"));
    assert_eq!(text.picture(), None);
}
