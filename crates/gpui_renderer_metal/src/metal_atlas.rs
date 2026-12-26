mod shared_texture;

use anyhow::{Context as _, Result, ensure};
use gpui::{
    AtlasBackend, AtlasPage, AtlasTextureId, AtlasTextureKind, AtlasTextureStorage, AtlasTile,
    DEDICATED_TEXTURE_THRESHOLD, DEFAULT_ATLAS_SIZE, DevicePixels, HALF_WIDTH_ATLAS_SIZE,
    INITIAL_NON_IMAGE_ATLAS_SIZE, ITEM_SPLIT_THRESHOLD, Point, SharedAtlas, Size, SpareAtlasPool,
    TileId, atlas_texture_byte_size, bgra_pixels_are_opaque, is_dedicated_atlas_size,
    is_large_atlas_image, is_valid_atlas_tile_size, validate_atlas_tile_upload,
};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{
    MTLBuffer, MTLDevice, MTLOrigin, MTLPixelFormat, MTLRegion, MTLResource, MTLResourceOptions,
    MTLSize, MTLStorageMode, MTLTexture, MTLTextureDescriptor, MTLTextureUsage,
};
use parking_lot::Mutex;
use shared_texture::shared_texture;
use std::{
    cell::Cell,
    ptr::{self, NonNull},
    sync::Arc,
};

/// The largest 2D texture Metal supports on Macs and on Apple3 and later GPUs. Metal aborts
/// the process on a larger texture descriptor instead of failing.
pub(crate) const MAX_TEXTURE_SIZE: Size<DevicePixels> = Size {
    width: DevicePixels(16384),
    height: DevicePixels(16384),
};

const SMALL_IMAGE_SIDE: i32 = 64;

#[must_use]
pub(crate) struct MetalAtlasFrameGuard {
    in_flight_frames: Arc<Mutex<Vec<u64>>>,
    frame: u64,
}

impl Drop for MetalAtlasFrameGuard {
    fn drop(&mut self) {
        self.in_flight_frames.lock().retain(|&id| id != self.frame);
    }
}

pub struct MetalAtlas {
    state: SharedAtlas<MetalAtlasTextures>,
}

impl MetalAtlas {
    pub(crate) fn new(
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        supports_shared_storage: bool,
    ) -> Self {
        MetalAtlas {
            state: SharedAtlas::new(MetalAtlasTextures {
                device,
                supports_shared_storage,
                storage: AtlasTextureStorage::default(),
                next_frame_id: 0,
                in_flight_frames: Arc::default(),
                oldest_at_last_reclaim: None,
                pending_deallocations: Vec::new(),
                spare_textures: SpareAtlasPool::default(),
                changed: false,
            }),
        }
    }

    /// Whether any tile was uploaded or any texture slot was dropped since [`Self::clear_changes`].
    pub fn changed_since_frame(&self) -> bool {
        self.state.borrow().backend.changed
    }

    /// Marks all atlas mutations up to now as reflected in the presented frame.
    pub(crate) fn clear_changes(&self) {
        self.state.borrow_mut().backend.changed = false;
    }

    /// Metal drops the guard on completion or cancellation, possibly on another thread.
    /// Only the renderer thread accesses the atlas and recycles the frame's tiles.
    pub(crate) fn begin_frame(&self) -> MetalAtlasFrameGuard {
        let backend = &mut self.state.borrow_mut().backend;
        backend.next_frame_id = backend.next_frame_id.saturating_add(1);
        let frame = backend.next_frame_id;
        let oldest = {
            let mut frames = backend.in_flight_frames.lock();
            frames.push(frame);
            frames[0]
        };
        let guard = MetalAtlasFrameGuard {
            in_flight_frames: backend.in_flight_frames.clone(),
            frame,
        };
        backend.reclaim_tiles(Some(oldest));
        backend
            .spare_textures
            .trim_with(|spare| spare.is_read(Some(oldest)));
        guard
    }

    /// Returns the GPU texture backing `id`, or `None` once every tile in it
    /// has been removed. A scene can still reference such a texture when a
    /// cached view replays a paint from before the image was dropped, so
    /// callers must skip those sprites rather than assume the texture exists.
    pub(crate) fn metal_texture(
        &self,
        id: AtlasTextureId,
    ) -> Option<Retained<ProtocolObject<dyn MTLTexture>>> {
        Some(
            self.state
                .borrow()
                .backend
                .texture(id)?
                .metal_texture
                .clone(),
        )
    }

    /// Returns a texture for a scene that keeps it, so that no later image takes it over.
    pub(crate) fn metal_texture_to_keep(
        &self,
        id: AtlasTextureId,
    ) -> Option<Retained<ProtocolObject<dyn MTLTexture>>> {
        let state = self.state.borrow();
        let texture = state.backend.texture(id)?;
        texture.is_kept_by_scene.set(true);
        Some(texture.metal_texture.clone())
    }
}

struct PendingTileDeallocation {
    required_frame: u64,
    texture_id: AtlasTextureId,
    texture_generation: u64,
    tile_id: TileId,
}

/// The texture of a large image that was released. A video releases its last picture and adds one of
/// the same size for every frame, and new memory for it costs more time than the copy.
struct SpareTexture {
    metal_texture: Retained<ProtocolObject<dyn MTLTexture>>,
    linear_backing: Option<LinearBacking>,
    /// The last frame that may read the texture on the GPU.
    required_frame: Option<u64>,
}

impl SpareTexture {
    fn is_read(&self, oldest_frame: Option<u64>) -> bool {
        oldest_frame
            .zip(self.required_frame)
            .is_some_and(|(oldest, required)| oldest <= required)
    }
}

struct MetalAtlasTextures {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    supports_shared_storage: bool,
    storage: AtlasTextureStorage<MetalAtlasTexture>,
    next_frame_id: u64,
    in_flight_frames: Arc<Mutex<Vec<u64>>>,
    oldest_at_last_reclaim: Option<u64>,
    pending_deallocations: Vec<PendingTileDeallocation>,
    spare_textures: SpareAtlasPool<SpareTexture>,
    changed: bool,
}

gpui::delegate_platform_atlas!(MetalAtlas, state);

impl AtlasBackend for MetalAtlasTextures {
    fn max_texture_dimension(&self) -> DevicePixels {
        MAX_TEXTURE_SIZE.width
    }

    fn can_share_image(&self, pixels: &[u8]) -> bool {
        /// Smaller images aren't worth a memory mapping of their own.
        const MIN_SHARED_BYTES: usize = 1024 * 1024;
        pixels.len() >= MIN_SHARED_BYTES
    }

    fn share_image(
        &mut self,
        size: Size<DevicePixels>,
        pixels: &Arc<Vec<u8>>,
        is_premultiplied: bool,
    ) -> Result<Option<AtlasTile>> {
        let kind = AtlasTextureKind::Polychrome;
        // Other GPUs have memory of their own, or keep a second copy of managed textures.
        if !self.supports_shared_storage
            || !is_dedicated_atlas_size(size)
            || !is_valid_atlas_tile_size(size, MAX_TEXTURE_SIZE)
        {
            return Ok(None);
        }
        let upload = AtlasUpload::new(kind, size, pixels)?;
        if !is_premultiplied && !bgra_pixels_are_opaque(&pixels[..upload.byte_count()]) {
            return Ok(None);
        }
        let texture = self.push_texture(size, kind, true, true, Some(pixels))?;
        let tile = texture
            .page
            .allocate(size)
            .context("allocating atlas tile")?;
        if !texture.shares_pixels {
            texture.upload(tile.bounds.origin, &upload)?;
        }
        self.changed = true;
        Ok(Some(tile))
    }

    fn insert(
        &mut self,
        kind: AtlasTextureKind,
        is_image: bool,
        size: Size<DevicePixels>,
        bytes: &[u8],
    ) -> Result<AtlasTile> {
        let upload = AtlasUpload::new(kind, size, bytes)?;
        if !self.pending_deallocations.is_empty() {
            let oldest = self.in_flight_frames.lock().first().copied();
            self.reclaim_tiles(oldest);
        }
        let tile = self.allocate(size, kind, is_image)?;
        let texture = self
            .texture(tile.texture_id)
            .context("looking up allocated atlas texture")?;
        texture.upload(tile.bounds.origin, &upload)?;
        self.changed = true;
        Ok(tile)
    }

    fn remove(&mut self, tile: AtlasTile) {
        let id = tile.texture_id;
        assert!(!matches!(id.kind, AtlasTextureKind::Subpixel));

        let Some(texture) = self.storage.get_mut(id) else {
            return;
        };
        if texture.page.id != id {
            return;
        }
        texture.page.decrement_ref_count();
        if texture.page.is_unreferenced() {
            // The last key still owns one allocation. Only other allocations can be pending.
            if texture.page.allocated_tiles() > 1 {
                let generation = texture.page.generation;
                self.pending_deallocations.retain(|entry| {
                    entry.texture_id != id || entry.texture_generation != generation
                });
            }
            if let Some(texture) = self.storage.remove_slot(id) {
                self.spare(texture);
                self.changed = true;
            }
            return;
        }

        let required_frame = self.in_flight_frames.lock().last().copied();
        if let Some(required_frame) = required_frame {
            self.pending_deallocations.push(PendingTileDeallocation {
                required_frame,
                texture_id: id,
                texture_generation: texture.page.generation,
                tile_id: tile.tile_id,
            });
        } else {
            texture.page.deallocate_tile(tile.tile_id);
        }
    }

    fn texture_bytes(&self, texture_id: AtlasTextureId) -> usize {
        self.texture(texture_id)
            .map_or(0, |texture| texture.byte_size)
    }

    fn release_spare_textures(&mut self) {
        self.spare_textures.clear();
    }
}

impl MetalAtlasTextures {
    /// Keeps the texture of a released image for the next one of its size.
    fn spare(&mut self, texture: MetalAtlasTexture) {
        if self.supports_shared_storage
            && texture.page.is_large_image()
            && !texture.is_kept_by_scene.get()
            && !texture.shares_pixels
        {
            self.spare_textures.push(
                texture.page.size(),
                texture.byte_size,
                SpareTexture {
                    required_frame: self.in_flight_frames.lock().last().copied(),
                    metal_texture: texture.metal_texture,
                    linear_backing: texture.linear_backing,
                },
            );
        }
    }

    fn reclaim_tiles(&mut self, oldest: Option<u64>) {
        if self.oldest_at_last_reclaim == oldest {
            return;
        }
        self.oldest_at_last_reclaim = oldest;
        for entry in self.pending_deallocations.extract_if(.., |entry| {
            oldest.is_none_or(|frame| entry.required_frame < frame)
        }) {
            if let Some(texture) = self.storage.get_mut(entry.texture_id)
                && texture.page.generation == entry.texture_generation
            {
                texture.page.deallocate_tile(entry.tile_id);
            }
        }
    }

    fn allocate(
        &mut self,
        size: Size<DevicePixels>,
        texture_kind: AtlasTextureKind,
        is_image: bool,
    ) -> Result<AtlasTile> {
        ensure!(
            is_valid_atlas_tile_size(size, MAX_TEXTURE_SIZE),
            "atlas tile dimensions {size:?} exceed maximum texture size {MAX_TEXTURE_SIZE:?}"
        );
        assert!(!matches!(texture_kind, AtlasTextureKind::Subpixel));
        let dedicated = is_dedicated_atlas_size(size);
        if !dedicated {
            let textures = &mut self.storage[texture_kind];

            if let Some(tile) = textures
                .iter_mut()
                .rev()
                .filter(|texture| texture.page.can_pack(is_image))
                .find_map(|texture| texture.page.allocate(size))
            {
                return Ok(tile);
            }

            // An odd column count would normally start a full page, even for a single emoji.
            if texture_kind == AtlasTextureKind::Polychrome
                && !is_image
                && DEFAULT_ATLAS_SIZE.width.0 / size.width.0 % 2 == 1
                && textures.iter().all(|texture| !texture.page.can_pack(false))
            {
                // Request an exact size, then allow other glyphs to share the page.
                let texture = self.push_texture(
                    INITIAL_NON_IMAGE_ATLAS_SIZE,
                    texture_kind,
                    true,
                    false,
                    None,
                )?;
                texture.page.dedicated = false;
                return texture.page.allocate(size).context("allocating atlas tile");
            }
        }

        let texture = self.push_texture(size, texture_kind, dedicated, is_image, None)?;
        texture.page.allocate(size).context("allocating atlas tile")
    }

    fn push_texture(
        &mut self,
        min_size: Size<DevicePixels>,
        kind: AtlasTextureKind,
        dedicated: bool,
        is_image: bool,
        shared_pixels: Option<&Arc<Vec<u8>>>,
    ) -> Result<&mut MetalAtlasTexture> {
        let texture_list = &self.storage[kind];
        let size = if dedicated {
            min_size.min(&MAX_TEXTURE_SIZE)
        } else if is_image
            && min_size.width.0 <= SMALL_IMAGE_SIDE
            && min_size.height.0 <= SMALL_IMAGE_SIDE
        {
            let mut pages = texture_list
                .iter()
                .filter(|texture| texture.page.can_pack(true));
            let full = DEFAULT_ATLAS_SIZE.height.0;
            let first = DEDICATED_TEXTURE_THRESHOLD + SMALL_IMAGE_SIDE;
            let height = match pages.next().map(|page| page.page.size().height.0) {
                None => first,
                Some(used) if (used == first || used == full - first) && pages.next().is_none() => {
                    full - used
                }
                _ => full,
            };
            Size {
                height: DevicePixels(height),
                ..DEFAULT_ATLAS_SIZE
            }
        } else if is_image {
            texture_list
                .iter()
                .find_map(|texture| texture.page.page_for_grid(min_size))
                .unwrap_or(DEFAULT_ATLAS_SIZE)
        } else if min_size.width.0 > ITEM_SPLIT_THRESHOLD
            && DEFAULT_ATLAS_SIZE.width.0 / min_size.width.0 % 2 == 0
            && texture_list
                .iter()
                .filter(|texture| texture.page.can_pack(false))
                .nth(1)
                .is_none()
        {
            // Two half-width pages keep the same number of columns for tiles of this width.
            HALF_WIDTH_ATLAS_SIZE
        } else {
            DEFAULT_ATLAS_SIZE
        };
        let texture_descriptor = MTLTextureDescriptor::new();
        // SAFETY: Both dimensions are positive and within MAX_TEXTURE_SIZE.
        unsafe {
            texture_descriptor.setWidth(size.width.0 as usize);
            texture_descriptor.setHeight(size.height.0 as usize);
        }
        let pixel_format = match kind {
            AtlasTextureKind::Monochrome => MTLPixelFormat::A8Unorm,
            AtlasTextureKind::Polychrome => MTLPixelFormat::BGRA8Unorm,
            AtlasTextureKind::Subpixel => unreachable!(),
        };
        let bytes_per_pixel = kind.bytes_per_pixel();
        let pixel_bytes = atlas_texture_byte_size(kind, size);
        texture_descriptor.setPixelFormat(pixel_format);
        texture_descriptor.setUsage(MTLTextureUsage::ShaderRead);
        // Shared memory mode can be used only on Apple GPU families
        // https://developer.apple.com/documentation/metal/mtlresourceoptions/storagemodeshared
        texture_descriptor.setStorageMode(if self.supports_shared_storage {
            MTLStorageMode::Shared
        } else {
            MTLStorageMode::Managed
        });
        let shared_texture = shared_pixels
            .and_then(|pixels| shared_texture(&self.device, &texture_descriptor, pixels));
        let shares_pixels = shared_texture.is_some();
        let (metal_texture, linear_backing) = if let Some(texture) = shared_texture {
            (texture, None)
        } else {
            let linear = if is_image && self.supports_shared_storage {
                let spare = if is_large_atlas_image(kind, is_image, min_size) {
                    self.spare_textures.record_large_image(size);
                    let oldest = self.in_flight_frames.lock().first().copied();
                    self.spare_textures
                        .take_where(size, |spare| !spare.is_read(oldest))
                        .map(|spare| (spare.metal_texture, spare.linear_backing))
                } else {
                    None
                };
                spare.or_else(|| {
                    linear_texture(
                        &self.device,
                        &texture_descriptor,
                        size.width.0 as usize * bytes_per_pixel,
                    )
                    .map(|(texture, backing)| (texture, Some(backing)))
                })
            } else {
                None
            };
            match linear {
                Some(pair) => pair,
                None => (
                    self.device
                        .newTextureWithDescriptor(&texture_descriptor)
                        .context("allocating atlas texture")?,
                    None,
                ),
            }
        };
        let byte_size = metal_texture.allocatedSize().max(pixel_bytes);

        let page = self
            .storage
            .new_page(kind, size, dedicated, is_image, false);
        let atlas_texture = MetalAtlasTexture {
            page,
            byte_size,
            metal_texture,
            linear_backing,
            is_kept_by_scene: Cell::new(false),
            shares_pixels,
        };

        Ok(self.storage[kind].insert_at_next_index(atlas_texture))
    }

    fn texture(&self, id: AtlasTextureId) -> Option<&MetalAtlasTexture> {
        self.storage.get(id)
    }
}

/// Shared CPU/GPU buffer backing a linear texture created by [`linear_texture`].
///
/// The texture binds offset `0` of `_buffer` with stride `row_bytes`, so CPU uploads can copy
/// rows directly into `contents` instead of going through `MTLTexture::replaceRegion`.
struct LinearBacking {
    _buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    contents: NonNull<u8>,
    row_bytes: usize,
    byte_size: usize,
}

/// A texture whose rows lie one after another in shared memory. An upload into it is a plain copy, while Metal
/// reorders and compresses the pixels of other textures on the CPU.
fn linear_texture(
    device: &ProtocolObject<dyn MTLDevice>,
    descriptor: &MTLTextureDescriptor,
    row_bytes: usize,
) -> Option<(Retained<ProtocolObject<dyn MTLTexture>>, LinearBacking)> {
    let alignment = device.minimumLinearTextureAlignmentForPixelFormat(descriptor.pixelFormat());
    let row_bytes = row_bytes.checked_next_multiple_of(alignment)?;
    let byte_size = row_bytes.checked_mul(descriptor.height())?;
    if byte_size == 0 || byte_size > device.maxBufferLength() {
        return None;
    }
    let buffer =
        device.newBufferWithLength_options(byte_size, MTLResourceOptions::StorageModeShared)?;
    let texture = buffer.newTextureWithDescriptor_offset_bytesPerRow(descriptor, 0, row_bytes)?;
    let contents = buffer.contents().cast::<u8>();
    Some((
        texture,
        LinearBacking {
            _buffer: buffer,
            contents,
            row_bytes,
            byte_size,
        },
    ))
}

struct MetalAtlasTexture {
    page: AtlasPage,
    byte_size: usize,
    metal_texture: Retained<ProtocolObject<dyn MTLTexture>>,
    linear_backing: Option<LinearBacking>,
    is_kept_by_scene: Cell<bool>,
    /// Whether this draws from the pixels of an image, so that nothing else may be written to it.
    shares_pixels: bool,
}

impl MetalAtlasTexture {
    fn upload(&self, origin: Point<DevicePixels>, upload: &AtlasUpload<'_>) -> Result<()> {
        ensure!(
            self.page.id.kind == upload.kind,
            "atlas upload kind does not match texture"
        );
        ensure!(
            !self.shares_pixels,
            "cannot upload into a texture that shares image pixels"
        );
        let size = self.page.size();
        let width = upload.size.width.0 as usize;
        let height = upload.size.height.0 as usize;
        ensure!(
            origin.x.0 >= 0
                && origin.y.0 >= 0
                && (origin.x.0 as usize)
                    .checked_add(width)
                    .is_some_and(|end| end <= size.width.0 as usize)
                && (origin.y.0 as usize)
                    .checked_add(height)
                    .is_some_and(|end| end <= size.height.0 as usize),
            "atlas upload is outside texture bounds"
        );
        if let Some(backing) = &self.linear_backing {
            let dst_x_bytes = origin.x.0 as usize * upload.bytes_per_pixel;
            let dst_y = origin.y.0 as usize;
            let row_bytes = upload.bytes_per_row;
            let start = dst_y * backing.row_bytes + dst_x_bytes;
            let last_row_end = start + (height - 1) * backing.row_bytes + row_bytes;
            ensure!(
                last_row_end <= backing.byte_size,
                "atlas upload exceeds linear backing buffer"
            );
            // SAFETY: Validated bounds cover every copied row in both `upload.bytes` and the
            // exclusively owned shared `MTLBuffer` backing this linear texture (`offset == 0`,
            // `bytesPerRow == backing.row_bytes`). GPU ordering is a separate caller requirement.
            unsafe {
                let dst_base = backing.contents.as_ptr().add(start);
                if dst_x_bytes == 0 && row_bytes == backing.row_bytes {
                    ptr::copy_nonoverlapping(upload.bytes.as_ptr(), dst_base, row_bytes * height);
                } else {
                    let mut src = upload.bytes.as_ptr();
                    let mut dst = dst_base;
                    for _ in 0..height {
                        ptr::copy_nonoverlapping(src, dst, row_bytes);
                        src = src.add(row_bytes);
                        dst = dst.add(backing.row_bytes);
                    }
                }
            }
            return Ok(());
        }
        let region = MTLRegion {
            origin: MTLOrigin {
                x: origin.x.0 as usize,
                y: origin.y.0 as usize,
                z: 0,
            },
            size: MTLSize {
                width,
                height,
                depth: 1,
            },
        };
        // SAFETY: Validated bytes cover every row of the checked region in this CPU-accessible texture.
        // The borrowed bytes remain live for the copy; GPU ordering is a separate caller requirement.
        unsafe {
            self.metal_texture
                .replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                    region,
                    0,
                    NonNull::from(upload.bytes).cast(),
                    upload.bytes_per_row,
                );
        }
        Ok(())
    }
}

struct AtlasUpload<'a> {
    kind: AtlasTextureKind,
    size: Size<DevicePixels>,
    bytes: &'a [u8],
    bytes_per_pixel: usize,
    bytes_per_row: usize,
}

impl<'a> AtlasUpload<'a> {
    fn byte_count(&self) -> usize {
        self.bytes_per_row * self.size.height.0 as usize
    }

    fn new(kind: AtlasTextureKind, size: Size<DevicePixels>, bytes: &'a [u8]) -> Result<Self> {
        assert!(!matches!(kind, AtlasTextureKind::Subpixel));
        validate_atlas_tile_upload(kind, size, bytes)?;
        let bytes_per_pixel = kind.bytes_per_pixel();
        Ok(Self {
            kind,
            size,
            bytes,
            bytes_per_pixel,
            bytes_per_row: size.width.0 as usize * bytes_per_pixel,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{AtlasKey, Bounds, PlatformAtlas, point, size};
    use objc2::rc::autoreleasepool;
    use objc2_metal::{
        MTLBlitCommandEncoder, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue,
        MTLCreateSystemDefaultDevice, MTLGPUFamily, MTLSharedEvent,
    };
    use std::borrow::Cow;

    #[test]
    fn repeated_thumbnails_keep_four_images_per_page_after_the_first_page_leaves() {
        let atlas = create_atlas();
        let tile = size(DevicePixels(356), DevicePixels(356));
        let insert = |i| insert_tile(&atlas, make_image_key(i, 0), tile).texture_id;
        let first = insert(0);
        for i in 1..4 {
            assert_eq!(insert(i), first);
        }
        let second = insert(4);
        assert_ne!(second, first);
        let texture = atlas.metal_texture(second).unwrap();
        assert_eq!((texture.width(), texture.height()), (712, 768));
        for i in 5..8 {
            assert_eq!(insert(i), second);
        }
        for i in 0..4 {
            atlas.remove(&make_image_key(i, 0));
        }
        let third = insert(8);
        assert_ne!(third, second);
        let replacement = atlas.metal_texture(third).unwrap();
        assert_eq!((replacement.width(), replacement.height()), (712, 768));
        for i in 9..12 {
            assert_eq!(insert(i), third);
        }
    }

    #[test]
    fn an_avatar_after_a_full_thumbnail_grid_has_room_for_a_whole_row() {
        let atlas = create_atlas();
        let thumbnail = size(DevicePixels(356), DevicePixels(112));
        for i in 0..36 {
            insert_tile(&atlas, make_image_key(i, 0), thumbnail);
        }
        for i in 0..18 {
            atlas.remove(&make_image_key(i, 0));
        }
        let avatar = size(DevicePixels(64), DevicePixels(64));
        let tile = insert_tile(&atlas, make_image_key(36, 0), avatar);
        assert_eq!(tile.bounds.size, avatar);
        let texture = atlas.metal_texture(tile.texture_id).unwrap();
        assert!(texture.height() >= 64);
    }

    #[test]
    fn a_mixed_image_page_does_not_set_the_next_page_size() {
        let atlas = create_atlas();
        for (i, width) in [356, 355, 356, 356, 356].into_iter().enumerate() {
            let tile = size(DevicePixels(width), DevicePixels(356));
            let id = insert_tile(&atlas, make_image_key(i, 0), tile).texture_id;
            let texture = atlas.metal_texture(id).unwrap();
            assert_eq!((texture.width(), texture.height()), (1024, 1024));
        }
    }

    #[test]
    fn small_image_pages_keep_all_avatar_rows_across_page_reuse() {
        let atlas = create_atlas();
        let tile_size = size(DevicePixels(64), DevicePixels(64));
        let insert = |i| insert_tile(&atlas, make_image_key(i, 0), tile_size).texture_id;
        let height = |id| {
            let texture = atlas.metal_texture(id).unwrap();
            assert_eq!(texture.width(), 1024);
            texture.height()
        };
        let first = insert(0);
        let first_height = height(first);
        assert!(first_height < 1024);
        let first_count = 16 * (first_height / 64);
        assert!(first_count >= 100);
        for i in 1..first_count {
            assert_eq!(insert(i), first);
        }
        let second = insert(first_count);
        assert_ne!(first, second);
        assert_eq!(first_height + height(second), 1024);
        for i in first_count + 1..256 {
            assert_eq!(insert(i), second);
        }
        for i in 0..first_count {
            atlas.remove(&make_image_key(i, 0));
        }
        assert_eq!(atlas.texture_bytes(first), 0);
        let replacement = insert(256);
        assert_eq!(height(replacement), first_height);
        for i in 257..256 + first_count {
            assert_eq!(insert(i), replacement);
        }
        assert_eq!(height(insert(256 + first_count)), 1024);
    }

    #[test]
    fn glyph_pages_keep_all_columns_and_grow_after_two_half_pages() {
        use gpui::{FontId, GlyphId, Pixels, RenderGlyphParams, RenderSvgParams};

        let atlas = create_atlas();
        let dimensions = |tile: AtlasTile| {
            let texture = atlas.metal_texture(tile.texture_id).unwrap();
            (texture.width(), texture.height())
        };
        let square = size(DevicePixels(512), DevicePixels(512));
        let svg = |index: usize| {
            AtlasKey::Svg(RenderSvgParams {
                path: format!("icon-{index}").into(),
                size: square,
            })
        };
        let image = insert_tile(&atlas, make_image_key(0, 0), square);
        assert_eq!(dimensions(image), (1024, 1024));
        let emoji = AtlasKey::Glyph(RenderGlyphParams {
            font_id: FontId(0),
            glyph_id: GlyphId(1),
            font_size: Pixels::from(24.0),
            subpixel_variant: Point::default(),
            scale_factor: 1.0,
            is_emoji: true,
            subpixel_rendering: false,
            dilation: 0,
        });
        let emoji_tile = insert_tile(&atlas, emoji, size(DevicePixels(24), DevicePixels(24)));
        assert_eq!(dimensions(emoji_tile), (512, 1024));

        for index in 0..5 {
            let tile = insert_tile(&atlas, svg(index), square);
            assert_eq!(dimensions(tile), (if index < 4 { 512 } else { 1024 }, 1024));
        }
        for index in 0..5 {
            atlas.remove(&svg(index));
        }
        let fresh = insert_tile(&atlas, svg(5), square);
        assert_eq!(dimensions(fresh), (512, 1024));
        atlas.remove(&svg(5));

        let wide = size(DevicePixels(300), DevicePixels(24));
        let key = AtlasKey::Svg(RenderSvgParams {
            path: "wide".into(),
            size: wide,
        });
        assert_eq!(dimensions(insert_tile(&atlas, key, wide)), (1024, 1024));
    }

    #[test]
    fn dropping_last_key_discards_deferred_tiles_before_slot_reuse() {
        let atlas = create_atlas();
        let small = size(DevicePixels(32), DevicePixels(32));
        let first = make_image_key(1, 0);
        let last = make_image_key(2, 0);
        let tile = insert_tile(&atlas, first.clone(), small);
        insert_tile(&atlas, last.clone(), small);

        let frame = atlas.begin_frame();
        atlas.remove(&first);
        assert_eq!(atlas.state.borrow().backend.pending_deallocations.len(), 1);
        let wide = make_image_key(5, 0);
        let dedicated = insert_tile(
            &atlas,
            wide.clone(),
            size(DevicePixels(640), DevicePixels(32)),
        );
        atlas.remove(&wide);
        assert!(atlas.metal_texture(dedicated.texture_id).is_none());
        assert_eq!(atlas.state.borrow().backend.pending_deallocations.len(), 1);
        atlas.remove(&last);
        assert_eq!(atlas.state.borrow().backend.pending_deallocations.len(), 0);

        let replacement = insert_tile(&atlas, make_image_key(3, 0), small);
        assert_eq!(replacement.texture_id, tile.texture_id);
        drop(frame);
        let _next_frame = atlas.begin_frame();
        let neighbor = insert_tile(&atlas, make_image_key(4, 0), small);
        assert_eq!(neighbor.texture_id, replacement.texture_id);
        assert_ne!(neighbor.bounds.origin, replacement.bounds.origin);
    }

    #[test]
    fn test_remove_clears_stale_keys_from_tiles_by_key() {
        let atlas = create_atlas();

        let small = Size {
            width: DevicePixels(64),
            height: DevicePixels(64),
        };

        let key_a = make_image_key(1, 0);
        let key_b = make_image_key(2, 0);
        let key_c = make_image_key(3, 0);

        let tile_a = insert_tile(&atlas, key_a.clone(), small);
        let tile_b = insert_tile(&atlas, key_b.clone(), small);
        let tile_c = insert_tile(&atlas, key_c.clone(), small);

        assert_eq!(tile_a.texture_id, tile_b.texture_id);
        assert_eq!(tile_b.texture_id, tile_c.texture_id);

        // Remove A: texture still has B and C, so it stays.
        // The key for A must be removed from tiles_by_key.
        atlas.remove(&key_a);

        // Remove B: texture still has C.
        atlas.remove(&key_b);

        // Remove C: texture becomes unreferenced and is deleted.
        atlas.remove(&key_c);

        // Re-inserting A must allocate a fresh tile on a new texture,
        // NOT return a stale tile referencing the deleted texture.
        let tile_a2 = insert_tile(&atlas, key_a, small);
        assert_eq!(tile_a2.texture_id, tile_a.texture_id);

        // The texture must actually exist — this would panic before the fix.
        assert!(atlas.metal_texture(tile_a2.texture_id).is_some());
    }

    #[test]
    fn test_metal_texture_is_none_after_last_tile_removed() {
        let atlas = create_atlas();

        let key = make_image_key(1, 0);
        let tile = insert_tile(
            &atlas,
            key.clone(),
            Size {
                width: DevicePixels(64),
                height: DevicePixels(64),
            },
        );
        assert!(atlas.metal_texture(tile.texture_id).is_some());

        // A scene built before the removal may still carry `tile`; looking its
        // texture up must report the gap instead of panicking.
        atlas.remove(&key);
        assert!(atlas.metal_texture(tile.texture_id).is_none());
    }

    #[test]
    fn test_invalid_upload_does_not_allocate() {
        let atlas = create_atlas();
        let mut state = atlas.state.borrow_mut();
        for (kind, short_bytes, short_error) in [
            (
                AtlasTextureKind::Monochrome,
                &[][..],
                "atlas upload byte length is 0, expected at least 1",
            ),
            (
                AtlasTextureKind::Polychrome,
                &[0][..],
                "atlas upload byte length is 1, expected at least 4",
            ),
        ] {
            for (width, height, bytes, expected_error) in [
                (1, 1, short_bytes, short_error),
                (0, 1, &[][..], "atlas dimensions must be positive"),
                (1, 0, &[][..], "atlas dimensions must be positive"),
                (i32::MIN, 1, &[][..], "atlas dimensions must be positive"),
                (1, i32::MIN, &[][..], "atlas dimensions must be positive"),
            ] {
                assert_eq!(
                    state
                        .backend
                        .insert(
                            kind,
                            true,
                            size(DevicePixels(width), DevicePixels(height)),
                            bytes,
                        )
                        .err()
                        .map(|error| error.to_string()),
                    Some(expected_error.to_owned())
                );
                for textures in [
                    &state.backend.storage[AtlasTextureKind::Monochrome],
                    &state.backend.storage[AtlasTextureKind::Polychrome],
                ] {
                    assert_eq!((textures.textures.len(), textures.free_list.len()), (0, 0));
                }
            }
        }
    }

    #[test]
    fn test_texture_upload_preserves_pixel_layout() -> Result<()> {
        let atlas = create_atlas();
        let mut state = atlas.state.borrow_mut();
        for (kind, bytes_per_pixel) in [
            (AtlasTextureKind::Monochrome, 1),
            (AtlasTextureKind::Polychrome, 4),
        ] {
            let texture = state.backend.push_texture(
                size(DevicePixels(8), DevicePixels(8)),
                kind,
                false,
                true,
                None,
            )?;
            texture.upload(
                Point::default(),
                &AtlasUpload::new(
                    kind,
                    size(DevicePixels(8), DevicePixels(8)),
                    &vec![0; 8 * 8 * bytes_per_pixel],
                )?,
            )?;
            let pixels = (1..=3 * 2 * bytes_per_pixel)
                .map(|value| value as u8)
                .collect::<Vec<_>>();
            texture.upload(
                point(DevicePixels(2), DevicePixels(3)),
                &AtlasUpload::new(kind, size(DevicePixels(3), DevicePixels(2)), &pixels)?,
            )?;
            let mut actual = vec![0; 8 * 8 * bytes_per_pixel];
            unsafe {
                texture
                    .metal_texture
                    .getBytes_bytesPerRow_fromRegion_mipmapLevel(
                        NonNull::from(actual.as_mut_slice()).cast(),
                        8 * bytes_per_pixel,
                        MTLRegion {
                            origin: MTLOrigin { x: 0, y: 0, z: 0 },
                            size: MTLSize {
                                width: 8,
                                height: 8,
                                depth: 1,
                            },
                        },
                        0,
                    );
            }
            let mut expected = vec![0; actual.len()];
            for row in 0..2 {
                let start = ((row + 3) * 8 + 2) * bytes_per_pixel;
                let source = row * 3 * bytes_per_pixel;
                expected[start..start + 3 * bytes_per_pixel]
                    .copy_from_slice(&pixels[source..source + 3 * bytes_per_pixel]);
            }
            assert_eq!(actual, expected);
        }
        Ok(())
    }

    #[test]
    fn small_color_glyphs_share_a_compact_first_page() -> Result<()> {
        let atlas = create_atlas();
        let glyph = size(DevicePixels(20), DevicePixels(20));
        let allocate = || {
            atlas
                .state
                .borrow_mut()
                .backend
                .allocate(glyph, AtlasTextureKind::Polychrome, false)
        };
        let first = allocate()?;
        assert_eq!(allocate()?.texture_id, first.texture_id);
        let page = atlas.metal_texture(first.texture_id).unwrap();
        assert_eq!((page.width(), page.height()), (512, 512));
        Ok(())
    }

    #[test]
    fn test_oversized_tiles_use_dedicated_exact_size_textures() {
        let atlas = create_atlas();

        let wide = size(DevicePixels(1400), DevicePixels(300));
        let small = size(DevicePixels(32), DevicePixels(32));

        let wide_key = make_image_key(1, 0);
        let small_key = make_image_key(2, 0);

        let wide_tile = insert_tile(&atlas, wide_key.clone(), wide);
        let small_tile = insert_tile(&atlas, small_key, small);

        assert_ne!(wide_tile.texture_id, small_tile.texture_id);
        let wide_texture = atlas
            .metal_texture(wide_tile.texture_id)
            .expect("wide texture should exist");
        assert_eq!(wide_texture.width(), 1400);
        assert_eq!(wide_texture.height(), 300);
        assert_eq!(
            atlas.texture_bytes(wide_tile.texture_id),
            wide_texture.allocatedSize().max(1400 * 300 * 4)
        );

        atlas.remove(&wide_key);
        assert!(atlas.metal_texture(wide_tile.texture_id).is_none());
        assert!(atlas.metal_texture(small_tile.texture_id).is_some());
    }

    #[test]
    fn test_in_flight_packed_tile_deallocation_waits_for_frame_completion() {
        let atlas = create_atlas();

        let small = size(DevicePixels(64), DevicePixels(64));
        let medium = size(DevicePixels(500), DevicePixels(500));

        let keeper_tile = insert_tile(&atlas, make_image_key(1, 0), small);
        let key_a = make_image_key(2, 0);
        let tile_a = insert_tile(&atlas, key_a.clone(), medium);
        let tile_b = insert_tile(&atlas, make_image_key(3, 0), medium);
        assert_eq!(keeper_tile.texture_id, tile_a.texture_id);
        assert_eq!(keeper_tile.texture_id, tile_b.texture_id);

        let frame_guard = atlas.begin_frame();
        atlas.remove(&key_a);

        let key_in_flight = make_image_key(4, 0);
        let tile_while_in_flight = insert_tile(&atlas, key_in_flight.clone(), medium);
        assert_ne!(tile_while_in_flight.texture_id, keeper_tile.texture_id);
        atlas.remove(&key_in_flight);

        drop(frame_guard);

        let tile_after_complete = insert_tile(&atlas, make_image_key(5, 0), medium);
        assert_eq!(tile_after_complete.texture_id, keeper_tile.texture_id);
    }

    #[test]
    fn test_cancelled_frame_does_not_retire_earlier_in_flight_frame() {
        let atlas = create_atlas();

        let small = size(DevicePixels(64), DevicePixels(64));
        let medium = size(DevicePixels(500), DevicePixels(500));

        let keeper_tile = insert_tile(&atlas, make_image_key(1, 0), small);
        let key_a = make_image_key(2, 0);
        let tile_a = insert_tile(&atlas, key_a.clone(), medium);
        let tile_b = insert_tile(&atlas, make_image_key(3, 0), medium);
        assert_eq!(keeper_tile.texture_id, tile_a.texture_id);
        assert_eq!(keeper_tile.texture_id, tile_b.texture_id);

        let frame_one = atlas.begin_frame();
        atlas.remove(&key_a);
        let frame_two = atlas.begin_frame();
        drop(frame_two);

        let key_while_frame_one_active = make_image_key(4, 0);
        let tile_while_active = insert_tile(&atlas, key_while_frame_one_active.clone(), medium);
        assert_ne!(tile_while_active.texture_id, keeper_tile.texture_id);
        atlas.remove(&key_while_frame_one_active);

        drop(frame_one);

        let tile_after_frame_one = insert_tile(&atlas, make_image_key(5, 0), medium);
        assert_eq!(tile_after_frame_one.texture_id, keeper_tile.texture_id);
    }

    #[test]
    fn test_transient_and_small_keeper_cycles_do_not_fragment_pages() {
        let atlas = create_atlas();

        for (base_id, transient_side) in [(0usize, 1000i32), (100usize, 500i32)] {
            let transient_size = size(DevicePixels(transient_side), DevicePixels(transient_side));
            let keeper_size = size(DevicePixels(8), DevicePixels(8));
            for step in 0..17 {
                let transient_key = make_image_key(base_id + step * 2, 0);
                let keeper_key = make_image_key(base_id + step * 2 + 1, 0);
                insert_tile(&atlas, transient_key.clone(), transient_size);
                insert_tile(&atlas, keeper_key, keeper_size);
                atlas.remove(&transient_key);
            }
        }

        let live_polychrome_textures = atlas.state.borrow().backend.storage
            [AtlasTextureKind::Polychrome]
            .textures
            .iter()
            .filter(|slot| slot.is_some())
            .count();
        assert_eq!(live_polychrome_textures, 1);
    }

    /// The textures of the atlas are only used on Macs and devices with an Apple GPU.
    fn shares_storage(atlas: &MetalAtlas) -> bool {
        atlas.state.borrow().backend.supports_shared_storage
    }

    fn spare_sizes(atlas: &MetalAtlas) -> Vec<(usize, usize)> {
        let state = atlas.state.borrow();
        let spares = state.backend.spare_textures.iter();
        spares
            .map(|spare| (spare.metal_texture.width(), spare.metal_texture.height()))
            .collect()
    }

    fn picture_texture(
        atlas: &MetalAtlas,
        image_id: usize,
        (width, height): (i32, i32),
    ) -> Retained<ProtocolObject<dyn MTLTexture>> {
        let extent = size(DevicePixels(width), DevicePixels(height));
        let tile = insert_tile(atlas, make_image_key(image_id, 0), extent);
        atlas.metal_texture(tile.texture_id).unwrap()
    }

    #[test]
    fn a_video_picture_takes_over_a_texture_that_no_frame_reads() {
        let atlas = create_atlas();
        if !shares_storage(&atlas) {
            return;
        }
        let video = (1280, 720);
        let mut shown = picture_texture(&atlas, 0, video);
        drop(atlas.begin_frame());
        for ix in 1..4 {
            atlas.remove(&make_image_key(ix - 1, 0));
            let next = picture_texture(&atlas, ix, video);
            assert!(std::ptr::eq(&*next, &*shown));
            shown = next;
            drop(atlas.begin_frame());
        }

        // The GPU is one frame behind now, so two textures take turns.
        let mut frame = atlas.begin_frame();
        atlas.remove(&make_image_key(3, 0));
        let mut last = shown;
        shown = picture_texture(&atlas, 4, video);
        assert!(!std::ptr::eq(&*shown, &*last));
        for ix in 5..9 {
            let next_frame = atlas.begin_frame();
            drop(std::mem::replace(&mut frame, next_frame));
            atlas.remove(&make_image_key(ix - 1, 0));
            let next = picture_texture(&atlas, ix, video);
            assert!(std::ptr::eq(&*next, &*last));
            last = std::mem::replace(&mut shown, next);
        }

        // Both frames may read the picture, so the end of the first one doesn't release it.
        let next_frame = atlas.begin_frame();
        atlas.remove(&make_image_key(8, 0));
        drop(frame);
        for ix in 9..11 {
            let next = picture_texture(&atlas, ix, video);
            assert!(!std::ptr::eq(&*next, &*shown));
        }
        drop(next_frame);
    }

    #[test]
    fn textures_are_freed_when_a_video_stops_or_changes_its_size() {
        let atlas = create_atlas();
        if !shares_storage(&atlas) {
            return;
        }
        let small = (1280, 720);
        // The video stops.
        picture_texture(&atlas, 0, small);
        drop(atlas.begin_frame());
        atlas.remove(&make_image_key(0, 0));
        assert_eq!(spare_sizes(&atlas), [(1280, 720)]);
        drop(atlas.begin_frame());
        assert!(spare_sizes(&atlas).is_empty());

        // It gets another size.
        picture_texture(&atlas, 1, small);
        drop(atlas.begin_frame());
        for (width, height) in [(1280, 800), (1920, 800), (1920, 1080)] {
            atlas.remove(&make_image_key(1, 0));
            let texture = picture_texture(&atlas, 1, (width, height));
            let size = (texture.width(), texture.height());
            assert_eq!(size, (width as usize, height as usize));
            drop(atlas.begin_frame());
            assert!(spare_sizes(&atlas).is_empty());
        }

        // It keeps its last picture while a frame was slow.
        let slow_frame = atlas.begin_frame();
        atlas.remove(&make_image_key(1, 0));
        picture_texture(&atlas, 3, (1920, 1080));
        drop(atlas.begin_frame());
        assert_eq!(spare_sizes(&atlas), [(1920, 1080)]);
        drop(atlas.begin_frame());
        assert!(spare_sizes(&atlas).is_empty());
        drop(slow_frame);

        // The window goes idle and draws no next frame.
        atlas.remove(&make_image_key(3, 0));
        assert_eq!(spare_sizes(&atlas), [(1920, 1080)]);
        atlas.release_spare_textures();
        assert!(spare_sizes(&atlas).is_empty());
    }

    #[test]
    fn few_textures_are_kept_and_only_those_of_large_images() {
        let atlas = create_atlas();
        if !shares_storage(&atlas) {
            return;
        }
        for (extent, count) in [((800, 600), 4), ((2560, 1440), 2), ((4032, 3024), 0)] {
            for ix in 0..6 {
                picture_texture(&atlas, ix, extent);
            }
            for ix in 0..6 {
                atlas.remove(&make_image_key(ix, 0));
            }
            assert_eq!(spare_sizes(&atlas).len(), count);
            drop(atlas.begin_frame());
            // The images were added since the frame before.
            assert_eq!(spare_sizes(&atlas).len(), count);
            drop(atlas.begin_frame());
            assert!(spare_sizes(&atlas).is_empty());
        }
        // A page of small images can still have other tiles.
        picture_texture(&atlas, 0, (300, 300));
        atlas.remove(&make_image_key(0, 0));
        assert!(spare_sizes(&atlas).is_empty());
    }

    #[test]
    fn no_more_textures_are_kept_than_images_arrive_in_a_frame() {
        let atlas = create_atlas();
        if !shares_storage(&atlas) {
            return;
        }
        let video = (1280, 720);
        for ix in 0..4 {
            picture_texture(&atlas, ix, video);
        }
        drop(atlas.begin_frame());
        for ix in 0..3 {
            atlas.remove(&make_image_key(ix, 0));
        }
        picture_texture(&atlas, 4, video);
        assert_eq!(spare_sizes(&atlas).len(), 2);
        drop(atlas.begin_frame());
        assert_eq!(spare_sizes(&atlas).len(), 1);
    }

    #[test]
    fn other_gpus_keep_their_texture_layout() {
        let device = MTLCreateSystemDefaultDevice().expect("no Metal device available");
        for supports_shared_storage in [false, true] {
            if supports_shared_storage && !shares_storage(&create_atlas()) {
                continue;
            }
            let atlas = MetalAtlas::new(device.clone(), supports_shared_storage);
            let texture = picture_texture(&atlas, 0, (1280, 720));
            assert_eq!(texture.buffer().is_some(), supports_shared_storage);
            let mode = if supports_shared_storage {
                MTLStorageMode::Shared
            } else {
                MTLStorageMode::Managed
            };
            assert_eq!(texture.storageMode(), mode);
            atlas.remove(&make_image_key(0, 0));
            assert_eq!(spare_sizes(&atlas).is_empty(), !supports_shared_storage);
        }
    }

    fn opaque_pixels(size: Size<DevicePixels>) -> Arc<Vec<u8>> {
        let count = size.width.0 * size.height.0;
        let pixels = (0..count).flat_map(|index| {
            let [blue, green, red, _] = index.to_le_bytes();
            [blue, green, red, 255]
        });
        Arc::new(pixels.collect())
    }

    /// Has the GPU copy a texture into a buffer with rows of a multiple of 256 bytes.
    fn copy_texture(
        texture: &ProtocolObject<dyn MTLTexture>,
        encode_first: impl FnOnce(&ProtocolObject<dyn MTLCommandBuffer>),
    ) -> (
        Retained<ProtocolObject<dyn MTLCommandBuffer>>,
        Retained<ProtocolObject<dyn MTLBuffer>>,
    ) {
        let device = texture.device();
        let row_bytes = (texture.width() * 4).next_multiple_of(256);
        let length = row_bytes * texture.height();
        let copy = device
            .newBufferWithLength_options(length, MTLResourceOptions::StorageModeShared)
            .unwrap();
        let commands = device.newCommandQueue().unwrap().commandBuffer().unwrap();
        encode_first(&commands);
        let blit = commands.blitCommandEncoder().unwrap();
        let size = MTLSize {
            width: texture.width(),
            height: texture.height(),
            depth: 1,
        };
        // SAFETY: The buffer holds every row of the texture.
        unsafe {
            blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                texture, 0, 0, MTLOrigin { x: 0, y: 0, z: 0 }, size, &copy, 0, row_bytes, length,
            );
        }
        blit.endEncoding();
        commands.commit();
        (commands, copy)
    }

    fn assert_copied(copy: &ProtocolObject<dyn MTLBuffer>, width: usize, pixels: &[u8]) {
        let row_bytes = (width * 4).next_multiple_of(256);
        // SAFETY: The GPU has finished writing to this shared buffer.
        let copy =
            unsafe { std::slice::from_raw_parts(copy.contents().cast().as_ptr(), copy.length()) };
        for (copied, row) in copy.chunks(row_bytes).zip(pixels.chunks(width * 4)) {
            let copied: &[u8] = &copied[..row.len()];
            assert!(copied == row);
        }
    }

    fn share(
        atlas: &MetalAtlas,
        size: Size<DevicePixels>,
        pixels: &Arc<Vec<u8>>,
    ) -> Option<Retained<ProtocolObject<dyn MTLTexture>>> {
        let AtlasKey::Image(key) = make_image_key(1, 0) else {
            unreachable!()
        };
        let tile = atlas.share_image(key, size, pixels, false).unwrap()?;
        assert_eq!(tile.bounds.size, size);
        atlas.metal_texture(tile.texture_id)
    }

    #[test]
    fn an_opaque_image_is_drawn_from_its_own_pixels() {
        let size = size(DevicePixels(1024), DevicePixels(701));
        let pixels = opaque_pixels(size);
        let atlas = create_atlas();
        let texture = share(&atlas, size, &pixels).unwrap();
        if shares_storage(&atlas) {
            let start = texture.buffer().unwrap().contents().addr().get();
            assert_eq!(start + texture.bufferOffset(), pixels.as_ptr().addr());
        }
        let (commands, copy) = copy_texture(&texture, |_| {});
        commands.waitUntilCompleted();
        assert_copied(&copy, texture.width(), &pixels);
    }

    #[test]
    fn dropped_pixels_live_until_the_gpu_has_read_them() {
        let size = size(DevicePixels(1024), DevicePixels(701));
        let pixels = opaque_pixels(size);
        let expected = pixels.to_vec();
        let owner = Arc::downgrade(&pixels);
        let atlas = create_atlas();
        if !shares_storage(&atlas) {
            return;
        }
        let copy = autoreleasepool(|_| {
            let texture = share(&atlas, size, &pixels).unwrap();
            let event = texture.device().newSharedEvent().unwrap();
            let (commands, copy) = copy_texture(&texture, |commands| {
                commands.encodeWaitForEvent_value(ProtocolObject::from_ref(&*event), 1);
            });

            // The image and its tile go away while the GPU still waits to read them.
            atlas.remove(&make_image_key(1, 0));
            drop((texture, pixels));
            assert!(owner.upgrade().is_some());

            event.setSignaledValue(1);
            commands.waitUntilCompleted();
            copy
        });
        assert_copied(&copy, 1024, &expected);
    }

    #[test]
    fn pixels_are_freed_with_their_tile() {
        let size = size(DevicePixels(1024), DevicePixels(701));
        let pixels = opaque_pixels(size);
        let atlas = create_atlas();
        autoreleasepool(|_| drop(share(&atlas, size, &pixels).unwrap()));
        if shares_storage(&atlas) {
            assert_eq!(Arc::strong_count(&pixels), 2);
        }
        autoreleasepool(|_| atlas.remove(&make_image_key(1, 0)));
        assert_eq!(Arc::strong_count(&pixels), 1);
    }

    #[test]
    fn no_later_image_is_written_into_the_pixels_of_another() {
        let size = size(DevicePixels(1024), DevicePixels(701));
        let pixels = opaque_pixels(size);
        let expected = pixels.to_vec();
        let atlas = create_atlas();
        if !shares_storage(&atlas) {
            return;
        }
        let shared = share(&atlas, size, &pixels).unwrap();
        atlas.remove(&make_image_key(1, 0));
        assert!(spare_sizes(&atlas).is_empty());
        let next = picture_texture(&atlas, 2, (1024, 701));
        assert!(!std::ptr::eq(&*next, &*shared));
        assert!(*pixels == expected);
    }

    #[test]
    fn images_that_cannot_be_shared_are_copied() {
        let aligned = size(DevicePixels(1024), DevicePixels(701));
        let pixels = opaque_pixels(aligned);

        // Colors of translucent images have to change, and small images share a texture.
        let mut translucent = pixels.to_vec();
        translucent[1024 * 700 * 4 + 3] = 254;
        assert!(share(&create_atlas(), aligned, &Arc::new(translucent)).is_none());
        let small = size(DevicePixels(512), DevicePixels(512));
        assert!(share(&create_atlas(), small, &opaque_pixels(small)).is_none());
        let below_limit = size(DevicePixels(1024), DevicePixels(255));
        assert!(share(&create_atlas(), below_limit, &opaque_pixels(below_limit)).is_none());

        // GPUs with memory of their own.
        let device = MTLCreateSystemDefaultDevice().unwrap();
        let atlas = MetalAtlas::new(device, false);
        assert!(share(&atlas, aligned, &pixels).is_none());

        // Rows that don't start at an address the GPU can read from.
        let atlas = create_atlas();
        if shares_storage(&atlas) {
            let odd = size(DevicePixels(1023), DevicePixels(701));
            let pixels = opaque_pixels(odd);
            let texture = share(&atlas, odd, &pixels).unwrap();
            assert_eq!(Arc::strong_count(&pixels), 1);
            let (commands, copy) = copy_texture(&texture, |_| {});
            commands.waitUntilCompleted();
            assert_copied(&copy, 1023, &pixels);
        }
    }

    fn premultiplied_translucent_pixels(extent: Size<DevicePixels>) -> Arc<Vec<u8>> {
        let count = (extent.width.0 * extent.height.0) as usize;
        let pixels = (0..count).flat_map(|index| {
            let alpha = match index % 5 {
                0 => 0u8,
                1 => 64,
                2 => 128,
                3 => 200,
                _ => 254,
            };
            let blue = ((index as u32 * 13) % (u32::from(alpha) + 1)) as u8;
            let green = ((index as u32 * 29) % (u32::from(alpha) + 1)) as u8;
            let red = ((index as u32 * 47) % (u32::from(alpha) + 1)) as u8;
            [blue, green, red, alpha]
        });
        Arc::new(pixels.collect())
    }

    #[test]
    fn premultiplied_translucent_images_are_shared_without_copying() {
        let aligned = size(DevicePixels(1024), DevicePixels(701));
        let pixels = premultiplied_translucent_pixels(aligned);
        let AtlasKey::Image(key) = make_image_key(1, 0) else {
            unreachable!()
        };

        // Straight-alpha translucent pixels must not be shared, even on shared storage.
        let atlas = create_atlas();
        assert!(
            atlas
                .share_image(key, aligned, &pixels, false)
                .unwrap()
                .is_none()
        );

        // Invalid or oversized dimensions return None even when premultiplied.
        for bad_size in [
            size(DevicePixels(600), DevicePixels(0)),
            size(DevicePixels(0), DevicePixels(600)),
            size(
                DevicePixels(MAX_TEXTURE_SIZE.width.0 + 1),
                DevicePixels(600),
            ),
            size(DevicePixels(512), DevicePixels(512)),
        ] {
            assert!(
                atlas
                    .share_image(key, bad_size, &pixels, true)
                    .unwrap()
                    .is_none()
            );
        }

        // Discrete GPUs still decline sharing for premultiplied images.
        let device = MTLCreateSystemDefaultDevice().unwrap();
        let discrete = MetalAtlas::new(device, false);
        assert!(
            discrete
                .share_image(key, aligned, &pixels, true)
                .unwrap()
                .is_none()
        );

        if !shares_storage(&atlas) {
            return;
        }

        // Premultiplied translucent pixels are shared zero-copy on Apple GPUs.
        let tile = atlas
            .share_image(key, aligned, &pixels, true)
            .unwrap()
            .expect("premultiplied translucent image should be shared");
        assert_eq!(tile.bounds.size, aligned);
        assert_eq!(Arc::strong_count(&pixels), 2);
        let texture = atlas.metal_texture(tile.texture_id).unwrap();
        let start = texture.buffer().unwrap().contents().addr().get();
        assert_eq!(start + texture.bufferOffset(), pixels.as_ptr().addr());
        let (commands, copy) = copy_texture(&texture, |_| {});
        commands.waitUntilCompleted();
        assert_copied(&copy, 1024, &pixels);
        atlas.remove(&AtlasKey::Image(key));
        drop(texture);
        assert_eq!(Arc::strong_count(&pixels), 1);

        // Unaligned premultiplied translucent pixels fall back to a linear copy.
        let odd = size(DevicePixels(1023), DevicePixels(701));
        let odd_pixels = premultiplied_translucent_pixels(odd);
        let AtlasKey::Image(odd_key) = make_image_key(2, 0) else {
            unreachable!()
        };
        let odd_tile = atlas
            .share_image(odd_key, odd, &odd_pixels, true)
            .unwrap()
            .expect("unaligned premultiplied image should fall back to copy");
        assert_eq!(Arc::strong_count(&odd_pixels), 1);
        let odd_texture = atlas.metal_texture(odd_tile.texture_id).unwrap();
        let (commands, copy) = copy_texture(&odd_texture, |_| {});
        commands.waitUntilCompleted();
        assert_copied(&copy, 1023, &odd_pixels);
    }

    #[test]
    fn direct_linear_uploads_match_gpu_readback_and_preserve_spare_backing() -> Result<()> {
        let atlas = create_atlas();
        if !shares_storage(&atlas) {
            return Ok(());
        }

        // 1. Contiguous full-width and sub-region uploads on a packed linear page.
        {
            let mut state = atlas.state.borrow_mut();
            let page = state.backend.push_texture(
                size(DevicePixels(64), DevicePixels(64)),
                AtlasTextureKind::Polychrome,
                false,
                true,
                None,
            )?;
            assert!(page.linear_backing.is_some());
            let page_size = page.page.size();
            let page_width = page_size.width.0 as usize;
            let page_height = page_size.height.0 as usize;
            let mut expected = vec![0u8; page_width * page_height * 4];
            page.upload(
                Point::default(),
                &AtlasUpload::new(AtlasTextureKind::Polychrome, page_size, &expected)?,
            )?;

            // Contiguous full-width band at y = 16 (`dst_x == 0 && row_bytes == backing.row_bytes`).
            let band_height = 8usize;
            let band: Vec<u8> = (0..page_width * band_height)
                .flat_map(|i| {
                    [
                        (i % 251) as u8,
                        ((i * 7) % 251) as u8,
                        ((i * 13) % 251) as u8,
                        255,
                    ]
                })
                .collect();
            page.upload(
                point(DevicePixels(0), DevicePixels(16)),
                &AtlasUpload::new(
                    AtlasTextureKind::Polychrome,
                    size(
                        DevicePixels(page_width as i32),
                        DevicePixels(band_height as i32),
                    ),
                    &band,
                )?,
            )?;
            let band_offset = 16 * page_width * 4;
            expected[band_offset..band_offset + band.len()].copy_from_slice(&band);

            // Odd sub-region tile at (17, 13) exercising row-by-row copy.
            let sub_w = 19usize;
            let sub_h = 11usize;
            let sub: Vec<u8> = (0..sub_w * sub_h)
                .flat_map(|i| {
                    [
                        ((i * 3 + 1) % 255) as u8,
                        ((i * 11 + 2) % 255) as u8,
                        200,
                        180,
                    ]
                })
                .collect();
            page.upload(
                point(DevicePixels(17), DevicePixels(13)),
                &AtlasUpload::new(
                    AtlasTextureKind::Polychrome,
                    size(DevicePixels(sub_w as i32), DevicePixels(sub_h as i32)),
                    &sub,
                )?,
            )?;
            for row in 0..sub_h {
                let dst = ((13 + row) * page_width + 17) * 4;
                let src = row * sub_w * 4;
                expected[dst..dst + sub_w * 4].copy_from_slice(&sub[src..src + sub_w * 4]);
            }

            // Bounds and kind guards reject bad uploads.
            assert!(
                page.upload(
                    point(DevicePixels(-1), DevicePixels(0)),
                    &AtlasUpload::new(
                        AtlasTextureKind::Polychrome,
                        size(DevicePixels(1), DevicePixels(1)),
                        &[1, 2, 3, 4],
                    )?,
                )
                .is_err()
            );
            assert!(
                page.upload(
                    point(DevicePixels(page_size.width.0), DevicePixels(0)),
                    &AtlasUpload::new(
                        AtlasTextureKind::Polychrome,
                        size(DevicePixels(1), DevicePixels(1)),
                        &[1, 2, 3, 4],
                    )?,
                )
                .is_err()
            );
            assert!(
                page.upload(
                    Point::default(),
                    &AtlasUpload::new(
                        AtlasTextureKind::Monochrome,
                        size(DevicePixels(1), DevicePixels(1)),
                        &[1],
                    )?,
                )
                .is_err()
            );

            let metal_texture = page.metal_texture.clone();
            drop(state);
            let (commands, copy) = copy_texture(&metal_texture, |_| {});
            commands.waitUntilCompleted();
            assert_copied(&copy, page_width, &expected);
        }

        // 2. Spare texture reuse keeps its linear backing and uploads fresh pixels accurately.
        let dedicated = size(DevicePixels(1024), DevicePixels(520));
        let first_bytes = vec![0x33u8; 1024 * 520 * 4];
        let first_tile = atlas
            .get_or_insert_with(make_image_key(10, 0), &mut || {
                Ok(Some((dedicated, Cow::Borrowed(&first_bytes))))
            })?
            .unwrap();
        let first_texture = atlas.metal_texture(first_tile.texture_id).unwrap();
        drop(atlas.begin_frame());
        atlas.remove(&make_image_key(10, 0));

        let second_bytes: Vec<u8> = (0..1024 * 520)
            .flat_map(|i| {
                [
                    (i % 255) as u8,
                    ((i * 5) % 255) as u8,
                    ((i * 9) % 255) as u8,
                    255,
                ]
            })
            .collect();
        let second_tile = atlas
            .get_or_insert_with(make_image_key(11, 0), &mut || {
                Ok(Some((dedicated, Cow::Borrowed(&second_bytes))))
            })?
            .unwrap();
        let second_texture = atlas.metal_texture(second_tile.texture_id).unwrap();
        assert!(std::ptr::eq(&*first_texture, &*second_texture));
        assert!(
            atlas
                .state
                .borrow()
                .backend
                .texture(second_tile.texture_id)
                .unwrap()
                .linear_backing
                .is_some()
        );
        let (commands, copy) = copy_texture(&second_texture, |_| {});
        commands.waitUntilCompleted();
        assert_copied(&copy, 1024, &second_bytes);

        // 3. Uploading into a shared-pixels texture is rejected.
        let shared_size = size(DevicePixels(1024), DevicePixels(701));
        let shared_pixels = opaque_pixels(shared_size);
        let AtlasKey::Image(shared_key) = make_image_key(12, 0) else {
            unreachable!()
        };
        let shared_tile = atlas
            .share_image(shared_key, shared_size, &shared_pixels, false)?
            .unwrap();
        let state = atlas.state.borrow();
        let shared_tex = state.backend.texture(shared_tile.texture_id).unwrap();
        assert!(shared_tex.linear_backing.is_none());
        assert!(
            shared_tex
                .upload(
                    Point::default(),
                    &AtlasUpload::new(
                        AtlasTextureKind::Polychrome,
                        size(DevicePixels(1), DevicePixels(1)),
                        &[1, 2, 3, 4],
                    )?,
                )
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn shared_premultiplied_translucent_image_renders_like_a_copy() -> Result<()> {
        use gpui::{
            ContentMask, Corners, PaddedBool32, PolychromeSprite, Quad, ScaledPixels, Scene,
        };

        let mut renderer = crate::metal_renderer::MetalRenderer::new_headless(Default::default())?;
        let atlas = renderer.sprite_atlas().clone();
        let image_size = size(DevicePixels(1024), DevicePixels(701));
        let pixels = premultiplied_translucent_pixels(image_size);
        let viewport = size(DevicePixels(256), DevicePixels(192));

        let render_with_tile = |renderer: &mut crate::metal_renderer::MetalRenderer, tile| {
            let bounds = Bounds {
                origin: Point::default(),
                size: size(ScaledPixels(256.0), ScaledPixels(192.0)),
            };
            let content_mask = ContentMask { bounds };
            let mut scene = Scene::default();
            scene.insert_primitive(Quad {
                bounds,
                content_mask,
                background: gpui::rgb(0x336699).into(),
                ..Default::default()
            });
            scene.insert_primitive(
                PolychromeSprite {
                    order: 0,
                    corner_curve: Default::default(),
                    pad: 0,
                    tile,
                    grayscale: PaddedBool32::from(false),
                    opacity: 1.0,
                    bounds,
                    content_mask,
                    corner_radii: Corners::default(),
                }
                .with_premultiplied_alpha(),
            );
            scene.finish();
            renderer.render_scene_to_image(&scene, viewport)
        };

        let AtlasKey::Image(shared_key) = make_image_key(20, 0) else {
            unreachable!()
        };
        let shared_tile = match atlas.share_image(shared_key, image_size, &pixels, true)? {
            Some(tile) => tile,
            None => atlas
                .get_or_insert_with(make_image_key(20, 0), &mut || {
                    Ok(Some((image_size, Cow::Borrowed(pixels.as_slice()))))
                })?
                .unwrap(),
        };
        let copied_tile = atlas
            .get_or_insert_with(make_image_key(21, 0), &mut || {
                Ok(Some((image_size, Cow::Borrowed(pixels.as_slice()))))
            })?
            .unwrap();

        let shared_frame = render_with_tile(&mut renderer, shared_tile)?;
        let copied_frame = render_with_tile(&mut renderer, copied_tile)?;
        assert_eq!(shared_frame, copied_frame);
        Ok(())
    }

    #[test]
    fn changed_since_frame_tracks_uploads_shared_images_and_dropped_textures() -> Result<()> {
        let atlas = create_atlas();
        assert!(!atlas.changed_since_frame());

        let first = make_image_key(1, 0);
        let second = make_image_key(2, 0);
        let small = Size {
            width: DevicePixels(16),
            height: DevicePixels(16),
        };
        let bytes = vec![255u8; 16 * 16 * 4];

        let tile1 = atlas
            .get_or_insert_with(first.clone(), &mut || {
                Ok(Some((small, Cow::Borrowed(bytes.as_slice()))))
            })?
            .expect("tile allocated");
        assert!(atlas.changed_since_frame());
        atlas.clear_changes();
        assert!(!atlas.changed_since_frame());

        // Cache hit does not mutate atlas pixels.
        let cached = atlas
            .get_or_insert_with(first.clone(), &mut || unreachable!("cached"))?
            .expect("cached tile");
        assert_eq!(cached, tile1);
        assert!(!atlas.changed_since_frame());

        // Failed upload does not mark the atlas changed.
        assert!(
            atlas
                .get_or_insert_with(make_image_key(3, 0), &mut || {
                    Ok(Some((small, Cow::Borrowed(&[0u8; 4]))))
                })
                .is_err()
        );
        assert!(!atlas.changed_since_frame());

        let tile2 = atlas
            .get_or_insert_with(second.clone(), &mut || {
                Ok(Some((small, Cow::Borrowed(bytes.as_slice()))))
            })?
            .expect("second tile allocated");
        assert_eq!(tile1.texture_id, tile2.texture_id);
        assert!(atlas.changed_since_frame());
        atlas.clear_changes();

        // Removing one tile from a still-referenced packed page leaves its texture alive.
        atlas.remove(&first);
        assert!(!atlas.changed_since_frame());

        // Removing the last tile drops the texture slot and marks the atlas changed.
        atlas.remove(&second);
        assert!(atlas.changed_since_frame());
        atlas.clear_changes();

        // Shared dedicated image upload marks the atlas changed too.
        let large = Size {
            width: DevicePixels(600),
            height: DevicePixels(600),
        };
        let pixels = opaque_pixels(large);
        let AtlasKey::Image(shared_key) = make_image_key(4, 0) else {
            unreachable!()
        };
        if atlas
            .share_image(shared_key, large, &pixels, true)?
            .is_some()
        {
            assert!(atlas.changed_since_frame());
            atlas.clear_changes();
            atlas.remove(&make_image_key(4, 0));
            assert!(atlas.changed_since_frame());
        }
        Ok(())
    }

    fn create_atlas() -> MetalAtlas {
        let device = MTLCreateSystemDefaultDevice().expect("no Metal device available");
        let supports_shared_storage =
            cfg!(target_os = "ios") || device.supportsFamily(MTLGPUFamily::Apple1);
        MetalAtlas::new(device, supports_shared_storage)
    }

    fn make_image_key(image_id: usize, frame_index: usize) -> AtlasKey {
        AtlasKey::Image(gpui::RenderImageParams {
            image_id: gpui::ImageId(image_id),
            frame_index,
        })
    }

    fn insert_tile(atlas: &MetalAtlas, key: AtlasKey, size: Size<DevicePixels>) -> AtlasTile {
        atlas
            .get_or_insert_with(key, &mut || {
                let byte_count = (size.width.0 as usize) * (size.height.0 as usize) * 4;
                Ok(Some((size, Cow::Owned(vec![0u8; byte_count]))))
            })
            .expect("inserting atlas tile")
            .expect("retrieving inserted atlas tile")
    }
}
