use anyhow::{Context as _, Result};
use gpui::{
    AtlasBackend, AtlasChanges, AtlasPage, AtlasState, AtlasTextureId, AtlasTextureKind,
    AtlasTextureStorage, AtlasTile, Bounds, BufferRetention, DEFAULT_ATLAS_SIZE, DevicePixels,
    HALF_WIDTH_ATLAS_SIZE, INITIAL_NON_IMAGE_ATLAS_SIZE, MAX_IDLE_BUFFER_BYTES, Point, SharedAtlas,
    Size, SpareAtlasPool, atlas_texture_byte_size, is_dedicated_atlas_size, is_large_atlas_image,
    is_valid_atlas_tile_size, page_of_whole_tiles, validate_atlas_tile_upload,
};
#[cfg(not(target_family = "wasm"))]
use parking_lot::Mutex;
use std::sync::Arc;
#[cfg(not(target_family = "wasm"))]
use std::{
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};

use crate::{DeviceErrorState, WgpuContext};

const MAX_UPLOAD_BAND_BYTES: usize = 4 * 1024 * 1024;
const ROW_BYTES_ALIGNMENT: usize = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize;
const OPEN_SHELF_SLOTS: usize = 16;
// A fixed row pitch per shelf slot lets neighbouring tiles append without moving earlier pixels.
const MAX_SHELF_STRIP_PITCH: usize = 8 * ROW_BYTES_ALIGNMENT;
const MAX_SHELF_STRIP_HEIGHT: i32 = 128;
const MAX_SHELF_STAGING_BYTES: usize = 2 * 1024 * 1024;
const MAX_IMAGE_UPLOAD_BYTES: usize = 256 * 1024;
/// wgpu keeps the staging memory and destination textures of queued writes until the
/// next submit, and no frame is submitted while a window is hidden, so the atlas submits
/// past this much.
const MAX_STAGED_UPLOAD_BYTES: usize = 32 * 1024 * 1024;
/// A video releases the image of its last frame just before it adds the next one. An image
/// that is released this soon leaves its texture to the images that are added until the next
/// frame is drawn.
const SPARE_TEXTURE_FRAMES: u64 = 8;

#[cfg(not(target_family = "wasm"))]
#[derive(Default)]
struct ReclaimPollState {
    running: bool,
    pending: Option<Arc<AtomicBool>>,
    stopped: bool,
    threads: Vec<std::thread::JoinHandle<()>>,
}

pub struct WgpuAtlas {
    state: SharedAtlas<WgpuAtlasTextures>,
}

#[cfg(not(target_family = "wasm"))]
impl Drop for WgpuAtlas {
    fn drop(&mut self) {
        let threads = {
            let mut state = self.state.get_mut().backend.reclaim_poll.lock();
            state.stopped = true;
            std::mem::take(&mut state.threads)
        };
        for thread in &threads {
            thread.thread().unpark();
        }
        for thread in threads {
            if thread.join().is_err() {
                log::warn!("wgpu atlas reclaim thread panicked");
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WgpuAtlasMemoryStats {
    pub packed_bytes: usize,
    pub dedicated_bytes: usize,
    pub image_bytes: usize,
    /// Bytes written to the queue since the last frame or forced submit.
    pub pending_upload_bytes: usize,
    pub live_textures: usize,
    pub peak_bytes: usize,
    pub dropped_textures: u64,
}

impl WgpuAtlasMemoryStats {
    pub fn total_bytes(&self) -> usize {
        self.packed_bytes.saturating_add(self.dedicated_bytes)
    }
}

struct WgpuAtlasTextures {
    device_errors: Option<Arc<DeviceErrorState>>,
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    max_texture_size: u32,
    color_texture_format: wgpu::TextureFormat,
    storage: WgpuAtlasStorage,
    /// Dedicated textures of images that were released since the last frame.
    spare_textures: SpareAtlasPool<WgpuAtlasTexture>,
    frame: u64,
    image_strip: ImageUploadStrip,
    shelf_strips: ShelfUploadStaging,
    pending_upload_bytes: usize,
    pending_upload_padding_bytes: usize,
    /// Textures released while writes were queued, which may still be allocated.
    released_texture_bytes: usize,
    live_packed_bytes: usize,
    live_dedicated_bytes: usize,
    live_image_bytes: usize,
    live_textures: usize,
    peak_bytes: usize,
    dropped_textures: bool,
    /// The tiles that were written or cleared since the last frame.
    changes: AtlasChanges,
    dropped_texture_count: u64,
    #[cfg(not(target_family = "wasm"))]
    reclaim_poll: Arc<Mutex<ReclaimPollState>>,
}

pub struct WgpuTextureInfo {
    pub view: wgpu::TextureView,
    /// Distinguishes new textures that reuse an [`AtlasTextureId`].
    pub generation: u64,
}

impl WgpuAtlas {
    pub fn new(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        color_texture_format: wgpu::TextureFormat,
    ) -> Self {
        Self::new_with_errors(None, device, queue, color_texture_format)
    }

    fn new_with_errors(
        device_errors: Option<Arc<DeviceErrorState>>,
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        color_texture_format: wgpu::TextureFormat,
    ) -> Self {
        let max_texture_size = device.limits().max_texture_dimension_2d;
        WgpuAtlas {
            state: SharedAtlas::new(WgpuAtlasTextures {
                device_errors,
                device,
                queue,
                max_texture_size,
                color_texture_format,
                storage: WgpuAtlasStorage::default(),
                spare_textures: SpareAtlasPool::new(None),
                frame: 0,
                image_strip: ImageUploadStrip::default(),
                shelf_strips: ShelfUploadStaging::default(),
                pending_upload_bytes: 0,
                pending_upload_padding_bytes: 0,
                released_texture_bytes: 0,
                live_packed_bytes: 0,
                live_dedicated_bytes: 0,
                live_image_bytes: 0,
                live_textures: 0,
                peak_bytes: 0,
                dropped_textures: false,
                changes: AtlasChanges::default(),
                dropped_texture_count: 0,
                #[cfg(not(target_family = "wasm"))]
                reclaim_poll: Arc::new(Mutex::new(ReclaimPollState::default())),
            }),
        }
    }

    pub fn from_context(context: &WgpuContext) -> Self {
        Self::new_with_errors(
            Some(context.errors().clone()),
            context.device.clone(),
            context.queue.clone(),
            context.color_texture_format(),
        )
    }

    /// Call before submitting a frame, which also submits the queued tile uploads.
    pub fn before_frame(&self) {
        let textures = &mut self.state.borrow_mut().backend;
        textures.flush_strips();
        textures.reset_queued_bytes();
        textures.shrink_staging_buffers();
        textures.changes = AtlasChanges::default();
        textures.spare_textures.clear();
        textures.frame += 1;
    }

    /// Takes the tiles that were written or cleared since the last frame.
    pub(crate) fn take_changes(&self) -> AtlasChanges {
        std::mem::take(&mut self.state.borrow_mut().backend.changes)
    }

    /// Whether the next frame is needed even if its scene is the same: a tile was written, or
    /// dropped textures wait to be released.
    pub fn changed_since_frame(&self) -> bool {
        let textures = &self.state.borrow().backend;
        !textures.changes.is_empty() || textures.dropped_textures
    }

    pub fn take_dropped_textures(&self) -> bool {
        std::mem::take(&mut self.state.borrow_mut().backend.dropped_textures)
    }

    pub fn memory_stats(&self) -> WgpuAtlasMemoryStats {
        let backend = &self.state.borrow().backend;
        WgpuAtlasMemoryStats {
            packed_bytes: backend.live_packed_bytes,
            dedicated_bytes: backend.live_dedicated_bytes,
            image_bytes: backend.live_image_bytes,
            pending_upload_bytes: backend.pending_upload_bytes,
            live_textures: backend.live_textures,
            peak_bytes: backend.peak_bytes,
            dropped_textures: backend.dropped_texture_count,
        }
    }

    #[cfg(not(target_family = "wasm"))]
    pub fn schedule_reclaim_poll(&self) {
        let (device, queue, reclaim_poll) = {
            let state = self.state.borrow();
            (
                Arc::clone(&state.backend.device),
                Arc::clone(&state.backend.queue),
                Arc::clone(&state.backend.reclaim_poll),
            )
        };
        Self::schedule_reclaim_poll_with(device, queue, reclaim_poll);
    }

    #[cfg(not(target_family = "wasm"))]
    fn schedule_reclaim_poll_with(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        reclaim_poll: Arc<Mutex<ReclaimPollState>>,
    ) {
        let done = Arc::new(AtomicBool::new(false));
        queue.on_submitted_work_done({
            let done = Arc::clone(&done);
            move || {
                done.store(true, Ordering::Release);
            }
        });

        let mut state = reclaim_poll.lock();
        if state.stopped {
            return;
        }
        state.pending = Some(done);
        if state.running {
            return;
        }
        state.running = true;
        drop(state);

        match std::thread::Builder::new()
            .name("wgpu-atlas-reclaim".to_owned())
            .spawn({
                let reclaim_poll = Arc::clone(&reclaim_poll);
                move || {
                    loop {
                        let mut target_done = {
                            let mut state = reclaim_poll.lock();
                            if state.stopped {
                                state.running = false;
                                break;
                            }
                            let Some(done) = state.pending.take() else {
                                state.running = false;
                                break;
                            };
                            done
                        };
                        let mut delay_ms = 16u64;
                        loop {
                            if target_done.load(Ordering::Acquire) {
                                break;
                            }
                            std::thread::park_timeout(Duration::from_millis(delay_ms));
                            {
                                let mut state = reclaim_poll.lock();
                                if state.stopped {
                                    state.running = false;
                                    return;
                                }
                            }
                            match device.poll(wgpu::PollType::Poll) {
                                Ok(wgpu::PollStatus::QueueEmpty) => break,
                                Ok(_) => {
                                    if target_done.load(Ordering::Acquire) {
                                        break;
                                    }
                                    let mut state = reclaim_poll.lock();
                                    if state.stopped {
                                        state.running = false;
                                        return;
                                    }
                                    if let Some(newer_done) = state.pending.take() {
                                        target_done = newer_done;
                                        delay_ms = 16;
                                    } else {
                                        delay_ms = (delay_ms * 2).min(250);
                                    }
                                }
                                Err(error) => {
                                    log::debug!("wgpu atlas reclaim poll stopped: {error}");
                                    reclaim_poll.lock().running = false;
                                    return;
                                }
                            }
                        }
                    }
                }
            }) {
            Ok(thread) => {
                let mut state = reclaim_poll.lock();
                state.threads.retain(|thread| !thread.is_finished());
                state.threads.push(thread);
            }
            Err(error) => {
                log::warn!("failed to spawn wgpu atlas reclaim thread: {error}");
                reclaim_poll.lock().running = false;
            }
        }
    }

    pub(crate) fn texture_generation(&self, id: AtlasTextureId) -> Option<u64> {
        Some(self.state.borrow().backend.storage.get(id)?.page.generation)
    }

    /// Returns the view backing `id`, or `None` once every tile in it has been
    /// removed. A scene can still reference such a texture when a cached view
    /// replays a paint from before the image was dropped, so callers must skip
    /// those sprites rather than assume the texture exists.
    pub fn get_texture_info(&self, id: AtlasTextureId) -> Option<WgpuTextureInfo> {
        let mut state = self.state.borrow_mut();
        state.backend.flush_strips();
        let texture = state.backend.storage.get(id)?;
        Some(WgpuTextureInfo {
            view: texture.view.clone(),
            generation: texture.page.generation,
        })
    }

    /// Clears all cached textures and tiles, forcing them to be recreated.
    /// Use this for incremental recovery when the device is still valid.
    pub fn clear(&self) {
        self.state.borrow_mut().clear(|textures| {
            textures.dropped_textures |= textures.storage.has_live_textures();
            textures.reset_storage();
        });
    }

    /// Handles device lost by clearing all textures and cached tiles.
    /// The atlas will lazily recreate textures as needed on subsequent frames.
    pub fn handle_device_lost(&self, context: &WgpuContext) {
        self.state.borrow_mut().clear(|textures| {
            textures.device_errors = Some(context.errors().clone());
            textures.device = context.device.clone();
            textures.queue = context.queue.clone();
            textures.max_texture_size = textures.device.limits().max_texture_dimension_2d;
            textures.color_texture_format = context.color_texture_format();
            textures.reset_storage();
            textures.dropped_textures = false;
            #[cfg(not(target_family = "wasm"))]
            {
                let threads = {
                    let mut state = textures.reclaim_poll.lock();
                    state.stopped = true;
                    std::mem::take(&mut state.threads)
                };
                for thread in &threads {
                    thread.thread().unpark();
                }
                textures.reclaim_poll = Arc::new(Mutex::new(ReclaimPollState {
                    threads,
                    ..Default::default()
                }));
            }
        });
    }

    fn remove_tiles(&self, label: &str, remove: impl FnOnce(&mut AtlasState<WgpuAtlasTextures>)) {
        if self.state.borrow().backend.device_lost() {
            return;
        }
        #[cfg(not(target_family = "wasm"))]
        let reclaim_targets = {
            let mut state = self.state.borrow_mut();
            let dropped_before = state.backend.dropped_texture_count;
            remove(&mut state);
            (state.backend.dropped_texture_count != dropped_before).then(|| {
                (
                    Arc::clone(&state.backend.device),
                    Arc::clone(&state.backend.queue),
                    Arc::clone(&state.backend.reclaim_poll),
                )
            })
        };
        #[cfg(target_family = "wasm")]
        {
            let _ = label;
            remove(&mut self.state.borrow_mut());
        }
        #[cfg(not(target_family = "wasm"))]
        if let Some((device, queue, reclaim_poll)) = reclaim_targets {
            match device.poll(wgpu::PollType::Poll) {
                Ok(wgpu::PollStatus::QueueEmpty) => {}
                Ok(_) => Self::schedule_reclaim_poll_with(device, queue, reclaim_poll),
                Err(error) => log::debug!("wgpu atlas {label} poll skipped: {error}"),
            }
        }
    }
}

gpui::delegate_platform_atlas!(
    WgpuAtlas,
    state,
    remove: |this, key| this.remove_tiles("remove", |state| state.remove(key)),
    remove_where: |this, predicate| this.remove_tiles("remove_where", |state| state.remove_where(predicate)),
);

impl AtlasBackend for WgpuAtlasTextures {
    fn max_texture_dimension(&self) -> DevicePixels {
        DevicePixels(self.max_texture_size as i32)
    }

    fn is_available(&self) -> bool {
        !self.device_lost()
    }

    fn insert(
        &mut self,
        kind: AtlasTextureKind,
        is_image: bool,
        size: Size<DevicePixels>,
        bytes: &[u8],
    ) -> Result<AtlasTile> {
        let required = validate_atlas_tile_upload(kind, size, bytes)?;
        let bytes_per_pixel = kind.bytes_per_pixel();
        let (tile, shelf_height) = self
            .allocate(size, kind, is_image)
            .context("failed to allocate")?;
        let pixels = &bytes[..required];
        let mut rgba = Vec::new();
        if required <= MAX_UPLOAD_BAND_BYTES
            || self.color_texture_format != wgpu::TextureFormat::Rgba8Unorm
            || kind == AtlasTextureKind::Monochrome
        {
            self.upload_texture(
                tile.texture_id,
                tile.bounds,
                shelf_height,
                pixels,
                &mut rgba,
            );
        } else {
            for (bounds, band) in upload_bands(tile.bounds, bytes_per_pixel, pixels) {
                self.upload_texture(tile.texture_id, bounds, bounds.size.height, band, &mut rgba);
            }
        }
        Ok(tile)
    }

    fn remove(&mut self, tile: AtlasTile) {
        let id = tile.texture_id;
        let Some(texture) = self.storage.get_mut(id) else {
            return;
        };
        texture.page.deallocate(tile.tile_id);
        if !texture.page.is_unreferenced() {
            return;
        }
        let Some(texture) = self.storage.remove_slot(id) else {
            return;
        };
        if let Some(bounds) = self.image_strip.discard(id) {
            let image_bytes = atlas_texture_byte_size(id.kind, bounds.size);
            self.pending_upload_bytes = self.pending_upload_bytes.saturating_sub(image_bytes);
            self.pending_upload_padding_bytes = self
                .pending_upload_padding_bytes
                .saturating_sub(texture.upload_padding_bytes(bounds.size));
        }
        let (discarded_bytes, discarded_padding) = self.shelf_strips.discard(id);
        self.pending_upload_bytes = self.pending_upload_bytes.saturating_sub(discarded_bytes);
        self.pending_upload_padding_bytes = self
            .pending_upload_padding_bytes
            .saturating_sub(discarded_padding);
        if texture.page.dedicated {
            self.live_dedicated_bytes = self.live_dedicated_bytes.saturating_sub(texture.byte_size);
        } else {
            self.live_packed_bytes = self.live_packed_bytes.saturating_sub(texture.byte_size);
        }
        if texture.page.is_image {
            self.live_image_bytes = self.live_image_bytes.saturating_sub(texture.byte_size);
        }
        self.live_textures = self.live_textures.saturating_sub(1);
        self.changes.add_texture(id);
        self.dropped_textures = true;
        self.dropped_texture_count = self.dropped_texture_count.wrapping_add(1);
        if self.pending_upload_bytes > 0 {
            self.released_texture_bytes = self
                .released_texture_bytes
                .saturating_add(texture.byte_size);
            if self.upload_limit_reached() {
                self.submit_uploads();
            }
        }
        if texture.page.is_large_image() && self.frame - texture.created_in <= SPARE_TEXTURE_FRAMES
        {
            self.spare_textures
                .push(texture.page.size(), texture.byte_size, texture);
        }
    }

    fn texture_bytes(&self, texture_id: AtlasTextureId) -> usize {
        self.storage
            .get(texture_id)
            .map_or(0, |texture| texture.byte_size)
    }

    fn release_spare_textures(&mut self) {
        self.spare_textures.clear();
    }
}

impl WgpuAtlasTextures {
    fn device_lost(&self) -> bool {
        self.device_errors
            .as_ref()
            .is_some_and(|errors| errors.device_lost())
    }

    fn reset_storage(&mut self) {
        self.storage.clear();
        self.spare_textures.clear();
        self.reset_queued_bytes();
        self.reset_staging_retention();
        self.live_packed_bytes = 0;
        self.live_dedicated_bytes = 0;
        self.live_image_bytes = 0;
        self.live_textures = 0;
        self.changes = AtlasChanges::Everything;
    }

    fn max_atlas_size(&self) -> Size<DevicePixels> {
        let side = DevicePixels(self.max_texture_size as i32);
        Size::new(side, side)
    }

    fn allocate(
        &mut self,
        size: Size<DevicePixels>,
        texture_kind: AtlasTextureKind,
        is_image: bool,
    ) -> Option<(AtlasTile, DevicePixels)> {
        if !is_valid_atlas_tile_size(size, self.max_atlas_size()) {
            return None;
        }
        let dedicated = is_dedicated_atlas_size(size);
        if !dedicated {
            let textures = &mut self.storage[texture_kind];

            if let Some(allocated) = textures
                .iter_mut()
                .rev()
                .filter(|texture| texture.page.can_pack(is_image))
                .find_map(|texture| texture.page.allocate_with_shelf_height(size))
            {
                return Some(allocated);
            }
        }

        let texture = self.push_texture(size, texture_kind, dedicated, is_image)?;
        texture.page.allocate_with_shelf_height(size)
    }

    fn packed_page_size(
        &self,
        kind: AtlasTextureKind,
        is_image: bool,
        tile_size: Size<DevicePixels>,
    ) -> Size<DevicePixels> {
        let tile_width = tile_size.width;
        let mut pages = self.storage[kind]
            .iter()
            .filter(|texture| texture.page.can_pack(is_image));
        if !is_image && pages.next().is_none() {
            return INITIAL_NON_IMAGE_ATLAS_SIZE;
        }
        if is_image && (33..=48).contains(&tile_width.0) {
            let first = pages.next();
            if pages.next().is_some() {
                return DEFAULT_ATLAS_SIZE;
            }
            let full_width = DEFAULT_ATLAS_SIZE.width.0;
            let width = match first.map(|page| page.page.size().width.0) {
                Some(used) if full_width - used >= tile_width.0 => full_width - used,
                _ => full_width / 4,
            };
            return Size {
                width: DevicePixels(width),
                ..DEFAULT_ATLAS_SIZE
            };
        }
        let shelf_alignment = if tile_width.0 < 128 { 16 } else { 32 };
        if is_image
            && tile_width.0 >= 16
            && tile_width.0 % shelf_alignment == 0
            && DEFAULT_ATLAS_SIZE.width.0 / tile_width.0 % 2 == 0
            && pages.nth(1).is_none()
        {
            return HALF_WIDTH_ATLAS_SIZE;
        }
        if is_image
            && self.storage[kind].iter().any(|texture| {
                texture.page.is_image && texture.page.uniform_tile_size() == Some(tile_size)
            })
        {
            // Images of this size alone have filled a page, as in a grid of thumbnails.
            return page_of_whole_tiles(tile_size, true);
        }
        DEFAULT_ATLAS_SIZE
    }

    fn push_texture(
        &mut self,
        min_size: Size<DevicePixels>,
        kind: AtlasTextureKind,
        dedicated: bool,
        is_image: bool,
    ) -> Option<&mut WgpuAtlasTexture> {
        let max_atlas_size = self.max_atlas_size();
        let size = if dedicated {
            min_size.min(&max_atlas_size)
        } else {
            self.packed_page_size(kind, is_image, min_size)
                .min(&max_atlas_size)
        };
        let format = match kind {
            AtlasTextureKind::Monochrome => wgpu::TextureFormat::R8Unorm,
            AtlasTextureKind::Subpixel | AtlasTextureKind::Polychrome => self.color_texture_format,
        };
        let byte_size = atlas_texture_byte_size(kind, size);

        let spare = is_large_atlas_image(kind, is_image, min_size)
            .then(|| {
                self.spare_textures
                    .take_where(size, |spare| spare.format == format)
                    .map(|spare| spare.texture)
            })
            .flatten();
        let texture = match spare {
            Some(texture) => texture,
            None => self.create_texture(size, format)?,
        };
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

        let page = self
            .storage
            .new_page(kind, size, dedicated, is_image, is_image && !dedicated);
        let atlas_texture = WgpuAtlasTexture {
            page,
            created_in: self.frame,
            byte_size,
            format,
            texture,
            view,
        };

        if dedicated {
            self.live_dedicated_bytes = self.live_dedicated_bytes.saturating_add(byte_size);
        } else {
            self.live_packed_bytes = self.live_packed_bytes.saturating_add(byte_size);
        }
        if is_image {
            self.live_image_bytes = self.live_image_bytes.saturating_add(byte_size);
        }
        self.live_textures = self.live_textures.saturating_add(1);
        let total = self
            .live_packed_bytes
            .saturating_add(self.live_dedicated_bytes);
        if total > self.peak_bytes {
            self.peak_bytes = total;
        }

        Some(self.storage[kind].insert_at_next_index(atlas_texture))
    }

    fn create_texture(
        &self,
        size: Size<DevicePixels>,
        format: wgpu::TextureFormat,
    ) -> Option<wgpu::Texture> {
        // Without memory for it, a texture is invalid, and so is every frame that uses it. In a
        // browser, that isn't known yet when this function returns.
        #[cfg(not(target_family = "wasm"))]
        let errors = [
            wgpu::ErrorFilter::OutOfMemory,
            wgpu::ErrorFilter::Validation,
        ]
        .map(|filter| self.device.push_error_scope(filter));
        let usage = if cfg!(test) {
            wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC
        } else {
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST
        };

        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("atlas"),
            size: wgpu::Extent3d {
                width: size.width.0 as u32,
                height: size.height.0 as u32,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        #[cfg(not(target_family = "wasm"))]
        {
            let [out_of_memory, validation] = errors;
            let error =
                gpui::block_on(async { validation.pop().await.or(out_of_memory.pop().await) });
            if let Some(error) = error {
                log::error!("no texture of {size:?} for the atlas: {error}");
                return None;
            }
        }
        Some(texture)
    }

    fn upload_texture(
        &mut self,
        id: AtlasTextureId,
        bounds: Bounds<DevicePixels>,
        shelf_height: DevicePixels,
        bytes: &[u8],
        rgba: &mut Vec<[u8; 4]>,
    ) {
        let Some(texture) = self.storage.get(id) else {
            return;
        };
        let padding_bytes = texture.upload_padding_bytes(bounds.size);
        let format = texture.format;
        let pixel_bytes = id.kind.bytes_per_pixel();
        let texture_width = texture.page.size().width.0 as usize;
        let dedicated = texture.page.dedicated;
        let is_image = texture.page.is_image;
        let row_bytes = bounds.size.width.0 as usize * pixel_bytes;
        let height = bounds.size.height.0 as usize;
        let can_batch = !dedicated && bytes.len() == row_bytes * height;
        if can_batch && is_image && pixel_bytes == 4 && bytes.len() <= MAX_IMAGE_UPLOAD_BYTES / 2 {
            let strip = &mut self.image_strip;
            if let Some((target, region)) = &mut strip.region
                && *target == id
                && region.left() == bounds.left()
                && region.size.width == bounds.size.width
                && region.bottom() == bounds.top()
                && strip.pixels.as_flattened().len() + bytes.len() <= MAX_IMAGE_UPLOAD_BYTES
            {
                region.size.height += bounds.size.height;
            } else {
                strip.flush(&self.storage, &self.queue);
                strip.region = Some((id, bounds));
            }
            if format == wgpu::TextureFormat::Rgba8Unorm {
                strip.pixels.extend(rgba_pixels(bytes));
            } else {
                strip.pixels.extend_from_slice(bytes.as_chunks::<4>().0);
            }
            strip.record_peak();
            self.pending_upload_padding_bytes = self
                .pending_upload_padding_bytes
                .saturating_add(padding_bytes);
        } else if can_batch
            && !is_image
            && shelf_height.0 > 0
            && shelf_height.0 <= MAX_SHELF_STRIP_HEIGHT
            && bounds.size.height <= shelf_height
            && row_bytes <= shelf_strip_pitch(texture_width, pixel_bytes) / 2
        {
            let pitch = shelf_strip_pitch(texture_width, pixel_bytes);
            self.shelf_strips.stage(
                id,
                bounds,
                shelf_height,
                pixel_bytes,
                pitch,
                format,
                bytes,
                &self.storage,
                &self.queue,
                &mut self.pending_upload_padding_bytes,
            );
        } else {
            self.image_strip
                .flush_if_target(id, &self.storage, &self.queue);
            self.shelf_strips
                .flush_if_target(id, &self.storage, &self.queue);
            let data = swizzle_upload_data(bytes, format, rgba);
            if let Some(texture) = self.storage.get(id) {
                texture.write_texture(&self.queue, bounds, data, row_bytes);
            }
            self.pending_upload_padding_bytes = self
                .pending_upload_padding_bytes
                .saturating_add(padding_bytes);
        }
        self.changes.add(id, bounds);
        self.pending_upload_bytes = self.pending_upload_bytes.saturating_add(bytes.len());
        if self.upload_limit_reached() {
            *rgba = Vec::new();
            self.submit_uploads();
        }
    }

    fn flush_strips(&mut self) {
        self.image_strip.flush(&self.storage, &self.queue);
        self.shelf_strips.flush_all(&self.storage, &self.queue);
    }

    fn upload_limit_reached(&self) -> bool {
        self.pending_upload_bytes
            .saturating_add(self.pending_upload_padding_bytes)
            .saturating_add(self.released_texture_bytes)
            >= MAX_STAGED_UPLOAD_BYTES
    }

    fn submit_uploads(&mut self) {
        self.flush_strips();
        self.queue.submit([]);
        self.reset_queued_bytes();
    }

    fn reset_queued_bytes(&mut self) {
        self.image_strip.clear();
        self.shelf_strips.clear();
        self.pending_upload_bytes = 0;
        self.pending_upload_padding_bytes = 0;
        self.released_texture_bytes = 0;
    }

    fn shrink_staging_buffers(&mut self) {
        self.image_strip.finish_frame();
        self.shelf_strips.finish_frame();
    }

    fn reset_staging_retention(&mut self) {
        self.image_strip.reset_retention();
        self.shelf_strips.reset_retention();
    }
}

fn shelf_strip_pitch(texture_width: usize, pixel_bytes: usize) -> usize {
    texture_width
        .saturating_mul(pixel_bytes)
        .next_multiple_of(ROW_BYTES_ALIGNMENT)
        .clamp(ROW_BYTES_ALIGNMENT, MAX_SHELF_STRIP_PITCH)
}

fn shelf_staged_padding_bytes(
    width: DevicePixels,
    height: DevicePixels,
    pixel_bytes: usize,
    uploaded_bytes: usize,
) -> usize {
    let row_bytes = (width.0 as usize).saturating_mul(pixel_bytes);
    let aligned_row = row_bytes.next_multiple_of(ROW_BYTES_ALIGNMENT);
    let total_staged = aligned_row.saturating_mul(height.0 as usize);
    total_staged.saturating_sub(uploaded_bytes)
}

fn write_shelf_tile_rows(
    slot_bytes: &mut [u8],
    pitch: usize,
    offset: usize,
    row_bytes: usize,
    bytes: &[u8],
    format: wgpu::TextureFormat,
) {
    if format == wgpu::TextureFormat::Rgba8Unorm {
        for (dst_row, src_row) in slot_bytes
            .chunks_exact_mut(pitch)
            .zip(bytes.chunks_exact(row_bytes))
        {
            for (dst_pixel, &[b, g, r, a]) in dst_row[offset..offset + row_bytes]
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(src_row.as_chunks::<4>().0)
            {
                *dst_pixel = [r, g, b, a];
            }
        }
    } else {
        for (dst_row, src_row) in slot_bytes
            .chunks_exact_mut(pitch)
            .zip(bytes.chunks_exact(row_bytes))
        {
            dst_row[offset..offset + row_bytes].copy_from_slice(src_row);
        }
    }
}

fn rounded_shrink_target(target_bytes: usize, capacity_bytes: usize) -> Option<usize> {
    let target = target_bytes
        .checked_next_power_of_two()
        .unwrap_or(usize::MAX)
        .max(MAX_IDLE_BUFFER_BYTES);
    (target < capacity_bytes).then_some(target)
}

#[derive(Default)]
struct ImageUploadStrip {
    region: Option<(AtlasTextureId, Bounds<DevicePixels>)>,
    pixels: Vec<[u8; 4]>,
    frame_peak_bytes: usize,
    retention: BufferRetention,
}

impl ImageUploadStrip {
    fn bytes(&self) -> &[u8] {
        self.pixels.as_flattened()
    }

    fn capacity_bytes(&self) -> usize {
        self.pixels.capacity().saturating_mul(size_of::<[u8; 4]>())
    }

    fn record_peak(&mut self) {
        self.frame_peak_bytes = self.frame_peak_bytes.max(self.bytes().len());
    }

    fn discard(&mut self, id: AtlasTextureId) -> Option<Bounds<DevicePixels>> {
        let (_, bounds) = self.region.filter(|(target, _)| *target == id)?;
        self.clear();
        Some(bounds)
    }

    fn flush_if_target(
        &mut self,
        id: AtlasTextureId,
        storage: &WgpuAtlasStorage,
        queue: &wgpu::Queue,
    ) {
        if self.region.is_some_and(|(target, _)| target == id) {
            self.flush(storage, queue);
        }
    }

    fn flush(&mut self, storage: &WgpuAtlasStorage, queue: &wgpu::Queue) {
        if let Some((id, bounds)) = self.region {
            if let Some(texture) = storage.get(id) {
                let bytes = self.bytes();
                let pitch = bytes.len() / bounds.size.height.0 as usize;
                texture.write_texture(queue, bounds, bytes, pitch);
            }
            self.clear();
        }
    }

    fn clear(&mut self) {
        self.region = None;
        self.pixels.clear();
    }

    fn finish_frame(&mut self) {
        debug_assert!(self.region.is_none() && self.pixels.is_empty());
        let frame_peak = std::mem::take(&mut self.frame_peak_bytes);
        let capacity_bytes = self.capacity_bytes();
        if let Some(target_bytes) =
            self.retention
                .shrink_target(frame_peak, capacity_bytes, MAX_IDLE_BUFFER_BYTES)
        {
            if target_bytes == 0 {
                self.pixels = Vec::new();
            } else if let Some(target) = rounded_shrink_target(target_bytes, capacity_bytes) {
                self.pixels = Vec::with_capacity(target / size_of::<[u8; 4]>());
            }
        }
    }

    fn reset_retention(&mut self) {
        self.frame_peak_bytes = 0;
        self.retention.reset();
    }
}

#[derive(Clone, Copy, Debug)]
struct ActiveShelfStrip {
    texture_id: AtlasTextureId,
    origin: Point<DevicePixels>,
    width: DevicePixels,
    height: DevicePixels,
    shelf_height: DevicePixels,
    pixel_bytes: usize,
    pitch: usize,
    uploaded_bytes: usize,
    padding_bytes: usize,
    last_used_tick: u64,
}

impl ActiveShelfStrip {
    fn bounds(&self) -> Bounds<DevicePixels> {
        Bounds {
            origin: self.origin,
            size: Size {
                width: self.width,
                height: self.height,
            },
        }
    }

    fn overlaps_shelf_box(
        &self,
        texture_id: AtlasTextureId,
        bounds: Bounds<DevicePixels>,
        shelf_height: DevicePixels,
    ) -> bool {
        self.texture_id == texture_id
            && self.origin.x < bounds.right()
            && bounds.left() < self.origin.x + self.width
            && self.origin.y < bounds.origin.y + shelf_height
            && bounds.origin.y < self.origin.y + self.shelf_height
    }

    fn follows_on_same_shelf(
        &self,
        texture_id: AtlasTextureId,
        bounds: Bounds<DevicePixels>,
        shelf_height: DevicePixels,
    ) -> bool {
        self.texture_id == texture_id
            && self.origin.y == bounds.origin.y
            && self.shelf_height == shelf_height
            && self.origin.x + self.width == bounds.origin.x
    }

    fn can_append(
        &self,
        texture_id: AtlasTextureId,
        bounds: Bounds<DevicePixels>,
        shelf_height: DevicePixels,
        row_bytes: usize,
    ) -> bool {
        self.follows_on_same_shelf(texture_id, bounds, shelf_height)
            && (self.width.0 as usize)
                .saturating_mul(self.pixel_bytes)
                .saturating_add(row_bytes)
                <= self.pitch
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct ShelfStripSlot {
    active: Option<ActiveShelfStrip>,
    buffer_offset: usize,
    reserved_len: usize,
}

struct ShelfUploadStaging {
    slots: [ShelfStripSlot; OPEN_SHELF_SLOTS],
    bytes: Vec<u8>,
    used_len: usize,
    frame_peak_bytes: usize,
    retention: BufferRetention,
    tick: u64,
}

impl Default for ShelfUploadStaging {
    fn default() -> Self {
        Self {
            slots: [ShelfStripSlot::default(); OPEN_SHELF_SLOTS],
            bytes: Vec::new(),
            used_len: 0,
            frame_peak_bytes: 0,
            retention: BufferRetention::default(),
            tick: 0,
        }
    }
}

impl ShelfUploadStaging {
    #[expect(clippy::too_many_arguments)]
    fn stage(
        &mut self,
        id: AtlasTextureId,
        bounds: Bounds<DevicePixels>,
        shelf_height: DevicePixels,
        pixel_bytes: usize,
        pitch: usize,
        format: wgpu::TextureFormat,
        bytes: &[u8],
        storage: &WgpuAtlasStorage,
        queue: &wgpu::Queue,
        pending_upload_padding_bytes: &mut usize,
    ) {
        for slot_index in 0..OPEN_SHELF_SLOTS {
            if self.slots[slot_index]
                .active
                .is_some_and(|active| active.overlaps_shelf_box(id, bounds, shelf_height))
            {
                self.flush_slot(slot_index, storage, queue);
            }
        }

        let row_bytes = (bounds.size.width.0 as usize).saturating_mul(pixel_bytes);
        let tile_height = bounds.size.height.0 as usize;
        self.tick = self.tick.wrapping_add(1);
        let tick = self.tick;

        if let Some(slot_index) = self.slots.iter().position(|slot| {
            slot.active
                .is_some_and(|active| active.can_append(id, bounds, shelf_height, row_bytes))
        }) {
            let slot = &mut self.slots[slot_index];
            let mut active = slot.active.expect("matched active shelf slot");
            let old_padding = active.padding_bytes;
            let offset = (active.width.0 as usize).saturating_mul(pixel_bytes);
            let old_height = active.height.0 as usize;
            let slot_bytes =
                &mut self.bytes[slot.buffer_offset..slot.buffer_offset + slot.reserved_len];

            if tile_height > old_height {
                for row_index in old_height..tile_height {
                    let row_start = row_index * active.pitch;
                    slot_bytes[row_start..row_start + offset].fill(0);
                }
            }
            write_shelf_tile_rows(slot_bytes, active.pitch, offset, row_bytes, bytes, format);
            if tile_height < old_height {
                for row_index in tile_height..old_height {
                    let row_start = row_index * active.pitch + offset;
                    slot_bytes[row_start..row_start + row_bytes].fill(0);
                }
            }

            active.width += bounds.size.width;
            if bounds.size.height > active.height {
                active.height = bounds.size.height;
            }
            active.uploaded_bytes = active.uploaded_bytes.saturating_add(bytes.len());
            active.padding_bytes = shelf_staged_padding_bytes(
                active.width,
                active.height,
                pixel_bytes,
                active.uploaded_bytes,
            );
            active.last_used_tick = tick;
            slot.active = Some(active);

            *pending_upload_padding_bytes = pending_upload_padding_bytes
                .saturating_sub(old_padding)
                .saturating_add(active.padding_bytes);
            return;
        }

        let needed_len = (shelf_height.0 as usize).saturating_mul(pitch);
        let slot_index = if let Some(predecessor_index) = self.slots.iter().position(|slot| {
            slot.active
                .is_some_and(|active| active.follows_on_same_shelf(id, bounds, shelf_height))
        }) {
            self.flush_slot(predecessor_index, storage, queue);
            predecessor_index
        } else {
            self.acquire_free_slot(needed_len, storage, queue)
        };

        let slot_index = self.reserve_slot_buffer(slot_index, needed_len, storage, queue);
        let slot = &mut self.slots[slot_index];
        let slot_bytes =
            &mut self.bytes[slot.buffer_offset..slot.buffer_offset + slot.reserved_len];
        write_shelf_tile_rows(slot_bytes, pitch, 0, row_bytes, bytes, format);

        let padding_bytes = shelf_staged_padding_bytes(
            bounds.size.width,
            bounds.size.height,
            pixel_bytes,
            bytes.len(),
        );
        slot.active = Some(ActiveShelfStrip {
            texture_id: id,
            origin: bounds.origin,
            width: bounds.size.width,
            height: bounds.size.height,
            shelf_height,
            pixel_bytes,
            pitch,
            uploaded_bytes: bytes.len(),
            padding_bytes,
            last_used_tick: tick,
        });
        *pending_upload_padding_bytes = pending_upload_padding_bytes.saturating_add(padding_bytes);
    }

    fn acquire_free_slot(
        &mut self,
        needed_len: usize,
        storage: &WgpuAtlasStorage,
        queue: &wgpu::Queue,
    ) -> usize {
        if let Some((best_index, _)) = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, slot)| slot.active.is_none() && slot.reserved_len >= needed_len)
            .min_by_key(|(_, slot)| slot.reserved_len)
        {
            return best_index;
        }
        if let Some(tail_index) = self.slots.iter().position(|slot| {
            slot.active.is_none()
                && slot.reserved_len > 0
                && slot.buffer_offset + slot.reserved_len == self.used_len
        }) {
            return tail_index;
        }
        if let Some(empty_index) = self
            .slots
            .iter()
            .position(|slot| slot.active.is_none() && slot.reserved_len == 0)
        {
            return empty_index;
        }
        if let Some(free_index) = self.slots.iter().position(|slot| slot.active.is_none()) {
            return free_index;
        }
        let victim_index = self
            .slots
            .iter()
            .enumerate()
            .min_by_key(|(_, slot)| slot.active.map_or(0, |active| active.last_used_tick))
            .map_or(0, |(index, _)| index);
        self.flush_slot(victim_index, storage, queue);
        victim_index
    }

    fn reserve_slot_buffer(
        &mut self,
        mut slot_index: usize,
        needed_len: usize,
        storage: &WgpuAtlasStorage,
        queue: &wgpu::Queue,
    ) -> usize {
        if self.slots[slot_index].reserved_len >= needed_len {
            return slot_index;
        }

        let is_tail = self.slots[slot_index].reserved_len > 0
            && self.slots[slot_index].buffer_offset + self.slots[slot_index].reserved_len
                == self.used_len;
        if is_tail {
            let new_used = self.slots[slot_index].buffer_offset + needed_len;
            if new_used <= MAX_SHELF_STAGING_BYTES || !self.has_active_slots() {
                if self.bytes.len() < new_used {
                    self.bytes.resize(new_used, 0);
                }
                self.used_len = new_used;
                self.frame_peak_bytes = self.frame_peak_bytes.max(new_used);
                self.slots[slot_index].reserved_len = needed_len;
                return slot_index;
            }
        }

        if self.used_len > 0 && self.used_len + needed_len > MAX_SHELF_STAGING_BYTES {
            self.flush_all(storage, queue);
            self.clear();
            slot_index = 0;
        }

        let offset = self.used_len;
        let new_used = offset + needed_len;
        if self.bytes.len() < new_used {
            self.bytes.resize(new_used, 0);
        }
        self.used_len = new_used;
        self.frame_peak_bytes = self.frame_peak_bytes.max(new_used);
        self.slots[slot_index].buffer_offset = offset;
        self.slots[slot_index].reserved_len = needed_len;
        slot_index
    }

    fn has_active_slots(&self) -> bool {
        self.slots.iter().any(|slot| slot.active.is_some())
    }

    fn discard(&mut self, id: AtlasTextureId) -> (usize, usize) {
        let mut uploaded = 0usize;
        let mut padding = 0usize;
        for slot in &mut self.slots {
            if let Some(active) = slot.active
                && active.texture_id == id
            {
                uploaded = uploaded.saturating_add(active.uploaded_bytes);
                padding = padding.saturating_add(active.padding_bytes);
                slot.active = None;
            }
        }
        (uploaded, padding)
    }

    fn flush_if_target(
        &mut self,
        id: AtlasTextureId,
        storage: &WgpuAtlasStorage,
        queue: &wgpu::Queue,
    ) {
        for slot_index in 0..OPEN_SHELF_SLOTS {
            if self.slots[slot_index]
                .active
                .is_some_and(|active| active.texture_id == id)
            {
                self.flush_slot(slot_index, storage, queue);
            }
        }
    }

    fn flush_all(&mut self, storage: &WgpuAtlasStorage, queue: &wgpu::Queue) {
        for slot_index in 0..OPEN_SHELF_SLOTS {
            if self.slots[slot_index].active.is_some() {
                self.flush_slot(slot_index, storage, queue);
            }
        }
    }

    fn flush_slot(&mut self, slot_index: usize, storage: &WgpuAtlasStorage, queue: &wgpu::Queue) {
        let Some(active) = self.slots[slot_index].active.take() else {
            return;
        };
        let Some(texture) = storage.get(active.texture_id) else {
            return;
        };
        let height = active.height.0 as usize;
        let width_bytes = (active.width.0 as usize).saturating_mul(active.pixel_bytes);
        if height == 0 || width_bytes == 0 {
            return;
        }
        let copy_len = (height - 1) * active.pitch + width_bytes;
        let start = self.slots[slot_index].buffer_offset;
        let data = &self.bytes[start..start + copy_len];
        texture.write_texture(queue, active.bounds(), data, active.pitch);
    }

    fn clear(&mut self) {
        self.slots = [ShelfStripSlot::default(); OPEN_SHELF_SLOTS];
        self.used_len = 0;
    }

    fn finish_frame(&mut self) {
        debug_assert!(!self.has_active_slots() && self.used_len == 0);
        let frame_peak = std::mem::take(&mut self.frame_peak_bytes);
        let capacity_bytes = self.bytes.capacity();
        if let Some(target_bytes) =
            self.retention
                .shrink_target(frame_peak, capacity_bytes, MAX_IDLE_BUFFER_BYTES)
            && let Some(target) = rounded_shrink_target(target_bytes, capacity_bytes)
        {
            self.bytes = Vec::with_capacity(target);
        }
    }

    fn reset_retention(&mut self) {
        self.frame_peak_bytes = 0;
        self.retention.reset();
    }
}

type WgpuAtlasStorage = AtlasTextureStorage<WgpuAtlasTexture>;

struct WgpuAtlasTexture {
    page: AtlasPage,
    /// The frame that it was added for.
    created_in: u64,
    byte_size: usize,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    format: wgpu::TextureFormat,
}

impl WgpuAtlasTexture {
    fn write_texture(
        &self,
        queue: &wgpu::Queue,
        bounds: Bounds<DevicePixels>,
        data: &[u8],
        pitch: usize,
    ) {
        #[cfg(all(test, not(target_family = "wasm")))]
        tests::record_test_write_texture();
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: bounds.origin.x.0 as u32,
                    y: bounds.origin.y.0 as u32,
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(pitch as u32),
                rows_per_image: None,
            },
            wgpu::Extent3d {
                width: bounds.size.width.0 as u32,
                height: bounds.size.height.0 as u32,
                depth_or_array_layers: 1,
            },
        );
    }

    fn upload_padding_bytes(&self, size: Size<DevicePixels>) -> usize {
        // wgpu выравнивает строки во временном буфере, а шаг выравнивания
        // очереди зависит от бэкенда и недоступен через публичный API.
        let alignment = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize;
        let row_bytes = (size.width.0 as usize).saturating_mul(self.page.id.kind.bytes_per_pixel());
        let padding_per_row = (alignment - row_bytes % alignment) % alignment;
        padding_per_row.saturating_mul(size.height.0 as usize)
    }
}

fn rgba_pixels(bytes: &[u8]) -> impl Iterator<Item = [u8; 4]> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&[b, g, r, a]| [r, g, b, a])
}

fn upload_bands(
    mut bounds: Bounds<DevicePixels>,
    bytes_per_pixel: usize,
    pixels: &[u8],
) -> impl Iterator<Item = (Bounds<DevicePixels>, &[u8])> {
    let stride = bounds.size.width.0 as usize * bytes_per_pixel;
    let padded = stride.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize);
    let rows = (MAX_UPLOAD_BAND_BYTES / padded).max(1);
    pixels.chunks(rows * stride).map(move |band| {
        bounds.size.height = DevicePixels((band.len() / stride) as i32);
        let region = bounds;
        bounds.origin.y += region.size.height;
        (region, band)
    })
}

fn swizzle_upload_data<'a>(
    bytes: &'a [u8],
    format: wgpu::TextureFormat,
    rgba: &'a mut Vec<[u8; 4]>,
) -> &'a [u8] {
    if format != wgpu::TextureFormat::Rgba8Unorm {
        return bytes;
    }
    rgba.clear();
    rgba.extend(rgba_pixels(bytes));
    rgba.as_flattened()
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;
    use gpui::{AtlasKey, ImageId, PlatformAtlas, RenderImageParams, block_on};
    use std::{borrow::Cow, sync::Arc};

    fn test_device_and_queue() -> anyhow::Result<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
        let (_, _, device, queue) = test_device(None)?;
        Ok((Arc::new(device), Arc::new(queue)))
    }

    fn test_device(
        max_texture_size: Option<u32>,
    ) -> anyhow::Result<(wgpu::Instance, wgpu::Adapter, wgpu::Device, wgpu::Queue)> {
        block_on(async {
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
                backends: wgpu::Backends::all(),
                flags: wgpu::InstanceFlags::default(),
                backend_options: wgpu::BackendOptions::default(),
                memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
                display: None,
            });
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::LowPower,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                    apply_limit_buckets: false,
                })
                .await
                .map_err(|error| anyhow::anyhow!("failed to request adapter: {error}"))?;
            let mut required_limits = wgpu::Limits::downlevel_defaults()
                .using_resolution(adapter.limits())
                .using_alignment(adapter.limits());
            if let Some(limit) = max_texture_size {
                required_limits.max_texture_dimension_2d = limit;
            }
            let (device, queue) = adapter
                .request_device(&wgpu::DeviceDescriptor {
                    label: Some("wgpu_atlas_test_device"),
                    required_features: wgpu::Features::empty(),
                    required_limits,
                    memory_hints: WgpuContext::device_memory_hints(),
                    trace: wgpu::Trace::Off,
                    experimental_features: wgpu::ExperimentalFeatures::disabled(),
                    default_queue: wgpu::QueueDescriptor::default(),
                })
                .await
                .map_err(|error| anyhow::anyhow!("failed to request device: {error}"))?;
            Ok((instance, adapter, device, queue))
        })
    }

    #[cfg(not(target_family = "wasm"))]
    fn atlas_with_a_running_reclaim_poll(
        device: &Arc<wgpu::Device>,
        queue: &Arc<wgpu::Queue>,
    ) -> WgpuAtlas {
        let atlas = WgpuAtlas::new(
            device.clone(),
            queue.clone(),
            wgpu::TextureFormat::Bgra8Unorm,
        );
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 64 << 20,
            usage: wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.clear_buffer(&buffer, 0, None);
        queue.submit([encoder.finish()]);
        atlas.schedule_reclaim_poll();
        let reclaim_poll = atlas.state.borrow().backend.reclaim_poll.clone();
        assert_eq!(reclaim_poll.lock().threads.len(), 1);
        atlas
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn dropped_atlas_leaves_no_thread_that_uses_the_device() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        for _ in 0..8 {
            drop(atlas_with_a_running_reclaim_poll(&device, &queue));
            assert_eq!(Arc::strong_count(&device), 1);
        }
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn dropped_atlas_leaves_no_thread_that_uses_a_replaced_device() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let (instance, adapter, new_device, new_queue) = test_device(None)?;
        let replacement = WgpuContext::from_native_adapter_and_device(
            instance,
            adapter,
            new_device,
            new_queue,
            false,
            wgpu::TextureFormat::Bgra8Unorm,
        );
        for _ in 0..8 {
            let atlas = atlas_with_a_running_reclaim_poll(&device, &queue);
            atlas.handle_device_lost(&replacement);
            atlas.schedule_reclaim_poll();
            drop(atlas);
            assert_eq!(Arc::strong_count(&device), 1);
            assert_eq!(Arc::strong_count(&replacement.device), 1);
        }
        Ok(())
    }

    #[test]
    fn device_replacement_updates_texture_limit() -> anyhow::Result<()> {
        let context = |limit| -> anyhow::Result<_> {
            let (instance, adapter, device, queue) = test_device(Some(limit))?;
            Ok(WgpuContext::from_native_adapter_and_device(
                instance,
                adapter,
                device,
                queue,
                false,
                wgpu::TextureFormat::Bgra8Unorm,
            ))
        };
        let small = context(1024)?;
        let large = context(2048)?;
        let atlas = WgpuAtlas::from_context(&small);
        let key = AtlasKey::Image(RenderImageParams {
            image_id: ImageId(1),
            frame_index: 0,
        });
        let size = Size {
            width: DevicePixels(1025),
            height: DevicePixels(1),
        };
        let insert = || {
            atlas.get_or_insert_with(key.clone(), &mut || {
                Ok(Some((size, Cow::Owned(vec![0; 1025 * 4]))))
            })
        };

        assert!(insert().is_err());
        atlas.handle_device_lost(&large);
        assert!(insert()?.is_some());
        atlas.handle_device_lost(&small);
        assert!(insert().is_err());
        Ok(())
    }

    #[test]
    fn adjacent_images_share_one_upload_until_their_page_is_released() -> anyhow::Result<()> {
        check_adjacent_image_uploads(None)
    }

    #[test]
    fn rgba_strip_swaps_each_new_image_once() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Rgba8Unorm);
        let size = gpui::size(DevicePixels(64), DevicePixels(64));
        let insert = |id, bgra: [u8; 4]| {
            let key = AtlasKey::Image(RenderImageParams {
                image_id: ImageId(id),
                frame_index: 0,
            });
            let pixels = bgra.repeat(64 * 64);
            atlas
                .get_or_insert_with(key, &mut || Ok(Some((size, Cow::Borrowed(&pixels)))))?
                .context("missing image")
        };
        let first = insert(1, [1, 2, 3, 4])?;
        let second = insert(2, [5, 6, 7, 8])?;
        assert_eq!(first.texture_id, second.texture_id);
        {
            let state = atlas.state.borrow();
            let bytes = state.backend.image_strip.bytes();
            assert_eq!(bytes.len(), 2 * 64 * 64 * 4);
            let (top, bottom) = bytes.split_at(64 * 64 * 4);
            assert!(top.chunks_exact(4).all(|pixel| pixel == [3, 2, 1, 4]));
            assert!(bottom.chunks_exact(4).all(|pixel| pixel == [7, 6, 5, 8]));
        }
        atlas.before_frame();
        assert!(atlas.state.borrow().backend.image_strip.pixels.is_empty());
        Ok(())
    }

    #[test]
    fn packed_rgba_flushes_at_the_byte_limit_even_with_more_room_in_the_column()
    -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Rgba8Unorm);
        let size = gpui::size(DevicePixels(128), DevicePixels(64));
        let pixels = [1, 2, 3, 4].repeat(128 * 64);
        let limit = MAX_IMAGE_UPLOAD_BYTES / pixels.len();
        for index in 0..=limit {
            let key = AtlasKey::Image(RenderImageParams {
                image_id: ImageId(index),
                frame_index: 0,
            });
            let tile = atlas
                .get_or_insert_with(key, &mut || Ok(Some((size, Cow::Borrowed(&pixels)))))?
                .context("missing image")?;
            assert_eq!(tile.bounds.origin.y, DevicePixels(index as i32 * 64));
            let state = atlas.state.borrow();
            let bytes = state.backend.image_strip.bytes();
            assert_eq!(bytes.len(), (index % limit + 1) * pixels.len());
            assert_eq!(&bytes[..4], &[3, 2, 1, 4]);
        }
        assert_eq!(
            atlas.memory_stats().pending_upload_bytes,
            (limit + 1) * pixels.len()
        );
        Ok(())
    }

    #[test]
    fn interleaved_mask_keeps_adjacent_images_pending_until_page_release() -> anyhow::Result<()> {
        check_adjacent_image_uploads(Some(gpui::RenderSvgParams {
            path: "mask".into(),
            size: gpui::size(DevicePixels(16), DevicePixels(16)),
        }))
    }

    fn check_adjacent_image_uploads(mask: Option<gpui::RenderSvgParams>) -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);
        let size = Size {
            width: DevicePixels(64),
            height: DevicePixels(64),
        };
        let key = |id| {
            AtlasKey::Image(RenderImageParams {
                image_id: ImageId(id),
                frame_index: 0,
            })
        };
        let insert = |id| {
            atlas
                .get_or_insert_with(key(id), &mut || {
                    Ok(Some((size, Cow::Owned(vec![id as u8; 64 * 64 * 4]))))
                })?
                .context("missing image")
        };

        let first = insert(1)?;
        let mut mask_bytes = 0;
        if let Some(mask) = &mask {
            mask_bytes = (mask.size.width.0 * mask.size.height.0) as usize;
            atlas
                .get_or_insert_with(AtlasKey::Svg(mask.clone()), &mut || {
                    Ok(Some((mask.size, Cow::Owned(vec![0x80; mask_bytes]))))
                })?
                .context("missing mask")?;
        }
        let second = insert(2)?;
        {
            let textures = &atlas.state.borrow().backend;
            let (target, strip) = textures
                .image_strip
                .region
                .context("missing pending upload")?;
            assert_eq!(target, first.texture_id);
            assert_eq!(target, second.texture_id);
            assert_eq!(strip.origin, first.bounds.origin);
            assert_eq!(strip.size.width, size.width);
            assert_eq!(strip.size.height, DevicePixels(128));
            assert_eq!(strip.bottom(), second.bounds.bottom());
            assert_eq!(textures.image_strip.bytes().len(), 2 * 64 * 64 * 4);
            let (top, bottom) = textures.image_strip.bytes().split_at(64 * 64 * 4);
            assert!(top.iter().all(|&byte| byte == 1));
            assert!(bottom.iter().all(|&byte| byte == 2));
        }

        atlas.remove(&key(1));
        atlas.remove(&key(2));
        assert_eq!(atlas.memory_stats().pending_upload_bytes, mask_bytes);
        let replacement = insert(3)?;
        assert_eq!(replacement.texture_id, first.texture_id);
        assert_eq!(
            atlas.state.borrow().backend.image_strip.bytes(),
            vec![3; 64 * 64 * 4]
        );
        atlas.before_frame();
        assert!(atlas.state.borrow().backend.image_strip.region.is_none());
        assert_eq!(atlas.memory_stats().pending_upload_bytes, 0);
        atlas.remove(&key(3));
        if let Some(mask) = mask {
            atlas.remove(&AtlasKey::Svg(mask));
        }
        assert_eq!(atlas.memory_stats().total_bytes(), 0);
        Ok(())
    }

    #[test]
    fn direct_upload_to_same_image_page_flushes_pending_strip() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);
        let insert = |side: i32| {
            let key = AtlasKey::Image(RenderImageParams {
                image_id: ImageId(side as usize),
                frame_index: 0,
            });
            let size = gpui::size(DevicePixels(side), DevicePixels(side));
            let pixels = vec![0x7f; (side * side * 4) as usize];
            atlas
                .get_or_insert_with(key, &mut || Ok(Some((size, Cow::Borrowed(&pixels)))))?
                .context("missing image")
        };
        let first = insert(64)?;
        assert!(atlas.state.borrow().backend.image_strip.region.is_some());
        let large = insert(256)?;
        assert_eq!(first.texture_id, large.texture_id);
        assert!(atlas.state.borrow().backend.image_strip.region.is_none());
        assert_eq!(
            atlas.memory_stats().pending_upload_bytes,
            (64 * 64 + 256 * 256) * 4
        );
        Ok(())
    }

    #[test]
    fn short_image_upload_leaves_the_atlas_ready_for_retry() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);
        let key = AtlasKey::Image(RenderImageParams {
            image_id: ImageId(1),
            frame_index: 0,
        });
        let size = Size::new(DevicePixels(2), DevicePixels(2));
        let result = atlas.get_or_insert_with(key.clone(), &mut || {
            Ok(Some((size, Cow::Borrowed(&[0; 15]))))
        });
        assert!(result.is_err());
        assert_eq!(atlas.memory_stats().live_textures, 0);
        atlas
            .get_or_insert_with(key, &mut || Ok(Some((size, Cow::Borrowed(&[0; 16])))))?
            .context("missing image")?;
        assert_eq!(atlas.memory_stats().pending_upload_bytes, 16);
        Ok(())
    }

    #[test]
    fn adjacent_masks_share_rows_but_only_count_their_pixels() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);
        let textures = &mut atlas.state.borrow_mut().backend;
        let size = |width| gpui::size(DevicePixels(width), DevicePixels(2));
        let first = textures.insert(AtlasTextureKind::Monochrome, false, size(2), &[1, 2, 3, 4])?;
        let second = textures.insert(
            AtlasTextureKind::Monochrome,
            false,
            size(3),
            &[5, 6, 7, 8, 9, 10],
        )?;

        let slot = textures
            .shelf_strips
            .slots
            .iter()
            .find(|slot| slot.active.is_some())
            .context("missing shelf upload")?;
        let active = slot.active.context("missing active shelf strip")?;
        assert_eq!(active.texture_id, first.texture_id);
        assert_eq!(active.origin, first.bounds.origin);
        assert_eq!(active.bounds().size, size(5));
        let slot_bytes =
            &textures.shelf_strips.bytes[slot.buffer_offset..slot.buffer_offset + 2 * active.pitch];
        let (top, bottom) = slot_bytes.split_at(active.pitch);
        assert_eq!(&top[..5], &[1, 2, 5, 6, 7]);
        assert_eq!(&bottom[..5], &[3, 4, 8, 9, 10]);
        assert_eq!(textures.pending_upload_bytes, 10);
        assert_eq!(
            textures.pending_upload_padding_bytes,
            2 * ROW_BYTES_ALIGNMENT - 10
        );

        textures.remove(first);
        textures.remove(second);
        assert!(!textures.shelf_strips.has_active_slots());
        assert_eq!(textures.pending_upload_bytes, 0);
        assert_eq!(textures.pending_upload_padding_bytes, 0);
        Ok(())
    }

    #[test]
    fn before_frame_skips_uploads_for_removed_texture() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;

        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);
        let key = AtlasKey::Image(RenderImageParams {
            image_id: ImageId(1),
            frame_index: 0,
        });
        let size = Size {
            width: DevicePixels(1),
            height: DevicePixels(1),
        };
        let mut build = || Ok(Some((size, Cow::Owned(vec![0, 0, 0, 255]))));

        // Regression test: before the fix, this panicked in flush_uploads
        atlas
            .get_or_insert_with(key.clone(), &mut build)?
            .expect("tile should be created");
        atlas.remove(&key);
        atlas.before_frame();
        Ok(())
    }

    #[test]
    fn reused_texture_id_has_new_generation() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);
        let size = Size {
            width: DevicePixels(700),
            height: DevicePixels(700),
        };
        let make_key = |image_id| {
            AtlasKey::Image(RenderImageParams {
                image_id: ImageId(image_id),
                frame_index: 0,
            })
        };
        let insert = |key: AtlasKey| {
            atlas
                .get_or_insert_with(key, &mut || {
                    Ok(Some((
                        size,
                        Cow::Owned(vec![0; size.width.0 as usize * size.height.0 as usize * 4]),
                    )))
                })
                .expect("allocation should succeed")
                .expect("callback returns Some")
        };

        let first_key = make_key(1);
        let first_tile = insert(first_key.clone());
        let first_generation = atlas
            .get_texture_info(first_tile.texture_id)
            .context("first texture should exist")?
            .generation;
        atlas.remove(&first_key);
        assert!(atlas.get_texture_info(first_tile.texture_id).is_none());

        let second_tile = insert(make_key(2));
        let second_generation = atlas
            .get_texture_info(second_tile.texture_id)
            .context("second texture should exist")?
            .generation;

        assert_eq!(second_tile.texture_id, first_tile.texture_id);
        assert_ne!(second_generation, first_generation);
        Ok(())
    }

    #[test]
    fn upload_bands_keep_tight_rows_and_offset_the_last_partial_band() {
        let bounds = Bounds {
            origin: Point {
                x: DevicePixels(3),
                y: DevicePixels(7),
            },
            size: Size {
                width: DevicePixels(1023),
                height: DevicePixels(2051),
            },
        };
        let stride = 1023 * 4;
        let pixels = vec![0u8; stride * 2051];
        let mut bands = upload_bands(bounds, 4, &pixels);
        for (row, height) in [(0, 1024), (1024, 1024), (2048, 3)] {
            let (region, bytes) = bands.next().expect("missing rows");
            assert_eq!(region.origin.x, bounds.origin.x);
            assert_eq!(region.origin.y, DevicePixels(7 + row));
            assert_eq!(region.size.width, bounds.size.width);
            assert_eq!(region.size.height, DevicePixels(height));
            assert_eq!(bytes.len(), height as usize * stride);
            assert_eq!(bytes.as_ptr(), pixels[row as usize * stride..].as_ptr());
        }
        assert!(bands.next().is_none());
    }

    #[test]
    fn swizzle_upload_data_preserves_bgra_uploads() {
        let input = vec![0x10, 0x20, 0x30, 0x40];
        let mut rgba = Vec::new();
        let result = swizzle_upload_data(&input, wgpu::TextureFormat::Bgra8Unorm, &mut rgba);
        assert_eq!(result, input.as_slice());
        assert_eq!(result.as_ptr(), input.as_ptr());
        assert_eq!(rgba.capacity(), 0);
    }

    #[test]
    fn rgba_upload_reuses_the_buffer_for_a_short_final_band() {
        let input = vec![0x10, 0x20, 0x30, 0x40, 0xAA, 0xBB, 0xCC, 0xDD];
        let mut rgba = Vec::new();
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let first = swizzle_upload_data(&input, format, &mut rgba);
        assert_eq!(first, &[0x30, 0x20, 0x10, 0x40, 0xCC, 0xBB, 0xAA, 0xDD]);
        let buffer = first.as_ptr();
        let last = swizzle_upload_data(&input[4..], format, &mut rgba);
        assert_eq!(last, &[0xCC, 0xBB, 0xAA, 0xDD]);
        assert_eq!(last.as_ptr(), buffer);
    }

    #[test]
    fn oversized_tiles_use_dedicated_exact_size_textures() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);

        let wide = Size {
            width: DevicePixels(1400),
            height: DevicePixels(300),
        };
        let small = Size {
            width: DevicePixels(32),
            height: DevicePixels(32),
        };

        let wide_key = AtlasKey::Image(RenderImageParams {
            image_id: ImageId(1),
            frame_index: 0,
        });
        let small_key = AtlasKey::Image(RenderImageParams {
            image_id: ImageId(2),
            frame_index: 0,
        });

        let wide_tile = atlas
            .get_or_insert_with(wide_key.clone(), &mut || {
                Ok(Some((wide, Cow::Owned(vec![0u8; 1400 * 300 * 4]))))
            })?
            .context("wide tile should be allocated")?;
        let small_tile = atlas
            .get_or_insert_with(small_key, &mut || {
                Ok(Some((small, Cow::Owned(vec![0u8; 32 * 32 * 4]))))
            })?
            .context("small tile should be allocated")?;

        assert_ne!(wide_tile.texture_id, small_tile.texture_id);
        {
            let state = atlas.state.borrow();
            let wide_texture = state
                .backend
                .storage
                .get(wide_tile.texture_id)
                .context("wide texture should exist")?;
            assert_eq!(wide_texture.texture.width(), 1400);
            assert_eq!(wide_texture.texture.height(), 300);
        }

        assert!(!atlas.take_dropped_textures());
        atlas.remove(&wide_key);
        assert!(atlas.get_texture_info(wide_tile.texture_id).is_none());
        assert!(atlas.get_texture_info(small_tile.texture_id).is_some());
        assert!(atlas.take_dropped_textures());
        assert!(!atlas.take_dropped_textures());
        Ok(())
    }

    #[test]
    fn a_video_frame_takes_over_the_texture_of_the_last_one() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);
        let key = |id| {
            AtlasKey::Image(RenderImageParams {
                image_id: ImageId(id),
                frame_index: 0,
            })
        };
        let insert = |id, width| {
            let size = gpui::size(DevicePixels(width), DevicePixels(360));
            let bytes = vec![id as u8; width as usize * 360 * 4];
            let tile = atlas
                .get_or_insert_with(key(id), &mut || Ok(Some((size, Cow::Borrowed(&bytes)))))?
                .context("missing image")?;
            let state = atlas.state.borrow();
            let texture = state.backend.storage.get(tile.texture_id);
            anyhow::Ok(texture.context("missing texture")?.texture.clone())
        };
        let spares = || atlas.state.borrow().backend.spare_textures.len();

        let video = insert(0, 640)?;
        for id in 1..=20 {
            atlas.before_frame();
            atlas.remove(&key(id - 1));
            assert_eq!(insert(id, 640)?, video, "frame {id}");
            assert_eq!(spares(), 0);
        }

        // An image of another size needs its own texture. The old one goes with the next frame.
        atlas.before_frame();
        atlas.remove(&key(20));
        let other = insert(21, 800)?;
        assert_ne!(other, video);
        assert_eq!(spares(), 1);
        atlas.before_frame();
        assert_eq!(spares(), 0);

        // Nothing is likely to follow an image that was shown for a while.
        for _ in 0..SPARE_TEXTURE_FRAMES {
            atlas.before_frame();
        }
        atlas.remove(&key(21));
        assert_eq!(spares(), 0);

        // A closed gallery does not wait for the next frame either.
        for id in 100..130 {
            insert(id, 1000)?;
        }
        for id in 100..130 {
            atlas.remove(&key(id));
        }
        assert_eq!(spares(), gpui::MAX_SPARE_TEXTURE_BYTES / (1000 * 360 * 4));

        // An idle window draws no next frame.
        atlas.release_spare_textures();
        assert_eq!(spares(), 0);
        Ok(())
    }

    #[test]
    fn transient_and_small_keeper_cycles_do_not_fragment_pages() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);

        let make_key = |image_id: usize| {
            AtlasKey::Image(RenderImageParams {
                image_id: ImageId(image_id),
                frame_index: 0,
            })
        };
        let insert = |key: AtlasKey, size: Size<DevicePixels>| {
            let byte_count = (size.width.0 as usize) * (size.height.0 as usize) * 4;
            atlas
                .get_or_insert_with(key, &mut || {
                    Ok(Some((size, Cow::Owned(vec![0u8; byte_count]))))
                })
                .expect("allocation should succeed")
                .expect("callback returns Some")
        };

        for (base_id, transient_side) in [(0usize, 1000i32), (100usize, 500i32)] {
            let transient_size = Size {
                width: DevicePixels(transient_side),
                height: DevicePixels(transient_side),
            };
            let keeper_size = Size {
                width: DevicePixels(8),
                height: DevicePixels(8),
            };
            for step in 0..17 {
                let transient_key = make_key(base_id + step * 2);
                let keeper_key = make_key(base_id + step * 2 + 1);
                insert(transient_key.clone(), transient_size);
                insert(keeper_key, keeper_size);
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
        Ok(())
    }

    #[test]
    fn clear_reports_glyphs_invalidated_once() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);

        assert!(!atlas.take_glyphs_invalidated());
        atlas.clear();
        assert!(atlas.take_glyphs_invalidated());
        assert!(!atlas.take_glyphs_invalidated());
        Ok(())
    }

    #[test]
    fn packed_image_pages_grow_with_the_live_set() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);
        let size = Size {
            width: DevicePixels(64),
            height: DevicePixels(64),
        };
        let pixels = vec![0x7f; 64 * 64 * 4];
        let key = |id| {
            AtlasKey::Image(RenderImageParams {
                image_id: ImageId(id),
                frame_index: 0,
            })
        };
        let insert = |id| {
            atlas
                .get_or_insert_with(key(id), &mut || Ok(Some((size, Cow::Borrowed(&pixels)))))?
                .context("missing image")
        };

        let half_page = 512 * 1024 * 4;
        for id in 0..128 {
            insert(id)?;
        }
        assert_eq!(atlas.memory_stats().image_bytes, half_page);
        assert_eq!(atlas.memory_stats().live_textures, 1);
        for id in 128..256 {
            insert(id)?;
        }
        assert_eq!(atlas.memory_stats().image_bytes, 2 * half_page);
        assert_eq!(atlas.memory_stats().live_textures, 2);
        for id in 256..512 {
            insert(id)?;
        }
        assert_eq!(atlas.memory_stats().image_bytes, 4 * half_page);
        assert_eq!(atlas.memory_stats().live_textures, 3);

        atlas.before_frame();
        for id in 0..512 {
            atlas.remove(&key(id));
        }
        assert_eq!(atlas.memory_stats().image_bytes, 0);
        insert(512)?;
        assert_eq!(atlas.memory_stats().image_bytes, half_page);
        Ok(())
    }

    #[test]
    fn small_avatar_pages_keep_the_capacity_of_a_full_page() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        for (side, first_page, full_page) in [(40, 125, 525), (48, 105, 441)] {
            let atlas = WgpuAtlas::new(
                device.clone(),
                queue.clone(),
                wgpu::TextureFormat::Bgra8Unorm,
            );
            let size = gpui::size(DevicePixels(side), DevicePixels(side));
            let pixels = vec![0x7f; (side * side * 4) as usize];
            let key = |id| {
                AtlasKey::Image(RenderImageParams {
                    image_id: ImageId(id),
                    frame_index: 0,
                })
            };
            let insert = |id| {
                atlas
                    .get_or_insert_with(key(id), &mut || Ok(Some((size, Cow::Borrowed(&pixels)))))?
                    .context("missing avatar")
            };
            for id in 0..first_page {
                insert(id)?;
            }
            assert_eq!(atlas.memory_stats().image_bytes, 1024 * 1024);
            for id in first_page..full_page {
                insert(id)?;
            }
            assert_eq!(atlas.memory_stats().image_bytes, 4 * 1024 * 1024);
            assert_eq!(atlas.memory_stats().live_textures, 2);
            atlas.before_frame();
            for id in 0..first_page {
                atlas.remove(&key(id));
            }
            assert_eq!(atlas.memory_stats().image_bytes, 3 * 1024 * 1024);
            insert(full_page)?;
            assert_eq!(atlas.memory_stats().image_bytes, 4 * 1024 * 1024);
            atlas.remove_where(&mut |_| true);
            assert_eq!(atlas.memory_stats().image_bytes, 0);
        }
        Ok(())
    }

    #[test]
    fn small_image_fits_after_a_wide_packed_page_is_left_alone() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);
        let key = |id| {
            AtlasKey::Image(RenderImageParams {
                image_id: ImageId(id),
                frame_index: 0,
            })
        };
        let pixels = vec![0; 112 * 512 * 4];
        let insert = |id, width, height| {
            let size = gpui::size(DevicePixels(width), DevicePixels(height));
            let bytes = &pixels[..(width * height * 4) as usize];
            atlas
                .get_or_insert_with(key(id), &mut || Ok(Some((size, Cow::Borrowed(bytes)))))?
                .context("missing image")
        };

        for id in 0..36 {
            insert(id, 112, 512)?;
        }
        for id in 0..18 {
            atlas.remove(&key(id));
        }
        assert_eq!(atlas.memory_stats().image_bytes, 1008 * 1024 * 4);
        insert(36, 40, 40)?;
        for id in 18..=36 {
            atlas.remove(&key(id));
        }
        let stats = atlas.memory_stats();
        assert_eq!(stats.live_textures, 0);
        assert_eq!(stats.total_bytes(), 0);
        Ok(())
    }

    #[test]
    fn packed_images_share_two_half_pages_without_losing_columns() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);
        let half_page = 512 * 1024 * 4;
        for side in [80, 96, 160, 224, 384, 416, 448, 480] {
            let size = gpui::size(DevicePixels(side), DevicePixels(side));
            let pixels = vec![0x7f; (side * side * 4) as usize];
            let across = (1024 / side) as usize;
            let capacity = across * across;
            for id in 0..capacity {
                let key = AtlasKey::Image(RenderImageParams {
                    image_id: ImageId(id),
                    frame_index: 0,
                });
                atlas
                    .get_or_insert_with(key, &mut || Ok(Some((size, Cow::Borrowed(&pixels)))))?
                    .context("missing image")?;
                let pages = if id < capacity / 2 { 1 } else { 2 };
                assert_eq!(
                    atlas.memory_stats().image_bytes,
                    pages * half_page,
                    "side {side}, tile {id}"
                );
            }
            atlas.clear();
        }
        Ok(())
    }

    #[test]
    fn packed_images_keep_columns_that_straddle_the_half_page() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);
        let size = Size {
            width: DevicePixels(320),
            height: DevicePixels(320),
        };
        let pixels = vec![0x7f; 320 * 320 * 4];
        for id in 0..9 {
            let key = AtlasKey::Image(RenderImageParams {
                image_id: ImageId(id),
                frame_index: 0,
            });
            atlas
                .get_or_insert_with(key, &mut || Ok(Some((size, Cow::Borrowed(&pixels)))))?
                .context("missing image")?;
        }
        assert_eq!(atlas.memory_stats().live_textures, 1);
        assert_eq!(atlas.memory_stats().image_bytes, 1024 * 1024 * 4);
        Ok(())
    }

    #[test]
    fn pages_for_images_of_one_size_are_cut_to_whole_tiles() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);
        let thumbnail = gpui::size(DevicePixels(356), DevicePixels(356));
        let icon = gpui::size(DevicePixels(72), DevicePixels(72));
        let pixels = vec![0x7f; 356 * 356 * 4];
        let insert = |id, size: Size<DevicePixels>| {
            let bytes = (size.width.0 * size.height.0 * 4) as usize;
            let key = AtlasKey::Image(RenderImageParams {
                image_id: ImageId(id),
                frame_index: 0,
            });
            atlas
                .get_or_insert_with(key, &mut || {
                    Ok(Some((size, Cow::Borrowed(&pixels[..bytes]))))
                })?
                .context("missing image")
        };
        let full_page = 1024 * 1024 * 4;
        let cut_page = 768 * 712 * 4;

        for id in 0..12 {
            insert(id, thumbnail)?;
            let expected = full_page + id / 4 * cut_page;
            assert_eq!(atlas.memory_stats().image_bytes, expected, "tile {id}");
        }

        atlas.clear();
        insert(0, thumbnail)?;
        insert(1, icon)?;
        for id in 2..5 {
            insert(id, thumbnail)?;
        }
        assert_eq!(atlas.memory_stats().image_bytes, full_page);
        insert(5, thumbnail)?;
        assert_eq!(atlas.memory_stats().image_bytes, 2 * full_page);
        Ok(())
    }

    #[test]
    fn a_page_of_whole_tiles_holds_as_many_as_a_default_page() {
        let capacity = |page: Size<DevicePixels>, tile: Size<DevicePixels>| {
            let mut allocator = etagere::AtlasAllocator::with_options(
                gpui::device_size_to_etagere(page),
                &gpui::etagere_allocator_options(true),
            );
            std::iter::from_fn(|| allocator.allocate(gpui::device_size_to_etagere(tile))).count()
        };
        for height in (1..=24)
            .chain((25..=512).step_by(13))
            .chain([341, 342, 512])
        {
            for width in (1..=512).step_by(37).chain([341, 356, 512]) {
                let tile = gpui::size(DevicePixels(width), DevicePixels(height));
                let page = page_of_whole_tiles(tile, true);
                assert_eq!(
                    capacity(page, tile),
                    capacity(DEFAULT_ATLAS_SIZE, tile),
                    "{tile:?} in {page:?}"
                );
                assert!(page.width <= DEFAULT_ATLAS_SIZE.width);
                assert!(page.height <= DEFAULT_ATLAS_SIZE.height);
            }
        }
    }

    #[test]
    fn memory_stats_track_packed_dedicated_and_pending_uploads() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);

        let small_key = AtlasKey::Image(RenderImageParams {
            image_id: ImageId(1),
            frame_index: 0,
        });
        let large_key = AtlasKey::Image(RenderImageParams {
            image_id: ImageId(2),
            frame_index: 0,
        });
        let small = Size {
            width: DevicePixels(64),
            height: DevicePixels(64),
        };
        let large = Size {
            width: DevicePixels(700),
            height: DevicePixels(300),
        };
        let small_bytes = 64 * 64 * 4;
        let large_bytes = 700 * 300 * 4;

        atlas.get_or_insert_with(small_key.clone(), &mut || {
            Ok(Some((small, Cow::Owned(vec![1u8; small_bytes]))))
        })?;
        atlas.get_or_insert_with(large_key.clone(), &mut || {
            Ok(Some((large, Cow::Owned(vec![2u8; large_bytes]))))
        })?;

        let stats = atlas.memory_stats();
        assert_eq!(stats.packed_bytes, 512 * 1024 * 4);
        assert_eq!(stats.dedicated_bytes, large_bytes);
        assert_eq!(stats.image_bytes, stats.total_bytes());
        assert_eq!(stats.pending_upload_bytes, small_bytes + large_bytes);
        assert_eq!(stats.live_textures, 2);
        assert_eq!(stats.peak_bytes, stats.total_bytes());
        assert!(atlas.changed_since_frame());

        atlas.before_frame();
        assert_eq!(atlas.memory_stats().pending_upload_bytes, 0);
        assert!(!atlas.changed_since_frame());

        atlas.remove(&small_key);
        atlas.remove(&large_key);
        let after = atlas.memory_stats();
        assert_eq!(after.packed_bytes, 0);
        assert_eq!(after.dedicated_bytes, 0);
        assert_eq!(after.image_bytes, 0);
        assert_eq!(after.live_textures, 0);
        assert_eq!(after.dropped_textures, 2);
        assert_eq!(after.peak_bytes, stats.packed_bytes + large_bytes);
        Ok(())
    }

    #[test]
    fn avatar_churn_10000_sprites_stays_bounded() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);

        let sprite_size = Size {
            width: DevicePixels(64),
            height: DevicePixels(64),
        };
        let payload = vec![0x7Fu8; 64 * 64 * 4];
        let window_size = 100usize;
        let total_sprites = 10_000usize;
        let passes = 5usize;
        let mut live_keys = std::collections::VecDeque::with_capacity(window_size);
        let mut max_resident_image_bytes = 0usize;

        for pass in 0..passes {
            for i in 0..(total_sprites / passes) {
                let id = pass * (total_sprites / passes) + i;
                let key = AtlasKey::Image(RenderImageParams {
                    image_id: ImageId(id),
                    frame_index: 0,
                });
                atlas.get_or_insert_with(key.clone(), &mut || {
                    Ok(Some((sprite_size, Cow::Borrowed(&payload))))
                })?;
                live_keys.push_back(key);
                if live_keys.len() > window_size {
                    if let Some(old) = live_keys.pop_front() {
                        atlas.remove(&old);
                    }
                }
                if i % window_size == 0 {
                    atlas.before_frame();
                    let s = atlas.memory_stats();
                    if s.image_bytes > max_resident_image_bytes {
                        max_resident_image_bytes = s.image_bytes;
                    }
                }
            }
        }

        atlas.before_frame();
        while let Some(old) = live_keys.pop_front() {
            atlas.remove(&old);
        }

        let final_stats = atlas.memory_stats();
        assert!(
            max_resident_image_bytes <= 32 * 1024 * 1024,
            "resident image bytes exceeded 32 MiB: {max_resident_image_bytes}"
        );
        assert_eq!(final_stats.image_bytes, 0);
        assert_eq!(final_stats.packed_bytes, 0);
        assert_eq!(final_stats.dedicated_bytes, 0);
        assert_eq!(final_stats.pending_upload_bytes, 0);
        Ok(())
    }

    #[test]
    fn clear_resets_accounting_and_pending_upload_bytes() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);

        let key = AtlasKey::Image(RenderImageParams {
            image_id: ImageId(99),
            frame_index: 0,
        });
        let size = Size {
            width: DevicePixels(32),
            height: DevicePixels(32),
        };
        atlas.get_or_insert_with(key, &mut || {
            Ok(Some((size, Cow::Owned(vec![3u8; 32 * 32 * 4]))))
        })?;
        assert!(atlas.memory_stats().total_bytes() > 0);
        assert!(atlas.memory_stats().pending_upload_bytes > 0);

        atlas.clear();
        let stats = atlas.memory_stats();
        assert_eq!(stats.total_bytes(), 0);
        assert_eq!(stats.image_bytes, 0);
        assert_eq!(stats.pending_upload_bytes, 0);
        assert_eq!(stats.live_textures, 0);
        Ok(())
    }

    #[test]
    fn device_lost_resets_accounting_and_advances_generation() -> anyhow::Result<()> {
        let (instance, adapter, device, queue) = test_device(None)?;
        let context = WgpuContext::from_native_adapter_and_device(
            instance,
            adapter,
            device,
            queue,
            false,
            wgpu::TextureFormat::Bgra8Unorm,
        );
        let atlas = WgpuAtlas::from_context(&context);

        let key = AtlasKey::Image(RenderImageParams {
            image_id: ImageId(7),
            frame_index: 0,
        });
        let size = Size {
            width: DevicePixels(64),
            height: DevicePixels(64),
        };
        let first_tile = atlas
            .get_or_insert_with(key.clone(), &mut || {
                Ok(Some((size, Cow::Owned(vec![5u8; 64 * 64 * 4]))))
            })?
            .context("first tile should be allocated")?;
        let first_generation = atlas
            .get_texture_info(first_tile.texture_id)
            .context("first texture should exist")?
            .generation;

        atlas.handle_device_lost(&context);

        let after_loss = atlas.memory_stats();
        assert_eq!(after_loss.total_bytes(), 0);
        assert_eq!(after_loss.image_bytes, 0);
        assert_eq!(after_loss.pending_upload_bytes, 0);
        assert_eq!(after_loss.live_textures, 0);
        assert!(atlas.get_texture_info(first_tile.texture_id).is_none());

        let second_tile = atlas
            .get_or_insert_with(key, &mut || {
                Ok(Some((size, Cow::Owned(vec![6u8; 64 * 64 * 4]))))
            })?
            .context("reallocated tile should succeed")?;
        let second_generation = atlas
            .get_texture_info(second_tile.texture_id)
            .context("reallocated texture should exist")?
            .generation;
        assert_ne!(second_generation, first_generation);
        Ok(())
    }

    #[test]
    fn only_large_images_requiring_conversion_are_split_into_bands() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let size = Size {
            width: DevicePixels(4096),
            height: DevicePixels(2049),
        };
        let key = AtlasKey::Image(RenderImageParams {
            image_id: ImageId(1),
            frame_index: 0,
        });
        let pixels = vec![0x31; 4096 * 2049 * 4];
        for (format, pending) in [
            (wgpu::TextureFormat::Rgba8Unorm, 4096 * 4),
            (wgpu::TextureFormat::Bgra8Unorm, 0),
        ] {
            let atlas = WgpuAtlas::new(device.clone(), queue.clone(), format);
            atlas.get_or_insert_with(key.clone(), &mut || {
                Ok(Some((size, Cow::Borrowed(&pixels))))
            })?;
            assert_eq!(atlas.memory_stats().pending_upload_bytes, pending);
        }
        Ok(())
    }

    #[test]
    fn staged_uploads_are_submitted_past_the_limit() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);
        let size = Size {
            width: DevicePixels(512),
            height: DevicePixels(512),
        };
        let bytes = vec![0u8; 512 * 512 * 4];

        // Twice the limit, with no frame in between.
        for image in 0..2 * MAX_STAGED_UPLOAD_BYTES / bytes.len() {
            let key = AtlasKey::Image(RenderImageParams {
                image_id: ImageId(image),
                frame_index: 0,
            });
            atlas
                .get_or_insert_with(key.clone(), &mut || Ok(Some((size, Cow::Borrowed(&bytes)))))?;
            atlas.remove(&key);
            assert!(atlas.memory_stats().pending_upload_bytes < MAX_STAGED_UPLOAD_BYTES);
        }
        Ok(())
    }

    #[test]
    fn narrow_tile_uploads_account_for_row_padding() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        // Высота 512 допускает склейку в полосу, высота 1024 требует отдельной загрузки.
        for height in [512, 1024] {
            let atlas = WgpuAtlas::new(
                device.clone(),
                queue.clone(),
                wgpu::TextureFormat::Bgra8Unorm,
            );
            let size = Size {
                width: DevicePixels(1),
                height: DevicePixels(height),
            };
            let bytes = vec![0u8; height as usize * 4];
            let padded_tile_bytes = height as usize * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize;
            let tiles_per_submit = MAX_STAGED_UPLOAD_BYTES / padded_tile_bytes;

            if !is_dedicated_atlas_size(size) {
                // Отменённая полоса не должна приближать отправку следующей партии.
                let key = AtlasKey::Image(RenderImageParams {
                    image_id: ImageId(0),
                    frame_index: 0,
                });
                atlas
                    .get_or_insert_with(key.clone(), &mut || {
                        Ok(Some((size, Cow::Borrowed(&bytes))))
                    })?
                    .context("missing pending strip")?;
                atlas.remove(&key);
            }

            for image in 0..=tiles_per_submit {
                let key = AtlasKey::Image(RenderImageParams {
                    image_id: ImageId(image),
                    frame_index: 0,
                });
                atlas
                    .get_or_insert_with(key, &mut || Ok(Some((size, Cow::Borrowed(&bytes)))))?
                    .context("narrow tile should be allocated")?;
                let pending_tiles = (image + 1) % tiles_per_submit;
                assert_eq!(
                    atlas.memory_stats().pending_upload_bytes,
                    pending_tiles * bytes.len(),
                    "after uploading {} tiles of height {height}",
                    image + 1,
                );
            }
        }
        Ok(())
    }

    #[test]
    fn textures_released_without_a_frame_stay_bounded() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);
        let size = Size {
            width: DevicePixels(8),
            height: DevicePixels(8),
        };
        let bytes = [0u8; 8 * 8 * 4];

        // Each tile is alone in its page, so every removal releases 4 MiB.
        for image in 0..64 {
            let key = AtlasKey::Image(RenderImageParams {
                image_id: ImageId(image),
                frame_index: 0,
            });
            atlas
                .get_or_insert_with(key.clone(), &mut || Ok(Some((size, Cow::Borrowed(&bytes)))))?;
            atlas.remove(&key);
            assert!(atlas.state.borrow().backend.released_texture_bytes < MAX_STAGED_UPLOAD_BYTES);
        }
        Ok(())
    }

    #[test]
    fn non_image_pages_start_at_512_grow_to_1024_and_reset_after_eviction() -> anyhow::Result<()> {
        use gpui::{FontId, GlyphId, Pixels, RenderGlyphParams, RenderSvgParams, SharedString};

        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);

        let subpixel_key = AtlasKey::Glyph(RenderGlyphParams {
            font_id: FontId(0),
            glyph_id: GlyphId(1),
            font_size: Pixels::from(14.0),
            subpixel_variant: Point::default(),
            scale_factor: 1.0,
            is_emoji: false,
            subpixel_rendering: true,
            dilation: 0,
        });
        let emoji_key = AtlasKey::Glyph(RenderGlyphParams {
            font_id: FontId(1),
            glyph_id: GlyphId(2),
            font_size: Pixels::from(18.0),
            subpixel_variant: Point::default(),
            scale_factor: 1.0,
            is_emoji: true,
            subpixel_rendering: false,
            dilation: 0,
        });
        let svg_key = |index: usize| {
            AtlasKey::Svg(RenderSvgParams {
                path: SharedString::from(format!("svg-{index}")),
                size: Size {
                    width: DevicePixels(256),
                    height: DevicePixels(256),
                },
            })
        };

        let subpixel_tile = atlas
            .get_or_insert_with(subpixel_key, &mut || {
                Ok(Some((
                    Size {
                        width: DevicePixels(12),
                        height: DevicePixels(18),
                    },
                    Cow::Owned(vec![1u8; 12 * 18 * 4]),
                )))
            })?
            .context("subpixel tile")?;
        let emoji_tile = atlas
            .get_or_insert_with(emoji_key, &mut || {
                Ok(Some((
                    Size {
                        width: DevicePixels(24),
                        height: DevicePixels(24),
                    },
                    Cow::Owned(vec![2u8; 24 * 24 * 4]),
                )))
            })?
            .context("emoji tile")?;
        let first_svg_tile = atlas
            .get_or_insert_with(svg_key(0), &mut || {
                Ok(Some((
                    Size {
                        width: DevicePixels(256),
                        height: DevicePixels(256),
                    },
                    Cow::Owned(vec![3u8; 256 * 256]),
                )))
            })?
            .context("first svg tile")?;

        assert_eq!(atlas.texture_bytes(subpixel_tile.texture_id), 512 * 512 * 4);
        assert_eq!(atlas.texture_bytes(emoji_tile.texture_id), 512 * 512 * 4);
        assert_eq!(atlas.texture_bytes(first_svg_tile.texture_id), 512 * 512);
        assert_eq!(
            atlas.memory_stats().packed_bytes,
            512 * 512 * 4 + 512 * 512 * 4 + 512 * 512
        );

        let image_key = AtlasKey::Image(RenderImageParams {
            image_id: ImageId(1),
            frame_index: 0,
        });
        let image_tile = atlas
            .get_or_insert_with(image_key, &mut || {
                Ok(Some((
                    Size {
                        width: DevicePixels(64),
                        height: DevicePixels(64),
                    },
                    Cow::Owned(vec![4u8; 64 * 64 * 4]),
                )))
            })?
            .context("image tile")?;
        assert_ne!(image_tile.texture_id, emoji_tile.texture_id);
        assert_eq!(atlas.texture_bytes(image_tile.texture_id), 512 * 1024 * 4);

        for index in 1..4 {
            let tile = atlas
                .get_or_insert_with(svg_key(index), &mut || {
                    Ok(Some((
                        Size {
                            width: DevicePixels(256),
                            height: DevicePixels(256),
                        },
                        Cow::Owned(vec![3u8; 256 * 256]),
                    )))
                })?
                .context("packed 512 page svg tile")?;
            assert_eq!(tile.texture_id, first_svg_tile.texture_id);
        }

        let grown_svg_tile = atlas
            .get_or_insert_with(svg_key(4), &mut || {
                Ok(Some((
                    Size {
                        width: DevicePixels(256),
                        height: DevicePixels(256),
                    },
                    Cow::Owned(vec![3u8; 256 * 256]),
                )))
            })?
            .context("second monochrome page svg tile")?;
        assert_ne!(grown_svg_tile.texture_id, first_svg_tile.texture_id);
        assert_eq!(atlas.texture_bytes(grown_svg_tile.texture_id), 1024 * 1024);

        atlas.remove_where(&mut |key| matches!(key, AtlasKey::Svg(_)));
        assert_eq!(atlas.texture_bytes(first_svg_tile.texture_id), 0);
        assert_eq!(atlas.texture_bytes(grown_svg_tile.texture_id), 0);

        let reset_svg_tile = atlas
            .get_or_insert_with(svg_key(99), &mut || {
                Ok(Some((
                    Size {
                        width: DevicePixels(24),
                        height: DevicePixels(24),
                    },
                    Cow::Owned(vec![5u8; 24 * 24]),
                )))
            })?
            .context("reset svg tile")?;
        assert_eq!(atlas.texture_bytes(reset_svg_tile.texture_id), 512 * 512);
        Ok(())
    }

    std::thread_local! {
        static TEST_WRITE_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    pub(super) fn record_test_write_texture() {
        TEST_WRITE_CALLS.with(|cell| cell.set(cell.get() + 1));
    }

    fn reset_test_write_calls() {
        TEST_WRITE_CALLS.with(|cell| cell.set(0));
    }

    fn take_test_write_calls() -> usize {
        TEST_WRITE_CALLS.with(|cell| cell.replace(0))
    }

    fn readback_full_texture(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
        bytes_per_pixel: usize,
    ) -> anyhow::Result<(usize, Vec<u8>)> {
        let width = texture.width() as usize;
        let height = texture.height() as usize;
        let row_bytes = width * bytes_per_pixel;
        let padded_row_bytes = row_bytes.next_multiple_of(ROW_BYTES_ALIGNMENT);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("atlas_test_readback"),
            size: (padded_row_bytes * height) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("atlas_test_readback_encoder"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row_bytes as u32),
                    rows_per_image: Some(height as u32),
                },
            },
            wgpu::Extent3d {
                width: width as u32,
                height: height as u32,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([encoder.finish()]);

        let (sender, receiver) = std::sync::mpsc::channel();
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|error| anyhow::anyhow!("device poll failed: {error}"))?;
        receiver
            .recv()
            .context("missing buffer map callback")?
            .map_err(|error| anyhow::anyhow!("buffer map failed: {error}"))?;

        let mapped = buffer
            .slice(..)
            .get_mapped_range()
            .map_err(|error| anyhow::anyhow!("mapped range failed: {error}"))?;
        let mut pixels = Vec::with_capacity(row_bytes * height);
        for row in 0..height {
            let start = row * padded_row_bytes;
            pixels.extend_from_slice(&mapped[start..start + row_bytes]);
        }
        drop(mapped);
        buffer.unmap();
        Ok((width, pixels))
    }

    fn extract_region_bytes(
        full_pixels: &[u8],
        texture_width: usize,
        bytes_per_pixel: usize,
        bounds: Bounds<DevicePixels>,
    ) -> Vec<u8> {
        let full_row_bytes = texture_width * bytes_per_pixel;
        let x_bytes = bounds.origin.x.0 as usize * bytes_per_pixel;
        let row_bytes = bounds.size.width.0 as usize * bytes_per_pixel;
        let y_start = bounds.origin.y.0 as usize;
        let height = bounds.size.height.0 as usize;
        let mut region = Vec::with_capacity(row_bytes * height);
        for row in 0..height {
            let start = (y_start + row) * full_row_bytes + x_bytes;
            region.extend_from_slice(&full_pixels[start..start + row_bytes]);
        }
        region
    }

    fn deterministic_tile_bytes(
        seed: usize,
        size: Size<DevicePixels>,
        bytes_per_pixel: usize,
    ) -> Vec<u8> {
        let width = size.width.0 as usize;
        let height = size.height.0 as usize;
        let mut bytes = Vec::with_capacity(width * height * bytes_per_pixel);
        for y in 0..height {
            for x in 0..width {
                for channel in 0..bytes_per_pixel {
                    let value = ((seed.wrapping_mul(53))
                        .wrapping_add(x.wrapping_mul(19))
                        .wrapping_add(y.wrapping_mul(37))
                        .wrapping_add(channel.wrapping_mul(71))
                        % 251
                        + 1) as u8;
                    bytes.push(value);
                }
            }
        }
        bytes
    }

    #[test]
    fn varying_height_multi_shelf_uploads_match_uncoalesced_gpu_readback() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let heights = [9, 12, 15, 16, 19, 23, 27, 31, 38, 45];

        for color_format in [
            wgpu::TextureFormat::Bgra8Unorm,
            wgpu::TextureFormat::Rgba8Unorm,
        ] {
            let atlas = WgpuAtlas::new(device.clone(), queue.clone(), color_format);
            // Dirty the shelf staging buffer first so the next pass verifies vertical slack zeroing.
            {
                let backend = &mut atlas.state.borrow_mut().backend;
                backend.shelf_strips.bytes.resize(512 * 1024, 0xFE);
            }

            reset_test_write_calls();
            let mut placed_tiles = Vec::new();
            let kinds = [
                (
                    AtlasTextureKind::Monochrome,
                    1usize,
                    wgpu::TextureFormat::R8Unorm,
                ),
                (AtlasTextureKind::Subpixel, 4usize, color_format),
                (AtlasTextureKind::Polychrome, 4usize, color_format),
            ];

            for index in 0..96usize {
                for &(kind, bpp, expected_format) in &kinds {
                    let width = 5 + (index * 7 + bpp * 3) % 25;
                    let height = heights[(index * 3 + bpp) % heights.len()];
                    let size = Size {
                        width: DevicePixels(width as i32),
                        height: DevicePixels(height),
                    };
                    let raw = deterministic_tile_bytes(index * 13 + bpp, size, bpp);
                    let tile = atlas
                        .state
                        .borrow_mut()
                        .backend
                        .insert(kind, false, size, &raw)?;
                    placed_tiles.push((tile, bpp, expected_format, raw));
                }
            }

            atlas.before_frame();
            let write_calls = take_test_write_calls();
            assert!(
                write_calls < placed_tiles.len() / 4,
                "expected multi-shelf coalescing for {color_format:?}, got {write_calls} writes for {} tiles",
                placed_tiles.len()
            );

            // Build per-page uncoalesced reference GPU textures and read back both GPU textures.
            let mut coalesced_pages = gpui_util::collections::FxHashMap::default();
            let mut reference_pages = gpui_util::collections::FxHashMap::default();
            {
                let state = atlas.state.borrow();
                for (tile, bpp, format, _) in &placed_tiles {
                    let bpp = *bpp;
                    let format = *format;
                    coalesced_pages.entry(tile.texture_id).or_insert_with(|| {
                        let texture = &state
                            .backend
                            .storage
                            .get(tile.texture_id)
                            .expect("atlas page exists")
                            .texture;
                        let ref_texture = device.create_texture(&wgpu::TextureDescriptor {
                            label: Some("uncoalesced_reference"),
                            size: wgpu::Extent3d {
                                width: texture.width(),
                                height: texture.height(),
                                depth_or_array_layers: 1,
                            },
                            mip_level_count: 1,
                            sample_count: 1,
                            dimension: wgpu::TextureDimension::D2,
                            format,
                            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
                            view_formats: &[],
                            texture_binding_view_dimension: None,
                        });
                        reference_pages.insert(tile.texture_id, (bpp, format, ref_texture));
                        readback_full_texture(&device, &queue, texture, bpp)
                            .expect("coalesced texture readback")
                    });
                }
            }

            let mut rgba = Vec::new();
            for (tile, bpp, format, raw) in &placed_tiles {
                let (_, _, ref_texture) = &reference_pages[&tile.texture_id];
                let swizzled = swizzle_upload_data(raw, *format, &mut rgba);
                let row_bytes = tile.bounds.size.width.0 as usize * *bpp;
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: ref_texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d {
                            x: tile.bounds.origin.x.0 as u32,
                            y: tile.bounds.origin.y.0 as u32,
                            z: 0,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    swizzled,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(row_bytes as u32),
                        rows_per_image: None,
                    },
                    wgpu::Extent3d {
                        width: tile.bounds.size.width.0 as u32,
                        height: tile.bounds.size.height.0 as u32,
                        depth_or_array_layers: 1,
                    },
                );
            }

            let mut reference_readbacks = gpui_util::collections::FxHashMap::default();
            for (texture_id, (bpp, _, ref_texture)) in &reference_pages {
                let readback = readback_full_texture(&device, &queue, ref_texture, *bpp)?;
                reference_readbacks.insert(*texture_id, readback);
            }

            for (tile, bpp, format, raw) in &placed_tiles {
                let (coalesced_width, coalesced_bytes) = &coalesced_pages[&tile.texture_id];
                let (reference_width, reference_bytes) = &reference_readbacks[&tile.texture_id];
                let actual =
                    extract_region_bytes(coalesced_bytes, *coalesced_width, *bpp, tile.bounds);
                let uncoalesced =
                    extract_region_bytes(reference_bytes, *reference_width, *bpp, tile.bounds);
                let mut rgba = Vec::new();
                let expected = swizzle_upload_data(raw, *format, &mut rgba);
                assert_eq!(
                    actual, uncoalesced,
                    "coalesced GPU readback diverged from uncoalesced write for {format:?} tile {:?}",
                    tile.bounds
                );
                assert_eq!(
                    actual.as_slice(),
                    expected,
                    "GPU readback diverged from expected swizzled bytes for {format:?} tile {:?}",
                    tile.bounds
                );
            }

            for (texture_id, (_, coalesced_bytes)) in &coalesced_pages {
                let (_, reference_bytes) = &reference_readbacks[texture_id];
                assert_eq!(
                    coalesced_bytes, reference_bytes,
                    "full atlas texture {texture_id:?} differed outside tile bounds (vertical slack leak)"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn mid_shelf_remove_and_gap_uploads_preserve_live_neighbors_and_order() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;

        // Part 1: Gap across a live middle tile on the same shelf (`x = 0..48`, `48..96`, `96..144`, `144..192`).
        {
            let atlas = WgpuAtlas::new(
                device.clone(),
                queue.clone(),
                wgpu::TextureFormat::Rgba8Unorm,
            );
            let slot_size = Size {
                width: DevicePixels(48),
                height: DevicePixels(14),
            };
            let insert = |atlas: &WgpuAtlas, size: Size<DevicePixels>, seed: usize| {
                let raw = deterministic_tile_bytes(seed, size, 4);
                let tile = atlas.state.borrow_mut().backend.insert(
                    AtlasTextureKind::Subpixel,
                    false,
                    size,
                    &raw,
                )?;
                anyhow::Ok((tile, raw))
            };

            let (removable_left, _) = insert(&atlas, slot_size, 101)?;
            let (keeper_mid, keeper_mid_raw) = insert(&atlas, slot_size, 102)?;
            let (removable_mid, _) = insert(&atlas, slot_size, 103)?;
            let (keeper_right, keeper_right_raw) = insert(&atlas, slot_size, 104)?;

            assert_eq!(removable_left.bounds.origin.x, DevicePixels(0));
            assert_eq!(keeper_mid.bounds.origin.x, DevicePixels(48));
            assert_eq!(removable_mid.bounds.origin.x, DevicePixels(96));
            assert_eq!(keeper_right.bounds.origin.x, DevicePixels(144));
            atlas.before_frame();

            // Reuse slot 0 on a different shelf in an intermediate frame so staging memory no
            // longer mirrors the first shelf's earlier bytes.
            insert(
                &atlas,
                Size {
                    width: DevicePixels(160),
                    height: DevicePixels(22),
                },
                999,
            )?;
            atlas.before_frame();

            // Free [0..48) first so `replacement_left` stages at x=0..36, then free [96..144)
            // so `replacement_mid` stages at x=96..132 to the right of `replacement_left` across
            // live `keeper_mid` at [48..96).
            atlas.state.borrow_mut().backend.remove(removable_left);
            let (replacement_left, replacement_left_raw) = insert(
                &atlas,
                Size {
                    width: DevicePixels(36),
                    height: DevicePixels(15),
                },
                201,
            )?;
            atlas.state.borrow_mut().backend.remove(removable_mid);
            let (replacement_mid, replacement_mid_raw) = insert(
                &atlas,
                Size {
                    width: DevicePixels(36),
                    height: DevicePixels(16),
                },
                202,
            )?;
            assert_eq!(replacement_left.bounds.origin.x, DevicePixels(0));
            assert_eq!(replacement_mid.bounds.origin.x, DevicePixels(96));
            assert_eq!(replacement_left.bounds.origin.y, keeper_mid.bounds.origin.y);
            assert_eq!(replacement_mid.bounds.origin.y, keeper_mid.bounds.origin.y);

            atlas.before_frame();

            let (tex_width, full_bytes) = {
                let state = atlas.state.borrow();
                let texture = &state
                    .backend
                    .storage
                    .get(keeper_mid.texture_id)
                    .context("subpixel page exists")?
                    .texture;
                readback_full_texture(&device, &queue, texture, 4)?
            };

            for (label, tile, raw) in [
                ("replacement_left", replacement_left, replacement_left_raw),
                ("keeper_mid", keeper_mid, keeper_mid_raw),
                ("replacement_mid", replacement_mid, replacement_mid_raw),
                ("keeper_right", keeper_right, keeper_right_raw),
            ] {
                let actual = extract_region_bytes(&full_bytes, tex_width, 4, tile.bounds);
                let mut rgba = Vec::new();
                let expected =
                    swizzle_upload_data(&raw, wgpu::TextureFormat::Rgba8Unorm, &mut rgba);
                assert_eq!(
                    actual.as_slice(),
                    expected,
                    "{label} corrupted after gap upload"
                );
            }
        }

        // Part 2: Unflushed remove-and-reuse within the same frame (same shelf + merged vertical shelves).
        {
            let atlas = WgpuAtlas::new(
                device.clone(),
                queue.clone(),
                wgpu::TextureFormat::Bgra8Unorm,
            );
            let full_shelf = Size {
                width: DevicePixels(256),
                height: DevicePixels(16),
            };
            let tile_slot = Size {
                width: DevicePixels(64),
                height: DevicePixels(14),
            };
            let insert_mono = |size: Size<DevicePixels>, fill: u8| {
                let raw = vec![fill; (size.width.0 * size.height.0) as usize];
                let tile = atlas.state.borrow_mut().backend.insert(
                    AtlasTextureKind::Monochrome,
                    false,
                    size,
                    &raw,
                )?;
                anyhow::Ok((tile, raw))
            };

            // Same-shelf unflushed recycle before `before_frame()`: `old_first` and
            // `same_shelf_keeper` coalesce into one active strip [0..128), then `old_first`
            // [0..64) is removed and replaced with `reused_first` [0..48) before flush.
            let (old_first, _) = insert_mono(tile_slot, 0x22)?;
            let (same_shelf_keeper, keeper_raw) = insert_mono(tile_slot, 0x77)?;
            atlas.state.borrow_mut().backend.remove(old_first);
            let (reused_first, reused_raw) = insert_mono(
                Size {
                    width: DevicePixels(48),
                    height: DevicePixels(15),
                },
                0xDD,
            )?;
            assert_eq!(reused_first.bounds.origin, old_first.bounds.origin);

            // Close out the remaining 384px of shelf 0 so `shelf_a*` and `shelf_b*` occupy two
            // complete adjacent 16px shelves (`y = 16..32` and `y = 32..48`) on page 0.
            let mut fillers = Vec::new();
            fillers.push(insert_mono(full_shelf, 0x51)?.0);
            fillers.push(
                insert_mono(
                    Size {
                        width: DevicePixels(128),
                        height: DevicePixels(16),
                    },
                    0x52,
                )?
                .0,
            );
            let (shelf_a1, _) = insert_mono(full_shelf, 0x31)?;
            let (shelf_a2, _) = insert_mono(full_shelf, 0x32)?;
            let (shelf_b1, _) = insert_mono(full_shelf, 0x41)?;
            let (shelf_b2, _) = insert_mono(full_shelf, 0x42)?;
            loop {
                let (tile, _) = insert_mono(full_shelf, 0x55)?;
                if tile.texture_id != same_shelf_keeper.texture_id {
                    atlas.state.borrow_mut().backend.remove(tile);
                    break;
                }
                fillers.push(tile);
            }
            for stale in [shelf_a1, shelf_a2, shelf_b1, shelf_b2] {
                atlas.state.borrow_mut().backend.remove(stale);
            }
            let (merged_tall, merged_raw) = insert_mono(
                Size {
                    width: DevicePixels(200),
                    height: DevicePixels(30),
                },
                0xCC,
            )?;
            assert_eq!(merged_tall.texture_id, same_shelf_keeper.texture_id);

            atlas.before_frame();

            let (tex_width, full_bytes) = {
                let state = atlas.state.borrow();
                let texture = &state
                    .backend
                    .storage
                    .get(same_shelf_keeper.texture_id)
                    .context("monochrome page exists")?
                    .texture;
                readback_full_texture(&device, &queue, texture, 1)?
            };

            assert_eq!(
                extract_region_bytes(&full_bytes, tex_width, 1, reused_first.bounds),
                reused_raw
            );
            assert_eq!(
                extract_region_bytes(&full_bytes, tex_width, 1, same_shelf_keeper.bounds),
                keeper_raw
            );
            assert_eq!(
                extract_region_bytes(&full_bytes, tex_width, 1, merged_tall.bounds),
                merged_raw
            );
            let _ = fillers;
        }

        Ok(())
    }

    #[test]
    fn staging_buffers_reuse_warm_capacity_and_shrink_after_sustained_low_usage()
    -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);

        let stage_burst = |atlas: &WgpuAtlas, base: usize| -> anyhow::Result<Vec<AtlasTile>> {
            let mut tiles = Vec::new();
            for shelf_step in 0..8usize {
                let height = 12 + (shelf_step as i32) * 8;
                let size = Size {
                    width: DevicePixels(32),
                    height: DevicePixels(height),
                };
                let bytes = vec![(base + shelf_step) as u8; (32 * height * 4) as usize];
                let tile = atlas.state.borrow_mut().backend.insert(
                    AtlasTextureKind::Polychrome,
                    false,
                    size,
                    &bytes,
                )?;
                tiles.push(tile);
            }
            let image_size = Size {
                width: DevicePixels(128),
                height: DevicePixels(64),
            };
            let image_bytes = vec![0xABu8; 128 * 64 * 4];
            for _ in 0..6usize {
                let tile = atlas.state.borrow_mut().backend.insert(
                    AtlasTextureKind::Polychrome,
                    true,
                    image_size,
                    &image_bytes,
                )?;
                tiles.push(tile);
            }
            Ok(tiles)
        };

        let first_burst = stage_burst(&atlas, 1)?;
        atlas.before_frame();
        let (warm_shelf_cap, warm_shelf_ptr, warm_image_cap, warm_image_ptr) = {
            let backend = &atlas.state.borrow().backend;
            (
                backend.shelf_strips.bytes.capacity(),
                backend.shelf_strips.bytes.as_ptr(),
                backend.image_strip.capacity_bytes(),
                backend.image_strip.pixels.as_ptr(),
            )
        };
        assert!(warm_shelf_cap >= 256 * 1024);
        assert!(warm_image_cap >= 192 * 1024);

        for tile in first_burst {
            atlas.state.borrow_mut().backend.remove(tile);
        }
        let second_burst = stage_burst(&atlas, 2)?;
        atlas.before_frame();
        {
            let backend = &atlas.state.borrow().backend;
            assert_eq!(backend.shelf_strips.bytes.capacity(), warm_shelf_cap);
            assert_eq!(backend.shelf_strips.bytes.as_ptr(), warm_shelf_ptr);
            assert_eq!(backend.image_strip.capacity_bytes(), warm_image_cap);
            assert_eq!(backend.image_strip.pixels.as_ptr(), warm_image_ptr);
        }

        // Brief dip (< 64 frames) followed by a high-usage frame must preserve warm capacity.
        for _ in 0..(gpui::SHRINK_FRAMES - 1) {
            atlas.before_frame();
        }
        {
            let backend = &atlas.state.borrow().backend;
            assert_eq!(backend.shelf_strips.bytes.capacity(), warm_shelf_cap);
            assert_eq!(backend.image_strip.capacity_bytes(), warm_image_cap);
        }

        for tile in second_burst {
            atlas.state.borrow_mut().backend.remove(tile);
        }
        let third_burst = stage_burst(&atlas, 3)?;
        atlas.before_frame();
        for _ in 0..(gpui::SHRINK_FRAMES - 1) {
            atlas.before_frame();
        }
        {
            let backend = &atlas.state.borrow().backend;
            assert_eq!(backend.shelf_strips.bytes.capacity(), warm_shelf_cap);
            assert_eq!(backend.image_strip.capacity_bytes(), warm_image_cap);
        }

        // 64th consecutive idle frame shrinks shelf staging to 16 KiB and releases unused image_strip.
        atlas.before_frame();
        {
            let backend = &atlas.state.borrow().backend;
            assert_eq!(backend.shelf_strips.bytes.capacity(), MAX_IDLE_BUFFER_BYTES);
            assert_eq!(backend.image_strip.capacity_bytes(), 0);
        }

        // Sustained non-zero low usage shrinks to `next_power_of_two(peak_low_bytes * 2).max(16 KiB)`.
        for tile in third_burst {
            atlas.state.borrow_mut().backend.remove(tile);
        }
        let fourth_burst = stage_burst(&atlas, 4)?;
        atlas.before_frame();
        for tile in fourth_burst {
            atlas.state.borrow_mut().backend.remove(tile);
        }

        let small_glyph_size = Size {
            width: DevicePixels(12),
            height: DevicePixels(20), // 24px monochrome shelf * 1024 or 512 pitch => <= 24 KiB
        };
        let small_glyph = [0x5Au8; 12 * 20];
        let small_image_size = Size {
            width: DevicePixels(64),
            height: DevicePixels(64), // 16 KiB => target 32 KiB
        };
        let small_image = [0x3Cu8; 64 * 64 * 4];

        for frame in 0..gpui::SHRINK_FRAMES {
            let glyph_tile = atlas.state.borrow_mut().backend.insert(
                AtlasTextureKind::Monochrome,
                false,
                small_glyph_size,
                &small_glyph,
            )?;
            let image_tile = atlas.state.borrow_mut().backend.insert(
                AtlasTextureKind::Polychrome,
                true,
                small_image_size,
                &small_image,
            )?;
            atlas.before_frame();
            atlas.state.borrow_mut().backend.remove(glyph_tile);
            atlas.state.borrow_mut().backend.remove(image_tile);

            if frame + 1 < gpui::SHRINK_FRAMES {
                let backend = &atlas.state.borrow().backend;
                assert_eq!(backend.shelf_strips.bytes.capacity(), warm_shelf_cap);
                assert!(backend.image_strip.capacity_bytes() >= 192 * 1024);
            }
        }
        {
            let backend = &atlas.state.borrow().backend;
            // 24px shelf on 512px monochrome page reserves 24 * 512 = 12 KiB -> target 32 KiB.
            assert_eq!(backend.shelf_strips.bytes.capacity(), 32 * 1024);
            // 64x64 RGBA image stages 16 KiB -> target next_power_of_two(32 KiB) = 32 KiB.
            assert_eq!(backend.image_strip.capacity_bytes(), 32 * 1024);
        }

        Ok(())
    }

    #[test]
    fn clear_and_device_lost_discard_pending_multi_shelf_strips_cleanly() -> anyhow::Result<()> {
        let (instance, adapter, device, queue) = test_device(None)?;
        let bgra_context = WgpuContext::from_native_adapter_and_device(
            instance,
            adapter,
            device,
            queue,
            false,
            wgpu::TextureFormat::Bgra8Unorm,
        );
        let (instance2, adapter2, device2, queue2) = test_device(None)?;
        let rgba_context = WgpuContext::from_native_adapter_and_device(
            instance2,
            adapter2,
            device2,
            queue2,
            false,
            wgpu::TextureFormat::Rgba8Unorm,
        );

        let atlas = WgpuAtlas::from_context(&bgra_context);
        let stage_multi_shelf = |atlas: &WgpuAtlas| -> anyhow::Result<Vec<AtlasTile>> {
            let mut tiles = Vec::new();
            for (kind, bpp) in [
                (AtlasTextureKind::Monochrome, 1usize),
                (AtlasTextureKind::Subpixel, 4usize),
                (AtlasTextureKind::Polychrome, 4usize),
            ] {
                for height in [12, 22, 30] {
                    let size = Size {
                        width: DevicePixels(14),
                        height: DevicePixels(height),
                    };
                    let bytes = vec![0x99u8; 14 * height as usize * bpp];
                    tiles.push(
                        atlas
                            .state
                            .borrow_mut()
                            .backend
                            .insert(kind, false, size, &bytes)?,
                    );
                }
            }
            Ok(tiles)
        };

        // Multi-slot unreferenced texture removal returns pending upload & padding bytes to 0.
        let initial_tiles = stage_multi_shelf(&atlas)?;
        {
            let backend = &atlas.state.borrow().backend;
            let active_count = backend
                .shelf_strips
                .slots
                .iter()
                .filter(|slot| slot.active.is_some())
                .count();
            assert_eq!(active_count, 9);
            assert!(backend.pending_upload_bytes > 0);
            assert!(backend.pending_upload_padding_bytes > 0);
        }
        for tile in initial_tiles {
            atlas.state.borrow_mut().backend.remove(tile);
        }
        {
            let backend = &atlas.state.borrow().backend;
            assert!(!backend.shelf_strips.has_active_slots());
            assert_eq!(backend.pending_upload_bytes, 0);
            assert_eq!(backend.pending_upload_padding_bytes, 0);
        }

        // `clear()` drops active multi-shelf strips without emitting stale writes on `before_frame()`.
        stage_multi_shelf(&atlas)?;
        reset_test_write_calls();
        atlas.clear();
        {
            let backend = &atlas.state.borrow().backend;
            assert!(!backend.shelf_strips.has_active_slots());
            assert_eq!(backend.shelf_strips.used_len, 0);
            assert_eq!(backend.pending_upload_bytes, 0);
            assert_eq!(backend.pending_upload_padding_bytes, 0);
        }
        atlas.before_frame();
        assert_eq!(take_test_write_calls(), 0);

        // `handle_device_lost()` drops active multi-shelf strips and switches format cleanly.
        stage_multi_shelf(&atlas)?;
        reset_test_write_calls();
        atlas.handle_device_lost(&rgba_context);
        {
            let backend = &atlas.state.borrow().backend;
            assert!(!backend.shelf_strips.has_active_slots());
            assert_eq!(backend.shelf_strips.used_len, 0);
            assert_eq!(backend.pending_upload_bytes, 0);
            assert_eq!(backend.pending_upload_padding_bytes, 0);
        }
        atlas.before_frame();
        assert_eq!(take_test_write_calls(), 0);

        let rgba_size = Size {
            width: DevicePixels(10),
            height: DevicePixels(14),
        };
        let bgra_input = [0x10u8, 0x20, 0x30, 0xFF].repeat(10 * 14);
        let tile = atlas.state.borrow_mut().backend.insert(
            AtlasTextureKind::Polychrome,
            false,
            rgba_size,
            &bgra_input,
        )?;
        atlas.before_frame();
        let (tex_width, full_bytes) = {
            let state = atlas.state.borrow();
            let texture = &state
                .backend
                .storage
                .get(tile.texture_id)
                .context("new rgba page exists")?
                .texture;
            readback_full_texture(&rgba_context.device, &rgba_context.queue, texture, 4)?
        };
        let actual = extract_region_bytes(&full_bytes, tex_width, 4, tile.bounds);
        assert!(
            actual
                .chunks_exact(4)
                .all(|pixel| pixel == [0x30, 0x20, 0x10, 0xFF])
        );
        Ok(())
    }
}
