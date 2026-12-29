use anyhow::Context as _;
use windows::Win32::Graphics::{
    Direct3D11::{
        D3D11_BIND_SHADER_RESOURCE, D3D11_BOX, D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT,
        ID3D11Device, ID3D11DeviceContext, ID3D11ShaderResourceView, ID3D11Texture2D,
    },
    Dxgi::Common::{
        DXGI_FORMAT, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_SAMPLE_DESC,
    },
};

use gpui::{
    AtlasBackend, AtlasChanges, AtlasPage, AtlasState, AtlasTextureId, AtlasTextureKind,
    AtlasTextureStorage, AtlasTile, Bounds, BufferRetention, DEFAULT_ATLAS_SIZE, DevicePixels,
    HALF_WIDTH_ATLAS_SIZE, INITIAL_NON_IMAGE_ATLAS_SIZE, MAX_IDLE_BUFFER_BYTES, Point, SharedAtlas,
    Size, atlas_texture_byte_size, is_dedicated_atlas_size, is_valid_atlas_tile_size,
    validate_atlas_tile_upload,
};

use crate::directx_devices::max_texture_dimension;

const INITIAL_GLYPH_ROWS: DevicePixels = DevicePixels(128);
const OPEN_SHELF_SLOTS: usize = 16;
const RECENT_IMAGE_SHELVES: usize = 8;
// A fixed row pitch per shelf slot lets neighbouring tiles append without moving earlier pixels.
const MAX_SHELF_STRIP_PITCH: usize = 2048;
const MAX_SHELF_STRIP_HEIGHT: i32 = 128;
const MAX_SHELF_STAGING_BYTES: usize = 2 * 1024 * 1024;

fn texture_format(kind: AtlasTextureKind) -> DXGI_FORMAT {
    match kind {
        AtlasTextureKind::Monochrome => DXGI_FORMAT_R8_UNORM,
        AtlasTextureKind::Polychrome => DXGI_FORMAT_B8G8R8A8_UNORM,
        AtlasTextureKind::Subpixel => DXGI_FORMAT_R8G8B8A8_UNORM,
    }
}

pub(crate) struct DirectXAtlas {
    state: SharedAtlas<DirectXAtlasTextures>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum GlyphUploads {
    Direct,
    Batched,
}

#[derive(Clone, Copy, Debug)]
struct RecentImageShelf {
    texture_id: AtlasTextureId,
    bounds: Bounds<DevicePixels>,
    shelf_height: DevicePixels,
    was_staged: bool,
    last_used_tick: u64,
}

#[derive(Default)]
struct RecentImageShelves {
    entries: [Option<RecentImageShelf>; RECENT_IMAGE_SHELVES],
    tick: u64,
}

impl RecentImageShelves {
    fn clear(&mut self) {
        self.entries = [None; RECENT_IMAGE_SHELVES];
    }

    fn discard(&mut self, id: AtlasTextureId) {
        for slot in &mut self.entries {
            if slot.is_some_and(|entry| entry.texture_id == id) {
                *slot = None;
            }
        }
    }

    /// Returns whether `tile` continues an active image shelf so multi-tile image uploads coalesce
    /// while isolated single images skip the CPU staging copy.
    fn follows(&mut self, tile: AtlasTile, shelf_height: DevicePixels) -> bool {
        self.tick = self.tick.wrapping_add(1);
        let tick = self.tick;
        let bounds = tile.bounds;

        if let Some(entry) = self.entries.iter_mut().flatten().find(|entry| {
            if entry.texture_id != tile.texture_id || entry.shelf_height != shelf_height {
                return false;
            }
            let same_row =
                entry.bounds.top() == bounds.top() && entry.bounds.right() == bounds.left();
            let next_row =
                entry.was_staged && entry.bounds.bottom() == bounds.top() && bounds.left().0 == 0;
            same_row || next_row
        }) {
            entry.bounds = bounds;
            entry.was_staged = true;
            entry.last_used_tick = tick;
            return true;
        }

        let target_slot = self
            .entries
            .iter()
            .position(Option::is_none)
            .unwrap_or_else(|| {
                self.entries
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, slot)| slot.map_or(0, |entry| entry.last_used_tick))
                    .map_or(0, |(index, _)| index)
            });
        self.entries[target_slot] = Some(RecentImageShelf {
            texture_id: tile.texture_id,
            bounds,
            shelf_height,
            was_staged: false,
            last_used_tick: tick,
        });
        false
    }
}

struct DirectXAtlasTextures {
    glyph_uploads: GlyphUploads,
    device: ID3D11Device,
    device_context: ID3D11DeviceContext,
    storage: AtlasTextureStorage<DirectXAtlasTexture>,
    max_size: Size<DevicePixels>,
    changes: AtlasChanges,
    recent_images: RecentImageShelves,
    shelf_strips: ShelfUploadStaging,
    #[cfg(test)]
    upload_count: usize,
}

struct AtlasUploadContext<'a> {
    storage: &'a AtlasTextureStorage<DirectXAtlasTexture>,
    device_context: &'a ID3D11DeviceContext,
    #[cfg(test)]
    upload_count: &'a mut usize,
}

impl AtlasUploadContext<'_> {
    fn upload(
        &mut self,
        id: AtlasTextureId,
        bounds: Bounds<DevicePixels>,
        bytes: &[u8],
        row_pitch: u32,
    ) {
        if let Some(texture) = self.storage.get(id) {
            texture.upload(self.device_context, bounds, bytes, row_pitch);
            #[cfg(test)]
            {
                *self.upload_count += 1;
            }
        }
    }
}

struct DirectXAtlasTexture {
    page: AtlasPage,
    backing: AtlasBacking,
}

struct AtlasBacking {
    size: Size<DevicePixels>,
    texture: ID3D11Texture2D,
    view: ID3D11ShaderResourceView,
}

impl DirectXAtlas {
    pub(crate) fn new(
        device: &ID3D11Device,
        device_context: &ID3D11DeviceContext,
        glyph_uploads: GlyphUploads,
    ) -> Self {
        DirectXAtlas {
            state: SharedAtlas::new(DirectXAtlasTextures {
                glyph_uploads,
                device: device.clone(),
                device_context: device_context.clone(),
                storage: AtlasTextureStorage::default(),
                max_size: max_texture_size(device),
                changes: AtlasChanges::default(),
                recent_images: RecentImageShelves::default(),
                shelf_strips: ShelfUploadStaging::default(),
                #[cfg(test)]
                upload_count: 0,
            }),
        }
    }

    /// Runs `remove`, and destroys the textures that it emptied. D3D11 only destroys released
    /// objects at the next flush or present, which may never come if the window went idle.
    fn remove_tiles(&self, remove: impl FnOnce(&mut AtlasState<DirectXAtlasTextures>)) {
        let mut state = self.state.borrow_mut();
        let count = state.backend.storage.free_slot_count();
        remove(&mut state);
        if state.backend.storage.free_slot_count() > count {
            // SAFETY: the immediate context is alive and only used on this thread. A flush
            // submits what it recorded and leaves the bound state alone.
            unsafe { state.backend.device_context.Flush() };
        }
    }

    /// Returns the view backing `id`, or `None` once every tile in it has been
    /// removed. A scene can still reference such a texture when a cached view
    /// replays a paint from before the image was dropped, so callers must skip
    /// those sprites rather than assume the texture exists.
    pub(crate) fn get_texture_view(
        &self,
        id: AtlasTextureId,
    ) -> Option<[Option<ID3D11ShaderResourceView>; 1]> {
        let mut state = self.state.borrow_mut();
        state.backend.recent_images.discard(id);
        state.backend.flush_texture(id);
        let texture = state.backend.storage.get(id)?;
        Some([Some(texture.backing.view.clone())])
    }

    /// Whether the atlas changed since [`take_changes`](Self::take_changes) was last called.
    pub(crate) fn has_changes(&self) -> bool {
        !self.state.borrow().backend.changes.is_empty()
    }

    /// Returns what changed in the atlas since the last call.
    pub(crate) fn take_changes(&self) -> AtlasChanges {
        std::mem::take(&mut self.state.borrow_mut().backend.changes)
    }

    /// Flushes any remaining staged writes at the end of a rendered frame and shrinks oversized
    /// CPU staging buffers once they stay mostly idle.
    pub(crate) fn finish_frame(&self) {
        self.state.borrow_mut().backend.finish_frame();
    }

    pub(crate) fn handle_device_lost(
        &self,
        device: &ID3D11Device,
        device_context: &ID3D11DeviceContext,
        glyph_uploads: GlyphUploads,
    ) {
        self.state.borrow_mut().clear(|textures| {
            textures.glyph_uploads = glyph_uploads;
            textures.device = device.clone();
            textures.device_context = device_context.clone();
            textures.storage.clear();
            textures.max_size = max_texture_size(device);
            textures.changes = AtlasChanges::Everything;
            textures.recent_images.clear();
            textures.shelf_strips.clear();
            textures.shelf_strips.release();
        });
    }

    /// Flushes any staged tile writes and releases the CPU staging buffers used to batch uploads.
    pub(crate) fn release_staging_buffers(&self) -> bool {
        self.state.borrow_mut().backend.release_staging_buffers()
    }

    #[cfg(test)]
    pub(crate) fn staging_buffer_bytes(&self) -> usize {
        self.state.borrow().backend.shelf_strips.capacity_bytes()
    }

    #[cfg(test)]
    pub(crate) fn upload_count(&self) -> usize {
        self.state.borrow().backend.upload_count
    }
}

gpui::delegate_platform_atlas!(
    DirectXAtlas,
    state,
    remove: |this, key| this.remove_tiles(|state| state.remove(key)),
    remove_where: |this, predicate| this.remove_tiles(|state| state.remove_where(predicate)),
);

impl AtlasBackend for DirectXAtlasTextures {
    fn max_texture_dimension(&self) -> DevicePixels {
        self.max_size.width
    }

    fn insert(
        &mut self,
        kind: AtlasTextureKind,
        is_image: bool,
        size: Size<DevicePixels>,
        bytes: &[u8],
    ) -> anyhow::Result<AtlasTile> {
        // `UpdateSubresource` trusts the size of the tile, so the driver would read past the end
        // of a shorter slice.
        let required = validate_atlas_tile_upload(kind, size, bytes)?;
        let (tile, shelf_height) = self.allocate(size, kind, is_image)?;
        let pixel_bytes = kind.bytes_per_pixel();
        let row_bytes = (size.width.0 as usize).saturating_mul(pixel_bytes);
        let (dedicated, texture_width) = {
            let texture = self
                .storage
                .get(tile.texture_id)
                .ok_or_else(|| anyhow::anyhow!("allocated tile refers to a missing texture"))?;
            (texture.page.dedicated, texture.page.size().width.0 as usize)
        };
        let pitch = shelf_strip_pitch(texture_width, pixel_bytes);

        let can_stage_shelf = self.glyph_uploads == GlyphUploads::Batched
            && !dedicated
            && shelf_height.0 > 0
            && shelf_height.0 <= MAX_SHELF_STRIP_HEIGHT
            && tile.bounds.size.height <= shelf_height
            && row_bytes <= pitch / 2;
        let stage_tile = can_stage_shelf
            && (!is_image
                || (kind == AtlasTextureKind::Polychrome
                    && self.recent_images.follows(tile, shelf_height)));

        if stage_tile {
            let mut uploader = AtlasUploadContext {
                storage: &self.storage,
                device_context: &self.device_context,
                #[cfg(test)]
                upload_count: &mut self.upload_count,
            };
            self.shelf_strips.stage(
                tile,
                shelf_height,
                pixel_bytes,
                pitch,
                &bytes[..required],
                &mut uploader,
            );
        } else {
            self.flush_texture(tile.texture_id);
            let mut uploader = AtlasUploadContext {
                storage: &self.storage,
                device_context: &self.device_context,
                #[cfg(test)]
                upload_count: &mut self.upload_count,
            };
            uploader.upload(
                tile.texture_id,
                tile.bounds,
                &bytes[..required],
                size.width.to_bytes(pixel_bytes as u8),
            );
        }
        self.changes.add(tile.texture_id, tile.bounds);
        Ok(tile)
    }

    fn remove(&mut self, tile: AtlasTile) {
        let id = tile.texture_id;
        let Some(texture) = self.storage.get_mut(id) else {
            return;
        };
        texture.page.deallocate(tile.tile_id, tile.bounds.size);
        if texture.page.is_unreferenced() {
            self.recent_images.discard(id);
            self.shelf_strips.discard(id);
            self.storage.remove_slot(id);
            self.changes.add_texture(id);
        }
    }

    fn texture_bytes(&self, texture_id: AtlasTextureId) -> usize {
        self.storage.get(texture_id).map_or(0, |texture| {
            atlas_texture_byte_size(texture_id.kind, texture.backing.size)
        })
    }

    fn sparse_packed_textures(
        &self,
        can_evict: &mut dyn FnMut(AtlasTextureId) -> bool,
    ) -> Vec<AtlasTextureId> {
        self.storage
            .sparse_packed_textures(|texture| &texture.page, can_evict)
    }

    fn trim(&mut self) {
        self.release_staging_buffers();
    }
}

impl DirectXAtlasTextures {
    fn finish_frame(&mut self) {
        self.flush_all_strips();
        self.recent_images.clear();
        self.shelf_strips.finish_frame();
    }

    fn release_staging_buffers(&mut self) -> bool {
        let had_staged = self.shelf_strips.has_active_slots();
        self.flush_all_strips();
        self.recent_images.clear();
        let had_bytes = self.shelf_strips.capacity_bytes() > 0;
        self.shelf_strips.release();
        had_staged || had_bytes
    }

    fn flush_texture(&mut self, id: AtlasTextureId) {
        let mut uploader = AtlasUploadContext {
            storage: &self.storage,
            device_context: &self.device_context,
            #[cfg(test)]
            upload_count: &mut self.upload_count,
        };
        self.shelf_strips.flush_if_target(id, &mut uploader);
    }

    fn flush_all_strips(&mut self) {
        let mut uploader = AtlasUploadContext {
            storage: &self.storage,
            device_context: &self.device_context,
            #[cfg(test)]
            upload_count: &mut self.upload_count,
        };
        self.shelf_strips.flush_all(&mut uploader);
    }

    fn allocate(
        &mut self,
        size: Size<DevicePixels>,
        texture_kind: AtlasTextureKind,
        is_image: bool,
    ) -> anyhow::Result<(AtlasTile, DevicePixels)> {
        anyhow::ensure!(
            is_valid_atlas_tile_size(size, self.max_size),
            "invalid atlas tile size: {size:?}"
        );
        let dedicated = is_dedicated_atlas_size(size);
        if !dedicated {
            let allocated = self.storage[texture_kind]
                .iter_mut()
                .rev()
                .filter(|texture| texture.page.can_pack(is_image))
                .find_map(|texture| {
                    let (tile, shelf_height) = texture.page.allocate_with_shelf_height(size)?;
                    let needs_grow = tile.bounds.bottom() > texture.backing.size.height;
                    Some((tile, shelf_height, needs_grow))
                });
            if let Some((tile, shelf_height, needs_grow)) = allocated {
                if needs_grow {
                    // Flush any staged tiles in the old backing rows before `grow` copies them
                    // into the taller texture.
                    self.flush_texture(tile.texture_id);
                    let texture = self.storage.get_mut(tile.texture_id).ok_or_else(|| {
                        anyhow::anyhow!("allocated tile refers to a missing texture")
                    })?;
                    texture
                        .backing
                        .grow(&self.device, &self.device_context, texture_kind)
                        .inspect_err(|_| {
                            texture.page.deallocate(tile.tile_id, tile.bounds.size);
                        })?;
                }
                return Ok((tile, shelf_height));
            }
        }

        self.push_texture(size, texture_kind, dedicated, is_image)
    }

    fn packed_page_size(
        &self,
        kind: AtlasTextureKind,
        is_image: bool,
        tile_width: DevicePixels,
    ) -> Size<DevicePixels> {
        let mut pages = self.storage[kind]
            .iter()
            .filter(|texture| texture.page.can_pack(is_image));
        if !is_image && pages.next().is_none() {
            return INITIAL_NON_IMAGE_ATLAS_SIZE;
        }
        if is_image
            && tile_width.0 >= 16
            && HALF_WIDTH_ATLAS_SIZE.width.0 % tile_width.0 == 0
            && pages.nth(1).is_none()
        {
            return HALF_WIDTH_ATLAS_SIZE;
        }
        DEFAULT_ATLAS_SIZE
    }

    fn push_texture(
        &mut self,
        min_size: Size<DevicePixels>,
        kind: AtlasTextureKind,
        dedicated: bool,
        is_image: bool,
    ) -> anyhow::Result<(AtlasTile, DevicePixels)> {
        let size = if dedicated {
            min_size.min(&self.max_size)
        } else {
            self.packed_page_size(kind, is_image, min_size.width)
                .min(&self.max_size)
        };
        // Keep the allocator's full page so the tile positions and batch boundaries
        // are independent of how many rows currently have storage on the device.
        let mut backing_size = size;
        if !dedicated
            && !is_image
            && size == INITIAL_NON_IMAGE_ATLAS_SIZE
            && min_size.height <= INITIAL_GLYPH_ROWS
        {
            backing_size.height = INITIAL_GLYPH_ROWS;
        }
        let backing = AtlasBacking::new(&self.device, kind, backing_size)?;
        let mut texture = DirectXAtlasTexture {
            page: self
                .storage
                .new_page(kind, size, dedicated, is_image, false),
            backing,
        };
        let (tile, shelf_height) = texture
            .page
            .allocate_with_shelf_height(min_size)
            .context("tile did not fit a new atlas page")?;
        self.changes.add_texture(texture.page.id);
        self.storage[kind].insert_at_next_index(texture);
        Ok((tile, shelf_height))
    }
}

fn shelf_strip_pitch(texture_width: usize, pixel_bytes: usize) -> usize {
    texture_width
        .saturating_mul(pixel_bytes)
        .clamp(pixel_bytes.max(1), MAX_SHELF_STRIP_PITCH)
}

fn write_shelf_tile_rows(
    slot_bytes: &mut [u8],
    pitch: usize,
    offset: usize,
    row_bytes: usize,
    bytes: &[u8],
) {
    for (dst_row, src_row) in slot_bytes
        .chunks_exact_mut(pitch)
        .zip(bytes.chunks_exact(row_bytes))
    {
        dst_row[offset..offset + row_bytes].copy_from_slice(src_row);
    }
}

fn rounded_shrink_target(target_bytes: usize, capacity_bytes: usize) -> Option<usize> {
    let target = target_bytes
        .checked_next_power_of_two()
        .unwrap_or(usize::MAX)
        .max(MAX_IDLE_BUFFER_BYTES);
    (target < capacity_bytes).then_some(target)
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
    fn capacity_bytes(&self) -> usize {
        self.bytes.capacity()
    }

    fn stage(
        &mut self,
        tile: AtlasTile,
        shelf_height: DevicePixels,
        pixel_bytes: usize,
        pitch: usize,
        bytes: &[u8],
        uploader: &mut AtlasUploadContext<'_>,
    ) {
        let id = tile.texture_id;
        let bounds = tile.bounds;
        for slot_index in 0..OPEN_SHELF_SLOTS {
            if self.slots[slot_index]
                .active
                .is_some_and(|active| active.overlaps_shelf_box(id, bounds, shelf_height))
            {
                self.flush_slot(slot_index, uploader);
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
            write_shelf_tile_rows(slot_bytes, active.pitch, offset, row_bytes, bytes);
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
            active.last_used_tick = tick;
            slot.active = Some(active);
            return;
        }

        let needed_len = (shelf_height.0 as usize).saturating_mul(pitch);
        let slot_index = if let Some(predecessor_index) = self.slots.iter().position(|slot| {
            slot.active
                .is_some_and(|active| active.follows_on_same_shelf(id, bounds, shelf_height))
        }) {
            self.flush_slot(predecessor_index, uploader);
            predecessor_index
        } else {
            self.acquire_free_slot(needed_len, uploader)
        };

        let slot_index = self.reserve_slot_buffer(slot_index, needed_len, uploader);
        let slot = &mut self.slots[slot_index];
        let slot_bytes =
            &mut self.bytes[slot.buffer_offset..slot.buffer_offset + slot.reserved_len];
        write_shelf_tile_rows(slot_bytes, pitch, 0, row_bytes, bytes);

        slot.active = Some(ActiveShelfStrip {
            texture_id: id,
            origin: bounds.origin,
            width: bounds.size.width,
            height: bounds.size.height,
            shelf_height,
            pixel_bytes,
            pitch,
            last_used_tick: tick,
        });
    }

    fn acquire_free_slot(
        &mut self,
        needed_len: usize,
        uploader: &mut AtlasUploadContext<'_>,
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
        self.flush_slot(victim_index, uploader);
        victim_index
    }

    fn reserve_slot_buffer(
        &mut self,
        mut slot_index: usize,
        needed_len: usize,
        uploader: &mut AtlasUploadContext<'_>,
    ) -> usize {
        if self.slots[slot_index].reserved_len >= needed_len {
            return slot_index;
        }

        let is_tail = self.slots[slot_index].reserved_len > 0
            && self.slots[slot_index].buffer_offset + self.slots[slot_index].reserved_len
                == self.used_len;
        if is_tail {
            let new_used = self.slots[slot_index].buffer_offset + needed_len;
            if new_used <= MAX_SHELF_STAGING_BYTES {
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
            self.flush_all(uploader);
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

    fn discard(&mut self, id: AtlasTextureId) {
        if self.used_len == 0 {
            return;
        }
        for slot in &mut self.slots {
            if slot.active.is_some_and(|active| active.texture_id == id) {
                slot.active = None;
            }
        }
        if !self.has_active_slots() {
            self.clear();
        }
    }

    fn flush_if_target(&mut self, id: AtlasTextureId, uploader: &mut AtlasUploadContext<'_>) {
        if self.used_len == 0 {
            return;
        }
        for slot_index in 0..OPEN_SHELF_SLOTS {
            if self.slots[slot_index]
                .active
                .is_some_and(|active| active.texture_id == id)
            {
                self.flush_slot(slot_index, uploader);
            }
        }
        if !self.has_active_slots() {
            self.clear();
        }
    }

    fn flush_all(&mut self, uploader: &mut AtlasUploadContext<'_>) {
        if self.used_len == 0 {
            return;
        }
        for slot_index in 0..OPEN_SHELF_SLOTS {
            if self.slots[slot_index].active.is_some() {
                self.flush_slot(slot_index, uploader);
            }
        }
        self.clear();
    }

    fn flush_slot(&mut self, slot_index: usize, uploader: &mut AtlasUploadContext<'_>) {
        let Some(active) = self.slots[slot_index].active.take() else {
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
        uploader.upload(
            active.texture_id,
            active.bounds(),
            data,
            active.pitch as u32,
        );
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

    fn release(&mut self) {
        debug_assert!(!self.has_active_slots() && self.used_len == 0);
        self.bytes = Vec::new();
        self.reset_retention();
    }
}

impl AtlasBacking {
    fn new(
        device: &ID3D11Device,
        kind: AtlasTextureKind,
        size: Size<DevicePixels>,
    ) -> anyhow::Result<Self> {
        let pixel_format = texture_format(kind);
        let texture_desc = D3D11_TEXTURE2D_DESC {
            Width: size.width.0 as u32,
            Height: size.height.0 as u32,
            MipLevels: 1,
            ArraySize: 1,
            Format: pixel_format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
            CPUAccessFlags: 0,
            MiscFlags: 0,
        };
        let mut texture = None;
        let mut view = None;
        // SAFETY: the descriptor and both out parameters live through the calls. The
        // default view covers the single mip of this shader-readable texture.
        unsafe {
            device.CreateTexture2D(&texture_desc, None, Some(&mut texture))?;
            let texture = texture.context("CreateTexture2D returned no atlas texture")?;
            device.CreateShaderResourceView(&texture, None, Some(&mut view))?;
            let view = view.context("CreateShaderResourceView returned no atlas view")?;
            Ok(Self {
                size,
                texture,
                view,
            })
        }
    }

    fn grow(
        &mut self,
        device: &ID3D11Device,
        context: &ID3D11DeviceContext,
        kind: AtlasTextureKind,
    ) -> anyhow::Result<()> {
        let new = Self::new(device, kind, INITIAL_NON_IMAGE_ATLAS_SIZE)?;
        // SAFETY: only the short first page can grow. Both textures have the same
        // format and width and the old mip fits in the taller one at (0, 0).
        unsafe {
            context.CopySubresourceRegion(&new.texture, 0, 0, 0, 0, &self.texture, 0, None);
        }
        // Recorded sprites use texel coordinates and shaders query the current view's
        // dimensions. Copy before uploading the tile that crosses the old bottom.
        *self = new;
        Ok(())
    }
}

impl DirectXAtlasTexture {
    fn upload(
        &self,
        device_context: &ID3D11DeviceContext,
        bounds: Bounds<DevicePixels>,
        bytes: &[u8],
        row_pitch: u32,
    ) {
        if bounds.size.width.0 <= 0 || bounds.size.height.0 <= 0 {
            return;
        }
        let width = bounds
            .size
            .width
            .to_bytes(self.page.id.kind.bytes_per_pixel() as u8);
        assert!(row_pitch >= width);
        assert!(
            bytes.len()
                >= (bounds.size.height.0 as usize - 1) * row_pitch as usize + width as usize
        );
        // SAFETY: `insert` checked that `bytes` covers every row of the box, which `allocate`
        // placed inside this texture.
        unsafe {
            device_context.UpdateSubresource(
                &self.backing.texture,
                0,
                Some(&D3D11_BOX {
                    left: bounds.left().0 as u32,
                    top: bounds.top().0 as u32,
                    front: 0,
                    right: bounds.right().0 as u32,
                    bottom: bounds.bottom().0 as u32,
                    back: 1,
                }),
                bytes.as_ptr() as _,
                row_pitch,
                0,
            );
        }
    }
}

fn max_texture_size(device: &ID3D11Device) -> Size<DevicePixels> {
    let dimension = DevicePixels(max_texture_dimension(device) as i32);
    Size::new(dimension, dimension)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{
        AtlasKey, FontId, GlyphId, ImageId, Pixels, PlatformAtlas, Point, RenderGlyphParams,
        RenderImageParams, SHRINK_FRAMES,
    };
    use std::borrow::Cow;
    use windows::Win32::{
        Foundation::HMODULE,
        Graphics::{
            Direct3D::{D3D_DRIVER_TYPE_WARP, D3D_FEATURE_LEVEL, D3D_FEATURE_LEVEL_10_1},
            Direct3D11::{D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_SDK_VERSION, D3D11CreateDevice},
        },
    };

    fn create_atlas() -> DirectXAtlas {
        create_atlas_at(None)
    }

    fn create_atlas_at(feature_levels: Option<&[D3D_FEATURE_LEVEL]>) -> DirectXAtlas {
        let mut device: Option<ID3D11Device> = None;
        let mut device_context: Option<ID3D11DeviceContext> = None;
        unsafe {
            D3D11CreateDevice(
                None,
                D3D_DRIVER_TYPE_WARP,
                HMODULE::default(),
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                feature_levels,
                D3D11_SDK_VERSION,
                Some(&mut device),
                None,
                Some(&mut device_context),
            )
        }
        .expect("failed to create a WARP Direct3D 11 device");
        DirectXAtlas::new(
            &device.expect("D3D11CreateDevice returned no device"),
            &device_context.expect("D3D11CreateDevice returned no device context"),
            GlyphUploads::Batched,
        )
    }

    fn make_image_key(image_id: usize) -> AtlasKey {
        AtlasKey::Image(RenderImageParams {
            image_id: ImageId(image_id),
            frame_index: 0,
        })
    }

    fn insert_tile(atlas: &DirectXAtlas, key: AtlasKey, size: Size<DevicePixels>) -> AtlasTile {
        atlas
            .get_or_insert_with(key, &mut || {
                let byte_count = (size.width.0 as usize) * (size.height.0 as usize) * 4;
                Ok(Some((size, Cow::Owned(vec![0u8; byte_count]))))
            })
            .expect("allocation should succeed")
            .expect("callback returns Some")
    }

    #[test]
    fn separate_images_skip_the_copy() {
        let atlas = create_atlas();
        // Distinct shelf heights with one isolated image per shelf must upload directly without
        // allocating CPU staging storage.
        for (index, height) in [24i32, 32, 48, 64, 80, 96, 112, 128]
            .into_iter()
            .enumerate()
        {
            let size = Size::new(DevicePixels(64), DevicePixels(height));
            insert_tile(&atlas, make_image_key(index + 1), size);
        }
        let state = atlas.state.borrow();
        assert!(!state.backend.shelf_strips.has_active_slots());
        assert_eq!(state.backend.shelf_strips.capacity_bytes(), 0);
    }

    #[test]
    fn adjacent_images_share_a_write_until_the_page_is_sampled() -> anyhow::Result<()> {
        let atlas = create_atlas();
        let size = Size::new(DevicePixels(64), DevicePixels(64));
        let insert = |key, value| {
            atlas.get_or_insert_with(make_image_key(key), &mut || {
                Ok(Some((size, Cow::Owned(vec![value; 64 * 64 * 4 + 8]))))
            })
        };
        let single = insert(0, 17)?.unwrap();
        assert_eq!(atlas.staging_buffer_bytes(), 0);
        let first = insert(1, 37)?.unwrap();
        assert_eq!(single.texture_id, first.texture_id);
        let next = insert(2, 91)?.unwrap();
        assert_eq!(first.texture_id, next.texture_id);
        {
            let state = atlas.state.borrow();
            let active_slot = state
                .backend
                .shelf_strips
                .slots
                .iter()
                .find(|slot| slot.active.is_some())
                .expect("adjacent images should be staged in a shelf slot");
            let active = active_slot.active.unwrap();
            assert_eq!(active.texture_id, first.texture_id);
            assert_eq!(active.origin, first.bounds.origin);
            assert_eq!(active.width, DevicePixels(128));
            assert_eq!(active.height, DevicePixels(64));
            let slot_bytes = &state.backend.shelf_strips.bytes
                [active_slot.buffer_offset..active_slot.buffer_offset + active_slot.reserved_len];
            for row in slot_bytes.chunks_exact(active.pitch).take(64) {
                assert_eq!(&row[..256], &[37; 256]);
                assert_eq!(&row[256..512], &[91; 256]);
            }
        }
        assert!(atlas.get_texture_view(first.texture_id).is_some());
        assert!(!atlas.state.borrow().backend.shelf_strips.has_active_slots());
        insert(3, 73)?;
        assert!(!atlas.state.borrow().backend.shelf_strips.has_active_slots());
        Ok(())
    }

    #[test]
    fn image_writes_do_not_survive_page_or_device_replacement() {
        let atlas = create_atlas();
        let key = make_image_key(1);
        let small = Size::new(DevicePixels(64), DevicePixels(64));
        insert_tile(&atlas, make_image_key(2), small);
        let first = insert_tile(&atlas, key.clone(), small);
        assert!(atlas.state.borrow().backend.shelf_strips.has_active_slots());
        atlas.remove(&key);
        atlas.remove(&make_image_key(2));
        assert!(!atlas.state.borrow().backend.shelf_strips.has_active_slots());
        let next = insert_tile(&atlas, key, small);
        assert_eq!(first.texture_id, next.texture_id);
        insert_tile(&atlas, make_image_key(3), small);
        assert!(atlas.state.borrow().backend.shelf_strips.has_active_slots());
        let replacement = create_atlas();
        let state = replacement.state.borrow();
        atlas.handle_device_lost(
            &state.backend.device,
            &state.backend.device_context,
            GlyphUploads::Batched,
        );
        assert!(!atlas.state.borrow().backend.shelf_strips.has_active_slots());
        assert!(atlas.get_texture_view(next.texture_id).is_none());
    }

    #[test]
    fn short_image_upload_leaves_the_key_free_for_a_retry() -> anyhow::Result<()> {
        let atlas = create_atlas();
        let key = make_image_key(1);
        let size = Size::new(DevicePixels(2), DevicePixels(2));
        let result = atlas.get_or_insert_with(key.clone(), &mut || {
            Ok(Some((size, Cow::Borrowed(&[0; 15]))))
        });
        assert!(result.is_err());

        let mut built_again = false;
        let tile = atlas.get_or_insert_with(key, &mut || {
            built_again = true;
            Ok(Some((size, Cow::Borrowed(&[0; 16]))))
        })?;
        assert!(built_again && tile.is_some());
        Ok(())
    }

    #[test]
    fn incomplete_upload_does_not_grow_the_page_or_cache_the_key() -> anyhow::Result<()> {
        let atlas = create_atlas();
        let size = gpui::size(DevicePixels(256), DevicePixels(128));
        let key = |path: &'static str| {
            AtlasKey::Svg(gpui::RenderSvgParams {
                path: path.into(),
                size,
            })
        };
        let first = insert_tile(&atlas, key("left"), size);
        insert_tile(&atlas, key("right"), size);
        let before = atlas.texture_bytes(first.texture_id);
        assert_eq!(before, 512 * 128);
        atlas.take_changes();

        let next = key("next shelf");
        let bytes = vec![255; 256 * 128];
        let result = atlas.get_or_insert_with(next.clone(), &mut || {
            Ok(Some((size, Cow::Borrowed(&bytes[1..]))))
        });
        assert!(result.is_err());
        assert!(atlas.take_changes().is_empty());
        assert_eq!(atlas.texture_bytes(first.texture_id), before);
        let tile = atlas
            .get_or_insert_with(next, &mut || Ok(Some((size, Cow::Borrowed(&bytes)))))?
            .expect("missing replacement tile");
        assert_eq!(tile.texture_id, first.texture_id);
        assert_eq!(tile.bounds.left(), DevicePixels(0));
        assert_eq!(tile.bounds.top(), size.height);
        assert_eq!(atlas.texture_bytes(tile.texture_id), 512 * 512);
        for name in ["left", "right", "next shelf"] {
            atlas.remove(&key(name));
        }
        assert_eq!(atlas.texture_bytes(tile.texture_id), 0);
        let reused = insert_tile(&atlas, key("reused"), size);
        assert_eq!(reused.texture_id, first.texture_id);
        assert_eq!(atlas.texture_bytes(reused.texture_id), before);
        Ok(())
    }

    #[test]
    fn texture_limit_follows_the_feature_level() {
        let atlas = create_atlas_at(Some(&[D3D_FEATURE_LEVEL_10_1]));
        let largest = atlas.max_texture_dimension();
        assert_eq!(largest, DevicePixels(8192));
        insert_tile(
            &atlas,
            make_image_key(1),
            Size::new(largest, DevicePixels(1)),
        );
        assert_eq!(create_atlas().max_texture_dimension(), DevicePixels(16384));
    }

    #[test]
    fn test_oversized_tiles_use_dedicated_exact_size_textures() {
        let atlas = create_atlas();

        let wide = Size {
            width: DevicePixels(1400),
            height: DevicePixels(300),
        };
        let small = Size {
            width: DevicePixels(32),
            height: DevicePixels(32),
        };

        let wide_key = make_image_key(1);
        let small_key = make_image_key(2);

        let wide_tile = insert_tile(&atlas, wide_key.clone(), wide);
        let small_tile = insert_tile(&atlas, small_key, small);

        assert_ne!(wide_tile.texture_id, small_tile.texture_id);
        atlas.remove(&wide_key);
        assert!(atlas.get_texture_view(wide_tile.texture_id).is_none());
        assert!(atlas.get_texture_view(small_tile.texture_id).is_some());
    }

    #[test]
    fn test_non_image_pages_start_at_512_grow_to_1024_and_reset_after_eviction() {
        use gpui::{FontId, GlyphId, Pixels, RenderGlyphParams, RenderSvgParams, SharedString};

        let atlas = create_atlas();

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

        let subpixel_tile = insert_tile(
            &atlas,
            subpixel_key.clone(),
            Size {
                width: DevicePixels(12),
                height: DevicePixels(18),
            },
        );
        let emoji_tile = insert_tile(
            &atlas,
            emoji_key.clone(),
            Size {
                width: DevicePixels(24),
                height: DevicePixels(24),
            },
        );
        let first_svg_tile = atlas
            .get_or_insert_with(svg_key(0), &mut || {
                Ok(Some((
                    Size {
                        width: DevicePixels(256),
                        height: DevicePixels(256),
                    },
                    Cow::Owned(vec![1u8; 256 * 256]),
                )))
            })
            .expect("allocation should succeed")
            .expect("callback returns Some");

        assert_eq!(atlas.texture_bytes(subpixel_tile.texture_id), 512 * 128 * 4);
        assert_eq!(atlas.texture_bytes(emoji_tile.texture_id), 512 * 128 * 4);
        for mut key in [subpixel_key, emoji_key] {
            let AtlasKey::Glyph(params) = &mut key else {
                unreachable!()
            };
            params.glyph_id = GlyphId(3);
            insert_tile(&atlas, key, Size::new(DevicePixels(512), DevicePixels(128)));
        }
        assert_eq!(atlas.texture_bytes(subpixel_tile.texture_id), 512 * 512 * 4);
        assert_eq!(atlas.texture_bytes(emoji_tile.texture_id), 512 * 512 * 4);
        assert_eq!(atlas.texture_bytes(first_svg_tile.texture_id), 512 * 512);

        for index in 1..4 {
            let tile = atlas
                .get_or_insert_with(svg_key(index), &mut || {
                    Ok(Some((
                        Size {
                            width: DevicePixels(256),
                            height: DevicePixels(256),
                        },
                        Cow::Owned(vec![1u8; 256 * 256]),
                    )))
                })
                .expect("allocation should succeed")
                .expect("callback returns Some");
            assert_eq!(tile.texture_id, first_svg_tile.texture_id);
        }

        let grown_svg_tile = atlas
            .get_or_insert_with(svg_key(4), &mut || {
                Ok(Some((
                    Size {
                        width: DevicePixels(256),
                        height: DevicePixels(256),
                    },
                    Cow::Owned(vec![1u8; 256 * 256]),
                )))
            })
            .expect("allocation should succeed")
            .expect("callback returns Some");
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
                    Cow::Owned(vec![1u8; 24 * 24]),
                )))
            })
            .expect("allocation should succeed")
            .expect("callback returns Some");
        assert_eq!(atlas.texture_bytes(reset_svg_tile.texture_id), 512 * 128);
        let next = insert_tile(
            &atlas,
            svg_key(100),
            Size::new(DevicePixels(256), DevicePixels(256)),
        );
        assert_eq!(reset_svg_tile.texture_id, next.texture_id);
        assert_eq!(atlas.texture_bytes(reset_svg_tile.texture_id), 512 * 512);
    }

    #[test]
    fn test_aligned_image_pages_start_at_half_width_and_grow_after_two_pages() {
        let atlas = create_atlas();

        // Dedicated textures should not count toward the packed image page limit.
        let dedicated = insert_tile(
            &atlas,
            make_image_key(0),
            Size {
                width: DevicePixels(600),
                height: DevicePixels(64),
            },
        );
        assert_eq!(atlas.texture_bytes(dedicated.texture_id), 600 * 64 * 4);

        let tile_size = Size {
            width: DevicePixels(256),
            height: DevicePixels(256),
        };
        let first_page = insert_tile(&atlas, make_image_key(1), tile_size).texture_id;
        assert_eq!(atlas.texture_bytes(first_page), 512 * 1024 * 4);
        for id in 2..=8 {
            let tile = insert_tile(&atlas, make_image_key(id), tile_size);
            assert_eq!(tile.texture_id, first_page);
        }

        let second_page = insert_tile(&atlas, make_image_key(9), tile_size).texture_id;
        assert_ne!(second_page, first_page);
        assert_eq!(atlas.texture_bytes(second_page), 512 * 1024 * 4);
        for id in 10..=16 {
            let tile = insert_tile(&atlas, make_image_key(id), tile_size);
            assert_eq!(tile.texture_id, second_page);
        }

        let third_page = insert_tile(&atlas, make_image_key(17), tile_size).texture_id;
        assert_ne!(third_page, first_page);
        assert_ne!(third_page, second_page);
        assert_eq!(atlas.texture_bytes(third_page), 1024 * 1024 * 4);

        // Unaligned widths and widths below 16 pixels still allocate full-width pages.
        let unaligned_atlas = create_atlas();
        let unaligned = insert_tile(
            &unaligned_atlas,
            make_image_key(1),
            Size {
                width: DevicePixels(100),
                height: DevicePixels(100),
            },
        );
        assert_eq!(
            unaligned_atlas.texture_bytes(unaligned.texture_id),
            1024 * 1024 * 4
        );

        let tiny_atlas = create_atlas();
        let tiny = insert_tile(
            &tiny_atlas,
            make_image_key(1),
            Size {
                width: DevicePixels(8),
                height: DevicePixels(8),
            },
        );
        assert_eq!(tiny_atlas.texture_bytes(tiny.texture_id), 1024 * 1024 * 4);
    }

    #[test]
    fn trim_flushes_staged_image_strip_and_releases_cpu_capacity() -> anyhow::Result<()> {
        let atlas = create_atlas();
        let tile_size = Size::new(DevicePixels(64), DevicePixels(64));
        let first = atlas
            .get_or_insert_with(make_image_key(1), &mut || {
                Ok(Some((tile_size, Cow::Owned(vec![10u8; 64 * 64 * 4]))))
            })?
            .expect("first tile");
        let second = atlas
            .get_or_insert_with(make_image_key(2), &mut || {
                Ok(Some((tile_size, Cow::Owned(vec![20u8; 64 * 64 * 4]))))
            })?
            .expect("second tile");
        assert_eq!(first.texture_id, second.texture_id);
        assert!(
            atlas.staging_buffer_bytes() > 0,
            "adjacent small images should populate the CPU strip staging buffer"
        );
        assert!(atlas.state.borrow().backend.shelf_strips.has_active_slots());

        atlas.trim_tile_index();
        assert_eq!(atlas.staging_buffer_bytes(), 0);
        assert!(!atlas.state.borrow().backend.shelf_strips.has_active_slots());
        assert!(
            !atlas.release_staging_buffers(),
            "repeating release_staging_buffers should be a no-op"
        );
        assert!(atlas.get_texture_view(second.texture_id).is_some());
        Ok(())
    }

    fn make_glyph_key(glyph_id: u32, kind: AtlasTextureKind) -> AtlasKey {
        AtlasKey::Glyph(RenderGlyphParams {
            font_id: FontId(0),
            glyph_id: GlyphId(glyph_id),
            font_size: Pixels::from(14.0),
            subpixel_variant: Point::default(),
            scale_factor: 1.0,
            is_emoji: kind == AtlasTextureKind::Polychrome,
            subpixel_rendering: kind == AtlasTextureKind::Subpixel,
            dilation: 0,
        })
    }

    fn make_tile_pattern(seed: u8, width: i32, height: i32, pixel_bytes: usize) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(width as usize * height as usize * pixel_bytes);
        for y in 0..height as usize {
            for x in 0..width as usize {
                for channel in 0..pixel_bytes {
                    bytes.push(
                        seed.wrapping_mul(31)
                            .wrapping_add((x as u8).wrapping_mul(7))
                            .wrapping_add((y as u8).wrapping_mul(13))
                            .wrapping_add(channel as u8),
                    );
                }
            }
        }
        bytes
    }

    fn readback_texture(atlas: &DirectXAtlas, id: AtlasTextureId) -> (Size<DevicePixels>, Vec<u8>) {
        // Ensure any staged writes for `id` are flushed before copying from the GPU texture.
        assert!(atlas.get_texture_view(id).is_some());
        let state = atlas.state.borrow();
        let texture = state
            .backend
            .storage
            .get(id)
            .expect("texture should exist for readback");
        let size = texture.backing.size;
        let (width, height, pixels) = crate::D3D11Renderer::read_texture(
            &state.backend.device,
            &state.backend.device_context,
            &texture.backing.texture,
        )
        .expect("atlas readback");
        assert_eq!((width, height), (size.width.0 as u32, size.height.0 as u32));
        (size, pixels)
    }

    fn assert_tile_pixels(
        texture_size: Size<DevicePixels>,
        texture_pixels: &[u8],
        tile: AtlasTile,
        expected: &[u8],
    ) {
        let pixel_bytes = tile.texture_id.kind.bytes_per_pixel();
        let texture_row = texture_size.width.0 as usize * pixel_bytes;
        let tile_row = tile.bounds.size.width.0 as usize * pixel_bytes;
        let left_bytes = tile.bounds.left().0 as usize * pixel_bytes;
        for row in 0..tile.bounds.size.height.0 as usize {
            let y = tile.bounds.top().0 as usize + row;
            let actual_slice = &texture_pixels
                [y * texture_row + left_bytes..y * texture_row + left_bytes + tile_row];
            let expected_slice = &expected[row * tile_row..(row + 1) * tile_row];
            assert_eq!(
                actual_slice, expected_slice,
                "pixel mismatch at tile {:?} row {row}",
                tile.bounds
            );
        }
    }

    #[test]
    fn multi_shelf_glyphs_coalesce_uploads_and_preserve_pixels() -> anyhow::Result<()> {
        let atlas = create_atlas();
        let shapes = [
            (AtlasTextureKind::Monochrome, 10, 12),
            (AtlasTextureKind::Monochrome, 12, 16),
            (AtlasTextureKind::Monochrome, 14, 24),
            (AtlasTextureKind::Subpixel, 10, 14),
            (AtlasTextureKind::Subpixel, 13, 19),
            (AtlasTextureKind::Subpixel, 18, 28),
            (AtlasTextureKind::Polychrome, 16, 16),
            (AtlasTextureKind::Polychrome, 24, 24),
        ];

        let mut inserted = Vec::new();
        for index in 0..64u32 {
            let (kind, w, h) = shapes[index as usize % shapes.len()];
            // Vary glyph height slightly inside each shelf bucket to exercise zero-fill padding.
            let actual_h = h - (index % 2) as i32;
            let size = Size::new(DevicePixels(w), DevicePixels(actual_h));
            let pattern = make_tile_pattern(index as u8 + 1, w, actual_h, kind.bytes_per_pixel());
            let tile = atlas
                .get_or_insert_with(make_glyph_key(index + 1, kind), &mut || {
                    Ok(Some((size, Cow::Owned(pattern.clone()))))
                })?
                .expect("glyph tile");
            inserted.push((tile, pattern));
        }

        // All 64 tiles fit into open shelf slots on the first 512x128 pages without flushing yet.
        assert_eq!(
            atlas.upload_count(),
            0,
            "multi-shelf glyph inserts should remain staged until sampled or evicted"
        );

        let mut textures = std::collections::HashMap::new();
        for &(tile, _) in &inserted {
            textures
                .entry(tile.texture_id)
                .or_insert_with(|| readback_texture(&atlas, tile.texture_id));
        }
        assert!(
            atlas.upload_count() <= shapes.len(),
            "expected at most {} coalesced uploads for 64 interleaved glyphs, got {}",
            shapes.len(),
            atlas.upload_count()
        );
        for (tile, expected) in &inserted {
            let (size, pixels) = &textures[&tile.texture_id];
            assert_tile_pixels(*size, pixels, *tile, expected);
        }
        Ok(())
    }

    #[test]
    fn growing_glyph_page_flushes_staged_shelves_before_copy() -> anyhow::Result<()> {
        let atlas = create_atlas();
        let small_size = Size::new(DevicePixels(16), DevicePixels(18));
        let mut early = Vec::new();
        for index in 0..8u32 {
            let pattern = make_tile_pattern(index as u8 + 5, 16, 18, 4);
            let tile = atlas
                .get_or_insert_with(
                    make_glyph_key(index + 1, AtlasTextureKind::Subpixel),
                    &mut || Ok(Some((small_size, Cow::Owned(pattern.clone())))),
                )?
                .expect("early subpixel glyph");
            early.push((tile, pattern));
        }
        let texture_id = early[0].0.texture_id;
        assert_eq!(atlas.texture_bytes(texture_id), 512 * 128 * 4);
        assert_eq!(atlas.upload_count(), 0);

        // Insert a full-width 512x128 tile that crosses the initial 128-row backing and triggers grow.
        let trigger_size = Size::new(DevicePixels(512), DevicePixels(128));
        let trigger_pattern = make_tile_pattern(99, 512, 128, 4);
        let trigger_tile = atlas
            .get_or_insert_with(make_glyph_key(100, AtlasTextureKind::Subpixel), &mut || {
                Ok(Some((trigger_size, Cow::Owned(trigger_pattern.clone()))))
            })?
            .expect("trigger tile");
        assert_eq!(trigger_tile.texture_id, texture_id);
        assert_eq!(atlas.texture_bytes(texture_id), 512 * 512 * 4);
        assert_eq!(
            atlas.upload_count(),
            2,
            "1 coalesced upload for the 8 early glyphs before grow + 1 direct upload for the 512x128 tile"
        );

        let (size, pixels) = readback_texture(&atlas, texture_id);
        for (tile, expected) in &early {
            assert_tile_pixels(size, &pixels, *tile, expected);
        }
        assert_tile_pixels(size, &pixels, trigger_tile, &trigger_pattern);
        Ok(())
    }

    #[test]
    fn overlapping_reallocation_flushes_prior_shelf_before_overwrite() -> anyhow::Result<()> {
        let atlas = create_atlas();
        let size = Size::new(DevicePixels(24), DevicePixels(24));
        let key_a = make_glyph_key(1, AtlasTextureKind::Monochrome);
        let key_b = make_glyph_key(2, AtlasTextureKind::Monochrome);
        let key_c = make_glyph_key(3, AtlasTextureKind::Monochrome);

        let pattern_a = make_tile_pattern(11, 24, 24, 1);
        let pattern_b = make_tile_pattern(22, 24, 24, 1);
        let pattern_c = make_tile_pattern(77, 24, 24, 1);

        let tile_a = atlas
            .get_or_insert_with(key_a.clone(), &mut || {
                Ok(Some((size, Cow::Owned(pattern_a.clone()))))
            })?
            .expect("tile a");
        let tile_b = atlas
            .get_or_insert_with(key_b, &mut || {
                Ok(Some((size, Cow::Owned(pattern_b.clone()))))
            })?
            .expect("tile b");
        assert_eq!(atlas.upload_count(), 0);

        // Free tile A while keeping the page alive via tile B, then reallocate A's spot with C.
        atlas.remove(&key_a);
        let tile_c = atlas
            .get_or_insert_with(key_c, &mut || {
                Ok(Some((size, Cow::Owned(pattern_c.clone()))))
            })?
            .expect("tile c");
        assert_eq!(tile_c.bounds, tile_a.bounds);

        let (tex_size, pixels) = readback_texture(&atlas, tile_b.texture_id);
        assert_tile_pixels(tex_size, &pixels, tile_b, &pattern_b);
        assert_tile_pixels(tex_size, &pixels, tile_c, &pattern_c);
        Ok(())
    }

    #[test]
    fn evicting_page_and_device_lost_discard_staged_shelf_uploads() -> anyhow::Result<()> {
        let atlas = create_atlas();
        let size = Size::new(DevicePixels(16), DevicePixels(16));
        let key1 = make_glyph_key(1, AtlasTextureKind::Monochrome);
        let key2 = make_glyph_key(2, AtlasTextureKind::Monochrome);
        atlas.get_or_insert_with(key1.clone(), &mut || {
            Ok(Some((size, Cow::Owned(vec![42u8; 16 * 16]))))
        })?;
        atlas.get_or_insert_with(key2.clone(), &mut || {
            Ok(Some((size, Cow::Owned(vec![84u8; 16 * 16]))))
        })?;
        assert!(atlas.state.borrow().backend.shelf_strips.has_active_slots());
        assert_eq!(atlas.upload_count(), 0);

        atlas.remove(&key1);
        atlas.remove(&key2);
        assert!(!atlas.state.borrow().backend.shelf_strips.has_active_slots());
        assert_eq!(
            atlas.upload_count(),
            0,
            "evicting an entire page should discard its staged shelves without uploading"
        );

        atlas.get_or_insert_with(key1, &mut || {
            Ok(Some((size, Cow::Owned(vec![99u8; 16 * 16]))))
        })?;
        assert!(atlas.staging_buffer_bytes() > 0);
        let replacement = create_atlas();
        let state = replacement.state.borrow();
        atlas.handle_device_lost(
            &state.backend.device,
            &state.backend.device_context,
            GlyphUploads::Batched,
        );
        assert!(!atlas.state.borrow().backend.shelf_strips.has_active_slots());
        assert_eq!(atlas.staging_buffer_bytes(), 0);
        assert_eq!(atlas.upload_count(), 0);
        Ok(())
    }

    #[test]
    fn shelf_staging_buffer_shrinks_after_low_usage_frames_and_releases_on_trim()
    -> anyhow::Result<()> {
        let atlas = create_atlas();
        // Open several tall Subpixel shelves to grow staging well past MAX_IDLE_BUFFER_BYTES.
        for shelf in 0..4u32 {
            let height = 40 + shelf as i32 * 20;
            let size = Size::new(DevicePixels(32), DevicePixels(height));
            let bytes = vec![123u8; 32 * height as usize * 4];
            atlas.get_or_insert_with(
                make_glyph_key(shelf + 1, AtlasTextureKind::Subpixel),
                &mut || Ok(Some((size, Cow::Owned(bytes.clone())))),
            )?;
        }
        let peak_capacity = atlas.staging_buffer_bytes();
        assert!(
            peak_capacity > MAX_IDLE_BUFFER_BYTES * 4,
            "expected peak staging capacity > 4 * MAX_IDLE_BUFFER_BYTES, got {peak_capacity}"
        );

        // Flush the first frame, then run SHRINK_FRAMES low-usage frames.
        atlas.finish_frame();
        assert!(!atlas.state.borrow().backend.shelf_strips.has_active_slots());
        for _ in 0..SHRINK_FRAMES {
            atlas.finish_frame();
        }
        let shrunk_capacity = atlas.staging_buffer_bytes();
        assert!(
            shrunk_capacity <= MAX_IDLE_BUFFER_BYTES,
            "expected shelf staging to shrink to <= {MAX_IDLE_BUFFER_BYTES}, got {shrunk_capacity}"
        );

        // Idle trim releases the remaining retained staging buffer completely.
        atlas.trim_tile_index();
        assert_eq!(atlas.staging_buffer_bytes(), 0);
        Ok(())
    }

    #[test]
    fn shelf_strip_rolls_over_when_row_exceeds_pitch() -> anyhow::Result<()> {
        let atlas = create_atlas();
        // Fill the initial 512x512 Subpixel page so the next page is 1024x1024 (4096 B/row > 2048 B pitch).
        let filler_size = Size::new(DevicePixels(512), DevicePixels(256));
        for i in 0..2u32 {
            atlas.get_or_insert_with(
                make_glyph_key(i + 1, AtlasTextureKind::Subpixel),
                &mut || Ok(Some((filler_size, Cow::Owned(vec![1u8; 512 * 256 * 4])))),
            )?;
        }
        atlas.finish_frame();
        let baseline_uploads = atlas.upload_count();

        // Insert 16 adjacent 64x32 tiles across the full 1024px width of the second page.
        let tile_size = Size::new(DevicePixels(64), DevicePixels(32));
        let mut tiles = Vec::new();
        for i in 0..16u32 {
            let pattern = make_tile_pattern(i as u8 + 10, 64, 32, 4);
            let tile = atlas
                .get_or_insert_with(
                    make_glyph_key(100 + i, AtlasTextureKind::Subpixel),
                    &mut || Ok(Some((tile_size, Cow::Owned(pattern.clone())))),
                )?
                .expect("1024-wide shelf tile");
            tiles.push((tile, pattern));
        }
        let page_id = tiles[0].0.texture_id;
        assert_eq!(atlas.texture_bytes(page_id), 1024 * 1024 * 4);
        // The first 8 tiles (512 px = 2048 B) flush once when tile 9 starts the second half.
        assert_eq!(atlas.upload_count() - baseline_uploads, 1);

        let (tex_size, pixels) = readback_texture(&atlas, page_id);
        assert_eq!(
            atlas.upload_count() - baseline_uploads,
            2,
            "16 tiles across a 1024px Subpixel row should coalesce into exactly 2 uploads"
        );
        for (tile, expected) in &tiles {
            assert_tile_pixels(tex_size, &pixels, *tile, expected);
        }
        Ok(())
    }

    #[test]
    fn recovery_on_software_uploads_glyphs_directly() -> anyhow::Result<()> {
        let atlas = create_atlas();
        let replacement = create_atlas();
        let state = replacement.state.borrow();
        atlas.handle_device_lost(
            &state.backend.device,
            &state.backend.device_context,
            GlyphUploads::Direct,
        );
        let size = Size::new(DevicePixels(16), DevicePixels(16));
        for index in 1..=2 {
            atlas.get_or_insert_with(
                make_glyph_key(index, AtlasTextureKind::Monochrome),
                &mut || Ok(Some((size, Cow::Owned(vec![42; 16 * 16])))),
            )?;
        }
        assert_eq!(atlas.upload_count(), 2);
        assert_eq!(atlas.staging_buffer_bytes(), 0);
        Ok(())
    }

    #[test]
    fn multi_shelf_interleaved_images_coalesce_uploads_and_preserve_pixels() -> anyhow::Result<()> {
        let atlas = create_atlas();
        let shapes = [(24i32, 24i32), (32, 32), (48, 48), (64, 64), (96, 96)];
        let mut inserted = Vec::new();
        for index in 0..40usize {
            let (w, h) = shapes[index % shapes.len()];
            let size = Size::new(DevicePixels(w), DevicePixels(h));
            let pattern = make_tile_pattern(index as u8 + 3, w, h, 4);
            let tile = atlas
                .get_or_insert_with(make_image_key(index + 1), &mut || {
                    Ok(Some((size, Cow::Owned(pattern.clone()))))
                })?
                .expect("image tile");
            inserted.push((tile, pattern));
        }

        // First tile on each of the 5 shelves uploads directly (5); the remaining 35 interleaved
        // tiles stage into open shelf slots until the page is sampled.
        assert!(
            atlas.upload_count() <= shapes.len() + 2,
            "expected interleaved small images to stay staged across shelves, got {} uploads",
            atlas.upload_count()
        );

        let mut textures = std::collections::HashMap::new();
        for &(tile, _) in &inserted {
            textures
                .entry(tile.texture_id)
                .or_insert_with(|| readback_texture(&atlas, tile.texture_id));
        }
        assert!(
            atlas.upload_count() <= shapes.len() * 3,
            "expected coalesced uploads for 40 interleaved images across 5 shelves, got {}",
            atlas.upload_count()
        );
        for (tile, expected) in &inserted {
            let (size, pixels) = &textures[&tile.texture_id];
            assert_tile_pixels(*size, pixels, *tile, expected);
        }
        Ok(())
    }
}
