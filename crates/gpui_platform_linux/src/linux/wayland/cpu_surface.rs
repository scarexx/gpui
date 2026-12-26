use std::{
    os::fd::AsFd as _,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use anyhow::Context as _;
use gpui::{Bounds, DevicePixels, Scene, Size};
use gpui_renderer_cpu::{Canvas, CpuRenderer, MAX_DAMAGE_REGIONS};
use smallvec::{SmallVec, smallvec};
use wayland_client::{
    Proxy,
    protocol::{wl_buffer, wl_shm, wl_shm_pool, wl_surface},
};

use super::client::Globals;
use crate::linux::{CpuSurface, SharedMemory};

const MAX_BUFFERS: usize = 3;

/// Enough for the two frames that a buffer misses when all of them take turns.
const MAX_STALE_PARTS: usize = 2 * MAX_DAMAGE_REGIONS;

pub(super) struct WaylandCpuSurface {
    globals: Globals,
    surface: wl_surface::WlSurface,
    shape: Shape,
    buffers: Vec<Buffer>,
    presented: Option<usize>,
}

#[derive(Clone, Default)]
pub(super) struct BufferAvailability(Arc<AtomicBool>);

impl BufferAvailability {
    fn available(&self) -> bool {
        !self.0.load(Ordering::Acquire)
    }

    fn submit(&self) {
        self.0.store(true, Ordering::Release);
    }

    pub(super) fn released(&self) {
        self.0.store(false, Ordering::Release);
    }
}

struct Buffer {
    proxy: wl_buffer::WlBuffer,
    /// Never changes its size.
    pool: wl_shm_pool::WlShmPool,
    shape: Shape,
    memory: SharedMemory,
    availability: BufferAvailability,
    pending: StaleParts,
}

/// How the compositor reads the memory of a buffer.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Shape {
    size: Size<DevicePixels>,
    format: wl_shm::Format,
}

impl Shape {
    fn pixels(&self) -> anyhow::Result<usize> {
        usize::from(self.size.width)
            .checked_mul(self.size.height.into())
            .context("the Wayland window is too large to draw")
    }
}

/// What changed in a window since a buffer was drawn.
#[derive(Default)]
struct StaleParts(SmallVec<[Bounds<DevicePixels>; MAX_STALE_PARTS]>);

impl StaleParts {
    fn all(size: Size<DevicePixels>) -> Self {
        Self(smallvec![Bounds {
            origin: Default::default(),
            size,
        }])
    }

    fn add(&mut self, part: Bounds<DevicePixels>) {
        if self.0.iter().any(|stale| part.is_contained_within(stale)) {
            return;
        }
        self.0.retain(|stale| !stale.is_contained_within(&part));
        if self.0.len() == MAX_STALE_PARTS {
            let all = self.0.drain(..).fold(part, |all, stale| all.union(&stale));
            self.0.push(all);
        } else {
            self.0.push(part);
        }
    }
}

impl Buffer {
    fn new(shape: Shape, globals: &Globals) -> anyhow::Result<Self> {
        let (memory, descriptor) = SharedMemory::new(shape.pixels()?)?;
        let length = i32::try_from(memory.capacity())?;
        let availability = BufferAvailability::default();
        let pool = globals
            .shm
            .create_pool(descriptor.as_fd(), length, &globals.qh, ());
        Ok(Self {
            proxy: create_proxy(&pool, shape, &availability, globals),
            pool,
            shape,
            memory,
            availability,
            pending: StaleParts::all(shape.size),
        })
    }

    /// Lets the next frame have another size or format in the same memory. Returns `false` if that
    /// needs a new buffer.
    fn reshape(&mut self, shape: Shape, globals: &Globals) -> bool {
        // The compositor may read the memory until it releases the buffer.
        if !self.availability.available()
            || !shape
                .pixels()
                .is_ok_and(|pixels| self.memory.resize(pixels))
        {
            return false;
        }
        self.proxy.destroy();
        // An event of the old proxy must not release the new one.
        self.availability = BufferAvailability::default();
        self.proxy = create_proxy(&self.pool, shape, &self.availability, globals);
        self.shape = shape;
        self.pending = StaleParts::all(shape.size);
        true
    }

    /// Whether to keep a buffer that the compositor still reads, although the window has another
    /// shape. Without this limit, a window that shrinks once would keep the memory of a large one.
    fn may_be_reshaped_later(&self, shape: Shape) -> bool {
        let (Ok(current), Ok(next)) = (self.shape.pixels(), shape.pixels()) else {
            return false;
        };
        !self.availability.available() && current <= next + next / 2
    }
}

fn create_proxy(
    pool: &wl_shm_pool::WlShmPool,
    Shape { size, format }: Shape,
    availability: &BufferAvailability,
    globals: &Globals,
) -> wl_buffer::WlBuffer {
    let width = i32::from(size.width);
    pool.create_buffer(
        0,
        width,
        size.height.into(),
        width * 4,
        format,
        &globals.qh,
        availability.clone(),
    )
}

impl Drop for Buffer {
    fn drop(&mut self) {
        self.proxy.destroy();
        self.pool.destroy();
    }
}

pub(super) struct DragIcon {
    pub(super) surface: wl_surface::WlSurface,
    viewport: Option<wayland_protocols::wp::viewporter::client::wp_viewport::WpViewport>,
    _buffer: Buffer,
}

impl DragIcon {
    pub(super) fn new(globals: &Globals, picture: &gpui::DragPicture, scale: f32) -> Option<Self> {
        let pixels = picture.to_premultiplied_bgra()?;
        // Without a viewport each buffer side must be a multiple of the integer scale.
        let integer = if globals.viewporter.is_none() && globals.compositor.version() >= 3 {
            scale.round().clamp(1., 4096.) as u32
        } else {
            1
        };
        let size = picture
            .bounds
            .size
            .map(|side| DevicePixels((side.0 as u32).next_multiple_of(integer) as i32));
        let shape = Shape {
            size,
            format: wl_shm::Format::Argb8888,
        };
        let mut buffer = Buffer::new(shape, globals).ok()?;
        let rows = pixels
            .as_chunks::<4>()
            .0
            .chunks(picture.bounds.size.width.0 as usize);
        for (row, input) in buffer
            .memory
            .pixels()
            .chunks_mut(size.width.0 as usize)
            .zip(rows)
        {
            for (out, bgra) in row.iter_mut().zip(input) {
                *out = u32::from_le_bytes(*bgra);
            }
        }
        let surface = globals.compositor.create_surface(&globals.qh, ());
        let viewport = globals
            .viewporter
            .as_ref()
            .map(|manager| manager.get_viewport(&surface, &globals.qh, ()));
        if integer > 1 {
            surface.set_buffer_scale(integer as i32);
        }
        let scale = if viewport.is_some() {
            scale
        } else {
            integer as f32
        };
        let bounds = picture
            .bounds
            .map(|px| (px.0 as f32 / scale).round() as i32);
        if let Some(viewport) = &viewport {
            viewport.set_destination(bounds.size.width.max(1), bounds.size.height.max(1));
        }
        let (x, y) = (bounds.origin.x, bounds.origin.y);
        if surface.version() >= 5 {
            surface.offset(x, y);
            surface.attach(Some(&buffer.proxy), 0, 0);
        } else {
            surface.attach(Some(&buffer.proxy), x, y);
        }
        surface.damage(0, 0, i32::MAX, i32::MAX);
        Some(Self {
            surface,
            viewport,
            _buffer: buffer,
        })
    }
}

impl Drop for DragIcon {
    fn drop(&mut self) {
        if let Some(viewport) = &self.viewport {
            viewport.destroy();
        }
        self.surface.destroy();
    }
}

impl WaylandCpuSurface {
    pub(super) fn new(surface: wl_surface::WlSurface, globals: Globals) -> Self {
        Self {
            globals,
            surface,
            shape: Shape {
                size: Size::default(),
                format: wl_shm::Format::Argb8888,
            },
            buffers: Vec::new(),
            presented: None,
        }
    }

    #[cfg(test)]
    pub(super) fn has_buffers(&self) -> bool {
        !self.buffers.is_empty()
    }

    #[cfg(test)]
    pub(super) fn buffer_ids(&self) -> Vec<(u32, u32)> {
        self.buffers
            .iter()
            .map(|buffer| {
                (
                    buffer.proxy.id().protocol_id(),
                    buffer.pool.id().protocol_id(),
                )
            })
            .collect()
    }

    /// Finds or makes a buffer for the next frame that the compositor doesn't read, unless it
    /// reads all of them.
    fn slot_to_draw(&mut self) -> anyhow::Result<Option<usize>> {
        let available = |buffer: &Buffer| buffer.availability.available();
        if let Some(slot) = self.buffers.iter().position(available) {
            let buffer = &mut self.buffers[slot];
            if buffer.shape != self.shape && !buffer.reshape(self.shape, &self.globals) {
                *buffer = Buffer::new(self.shape, &self.globals)?;
            }
            return Ok(Some(slot));
        }
        if self.buffers.len() < MAX_BUFFERS {
            self.buffers.push(Buffer::new(self.shape, &self.globals)?);
            return Ok(Some(self.buffers.len() - 1));
        }
        // The first frame of a new size doesn't wait. The compositor keeps the memory of a buffer
        // that is dropped while it reads it.
        let outdated = |buffer: &Buffer| buffer.shape != self.shape;
        let Some(slot) = self.buffers.iter().position(outdated) else {
            return Ok(None);
        };
        self.buffers[slot] = Buffer::new(self.shape, &self.globals)?;
        Ok(Some(slot))
    }
}

impl CpuSurface for WaylandCpuSurface {
    fn release_memory(&mut self) {
        self.buffers.clear();
        self.presented = None;
    }

    fn configure(&mut self, size: Size<DevicePixels>, transparent: bool) {
        let format = if transparent {
            wl_shm::Format::Argb8888
        } else {
            wl_shm::Format::Xrgb8888
        };
        self.shape = Shape { size, format };
        self.presented = None;
        // This doesn't wait for the next frames, because they may not need every buffer.
        self.buffers.retain_mut(|buffer| {
            buffer.reshape(self.shape, &self.globals) || buffer.may_be_reshaped_later(self.shape)
        });
    }

    fn draw(&mut self, renderer: &mut CpuRenderer, scene: &Scene) -> anyhow::Result<bool> {
        let Shape { size, .. } = self.shape;
        let Some(slot) = self.slot_to_draw()? else {
            return Ok(false);
        };

        if self.presented.is_none() {
            renderer.forget();
        }
        let pending = std::mem::take(&mut self.buffers[slot].pending);
        let canvas = Canvas::new(
            self.buffers[slot].memory.pixels(),
            size.width.into(),
            size.height.into(),
        );
        let changed = renderer.draw(scene, canvas, 1);
        if let Some(latest) = self.presented
            && latest != slot
        {
            let (previous, next): (&Buffer, &mut Buffer) = if latest < slot {
                let (before, after) = self.buffers.split_at_mut(slot);
                (&before[latest], &mut after[0])
            } else {
                let (before, after) = self.buffers.split_at_mut(latest);
                (&after[0], &mut before[slot])
            };
            copy_unpainted_rows(
                previous.memory.read_pixels(),
                next.memory.pixels(),
                size.width.into(),
                &pending,
                &changed,
            );
        }
        for region in changed.iter().copied() {
            let bounds = Bounds::from(region);
            for (index, buffer) in self.buffers.iter_mut().enumerate() {
                if index == slot {
                    continue;
                }
                buffer.pending.add(bounds);
            }
            if self.surface.version() >= 4 {
                self.surface.damage_buffer(
                    bounds.left().into(),
                    bounds.top().into(),
                    bounds.size.width.into(),
                    bounds.size.height.into(),
                );
            }
        }
        if self.surface.version() < 4 {
            self.surface.damage(0, 0, i32::MAX, i32::MAX);
        }

        let buffer = &mut self.buffers[slot];
        buffer.availability.submit();
        self.surface.attach(Some(&buffer.proxy), 0, 0);
        self.surface.commit();
        self.presented = Some(slot);
        Ok(true)
    }

    fn is_intact(&self) -> bool {
        self.presented.is_some()
    }
}

/// Copies the parts of `pending` not overwritten by any region in `painted`.
fn copy_unpainted_rows(
    source: &[u32],
    destination: &mut [u32],
    width: usize,
    pending: &StaleParts,
    painted: &[gpui_renderer_cpu::DamageRegion],
) {
    let mut remaining = pending.0.to_vec();
    let mut next = Vec::new();
    for region in painted {
        if remaining.is_empty() {
            return;
        }
        let cut = Bounds::from(*region);
        if cut.is_empty() {
            continue;
        }
        next.clear();
        for rect in remaining.drain(..) {
            subtract_bounds(rect, cut, &mut next);
        }
        std::mem::swap(&mut remaining, &mut next);
    }
    for rect in remaining {
        copy_rows(source, destination, width, rect);
    }
}

fn subtract_bounds(
    rect: Bounds<DevicePixels>,
    cut: Bounds<DevicePixels>,
    out: &mut Vec<Bounds<DevicePixels>>,
) {
    let left = rect.left().max(cut.left());
    let top = rect.top().max(cut.top());
    let right = rect.right().min(cut.right());
    let bottom = rect.bottom().min(cut.bottom());
    if left >= right || top >= bottom {
        out.push(rect);
        return;
    }
    if rect.top() < top {
        out.push(Bounds::from_corners(
            gpui::point(rect.left(), rect.top()),
            gpui::point(rect.right(), top),
        ));
    }
    if bottom < rect.bottom() {
        out.push(Bounds::from_corners(
            gpui::point(rect.left(), bottom),
            gpui::point(rect.right(), rect.bottom()),
        ));
    }
    if rect.left() < left {
        out.push(Bounds::from_corners(
            gpui::point(rect.left(), top),
            gpui::point(left, bottom),
        ));
    }
    if right < rect.right() {
        out.push(Bounds::from_corners(
            gpui::point(right, top),
            gpui::point(rect.right(), bottom),
        ));
    }
}

fn copy_rows(source: &[u32], destination: &mut [u32], width: usize, region: Bounds<DevicePixels>) {
    let columns = usize::from(region.left())..usize::from(region.right());
    for row in usize::from(region.top())..usize::from(region.bottom()) {
        let part = row * width + columns.start..row * width + columns.end;
        destination[part.clone()].copy_from_slice(&source[part]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linux::{GIVES_MEMORY_BACK, wayland::client::test_client::TestClient};
    use gpui::{ContentMask, Quad, point, size};
    use gpui_renderer_cpu::DamageRegion;
    use rand::{Rng as _, SeedableRng as _, rngs::StdRng};
    use std::collections::HashSet;
    use wayland_client::protocol::{wl_buffer::REQ_DESTROY_OPCODE, wl_shm_pool};

    struct TestWindow {
        surface: WaylandCpuSurface,
        renderer: CpuRenderer,
        /// Draws the same frames into new memory for every size.
        expected: (CpuRenderer, Vec<u32>),
        shape: (i32, i32, bool),
        buffers: HashSet<u32>,
        pools: HashSet<u32>,
    }

    impl TestWindow {
        fn new(client: &TestClient) -> Self {
            let globals = client.globals();
            let surface = globals.compositor.create_surface(&globals.qh, ());
            Self {
                surface: WaylandCpuSurface::new(surface, globals),
                renderer: CpuRenderer::default(),
                expected: Default::default(),
                shape: (0, 0, false),
                buffers: HashSet::default(),
                pools: HashSet::default(),
            }
        }

        fn configure(&mut self, width: i32, height: i32, transparent: bool) {
            self.shape = (width, height, transparent);
            let size = size(width.into(), height.into());
            self.renderer.update_transparency(transparent);
            self.leaves_busy_buffers_alone(|this| this.surface.configure(size, transparent));
            self.expected.0.update_transparency(transparent);
            self.expected.1 = vec![0; (width * height) as usize];
        }

        /// Draws the frame if there is a buffer, and compares it with one in new memory.
        fn draw(&mut self, squares: &[(i32, i32, gpui::Hsla)]) -> bool {
            let mut scene = Scene::default();
            for &(x, y, color) in squares {
                let bounds = Bounds::new(point(x, y), size(9, 7)).map(|side| (side as f32).into());
                scene.insert_primitive(Quad {
                    bounds,
                    content_mask: ContentMask { bounds },
                    background: color.into(),
                    ..Default::default()
                });
            }
            scene.finish();

            let drawn = self.leaves_busy_buffers_alone(|this| {
                this.surface.draw(&mut this.renderer, &scene).unwrap()
            });
            if !drawn {
                return false;
            }
            let (width, height, transparent) = self.shape;
            let (renderer, pixels) = &mut self.expected;
            let canvas = Canvas::new(pixels, width as usize, height as usize);
            renderer.draw(&scene, canvas, 1);
            let buffer = &self.surface.buffers[self.surface.presented.unwrap()];
            assert!(!buffer.availability.available());
            assert_eq!(buffer.shape.size, size(width.into(), height.into()));
            let format = buffer.shape.format;
            assert_eq!(format == wl_shm::Format::Argb8888, transparent);
            assert!(buffer.memory.read_pixels() == pixels, "{:?}", self.shape);
            true
        }

        /// The compositor may read these while `change` runs.
        fn leaves_busy_buffers_alone<R>(&mut self, change: impl FnOnce(&mut Self) -> R) -> R {
            let contents = |this: &Self, only_busy: bool| {
                let buffers = this.surface.buffers.iter();
                buffers
                    .filter(|buffer| !only_busy || !buffer.availability.available())
                    .map(|buffer| (buffer.pool.id(), buffer.memory.read_pixels().to_vec()))
                    .collect::<Vec<_>>()
            };
            let busy = contents(self, true);
            let result = change(self);
            let kept = contents(self, false);
            for (pool, pixels) in busy {
                let buffer = kept.iter().find(|(other, _)| *other == pool);
                assert!(buffer.is_none_or(|(_, now)| *now == pixels), "{pool}");
            }
            assert!(self.surface.buffers.len() <= MAX_BUFFERS);
            for buffer in &self.surface.buffers {
                let pixels = buffer.shape.pixels().unwrap();
                assert_eq!(buffer.memory.read_pixels().len(), pixels);
                self.buffers.insert(buffer.proxy.id().protocol_id());
                self.pools.insert(buffer.pool.id().protocol_id());
            }
            result
        }

        fn release(&mut self, client: &TestClient, slot: usize) {
            if let Some(buffer) = self.surface.buffers.get(slot) {
                let event = wl_buffer::Event::Release;
                client.send_with_data(&buffer.proxy, event, &buffer.availability);
                assert!(buffer.availability.available());
            }
        }

        fn close(self, client: &TestClient) {
            drop(self.surface);
            for buffer in self.buffers {
                assert_eq!(client.requests(buffer, REQ_DESTROY_OPCODE).len(), 1);
            }
            for pool in self.pools {
                let destroyed = client.requests(pool, wl_shm_pool::REQ_DESTROY_OPCODE);
                assert_eq!(destroyed.len(), 1);
                let resized = client.requests(pool, wl_shm_pool::REQ_RESIZE_OPCODE);
                assert!(resized.is_empty());
            }
        }
    }

    #[test]
    fn releasing_memory_drops_buffers_and_the_next_frame_redraws() {
        let client = TestClient::connect();
        let mut window = TestWindow::new(&client);
        window.configure(80, 60, false);
        let square = [(4, 5, gpui::red())];
        assert!(window.draw(&square));
        assert!(window.surface.is_intact());
        let (buffer_id, pool_id) = window.surface.buffer_ids()[0];
        let old_availability = window.surface.buffers[0].availability.clone();

        window.surface.release_memory();
        assert!(!window.surface.has_buffers());
        assert!(!window.surface.is_intact());
        assert_eq!(client.requests(buffer_id, REQ_DESTROY_OPCODE).len(), 1);
        assert_eq!(
            client
                .requests(pool_id, wl_shm_pool::REQ_DESTROY_OPCODE)
                .len(),
            1
        );
        old_availability.released();

        assert!(window.draw(&square));
        assert!(window.surface.has_buffers());
        assert!(window.surface.is_intact());
        let (new_buffer_id, new_pool_id) = window.surface.buffer_ids()[0];
        assert_ne!(new_buffer_id, buffer_id);
        assert_ne!(new_pool_id, pool_id);
        window.close(&client);
    }

    #[test]
    fn windows_of_changing_sizes_show_the_same_as_in_new_memory() {
        let client = TestClient::connect();
        let mut random = StdRng::seed_from_u64(1);
        let mut windows = [TestWindow::new(&client), TestWindow::new(&client)];
        let mut frames = 0;
        for window in &mut windows {
            window.configure(200, 100, false);
        }
        for _ in 0..3000 {
            let window = &mut windows[random.random_range(0..2)];
            let (width, height, transparent) = window.shape;
            match random.random_range(0..10) {
                0 => window.configure(
                    random.random_range(1..400),
                    random.random_range(1..300),
                    transparent,
                ),
                // An edge that is dragged.
                1..=3 => window.configure(
                    (width + random.random_range(-5..=5)).max(1),
                    (height + random.random_range(-5..=5)).max(1),
                    transparent,
                ),
                // Another scale.
                4 if width < 400 => window.configure(width * 2, height * 2, transparent),
                5 => window.configure(width, height, !transparent),
                6..=7 => window.release(&client, random.random_range(0..MAX_BUFFERS)),
                _ => {
                    let squares = std::array::from_fn::<_, 4, _>(|_| {
                        let color = gpui::hsla(random.random(), 1., 0.5, random.random());
                        let x = random.random_range(-5..width);
                        (x, random.random_range(-5..height), color)
                    });
                    frames += usize::from(window.draw(&squares));
                }
            }
        }
        assert!(frames > 200, "{frames}");
        for window in windows {
            window.close(&client);
        }
    }

    #[test]
    fn a_resize_keeps_the_memory_until_it_is_too_small() {
        let client = TestClient::connect();
        let mut window = TestWindow::new(&client);
        window.configure(100, 100, false);
        assert!(window.draw(&[]));
        let pool = window.surface.buffers[0].pool.id();
        for (side, keeps_memory) in [(99, true), (10, true), (122, true), (123, false)] {
            window.release(&client, 0);
            let old = window.surface.buffers[0].availability.clone();
            window.configure(side, side, false);
            assert!(window.draw(&[(1, 2, gpui::red())]));
            assert_eq!(window.surface.buffers.len(), 1);
            old.released();
            assert!(!window.surface.buffers[0].availability.available());
            let same_pool = window.surface.buffers[0].pool.id() == pool;
            assert_eq!(same_pool, keeps_memory, "{side}");
        }
        window.close(&client);
    }

    #[test]
    fn a_new_size_is_drawn_while_the_compositor_reads_all_buffers() {
        let client = TestClient::connect();
        let mut window = TestWindow::new(&client);
        window.configure(100, 100, false);
        for _ in 0..MAX_BUFFERS {
            assert!(window.draw(&[]));
        }
        assert!(!window.draw(&[]));
        window.configure(101, 100, false);
        for _ in 0..MAX_BUFFERS {
            assert!(window.draw(&[]));
        }
        assert!(!window.draw(&[]));
        window.close(&client);
    }

    #[test]
    fn a_window_that_shrinks_keeps_no_large_buffers() {
        let client = TestClient::connect();
        for released in 0..=MAX_BUFFERS {
            let mut window = TestWindow::new(&client);
            window.configure(400, 300, false);
            for _ in 0..MAX_BUFFERS {
                assert!(window.draw(&[]));
            }
            for slot in 0..released {
                window.release(&client, slot);
            }
            window.configure(20, 10, false);
            let kept = if GIVES_MEMORY_BACK { released } else { 0 };
            assert_eq!(window.surface.buffers.len(), kept);
            assert!(window.draw(&[]));
            for buffer in &window.surface.buffers {
                assert_eq!(buffer.memory.read_pixels().len(), 200);
            }
            window.close(&client);
        }
    }

    #[test]
    fn the_compositor_must_release_a_submitted_buffer_before_reuse() {
        let availability = BufferAvailability::default();
        assert!(availability.available());
        availability.submit();
        assert!(!availability.available());
        availability.released();
        assert!(availability.available());
    }

    #[test]
    fn a_reused_buffer_only_needs_its_stale_rows() {
        let source = [1, 2, 3, 4, 5, 6, 7, 8, 9];
        let mut destination = [0; 9];
        let region = Bounds {
            origin: point(DevicePixels(1), DevicePixels(1)),
            size: size(DevicePixels(2), DevicePixels(2)),
        };
        copy_rows(&source, &mut destination, 3, region);
        assert_eq!(destination, [0, 0, 0, 0, 5, 6, 0, 8, 9]);
    }

    #[test]
    fn unpainted_copy_skips_pixels_freshly_drawn_this_frame() {
        let source: Vec<u32> = (1..=16).collect();
        let pending = StaleParts(smallvec![Bounds {
            origin: point(DevicePixels(0), DevicePixels(0)),
            size: size(DevicePixels(4), DevicePixels(4)),
        }]);

        // Full overwrite copies nothing.
        let mut dest = vec![99; 16];
        copy_unpainted_rows(
            &source,
            &mut dest,
            4,
            &pending,
            &[DamageRegion {
                left: 0,
                top: 0,
                right: 4,
                bottom: 4,
            }],
        );
        assert_eq!(dest, vec![99; 16]);

        // Interior hole preserves freshly painted pixels and copies the surrounding ring.
        let mut dest = vec![99; 16];
        copy_unpainted_rows(
            &source,
            &mut dest,
            4,
            &pending,
            &[DamageRegion {
                left: 1,
                top: 1,
                right: 3,
                bottom: 3,
            }],
        );
        assert_eq!(
            dest,
            vec![
                1, 2, 3, 4, //
                5, 99, 99, 8, //
                9, 99, 99, 12, //
                13, 14, 15, 16,
            ]
        );
    }

    #[test]
    fn changes_far_apart_leave_the_pixels_between_them() {
        let source: Vec<u32> = (1..=16).collect();
        let corner = |left: i32, top: i32| Bounds {
            origin: point(DevicePixels(left), DevicePixels(top)),
            size: size(DevicePixels(1), DevicePixels(2)),
        };
        let mut pending = StaleParts::default();
        for part in [corner(0, 0), corner(3, 2), corner(0, 0)] {
            pending.add(part);
        }

        let mut dest = vec![99; 16];
        copy_unpainted_rows(&source, &mut dest, 4, &pending, &[]);
        assert_eq!(
            dest,
            vec![
                1, 99, 99, 99, //
                5, 99, 99, 99, //
                99, 99, 99, 12, //
                99, 99, 99, 16,
            ]
        );
    }

    #[test]
    fn a_buffer_out_of_use_catches_up_with_everything_that_changed() {
        let source: Vec<u32> = (0..400).collect();
        let mut pending = StaleParts::default();
        let mut changed = Vec::new();
        for index in (0..400).step_by(9) {
            let part = Bounds {
                origin: point(DevicePixels(index % 20), DevicePixels(index / 20)),
                size: size(DevicePixels(1), DevicePixels(1)),
            };
            pending.add(part);
            changed.push(index as usize);
        }
        assert!(pending.0.len() <= MAX_STALE_PARTS);

        let mut dest = vec![0; 400];
        copy_unpainted_rows(&source, &mut dest, 20, &pending, &[]);
        assert!(changed.iter().all(|&index| dest[index] == source[index]));
    }
}
