//! Draws frames in bands of rows, large ones on several threads.
//!
//! Persistent worker threads keep each thread's painter caches warm and avoid spawning OS threads
//! on every large frame while still borrowing the scene, atlas, and window canvas for the duration
//! of a single `draw` call.

use std::{
    any::Any,
    ops::Range,
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
    sync::{Arc, Condvar, LazyLock, Mutex, PoisonError},
    thread,
};

use gpui::{
    BackgroundKind, Bounds, Corners, Edges, MonochromeSprite, PaintedPath, PolychromeSprite,
    PrimitiveBatch, Quad, ScaledPixels, Scene, Shadow, SubpixelSprite, Underline,
};

use crate::{
    Canvas, DamageRegion,
    atlas::Tiles,
    glyph::{Glyphs, transformed_bounds},
    gradient::Ramps,
    image,
    paint::Strips,
    path::Paths,
    quad,
    renderer::{covered, first_center},
    shadow::{BlurredCorners, Shadows},
    shape::Shapes,
    underline,
};

/// With fewer pixels to draw, one thread is done before others could help.
const LARGE: i64 = 300_000;

/// More pixels don't fit into the caches of most processors, but all layers of a band do.
const HUGE: i64 = 3_000_000;

/// How many primitives a band skips at once if none of them is in its rows.
const CHUNK: usize = 16;

/// Behind fewer pixels of an image, it takes longer to leave out what they hide.
const HIDDEN: i64 = 1 << 15;

/// With fewer pixels, a gradient, a pattern or an image is drawn whole, whatever hides it.
pub(crate) const COSTLY: i64 = 1 << 14;

/// Around fewer hidden pixels, drawing in parts takes longer than drawing them.
pub(crate) const COVERED: i64 = 1 << 11;

/// After cutting one of them into this many parts, it is drawn like that.
const MOST_PARTS: usize = 24;

/// After finding this many covers, a frame stops looking for more.
const MOST_COVERS: usize = 32;

/// How to draw a frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Plan {
    /// How many threads draw it, including the one that calls the renderer.
    pub(crate) threads: usize,
    /// How many rows a thread draws at a time.
    pub(crate) rows: usize,
}

fn pixels(region: &DamageRegion) -> i64 {
    i64::from(region.right - region.left) * i64::from(region.bottom - region.top)
}

impl Plan {
    pub(crate) fn new(regions: &[DamageRegion]) -> Self {
        static THREADS: LazyLock<usize> = LazyLock::new(|| {
            thread::available_parallelism().map_or(1, |threads| threads.get().min(4))
        });
        let pixels: i64 = regions.iter().map(pixels).sum();
        let threads = if pixels < LARGE { 1 } else { *THREADS };
        let rows = match threads {
            1 if pixels < HUGE => usize::MAX,
            // Glyphs at the border of two bands are drawn in two parts.
            1 => 256,
            // The shorter a band is, the less the other threads wait for the last one.
            _ => 64,
        };
        Self { threads, rows }
    }
}

/// What there is to draw.
pub(crate) struct Frame<'a> {
    pub(crate) batches: Batches<'a>,
    pub(crate) regions: &'a [DamageRegion],
    pub(crate) tiles: Tiles<'a>,
    /// The pixels under the scene.
    pub(crate) background: u32,
    /// The order of the display's subpixels.
    pub(crate) is_bgr: bool,
}

impl Frame<'_> {
    /// Draws on up to `threads` threads using `workers`, the first of which is this one, until all
    /// rows are done.
    pub(crate) fn draw(
        &self,
        workers: &mut Workers,
        threads: usize,
        canvas: Canvas<'_>,
        rows: usize,
    ) {
        let bands = Mutex::new(canvas.split(rows));
        workers.run(threads, |painter| {
            let next = || bands.lock().unwrap_or_else(PoisonError::into_inner).next();
            while let Some(mut band) = next() {
                painter.draw(self, &mut band);
            }
        });
    }
}

#[derive(Clone, Copy)]
struct Job {
    data: *const (),
    run: unsafe fn(*const (), &mut Painter),
}

// SAFETY: `Job` carries a pointer to a `Sync` closure that remains alive on the caller's stack
// until every helper thread has finished the current generation.
unsafe impl Send for Job {}

#[derive(Default)]
struct Shared {
    generation: u64,
    active: usize,
    remaining: usize,
    job: Option<Job>,
    shutdown: bool,
    panicked: Option<Box<dyn Any + Send + 'static>>,
}

/// Keeps the caller's painter and a reusable pool of helper threads for large frames.
#[derive(Default)]
pub(crate) struct Workers {
    own: Painter,
    shared: Option<Arc<(Mutex<Shared>, Condvar)>>,
    handles: Vec<thread::JoinHandle<()>>,
}

impl Workers {
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        1 + self.handles.len()
    }

    fn ensure(&mut self, threads: usize) {
        let needed = threads.saturating_sub(1);
        if self.handles.len() >= needed {
            return;
        }
        let shared = self
            .shared
            .get_or_insert_with(|| Arc::new((Mutex::new(Shared::default()), Condvar::new())));
        for id in self.handles.len()..needed {
            let shared = Arc::clone(shared);
            let corners = self.own.shadows.corners();
            let builder = thread::Builder::new().name("CpuRenderer".into());
            let Ok(handle) = builder.spawn(move || worker_loop(id, shared, corners)) else {
                break;
            };
            self.handles.push(handle);
        }
    }

    /// Runs `work` on up to `threads` threads at once, always including the caller thread. Returns
    /// when all participating threads are done, re-raising any panic from a helper thread.
    pub(crate) fn run<F: Fn(&mut Painter) + Sync>(&mut self, threads: usize, work: F) {
        if threads <= 1 {
            work(&mut self.own);
            return;
        }
        self.ensure(threads);
        let helpers = (threads - 1).min(self.handles.len());
        if helpers == 0 {
            work(&mut self.own);
            return;
        }
        unsafe fn invoke<F: Fn(&mut Painter) + Sync>(data: *const (), painter: &mut Painter) {
            // SAFETY: `data` points to `work` on the caller's stack, which outlives this call.
            let work = unsafe { &*data.cast::<F>() };
            work(painter);
        }
        let shared = self.shared.as_ref().expect("helpers require shared state");
        {
            let (lock, condvar) = &**shared;
            let mut state = lock.lock().unwrap_or_else(PoisonError::into_inner);
            state.job = Some(Job {
                data: (&work as *const F).cast(),
                run: invoke::<F>,
            });
            state.active = helpers;
            state.remaining = helpers;
            state.panicked = None;
            state.generation = state.generation.wrapping_add(1);
            condvar.notify_all();
        }
        let guard = FinishGuard {
            shared: Some(Arc::clone(shared)),
        };
        work(&mut self.own);
        if let Some(payload) = guard.wait() {
            resume_unwind(payload);
        }
    }
}

impl Drop for Workers {
    fn drop(&mut self) {
        if let Some(shared) = self.shared.take() {
            let (lock, condvar) = &*shared;
            let mut state = lock.lock().unwrap_or_else(PoisonError::into_inner);
            state.shutdown = true;
            condvar.notify_all();
            drop(state);
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

struct FinishGuard {
    shared: Option<Arc<(Mutex<Shared>, Condvar)>>,
}

impl FinishGuard {
    fn wait(mut self) -> Option<Box<dyn Any + Send + 'static>> {
        let shared = self.shared.take()?;
        wait_for_helpers(&shared)
    }
}

impl Drop for FinishGuard {
    fn drop(&mut self) {
        if let Some(shared) = self.shared.take() {
            let _ = wait_for_helpers(&shared);
        }
    }
}

fn wait_for_helpers(shared: &(Mutex<Shared>, Condvar)) -> Option<Box<dyn Any + Send + 'static>> {
    let (lock, condvar) = shared;
    let mut state = lock.lock().unwrap_or_else(PoisonError::into_inner);
    while state.remaining > 0 {
        state = condvar.wait(state).unwrap_or_else(PoisonError::into_inner);
    }
    state.job = None;
    state.panicked.take()
}

fn worker_loop(id: usize, shared: Arc<(Mutex<Shared>, Condvar)>, corners: BlurredCorners) {
    let mut painter = Painter {
        shadows: Shadows::with_corners(corners),
        ..Painter::default()
    };
    let mut seen = 0u64;
    let (lock, condvar) = &*shared;
    loop {
        let job = {
            let mut state = lock.lock().unwrap_or_else(PoisonError::into_inner);
            loop {
                if state.shutdown {
                    return;
                }
                if state.generation != seen && id < state.active {
                    seen = state.generation;
                    break state.job.expect("active generation has a job");
                }
                state = condvar.wait(state).unwrap_or_else(PoisonError::into_inner);
            }
        };
        // SAFETY: `Workers::run` keeps the closure alive until `remaining` reaches 0.
        let result = catch_unwind(AssertUnwindSafe(|| unsafe {
            (job.run)(job.data, &mut painter)
        }));
        let mut state = lock.lock().unwrap_or_else(PoisonError::into_inner);
        if let Err(payload) = result
            && state.panicked.is_none()
        {
            state.panicked = Some(payload);
        }
        state.remaining -= 1;
        if state.remaining == 0 {
            condvar.notify_all();
        }
    }
}

/// The primitives of a scene in the order they are drawn, without those that need a GPU.
#[derive(Default)]
pub(crate) struct Batches<'a>(Vec<Batch<'a>>);

struct Batch<'a> {
    /// No other rows show any of the primitives.
    rows: Range<i32>,
    primitives: Primitives<'a>,
}

#[derive(Clone, Copy)]
enum Primitives<'a> {
    Shadows(&'a [Shadow]),
    Quads(&'a [Quad]),
    Paths(&'a [PaintedPath]),
    Underlines(&'a [Underline]),
    MonochromeSprites(&'a [MonochromeSprite]),
    SubpixelSprites(&'a [SubpixelSprite]),
    PolychromeSprites(&'a [PolychromeSprite]),
}

impl<'a> Batches<'a> {
    pub(crate) fn new(scene: &'a Scene) -> Self {
        let mut batches = Self::default();
        for batch in scene.batches() {
            match batch {
                PrimitiveBatch::Shadows(range) => {
                    let shadows = &scene.shadows[range];
                    batches.push(shadows, Primitives::Shadows, |shadow| shadow.bounds);
                }
                PrimitiveBatch::Quads(range) => {
                    let quads = &scene.quads[range];
                    batches.push(quads, Primitives::Quads, |quad| quad.bounds);
                }
                PrimitiveBatch::Paths(range) => {
                    let paths = &scene.paths[range];
                    batches.push(paths, Primitives::Paths, |path| path.bounds());
                }
                PrimitiveBatch::Underlines(range) => {
                    let underlines = &scene.underlines[range];
                    batches.push(underlines, Primitives::Underlines, |line| line.bounds);
                }
                PrimitiveBatch::MonochromeSprites { range, .. } => {
                    let sprites = &scene.monochrome_sprites[range];
                    batches.push(sprites, Primitives::MonochromeSprites, |sprite| {
                        transformed_bounds(&sprite.transformation, sprite.bounds)
                    });
                }
                PrimitiveBatch::SubpixelSprites { range, .. } => {
                    let sprites = &scene.subpixel_sprites[range];
                    batches.push(sprites, Primitives::SubpixelSprites, |sprite| {
                        transformed_bounds(&sprite.transformation, sprite.bounds)
                    });
                }
                PrimitiveBatch::PolychromeSprites { range, .. } => {
                    let sprites = &scene.polychrome_sprites[range];
                    batches.push(sprites, Primitives::PolychromeSprites, |sprite| {
                        sprite.bounds
                    });
                }
                #[cfg(gpui_custom_passes)]
                PrimitiveBatch::Customs(_) => {}
                // Only macOS has surfaces and composes native views.
                PrimitiveBatch::Surfaces(_) | PrimitiveBatch::NativeViews(_) => {}
            }
        }
        batches
    }

    fn push<T>(
        &mut self,
        primitives: &'a [T],
        kind: fn(&'a [T]) -> Primitives<'a>,
        bounds: impl Fn(&T) -> Bounds<ScaledPixels>,
    ) {
        for primitives in primitives.chunks(CHUNK) {
            let (mut top, mut bottom) = (f32::MAX, f32::MIN);
            for bounds in primitives.iter().map(&bounds) {
                let (first, last) = (bounds.top().as_f32(), bounds.bottom().as_f32());
                top = if first < top { first } else { top };
                bottom = if last > bottom { last } else { bottom };
            }
            self.0.push(Batch {
                rows: first_center(top)..first_center(bottom),
                primitives: kind(primitives),
            });
        }
    }

    /// Finds the last opaque, unbordered, sharp-cornered quad that overwrites every pixel of
    /// `area`, so that the background and everything under the quad can be left out.
    pub(crate) fn last_opaque_cover(&self, area: DamageRegion) -> Option<(usize, usize)> {
        self.0.iter().enumerate().rev().find_map(|(index, batch)| {
            let Primitives::Quads(quads) = batch.primitives else {
                return None;
            };
            if batch.rows.start > area.top || batch.rows.end < area.bottom {
                return None;
            }
            let quad = quads.iter().rposition(|quad| covers_opaquely(quad, area))?;
            Some((index, quad))
        })
    }
}

fn covers_opaquely(quad: &Quad, area: DamageRegion) -> bool {
    if quad.border_widths != Edges::default() || quad.corner_radii != Corners::default() {
        return false;
    }
    let is_opaque = match quad.background.kind() {
        BackgroundKind::Solid(color) => color.a >= 1.0,
        BackgroundKind::LinearGradient { stops, .. } => {
            // Pixels whose centers are on its left or upper edge are only half covered.
            let origin = quad.bounds.origin;
            stops.iter().all(|stop| stop.color.a >= 1.0)
                && origin.x.as_f32() <= area.left as f32
                && origin.y.as_f32() <= area.top as f32
        }
        BackgroundKind::PatternSlash { .. } | BackgroundKind::Checkerboard { .. } => false,
    };
    is_opaque && covered(&quad.bounds, &quad.content_mask, area) == area
}

/// A box or an image that hides everything behind it.
struct Cover {
    batch: usize,
    index: usize,
    /// The pixels that it hides.
    inside: DamageRegion,
}

/// What is left of `area` without the pixels that `covers` hide.
fn without_covers<'a>(
    area: DamageRegion,
    covers: impl Iterator<Item = &'a Cover>,
) -> Vec<DamageRegion> {
    let mut parts = vec![area];
    for cover in covers {
        let mut at = 0;
        while at < parts.len() && parts.len() < MOST_PARTS {
            let hidden = parts[at].intersect(cover.inside);
            if hidden.is_empty() || pixels(&hidden) < COVERED {
                at += 1;
                continue;
            }
            let part = parts.swap_remove(at);
            let around = around(part, hidden).into_iter();
            parts.extend(around.filter(|part| !part.is_empty()));
        }
    }
    parts
}

/// What a thread draws with, kept from frame to frame for its caches.
#[derive(Default)]
pub(crate) struct Painter {
    glyphs: Glyphs,
    shapes: Shapes,
    strips: Strips,
    ramps: Ramps,
    shadows: Shadows,
    paths: Paths,
}

/// What is left of `part` above, below and on both sides of `inside`.
fn around(part: DamageRegion, inside: DamageRegion) -> [DamageRegion; 4] {
    let DamageRegion { top, bottom, .. } = inside;
    let [mut above, mut below, mut left, mut right] = [part; 4];
    (above.bottom, below.top) = (top, bottom);
    (left.top, left.right, left.bottom) = (top, inside.left, bottom);
    (right.top, right.left, right.bottom) = (top, inside.right, bottom);
    [above, below, left, right]
}

impl Painter {
    /// Draws the rows of `frame` that `canvas` has.
    fn draw(&mut self, frame: &Frame<'_>, canvas: &mut Canvas<'_>) {
        for &region in frame.regions {
            let part = canvas.cut(region);
            if part.is_empty() {
                continue;
            }
            let cover = frame.batches.last_opaque_cover(part);
            match self.opaque_image(frame, part) {
                Some((image, inside)) if cover < Some(image) => {
                    for part in around(part, inside) {
                        if !part.is_empty() {
                            let cover = frame.batches.last_opaque_cover(part);
                            self.draw_part(frame, &mut canvas.limited(part), region, part, cover);
                        }
                    }
                    let canvas = &mut canvas.limited(inside);
                    self.draw_part(frame, canvas, region, inside, Some(image));
                }
                _ => self.draw_part(frame, canvas, region, part, cover),
            }
        }
    }

    /// Finds an opaque image that hides everything behind it in most of `part`, such as the next
    /// frame of a video, and where it does. The scene still has what is behind the image, because
    /// only the atlas knows that it is opaque.
    pub(crate) fn opaque_image(
        &mut self,
        frame: &Frame<'_>,
        part: DamageRegion,
    ) -> Option<((usize, usize), DamageRegion)> {
        let mut most = HIDDEN.max(pixels(&part) / 2);
        if pixels(&part) < most {
            return None;
        }
        let mut largest = None;
        for (index, batch) in frame.batches.0.iter().enumerate() {
            let Primitives::PolychromeSprites(sprites) = batch.primitives else {
                continue;
            };
            if batch.rows.start >= part.bottom || batch.rows.end <= part.top {
                continue;
            }
            for (sprite_index, sprite) in sprites.iter().enumerate() {
                let hidden = image::opaque_part(sprite, frame.tiles, &mut self.shapes, part);
                if let Some(hidden) = hidden
                    && !hidden.is_empty()
                    && pixels(&hidden) >= most
                {
                    most = pixels(&hidden);
                    largest = Some(((index, sprite_index), hidden));
                }
            }
        }
        largest
    }

    /// Finds what hides a part of the primitive at `place`, or of what is drawn after it.
    fn covers(
        &mut self,
        frame: &Frame<'_>,
        place: (usize, usize),
        part: DamageRegion,
    ) -> Vec<Cover> {
        let mut covers = Vec::new();
        for (number, batch) in frame.batches.0.iter().enumerate().skip(place.0) {
            if covers.len() >= MOST_COVERS {
                break;
            }
            if batch.rows.start >= part.bottom || batch.rows.end <= part.top {
                continue;
            }
            let mut add = |index, inside: Option<DamageRegion>| {
                if let Some(inside) = inside
                    && (number, index) > place
                    && !inside.is_empty()
                    && pixels(&inside) >= COVERED
                {
                    covers.push(Cover {
                        batch: number,
                        index,
                        inside,
                    });
                }
            };
            match batch.primitives {
                Primitives::Quads(quads) => {
                    for (index, quad) in quads.iter().enumerate() {
                        add(index, quad::opaque_part(quad, part));
                    }
                }
                Primitives::PolychromeSprites(sprites) => {
                    for (index, sprite) in sprites.iter().enumerate() {
                        if image::is_large(sprite, COVERED) {
                            let shapes = &mut self.shapes;
                            add(index, image::opaque_part(sprite, frame.tiles, shapes, part));
                        }
                    }
                }
                Primitives::Shadows(_)
                | Primitives::Paths(_)
                | Primitives::Underlines(_)
                | Primitives::MonochromeSprites(_)
                | Primitives::SubpixelSprites(_) => {}
            }
        }
        covers
    }

    /// The parts of `area` where the quad or image at `place` shows. `covers` are looked for when
    /// the first large one needs them, because most frames have none.
    fn visible(
        &mut self,
        frame: &Frame<'_>,
        covers: &mut Option<Vec<Cover>>,
        place: (usize, usize),
        area: DamageRegion,
        part: DamageRegion,
    ) -> Vec<DamageRegion> {
        if area.is_empty() || pixels(&area) < COSTLY {
            return vec![area];
        }
        let covers = covers.get_or_insert_with(|| self.covers(frame, place, part));
        let is_later = |cover: &&Cover| (cover.batch, cover.index) > place;
        without_covers(area, covers.iter().filter(is_later))
    }

    /// The largest part of the shadow at `place` that one of `covers` hides. This is usually the
    /// card or the bubble that casts it.
    fn hidden(
        &mut self,
        frame: &Frame<'_>,
        covers: &mut Option<Vec<Cover>>,
        place: (usize, usize),
        shadow: &Shadow,
        part: DamageRegion,
    ) -> DamageRegion {
        let area = covered(&shadow.bounds, &shadow.content_mask, part);
        if area.is_empty() || pixels(&area) < COVERED {
            return DamageRegion::default();
        }
        let covers = covers.get_or_insert_with(|| self.covers(frame, place, part));
        covers
            .iter()
            .filter(|cover| (cover.batch, cover.index) > place)
            .map(|cover| cover.inside.intersect(area))
            .filter(|hidden| !hidden.is_empty())
            .max_by_key(pixels)
            .unwrap_or_default()
    }

    /// Draws a part of the rows of `region` that `canvas` has. `cover` hides everything behind it
    /// in this part.
    fn draw_part(
        &mut self,
        frame: &Frame<'_>,
        canvas: &mut Canvas<'_>,
        region: DamageRegion,
        part: DamageRegion,
        cover: Option<(usize, usize)>,
    ) {
        if cover.is_none() {
            for (_, row) in canvas.rows(part) {
                row.fill(frame.background);
            }
        }
        let mut covers = None;
        let (first_batch, mut first) = cover.unwrap_or_default();
        for (number, batch) in frame.batches.0.iter().enumerate().skip(first_batch) {
            if batch.rows.start >= part.bottom || batch.rows.end <= part.top {
                continue;
            }
            match batch.primitives {
                Primitives::Shadows(shadows) => {
                    for (index, shadow) in shadows.iter().enumerate() {
                        let place = (number, index);
                        let hidden = self.hidden(frame, &mut covers, place, shadow, part);
                        self.shadows
                            .draw(shadow, hidden, &mut self.shapes, canvas, part);
                    }
                }
                // Quads and paths get the whole region, whose first row their patterns start at.
                Primitives::Quads(quads) => {
                    let first = std::mem::take(&mut first);
                    for (index, quad) in quads.iter().enumerate().skip(first) {
                        if quad.background.as_solid().is_none_or(|color| {
                            let size = quad.bounds.size;
                            color.a > 0.0
                                && color.a < 1.0
                                && size.width.as_f32() * size.height.as_f32() >= COSTLY as f32
                        }) {
                            let area = covered(&quad.bounds, &quad.content_mask, part);
                            let place = (number, index);
                            for area in self.visible(frame, &mut covers, place, area, part) {
                                quad::draw(
                                    quad,
                                    &mut self.shapes,
                                    &mut self.strips,
                                    &mut self.ramps,
                                    &mut canvas.limited(area),
                                    region,
                                );
                            }
                            continue;
                        }
                        quad::draw(
                            quad,
                            &mut self.shapes,
                            &mut self.strips,
                            &mut self.ramps,
                            canvas,
                            region,
                        );
                    }
                }
                Primitives::Paths(paths) => {
                    for path in paths {
                        self.paths
                            .draw(path, &mut self.strips, &mut self.ramps, canvas, region);
                    }
                }
                Primitives::Underlines(underlines) => {
                    for underline in underlines {
                        underline::draw(underline, canvas, part);
                    }
                }
                Primitives::MonochromeSprites(sprites) => {
                    let glyphs = &mut self.glyphs;
                    for sprite in sprites {
                        glyphs.draw_monochrome(sprite, frame.tiles, canvas, part);
                    }
                }
                Primitives::SubpixelSprites(sprites) => {
                    let glyphs = &mut self.glyphs;
                    for sprite in sprites {
                        glyphs.draw_subpixel(sprite, frame.is_bgr, frame.tiles, canvas, part);
                    }
                }
                Primitives::PolychromeSprites(sprites) => {
                    let first = std::mem::take(&mut first);
                    for (index, sprite) in sprites.iter().enumerate().skip(first) {
                        if image::is_large(sprite, COSTLY) {
                            let area = covered(&sprite.bounds, &sprite.content_mask, part);
                            let place = (number, index);
                            for area in self.visible(frame, &mut covers, place, area, part) {
                                image::draw(sprite, frame.tiles, &mut self.shapes, canvas, area);
                            }
                            continue;
                        }
                        image::draw(sprite, frame.tiles, &mut self.shapes, canvas, part);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        collections::HashSet,
        sync::atomic::{AtomicUsize, Ordering},
    };

    #[test]
    fn a_panic_of_a_helper_reaches_the_caller_and_the_threads_go_on() {
        let mut workers = Workers::default();
        let caller = thread::current().id();
        let finished = AtomicUsize::new(0);
        let panic = catch_unwind(AssertUnwindSafe(|| {
            workers.run(3, |_| {
                if thread::current().id() != caller {
                    panic!("a helper failed");
                }
                finished.fetch_add(1, Ordering::Relaxed);
            });
        }));
        let message = panic.expect_err("the panic of the helper got lost");
        assert_eq!(message.downcast_ref(), Some(&"a helper failed"));
        assert_eq!(finished.load(Ordering::Relaxed), 1);

        // If the caller fails, the helpers still finish before the borrowed data goes away.
        let panic = catch_unwind(AssertUnwindSafe(|| {
            workers.run(3, |_| {
                if thread::current().id() == caller {
                    panic!("the caller failed");
                }
                finished.fetch_add(1, Ordering::Relaxed);
            });
        }));
        assert!(panic.is_err());
        assert_eq!(finished.load(Ordering::Relaxed), 3);

        workers.run(3, |_| {
            finished.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(finished.load(Ordering::Relaxed), 6);
    }

    #[test]
    fn every_worker_has_a_thread_of_its_own() {
        let mut workers = Workers::default();
        let first = Mutex::new(Vec::new());
        workers.run(3, |_| {
            first.lock().unwrap().push(thread::current().id());
        });
        let first_ids = first.into_inner().unwrap();
        assert_eq!(first_ids.len(), 3);
        assert!(first_ids.contains(&thread::current().id()));
        let first_set: HashSet<_> = first_ids.into_iter().collect();
        assert_eq!(first_set.len(), 3);

        let second = Mutex::new(Vec::new());
        workers.run(3, |_| {
            second.lock().unwrap().push(thread::current().id());
        });
        let second_set: HashSet<_> = second.into_inner().unwrap().into_iter().collect();
        assert_eq!(second_set, first_set);
    }

    #[test]
    fn only_large_frames_are_drawn_on_several_threads() {
        let region = |left, width, height| DamageRegion {
            left,
            top: 0,
            right: left + width,
            bottom: height,
        };
        let all = thread::available_parallelism().map_or(1, |threads| threads.get().min(4));
        let threads = |regions: &[DamageRegion]| Plan::new(regions).threads;
        assert_eq!(threads(&[region(0, 500, 500)]), 1);
        assert_eq!(threads(&[region(0, 640, 480)]), all);
        assert_eq!(threads(&[region(0, 500, 500), region(500, 500, 500)]), all);
    }
}
