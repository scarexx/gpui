//! Draws frames in bands of rows, large ones on several threads.
//!
//! Persistent worker threads keep each thread's painter caches warm and avoid spawning OS threads
//! on every large frame while still borrowing the scene, atlas, and window canvas for the duration
//! of a single `draw` call.

use std::{
    any::Any,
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
    blend::{self, Wash},
    glyph::{Glyphs, transformed_bounds},
    gradient::Ramps,
    image,
    paint::Strips,
    path::Paths,
    quad,
    renderer::{covered, first_center},
    shadow::Shadows,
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

impl Plan {
    pub(crate) fn new(regions: &[DamageRegion]) -> Self {
        static THREADS: LazyLock<usize> = LazyLock::new(|| {
            thread::available_parallelism().map_or(1, |threads| threads.get().min(4))
        });
        let pixels: i64 = regions.iter().copied().map(DamageRegion::area).sum();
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
    /// The regions in here are parts of this one, whose first row patterns start at.
    pub(crate) scrolled: DamageRegion,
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
            let builder = thread::Builder::new().name("CpuRenderer".into());
            let Ok(handle) = builder.spawn(move || worker_loop(id, shared)) else {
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

fn worker_loop(id: usize, shared: Arc<(Mutex<Shared>, Condvar)>) {
    let mut painter = Painter::default();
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
    /// No pixels outside this region are touched by any primitive in the batch.
    bounds: DamageRegion,
    /// Whether any primitive in this batch may hide a large opaque region.
    has_opaque_cover: bool,
    /// Whether any later primitive in this batch or a later batch may hide a large opaque region.
    has_later_cover: bool,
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

fn quad_may_cover(quad: &Quad) -> bool {
    let size = quad.bounds.size;
    if size.width.as_f32() * size.height.as_f32() < COVERED as f32 {
        return false;
    }
    match quad.background.kind() {
        BackgroundKind::Solid(color) => color.a >= 1.0,
        BackgroundKind::LinearGradient { stops, .. } => {
            stops.iter().all(|stop| stop.color.a >= 1.0)
        }
        BackgroundKind::PatternSlash { .. } | BackgroundKind::Checkerboard { .. } => false,
    }
}

impl<'a> Batches<'a> {
    pub(crate) fn new(scene: &'a Scene) -> Self {
        let mut batches = Self::default();
        for batch in scene.batches() {
            match batch {
                PrimitiveBatch::Shadows(range) => {
                    let shadows = &scene.shadows[range];
                    batches.push(
                        shadows,
                        Primitives::Shadows,
                        |shadow| shadow.bounds,
                        |_| false,
                    );
                }
                PrimitiveBatch::Quads(range) => {
                    let quads = &scene.quads[range];
                    batches.push(quads, Primitives::Quads, |quad| quad.bounds, quad_may_cover);
                }
                PrimitiveBatch::Paths(range) => {
                    let paths = &scene.paths[range];
                    batches.push(paths, Primitives::Paths, |path| path.bounds(), |_| false);
                }
                PrimitiveBatch::Underlines(range) => {
                    let underlines = &scene.underlines[range];
                    batches.push(
                        underlines,
                        Primitives::Underlines,
                        |line| line.bounds,
                        |_| false,
                    );
                }
                PrimitiveBatch::MonochromeSprites { range, .. } => {
                    let sprites = &scene.monochrome_sprites[range];
                    batches.push(
                        sprites,
                        Primitives::MonochromeSprites,
                        |sprite| transformed_bounds(&sprite.transformation, sprite.bounds),
                        |_| false,
                    );
                }
                PrimitiveBatch::SubpixelSprites { range, .. } => {
                    let sprites = &scene.subpixel_sprites[range];
                    batches.push(
                        sprites,
                        Primitives::SubpixelSprites,
                        |sprite| transformed_bounds(&sprite.transformation, sprite.bounds),
                        |_| false,
                    );
                }
                PrimitiveBatch::PolychromeSprites { range, .. } => {
                    let sprites = &scene.polychrome_sprites[range];
                    batches.push(
                        sprites,
                        Primitives::PolychromeSprites,
                        |sprite| sprite.bounds,
                        |sprite| sprite.opacity >= 1.0 && image::is_large(sprite, COVERED),
                    );
                }
                #[cfg(gpui_custom_passes)]
                PrimitiveBatch::Customs(_) => {}
                // Only macOS has surfaces and composes native views.
                PrimitiveBatch::Surfaces(_) | PrimitiveBatch::NativeViews(_) => {}
            }
        }
        let mut has_later = false;
        for batch in batches.0.iter_mut().rev() {
            let multiple_in_batch = match batch.primitives {
                Primitives::Quads(quads) => quads.len() > 1,
                Primitives::PolychromeSprites(sprites) => sprites.len() > 1,
                Primitives::Shadows(_)
                | Primitives::Paths(_)
                | Primitives::Underlines(_)
                | Primitives::MonochromeSprites(_)
                | Primitives::SubpixelSprites(_) => false,
            };
            batch.has_later_cover = has_later || (batch.has_opaque_cover && multiple_in_batch);
            has_later |= batch.has_opaque_cover;
        }
        batches
    }

    fn push<T>(
        &mut self,
        primitives: &'a [T],
        kind: fn(&'a [T]) -> Primitives<'a>,
        bounds: impl Fn(&T) -> Bounds<ScaledPixels>,
        may_cover: impl Fn(&T) -> bool,
    ) {
        for primitives in primitives.chunks(CHUNK) {
            // The right and the bottom edge are negated, so that all four look for the lowest number
            // and one instruction compares them.
            let mut edges = [f32::MAX; 4];
            for primitive in primitives {
                let Bounds { origin, size } = bounds(primitive);
                let [left, top] = [origin.x.as_f32(), origin.y.as_f32()];
                let right = left + size.width.as_f32();
                let bottom = top + size.height.as_f32();
                for (edge, other) in edges.iter_mut().zip([left, top, -right, -bottom]) {
                    *edge = if other < *edge { other } else { *edge };
                }
            }
            let [left, top, right, bottom] = edges;
            self.0.push(Batch {
                bounds: DamageRegion {
                    left: first_center(left),
                    top: first_center(top),
                    right: first_center(-right),
                    bottom: first_center(-bottom),
                },
                has_opaque_cover: primitives.iter().any(&may_cover),
                has_later_cover: false,
                primitives: kind(primitives),
            });
        }
    }

    /// Finds the last opaque, sharp-cornered quad that overwrites every pixel of `area`, so that
    /// the background and everything under the quad can be left out.
    #[cfg(test)]
    pub(crate) fn last_opaque_cover(&self, area: DamageRegion) -> Option<(usize, usize)> {
        self.last_opaque_cover_after(area, None)
    }

    fn last_opaque_cover_after(
        &self,
        area: DamageRegion,
        min_cover: Option<(usize, usize)>,
    ) -> Option<(usize, usize)> {
        let min_batch = min_cover.map_or(0, |(batch, _)| batch);
        let skip_non_cover =
            (area.right - area.left) > 1 && (area.bottom - area.top) > 1 && area.area() >= COSTLY;
        for (index, batch) in self.0.iter().enumerate().skip(min_batch).rev() {
            if skip_non_cover && !batch.has_opaque_cover {
                continue;
            }
            let Primitives::Quads(quads) = batch.primitives else {
                continue;
            };
            if batch.bounds.intersect(area) != area {
                continue;
            }
            if let Some(quad) = quads
                .iter()
                .rposition(|quad| quad::covers_opaquely(quad, area))
            {
                let place = (index, quad);
                return if Some(place) > min_cover {
                    Some(place)
                } else {
                    min_cover
                };
            }
        }
        min_cover
    }
}

/// A box or an image that hides everything behind it.
struct Cover {
    batch: usize,
    index: usize,
    /// The pixels that it hides.
    inside: DamageRegion,
}

/// Writes what is left of `area` without the pixels that `covers` hide into `parts`.
fn without_covers_into<'a>(
    area: DamageRegion,
    covers: impl Iterator<Item = &'a Cover>,
    parts: &mut Vec<DamageRegion>,
) {
    parts.clear();
    if area.is_empty() {
        return;
    }
    parts.push(area);
    for cover in covers {
        let mut at = 0;
        while at < parts.len() {
            let part = parts[at];
            let hidden = part.intersect(cover.inside);
            if hidden.is_empty() {
                at += 1;
                continue;
            }
            if hidden == part {
                parts.swap_remove(at);
                continue;
            }
            if parts.len() >= MOST_PARTS || hidden.area() < COVERED {
                at += 1;
                continue;
            }
            parts.swap_remove(at);
            parts.extend(
                part.around(hidden)
                    .into_iter()
                    .filter(|part| !part.is_empty()),
            );
        }
        if parts.is_empty() {
            break;
        }
    }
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
    covers: Vec<Cover>,
    covers_bounds: DamageRegion,
    visible: Vec<DamageRegion>,
}

/// Single-level band split around a topmost opaque cover that hides at least half of the band.
const MAX_COVER_SPLITS: usize = 1;

impl Painter {
    /// Draws the rows of `frame` that `canvas` has.
    fn draw(&mut self, frame: &Frame<'_>, canvas: &mut Canvas<'_>) {
        for &region in frame.regions {
            let part = canvas.cut(region);
            if part.is_empty() {
                continue;
            }
            let region = if region.intersect(frame.scrolled) == region {
                frame.scrolled
            } else {
                region
            };
            self.draw_region(frame, canvas, region, part, None, MAX_COVER_SPLITS);
        }
    }

    fn draw_region(
        &mut self,
        frame: &Frame<'_>,
        canvas: &mut Canvas<'_>,
        region: DamageRegion,
        part: DamageRegion,
        min_cover: Option<(usize, usize)>,
        depth: usize,
    ) {
        let cover = frame.batches.last_opaque_cover_after(part, min_cover);
        let may_have_later = cover.map_or_else(
            || {
                frame
                    .batches
                    .0
                    .first()
                    .is_some_and(|batch| batch.has_opaque_cover || batch.has_later_cover)
            },
            |(batch, _)| frame.batches.0[batch].has_later_cover,
        );
        if depth > 0
            && may_have_later
            && let Some((occluder, inside)) = self.top_opaque_cover(frame, part, cover)
        {
            for around in part.around(inside) {
                if !around.is_empty() {
                    self.draw_region(frame, canvas, region, around, cover, depth - 1);
                }
            }
            self.draw_part(
                frame,
                &mut canvas.limited(inside),
                region,
                inside,
                Some(occluder),
            );
            return;
        }
        self.draw_part(frame, &mut canvas.limited(part), region, part, cover);
    }

    /// Finds the topmost opaque quad or image strictly later than `after` that hides at least half
    /// of `part`, so everything behind it in `inside` can be skipped in one step.
    fn top_opaque_cover(
        &mut self,
        frame: &Frame<'_>,
        part: DamageRegion,
        after: Option<(usize, usize)>,
    ) -> Option<((usize, usize), DamageRegion)> {
        let min_area = HIDDEN.max(part.area() / 2);
        if part.area() < min_area {
            return None;
        }
        let min_batch = after.map_or(0, |(batch, _)| batch + 1);
        for (number, batch) in frame.batches.0.iter().enumerate().skip(min_batch).rev() {
            if !batch.has_opaque_cover || batch.bounds.intersect(part).area() < min_area {
                continue;
            }
            match batch.primitives {
                Primitives::Quads(quads) => {
                    for (index, quad) in quads.iter().enumerate().rev() {
                        let size = quad.bounds.size;
                        if (size.width.as_f32() + 1.0) * (size.height.as_f32() + 1.0)
                            < min_area as f32
                        {
                            continue;
                        }
                        if let Some(inside) = quad::opaque_part(quad, part)
                            && inside.area() >= min_area
                        {
                            return Some(((number, index), inside));
                        }
                    }
                }
                Primitives::PolychromeSprites(sprites) => {
                    for (index, sprite) in sprites.iter().enumerate().rev() {
                        if image::is_large(sprite, min_area)
                            && let Some(inside) =
                                image::opaque_part(sprite, frame.tiles, &mut self.shapes, part)
                            && inside.area() >= min_area
                        {
                            return Some(((number, index), inside));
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
        None
    }

    /// Finds an opaque image that hides everything behind it in most of `part`, such as the next
    /// frame of a video, and where it does. The scene still has what is behind the image, because
    /// only the atlas knows that it is opaque.
    #[cfg(test)]
    pub(crate) fn opaque_image(
        &mut self,
        frame: &Frame<'_>,
        part: DamageRegion,
    ) -> Option<((usize, usize), DamageRegion)> {
        let mut most = HIDDEN.max(part.area() / 2);
        if part.area() < most {
            return None;
        }
        let mut largest = None;
        for (index, batch) in frame.batches.0.iter().enumerate() {
            if !batch.has_opaque_cover {
                continue;
            }
            let Primitives::PolychromeSprites(sprites) = batch.primitives else {
                continue;
            };
            if batch.bounds.intersect(part).is_empty() {
                continue;
            }
            for (sprite_index, sprite) in sprites.iter().enumerate() {
                let hidden = image::opaque_part(sprite, frame.tiles, &mut self.shapes, part);
                if let Some(hidden) = hidden
                    && hidden.area() >= most
                {
                    most = hidden.area();
                    largest = Some(((index, sprite_index), hidden));
                }
            }
        }
        largest
    }

    /// Populates `self.covers` with topmost opaque regions from `first_batch` onward in `part`.
    /// Scans back-to-front so earlier covers dominated by a later cover don't consume a slot,
    /// stopping once `MOST_COVERS` covers or a full-band cover is found.
    fn populate_covers(&mut self, frame: &Frame<'_>, first_batch: usize, part: DamageRegion) {
        self.covers.clear();
        for (number, batch) in frame.batches.0.iter().enumerate().skip(first_batch).rev() {
            if self.covers.len() >= MOST_COVERS {
                break;
            }
            if !batch.has_opaque_cover || batch.bounds.intersect(part).is_empty() {
                continue;
            }
            let mut try_add = |index: usize, inside: Option<DamageRegion>| -> bool {
                if self.covers.len() >= MOST_COVERS {
                    return true;
                }
                let Some(inside) = inside else {
                    return false;
                };
                if inside.is_empty() {
                    return false;
                }
                let area = inside.area();
                if area < COVERED {
                    return false;
                }
                if self
                    .covers
                    .iter()
                    .any(|later| area - inside.intersect(later.inside).area() < COVERED)
                {
                    return false;
                }
                self.covers.push(Cover {
                    batch: number,
                    index,
                    inside,
                });
                inside == part
            };
            let done = match batch.primitives {
                Primitives::Quads(quads) => quads
                    .iter()
                    .enumerate()
                    .rev()
                    .any(|(index, quad)| try_add(index, quad::opaque_part(quad, part))),
                Primitives::PolychromeSprites(sprites) => {
                    sprites.iter().enumerate().rev().any(|(index, sprite)| {
                        image::is_large(sprite, COVERED)
                            && try_add(
                                index,
                                image::opaque_part(sprite, frame.tiles, &mut self.shapes, part),
                            )
                    })
                }
                Primitives::Shadows(_)
                | Primitives::Paths(_)
                | Primitives::Underlines(_)
                | Primitives::MonochromeSprites(_)
                | Primitives::SubpixelSprites(_) => false,
            };
            if done {
                break;
            }
        }
        // Subtract largest covers first so big foreground panels collapse earlier primitives in
        // one step instead of fragmenting them around smaller overlapping quads first.
        self.covers
            .sort_unstable_by_key(|cover| std::cmp::Reverse(cover.inside.area()));
        self.covers_bounds = self
            .covers
            .iter()
            .fold(DamageRegion::default(), |union, cover| {
                union.union(cover.inside)
            });
    }

    fn ensure_covers(
        &mut self,
        covers_ready: &mut bool,
        frame: &Frame<'_>,
        first_batch: usize,
        part: DamageRegion,
    ) {
        if !*covers_ready {
            self.populate_covers(frame, first_batch, part);
            *covers_ready = true;
        }
    }

    #[inline(always)]
    fn is_completely_hidden(&self, place: (usize, usize), area: DamageRegion) -> bool {
        if self.covers.is_empty() || self.covers_bounds.intersect(area) != area {
            return false;
        }
        // The largest covers come first, and one that is smaller than `area` can't hide it.
        let pixels = area.area();
        self.covers
            .iter()
            .take_while(|cover| cover.inside.area() >= pixels)
            .any(|cover| (cover.batch, cover.index) > place && cover.inside.intersect(area) == area)
    }

    /// Upper bound on pixels of `area` hidden by later covers, or `None` if a single later cover
    /// hides all of `area`.
    fn later_cover_upper_bound(&self, place: (usize, usize), area: DamageRegion) -> Option<i64> {
        if self.covers.is_empty() || self.covers_bounds.intersect(area).is_empty() {
            return Some(0);
        }
        let mut hidden = 0i64;
        for cover in &self.covers {
            if (cover.batch, cover.index) <= place {
                continue;
            }
            let hit = cover.inside.intersect(area);
            if hit == area {
                return None;
            }
            hidden += hit.area();
        }
        Some(hidden)
    }

    /// Writes the visible parts of `area` for the primitive at `place` into `self.visible`.
    fn compute_visible(
        &mut self,
        covers_ready: &mut bool,
        frame: &Frame<'_>,
        first_batch: usize,
        place: (usize, usize),
        area: DamageRegion,
        part: DamageRegion,
    ) {
        if area.is_empty() {
            self.visible.clear();
            return;
        }
        if area.area() < COSTLY {
            self.visible.clear();
            self.visible.push(area);
            return;
        }
        self.ensure_covers(covers_ready, frame, first_batch, part);
        without_covers_into(
            area,
            self.covers
                .iter()
                .filter(|cover| (cover.batch, cover.index) > place),
            &mut self.visible,
        );
    }

    /// The largest part of the shadow at `place` that one of `covers` hides. This is usually the
    /// card or the bubble that casts it.
    fn hidden(
        &mut self,
        covers_ready: &mut bool,
        frame: &Frame<'_>,
        first_batch: usize,
        place: (usize, usize),
        area: DamageRegion,
        part: DamageRegion,
    ) -> DamageRegion {
        if area.area() < COVERED {
            return DamageRegion::default();
        }
        self.ensure_covers(covers_ready, frame, first_batch, part);
        self.covers
            .iter()
            .filter(|cover| (cover.batch, cover.index) > place)
            .map(|cover| cover.inside.intersect(area))
            .filter(|hidden| !hidden.is_empty())
            .max_by_key(|hidden| hidden.area())
            .unwrap_or_default()
    }

    /// Collects later covers overlapping `batch_bounds` into `self.visible`. Returns `true` if a
    /// single later cover hides all of `part`.
    fn collect_batch_covers(
        &mut self,
        covers_ready: &mut bool,
        frame: &Frame<'_>,
        first_batch: usize,
        batch_index: usize,
        batch_bounds: DamageRegion,
        part: DamageRegion,
    ) -> bool {
        self.ensure_covers(covers_ready, frame, first_batch, part);
        self.visible.clear();
        if self.covers.is_empty() || self.covers_bounds.intersect(batch_bounds).is_empty() {
            return false;
        }
        for cover in &self.covers {
            if cover.batch <= batch_index {
                continue;
            }
            if cover.inside.intersect(batch_bounds).is_empty() {
                continue;
            }
            if cover.inside == part {
                return true;
            }
            self.visible.push(cover.inside);
        }
        false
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
        let mut covers_ready = false;
        let (first_batch, mut first) = cover.unwrap_or_default();
        if cover.is_none() {
            let has_cover = frame
                .batches
                .0
                .get(first_batch)
                .is_some_and(|batch| batch.has_opaque_cover || batch.has_later_cover);
            if has_cover {
                self.ensure_covers(&mut covers_ready, frame, first_batch, part);
                without_covers_into(part, self.covers.iter(), &mut self.visible);
                for &area in &self.visible {
                    for (_, row) in canvas.rows(area) {
                        blend::fill(row, frame.background);
                    }
                }
            } else {
                for (_, row) in canvas.rows(part) {
                    blend::fill(row, frame.background);
                }
            }
        }
        for (number, batch) in frame.batches.0.iter().enumerate().skip(first_batch) {
            if batch.bounds.intersect(part).is_empty() {
                continue;
            }
            match batch.primitives {
                Primitives::Shadows(shadows) => {
                    for (index, shadow) in shadows.iter().enumerate() {
                        let area = covered(&shadow.bounds, &shadow.content_mask, part);
                        if area.is_empty() {
                            continue;
                        }
                        let hidden = if batch.has_later_cover {
                            let place = (number, index);
                            let hidden = self.hidden(
                                &mut covers_ready,
                                frame,
                                first_batch,
                                place,
                                area,
                                part,
                            );
                            if hidden == area {
                                continue;
                            }
                            hidden
                        } else {
                            DamageRegion::default()
                        };
                        self.shadows
                            .draw(shadow, hidden, &mut self.shapes, canvas, part);
                    }
                }
                // Quads and paths get the whole region, whose first row their patterns start at.
                Primitives::Quads(quads) => {
                    let first = std::mem::take(&mut first);
                    for (index, quad) in quads.iter().enumerate().skip(first) {
                        if batch.has_later_cover {
                            let place = (number, index);
                            let area = covered(&quad.bounds, &quad.content_mask, part);
                            if area.is_empty() {
                                continue;
                            }
                            let solid_color = quad.background.as_solid();
                            let split_candidate = solid_color.is_none_or(|color| {
                                let threshold = if color.a >= 1.0 { HIDDEN } else { COSTLY };
                                color.a > 0.0 && area.area() >= threshold
                            });
                            if split_candidate {
                                let is_sharp_solid = quad.border_widths == Edges::default()
                                    && quad.corner_radii == Corners::default()
                                    && solid_color.is_some();
                                if let Some(color) = solid_color
                                    && color.a >= 1.0
                                {
                                    self.ensure_covers(&mut covers_ready, frame, first_batch, part);
                                    let Some(hidden_upper) =
                                        self.later_cover_upper_bound(place, area)
                                    else {
                                        continue;
                                    };
                                    let min_hidden = if is_sharp_solid {
                                        area.area() / 2
                                    } else {
                                        area.area() / 3
                                    };
                                    if hidden_upper < min_hidden {
                                        if is_sharp_solid {
                                            let wash = Wash::new(blend::color(color));
                                            for (_, row) in canvas.rows(area) {
                                                wash.blend(row);
                                            }
                                        } else {
                                            quad::draw(
                                                quad,
                                                &mut self.shapes,
                                                &mut self.strips,
                                                &mut self.ramps,
                                                canvas,
                                                region,
                                            );
                                        }
                                        continue;
                                    }
                                }
                                self.compute_visible(
                                    &mut covers_ready,
                                    frame,
                                    first_batch,
                                    place,
                                    area,
                                    part,
                                );
                                if self.visible.is_empty() {
                                    continue;
                                }
                                if is_sharp_solid && let Some(color) = solid_color {
                                    let wash = Wash::new(blend::color(color));
                                    if color.a >= 1.0
                                        && (self.visible.len() > 6
                                            || self
                                                .visible
                                                .iter()
                                                .copied()
                                                .map(DamageRegion::area)
                                                .sum::<i64>()
                                                * 2
                                                > area.area())
                                    {
                                        for (_, row) in canvas.rows(area) {
                                            wash.blend(row);
                                        }
                                    } else {
                                        for &area in &self.visible {
                                            for (_, row) in canvas.rows(area) {
                                                wash.blend(row);
                                            }
                                        }
                                    }
                                    continue;
                                }
                                if solid_color.is_some_and(|color| color.a >= 1.0)
                                    && (self.visible.len() > 4
                                        || self
                                            .visible
                                            .iter()
                                            .copied()
                                            .map(DamageRegion::area)
                                            .sum::<i64>()
                                            * 3
                                            > area.area() * 2)
                                {
                                    quad::draw(
                                        quad,
                                        &mut self.shapes,
                                        &mut self.strips,
                                        &mut self.ramps,
                                        canvas,
                                        region,
                                    );
                                    continue;
                                }
                                for i in 0..self.visible.len() {
                                    let area = self.visible[i];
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
                            self.ensure_covers(&mut covers_ready, frame, first_batch, part);
                            if self.is_completely_hidden(place, area) {
                                continue;
                            }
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
                    if batch.has_later_cover {
                        self.ensure_covers(&mut covers_ready, frame, first_batch, part);
                    }
                    for (index, path) in paths.iter().enumerate() {
                        if batch.has_later_cover && !self.covers.is_empty() {
                            let area = covered(&path.bounds(), &path.paint().content_mask, part);
                            if area.is_empty() || self.is_completely_hidden((number, index), area) {
                                continue;
                            }
                        }
                        self.paths
                            .draw(path, &mut self.strips, &mut self.ramps, canvas, region);
                    }
                }
                Primitives::Underlines(underlines) => {
                    if batch.has_later_cover {
                        self.ensure_covers(&mut covers_ready, frame, first_batch, part);
                    }
                    for (index, underline) in underlines.iter().enumerate() {
                        if batch.has_later_cover && !self.covers.is_empty() {
                            let area = covered(&underline.bounds, &underline.content_mask, part);
                            if area.is_empty() || self.is_completely_hidden((number, index), area) {
                                continue;
                            }
                        }
                        underline::draw(underline, canvas, part);
                    }
                }
                Primitives::MonochromeSprites(sprites) => {
                    if batch.has_later_cover {
                        if self.collect_batch_covers(
                            &mut covers_ready,
                            frame,
                            first_batch,
                            number,
                            batch.bounds,
                            part,
                        ) {
                            continue;
                        }
                        self.glyphs.draw_monochrome_batch(
                            sprites,
                            frame.tiles,
                            canvas,
                            part,
                            &self.visible,
                        );
                    } else {
                        self.glyphs
                            .draw_monochrome_batch(sprites, frame.tiles, canvas, part, &[]);
                    }
                }
                Primitives::SubpixelSprites(sprites) => {
                    if batch.has_later_cover {
                        if self.collect_batch_covers(
                            &mut covers_ready,
                            frame,
                            first_batch,
                            number,
                            batch.bounds,
                            part,
                        ) {
                            continue;
                        }
                        self.glyphs.draw_subpixel_batch(
                            sprites,
                            frame.is_bgr,
                            frame.tiles,
                            canvas,
                            part,
                            &self.visible,
                        );
                    } else {
                        self.glyphs.draw_subpixel_batch(
                            sprites,
                            frame.is_bgr,
                            frame.tiles,
                            canvas,
                            part,
                            &[],
                        );
                    }
                }
                Primitives::PolychromeSprites(sprites) => {
                    let first = std::mem::take(&mut first);
                    for (index, sprite) in sprites.iter().enumerate().skip(first) {
                        if batch.has_later_cover {
                            let place = (number, index);
                            let area = covered(&sprite.bounds, &sprite.content_mask, part);
                            if area.is_empty() {
                                continue;
                            }
                            if image::is_large(sprite, COSTLY) {
                                self.compute_visible(
                                    &mut covers_ready,
                                    frame,
                                    first_batch,
                                    place,
                                    area,
                                    part,
                                );
                                for i in 0..self.visible.len() {
                                    let area = self.visible[i];
                                    image::draw(
                                        sprite,
                                        frame.tiles,
                                        &mut self.shapes,
                                        canvas,
                                        area,
                                    );
                                }
                                continue;
                            }
                            self.ensure_covers(&mut covers_ready, frame, first_batch, part);
                            if self.is_completely_hidden(place, area) {
                                continue;
                            }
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

    #[test]
    fn without_covers_still_drops_completely_hidden_parts_at_most_parts() {
        let area = DamageRegion {
            left: 0,
            top: 0,
            right: 1000,
            bottom: 1000,
        };
        let mut covers = Vec::new();
        for i in 0..30 {
            let x = i * 32;
            covers.push(Cover {
                batch: 1,
                index: i as usize,
                inside: DamageRegion {
                    left: x,
                    top: 0,
                    right: x + 28,
                    bottom: 200,
                },
            });
        }
        // A later full-region cover must clear every remaining fragment even after hitting
        // `MOST_PARTS`.
        covers.push(Cover {
            batch: 2,
            index: 0,
            inside: area,
        });
        let mut parts = Vec::new();
        without_covers_into(area, covers.iter(), &mut parts);
        assert!(parts.is_empty());
    }

    #[test]
    fn layered_occlusion_and_band_splitting_match_unculled_reference() {
        use crate::CpuRenderer;
        use gpui::{
            AtlasKey, Background, BorderStyle, ContentMask, DevicePixels, FontId, GlyphId, ImageId,
            PlatformAtlas as _, Primitive, RenderGlyphParams, RenderImageParams,
            TransformationMatrix, linear_color_stop, linear_gradient, point, rgba, size,
        };
        use std::borrow::Cow;

        const W: usize = 640;
        const H: usize = 400;
        let full = Bounds::new(
            point(ScaledPixels(0.0), ScaledPixels(0.0)),
            size(ScaledPixels(W as f32), ScaledPixels(H as f32)),
        );
        let mask = ContentMask { bounds: full };

        let mut renderer = CpuRenderer::default();
        let glyph_tile = renderer
            .sprite_atlas()
            .get_or_insert_with(
                AtlasKey::Glyph(RenderGlyphParams {
                    font_id: FontId(7),
                    glyph_id: GlyphId(1),
                    font_size: gpui::px(14.0),
                    subpixel_variant: gpui::Point::default(),
                    scale_factor: 1.0,
                    is_emoji: false,
                    subpixel_rendering: false,
                    dilation: 0,
                }),
                &mut || {
                    Ok(Some((
                        size(DevicePixels(8), DevicePixels(12)),
                        Cow::Owned((0..96u8).map(|i| i.wrapping_mul(11)).collect()),
                    )))
                },
            )
            .unwrap()
            .unwrap();
        let photo_tile = renderer
            .sprite_atlas()
            .get_or_insert_with(
                AtlasKey::Image(RenderImageParams {
                    image_id: ImageId(77),
                    frame_index: 0,
                }),
                &mut || {
                    Ok(Some((
                        size(DevicePixels(32), DevicePixels(32)),
                        Cow::Owned([90u8, 140, 210, 255].repeat(32 * 32)),
                    )))
                },
            )
            .unwrap()
            .unwrap();

        let mut scene = Scene::default();
        // Root background + bordered sharp sidebar + opaque gradient chat pane.
        scene.insert_primitive(Primitive::from(Quad {
            bounds: full,
            content_mask: mask,
            background: Background::from(rgba(0x1111_11ff)),
            ..Quad::default()
        }));
        scene.insert_primitive(Primitive::from(Quad {
            bounds: Bounds::new(
                point(ScaledPixels(0.0), ScaledPixels(0.0)),
                size(ScaledPixels(200.0), ScaledPixels(H as f32)),
            ),
            content_mask: mask,
            background: Background::from(rgba(0x1721_2bff)),
            border_widths: Edges {
                right: ScaledPixels(1.0),
                ..Edges::default()
            },
            border_color: rgba(0x0e16_21aa).into(),
            border_style: BorderStyle::Solid,
            ..Quad::default()
        }));
        scene.insert_primitive(Primitive::from(Quad {
            bounds: Bounds::new(
                point(ScaledPixels(200.0), ScaledPixels(0.0)),
                size(ScaledPixels(440.0), ScaledPixels(H as f32)),
            ),
            content_mask: mask,
            background: linear_gradient(
                135.0,
                linear_color_stop(rgba(0x1a28_38ff), 0.0),
                linear_color_stop(rgba(0x2840_58ff), 1.0),
            ),
            ..Quad::default()
        }));

        // Shadowed rounded bubbles, avatars, underlines, and glyphs underneath an overlay modal.
        for i in 0..4 {
            let y = 24.0 + i as f32 * 86.0;
            let bubble = Bounds::new(
                point(ScaledPixels(220.0), ScaledPixels(y)),
                size(ScaledPixels(360.0), ScaledPixels(68.0)),
            );
            let radii = Corners::all(ScaledPixels(12.0));
            scene.insert_primitive(Primitive::from(Shadow {
                order: 0,
                blur_radius: ScaledPixels(6.0),
                bounds: bubble.dilate(ScaledPixels(14.0)),
                corner_radii: radii,
                content_mask: mask,
                color: rgba(0x0000_0055).into(),
                shape_bounds: bubble,
                shape_corner_radii: radii,
                inset: false.into(),
                #[cfg(gpui_corner_curve)]
                corner_curve: Default::default(),
                pad: 0,
            }));
            scene.insert_primitive(Primitive::from(Quad {
                bounds: bubble,
                content_mask: mask,
                background: Background::from(rgba(0x2b52_78ff)),
                corner_radii: radii,
                ..Quad::default()
            }));
            scene.insert_primitive(Primitive::from(PolychromeSprite {
                order: 0,
                #[cfg(gpui_corner_curve)]
                corner_curve: Default::default(),
                pad: 0,
                tile: photo_tile,
                grayscale: false.into(),
                opacity: 1.0,
                bounds: Bounds::new(
                    point(ScaledPixels(16.0), ScaledPixels(y)),
                    size(ScaledPixels(32.0), ScaledPixels(32.0)),
                ),
                content_mask: mask,
                corner_radii: Corners::all(ScaledPixels(16.0)),
            }));
            scene.insert_primitive(Primitive::from(Underline {
                order: 0,
                wave_thickness: ScaledPixels(1.5),
                bounds: Bounds::new(
                    point(ScaledPixels(236.0), ScaledPixels(y + 42.0)),
                    size(ScaledPixels(240.0), ScaledPixels(2.0)),
                ),
                content_mask: mask,
                color: rgba(0x6ab2_f2ff).into(),
                thickness: ScaledPixels(1.5),
                wavy: false.into(),
            }));
            for g in 0..24 {
                scene.insert_primitive(Primitive::from(MonochromeSprite {
                    order: 0,
                    animation: Default::default(),
                    tile: glyph_tile,
                    bounds: Bounds::new(
                        point(
                            ScaledPixels(232.0 + g as f32 * 10.0),
                            ScaledPixels(y + 18.0),
                        ),
                        size(ScaledPixels(8.0), ScaledPixels(12.0)),
                    ),
                    content_mask: mask,
                    color: rgba(0xf0f4_f8ff).into(),
                    transformation: TransformationMatrix::unit(),
                }));
            }
        }

        // Translucent dim scrim + large rounded bordered opaque modal (>50% of middle bands)
        // + modal text on top.
        scene.insert_primitive(Primitive::from(Quad {
            bounds: full,
            content_mask: mask,
            background: Background::from(rgba(0x0000_0070)),
            ..Quad::default()
        }));
        let modal = Bounds::new(
            point(ScaledPixels(100.0), ScaledPixels(50.0)),
            size(ScaledPixels(440.0), ScaledPixels(300.0)),
        );
        scene.insert_primitive(Primitive::from(Quad {
            bounds: modal,
            content_mask: mask,
            background: Background::from(rgba(0x1c27_33ff)),
            corner_radii: Corners::all(ScaledPixels(12.0)),
            border_widths: Edges::all(ScaledPixels(1.5)),
            border_color: rgba(0x3a4d_63aa).into(),
            border_style: BorderStyle::Solid,
            ..Quad::default()
        }));
        for g in 0..20 {
            scene.insert_primitive(Primitive::from(MonochromeSprite {
                order: 0,
                animation: Default::default(),
                tile: glyph_tile,
                bounds: Bounds::new(
                    point(ScaledPixels(130.0 + g as f32 * 12.0), ScaledPixels(120.0)),
                    size(ScaledPixels(8.0), ScaledPixels(12.0)),
                ),
                content_mask: mask,
                color: rgba(0xffff_ffff).into(),
                transformation: TransformationMatrix::unit(),
            }));
        }
        scene.finish();

        // Check `last_opaque_cover` matches bordered sharp sidebar directly.
        let batches = Batches::new(&scene);
        assert_eq!(
            batches.last_opaque_cover(DamageRegion {
                left: 0,
                top: 0,
                right: 200,
                bottom: 64,
            }),
            Some((0, 1))
        );

        let whole = DamageRegion {
            left: 0,
            top: 0,
            right: W as i32,
            bottom: H as i32,
        };
        // Narrow 2-row strips have area 1280 < COVERED (2048), so all occlusion & band-splitting
        // paths are bypassed, giving an independent unculled reference.
        let mut reference = vec![0u32; W * H];
        renderer.draw_regions(
            &scene,
            Canvas::new(&mut reference, W, H),
            &[whole],
            Plan {
                threads: 1,
                rows: 2,
            },
        );

        for plan in [
            Plan {
                threads: 1,
                rows: usize::MAX,
            },
            Plan {
                threads: 1,
                rows: 64,
            },
            Plan {
                threads: 4,
                rows: 64,
            },
        ] {
            let mut actual = vec![0u32; W * H];
            renderer.draw_regions(&scene, Canvas::new(&mut actual, W, H), &[whole], plan);
            assert!(
                actual == reference,
                "rendered pixels differed from unculled reference under {plan:?}"
            );
        }
    }

    #[test]
    fn dense_card_grid_and_subpixel_boundary_cover_match_unculled_reference() {
        use crate::CpuRenderer;
        use gpui::{Background, BorderStyle, ContentMask, Primitive, point, rgba, size};

        const W: usize = 640;
        const H: usize = 400;
        let full = Bounds::new(
            point(ScaledPixels(0.0), ScaledPixels(0.0)),
            size(ScaledPixels(W as f32), ScaledPixels(H as f32)),
        );
        let mask = ContentMask { bounds: full };

        let mut scene = Scene::default();
        scene.insert_primitive(Primitive::from(Quad {
            bounds: full,
            content_mask: mask,
            background: Background::from(rgba(0x1115_1cff)),
            ..Quad::default()
        }));
        // Grid of 64 opaque bordered cards covering `area >= COVERED` without overlapping.
        for r in 0..8 {
            for c in 0..8 {
                let bounds = Bounds::new(
                    point(
                        ScaledPixels(8.0 + c as f32 * 78.0),
                        ScaledPixels(8.0 + r as f32 * 48.0),
                    ),
                    size(ScaledPixels(70.0), ScaledPixels(42.0)),
                );
                scene.insert_primitive(Primitive::from(Quad {
                    bounds,
                    content_mask: mask,
                    background: Background::from(rgba(0x1f2b_3aff)),
                    corner_radii: if (r + c) % 2 == 0 {
                        Corners::all(ScaledPixels(8.0))
                    } else {
                        Corners::default()
                    },
                    border_widths: Edges::all(ScaledPixels(1.0)),
                    border_color: rgba(0x3a4d_63ff).into(),
                    border_style: BorderStyle::Solid,
                    ..Quad::default()
                }));
            }
        }
        // Subpixel-aligned cover whose `covered` area exceeds `width * height` right near half-band.
        scene.insert_primitive(Primitive::from(Quad {
            bounds: Bounds::new(
                point(ScaledPixels(80.4), ScaledPixels(60.4)),
                size(ScaledPixels(400.2), ScaledPixels(320.2)),
            ),
            content_mask: mask,
            background: Background::from(rgba(0x2836_48ff)),
            ..Quad::default()
        }));
        scene.finish();

        let whole = DamageRegion {
            left: 0,
            top: 0,
            right: W as i32,
            bottom: H as i32,
        };
        let mut renderer = CpuRenderer::default();
        let mut reference = vec![0u32; W * H];
        renderer.draw_regions(
            &scene,
            Canvas::new(&mut reference, W, H),
            &[whole],
            Plan {
                threads: 1,
                rows: 2,
            },
        );
        for plan in [
            Plan {
                threads: 1,
                rows: usize::MAX,
            },
            Plan {
                threads: 1,
                rows: 64,
            },
            Plan {
                threads: 4,
                rows: 64,
            },
        ] {
            let mut actual = vec![0u32; W * H];
            renderer.draw_regions(&scene, Canvas::new(&mut actual, W, H), &[whole], plan);
            assert_eq!(actual, reference, "mismatch under {plan:?}");
        }
    }
}
