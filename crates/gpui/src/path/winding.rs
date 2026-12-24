//! Path fills by per-pixel winding.
//!
//! [`PathBuilder`](crate::PathBuilder) turns contours into closed chains of
//! monotone quadratic curves. To paint the resulting [`Path`](crate::Path), we compute the
//! winding number at each pixel on the GPU, as in Eric Lengyel's Slug: we
//! cast rays leftward and upward from the pixel and count crossings with the
//! path's curves. Crossings within the pixel contribute partial winding to
//! approximate coverage across its area. Coverage is then determined by the
//! fill rule.
//!
//! To reduce the number of curves tested against each ray, we preprocess the
//! path on the CPU, binning its curves into square cells. Each cell lists the
//! curves intersecting or near it. The cell size is chosen per path to balance
//! the cost of binning against the cost of shading (see `cell_size`).
//!
//! Curves outside a cell's list cannot contribute partial winding, so the
//! binner sums their winding contributions along a leftward ray from the
//! cell's top-left corner into a *backdrop*. For each pixel, the shader starts
//! with this backdrop and adds the contributions of the listed curves. It also
//! corrects the backdrop to account for unlisted curves' contribution between the
//! corner and the pixel.
//!
//! Neighboring cells with the same curve list and backdrop are merged into
//! rectangular [`PathTile`]s, which are uploaded to and drawn by the GPU. For
//! example, a large rectangle can become nine tiles: four corners, four edges,
//! and an interior.

use crate::{
    Bounds, PathCurve, PathTile, Point, ScaledPixels, point,
    scene::{BufferRetention, shrink_vec},
};
use gpui_util::collections::FxBuildHasher;
use std::{cell::RefCell, hash::BuildHasher, sync::OnceLock};

/// A tile lists every curve within this distance of its bounds. Any other curve
/// is more than half a pixel away from the tile, so it cannot contribute partial winding.
/// The extra 1/256 covers the rasterizer snapping tile edges to its subpixel grid.
const MARGIN: f32 = 0.5 + 1.0 / 256.0;

/// `f32::min`, `max` and `clamp` without IEEE-compliant NaN handling, which costs a
/// compare and blend per call on x86-64's baseline target.
trait FastFloat {
    fn fast_min(self, other: f32) -> f32;
    fn fast_max(self, other: f32) -> f32;
    fn fast_clamp(self, min: f32, max: f32) -> f32;
}

impl FastFloat for f32 {
    #[inline(always)]
    fn fast_min(self, other: f32) -> f32 {
        if self < other { self } else { other }
    }

    #[inline(always)]
    fn fast_max(self, other: f32) -> f32 {
        if self > other { self } else { other }
    }

    #[inline(always)]
    fn fast_clamp(self, min: f32, max: f32) -> f32 {
        self.fast_max(min).fast_min(max)
    }
}

/// A path's curves binned into tiles for one display scale.
#[derive(Debug, Default)]
pub(crate) struct PathTiles {
    bounds: Bounds<ScaledPixels>,
    tiles: Vec<PathTile>,
    /// Every tile's curve list, concatenated.
    curves: Vec<PathCurve>,
    geometry_key: OnceLock<u64>,
}

impl PartialEq for PathTiles {
    fn eq(&self, other: &Self) -> bool {
        // Сравнение кадров может уже вычислить ключ только у одного из двух контуров.
        self.bounds == other.bounds && self.tiles == other.tiles && self.curves == other.curves
    }
}

impl PathTiles {
    pub(crate) fn bounds(&self) -> Bounds<ScaledPixels> {
        self.bounds
    }

    pub(crate) fn painted_bounds(&self) -> Bounds<ScaledPixels> {
        if self.tiles.is_empty() {
            return self.bounds;
        }
        self.bounds.dilate(ScaledPixels(MARGIN))
    }

    pub(crate) fn tiles(&self) -> &[PathTile] {
        &self.tiles
    }

    pub(crate) fn curves(&self) -> &[PathCurve] {
        &self.curves
    }

    pub(crate) fn geometry_key(&self) -> u64 {
        *self
            .geometry_key
            .get_or_init(|| FxBuildHasher.hash_one((&self.curves, &self.tiles)))
    }

    pub(super) fn all_visible(&self, mask: Bounds<ScaledPixels>) -> bool {
        self.tiles.iter().all(|tile| visible(tile, mask))
    }

    /// Drops the tiles that lie entirely outside `mask`, along with their curves.
    pub(crate) fn retain_visible(&mut self, mask: Bounds<ScaledPixels>) {
        self.geometry_key.take();
        let curves = &mut self.curves;
        let mut kept = 0;
        // Tiles are in the order of their curve lists, so the lists only move down.
        self.tiles.retain_mut(|tile| {
            let keep = visible(tile, mask);
            if keep {
                let start = tile.curve_start as usize;
                let count = tile.curve_count as usize;
                if start != kept {
                    curves.copy_within(start..start + count, kept);
                    tile.curve_start = kept as u32;
                }
                kept += count;
            }
            keep
        });
        curves.truncate(kept);
        shrink_excess(&mut self.tiles);
        shrink_excess(&mut self.curves);
    }
}

fn shrink_excess<T>(vec: &mut Vec<T>) {
    if vec.is_empty() {
        *vec = Vec::new();
    } else if vec.capacity() > vec.len().saturating_add(vec.len() / 2) {
        vec.shrink_to_fit();
    }
}

fn visible(tile: &PathTile, mask: Bounds<ScaledPixels>) -> bool {
    tile.top_left.x < mask.right().0
        && tile.top_left.y < mask.bottom().0
        && tile.bottom_right.x > mask.origin.x.0
        && tile.bottom_right.y > mask.origin.y.0
}

pub(super) fn bin(curves: &[PathCurve], even_odd: bool, scale: f32) -> PathTiles {
    debug_assert!(scale > 0.0 && scale.is_finite(), "invalid scale {scale}");
    if curves.is_empty() {
        return PathTiles::default();
    }
    BINNER.with_borrow_mut(|binner| {
        let (min, max, length) = binner.scale(curves, scale);
        let input_used = binner.input.len();
        let Some(grid) = Grid::covering(min, max, curves.len(), length) else {
            log::warn!("path spanning {min:?} to {max:?} device pixels overflows; skipping");
            binner.shrink_buffers(input_used, 0, 0, 0, 0, 0);
            return PathTiles::default();
        };
        let presort = grid.should_presort(curves.len(), length);
        let spans_used = if presort {
            binner.list_curves::<true>(&grid)
        } else {
            binner.list_curves::<false>(&grid)
        };
        let cell_ends_used = binner.cell_ends.len();
        let steps_used = binner.steps.len();
        let keys_used = binner.keys.len();
        let (tiles, curves, row_runs_used) = if presort {
            binner.merge_cells::<true>(&grid, even_odd)
        } else {
            binner.merge_cells::<false>(&grid, even_odd)
        };
        binner.shrink_buffers(
            input_used,
            spans_used,
            cell_ends_used,
            steps_used,
            keys_used,
            row_runs_used,
        );
        let device = |p: Point<f32>| point(ScaledPixels(p.x), ScaledPixels(p.y));
        PathTiles {
            bounds: Bounds::from_corners(device(min), device(max)),
            tiles,
            curves,
            geometry_key: OnceLock::new(),
        }
    })
}

// Even with u32::MAX curves, the area and listing cost fit comfortably
// in f32 up to this extent. Keep the original rounding for those paths.
const MAX_F32_EXTENT: f32 = u32::MAX as f32;

/// Picks the power-of-two cell size that minimizes the estimated time spent
/// binning and shading. Smaller cells list each curve in more cells, which
/// costs CPU time. Larger cells make the shader evaluate each listed curve at
/// more pixels, which costs GPU time.
///
/// We estimate the binning and shading time by the following cost model,
/// expressed in terms of shader evaluations of one curve at one pixel:
///
/// ```text
/// cost = listings * (LISTING_CPU_COST + area) + empty_cells * EMPTY_CELL_CPU_COST
/// ```
fn cell_size<T>(curves: T, length: T, size: Point<f32>) -> f32
where
    T: Copy
        + From<f32>
        + PartialOrd
        + std::ops::Add<Output = T>
        + std::ops::Sub<Output = T>
        + std::ops::Mul<Output = T>
        + std::ops::Div<Output = T>,
{
    // The CPU time of a listing and an empty cell, in shader evaluations,
    // measured about 634 and 207 on a desktop (RX 6600) and 68 and 21 on an
    // integrated GPU (HD 4600). Of the values in between, these lost the least
    // on either machine, measuring CPU and GPU time on realistic paths. Walking
    // a cell that lists curves has no cost: giving it one made dashed lines use
    // larger cells, which cost far more GPU time than it saved on the CPU.
    const LISTING_CPU_COST: f32 = 320.0;
    const EMPTY_CELL_CPU_COST: f32 = 95.0;
    // Smaller cells save GPU time, but on realistic paths they measured
    // costing more CPU time than they saved, on both machines.
    const MIN_CELL_SIZE: f32 = 16.0;
    // Limits the grid's memory and walking time when the estimate undercounts
    // empty cells, as when most curves crowd into a few cells of a large path.
    const MAX_GRID_CELLS: f32 = 4096.0;

    let grid_cells = |cell_size: f32| {
        ((size.x / cell_size).floor() + 1.0) * ((size.y / cell_size).floor() + 1.0)
    };
    let extent = size.x.fast_max(size.y);
    let mut cell_size = MIN_CELL_SIZE;
    while grid_cells(cell_size) > MAX_GRID_CELLS {
        cell_size *= 2.0;
    }
    let mut best = (T::from(f32::INFINITY), cell_size);
    loop {
        let listings = if cell_size >= extent {
            curves
        } else {
            // Since curves are monotone, each crosses about `(w + h) / cell_size` grid lines.
            curves + length / T::from(cell_size)
        };
        let area = T::from(cell_size.fast_min(size.x)) * T::from(cell_size.fast_min(size.y))
            / T::from(2.0);
        let cells = T::from(grid_cells(cell_size));
        let empty_cells = if cells > listings {
            cells - listings
        } else {
            T::from(0.0)
        };
        let cost = listings * (T::from(LISTING_CPU_COST) + area)
            + empty_cells * T::from(EMPTY_CELL_CPU_COST);
        if cost < best.0 {
            best = (cost, cell_size);
        }
        let next = cell_size * 2.0;
        if cell_size >= extent || !next.is_finite() {
            return best.1;
        }
        cell_size = next;
    }
}

fn fills(winding: i32, even_odd: bool) -> bool {
    if even_odd {
        winding % 2 != 0
    } else {
        winding != 0
    }
}

#[derive(Default)]
struct Binner {
    /// The path's curves, scaled into device pixels.
    input: Vec<PathCurve>,
    spans: Vec<Span>,
    /// Per cell, where its list ends in `keys`. Reused while binning, as in a
    /// counting sort: `find_spans` stores each cell's count here, and
    /// `fill_cells` turns the counts into starts and advances them as it
    /// fills each list.
    cell_ends: Vec<usize>,
    /// Per cell, the winding steps of curves crossing its row's top to its
    /// left, other than those it lists.
    steps: Vec<i32>,
    /// Each cell's listings: a curve's leftmost x above its index.
    keys: Vec<u64>,
    /// The current row's runs.
    runs: Vec<Run>,
    /// The previous row's runs, whose tiles the current row can extend down.
    above: Vec<Run>,
    retention: BinnerRetention,
}

#[derive(Default)]
struct BinnerRetention {
    input: BufferRetention,
    spans: BufferRetention,
    cell_ends: BufferRetention,
    steps: BufferRetention,
    keys: BufferRetention,
    runs: BufferRetention,
    above: BufferRetention,
}

thread_local! {
    static BINNER: RefCell<Binner> = Default::default();
}

/// A curve's run of consecutive cells within a row.
struct Span {
    cell: usize,
    count: usize,
    key: u64,
}

impl Binner {
    fn scale(&mut self, curves: &[PathCurve], scale: f32) -> (Point<f32>, Point<f32>, f64) {
        let mut min = point(f32::INFINITY, f32::INFINITY);
        let mut max = point(f32::NEG_INFINITY, f32::NEG_INFINITY);
        let mut length = 0.0;
        let mut wide_length = 0.0;
        self.input.clear();
        self.input.extend(curves.iter().map(|curve| {
            let curve = curve.scaled(scale);
            // The extents of a monotone curve can be computed from its endpoints.
            min.x = min.x.fast_min(curve.min_x());
            max.x = max.x.fast_max(curve.max_x());
            min.y = min.y.fast_min(curve.p0.y);
            max.y = max.y.fast_max(curve.p1.y);
            let width = curve.max_x() - curve.min_x();
            if width > MAX_F32_EXTENT || curve.p1.y - curve.p0.y > MAX_F32_EXTENT {
                wide_length += f64::from(width) + (f64::from(curve.p1.y) - f64::from(curve.p0.y));
            } else {
                length += width + curve.p1.y - curve.p0.y;
            }
            curve
        }));
        let length = f64::from(length) + wide_length;
        (min, max, length)
    }

    fn list_curves<const PRESORT: bool>(&mut self, grid: &Grid) -> usize {
        let cells = grid.rows * grid.columns;
        self.cell_ends.clear();
        self.steps.clear();
        self.steps.resize(cells, 0);
        if cells == 1 || PRESORT {
            self.keys.clear();
            self.keys.extend(
                self.input
                    .iter()
                    .enumerate()
                    .map(|(index, curve)| curve.key(index)),
            );
        }
        if cells == 1 {
            // A single cell lists every curve and has no backdrop steps.
            self.cell_ends.push(self.input.len());
            0
        } else {
            self.cell_ends.resize(cells, 0);
            if PRESORT {
                // fill_cells сохранит порядок обхода кривых в каждой ячейке.
                self.keys.sort_unstable();
            }
            self.find_spans::<PRESORT>(grid);
            self.fill_cells();
            self.spans.len()
        }
    }

    fn find_spans<const PRESORT: bool>(&mut self, grid: &Grid) {
        self.spans.clear();
        let columns = grid.columns;
        for (index, curve) in self.input.iter().enumerate() {
            let (curve, key) = if PRESORT {
                let key = self.keys[index];
                (&self.input[key as u32 as usize], key)
            } else {
                (curve, curve.key(index))
            };
            let first_row = grid.row_of(curve.p0.y - MARGIN);
            let last_row = grid.row_of(curve.p1.y + MARGIN);
            let inv_by = if curve.a.y == 0.0 && curve.b.y != 0.0 {
                1.0 / curve.b.y
            } else {
                0.0
            };
            let mut row_top = grid.y(first_row);
            for row in first_row..=last_row {
                let row_bottom = grid.y(row + 1);
                let (low, high) =
                    curve.x_range_linear(row_top - MARGIN, row_bottom + MARGIN, inv_by);
                let first = grid.column_of(low - MARGIN);
                let last = grid.column_of(high + MARGIN);
                let cell = row * columns + first;
                let count = last + 1 - first;
                self.spans.push(Span { cell, count, key });
                for listings in &mut self.cell_ends[cell..cell + count] {
                    *listings += 1;
                }

                // If this curve contributes to cell backdrops, record its contribution
                // in the first cell to the right of its span.
                if curve.crosses(row_top) && last + 1 < columns {
                    self.steps[cell + count] += curve.step();
                }
                row_top = row_bottom;
            }
        }
    }

    fn fill_cells(&mut self) {
        let mut total = 0;
        for end in self.cell_ends.iter_mut() {
            let count = *end;
            *end = total;
            total += count;
        }
        self.keys.resize(total, 0);
        for span in &self.spans {
            for cursor in &mut self.cell_ends[span.cell..span.cell + span.count] {
                self.keys[*cursor] = span.key;
                *cursor += 1;
            }
        }
    }

    fn merge_cells<const PRESORT: bool>(
        &mut self,
        grid: &Grid,
        even_odd: bool,
    ) -> (Vec<PathTile>, Vec<PathCurve>, usize) {
        let Binner {
            input,
            steps,
            cell_ends,
            keys,
            runs,
            above,
            retention,
            ..
        } = self;
        // A cell contributes at most one tile. Cap the usual first allocation for small grids.
        let mut tiles: Vec<PathTile> = Vec::with_capacity((grid.rows * grid.columns).min(4));
        // Each listing is copied at most once.
        let mut curves = Vec::with_capacity(keys.len());
        // An inverted box marks tiles with no curves. Keep even that box
        // finite on wide grids without changing ordinary geometry keys.
        let empty = if grid.cell_size > MAX_F32_EXTENT {
            f32::MAX
        } else {
            f32::INFINITY
        };
        let mut peak_row_runs = 0;
        above.clear();
        let mut cell_start = 0;
        let columns = grid.columns;
        let mut row_top = grid.y(0);
        for row in 0..grid.rows {
            let row_bottom = grid.y(row + 1);
            runs.clear();
            let mut backdrop = 0;
            let row_base = row * columns;
            let row_steps = &steps[row_base..row_base + columns];
            let row_ends = &cell_ends[row_base..row_base + columns];
            for column in 0..columns {
                backdrop += row_steps[column];
                let cell_end = row_ends[column];
                let list = (cell_start, cell_end);
                cell_start = cell_end;

                if list.0 == list.1 {
                    if !fills(backdrop, even_odd) {
                        continue;
                    }
                    if let Some(last) = runs.last_mut()
                        && last.end == column
                        && last.backdrop == backdrop
                        && last.list.0 == last.list.1
                    {
                        last.end = column + 1;
                        last.bottom_right.x = last.bottom_right.x.fast_max(grid.x(column + 1));
                        continue;
                    }
                    runs.push(Run {
                        start: column,
                        end: column + 1,
                        backdrop,
                        list,
                        top_left: point(grid.x(column), row_top),
                        bottom_right: point(grid.x(column + 1), row_bottom),
                        curves_min: point(empty, empty),
                        curves_max: point(-empty, -empty),
                        tile: 0,
                    });
                    continue;
                }

                if !PRESORT {
                    keys[list.0..list.1].sort_unstable();
                }
                let cell = Cell {
                    left: grid.x(column),
                    top: row_top,
                    right: grid.x(column + 1),
                    bottom: row_bottom,
                };
                let mut measure = Measure::new(cell, backdrop);
                for &key in &keys[list.0..list.1] {
                    measure.add(&input[key as u32 as usize]);
                }
                let Some((top_left, bottom_right)) = measure.quad(even_odd) else {
                    continue;
                };
                let run = Run {
                    start: column,
                    end: column + 1,
                    backdrop,
                    list,
                    top_left,
                    bottom_right,
                    curves_min: measure.min,
                    curves_max: measure.max,
                    tile: 0,
                };
                match runs.last_mut() {
                    Some(last) if last.end == run.start && last.shades_like(&run, keys) => {
                        last.end = run.end;
                        extend_quad(&mut last.top_left, &mut last.bottom_right, &run);
                    }
                    _ => runs.push(run),
                }
            }

            // Both rows' runs are in column order.
            let mut above_runs = above.iter().peekable();
            for run in runs.iter_mut() {
                while above_runs
                    .next_if(|other| other.start < run.start)
                    .is_some()
                {}
                let matching = above_runs.next_if(|other| {
                    other.start == run.start && other.end == run.end && other.shades_like(run, keys)
                });
                run.tile = match matching {
                    Some(above_run) => {
                        if let Some(tile) = tiles.get_mut(above_run.tile) {
                            extend_quad(&mut tile.top_left, &mut tile.bottom_right, run);
                        }
                        above_run.tile
                    }
                    None => {
                        let curve_start = curves.len();
                        let (curves_top_left, curves_bottom_right) = if run.list.0 == run.list.1 {
                            (point(empty, empty), point(-empty, -empty))
                        } else {
                            // The rasterizer snaps tile edges to its subpixel grid, so it can
                            // shade a pixel just outside a tile. Where the tile is trimmed, that
                            // pixel would also be outside the box, and be wrongly filled. Dilate
                            // the box by more than the largest snapping error to prevent this.
                            const BOX_MARGIN: f32 = MARGIN + 1.0 / 16.0;
                            curves.extend(
                                keys[run.list.0..run.list.1]
                                    .iter()
                                    .map(|&key| input[key as u32 as usize]),
                            );
                            (
                                point(
                                    empty.fast_min(run.curves_min.x - BOX_MARGIN),
                                    empty.fast_min(run.curves_min.y - BOX_MARGIN),
                                ),
                                point(
                                    (-empty).fast_max(run.curves_max.x + BOX_MARGIN),
                                    (-empty).fast_max(run.curves_max.y + BOX_MARGIN),
                                ),
                            )
                        };
                        tiles.push(PathTile {
                            paint: 0,
                            curve_start: curve_start as u32,
                            curve_count: (curves.len() - curve_start) as u32,
                            top_left: run.top_left,
                            bottom_right: run.bottom_right,
                            reference: point(grid.x(run.start), row_top),
                            backdrop: run.backdrop,
                            curves_top_left,
                            curves_bottom_right,
                        });
                        tiles.len() - 1
                    }
                };
            }
            peak_row_runs = peak_row_runs.max(runs.len());
            std::mem::swap(above, runs);
            row_top = row_bottom;
        }
        if grid.rows % 2 == 1 {
            std::mem::swap(&mut retention.above, &mut retention.runs);
        }
        shrink_excess(&mut tiles);
        shrink_excess(&mut curves);
        (tiles, curves, peak_row_runs)
    }

    fn shrink_buffers(
        &mut self,
        input_used: usize,
        spans_used: usize,
        cell_ends_used: usize,
        steps_used: usize,
        keys_used: usize,
        row_runs_used: usize,
    ) {
        self.input.clear();
        self.spans.clear();
        self.cell_ends.clear();
        self.steps.clear();
        self.keys.clear();
        self.runs.clear();
        self.above.clear();
        shrink_vec(&mut self.input, &mut self.retention.input, input_used);
        shrink_vec(&mut self.spans, &mut self.retention.spans, spans_used);
        shrink_vec(
            &mut self.cell_ends,
            &mut self.retention.cell_ends,
            cell_ends_used,
        );
        shrink_vec(&mut self.steps, &mut self.retention.steps, steps_used);
        shrink_vec(&mut self.keys, &mut self.retention.keys, keys_used);
        shrink_vec(&mut self.runs, &mut self.retention.runs, row_runs_used);
        shrink_vec(&mut self.above, &mut self.retention.above, row_runs_used);
    }
}

/// Maps finite floats to integers in the same order.
fn ordered_bits(x: f32) -> u32 {
    let bits = x.to_bits();
    if bits >> 31 == 1 {
        !bits
    } else {
        bits | 1 << 31
    }
}

/// Consecutive cells in a row, over columns `start..end`, that would be
/// shaded identically.
#[derive(Clone, Copy)]
struct Run {
    start: usize,
    end: usize,
    backdrop: i32,
    /// The cells' list, as a range of `keys`.
    list: (usize, usize),
    top_left: Point<f32>,
    bottom_right: Point<f32>,
    curves_min: Point<f32>,
    curves_max: Point<f32>,
    tile: usize,
}

impl Run {
    /// Whether the two have the same backdrop and list the same curves.
    #[inline]
    fn shades_like(&self, other: &Run, keys: &[u64]) -> bool {
        self.backdrop == other.backdrop
            && self.list.1 - self.list.0 == other.list.1 - other.list.0
            && (self.list.0 == self.list.1
                || keys[self.list.0..self.list.1] == keys[other.list.0..other.list.1])
    }
}

/// Grows a quad to cover a run's quad.
fn extend_quad(top_left: &mut Point<f32>, bottom_right: &mut Point<f32>, run: &Run) {
    top_left.x = top_left.x.fast_min(run.top_left.x);
    top_left.y = top_left.y.fast_min(run.top_left.y);
    bottom_right.x = bottom_right.x.fast_max(run.bottom_right.x);
    bottom_right.y = bottom_right.y.fast_max(run.bottom_right.y);
}

struct Grid {
    left: f32,
    top: f32,
    cell_size: f32,
    inv_cell_size: f64,
    columns: usize,
    rows: usize,
}

impl Grid {
    fn should_presort(&self, curves: usize, length: f64) -> bool {
        const MIN_AVERAGE_CELLS: usize = 4;
        // Первая ячейка учитывается без пересечения границы. Остальные
        // оцениваем по средней длине монотонной кривой в координатах сетки.
        self.rows * self.columns >= MIN_AVERAGE_CELLS
            // Сумма шагов в любой перестановке должна помещаться в i32.
            && i32::try_from(curves).is_ok()
            && length >= (MIN_AVERAGE_CELLS - 1) as f64 * f64::from(self.cell_size) * curves as f64
    }

    fn covering(min: Point<f32>, max: Point<f32>, curves: usize, length: f64) -> Option<Self> {
        let left = (min.x - MARGIN).floor();
        let top = (min.y - MARGIN).floor();
        let size = point(max.x + MARGIN - left, max.y + MARGIN - top);
        if !(size.x.is_finite() && size.y.is_finite()) {
            return None;
        }
        // Preserve f32 rounding at cost ties for ordinary paths.
        let cell_size = if size.x.fast_max(size.y) > MAX_F32_EXTENT {
            cell_size(curves as f64, length, size)
        } else {
            cell_size(curves as f32, length as f32, size)
        };
        if !cell_size.is_finite() {
            return None;
        }
        Some(Self {
            left,
            top,
            cell_size,
            inv_cell_size: 1.0 / f64::from(cell_size),
            columns: (size.x / cell_size) as usize + 1,
            rows: (size.y / cell_size) as usize + 1,
        })
    }

    #[inline(always)]
    fn column_of(&self, x: f32) -> usize {
        let column = (f64::from(x) - f64::from(self.left)) * self.inv_cell_size;
        (column as usize).min(self.columns - 1)
    }

    #[inline(always)]
    fn row_of(&self, y: f32) -> usize {
        let row = (f64::from(y) - f64::from(self.top)) * self.inv_cell_size;
        (row as usize).min(self.rows - 1)
    }

    // The offset can overflow f32 even when adding the origin brings
    // the edge back in range. The power-of-two step scales the index exactly.
    // The last cell can extend past f32::MAX even when the path fits.
    #[inline(always)]
    fn x(&self, column: usize) -> f32 {
        let offset = column as f64 * f64::from(self.cell_size);
        ((f64::from(self.left) + offset) as f32).fast_min(f32::MAX)
    }

    #[inline(always)]
    fn y(&self, row: usize) -> f32 {
        let offset = row as f64 * f64::from(self.cell_size);
        ((f64::from(self.top) + offset) as f32).fast_min(f32::MAX)
    }
}

#[derive(Clone, Copy)]
struct Cell {
    left: f32,
    top: f32,
    right: f32,
    bottom: f32,
}

/// Accumulates the bounds and windings of a cell's curves, to trim its quad.
struct Measure {
    cell: Cell,
    backdrop: i32,
    min: Point<f32>,
    max: Point<f32>,
    /// Left of and above every curve, no correction applies, so the winding
    /// is the backdrop. Right of every curve, it is the backdrop plus the
    /// curves crossing the cell's top; below every curve, the backdrop
    /// corrected for the endpoints beside the cell's left edge.
    right_winding: i32,
    bottom_winding: i32,
}

impl Measure {
    fn new(cell: Cell, backdrop: i32) -> Self {
        Self {
            cell,
            backdrop,
            min: point(f32::INFINITY, f32::INFINITY),
            max: point(f32::NEG_INFINITY, f32::NEG_INFINITY),
            right_winding: backdrop,
            bottom_winding: backdrop,
        }
    }

    #[inline(always)]
    fn add(&mut self, curve: &PathCurve) {
        let cell = self.cell;
        self.min.x = self.min.x.fast_min(curve.min_x());
        self.max.x = self.max.x.fast_max(curve.max_x());
        self.min.y = self.min.y.fast_min(curve.p0.y);
        self.max.y = self.max.y.fast_max(curve.p1.y);
        if curve.crosses(cell.top) {
            self.right_winding += curve.step();
        }
        for (endpoint, step) in curve.endpoints() {
            if endpoint.x <= cell.left && endpoint.y > cell.top {
                self.bottom_winding -= step;
            }
        }
    }

    /// The top-left and bottom-right corners of the quad to shade, if any:
    /// the cell, trimmed to within `MARGIN` of the curves on each side where
    /// the winding beyond them leaves pixels unfilled.
    #[inline(always)]
    fn quad(&self, even_odd: bool) -> Option<(Point<f32>, Point<f32>)> {
        let cell = self.cell;
        let clamp_x = |x: f32| x.fast_clamp(cell.left, cell.right);
        let clamp_y = |y: f32| y.fast_clamp(cell.top, cell.bottom);
        let unfilled = !fills(self.backdrop, even_odd);
        let left = if unfilled {
            clamp_x(self.min.x - MARGIN)
        } else {
            cell.left
        };
        let top = if unfilled {
            clamp_y(self.min.y - MARGIN)
        } else {
            cell.top
        };
        let right = if fills(self.right_winding, even_odd) {
            cell.right
        } else {
            clamp_x(self.max.x + MARGIN)
        };
        let bottom = if fills(self.bottom_winding, even_odd) {
            cell.bottom
        } else {
            clamp_y(self.max.y + MARGIN)
        };
        (left < right && top < bottom).then(|| (point(left, top), point(right, bottom)))
    }
}

impl PathCurve {
    fn scaled(&self, scale: f32) -> Self {
        let scale_point = |p: Point<f32>| point(p.x * scale, p.y * scale);
        Self {
            p0: scale_point(self.p0),
            p1: scale_point(self.p1),
            a: scale_point(self.a),
            b: scale_point(self.b),
            sign: self.sign,
            pad: 0,
        }
    }

    // The shader exits early on leftmost x. Break ties by input order.
    fn key(&self, index: usize) -> u64 {
        u64::from(ordered_bits(self.min_x())) << 32 | index as u64
    }

    fn min_x(&self) -> f32 {
        self.p0.x.fast_min(self.p1.x)
    }

    fn max_x(&self) -> f32 {
        self.p0.x.fast_max(self.p1.x)
    }

    fn step(&self) -> i32 {
        if self.sign < 0.0 { -1 } else { 1 }
    }

    /// Whether the curve crosses the horizontal line at `y`. It's half-open,
    /// so where two curves meet on the line, exactly one of them crosses it.
    fn crosses(&self, y: f32) -> bool {
        self.p0.y <= y && y < self.p1.y
    }

    /// Each endpoint with the step the shader corrects for it.
    fn endpoints(&self) -> [(Point<f32>, i32); 2] {
        [(self.p0, self.step()), (self.p1, -self.step())]
    }

    /// The curve's x extent between two heights, reusing a hoisted `1.0 / b.y` for linear pieces.
    #[inline]
    fn x_range_linear(&self, top: f32, bottom: f32, inv_by: f32) -> (f32, f32) {
        let top = top.fast_max(self.p0.y);
        let bottom = bottom.fast_min(self.p1.y);
        let x_top = if top <= self.p0.y {
            self.p0.x
        } else {
            self.x_at_y_linear(top, inv_by)
        };
        let x_bottom = if bottom >= self.p1.y {
            self.p1.x
        } else {
            self.x_at_y_linear(bottom, inv_by)
        };
        // Clamped so rounding can't carry the range past the curve's extent.
        (
            x_top.fast_min(x_bottom).fast_max(self.min_x()),
            x_top.fast_max(x_bottom).fast_min(self.max_x()),
        )
    }

    #[inline]
    fn x_at_y_linear(&self, y: f32, inv_by: f32) -> f32 {
        if self.a.y == 0.0 {
            if inv_by == 0.0 {
                return self.p0.x;
            }
            let t = ((y - self.p0.y) * inv_by).fast_clamp(0.0, 1.0);
            return (self.a.x * t + self.b.x) * t + self.p0.x;
        }
        let t = monotone_quadratic_root(self.a.y, self.b.y, self.p0.y - y, 1.0);
        (self.a.x * t + self.b.x) * t + self.p0.x
    }
}

/// Solves a*t^2 + b*t + c = 0 for the root in [0, 1] on a monotone piece.
fn monotone_quadratic_root(a: f32, b: f32, c: f32, direction: f32) -> f32 {
    let discriminant = (b * b - 4.0 * a * c).fast_max(0.0);
    let denominator = b + direction * discriminant.sqrt();
    if denominator == 0.0 {
        return 0.0;
    }
    (-2.0 * c / denominator).fast_clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ContentMask, PaintedPath, Path, PathBuilder, Pixels, Scene, black, path::Outline, px, size,
    };
    use gpui_util::collections::FxHashMap;

    #[test]
    fn presorted_spans_match_locally_sorted_cells() {
        let mut outline = Outline::default();
        // Повторяющиеся X принадлежат кривым с разным наклоном, поэтому
        // перестановка кривых с равными X заметна в выходных списках.
        for (index, x) in [8.0, -6.0, 8.0, 2.0, -6.0, 5.0, -2.0, 2.0]
            .into_iter()
            .enumerate()
        {
            let end = x + 112.0 + index as f32;
            outline.move_to(point(x, -10.0));
            outline.curve_to(point(end, 102.0), point(x + 36.0, 54.0));
            outline.line_to(point(end + 3.0, 102.0));
            outline.curve_to(point(x + 3.0, -10.0), point(x + 39.0, 54.0));
            outline.close();
        }
        let curves = outline.into_curves().expect("допустимые кривые");
        let mut local = Binner::default();
        let (min, max, length) = local.scale(&curves, 1.0);
        let grid = Grid::covering(min, max, curves.len(), length).expect("сетка для контура");
        assert!(grid.rows > 1 && grid.columns > 1);
        assert!(grid.should_presort(curves.len(), length));

        // bin очищает рабочие буферы. Проверяем порядок до их очистки.
        let span_count = local.list_curves::<true>(&grid);
        assert!(span_count > 1);
        assert!(
            local
                .spans
                .windows(2)
                .all(|pair| pair[0].key <= pair[1].key)
        );
        assert_eq!(local.list_curves::<false>(&grid), span_count);
        assert!(local.spans.windows(2).any(|pair| pair[0].key > pair[1].key));

        for even_odd in [false, true] {
            let actual = bin(&curves, even_odd, 1.0);
            let (tiles, curves, _) = local.merge_cells::<false>(&grid, even_odd);
            assert!(!tiles.is_empty() && !curves.is_empty());
            assert_eq!(actual.tiles(), tiles.as_slice());
            assert_eq!(actual.curves(), curves.as_slice());
        }
    }

    #[test]
    fn single_cell_lists_all_curves_in_shader_order() {
        let path = square(-5., 1., 5., 11.);
        let tiles = path.bin(1.);
        let mut expected = path.data.curves.to_vec();
        expected.sort_by(|a, b| a.min_x().total_cmp(&b.min_x()));
        assert_eq!(tiles.tiles().len(), 1);
        assert_eq!(tiles.tiles.capacity(), 1);
        assert_eq!(tiles.tiles()[0].backdrop, 0);
        assert_eq!(tiles.curves(), expected);
    }

    /// A rectangle spanning many cells is four edge strips, four corners and
    /// one interior, however many cells it covers.
    #[test]
    fn rectangle_is_nine_tiles() {
        let path = square(100., 40., 900., 600.);
        assert_eq!(path.bin(1.25).tiles().len(), 9);
    }

    /// A path far larger than the window is binned coarsely, and painting it
    /// keeps only the tiles its clip shows.
    #[test]
    fn huge_path_paints_only_visible_tiles() {
        let path = square(-20000., -20000., 20000., 20000.);
        let tile_count = path.bin(1.5).tiles().len();
        assert!(tile_count < 10_000, "{tile_count} tiles");

        let mask = Bounds {
            origin: point(px(300.), px(200.)),
            size: size(px(120.), px(90.)),
        };
        let mut scene = Scene::default();
        scene.insert_primitive(PaintedPath::new(
            path,
            1.5,
            ContentMask { bounds: mask },
            black().into(),
        ));
        scene.finish();
        let painted: usize = scene.paths.iter().map(PaintedPath::tile_count).sum();
        assert!(painted > 0 && painted < 20, "{painted} tiles");
    }

    /// A chart much wider than its clip uploads only the curves of the tiles
    /// that are left, and those tiles still find their own curves.
    #[test]
    fn clipped_path_keeps_only_visible_curves() {
        let points: Vec<Point<Pixels>> = (0..4000)
            .map(|i| point(px(i as f32 * 10.), px(if i % 2 == 0 { 0. } else { 100. })))
            .collect();
        let mut builder = PathBuilder::fill();
        builder.add_polygon(&points, true);
        let path = builder.build().unwrap();

        let all = path.bin(1.);
        let mut visible = path.bin(1.);
        let full_key = visible.geometry_key();
        assert_eq!(visible, all);
        visible.retain_visible(Bounds {
            origin: point(ScaledPixels(1000.), ScaledPixels(0.)),
            size: size(ScaledPixels(400.), ScaledPixels(100.)),
        });
        assert_ne!(visible.geometry_key(), full_key);
        assert!(!visible.tiles().is_empty());
        for tile in visible.tiles() {
            let original = all
                .tiles()
                .iter()
                .find(|original| original.reference == tile.reference)
                .unwrap();
            let list = |tiles: &PathTiles, tile: &PathTile| {
                let start = tile.curve_start as usize;
                tiles.curves()[start..start + tile.curve_count as usize].to_vec()
            };
            assert_eq!(list(&visible, tile), list(&all, original));
        }
        let listed: u32 = visible.tiles().iter().map(|tile| tile.curve_count).sum();
        assert_eq!(
            visible.curves().len(),
            listed as usize,
            "of {} curves in the whole path",
            all.curves().len()
        );
    }

    #[test]
    fn large_finite_path_keeps_finite_tiles() {
        let mut builder = PathBuilder::fill();
        builder.add_polygon(
            &[
                point(px(0.0), px(0.51)),
                point(px(2.0e38), px(0.51)),
                point(px(2.0e38), px(0.52)),
            ],
            true,
        );
        let check = |tiles: &PathTiles| {
            assert!(!tiles.tiles().is_empty());
            for tile in tiles.tiles() {
                for p in [
                    tile.top_left,
                    tile.bottom_right,
                    tile.reference,
                    tile.curves_top_left,
                    tile.curves_bottom_right,
                ] {
                    assert!(p.x.is_finite() && p.y.is_finite());
                }
            }
            for curve in tiles.curves() {
                for p in [curve.p0, curve.p1, curve.a, curve.b] {
                    assert!(p.x.is_finite() && p.y.is_finite());
                }
                assert!(curve.sign.is_finite());
            }
        };
        let triangle = builder.build().unwrap().bin(1.0);
        check(&triangle);
        assert_eq!((triangle.tiles().len(), triangle.curves().len()), (2, 5));

        let rectangles = [
            square(-1.69e38, -1.69e38, 1.69e38, 1.69e38),
            square(-1.69e38, -1.0e38, 1.69e38, 1.0e38),
            square(0.0, 0.0, 3.38e38, 3.38e38),
            square(0.0, -1.0e38, 3.38e38, 1.0e38),
            square(-1.0e38, 0.0, 1.0e38, 3.38e38),
        ]
        .map(|path| path.bin(1.0));
        assert_eq!(
            rectangles
                .each_ref()
                .map(|b| (b.tiles().len(), b.curves().len())),
            [(9, 12); 5]
        );
        for (tiles, backdrop) in rectangles.iter().zip([-1, -1, 0, 0, 0]) {
            check(tiles);
            assert!(tiles.tiles().iter().any(|tile| {
                tile.top_left.x <= 5.0
                    && tile.top_left.y <= 5.0
                    && tile.bottom_right.x > 5.0
                    && tile.bottom_right.y > 5.0
                    && tile.backdrop == backdrop
            }));
            assert!(
                tiles
                    .tiles()
                    .iter()
                    .any(|tile| tile.curve_count == 0 && tile.backdrop == -1)
            );
        }

        for (min, max) in [
            (point(-f32::MAX, 0.0), point(f32::MAX, 1.0)),
            (point(0.0, -f32::MAX), point(1.0, f32::MAX)),
        ] {
            let grid = Grid::covering(point(0.0, 0.0), max, 3, 3.4e38).unwrap();
            assert!(grid.x(grid.columns).is_finite() && grid.y(grid.rows).is_finite());
            assert!(Grid::covering(min, max, 3, 3.4e38).is_none());
        }
    }

    /// A path whose size overflows, at some scale or at any, is skipped.
    #[test]
    fn overflowing_paths_are_skipped() {
        let radius = f32::MAX / 4.0;
        let path = square(-radius, -radius, radius, radius);
        assert!(!path.bin(1.0).tiles().is_empty());
        assert!(path.bin(4.0).tiles().is_empty());
        let radius = f32::MAX * 0.75;
        let path = square(-radius, -radius, radius, radius);
        assert!(path.bin(1.0).tiles().is_empty());
    }

    /// A non-finite point fails the whole path. Dropping only its segments
    /// would leave its contour open.
    #[test]
    fn non_finite_point_fails_path() {
        // Built directly, since lyon asserts its points are finite in debug
        // builds.
        let mut outline = Outline::default();
        outline.move_to(point(0., 0.));
        outline.line_to(point(10., 0.));
        outline.line_to(point(10., 10.));
        outline.move_to(point(20., 0.));
        outline.line_to(point(f32::NAN, 5.));
        outline.line_to(point(30., 10.));
        assert!(outline.into_curves().is_err());
    }

    #[test]
    fn distant_contour_keeps_partial_pixels_across_grid_edges() {
        let far = -33_554_368.0;
        let mut builder = PathBuilder::fill();
        for (lo, hi) in [(far, far + 8.), (63.75, 72.)] {
            builder.add_polygon(
                &[
                    point(px(lo), px(lo)),
                    point(px(hi), px(lo)),
                    point(px(hi), px(hi)),
                    point(px(lo), px(hi)),
                ],
                true,
            );
        }

        let tiles = builder.build().unwrap().bin(1.);
        for (x, y) in [(63.5, 65.5), (65.5, 63.5)] {
            assert!(
                tiles.tiles().iter().any(|tile| {
                    tile.top_left.x <= x
                        && tile.top_left.y <= y
                        && tile.bottom_right.x > x
                        && tile.bottom_right.y > y
                }),
                "missing partial pixel at ({x}, {y})"
            );
        }
    }

    /// The shader's backdrop corrections need curves that meet to share
    /// bit-identical endpoints. A break shows up as streaks, not as a
    /// failure, so check it directly.
    #[test]
    fn endpoints_balance() {
        let mut curved_fill = PathBuilder::fill();
        curved_fill.move_to(point(px(450.3), px(280.7)));
        curved_fill.curve_to(point(px(530.3), px(230.7)), point(px(450.3), px(230.7)));
        curved_fill.arc_to(
            point(px(30.), px(30.)),
            px(0.),
            false,
            false,
            point(px(590.3), px(230.7)),
        );
        curved_fill.close();

        let mut stroke = PathBuilder::stroke(px(2.));
        stroke.move_to(point(px(80.3), px(500.7)));
        stroke.cubic_bezier_to(
            point(px(900.), px(250.)),
            point(px(300.), px(50.)),
            point(px(700.), px(800.)),
        );

        let mut dashed = PathBuilder::stroke(px(3.)).dash_array(&[px(9.), px(4.)]);
        dashed.move_to(point(px(50.3), px(10.7)));
        dashed.arc_to(
            point(px(40.), px(40.)),
            px(0.),
            false,
            true,
            point(px(90.3), px(50.7)),
        );

        for (name, builder) in [
            ("curved fill", curved_fill),
            ("stroke", stroke),
            ("dashed stroke", dashed),
        ] {
            let (curves, _) = builder.outline().unwrap();
            let mut balance = FxHashMap::<(u32, u32), i32>::default();
            for curve in &curves {
                for (endpoint, step) in curve.endpoints() {
                    *balance
                        .entry((endpoint.x.to_bits(), endpoint.y.to_bits()))
                        .or_default() += step;
                }
            }
            assert!(!balance.is_empty(), "{name} produced no curves");
            for ((x, y), sum) in balance {
                assert_eq!(
                    sum,
                    0,
                    "{name}: endpoints at ({}, {}) do not balance",
                    f32::from_bits(x),
                    f32::from_bits(y),
                );
            }
        }
    }

    fn square(left: f32, top: f32, right: f32, bottom: f32) -> Path {
        let mut builder = PathBuilder::fill();
        let corners = [(left, top), (right, top), (right, bottom), (left, bottom)];
        let points: Vec<Point<Pixels>> =
            corners.iter().map(|&(x, y)| point(px(x), px(y))).collect();
        builder.add_polygon(&points, true);
        builder.build().unwrap()
    }

    #[test]
    fn binner_scratch_buffers_shrink_after_sustained_low_usage() {
        BINNER.with_borrow_mut(|binner| *binner = Binner::default());

        let mut complex = PathBuilder::fill();
        let segments = 3_000;
        let radius = 400.0;
        let center = 500.0;
        let mut points = Vec::with_capacity(segments);
        for index in 0..segments {
            let angle = std::f32::consts::TAU * (index as f32) / (segments as f32);
            let wobble = if index % 2 == 0 { 1.0 } else { 0.4 };
            points.push(point(
                px(center + radius * wobble * angle.cos()),
                px(center + radius * wobble * angle.sin()),
            ));
        }
        complex.add_polygon(&points, true);
        let complex = complex.build().unwrap();
        let _ = bin(&complex.data.curves, false, 1.0);

        let (peak_input, peak_spans, peak_keys) = BINNER.with_borrow(|binner| {
            (
                binner.input.capacity(),
                binner.spans.capacity(),
                binner.keys.capacity(),
            )
        });
        assert!(
            peak_input * size_of::<PathCurve>() > 16 * 1024,
            "expected input bytes > 16 KiB, got {}",
            peak_input * size_of::<PathCurve>()
        );
        assert!(
            peak_spans * size_of::<Span>() > 16 * 1024,
            "expected spans bytes > 16 KiB, got {}",
            peak_spans * size_of::<Span>()
        );
        assert!(
            peak_keys * size_of::<u64>() > 16 * 1024,
            "expected keys bytes > 16 KiB, got {}",
            peak_keys * size_of::<u64>()
        );

        let tiny = square(0.0, 0.0, 8.0, 8.0);
        // First 63 simple bins must retain peak capacity.
        for _ in 0..63 {
            let _ = bin(&tiny.data.curves, false, 1.0);
        }
        assert_eq!(
            BINNER.with_borrow(|binner| binner.input.capacity()),
            peak_input
        );
        assert_eq!(
            BINNER.with_borrow(|binner| binner.spans.capacity()),
            peak_spans
        );
        assert_eq!(
            BINNER.with_borrow(|binner| binner.keys.capacity()),
            peak_keys
        );

        // The 64th simple bin crosses the hysteresis window and shrinks oversized scratch buffers.
        let _ = bin(&tiny.data.curves, false, 1.0);
        let (shrunk_input, shrunk_spans, shrunk_keys) = BINNER.with_borrow(|binner| {
            (
                binner.input.capacity(),
                binner.spans.capacity(),
                binner.keys.capacity(),
            )
        });
        assert!(
            shrunk_input < peak_input / 4,
            "expected input capacity < {}, got {shrunk_input}",
            peak_input / 4
        );
        assert!(
            shrunk_spans < peak_spans / 4,
            "expected spans capacity < {}, got {shrunk_spans}",
            peak_spans / 4
        );
        assert!(
            shrunk_keys < peak_keys / 4,
            "expected keys capacity < {}, got {shrunk_keys}",
            peak_keys / 4
        );
    }

    #[test]
    fn binner_runs_buffer_shrinks_across_odd_row_swaps() {
        BINNER.with_borrow_mut(|binner| {
            *binner = Binner::default();
            binner.runs.reserve(1024);
        });
        let (peak_runs, initial_above) =
            BINNER.with_borrow(|binner| (binner.runs.capacity(), binner.above.capacity()));
        assert!(
            peak_runs * size_of::<Run>() > 16 * 1024,
            "expected runs bytes > 16 KiB, got {}",
            peak_runs * size_of::<Run>()
        );
        assert_eq!(initial_above, 0);

        let tiny = square(0.0, 0.0, 8.0, 8.0);
        for _ in 0..63 {
            let _ = bin(&tiny.data.curves, false, 1.0);
        }
        let retained_runs =
            BINNER.with_borrow(|binner| binner.runs.capacity().max(binner.above.capacity()));
        assert_eq!(retained_runs, peak_runs);

        let _ = bin(&tiny.data.curves, false, 1.0);
        let shrunk_runs =
            BINNER.with_borrow(|binner| binner.runs.capacity().max(binner.above.capacity()));
        assert!(
            shrunk_runs < peak_runs / 4,
            "expected runs capacity < {}, got {shrunk_runs}",
            peak_runs / 4
        );
    }

    #[test]
    fn merged_path_tiles_release_excess_capacity() {
        let rect = square(100.0, 40.0, 900.0, 600.0);
        let tiles = rect.bin(1.25);
        assert_eq!(tiles.tiles.len(), 9);
        assert_eq!(tiles.tiles.capacity(), tiles.tiles.len());
        assert_eq!(tiles.curves.capacity(), tiles.curves.len());
    }

    #[test]
    fn retain_visible_releases_excess_capacity_when_clipped() {
        let points: Vec<Point<Pixels>> = (0..4000)
            .map(|i| point(px(i as f32 * 10.), px(if i % 2 == 0 { 0. } else { 100. })))
            .collect();
        let mut builder = PathBuilder::fill();
        builder.add_polygon(&points, true);
        let chart = builder.build().unwrap();

        let mut partial = chart.bin(1.0);
        partial.retain_visible(Bounds {
            origin: point(ScaledPixels(1000.), ScaledPixels(0.)),
            size: size(ScaledPixels(400.), ScaledPixels(100.)),
        });
        assert!(!partial.tiles.is_empty());
        assert!(!partial.curves.is_empty());
        assert_eq!(partial.tiles.capacity(), partial.tiles.len());
        assert_eq!(partial.curves.capacity(), partial.curves.len());

        let mut offscreen = chart.bin(1.0);
        offscreen.retain_visible(Bounds {
            origin: point(ScaledPixels(99_000.), ScaledPixels(99_000.)),
            size: size(ScaledPixels(100.), ScaledPixels(100.)),
        });
        assert!(offscreen.tiles.is_empty());
        assert!(offscreen.curves.is_empty());
        assert_eq!(offscreen.tiles.capacity(), 0);
        assert_eq!(offscreen.curves.capacity(), 0);

        let rect = square(100.0, 40.0, 900.0, 600.0);
        let mut interior = rect.bin(1.25);
        interior.retain_visible(Bounds {
            origin: point(ScaledPixels(350.), ScaledPixels(250.)),
            size: size(ScaledPixels(100.), ScaledPixels(100.)),
        });
        assert_eq!(interior.tiles.len(), 1);
        assert!(interior.curves.is_empty());
        assert_eq!(interior.tiles.capacity(), 1);
        assert_eq!(interior.curves.capacity(), 0);
    }
}
