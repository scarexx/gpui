// todo("windows"): remove
#![cfg_attr(windows, allow(dead_code))]

mod bounds_tree;
#[cfg(any(test, feature = "headless-renderer"))]
mod changing_scene;
mod composite;
mod damage;
mod group_targets;
mod instance_buffer;
mod painted_frame;

#[cfg(any(test, feature = "headless-renderer"))]
pub use changing_scene::ChangingScene;
use composite::CompositeState;
pub use composite::{CompositeCounters, CompositeGroup, CompositePath};
#[cfg(any(test, feature = "test-support"))]
pub use composite::{CompositeImage, max_channel_delta};
pub use damage::{
    Damage, DamageRect, DamageRegion, FrameDamage, FrameTarget, MAX_DAMAGE_REGIONS, PrimitiveKey,
    clamp_scissor_bounds, cover_effects, damage_intersects_clipped, for_each_visible_run,
};
pub use group_targets::{GroupTarget, GroupTargetFrame, GroupTargetPool, group_target_extent};
pub use instance_buffer::{
    CompactedInstances, INITIAL_INSTANCE_BUFFER_SIZE, InstanceBufferRetention, InstanceScratch,
    InstanceSlices, MAX_IDLE_SCRATCH_BYTES, MAX_INSTANCE_BUFFER_SIZE, PartialQuads, PathScratch,
    ScratchRetention, for_each_visible_path_tile_run,
};
pub use painted_frame::PaintedFrame;

use bounds_tree::{BoundsTree, TargetReadIndex};
use gpui_util::{canonical_float_bits, collections::FxHashSet};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{
    AtlasTextureId, AtlasTile, BackdropEffect, Background, Bounds, Corners, Edges, Hsla, Path,
    PathCurve, PathTile, Pixels, PlacedEffect, Point, ScaledPixels, TimedTransformation,
    TransformationMatrix,
    buffer_retention::{
        BufferRetention, min_capacity_for, shrink_set, shrink_vec, shrink_vec_deque,
    },
    path::PathTiles,
    point, size,
};
use smallvec::SmallVec;
use std::{
    borrow::Cow,
    collections::VecDeque,
    fmt::Debug,
    hash::{Hash, Hasher},
    marker::PhantomData,
    ops::Range,
    rc::Rc,
    sync::Arc,
    time::Duration,
};

#[expect(missing_docs)]
pub type DrawOrder = u32;

/// Indicates which region of the window is visible. Content falling outside of this mask will not be
/// rendered. Currently, only rectangular content masks are supported, but we give the mask its own type
/// to leave room to support more complex shapes in the future.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[repr(C)]
pub struct ContentMask<P: Clone + Debug + Default + PartialEq> {
    /// The bounds
    pub bounds: Bounds<P>,
}

impl ContentMask<Pixels> {
    /// Scale the content mask's pixel units by the given scaling factor.
    pub fn scale(&self, factor: f32) -> ContentMask<ScaledPixels> {
        ContentMask {
            bounds: self.bounds.scale(factor),
        }
    }

    /// Intersect the content mask with the given content mask.
    pub fn intersect(&self, other: &Self) -> Self {
        let bounds = self.bounds.intersect(&other.bounds);
        ContentMask { bounds }
    }
}

/// A boolean stored as a `u32` so that GPU-facing structs contain no
/// compiler-inserted padding bytes, which would be undefined behavior to
/// reinterpret as `&[u8]` when writing instance buffers. Guaranteed to be
/// `0` or `1` by construction; shaders read it as a `u32`/`uint`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct PaddedBool32(u32);

impl From<bool> for PaddedBool32 {
    fn from(value: bool) -> Self {
        PaddedBool32(value as u32)
    }
}

impl PaddedBool32 {
    /// The wrapped boolean.
    pub fn as_bool(self) -> bool {
        self.0 != 0
    }
}

struct Layer {
    /// Spans the whole subtree. Direct children delimit the runs painted by this layer.
    primitives: Range<usize>,
    subtree_end: usize,
    bounds: Bounds<ScaledPixels>,
    max_kind: PrimitiveKind,
    max_shared_kind: PrimitiveKind,
    /// Whether a native view or a backdrop effect was painted in the layer,
    /// which then can't be drawn as one: what was painted after it has to stay
    /// above it.
    has_barrier: bool,
}

/// An open root layer writing directly into the scene's typed primitive lanes
/// instead of staging through `layer_primitives`.
///
/// Spills to the staged `layers` / `layer_primitives` representation if a
/// nested layer starts, a barrier primitive arrives, or composite recording
/// turns on before the layer closes.
#[derive(Clone, Copy)]
struct DirectLayer {
    min_x: f32,
    min_y: f32,
    max_x: f32,
    max_y: f32,
    shadows_start: u32,
    quads_start: u32,
    paths_start: u32,
    underlines_start: u32,
    monochrome_sprites_start: u32,
    subpixel_sprites_start: u32,
    polychrome_sprites_start: u32,
    customs_start: u32,
    surfaces_start: u32,
    /// Bitmask of `1u16 << (kind as u32)` for lanes written while open.
    lanes: u16,
    max_kind: PrimitiveKind,
    max_shared_kind: PrimitiveKind,
}

impl DirectLayer {
    #[inline]
    fn start(scene: &Scene) -> Self {
        Self {
            min_x: f32::INFINITY,
            min_y: f32::INFINITY,
            max_x: f32::NEG_INFINITY,
            max_y: f32::NEG_INFINITY,
            shadows_start: scene.shadows.len() as u32,
            quads_start: scene.quads.len() as u32,
            paths_start: scene.paths.len() as u32,
            underlines_start: scene.underlines.len() as u32,
            monochrome_sprites_start: scene.monochrome_sprites.len() as u32,
            subpixel_sprites_start: scene.subpixel_sprites.len() as u32,
            polychrome_sprites_start: scene.polychrome_sprites.len() as u32,
            customs_start: scene.customs.len() as u32,
            surfaces_start: scene.surfaces.len() as u32,
            lanes: 0,
            max_kind: PrimitiveKind::Shadow,
            max_shared_kind: PrimitiveKind::NativeView,
        }
    }

    #[inline(always)]
    fn record_edges(&mut self, kind: PrimitiveKind, left: f32, top: f32, right: f32, bottom: f32) {
        self.min_x = self.min_x.min(left);
        self.min_y = self.min_y.min(top);
        self.max_x = self.max_x.max(right);
        self.max_y = self.max_y.max(bottom);
        self.max_kind = self.max_kind.max(kind);
        self.max_shared_kind = self.max_shared_kind.min(kind.max_shared_kind());
        self.lanes |= 1u16 << (kind as u32);
    }

    #[inline(always)]
    fn bounds(&self) -> Bounds<ScaledPixels> {
        if self.lanes == 0 {
            Bounds::default()
        } else {
            bounds_from_edges(self.min_x, self.min_y, self.max_x, self.max_y)
        }
    }
}

#[derive(Default)]
struct FramePeaks {
    layer_primitives: usize,
    layer_stack: usize,
    layers: usize,
    shadows: usize,
    quads: usize,
    paths: usize,
    underlines: usize,
    monochrome_sprites: usize,
    subpixel_sprites: usize,
    polychrome_sprites: usize,
    customs: usize,
    surfaces: usize,
    native_views: usize,
    animations: usize,
}

#[derive(Default)]
struct SceneRetention {
    layer_primitives: BufferRetention,
    layer_stack: BufferRetention,
    layers: BufferRetention,
    native_view_overflow: BufferRetention,
    shadows: BufferRetention,
    quads: BufferRetention,
    paths: BufferRetention,
    underlines: BufferRetention,
    monochrome_sprites: BufferRetention,
    subpixel_sprites: BufferRetention,
    polychrome_sprites: BufferRetention,
    customs: BufferRetention,
    surfaces: BufferRetention,
    native_views: BufferRetention,
    animations: BufferRetention,
}

#[derive(Default)]
#[expect(missing_docs)]
pub struct Scene {
    /// Transient buffer holding primitives only while nested layers are open.
    layer_primitives: Vec<Primitive>,
    primitive_bounds: BoundsTree,
    layer_stack: Vec<usize>,
    layers: VecDeque<Layer>,
    painted_native_views: PaintedNativeViews,
    pub shadows: Vec<Shadow>,
    pub quads: Vec<Quad>,
    pub paths: Vec<PaintedPath>,
    pub underlines: Vec<Underline>,
    pub monochrome_sprites: Vec<MonochromeSprite>,
    pub subpixel_sprites: Vec<SubpixelSprite>,
    pub polychrome_sprites: Vec<PolychromeSprite>,
    pub customs: Vec<PaintCustom>,
    pub surfaces: Vec<PaintSurface>,
    pub native_views: Vec<PaintNativeView>,
    animations: Vec<SpriteAnimation>,
    culled_primitives: usize,
    culled_layers: usize,
    /// Reusable scratch buffers for index-keyed sorting in [`Self::finish`].
    sort_scratch: SortScratch,
    composite: CompositeState,
    has_activity: bool,
    frame_peaks: FramePeaks,
    retention: SceneRetention,
    direct_layer: Option<DirectLayer>,
}

#[derive(Default)]
struct SortScratch {
    keys: Vec<(u64, u32)>,
    counts: Vec<u32>,
    perm: Vec<u32>,
    frame_peak_keys: usize,
    frame_peak_counts: usize,
    frame_peak_perm: usize,
    keys_retention: BufferRetention,
    counts_retention: BufferRetention,
    perm_retention: BufferRetention,
}

impl SortScratch {
    fn clear_and_shrink(&mut self) {
        let keys_used = self.frame_peak_keys.max(self.keys.len());
        let counts_used = self.frame_peak_counts.max(self.counts.len());
        let perm_used = self.frame_peak_perm;
        self.frame_peak_keys = 0;
        self.frame_peak_counts = 0;
        self.frame_peak_perm = 0;

        self.keys.clear();
        shrink_vec(&mut self.keys, &mut self.keys_retention, keys_used);
        self.counts.clear();
        shrink_vec(&mut self.counts, &mut self.counts_retention, counts_used);
        if let Some(target) = self.perm_retention.shrink_target(
            perm_used,
            self.perm.capacity(),
            min_capacity_for::<u32>(),
        ) {
            self.perm.clear();
            self.perm.shrink_to(target);
        }
    }

    #[cfg(test)]
    fn allocated_bytes(&self) -> usize {
        self.keys.capacity() * size_of::<(u64, u32)>()
            + self.counts.capacity() * size_of::<u32>()
            + self.perm.capacity() * size_of::<u32>()
    }
}

#[expect(missing_docs)]
impl Scene {
    pub(crate) fn reusable_path_tiles(&self) -> Vec<Arc<PathTiles>> {
        self.paths
            .iter()
            .filter(|path| Arc::weak_count(&path.tiles) != 0)
            .map(|path| path.tiles.clone())
            .collect()
    }

    pub fn clear(&mut self) {
        let has_activity = self.has_activity
            || !self.shadows.is_empty()
            || !self.quads.is_empty()
            || !self.paths.is_empty()
            || !self.underlines.is_empty()
            || !self.monochrome_sprites.is_empty()
            || !self.subpixel_sprites.is_empty()
            || !self.polychrome_sprites.is_empty()
            || !self.customs.is_empty()
            || !self.surfaces.is_empty()
            || !self.native_views.is_empty()
            || !self.animations.is_empty()
            || !self.layer_primitives.is_empty()
            || !self.layers.is_empty()
            || !self.layer_stack.is_empty()
            || self.direct_layer.is_some();

        self.has_activity = false;
        self.direct_layer = None;
        self.culled_primitives = 0;
        self.culled_layers = 0;
        self.composite.reset_frame();

        if !has_activity {
            return;
        }

        let peaks = std::mem::take(&mut self.frame_peaks);

        let layer_primitives_used = peaks.layer_primitives.max(self.layer_primitives.len());
        let layer_stack_used = peaks.layer_stack.max(self.layer_stack.len());
        let layers_used = peaks.layers.max(self.layers.len());
        let shadows_used = peaks.shadows.max(self.shadows.len());
        let quads_used = peaks.quads.max(self.quads.len());
        let paths_used = peaks.paths.max(self.paths.len());
        let underlines_used = peaks.underlines.max(self.underlines.len());
        let mono_used = peaks.monochrome_sprites.max(self.monochrome_sprites.len());
        let subpixel_used = peaks.subpixel_sprites.max(self.subpixel_sprites.len());
        let poly_used = peaks.polychrome_sprites.max(self.polychrome_sprites.len());
        let customs_used = peaks.customs.max(self.customs.len());
        let surfaces_used = peaks.surfaces.max(self.surfaces.len());
        let native_views_used = peaks.native_views.max(self.native_views.len());
        let animations_used = peaks.animations.max(self.animations.len());

        self.layer_primitives.clear();
        shrink_vec(
            &mut self.layer_primitives,
            &mut self.retention.layer_primitives,
            layer_primitives_used,
        );

        self.painted_native_views
            .clear(&mut self.retention.native_view_overflow);

        self.primitive_bounds.clear();

        self.layer_stack.clear();
        shrink_vec(
            &mut self.layer_stack,
            &mut self.retention.layer_stack,
            layer_stack_used,
        );

        self.layers.clear();
        shrink_vec_deque(&mut self.layers, &mut self.retention.layers, layers_used);

        self.paths.clear();
        shrink_vec(&mut self.paths, &mut self.retention.paths, paths_used);

        self.shadows.clear();
        shrink_vec(&mut self.shadows, &mut self.retention.shadows, shadows_used);

        self.quads.clear();
        shrink_vec(&mut self.quads, &mut self.retention.quads, quads_used);

        self.underlines.clear();
        shrink_vec(
            &mut self.underlines,
            &mut self.retention.underlines,
            underlines_used,
        );

        self.monochrome_sprites.clear();
        shrink_vec(
            &mut self.monochrome_sprites,
            &mut self.retention.monochrome_sprites,
            mono_used,
        );

        self.subpixel_sprites.clear();
        shrink_vec(
            &mut self.subpixel_sprites,
            &mut self.retention.subpixel_sprites,
            subpixel_used,
        );

        self.polychrome_sprites.clear();
        shrink_vec(
            &mut self.polychrome_sprites,
            &mut self.retention.polychrome_sprites,
            poly_used,
        );

        self.customs.clear();
        shrink_vec(&mut self.customs, &mut self.retention.customs, customs_used);

        self.surfaces.clear();
        shrink_vec(
            &mut self.surfaces,
            &mut self.retention.surfaces,
            surfaces_used,
        );

        self.native_views.clear();
        shrink_vec(
            &mut self.native_views,
            &mut self.retention.native_views,
            native_views_used,
        );

        self.animations.clear();
        shrink_vec(
            &mut self.animations,
            &mut self.retention.animations,
            animations_used,
        );

        self.sort_scratch.clear_and_shrink();
    }

    #[cfg(test)]
    fn allocated_bytes(&self) -> usize {
        self.layer_primitives.capacity() * size_of::<Primitive>()
            + self.primitive_bounds.allocated_bytes()
            + self.layer_stack.capacity() * size_of::<usize>()
            + self.layers.capacity() * size_of::<Layer>()
            + self.painted_native_views.overflow.capacity() * size_of::<NativeViewId>()
            + self.shadows.capacity() * size_of::<Shadow>()
            + self.quads.capacity() * size_of::<Quad>()
            + self.paths.capacity() * size_of::<PaintedPath>()
            + self.underlines.capacity() * size_of::<Underline>()
            + self.monochrome_sprites.capacity() * size_of::<MonochromeSprite>()
            + self.subpixel_sprites.capacity() * size_of::<SubpixelSprite>()
            + self.polychrome_sprites.capacity() * size_of::<PolychromeSprite>()
            + self.customs.capacity() * size_of::<PaintCustom>()
            + self.surfaces.capacity() * size_of::<PaintSurface>()
            + self.native_views.capacity() * size_of::<PaintNativeView>()
            + self.animations.capacity() * size_of::<SpriteAnimation>()
            + self.sort_scratch.allocated_bytes()
    }

    pub fn culled_primitives(&self) -> usize {
        self.culled_primitives
    }

    pub fn culled_layers(&self) -> usize {
        self.culled_layers
    }

    /// How long the window may wait between presents of this scene while only
    /// its animations need a frame: `None` when nothing in it animates, and
    /// zero when an animation wants every frame.
    pub(crate) fn animation_frame_interval(&self) -> Option<Duration> {
        self.animations
            .iter()
            .map(|animation| {
                animation
                    .transformation
                    .min_frame_interval()
                    .unwrap_or_default()
            })
            .min()
    }

    /// Moves every animated sprite to its pose at `elapsed` time on the app's
    /// synced animation clock, without the scene being rebuilt.
    pub(crate) fn advance_animations(&mut self, elapsed: Duration) {
        for animation in &self.animations {
            let Some(sprite) = self.monochrome_sprites.get_mut(animation.sprite_index) else {
                continue;
            };
            let pose = animation.transformation.at(elapsed);
            sprite.transformation = pose.into_matrix(animation.center, animation.scale_factor);
            sprite.color = animation.base_color.opacity(pose.alpha_factor());
        }
    }

    pub fn len(&self) -> usize {
        self.shadows.len()
            + self.quads.len()
            + self.paths.len()
            + self.underlines.len()
            + self.monochrome_sprites.len()
            + self.subpixel_sprites.len()
            + self.polychrome_sprites.len()
            + self.customs.len()
            + self.surfaces.len()
            + self.native_views.len()
    }

    /// Formats a compact count of scene primitives for renderer error messages.
    pub fn summary(&self) -> String {
        format!(
            "{} paths, {} shadows, {} quads, {} underlines, {} mono, {} subpixel, {} poly, {} surfaces",
            self.paths.len(),
            self.shadows.len(),
            self.quads.len(),
            self.underlines.len(),
            self.monochrome_sprites.len(),
            self.subpixel_sprites.len(),
            self.polychrome_sprites.len(),
            self.surfaces.len(),
        )
    }

    #[inline]
    pub fn push_layer(&mut self) {
        self.has_activity = true;
        if self.direct_layer.is_none() && self.layer_stack.is_empty() && !self.composite.recording {
            self.direct_layer = Some(DirectLayer::start(self));
            return;
        }
        self.push_staged_layer();
    }

    fn push_staged_layer(&mut self) {
        if self.direct_layer.is_some() {
            self.spill_direct_layer_to_staged();
        }
        self.layer_stack.push(self.layers.len());
        let start = self.layer_primitives.len();
        self.layers.push_back(Layer {
            primitives: start..start,
            subtree_end: self.layers.len() + 1,
            bounds: Bounds::default(),
            max_kind: PrimitiveKind::Shadow,
            max_shared_kind: PrimitiveKind::NativeView,
            has_barrier: false,
        });
        if self.composite.recording {
            self.composite.push_group();
        }
    }

    #[cold]
    pub(super) fn spill_direct_layer_to_staged(&mut self) {
        let Some(layer) = self.direct_layer.take() else {
            return;
        };
        debug_assert!(self.layer_stack.is_empty());
        debug_assert!(self.layers.is_empty());
        debug_assert!(self.layer_primitives.is_empty());

        let lanes = layer.lanes;
        if lanes != 0 {
            macro_rules! drain_lane {
                ($kind:expr, $vec:ident, $start:expr, $variant:ident) => {
                    if lanes & (1u16 << ($kind as u32)) != 0 {
                        self.layer_primitives
                            .extend(self.$vec.drain($start as usize..).map(Primitive::$variant));
                    }
                };
            }
            drain_lane!(PrimitiveKind::Shadow, shadows, layer.shadows_start, Shadow);
            drain_lane!(PrimitiveKind::Quad, quads, layer.quads_start, Quad);
            drain_lane!(PrimitiveKind::Path, paths, layer.paths_start, Path);
            drain_lane!(
                PrimitiveKind::Underline,
                underlines,
                layer.underlines_start,
                Underline
            );
            drain_lane!(
                PrimitiveKind::MonochromeSprite,
                monochrome_sprites,
                layer.monochrome_sprites_start,
                MonochromeSprite
            );
            drain_lane!(
                PrimitiveKind::SubpixelSprite,
                subpixel_sprites,
                layer.subpixel_sprites_start,
                SubpixelSprite
            );
            drain_lane!(
                PrimitiveKind::PolychromeSprite,
                polychrome_sprites,
                layer.polychrome_sprites_start,
                PolychromeSprite
            );
            drain_lane!(PrimitiveKind::Custom, customs, layer.customs_start, Custom);
            drain_lane!(
                PrimitiveKind::Surface,
                surfaces,
                layer.surfaces_start,
                Surface
            );
        }

        let end = self.layer_primitives.len();
        self.layer_stack.push(0);
        self.layers.push_back(Layer {
            primitives: 0..end,
            subtree_end: 1,
            bounds: layer.bounds(),
            max_kind: layer.max_kind,
            max_shared_kind: layer.max_shared_kind,
            has_barrier: false,
        });
    }

    /// Opens a nested clip or opacity group without starting a new scene layer.
    pub fn push_composite_group(&mut self) {
        if self.composite.recording {
            self.composite.push_group();
        }
    }

    #[inline]
    pub fn pop_layer(&mut self) {
        if let Some(layer) = self.direct_layer.take() {
            self.finish_direct_layer(layer);
            return;
        }
        self.pop_staged_layer();
    }

    fn finish_direct_layer(&mut self, layer: DirectLayer) {
        let lanes = layer.lanes;
        if lanes == 0 {
            self.culled_layers = self.culled_layers.saturating_add(1);
            return;
        }
        let order = self.primitive_bounds.insert(
            bounds_from_edges(layer.min_x, layer.min_y, layer.max_x, layer.max_y),
            layer.max_kind,
            layer.max_shared_kind,
        );
        if lanes == (1u16 << (PrimitiveKind::MonochromeSprite as u32)) {
            for sprite in &mut self.monochrome_sprites[layer.monochrome_sprites_start as usize..] {
                sprite.order = order;
            }
            return;
        }
        if lanes == (1u16 << (PrimitiveKind::Quad as u32)) {
            for quad in &mut self.quads[layer.quads_start as usize..] {
                quad.order = order;
            }
            return;
        }
        macro_rules! stamp_lane {
            ($kind:expr, $vec:ident, $start:expr) => {
                if lanes & (1u16 << ($kind as u32)) != 0 {
                    for primitive in &mut self.$vec[$start as usize..] {
                        primitive.order = order;
                    }
                }
            };
        }
        stamp_lane!(PrimitiveKind::Shadow, shadows, layer.shadows_start);
        stamp_lane!(PrimitiveKind::Quad, quads, layer.quads_start);
        stamp_lane!(PrimitiveKind::Path, paths, layer.paths_start);
        stamp_lane!(PrimitiveKind::Underline, underlines, layer.underlines_start);
        stamp_lane!(
            PrimitiveKind::MonochromeSprite,
            monochrome_sprites,
            layer.monochrome_sprites_start
        );
        stamp_lane!(
            PrimitiveKind::SubpixelSprite,
            subpixel_sprites,
            layer.subpixel_sprites_start
        );
        stamp_lane!(
            PrimitiveKind::PolychromeSprite,
            polychrome_sprites,
            layer.polychrome_sprites_start
        );
        stamp_lane!(PrimitiveKind::Custom, customs, layer.customs_start);
        stamp_lane!(PrimitiveKind::Surface, surfaces, layer.surfaces_start);
    }

    fn pop_staged_layer(&mut self) {
        self.frame_peaks.layer_stack = self.frame_peaks.layer_stack.max(self.layer_stack.len());
        self.layer_stack.pop();
        if self.composite.recording {
            self.composite.pop_group();
        }
        if self.layer_stack.is_empty() {
            self.frame_peaks.layers = self.frame_peaks.layers.max(self.layers.len());
            self.frame_peaks.layer_primitives = self
                .frame_peaks
                .layer_primitives
                .max(self.layer_primitives.len());
            let layer_primitives = std::mem::take(&mut self.layer_primitives);
            let mut layers = std::mem::take(&mut self.layers);
            let ordered = layers.make_contiguous();
            for index in 0..ordered.len() {
                self.insert_layer(index, ordered, &layer_primitives);
            }
            layers.clear();
            self.layers = layers;
            self.composite.staged_quad_groups.clear();
            self.layer_primitives = layer_primitives;
            self.layer_primitives.clear();
        } else if let Some(&parent) = self.layer_stack.last() {
            let subtree_end = self.layers.len();
            let parent = &mut self.layers[parent];
            parent.primitives.end = self.layer_primitives.len();
            parent.subtree_end = subtree_end;
        }
    }

    /// Closes the nested clip or opacity group opened by [`Self::push_composite_group`].
    pub fn pop_composite_group(&mut self) {
        if self.composite.recording {
            self.composite.pop_group();
        }
    }

    fn insert_layer(&mut self, index: usize, layers: &[Layer], layer_primitives: &[Primitive]) {
        let layer = &layers[index];
        let mut next_child = index + 1;
        let mut remaining = layer.primitives.clone();
        let mut runs = std::iter::from_fn(|| {
            if remaining.is_empty() {
                return None;
            }
            if next_child == layer.subtree_end {
                return Some(std::mem::take(&mut remaining));
            }
            let child = &layers[next_child];
            next_child = child.subtree_end;
            let start = remaining.start;
            remaining.start = child.primitives.end;
            Some(start..child.primitives.start)
        })
        .filter(|range| !range.is_empty())
        .peekable();

        if runs.peek().is_none() {
            self.culled_layers = self.culled_layers.saturating_add(1);
            return;
        }
        if layer.has_barrier {
            self.insert_layer_around_barriers(layer_primitives, runs.flatten());
            return;
        }
        let order =
            self.primitive_bounds
                .insert(layer.bounds, layer.max_kind, layer.max_shared_kind);
        for range in runs {
            for (i, primitive) in range.clone().zip(&layer_primitives[range]) {
                self.push_staged_primitive(i, primitive, order);
            }
        }
    }

    /// Inserts a layer that a native view or a backdrop effect was painted in.
    ///
    /// A layer's primitives share one place in the drawing order, where they
    /// are drawn by kind and not in the order they were painted. A native
    /// view erases what is drawn before it, and a backdrop effect reads it, so
    /// the layer is inserted in parts: what was painted before each of them,
    /// the view or effect, and what was painted after.
    fn insert_layer_around_barriers(
        &mut self,
        primitives: &[Primitive],
        indices: impl Iterator<Item = usize>,
    ) {
        let mut part = Vec::new();
        for i in indices {
            if primitives[i].is_barrier() {
                self.insert_layer_part(primitives, &part);
                part.clear();
                self.insert_layer_part(primitives, &[i]);
            } else {
                part.push(i);
            }
        }
        self.insert_layer_part(primitives, &part);
    }

    fn insert_layer_part(&mut self, primitives: &[Primitive], indices: &[usize]) {
        if indices.is_empty() {
            return;
        }
        let mut bounds = Bounds::default();
        let mut max_kind = PrimitiveKind::Shadow;
        let mut max_shared_kind = PrimitiveKind::NativeView;
        for &i in indices {
            let primitive = &primitives[i];
            let kind = primitive.kind();
            let clipped_bounds = if let Primitive::MonochromeSprite(sprite) = primitive
                && let Some(animation) = self.animations.get(sprite.animation.0 as usize)
            {
                animation
                    .swept_bounds(sprite.bounds)
                    .intersect(&sprite.content_mask.bounds)
            } else {
                primitive.clipped_bounds()
            };
            bounds = bounds.join(&clipped_bounds);
            max_kind = max_kind.max(kind);
            max_shared_kind = max_shared_kind.min(kind.max_shared_kind());
        }
        let order = self
            .primitive_bounds
            .insert(bounds, max_kind, max_shared_kind);
        for &i in indices {
            self.push_staged_primitive(i, &primitives[i], order);
        }
    }

    fn push_staged_primitive(&mut self, i: usize, primitive: &Primitive, order: DrawOrder) {
        if let Some(&Some(group)) = self.composite.staged_quad_groups.get(i) {
            self.composite.quad_groups.resize(self.quads.len(), None);
            self.composite.quad_groups.push(Some(group));
        }
        self.push_primitive(primitive, order);
    }

    #[inline]
    pub fn insert_primitive(&mut self, primitive: impl Into<Primitive>) {
        self.try_insert_primitive_owned(primitive.into(), None);
    }

    pub(crate) fn record_culled_primitive(&mut self) {
        self.has_activity = true;
        self.culled_primitives = self.culled_primitives.saturating_add(1);
    }

    /// Returns whether the primitive was kept, rather than clipped away.
    ///
    /// `animated_bounds` is the area an animated primitive moves through, which
    /// decides its visibility and draw order in place of its current bounds.
    #[inline]
    fn try_insert_primitive_owned(
        &mut self,
        primitive: Primitive,
        animated_bounds: Option<Bounds<ScaledPixels>>,
    ) -> bool {
        self.has_activity = true;
        if self.composite.recording {
            return self.try_insert_recorded_primitive(Cow::Owned(primitive), animated_bounds);
        }

        let (left, top, right, bottom) = match animated_bounds {
            Some(bounds) => clip_edges(&bounds, &primitive.content_mask().bounds),
            None => primitive.clipped_edges(),
        };
        if !(right > left && bottom > top) {
            self.record_culled_primitive();
            return false;
        }

        if let Primitive::NativeView(view) = &primitive
            && !self.painted_native_views.insert(view.id)
        {
            return false;
        }
        let kind = primitive.kind();
        if let Some(layer) = &mut self.direct_layer {
            if primitive.is_barrier() {
                self.spill_and_stage_primitive(
                    primitive,
                    bounds_from_edges(left, top, right, bottom),
                    kind,
                );
            } else {
                layer.record_edges(kind, left, top, right, bottom);
                self.push_primitive_owned(primitive, 0);
            }
        } else if !self.layer_stack.is_empty() {
            self.stage_primitive(primitive, bounds_from_edges(left, top, right, bottom), kind);
        } else {
            let order = self.primitive_bounds.insert(
                bounds_from_edges(left, top, right, bottom),
                kind,
                kind.max_shared_kind(),
            );
            self.push_primitive_owned(primitive, order);
        }
        true
    }

    fn try_insert_borrowed_primitive(&mut self, primitive: &Primitive) -> bool {
        self.has_activity = true;
        if self.composite.recording {
            return self.try_insert_recorded_primitive(Cow::Borrowed(primitive), None);
        }

        let (left, top, right, bottom) = primitive.clipped_edges();
        if !(right > left && bottom > top) {
            self.record_culled_primitive();
            return false;
        }

        if let Primitive::NativeView(view) = primitive
            && !self.painted_native_views.insert(view.id)
        {
            return false;
        }
        let kind = primitive.kind();
        if let Some(layer) = &mut self.direct_layer {
            if primitive.is_barrier() {
                self.spill_and_stage_primitive(
                    primitive.clone(),
                    bounds_from_edges(left, top, right, bottom),
                    kind,
                );
            } else {
                layer.record_edges(kind, left, top, right, bottom);
                self.push_primitive(primitive, 0);
            }
        } else if !self.layer_stack.is_empty() {
            self.stage_primitive(
                primitive.clone(),
                bounds_from_edges(left, top, right, bottom),
                kind,
            );
        } else {
            let order = self.primitive_bounds.insert(
                bounds_from_edges(left, top, right, bottom),
                kind,
                kind.max_shared_kind(),
            );
            self.push_primitive(primitive, order);
        }
        true
    }

    #[cold]
    fn spill_and_stage_primitive(
        &mut self,
        primitive: Primitive,
        clipped_bounds: Bounds<ScaledPixels>,
        kind: PrimitiveKind,
    ) {
        self.spill_direct_layer_to_staged();
        self.stage_primitive(primitive, clipped_bounds, kind);
    }

    fn stage_primitive(
        &mut self,
        primitive: Primitive,
        clipped_bounds: Bounds<ScaledPixels>,
        kind: PrimitiveKind,
    ) {
        let &layer = self
            .layer_stack
            .last()
            .expect("stage_primitive requires an open staged layer");
        let layer = &mut self.layers[layer];
        layer.bounds = if layer.bounds.is_empty() {
            clipped_bounds
        } else {
            union_bounds(&layer.bounds, &clipped_bounds)
        };
        layer.max_kind = layer.max_kind.max(kind);
        layer.max_shared_kind = layer.max_shared_kind.min(kind.max_shared_kind());
        layer.has_barrier |= primitive.is_barrier();
        self.layer_primitives.push(primitive);
        layer.primitives.end = self.layer_primitives.len();
    }

    fn try_insert_recorded_primitive(
        &mut self,
        primitive: Cow<'_, Primitive>,
        animated_bounds: Option<Bounds<ScaledPixels>>,
    ) -> bool {
        let bounds = animated_bounds.unwrap_or_else(|| {
            primitive
                .transformation()
                .transform_bounds(*primitive.bounds())
        });
        if !self.recorded_primitive_is_visible(primitive.as_ref(), bounds) {
            self.record_culled_primitive();
            return false;
        }
        let mut primitive = primitive.into_owned();
        if !self.apply_nested_clip(&mut primitive) {
            self.record_culled_primitive();
            return false;
        }
        let clipped_bounds = bounds.intersect(&primitive.content_mask().bounds);
        if let Primitive::NativeView(view) = &primitive
            && !self.painted_native_views.insert(view.id)
        {
            return false;
        }
        // An effect can read outside its clip. Keep those reads in the draw order,
        // but only its output contributes to the group's scratch target.
        let output_bounds = if let Primitive::Custom(custom) = &primitive
            && let Some(effect) = custom.effect()
        {
            clipped_bounds.intersect(&effect.clip.bounds)
        } else {
            clipped_bounds
        };
        self.record_composite_content(output_bounds);

        let kind = primitive.kind();
        if kind == PrimitiveKind::Quad
            && let Some(group) = self.composite.open_groups.last()
        {
            let (groups, index) = if self.layer_stack.is_empty() {
                (&mut self.composite.quad_groups, self.quads.len())
            } else {
                (
                    &mut self.composite.staged_quad_groups,
                    self.layer_primitives.len(),
                )
            };
            groups.resize(index, None);
            groups.push(Some(group.index));
        }
        if let Some(&layer) = self.layer_stack.last() {
            let layer = &mut self.layers[layer];
            layer.bounds = layer.bounds.join(&clipped_bounds);
            layer.max_kind = layer.max_kind.max(kind);
            layer.max_shared_kind = layer.max_shared_kind.min(kind.max_shared_kind());
            layer.has_barrier |= primitive.is_barrier();
            self.layer_primitives.push(primitive);
            layer.primitives.end = self.layer_primitives.len();
        } else {
            let order = self
                .primitive_bounds
                .insert(clipped_bounds, kind, kind.max_shared_kind());
            self.push_primitive(&primitive, order);
        }
        true
    }

    #[inline]
    fn push_primitive_owned(&mut self, primitive: Primitive, order: DrawOrder) {
        match primitive {
            Primitive::Shadow(mut shadow) => {
                shadow.order = order;
                self.shadows.push(shadow);
            }
            Primitive::Quad(mut quad) => {
                quad.order = order;
                self.quads.push(quad);
            }
            Primitive::Path(mut path) => {
                path.order = order;
                self.paths.push(path);
            }
            Primitive::Underline(mut underline) => {
                underline.order = order;
                self.underlines.push(underline);
            }
            Primitive::MonochromeSprite(mut sprite) => {
                sprite.order = order;
                self.monochrome_sprites.push(sprite);
            }
            Primitive::SubpixelSprite(mut sprite) => {
                sprite.order = order;
                self.subpixel_sprites.push(sprite);
            }
            Primitive::PolychromeSprite(mut sprite) => {
                sprite.order = order;
                self.polychrome_sprites.push(sprite);
            }
            Primitive::Custom(mut custom) => {
                custom.order = order;
                self.customs.push(custom);
            }
            Primitive::Surface(mut surface) => {
                surface.order = order;
                self.surfaces.push(surface);
            }
            Primitive::NativeView(mut native_view) => {
                native_view.order = order;
                self.native_views.push(native_view);
            }
        }
    }

    #[inline]
    fn push_primitive(&mut self, primitive: &Primitive, order: DrawOrder) {
        match primitive {
            Primitive::Shadow(shadow) => self.shadows.push(Shadow { order, ..*shadow }),
            Primitive::Quad(quad) => self.quads.push(Quad { order, ..*quad }),
            Primitive::Path(path) => {
                let mut path = path.clone();
                path.order = order;
                self.paths.push(path);
            }
            Primitive::Underline(underline) => self.underlines.push(Underline {
                order,
                ..*underline
            }),
            Primitive::MonochromeSprite(sprite) => self
                .monochrome_sprites
                .push(MonochromeSprite { order, ..*sprite }),
            Primitive::SubpixelSprite(sprite) => self
                .subpixel_sprites
                .push(SubpixelSprite { order, ..*sprite }),
            Primitive::PolychromeSprite(sprite) => self
                .polychrome_sprites
                .push(PolychromeSprite { order, ..*sprite }),
            Primitive::Custom(custom) => {
                let mut custom = custom.clone();
                custom.order = order;
                self.customs.push(custom);
            }
            Primitive::Surface(surface) => {
                let mut surface = surface.clone();
                surface.order = order;
                self.surfaces.push(surface);
            }
            Primitive::NativeView(native_view) => self.native_views.push(PaintNativeView {
                order,
                ..*native_view
            }),
        }
    }

    pub(crate) fn replay_operations<C: Copy>(
        &mut self,
        recorded: &PaintOperations<C>,
        on_child: &mut impl FnMut(&mut Self, C),
    ) {
        self.has_activity = true;
        let mut operations = recorded.operations.as_slice();
        while let [operation, rest @ ..] = operations {
            match operation {
                PaintOperation::Primitives(range) => {
                    for primitive in &recorded.primitives[range.as_range()] {
                        self.try_insert_borrowed_primitive(primitive);
                    }
                    operations = rest;
                }
                PaintOperation::MonochromeSprites(range) => {
                    for sprite in &recorded.monochrome_sprites[range.as_range()] {
                        self.try_insert_primitive_owned((*sprite).into(), None);
                    }
                    operations = rest;
                }
                PaintOperation::SubpixelSprites(range) => {
                    for sprite in &recorded.subpixel_sprites[range.as_range()] {
                        self.try_insert_primitive_owned((*sprite).into(), None);
                    }
                    operations = rest;
                }
                PaintOperation::AnimatedSprite(animated) => {
                    let (sprite, animation) = **animated;
                    self.insert_animated_sprite(sprite, animation);
                    operations = rest;
                }
                PaintOperation::FlatLayer(header) => {
                    let body_len = header.len as usize;
                    if self.direct_layer.is_none()
                        && self.layer_stack.is_empty()
                        && !self.composite.recording
                    {
                        if body_len > 0 {
                            let order = self.primitive_bounds.insert(
                                header.bounds,
                                header.max_kind,
                                header.max_shared_kind,
                            );
                            for op in &rest[..body_len] {
                                match op {
                                    PaintOperation::Primitives(range) => {
                                        for primitive in &recorded.primitives[range.as_range()] {
                                            self.push_primitive(primitive, order);
                                        }
                                    }
                                    PaintOperation::MonochromeSprites(range) => {
                                        let sprites =
                                            &recorded.monochrome_sprites[range.as_range()];
                                        self.monochrome_sprites.extend(
                                            sprites.iter().map(|sprite| MonochromeSprite {
                                                order,
                                                ..*sprite
                                            }),
                                        );
                                    }
                                    PaintOperation::SubpixelSprites(range) => {
                                        let sprites = &recorded.subpixel_sprites[range.as_range()];
                                        self.subpixel_sprites.extend(
                                            sprites
                                                .iter()
                                                .map(|sprite| SubpixelSprite { order, ..*sprite }),
                                        );
                                    }
                                    PaintOperation::AnimatedSprite(_)
                                    | PaintOperation::StartLayer
                                    | PaintOperation::FlatLayer(_)
                                    | PaintOperation::EndLayer
                                    | PaintOperation::Child(_) => {
                                        debug_assert!(
                                            false,
                                            "unexpected operation in a flat layer"
                                        );
                                    }
                                }
                            }
                        } else {
                            self.culled_layers = self.culled_layers.saturating_add(1);
                        }
                        // Skip the layer body and its matching trailing EndLayer.
                        operations = &rest[body_len + 1..];
                    } else if self.composite.recording {
                        self.push_layer();
                        operations = rest;
                    } else {
                        self.stage_nested_layer(recorded, header, &rest[..body_len]);
                        operations = &rest[body_len + 1..];
                    }
                }
                PaintOperation::StartLayer => {
                    self.push_layer();
                    operations = rest;
                }
                PaintOperation::EndLayer => {
                    self.pop_layer();
                    operations = rest;
                }
                PaintOperation::Child(child) => {
                    on_child(self, *child);
                    operations = rest;
                }
            }
        }
    }

    fn stage_nested_layer<C>(
        &mut self,
        recorded: &PaintOperations<C>,
        header: &FlatLayerHeader,
        body: &[PaintOperation<C>],
    ) {
        self.push_layer();
        for operation in body {
            match operation {
                PaintOperation::Primitives(range) => {
                    let primitives = &recorded.primitives[range.as_range()];
                    self.layer_primitives.extend_from_slice(primitives);
                }
                PaintOperation::MonochromeSprites(range) => {
                    let sprites = &recorded.monochrome_sprites[range.as_range()];
                    self.layer_primitives
                        .extend(sprites.iter().copied().map(Primitive::MonochromeSprite));
                }
                PaintOperation::SubpixelSprites(range) => {
                    let sprites = &recorded.subpixel_sprites[range.as_range()];
                    self.layer_primitives
                        .extend(sprites.iter().copied().map(Primitive::SubpixelSprite));
                }
                PaintOperation::AnimatedSprite(_)
                | PaintOperation::StartLayer
                | PaintOperation::FlatLayer(_)
                | PaintOperation::EndLayer
                | PaintOperation::Child(_) => {
                    debug_assert!(false, "unexpected operation in a flat layer");
                }
            }
        }
        let layer = self.layers.back_mut().expect("just pushed a layer");
        layer.primitives.end = self.layer_primitives.len();
        layer.bounds = header.bounds;
        layer.max_kind = header.max_kind;
        layer.max_shared_kind = header.max_shared_kind;
        self.pop_layer();
    }

    pub(crate) fn insert_animated_sprite(
        &mut self,
        mut sprite: MonochromeSprite,
        mut animation: SpriteAnimation,
    ) {
        sprite.animation = SpriteAnimationId(self.animations.len() as u32);
        animation.base_color = sprite.color;
        let animated_bounds = animation.swept_bounds(sprite.bounds);
        if self.try_insert_primitive_owned(sprite.into(), Some(animated_bounds)) {
            self.animations.push(animation);
        }
    }

    pub fn finish(&mut self) {
        self.has_activity = true;
        debug_assert!(
            self.layer_stack.is_empty() && self.direct_layer.is_none(),
            "unbalanced scene layers"
        );
        let scratch = &mut self.sort_scratch;
        sort_in_place(&mut self.shadows, scratch, |shadow| (shadow.order, 0));
        let groups = &mut self.composite.quad_groups;
        if groups.is_empty() {
            sort_in_place(&mut self.quads, scratch, |quad| (quad.order, 0));
        } else {
            // Equal draw orders can belong to distinct groups. Move both in the same cycle.
            sort_with_payload(&mut self.quads, groups, scratch, |quad| (quad.order, 0));
        }
        self.paths.sort_by_key(|path| path.order);
        sort_in_place(&mut self.underlines, scratch, |underline| {
            (underline.order, 0)
        });
        sort_in_place(&mut self.monochrome_sprites, scratch, |sprite| {
            (sprite.order, sprite.tile.texture_id.index)
        });
        sort_in_place(&mut self.subpixel_sprites, scratch, |sprite| {
            (sprite.order, sprite.tile.texture_id.index)
        });
        sort_in_place(&mut self.polychrome_sprites, scratch, |sprite| {
            (sprite.order, sprite.tile.texture_id.index)
        });
        self.customs.sort_by_key(|custom| custom.order);
        self.surfaces.sort_by_key(|surface| surface.order);
        self.native_views
            .sort_by_key(|native_view| native_view.order);
        self.frame_peaks.shadows = self.frame_peaks.shadows.max(self.shadows.len());
        self.frame_peaks.quads = self.frame_peaks.quads.max(self.quads.len());
        self.frame_peaks.paths = self.frame_peaks.paths.max(self.paths.len());
        self.frame_peaks.underlines = self.frame_peaks.underlines.max(self.underlines.len());
        self.frame_peaks.monochrome_sprites = self
            .frame_peaks
            .monochrome_sprites
            .max(self.monochrome_sprites.len());
        self.frame_peaks.subpixel_sprites = self
            .frame_peaks
            .subpixel_sprites
            .max(self.subpixel_sprites.len());
        self.frame_peaks.polychrome_sprites = self
            .frame_peaks
            .polychrome_sprites
            .max(self.polychrome_sprites.len());
        self.frame_peaks.customs = self.frame_peaks.customs.max(self.customs.len());
        self.frame_peaks.surfaces = self.frame_peaks.surfaces.max(self.surfaces.len());
        self.frame_peaks.native_views = self.frame_peaks.native_views.max(self.native_views.len());
        self.frame_peaks.animations = self.frame_peaks.animations.max(self.animations.len());
        if self.composite.recording || !self.composite.quad_groups.is_empty() {
            self.finish_composite();
        }
        self.cull_occluded();

        // Sorting and culling moved the sprites, so animations learn where theirs ended up.
        if !self.animations.is_empty() {
            for (index, sprite) in self.monochrome_sprites.iter().enumerate() {
                if let Some(animation) = self.animations.get_mut(sprite.animation.0 as usize) {
                    animation.sprite_index = index;
                }
            }
        }
    }

    fn collect_occluders(
        &self,
        mut blocks_read: impl FnMut(&Quad) -> bool,
    ) -> SmallVec<[Occluder; MAX_OCCLUDERS]> {
        let mut occluders: SmallVec<[Occluder; MAX_OCCLUDERS]> = SmallVec::new();
        let mut smallest_index = 0usize;
        let mut smallest_area = f32::INFINITY;
        'quads: for (quad_index, quad) in self.quads.iter().enumerate().rev() {
            if let Some(occluder) = Occluder::from_quad(quad_index, quad) {
                if occluders.len() == MAX_OCCLUDERS && occluder.area <= smallest_area {
                    continue;
                }
                let mut group = self
                    .composite
                    .quad_groups
                    .get(quad_index)
                    .copied()
                    .flatten();
                while let Some(index) = group {
                    let layer = &self.composite.groups[index];
                    if layer.hidden
                        || layer.opacity < 1.0
                        || !quad
                            .bounds
                            .intersect(&quad.content_mask.bounds)
                            .is_contained_within(&layer.visible_bounds)
                    {
                        continue 'quads;
                    }
                    group = layer.parent;
                }
                if blocks_read(quad) {
                    continue;
                }
                if occluders
                    .iter()
                    .any(|existing| existing.contains(&occluder))
                {
                    continue;
                }
                if occluders.len() == MAX_OCCLUDERS {
                    occluders.remove(smallest_index);
                    occluders.push(occluder);
                    let (idx, occ) = occluders
                        .iter()
                        .enumerate()
                        .min_by(|(_, a), (_, b)| a.area.total_cmp(&b.area))
                        .expect("non-empty occluders");
                    smallest_index = idx;
                    smallest_area = occ.area;
                } else {
                    let idx = occluders.len();
                    if occluder.area < smallest_area {
                        smallest_index = idx;
                        smallest_area = occluder.area;
                    }
                    occluders.push(occluder);
                }
            }
        }
        occluders
    }

    fn cull_occluded(&mut self) {
        const MIN_INDEXED_PASSES: usize = 256;
        const FULL_SCANS_BEFORE_INDEX: usize = 16;
        if !self.native_views.is_empty() || self.quads.is_empty() {
            return;
        }
        // Custom passes are sorted by draw order. A pass that runs after a
        // cover sees the cover itself, so only earlier reads can block culling.
        let readers = self
            .customs
            .iter()
            .position(|custom| custom.reads_target)
            .map_or(&[][..], |first| &self.customs[first..]);
        let scan = |quad: &Quad, iter: &mut std::slice::Iter<'_, PaintCustom>| {
            iter.take_while(|custom| custom.order < quad.order)
                .any(|custom| {
                    custom.reads_target
                        && custom.bounds.intersects(&quad.bounds)
                        && custom
                            .bounds
                            .intersect(&custom.content_mask.bounds)
                            .intersects(&quad.bounds)
                })
        };
        // На малых сетках линейный обход дешевле. В крупных сценах считаем
        // фактические сравнения, чтобы не строить дерево при ранних совпадениях.
        let occluders = if readers.len() < MIN_INDEXED_PASSES {
            self.collect_occluders(|quad| scan(quad, &mut readers.iter()))
        } else {
            let mut index = TargetReadIndex::default();
            let mut scan_budget = readers.len().saturating_mul(FULL_SCANS_BEFORE_INDEX);
            self.collect_occluders(|quad| {
                if scan_budget == 0 {
                    return index.overlaps_before(readers, quad);
                }
                let mut iter = readers.iter();
                let hit = scan(quad, &mut iter);
                scan_budget = scan_budget.saturating_sub(readers.len() - iter.len());
                hit
            })
        };
        if occluders.is_empty() {
            return;
        }

        // `occluders` stays sorted by strictly descending `quad_index` and non-increasing `order`,
        // so `prefix_unions[k]` is the tight union of `occluders[..=k]`.
        let mut prefix_unions = [(0.0f32, 0.0f32, 0.0f32, 0.0f32); MAX_OCCLUDERS];
        let mut union_left = f32::INFINITY;
        let mut union_top = f32::INFINITY;
        let mut union_right = f32::NEG_INFINITY;
        let mut union_bottom = f32::NEG_INFINITY;
        for (index, occluder) in occluders.iter().enumerate() {
            union_left = union_left.min(occluder.left);
            union_top = union_top.min(occluder.top);
            union_right = union_right.max(occluder.right);
            union_bottom = union_bottom.max(occluder.bottom);
            prefix_unions[index] = (union_left, union_top, union_right, union_bottom);
        }

        let max_order = occluders[0].order;
        let max_quad_index = occluders[0].quad_index;
        let mut culled = 0usize;

        // Every primitive vector below is sorted ascending by `order`, so only a prefix can
        // sit behind any occluder, and the active occluder prefix shrinks monotonically as
        // `order` (or `quad_index`) advances.
        culled += cull_copy_by_order(
            &mut self.shadows,
            &occluders,
            &prefix_unions,
            true,
            |s| s.order,
            |s| Some(s.bounds),
            |s| &s.content_mask,
        );

        if max_quad_index > 0 {
            if occluders.len() == 1 {
                let occ = occluders[0];
                culled += cull_copy_prefix(&mut self.quads, max_quad_index, |_, quad| {
                    is_occluded_by_single(&occ, quad.bounds, &quad.content_mask)
                });
            } else {
                let mut active_len = occluders.len();
                let mut active_union = prefix_unions[active_len - 1];
                let mut last_quad_index = occluders[active_len - 1].quad_index;
                culled += cull_copy_prefix(&mut self.quads, max_quad_index, |idx, quad| {
                    if idx >= last_quad_index && active_len > 1 {
                        while active_len > 1 && occluders[active_len - 1].quad_index <= idx {
                            active_len -= 1;
                        }
                        active_union = prefix_unions[active_len - 1];
                        last_quad_index = occluders[active_len - 1].quad_index;
                    }
                    is_occluded_by_active(
                        &occluders[..active_len],
                        active_union,
                        quad.bounds,
                        &quad.content_mask,
                    )
                });
            }
        }

        let path_limit = prefix_len_lt(&self.paths, max_order, |path| path.order);
        if path_limit > 0 {
            if occluders.len() == 1 {
                let occ = occluders[0];
                culled += cull_prefix_drop(&mut self.paths, path_limit, |path| {
                    is_occluded_by_single(&occ, path.bounds, &path.paint.content_mask)
                });
            } else {
                let mut active_len = occluders.len();
                let mut active_union = prefix_unions[active_len - 1];
                let mut last_order = occluders[active_len - 1].order;
                culled += cull_prefix_drop(&mut self.paths, path_limit, |path| {
                    if path.order >= last_order && active_len > 1 {
                        while active_len > 1 && occluders[active_len - 1].order <= path.order {
                            active_len -= 1;
                        }
                        active_union = prefix_unions[active_len - 1];
                        last_order = occluders[active_len - 1].order;
                    }
                    is_occluded_by_active(
                        &occluders[..active_len],
                        active_union,
                        path.bounds,
                        &path.paint.content_mask,
                    )
                });
            }
        }

        culled += cull_copy_by_order(
            &mut self.underlines,
            &occluders,
            &prefix_unions,
            false,
            |u| u.order,
            |u| Some(u.bounds),
            |u| &u.content_mask,
        );

        let has_animations = !self.animations.is_empty();
        culled += cull_copy_by_order(
            &mut self.monochrome_sprites,
            &occluders,
            &prefix_unions,
            false,
            |s| s.order,
            |s| {
                if has_animations && s.animation != SpriteAnimationId::NONE {
                    return None;
                }
                Some(if s.transformation.is_unit() {
                    s.bounds
                } else {
                    s.transformation.transform_bounds(s.bounds)
                })
            },
            |s| &s.content_mask,
        );

        culled += cull_copy_by_order(
            &mut self.subpixel_sprites,
            &occluders,
            &prefix_unions,
            false,
            |s| s.order,
            |s| {
                Some(if s.transformation.is_unit() {
                    s.bounds
                } else {
                    s.transformation.transform_bounds(s.bounds)
                })
            },
            |s| &s.content_mask,
        );

        culled += cull_copy_by_order(
            &mut self.polychrome_sprites,
            &occluders,
            &prefix_unions,
            false,
            |s| s.order,
            |s| Some(s.bounds),
            |s| &s.content_mask,
        );

        self.culled_primitives = self.culled_primitives.saturating_add(culled);
    }

    /// Whether any backdrop effect is in the scene.
    pub fn has_effects(&self) -> bool {
        self.customs.iter().any(|custom| custom.effect().is_some())
    }

    /// The primitives that can be drawn together. The scene must be [finished](Self::finish) for this,
    /// because a batch ends where the order or the texture of the sorted primitives changes.
    #[cfg_attr(
        all(
            any(target_os = "linux", target_os = "freebsd"),
            not(any(feature = "x11", feature = "wayland"))
        ),
        allow(dead_code)
    )]
    pub fn batches(&self) -> impl Iterator<Item = PrimitiveBatch> + '_ {
        BatchIterator {
            shadows: &self.shadows,
            shadows_start: 0,
            quads: &self.quads,
            quads_start: 0,
            paths: &self.paths,
            paths_start: 0,
            underlines: &self.underlines,
            underlines_start: 0,
            monochrome_sprites: &self.monochrome_sprites,
            monochrome_sprites_start: 0,
            subpixel_sprites: &self.subpixel_sprites,
            subpixel_sprites_start: 0,
            polychrome_sprites: &self.polychrome_sprites,
            polychrome_sprites_start: 0,
            customs: &self.customs,
            customs_start: 0,
            surfaces: &self.surfaces,
            surfaces_start: 0,
            native_views: &self.native_views,
            native_views_start: 0,
        }
    }
}

/// Sorts small index permutations instead of the primitives themselves, then moves each
/// primitive into place once. Primitives are large, so a comparison sort that shuffles them
/// directly spends most of its time copying. Ties keep insertion order, as `sort_by_key`
/// does.
fn sort_in_place<T: Copy>(
    primitives: &mut [T],
    scratch: &mut SortScratch,
    key: impl Fn(&T) -> (u32, u32),
) {
    // A unit payload needs no storage or moves.
    sort_with_payload(primitives, &mut Vec::<()>::new(), scratch, key);
}

fn sort_with_payload<T: Copy, P: Copy + Default>(
    primitives: &mut [T],
    payload: &mut Vec<P>,
    scratch: &mut SortScratch,
    key: impl Fn(&T) -> (u32, u32),
) {
    // Often all keys are the same, which is cheaper to find out than their order.
    let Some(first) = primitives.first().map(&key) else {
        return;
    };
    let Some(other) = primitives.iter().position(|item| key(item) != first) else {
        return;
    };
    let joined_key = |item: &T| {
        let (major, minor) = key(item);
        u64::from(major) << 32 | u64::from(minor)
    };
    if primitives[other - 1..].is_sorted_by_key(joined_key) {
        return;
    }

    let len = primitives.len();
    // Trailing ungrouped quads have no entry until a permutation needs one.
    payload.resize(len, P::default());
    let (mut min_major, mut min_minor) = key(&primitives[0]);
    let (mut max_major, mut max_minor) = (min_major, min_minor);
    for primitive in &primitives[1..] {
        let (major, minor) = key(primitive);
        min_major = min_major.min(major);
        max_major = max_major.max(major);
        min_minor = min_minor.min(minor);
        max_minor = max_minor.max(minor);
    }

    let max_buckets = len.saturating_mul(2).clamp(64, 8192);
    let major_span = ((max_major - min_major) as usize).checked_add(1);
    let minor_span = ((max_minor - min_minor) as usize).checked_add(1);
    let bucket_count = major_span
        .zip(minor_span)
        .and_then(|(maj, min)| maj.checked_mul(min));

    if len >= 16
        && let Some(bucket_count) = bucket_count
        && bucket_count <= max_buckets
    {
        let minor_span = minor_span.unwrap();
        scratch.counts.clear();
        scratch.counts.resize(bucket_count, 0);
        scratch.frame_peak_counts = scratch.frame_peak_counts.max(bucket_count);
        if minor_span == 1 {
            for primitive in primitives.iter() {
                let (major, _) = key(primitive);
                scratch.counts[(major - min_major) as usize] += 1;
            }
        } else {
            for primitive in primitives.iter() {
                let (major, minor) = key(primitive);
                let bucket =
                    (major - min_major) as usize * minor_span + (minor - min_minor) as usize;
                scratch.counts[bucket] += 1;
            }
        }

        let mut offset = 0u32;
        for count in &mut scratch.counts {
            let bucket_len = *count;
            *count = offset;
            offset += bucket_len;
        }

        if scratch.perm.len() < len {
            scratch.perm.resize(len, 0);
        }
        scratch.frame_peak_perm = scratch.frame_peak_perm.max(len);
        let perm = &mut scratch.perm[..len];
        if minor_span == 1 {
            for (index, primitive) in primitives.iter().enumerate() {
                let (major, _) = key(primitive);
                let bucket = (major - min_major) as usize;
                let target = scratch.counts[bucket] as usize;
                scratch.counts[bucket] = target as u32 + 1;
                perm[target] = index as u32;
            }
        } else {
            for (index, primitive) in primitives.iter().enumerate() {
                let (major, minor) = key(primitive);
                let bucket =
                    (major - min_major) as usize * minor_span + (minor - min_minor) as usize;
                let target = scratch.counts[bucket] as usize;
                scratch.counts[bucket] = target as u32 + 1;
                perm[target] = index as u32;
            }
        }

        apply_permutation(primitives, payload, perm, |index| index);
        return;
    }

    let keys = &mut scratch.keys;
    keys.clear();
    keys.extend(primitives.iter().enumerate().map(|(index, primitive)| {
        let (major, minor) = key(primitive);
        ((major as u64) << 32 | minor as u64, index as u32)
    }));
    scratch.frame_peak_keys = scratch.frame_peak_keys.max(keys.len());
    keys.sort_unstable();

    apply_permutation(primitives, payload, keys, |entry| &mut entry.1);
}

fn apply_permutation<T: Copy, P: Copy, K>(
    primitives: &mut [T],
    payload: &mut [P],
    perm: &mut [K],
    index: impl Fn(&mut K) -> &mut u32,
) {
    // Each entry points to its source. Mark visited slots by pointing them at themselves.
    for start in 0..primitives.len() {
        if *index(&mut perm[start]) as usize == start {
            continue;
        }
        let displaced = (primitives[start], payload[start]);
        let mut target = start;
        loop {
            let source = std::mem::replace(index(&mut perm[target]), target as u32) as usize;
            if source == start {
                (primitives[target], payload[target]) = displaced;
                break;
            }
            primitives[target] = primitives[source];
            payload[target] = payload[source];
            target = source;
        }
    }
}

/// The depth step between consecutive quads in a frame with `quad_count` quads.
pub fn quad_depth_scale(quad_count: usize) -> f32 {
    let denominator = (quad_count.min((1 << 24) - 1) + 1).next_power_of_two();
    1.0 / denominator as f32
}

/// Returns whether a 16-bit unorm depth buffer keeps adjacent quad depths distinct at `depth_scale`
/// (one unorm16 step is `1 / 65_535`, so power-of-two steps below `1 / 32_768` can quantize together).
pub fn can_use_depth16(depth_scale: f32) -> bool {
    const MIN_DEPTH16_QUAD_DEPTH_STEP: f32 = 1.0 / 32_768.0;
    depth_scale >= MIN_DEPTH16_QUAD_DEPTH_STEP
}

/// Maps a quad's index in [`Scene::quads`] to depth, with greater values closer.
pub fn quad_depth(quad_id: u32, scale: f32) -> f32 {
    ((quad_id + 1) as f32 * scale).min(1.0)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Default)]
#[cfg_attr(
    all(
        any(target_os = "linux", target_os = "freebsd"),
        not(any(feature = "x11", feature = "wayland"))
    ),
    allow(dead_code)
)]
pub(crate) enum PrimitiveKind {
    Shadow,
    #[default]
    Quad,
    Path,
    Underline,
    MonochromeSprite,
    SubpixelSprite,
    PolychromeSprite,
    Custom,
    Surface,
    NativeView,
}

impl PrimitiveKind {
    /// We guarantee that overlapping primitives are drawn in paint order.
    /// But, to improve GPU draw batching, the renderer sorts primitives that
    /// share a draw order by kind, then by atlas texture, and only then in
    /// paint order. So, a primitive can only share the draw order of the
    /// topmost primitive it overlaps if that primitive's kind is at most the
    /// one returned here. Otherwise, it needs a new draw order.
    fn max_shared_kind(self) -> Self {
        match self {
            Self::MonochromeSprite => Self::Underline,
            Self::SubpixelSprite => Self::MonochromeSprite,
            Self::PolychromeSprite => Self::SubpixelSprite,
            kind @ (Self::Shadow
            | Self::Quad
            | Self::Path
            | Self::Underline
            | Self::Custom
            | Self::Surface
            | Self::NativeView) => kind,
        }
    }
}

/// Precomputed summary for a non-nested layer whose body holds only non-empty,
/// non-barrier primitives, enabling single-pass replay without re-scanning bounds.
#[derive(Clone, Copy)]
pub(crate) struct FlatLayerHeader {
    bounds: Bounds<ScaledPixels>,
    max_kind: PrimitiveKind,
    max_shared_kind: PrimitiveKind,
    /// The number of operations in the layer, where a run of primitives or sprites is one.
    len: u32,
}

/// Paint operations in exact paint order.
///
/// Primitives and runs of glyphs are stored apart from the operation stream so every entry in
/// `operations` stays compact, contiguous runs are copied into the scene together, and sprite
/// slices cost nothing to drop.
pub(crate) struct PaintOperations<C = ()> {
    pub(crate) operations: Vec<PaintOperation<C>>,
    pub(crate) primitives: Vec<Primitive>,
    pub(crate) monochrome_sprites: Vec<MonochromeSprite>,
    pub(crate) subpixel_sprites: Vec<SubpixelSprite>,
}

impl<C> Default for PaintOperations<C> {
    fn default() -> Self {
        Self {
            operations: Vec::new(),
            primitives: Vec::new(),
            monochrome_sprites: Vec::new(),
            subpixel_sprites: Vec::new(),
        }
    }
}

impl<C> PaintOperations<C> {
    pub(crate) fn clear(&mut self) {
        let Self {
            operations,
            primitives,
            monochrome_sprites,
            subpixel_sprites,
        } = self;
        operations.clear();
        primitives.clear();
        monochrome_sprites.clear();
        subpixel_sprites.clear();
    }

    #[inline(always)]
    pub(crate) fn push_primitive(&mut self, primitive: Primitive) {
        match primitive {
            Primitive::MonochromeSprite(sprite) => {
                self.monochrome_sprites.push(sprite);
                MonochromeSprite::end_run(self, 1);
            }
            Primitive::SubpixelSprite(sprite) => {
                self.subpixel_sprites.push(sprite);
                SubpixelSprite::end_run(self, 1);
            }
            primitive => {
                self.primitives.push(primitive);
                let end = self.primitives.len() as u32;
                if let Some(PaintOperation::Primitives(run)) = self.operations.last_mut() {
                    run.end = end;
                } else {
                    self.operations.push(PaintOperation::Primitives(SpriteRun {
                        start: end - 1,
                        end,
                    }));
                }
            }
        }
    }

    pub(crate) fn push_animated_sprite(
        &mut self,
        sprite: MonochromeSprite,
        animation: SpriteAnimation,
    ) {
        self.operations
            .push(PaintOperation::AnimatedSprite(Box::new((
                sprite, animation,
            ))));
    }

    pub(crate) fn push_child(&mut self, child: C) {
        self.operations.push(PaintOperation::Child(child));
    }

    /// The atlas tiles of all sprites, in no particular order.
    pub(crate) fn tiles(&self) -> impl Iterator<Item = AtlasTile> + '_ {
        let polychrome = self.primitives.iter().filter_map(|primitive| {
            if let Primitive::PolychromeSprite(sprite) = primitive {
                Some(sprite.tile)
            } else {
                None
            }
        });
        let animated = self.operations.iter().filter_map(|operation| {
            if let PaintOperation::AnimatedSprite(animated) = operation {
                Some(animated.0.tile)
            } else {
                None
            }
        });
        self.monochrome_sprites
            .iter()
            .map(|sprite| sprite.tile)
            .chain(self.subpixel_sprites.iter().map(|sprite| sprite.tile))
            .chain(polychrome)
            .chain(animated)
    }

    pub(crate) fn push_layer(&mut self) -> OpenLayer {
        let layer = OpenLayer::new(self.operations.len());
        self.operations.push(PaintOperation::StartLayer);
        layer
    }

    /// Closes `layer`, or a layer that can't be collapsed if `None`.
    pub(crate) fn pop_layer(&mut self, layer: Option<OpenLayer>) {
        if let Some(layer) = layer {
            layer.finish(&mut self.operations);
        }
        self.operations.push(PaintOperation::EndLayer);
    }

    /// Whether the operations from `start` on are a layer with one run of glyphs and nothing else.
    pub(crate) fn ends_with_glyph_layer(&self, start: usize) -> bool {
        matches!(
            self.operations[start..],
            [
                PaintOperation::FlatLayer(_),
                PaintOperation::MonochromeSprites(_) | PaintOperation::SubpixelSprites(_),
                PaintOperation::EndLayer,
            ]
        )
    }

    /// The visible bounds of the flat layer that starts at `start`.
    pub(crate) fn layer_bounds(&self, start: usize) -> Option<Bounds<ScaledPixels>> {
        match self.operations.get(start)? {
            PaintOperation::FlatLayer(header) => Some(header.bounds),
            _ => None,
        }
    }

    /// Appends the layer with a run of glyphs that starts at `start` in `from`. With `moved`, the
    /// glyphs are that much lower and get another content mask.
    pub(crate) fn repeat_glyph_layer(
        &mut self,
        from: &Self,
        start: usize,
        moved: Option<(ScaledPixels, ContentMask<ScaledPixels>)>,
    ) -> Option<()> {
        match from.operations.get(start..)? {
            [
                PaintOperation::FlatLayer(header),
                PaintOperation::MonochromeSprites(run),
                ..,
            ] => {
                let sprites = &from.monochrome_sprites[run.as_range()];
                self.push_glyph_layer(*header, sprites, moved);
            }
            [
                PaintOperation::FlatLayer(header),
                PaintOperation::SubpixelSprites(run),
                ..,
            ] => {
                let sprites = &from.subpixel_sprites[run.as_range()];
                self.push_glyph_layer(*header, sprites, moved);
            }
            _ => return None,
        }
        Some(())
    }

    fn push_glyph_layer<S: GlyphSprite>(
        &mut self,
        mut header: FlatLayerHeader,
        sprites: &[S],
        moved: Option<(ScaledPixels, ContentMask<ScaledPixels>)>,
    ) {
        let stored = S::storage(self);
        let start = stored.len();
        stored.extend_from_slice(sprites);
        if let Some((down, content_mask)) = moved {
            header.bounds.origin.y += down;
            for sprite in &mut stored[start..] {
                sprite.move_down(down, content_mask);
            }
        }
        self.operations.push(PaintOperation::FlatLayer(header));
        S::end_run(self, sprites.len());
        self.operations.push(PaintOperation::EndLayer);
    }

    #[cfg(test)]
    pub(crate) fn capacity(&self) -> usize {
        self.operations.capacity()
            + self.primitives.capacity()
            + self.monochrome_sprites.capacity()
            + self.subpixel_sprites.capacity()
    }
}

/// A range of consecutive sprites in one of the vectors of [`PaintOperations`].
#[derive(Clone, Copy)]
pub(crate) struct SpriteRun {
    start: u32,
    end: u32,
}

impl SpriteRun {
    fn as_range(self) -> Range<usize> {
        self.start as usize..self.end as usize
    }
}

/// A sprite that [`PaintOperations`] keeps in runs.
pub(crate) trait GlyphSprite: Into<Primitive> + Copy {
    const KIND: PrimitiveKind;

    fn clipped_bounds(&self) -> Bounds<ScaledPixels>;

    fn move_down(&mut self, down: ScaledPixels, content_mask: ContentMask<ScaledPixels>);

    fn storage<C>(operations: &mut PaintOperations<C>) -> &mut Vec<Self>;

    /// Adds the last `count` sprites of the storage to the paint order.
    fn end_run<C>(operations: &mut PaintOperations<C>, count: usize);
}

macro_rules! impl_glyph_sprite {
    ($sprite:ident, $sprites:ident, $run:ident) => {
        impl GlyphSprite for $sprite {
            const KIND: PrimitiveKind = PrimitiveKind::$sprite;

            #[inline(always)]
            fn clipped_bounds(&self) -> Bounds<ScaledPixels> {
                debug_assert!(self.transformation.is_unit());
                clip_bounds(&self.bounds, &self.content_mask.bounds)
            }

            #[inline(always)]
            fn move_down(&mut self, down: ScaledPixels, content_mask: ContentMask<ScaledPixels>) {
                self.bounds.origin.y += down;
                self.content_mask = content_mask;
            }

            #[inline(always)]
            fn storage<C>(operations: &mut PaintOperations<C>) -> &mut Vec<Self> {
                &mut operations.$sprites
            }

            #[inline(always)]
            fn end_run<C>(operations: &mut PaintOperations<C>, count: usize) {
                let end = operations.$sprites.len() as u32;
                if let Some(PaintOperation::$run(run)) = operations.operations.last_mut() {
                    run.end = end;
                } else {
                    let start = end - count as u32;
                    operations
                        .operations
                        .push(PaintOperation::$run(SpriteRun { start, end }));
                }
            }
        }
    };
}

impl_glyph_sprite!(MonochromeSprite, monochrome_sprites, MonochromeSprites);
impl_glyph_sprite!(SubpixelSprite, subpixel_sprites, SubpixelSprites);

/// Appends sprites to a record, and joins them to its paint order and open layer when dropped.
pub(crate) struct SpriteRecorder<'a, S: GlyphSprite, C> {
    operations: &'a mut PaintOperations<C>,
    layer: Option<&'a mut OpenLayer>,
    bounds: Bounds<ScaledPixels>,
    count: usize,
    sprite: PhantomData<S>,
}

impl<'a, S: GlyphSprite, C> SpriteRecorder<'a, S, C> {
    pub(crate) fn new(
        operations: &'a mut PaintOperations<C>,
        layer: Option<&'a mut OpenLayer>,
    ) -> Self {
        Self {
            operations,
            layer,
            bounds: Bounds::default(),
            count: 0,
            sprite: PhantomData,
        }
    }

    #[inline(always)]
    pub(crate) fn push(&mut self, sprite: S) {
        let clipped_bounds = sprite.clipped_bounds();
        if clipped_bounds.size.width.0 <= 0. || clipped_bounds.size.height.0 <= 0. {
            return;
        }
        self.bounds = if self.count == 0 {
            clipped_bounds
        } else {
            union_bounds(&self.bounds, &clipped_bounds)
        };
        S::storage(self.operations).push(sprite);
        self.count += 1;
    }
}

impl<S: GlyphSprite, C> Drop for SpriteRecorder<'_, S, C> {
    fn drop(&mut self) {
        if self.count > 0 {
            S::end_run(self.operations, self.count);
            if let Some(layer) = &mut self.layer {
                layer.record_bounds(S::KIND, self.bounds);
            }
        }
    }
}

#[derive(Clone)]
pub(crate) enum PaintOperation<C> {
    /// A contiguous run of non-glyph primitives stored in `PaintOperations::primitives`.
    Primitives(SpriteRun),
    MonochromeSprites(SpriteRun),
    SubpixelSprites(SpriteRun),
    AnimatedSprite(Box<(MonochromeSprite, SpriteAnimation)>),
    StartLayer,
    FlatLayer(FlatLayerHeader),
    EndLayer,
    Child(C),
}

#[inline(always)]
fn clip_edges(bounds: &Bounds<ScaledPixels>, clip: &Bounds<ScaledPixels>) -> (f32, f32, f32, f32) {
    let left = bounds.origin.x.0.max(clip.origin.x.0);
    let top = bounds.origin.y.0.max(clip.origin.y.0);
    let right = bounds.right().0.min(clip.right().0);
    let bottom = bounds.bottom().0.min(clip.bottom().0);
    (left, top, right, bottom)
}

/// [`Bounds::intersect`] without its branches, which add up over every glyph.
#[inline(always)]
fn clip_bounds(bounds: &Bounds<ScaledPixels>, clip: &Bounds<ScaledPixels>) -> Bounds<ScaledPixels> {
    let (left, top, right, bottom) = clip_edges(bounds, clip);
    bounds_from_edges(left, top, right.max(left), bottom.max(top))
}

/// [`Bounds::union`] without its branches.
#[inline(always)]
fn union_bounds(a: &Bounds<ScaledPixels>, b: &Bounds<ScaledPixels>) -> Bounds<ScaledPixels> {
    bounds_from_edges(
        a.origin.x.0.min(b.origin.x.0),
        a.origin.y.0.min(b.origin.y.0),
        a.right().0.max(b.right().0),
        a.bottom().0.max(b.bottom().0),
    )
}

#[inline(always)]
fn bounds_from_edges(left: f32, top: f32, right: f32, bottom: f32) -> Bounds<ScaledPixels> {
    Bounds {
        origin: point(ScaledPixels(left), ScaledPixels(top)),
        size: size(ScaledPixels(right - left), ScaledPixels(bottom - top)),
    }
}

/// Tracks an open `StartLayer` while recording paint operations so non-nested
/// layers collapse to [`PaintOperation::FlatLayer`] in O(1) on `pop_layer`
/// without re-scanning recorded primitives.
#[derive(Clone, Copy)]
pub(crate) struct OpenLayer {
    start_ix: usize,
    bounds: Bounds<ScaledPixels>,
    max_kind: PrimitiveKind,
    max_shared_kind: PrimitiveKind,
    is_empty: bool,
    flat: bool,
}

impl OpenLayer {
    #[inline]
    fn new(start_ix: usize) -> Self {
        Self {
            start_ix,
            bounds: Bounds::default(),
            max_kind: PrimitiveKind::Shadow,
            max_shared_kind: PrimitiveKind::NativeView,
            is_empty: true,
            flat: true,
        }
    }

    #[inline]
    pub(crate) fn invalidate(&mut self) {
        self.flat = false;
    }

    #[inline(always)]
    pub(crate) fn record_primitive(
        &mut self,
        primitive: &Primitive,
        clipped_bounds: Bounds<ScaledPixels>,
    ) {
        if !self.flat {
            return;
        }
        if primitive.is_barrier() {
            self.flat = false;
            return;
        }
        self.record_bounds(primitive.kind(), clipped_bounds);
    }

    /// Records primitives of one kind, none of which is a barrier.
    #[inline(always)]
    fn record_bounds(&mut self, kind: PrimitiveKind, clipped_bounds: Bounds<ScaledPixels>) {
        if !self.flat {
            return;
        }
        self.bounds = if self.is_empty {
            clipped_bounds
        } else {
            union_bounds(&self.bounds, &clipped_bounds)
        };
        self.max_kind = self.max_kind.max(kind);
        self.max_shared_kind = self.max_shared_kind.min(kind.max_shared_kind());
        self.is_empty = false;
    }

    #[inline]
    fn finish<C>(self, operations: &mut [PaintOperation<C>]) {
        if self.flat
            && let Ok(len) = u32::try_from(operations.len() - self.start_ix - 1)
        {
            operations[self.start_ix] = PaintOperation::FlatLayer(FlatLayerHeader {
                bounds: self.bounds,
                max_kind: self.max_kind,
                max_shared_kind: self.max_shared_kind,
                len,
            });
        }
    }
}

#[derive(Clone)]
#[expect(missing_docs)]
pub enum Primitive {
    Shadow(Shadow),
    Quad(Quad),
    Path(PaintedPath),
    Underline(Underline),
    MonochromeSprite(MonochromeSprite),
    SubpixelSprite(SubpixelSprite),
    PolychromeSprite(PolychromeSprite),
    Custom(PaintCustom),
    Surface(PaintSurface),
    NativeView(PaintNativeView),
}

#[expect(missing_docs)]
impl Primitive {
    /// Whether the primitive depends on exactly what was painted before it.
    fn is_barrier(&self) -> bool {
        match self {
            Primitive::NativeView(_) => true,
            Primitive::Custom(custom) => custom.effect().is_some(),
            _ => false,
        }
    }

    #[inline(always)]
    fn kind(&self) -> PrimitiveKind {
        match self {
            Primitive::Shadow(_) => PrimitiveKind::Shadow,
            Primitive::Quad(_) => PrimitiveKind::Quad,
            Primitive::Path(_) => PrimitiveKind::Path,
            Primitive::Underline(_) => PrimitiveKind::Underline,
            Primitive::MonochromeSprite(_) => PrimitiveKind::MonochromeSprite,
            Primitive::SubpixelSprite(_) => PrimitiveKind::SubpixelSprite,
            Primitive::PolychromeSprite(_) => PrimitiveKind::PolychromeSprite,
            Primitive::Custom(_) => PrimitiveKind::Custom,
            Primitive::Surface(_) => PrimitiveKind::Surface,
            Primitive::NativeView(_) => PrimitiveKind::NativeView,
        }
    }

    #[inline(always)]
    pub fn bounds(&self) -> &Bounds<ScaledPixels> {
        match self {
            Primitive::Shadow(shadow) => &shadow.bounds,
            Primitive::Quad(quad) => &quad.bounds,
            Primitive::Path(path) => &path.bounds,
            Primitive::Underline(underline) => &underline.bounds,
            Primitive::MonochromeSprite(sprite) => &sprite.bounds,
            Primitive::SubpixelSprite(sprite) => &sprite.bounds,
            Primitive::PolychromeSprite(sprite) => &sprite.bounds,
            Primitive::Custom(custom) => &custom.bounds,
            Primitive::Surface(surface) => &surface.bounds,
            Primitive::NativeView(native_view) => &native_view.bounds,
        }
    }

    fn transformation(&self) -> TransformationMatrix {
        match self {
            Primitive::MonochromeSprite(sprite) => sprite.transformation,
            Primitive::SubpixelSprite(sprite) => sprite.transformation,
            Primitive::Shadow(_)
            | Primitive::Quad(_)
            | Primitive::Path(_)
            | Primitive::Underline(_)
            | Primitive::PolychromeSprite(_)
            | Primitive::Custom(_)
            | Primitive::Surface(_)
            | Primitive::NativeView(_) => TransformationMatrix::unit(),
        }
    }

    // Folds to a few instructions where the kind of primitive is known, as for each glyph.
    #[inline(always)]
    fn clipped_edges(&self) -> (f32, f32, f32, f32) {
        let bounds = match self {
            Primitive::MonochromeSprite(sprite) if !sprite.transformation.is_unit() => {
                sprite.transformation.transform_bounds(sprite.bounds)
            }
            Primitive::SubpixelSprite(sprite) if !sprite.transformation.is_unit() => {
                sprite.transformation.transform_bounds(sprite.bounds)
            }
            _ => *self.bounds(),
        };
        clip_edges(&bounds, &self.content_mask().bounds)
    }

    // Folds to a few instructions where the kind of primitive is known, as for each glyph.
    #[inline(always)]
    pub(crate) fn clipped_bounds(&self) -> Bounds<ScaledPixels> {
        let (left, top, right, bottom) = self.clipped_edges();
        bounds_from_edges(left, top, right.max(left), bottom.max(top))
    }

    #[inline(always)]
    pub fn content_mask(&self) -> &ContentMask<ScaledPixels> {
        match self {
            Primitive::Shadow(shadow) => &shadow.content_mask,
            Primitive::Quad(quad) => &quad.content_mask,
            Primitive::Path(path) => &path.paint.content_mask,
            Primitive::Underline(underline) => &underline.content_mask,
            Primitive::MonochromeSprite(sprite) => &sprite.content_mask,
            Primitive::SubpixelSprite(sprite) => &sprite.content_mask,
            Primitive::PolychromeSprite(sprite) => &sprite.content_mask,
            Primitive::Custom(custom) => &custom.content_mask,
            Primitive::Surface(surface) => &surface.content_mask,
            Primitive::NativeView(native_view) => &native_view.content_mask,
        }
    }

    pub(crate) fn content_mask_mut(&mut self) -> &mut ContentMask<ScaledPixels> {
        match self {
            Primitive::Shadow(shadow) => &mut shadow.content_mask,
            Primitive::Quad(quad) => &mut quad.content_mask,
            Primitive::Path(path) => &mut path.paint.content_mask,
            Primitive::Underline(underline) => &mut underline.content_mask,
            Primitive::MonochromeSprite(sprite) => &mut sprite.content_mask,
            Primitive::SubpixelSprite(sprite) => &mut sprite.content_mask,
            Primitive::PolychromeSprite(sprite) => &mut sprite.content_mask,
            Primitive::Custom(custom) => &mut custom.content_mask,
            Primitive::Surface(surface) => &mut surface.content_mask,
            Primitive::NativeView(native_view) => &mut native_view.content_mask,
        }
    }
}

#[cfg_attr(
    all(
        any(target_os = "linux", target_os = "freebsd"),
        not(any(feature = "x11", feature = "wayland"))
    ),
    allow(dead_code)
)]
struct BatchIterator<'a> {
    shadows: &'a [Shadow],
    shadows_start: usize,
    quads: &'a [Quad],
    quads_start: usize,
    paths: &'a [PaintedPath],
    paths_start: usize,
    underlines: &'a [Underline],
    underlines_start: usize,
    monochrome_sprites: &'a [MonochromeSprite],
    monochrome_sprites_start: usize,
    subpixel_sprites: &'a [SubpixelSprite],
    subpixel_sprites_start: usize,
    polychrome_sprites: &'a [PolychromeSprite],
    polychrome_sprites_start: usize,
    customs: &'a [PaintCustom],
    customs_start: usize,
    surfaces: &'a [PaintSurface],
    surfaces_start: usize,
    native_views: &'a [PaintNativeView],
    native_views_start: usize,
}

#[cfg_attr(
    all(
        any(target_os = "linux", target_os = "freebsd"),
        not(any(feature = "x11", feature = "wayland"))
    ),
    allow(dead_code)
)]
#[inline]
fn advance_batch_end<T>(
    slice: &[T],
    start: usize,
    max_order: DrawOrder,
    order: impl Fn(&T) -> DrawOrder,
) -> usize {
    let next = start + 1;
    if next >= slice.len() || order(&slice[next]) > max_order {
        return next;
    }
    if order(&slice[slice.len() - 1]) <= max_order {
        return slice.len();
    }
    next + slice[next..].partition_point(|item| order(item) <= max_order)
}

#[cfg_attr(
    all(
        any(target_os = "linux", target_os = "freebsd"),
        not(any(feature = "x11", feature = "wayland"))
    ),
    allow(dead_code)
)]
#[inline]
fn advance_sprite_batch_end<T>(
    slice: &[T],
    start: usize,
    max_order: DrawOrder,
    texture_id: AtlasTextureId,
    order_and_texture: impl Fn(&T) -> (DrawOrder, AtlasTextureId),
) -> usize {
    let mut end = start;
    while let Some(sprite) = slice.get(end) {
        let key = order_and_texture(sprite);
        let (order, texture) = key;
        if order > max_order || texture != texture_id {
            break;
        }
        // Sprites with the same key are next to each other. Often these are all that are left.
        let is_same = |sprite: &T| order_and_texture(sprite) == key;
        if slice.last().is_some_and(is_same) {
            return slice.len();
        }
        // There can also be only a few, so don't look far ahead at first.
        let mut step = 1;
        while slice.get(end + step).is_some_and(is_same) {
            end += step;
            step *= 2;
        }
        let near = &slice[end..slice.len().min(end + step)];
        end += near.partition_point(is_same);
    }
    end
}

impl<'a> Iterator for BatchIterator<'a> {
    type Item = PrimitiveBatch;

    fn next(&mut self) -> Option<Self::Item> {
        let mut min1_key = u64::MAX;
        let mut min1_kind = PrimitiveKind::Shadow;
        let mut min2_key = u64::MAX;

        macro_rules! check_kind {
            ($slice:expr, $start:expr, $kind:expr) => {
                if let Some(item) = $slice.get($start) {
                    let key = ((item.order as u64) << 4) | ($kind as u64);
                    if key < min1_key {
                        min2_key = min1_key;
                        min1_key = key;
                        min1_kind = $kind;
                    } else if key < min2_key {
                        min2_key = key;
                    }
                }
            };
        }

        check_kind!(self.shadows, self.shadows_start, PrimitiveKind::Shadow);
        check_kind!(self.quads, self.quads_start, PrimitiveKind::Quad);
        check_kind!(self.paths, self.paths_start, PrimitiveKind::Path);
        check_kind!(
            self.underlines,
            self.underlines_start,
            PrimitiveKind::Underline
        );
        check_kind!(
            self.monochrome_sprites,
            self.monochrome_sprites_start,
            PrimitiveKind::MonochromeSprite
        );
        check_kind!(
            self.subpixel_sprites,
            self.subpixel_sprites_start,
            PrimitiveKind::SubpixelSprite
        );
        check_kind!(
            self.polychrome_sprites,
            self.polychrome_sprites_start,
            PrimitiveKind::PolychromeSprite
        );
        check_kind!(self.customs, self.customs_start, PrimitiveKind::Custom);
        check_kind!(self.surfaces, self.surfaces_start, PrimitiveKind::Surface);
        check_kind!(
            self.native_views,
            self.native_views_start,
            PrimitiveKind::NativeView
        );

        if min1_key == u64::MAX {
            return None;
        }

        let batch_kind = min1_kind;
        let max_order = if min2_key == u64::MAX {
            u32::MAX
        } else {
            let second_order = (min2_key >> 4) as u32;
            let second_kind = min2_key & 0xF;
            if (batch_kind as u64) < second_kind {
                second_order
            } else {
                second_order - 1
            }
        };

        match batch_kind {
            PrimitiveKind::Shadow => {
                let start = self.shadows_start;
                let end = advance_batch_end(self.shadows, start, max_order, |s| s.order);
                self.shadows_start = end;
                Some(PrimitiveBatch::Shadows(start..end))
            }
            PrimitiveKind::Quad => {
                let start = self.quads_start;
                let end = advance_batch_end(self.quads, start, max_order, |q| q.order);
                self.quads_start = end;
                Some(PrimitiveBatch::Quads(start..end))
            }
            PrimitiveKind::Path => {
                let start = self.paths_start;
                let end = advance_batch_end(self.paths, start, max_order, |p| p.order);
                self.paths_start = end;
                Some(PrimitiveBatch::Paths(start..end))
            }
            PrimitiveKind::Underline => {
                let start = self.underlines_start;
                let end = advance_batch_end(self.underlines, start, max_order, |u| u.order);
                self.underlines_start = end;
                Some(PrimitiveBatch::Underlines(start..end))
            }
            PrimitiveKind::MonochromeSprite => {
                let start = self.monochrome_sprites_start;
                let texture_id = self.monochrome_sprites[start].tile.texture_id;
                let end = advance_sprite_batch_end(
                    self.monochrome_sprites,
                    start,
                    max_order,
                    texture_id,
                    |s| (s.order, s.tile.texture_id),
                );
                self.monochrome_sprites_start = end;
                Some(PrimitiveBatch::MonochromeSprites {
                    texture_id,
                    range: start..end,
                })
            }
            PrimitiveKind::SubpixelSprite => {
                let start = self.subpixel_sprites_start;
                let texture_id = self.subpixel_sprites[start].tile.texture_id;
                let end = advance_sprite_batch_end(
                    self.subpixel_sprites,
                    start,
                    max_order,
                    texture_id,
                    |s| (s.order, s.tile.texture_id),
                );
                self.subpixel_sprites_start = end;
                Some(PrimitiveBatch::SubpixelSprites {
                    texture_id,
                    range: start..end,
                })
            }
            PrimitiveKind::PolychromeSprite => {
                let start = self.polychrome_sprites_start;
                let texture_id = self.polychrome_sprites[start].tile.texture_id;
                let end = advance_sprite_batch_end(
                    self.polychrome_sprites,
                    start,
                    max_order,
                    texture_id,
                    |s| (s.order, s.tile.texture_id),
                );
                self.polychrome_sprites_start = end;
                Some(PrimitiveBatch::PolychromeSprites {
                    texture_id,
                    range: start..end,
                })
            }
            PrimitiveKind::Custom => {
                let start = self.customs_start;
                let end = advance_batch_end(self.customs, start, max_order, |c| c.order);
                self.customs_start = end;
                Some(PrimitiveBatch::Customs(start..end))
            }
            PrimitiveKind::Surface => {
                let start = self.surfaces_start;
                let end = advance_batch_end(self.surfaces, start, max_order, |s| s.order);
                self.surfaces_start = end;
                Some(PrimitiveBatch::Surfaces(start..end))
            }
            PrimitiveKind::NativeView => {
                let start = self.native_views_start;
                let end = advance_batch_end(self.native_views, start, max_order, |n| n.order);
                self.native_views_start = end;
                Some(PrimitiveBatch::NativeViews(start..end))
            }
        }
    }
}

#[derive(Debug)]
#[cfg_attr(
    all(
        any(target_os = "linux", target_os = "freebsd"),
        not(any(feature = "x11", feature = "wayland"))
    ),
    allow(dead_code)
)]
#[allow(missing_docs)]
pub enum PrimitiveBatch {
    Shadows(Range<usize>),
    Quads(Range<usize>),
    Paths(Range<usize>),
    Underlines(Range<usize>),
    MonochromeSprites {
        texture_id: AtlasTextureId,
        range: Range<usize>,
    },
    #[cfg_attr(target_os = "macos", allow(dead_code))]
    SubpixelSprites {
        texture_id: AtlasTextureId,
        range: Range<usize>,
    },
    PolychromeSprites {
        texture_id: AtlasTextureId,
        range: Range<usize>,
    },
    Customs(Range<usize>),
    Surfaces(Range<usize>),
    NativeViews(Range<usize>),
}

impl PrimitiveBatch {
    #[expect(missing_docs)]
    pub fn label(&self) -> String {
        match self {
            Self::Shadows(range) => format!("shadows ({})", range.len()),
            Self::Quads(range) => format!("quads ({})", range.len()),
            Self::Paths(range) => format!("paths ({})", range.len()),
            Self::Underlines(range) => format!("underlines ({})", range.len()),
            Self::MonochromeSprites { texture_id, range } => {
                format!(
                    "monochrome sprites ({}) on atlas {}",
                    range.len(),
                    texture_id.index
                )
            }
            Self::SubpixelSprites { texture_id, range } => {
                format!(
                    "subpixel sprites ({}) on atlas {}",
                    range.len(),
                    texture_id.index
                )
            }
            Self::PolychromeSprites { texture_id, range } => {
                format!(
                    "polychrome sprites ({}) on atlas {}",
                    range.len(),
                    texture_id.index
                )
            }
            Self::Customs(range) => format!("customs ({})", range.len()),
            Self::Surfaces(range) => format!("surfaces ({})", range.len()),
            Self::NativeViews(range) => format!("native views ({})", range.len()),
        }
    }
}

#[derive(Default, Debug, Copy, Clone, PartialEq, Hash)]
#[repr(C)]
#[expect(missing_docs)]
pub struct Quad {
    pub order: DrawOrder,
    pub border_style: BorderStyle,
    pub corner_curve: CornerCurve,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub background: Background,
    pub border_color: Hsla,
    pub corner_radii: Corners<ScaledPixels>,
    pub border_widths: Edges<ScaledPixels>,
}

impl From<Quad> for Primitive {
    fn from(quad: Quad) -> Self {
        Primitive::Quad(quad)
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Hash)]
#[repr(C)]
#[expect(missing_docs)]
pub struct Underline {
    pub order: DrawOrder,
    /// The requested thickness in device pixels, before `thickness` is rounded to whole device
    /// pixels. A wavy underline's period and amplitude scale with it, so the wave keeps its
    /// logical size at every scale factor.
    pub wave_thickness: ScaledPixels,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub thickness: ScaledPixels,
    pub wavy: PaddedBool32,
}

impl From<Underline> for Primitive {
    fn from(underline: Underline) -> Self {
        Primitive::Underline(underline)
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Hash)]
#[repr(C)]
#[expect(missing_docs)]
pub struct Shadow {
    pub order: DrawOrder,
    pub blur_radius: ScaledPixels,
    pub bounds: Bounds<ScaledPixels>,
    pub corner_radii: Corners<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub shape_bounds: Bounds<ScaledPixels>,
    pub shape_corner_radii: Corners<ScaledPixels>,
    pub inset: PaddedBool32,
    pub corner_curve: CornerCurve,
    pub pad: u16, // align to 8 bytes
}

impl From<Shadow> for Primitive {
    fn from(shadow: Shadow) -> Self {
        Primitive::Shadow(shadow)
    }
}

/// The style of a border.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[repr(u16)]
pub enum BorderStyle {
    /// A solid border.
    #[default]
    Solid = 0,
    /// A dashed border.
    Dashed = 1,
}

/// The curve that rounded corners follow.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum CornerCurve {
    /// A quarter of a circle.
    #[default]
    Circular = 0,
    /// The curve that Core Animation draws for `kCACornerCurveContinuous`. It leaves the edges
    /// up to about 1.53 radii before the corner, or halfway along a side shorter than that.
    Continuous = 1,
}

impl CornerCurve {
    /// How far from the corner a curve with this radius leaves a side of this length, at most.
    pub(crate) fn reach(self, radius: ScaledPixels, side: ScaledPixels) -> ScaledPixels {
        match self {
            Self::Circular => radius,
            Self::Continuous => radius.max((radius * 1.53).min(side / 2.)),
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Hash)]
#[repr(C)]
#[expect(missing_docs)]
pub struct MonochromeSprite {
    pub order: DrawOrder,
    pub animation: SpriteAnimationId,
    pub tile: AtlasTile,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub transformation: TransformationMatrix,
}

/// Refers to an animation of the scene a sprite is inserted into.
///
/// A single `u32` so it fits the sprite's existing padding and leaves the
/// instance layout unchanged on every backend; renderers ignore it.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct SpriteAnimationId(u32);

impl SpriteAnimationId {
    /// No animation.
    pub const NONE: Self = Self(u32::MAX);
}

impl Default for SpriteAnimationId {
    fn default() -> Self {
        Self::NONE
    }
}

/// A [`TimedTransformation`] the window applies to a sprite right before
/// every present, so the scene can be presented again without being redrawn.
#[derive(Copy, Clone, Debug)]
pub(crate) struct SpriteAnimation {
    transformation: TimedTransformation,
    center: Point<Pixels>,
    scale_factor: f32,
    base_color: Hsla,
    sprite_index: usize,
}

impl SpriteAnimation {
    pub(crate) fn new(
        transformation: TimedTransformation,
        center: Point<Pixels>,
        scale_factor: f32,
    ) -> Self {
        Self {
            transformation,
            center,
            scale_factor,
            base_color: Hsla::default(),
            sprite_index: usize::MAX,
        }
    }

    fn swept_bounds(&self, bounds: Bounds<ScaledPixels>) -> Bounds<ScaledPixels> {
        self.transformation
            .swept_bounds(bounds, self.center, self.scale_factor)
    }
}

impl From<MonochromeSprite> for Primitive {
    fn from(sprite: MonochromeSprite) -> Self {
        Primitive::MonochromeSprite(sprite)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Hash)]
#[repr(C)]
#[expect(missing_docs)]
pub struct SubpixelSprite {
    pub order: DrawOrder,
    pub pad: u32, // align to 8 bytes
    pub tile: AtlasTile,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub transformation: TransformationMatrix,
}

impl From<SubpixelSprite> for Primitive {
    fn from(sprite: SubpixelSprite) -> Self {
        Primitive::SubpixelSprite(sprite)
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
#[repr(C)]
#[expect(missing_docs)]
pub struct PolychromeSprite {
    pub order: DrawOrder,
    pub corner_curve: CornerCurve,
    #[doc = "Reserved. Initialize to zero for straight alpha and use `with_premultiplied_alpha` to opt in."]
    pub pad: u16,
    pub tile: AtlasTile,
    pub grayscale: PaddedBool32,
    pub opacity: f32,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub corner_radii: Corners<ScaledPixels>,
}

impl PolychromeSprite {
    #[doc = "Filter premultiplied BGRA texels before converting the sample to straight alpha."]
    pub fn with_premultiplied_alpha(mut self) -> Self {
        self.pad = 1;
        self
    }
}

impl Hash for PolychromeSprite {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let Self {
            order,
            corner_curve,
            pad,
            tile,
            grayscale,
            opacity,
            bounds,
            content_mask,
            corner_radii,
        } = self;
        order.hash(state);
        corner_curve.hash(state);
        pad.hash(state);
        tile.hash(state);
        grayscale.hash(state);
        canonical_float_bits(*opacity).hash(state);
        bounds.hash(state);
        content_mask.hash(state);
        corner_radii.hash(state);
    }
}

impl From<PolychromeSprite> for Primitive {
    fn from(sprite: PolychromeSprite) -> Self {
        Primitive::PolychromeSprite(sprite)
    }
}

#[derive(Clone, Copy)]
#[allow(missing_docs)]
pub struct CustomPass<'a> {
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub source: &'static str,
    pub vertex: &'static str,
    pub fragment: &'static str,
    pub uniforms: &'a [f32],
    pub vertices: &'a [f32],
    pub vertex_count: u32,
}

#[derive(Clone)]
#[allow(missing_docs)]
pub struct PaintCustom {
    pub order: DrawOrder,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub reads_target: bool,
    pub data: Rc<dyn std::any::Any>,
}

#[allow(missing_docs)]
impl PaintCustom {
    /// The primitive that runs `effect`, drawing inside `clip`.
    pub fn backdrop_effect(effect: Rc<BackdropEffect>, clip: ContentMask<ScaledPixels>) -> Self {
        let bounds = effect.bounds;
        Self {
            order: 0,
            bounds,
            // What the effect may read, so that nothing under it is culled.
            content_mask: ContentMask { bounds },
            reads_target: true,
            data: Rc::new(PlacedEffect { effect, clip }),
        }
    }

    /// The backdrop effect that this primitive stands for, if it is one.
    pub fn effect(&self) -> Option<&PlacedEffect> {
        self.data.downcast_ref()
    }

    /// Narrows where an effect may draw, and leaves what it may read. Returns
    /// whether it can still draw, or `None` if this isn't an effect.
    fn clip_effect(&mut self, clip: Bounds<ScaledPixels>) -> Option<bool> {
        let placed = self.effect()?;
        let clip = ContentMask {
            bounds: placed.clip.bounds.intersect(&clip),
        };
        let effect = placed.effect.clone();
        let visible = !effect.bounds.intersect(&clip.bounds).is_empty();
        self.data = Rc::new(PlacedEffect { effect, clip });
        Some(visible)
    }

    pub fn scissor(&self, width: u32, height: u32) -> Option<[u32; 4]> {
        let clip = self.bounds.intersect(&self.content_mask.bounds);
        let x = clip.origin.x.0.round() as u32;
        let y = clip.origin.y.0.round() as u32;
        let right = (clip.right().0.round() as u32).min(width);
        let bottom = (clip.bottom().0.round() as u32).min(height);
        (x < right && y < bottom).then(|| [x, y, right - x, bottom - y])
    }
}

impl From<PaintCustom> for Primitive {
    fn from(custom: PaintCustom) -> Self {
        Primitive::Custom(custom)
    }
}

#[derive(Clone, Debug)]
#[allow(missing_docs)]
pub struct PaintSurface {
    pub order: DrawOrder,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    pub image_buffer: objc2_core_foundation::CFRetained<objc2_core_video::CVPixelBuffer>,
}

impl From<PaintSurface> for Primitive {
    fn from(surface: PaintSurface) -> Self {
        Primitive::Surface(surface)
    }
}

/// Identifies a [`crate::Hitbox`] within its window.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct HitboxId(u64);

impl HitboxId {
    pub(crate) const FIRST: Self = Self(0);

    pub(crate) fn next(self) -> Self {
        Self(self.0.wrapping_add(1))
    }

    /// Puts half of the hash of the element IDs around the hitbox above its number.
    pub(crate) fn with_path(self, path: crate::element::PathHash) -> Self {
        Self((u64::from(path.lower_half()) << 32) | (self.0 & u64::from(u32::MAX)))
    }

    pub(crate) fn has_path_of(self, other: Self) -> bool {
        self.0 >> 32 == other.0 >> 32
    }

    /// A placeholder for tests where the identity of the hitbox does not matter.
    #[cfg(any(test, feature = "test-support"))]
    pub const fn placeholder() -> Self {
        Self::FIRST
    }
}

/// Identifies a [`crate::NativeView`] within its window.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct NativeViewId(u64);

impl NativeViewId {
    pub(crate) const FIRST: Self = Self(0);

    pub(crate) fn next(self) -> Self {
        Self(self.0 + 1)
    }

    /// Makes an ID for a test that needs one without a window to attach a view to.
    #[cfg(any(test, feature = "test-support"))]
    pub fn for_test(id: u64) -> Self {
        Self(id)
    }
}

/// A platform view can only appear once. Keep the first visible paint and its
/// hitbox before layer traversal or sorting can change the order of the draws.
#[derive(Default)]
struct PaintedNativeViews {
    inline: heapless::Vec<NativeViewId, 4>,
    overflow: FxHashSet<NativeViewId>,
}

impl PaintedNativeViews {
    fn insert(&mut self, id: NativeViewId) -> bool {
        if self.inline.contains(&id) {
            return false;
        }
        match self.inline.push(id) {
            Ok(()) => true,
            Err(id) => self.overflow.insert(id),
        }
    }

    fn clear(&mut self, retention: &mut BufferRetention) {
        self.inline.clear();
        let used = self.overflow.len();
        self.overflow.clear();
        shrink_set(&mut self.overflow, retention, used);
    }
}

/// Where a platform view shows through the scene.
///
/// The view sits beneath the window's rendered content, so the renderer
/// erases everything painted earlier within these bounds, and everything
/// painted later covers the view. The view is therefore treated as opaque.
#[derive(Clone, Copy, Debug)]
pub struct PaintNativeView {
    /// The view's position among the scene's other primitives.
    pub order: DrawOrder,
    /// The view these bounds belong to.
    pub id: NativeViewId,
    /// The hitbox that decides whether a mouse position reaches the view.
    pub hitbox_id: HitboxId,
    /// Where the view is laid out, before clipping.
    pub bounds: Bounds<ScaledPixels>,
    /// The clip applied to the view.
    pub content_mask: ContentMask<ScaledPixels>,
    /// The color to show where the view has not caught up with these bounds,
    /// or a transparent color for none.
    pub background: Hsla,
}

impl From<PaintNativeView> for Primitive {
    fn from(native_view: PaintNativeView) -> Self {
        Primitive::NativeView(native_view)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Hash)]
#[repr(C)]
#[expect(missing_docs)]
pub struct PathPaint {
    /// The path's bounds, in device pixels.
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Background,
    pub even_odd: PaddedBool32,
    pub pad: u32, // align to 8 bytes
}

#[derive(Clone, Debug, PartialEq)]
#[expect(missing_docs)]
pub struct PaintedPath {
    order: DrawOrder,
    bounds: Bounds<ScaledPixels>,
    tiles: Arc<PathTiles>,
    paint: PathPaint,
}

#[expect(missing_docs)]
impl PaintedPath {
    /// Bins `path` into tiles, to be filled with `color` within `content_mask`.
    pub fn new(
        path: Path,
        scale_factor: f32,
        content_mask: ContentMask<Pixels>,
        color: Background,
    ) -> Self {
        Self::scaled(path, scale_factor, content_mask.scale(scale_factor), color)
    }

    /// Like [`Self::new`], with a `content_mask` already in device pixels.
    pub(crate) fn scaled(
        path: Path,
        scale_factor: f32,
        content_mask: ContentMask<ScaledPixels>,
        color: Background,
    ) -> Self {
        let tiles = path.visible_tiles(scale_factor, content_mask.bounds);
        let paint = PathPaint {
            bounds: tiles.bounds(),
            content_mask,
            color,
            even_odd: path.even_odd().into(),
            pad: 0,
        };
        Self {
            order: 0,
            bounds: tiles.painted_bounds(),
            tiles,
            paint,
        }
    }

    pub fn bounds(&self) -> Bounds<ScaledPixels> {
        self.bounds
    }

    pub fn content_mask(&self) -> &ContentMask<ScaledPixels> {
        &self.paint.content_mask
    }

    pub fn tile_count(&self) -> usize {
        self.tiles.tiles().len()
    }

    pub fn paint(&self) -> &PathPaint {
        &self.paint
    }

    /// The tiles to fill. Each lists some of [`Self::curves`], but its paint index means nothing.
    pub fn tiles(&self) -> &[PathTile] {
        self.tiles.tiles()
    }

    pub fn curves(&self) -> &[PathCurve] {
        self.tiles.curves()
    }

    pub fn append_to(
        &self,
        paints: &mut Vec<PathPaint>,
        curves: &mut Vec<PathCurve>,
        tiles: &mut Vec<PathTile>,
    ) {
        let paint_index = paints.len() as u32;
        let curve_start = curves.len() as u32;
        paints.push(self.paint);
        curves.extend_from_slice(self.tiles.curves());
        tiles.extend(self.tiles.tiles().iter().map(|tile| PathTile {
            paint: paint_index,
            curve_start: curve_start + tile.curve_start,
            ..*tile
        }));
    }
}

impl From<PaintedPath> for Primitive {
    fn from(path: PaintedPath) -> Self {
        Primitive::Path(path)
    }
}

const MAX_OCCLUDERS: usize = 8;

#[derive(Copy, Clone, Debug)]
struct Occluder {
    quad_index: usize,
    order: DrawOrder,
    left: f32,
    top: f32,
    right: f32,
    bottom: f32,
    area: f32,
}

impl Occluder {
    #[inline]
    fn contains(&self, other: &Self) -> bool {
        other.left >= self.left
            && other.top >= self.top
            && other.right <= self.right
            && other.bottom <= self.bottom
    }

    #[inline]
    fn from_quad(quad_index: usize, quad: &Quad) -> Option<Self> {
        // Reject quads too small to reach 64 px after clipping and the 1 px AA inset
        // before touching style fields or computing the clipped rectangle.
        if !(quad.bounds.size.width.0 >= 65.5 && quad.bounds.size.height.0 >= 65.5) {
            return None;
        }
        if quad.background.tag != crate::color::BackgroundTag::Solid
            || quad.background.solid.a < 1.0
        {
            return None;
        }
        let border = quad.border_widths;
        if ![border.top, border.right, border.bottom, border.left]
            .into_iter()
            .all(|width| width.0.is_finite() && width.0 >= 0.)
        {
            return None;
        }
        // Intersect with content_mask and inset by 1 px so subpixel / AA edge pixels are never culled.
        let corners = quad.corner_radii;
        let radius = corners
            .top_left
            .max(corners.top_right)
            .max(corners.bottom_left)
            .max(corners.bottom_right);
        let bounds = quad.bounds;
        let long_side = bounds.size.width.max(bounds.size.height);
        let reach = quad.corner_curve.reach(radius, long_side).as_f32().max(0.);
        let (inset_x, inset_y) = if bounds.size.width >= bounds.size.height {
            (reach, 0.)
        } else {
            (0., reach)
        };
        let mask = quad.content_mask.bounds;
        let left = (bounds.left().0 + inset_x.max(border.left.0)).max(mask.left().0) + 1.;
        let top = (bounds.top().0 + inset_y.max(border.top.0)).max(mask.top().0) + 1.;
        let right = (bounds.right().0 - inset_x.max(border.right.0)).min(mask.right().0) - 1.;
        let bottom = (bounds.bottom().0 - inset_y.max(border.bottom.0)).min(mask.bottom().0) - 1.;
        let width = right - left;
        let height = bottom - top;
        // Skip tiny occluders so dense text scenes with many row fills avoid scanning them.
        if !(width >= 64.0 && height >= 64.0) {
            return None;
        }
        Some(Self {
            quad_index,
            order: quad.order,
            left,
            top,
            right,
            bottom,
            area: width * height,
        })
    }
}

#[inline]
fn cull_copy_by_order<T: Copy>(
    items: &mut Vec<T>,
    occluders: &[Occluder],
    prefix_unions: &[(f32, f32, f32, f32)],
    allow_equal_order: bool,
    order_of: impl Fn(&T) -> DrawOrder,
    bounds_of: impl Fn(&T) -> Option<Bounds<ScaledPixels>>,
    mask_of: impl Fn(&T) -> &ContentMask<ScaledPixels>,
) -> usize {
    let max_order = occluders[0].order;
    let limit = if allow_equal_order {
        prefix_len_le(items, max_order, &order_of)
    } else {
        prefix_len_lt(items, max_order, &order_of)
    };
    if limit == 0 {
        return 0;
    }
    if occluders.len() == 1 {
        let occ = occluders[0];
        return cull_copy_prefix(items, limit, |_, item| {
            let Some(bounds) = bounds_of(item) else {
                return false;
            };
            is_occluded_by_single(&occ, bounds, mask_of(item))
        });
    }
    let mut active_len = occluders.len();
    let mut active_union = prefix_unions[active_len - 1];
    let mut last_order = occluders[active_len - 1].order;
    cull_copy_prefix(items, limit, |_, item| {
        let Some(bounds) = bounds_of(item) else {
            return false;
        };
        let order = order_of(item);
        let past_last = if allow_equal_order {
            order > last_order
        } else {
            order >= last_order
        };
        if past_last && active_len > 1 {
            while active_len > 1
                && (occluders[active_len - 1].order < order
                    || (!allow_equal_order && occluders[active_len - 1].order == order))
            {
                active_len -= 1;
            }
            active_union = prefix_unions[active_len - 1];
            last_order = occluders[active_len - 1].order;
        }
        is_occluded_by_active(
            &occluders[..active_len],
            active_union,
            bounds,
            mask_of(item),
        )
    })
}

#[inline]
fn prefix_len_lt<T>(items: &[T], max_order: DrawOrder, order: impl Fn(&T) -> DrawOrder) -> usize {
    if items.first().is_none_or(|item| order(item) >= max_order) {
        0
    } else if order(items.last().unwrap()) < max_order {
        items.len()
    } else {
        items.partition_point(|item| order(item) < max_order)
    }
}

#[inline]
fn prefix_len_le<T>(items: &[T], max_order: DrawOrder, order: impl Fn(&T) -> DrawOrder) -> usize {
    if items.first().is_none_or(|item| order(item) > max_order) {
        0
    } else if order(items.last().unwrap()) <= max_order {
        items.len()
    } else {
        items.partition_point(|item| order(item) <= max_order)
    }
}

#[inline]
fn cull_copy_prefix<T: Copy>(
    items: &mut Vec<T>,
    limit: usize,
    mut should_cull: impl FnMut(usize, &T) -> bool,
) -> usize {
    let prefix = &mut items[..limit];
    let mut write = 0usize;
    for read in 0..prefix.len() {
        if !should_cull(read, &prefix[read]) {
            if write != read {
                prefix[write] = prefix[read];
            }
            write += 1;
        }
    }
    let removed = limit - write;
    if removed > 0 {
        let len = items.len();
        items.copy_within(limit..len, write);
        items.truncate(len - removed);
    }
    removed
}

fn cull_prefix_drop<T>(
    items: &mut Vec<T>,
    limit: usize,
    mut should_cull: impl FnMut(&T) -> bool,
) -> usize {
    let prefix = &mut items[..limit];
    let mut write = 0usize;
    for read in 0..prefix.len() {
        if !should_cull(&prefix[read]) {
            if write != read {
                prefix.swap(write, read);
            }
            write += 1;
        }
    }
    let removed = limit - write;
    if removed > 0 {
        items.drain(write..limit);
    }
    removed
}

#[inline(always)]
fn clipped_rect(
    bounds: Bounds<ScaledPixels>,
    content_mask: &ContentMask<ScaledPixels>,
) -> Option<(f32, f32, f32, f32)> {
    let left = bounds.origin.x.0.max(content_mask.bounds.origin.x.0);
    let top = bounds.origin.y.0.max(content_mask.bounds.origin.y.0);
    let right = (bounds.origin.x.0 + bounds.size.width.0)
        .min(content_mask.bounds.origin.x.0 + content_mask.bounds.size.width.0);
    let bottom = (bounds.origin.y.0 + bounds.size.height.0)
        .min(content_mask.bounds.origin.y.0 + content_mask.bounds.size.height.0);
    (right > left && bottom > top).then_some((left, top, right, bottom))
}

#[inline(always)]
fn is_occluded_by_single(
    occ: &Occluder,
    bounds: Bounds<ScaledPixels>,
    content_mask: &ContentMask<ScaledPixels>,
) -> bool {
    let Some((left, top, right, bottom)) = clipped_rect(bounds, content_mask) else {
        return true;
    };
    left >= occ.left && top >= occ.top && right <= occ.right && bottom <= occ.bottom
}

#[inline(always)]
fn is_occluded_by_active(
    active: &[Occluder],
    union: (f32, f32, f32, f32),
    bounds: Bounds<ScaledPixels>,
    content_mask: &ContentMask<ScaledPixels>,
) -> bool {
    let Some((left, top, right, bottom)) = clipped_rect(bounds, content_mask) else {
        return true;
    };
    if left < union.0 || top < union.1 || right > union.2 || bottom > union.3 {
        return false;
    }
    if active.len() == 1 {
        return true;
    }
    for occ in active {
        if left >= occ.left && top >= occ.top && right <= occ.right && bottom <= occ.bottom {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buffer_retention::{MAX_IDLE_BUFFER_BYTES, SHRINK_FRAMES};

    fn square(x: f32) -> Bounds<ScaledPixels> {
        Bounds {
            origin: point(ScaledPixels(x), ScaledPixels(0.)),
            size: size(ScaledPixels(10.), ScaledPixels(10.)),
        }
    }

    fn quad(x: f32) -> Quad {
        Quad {
            bounds: square(x),
            content_mask: ContentMask { bounds: square(x) },
            ..Default::default()
        }
    }

    fn underline(x: f32) -> Underline {
        Underline {
            order: 0,
            wave_thickness: ScaledPixels(1.),
            bounds: square(x),
            content_mask: ContentMask { bounds: square(x) },
            color: Hsla::default(),
            thickness: ScaledPixels(1.),
            wavy: false.into(),
        }
    }

    #[test]
    fn counts_finished_instances_not_layer_commands_or_batches() {
        let mut scene = Scene::default();
        scene.push_layer();
        scene.insert_primitive(quad(0.));
        scene.insert_primitive(quad(100.));
        scene.insert_primitive(underline(200.));
        scene.pop_layer();
        scene.finish();
        let counts = scene.primitive_counts();
        assert_eq!(counts.quads, 2);
        assert_eq!(counts.underlines, 1);
        assert_eq!(counts.total(), 3);
        scene.clear();
        assert_eq!(scene.primitive_counts().total(), 0);
    }

    fn batch_labels(scene: &mut Scene) -> Vec<String> {
        scene.finish();
        scene.batches().map(|batch| batch.label()).collect()
    }

    fn draw_orders(scene: &Scene) -> [Vec<DrawOrder>; 3] {
        [
            scene.quads.iter().map(|quad| quad.order).collect(),
            scene
                .underlines
                .iter()
                .map(|underline| underline.order)
                .collect(),
            scene.native_views.iter().map(|view| view.order).collect(),
        ]
    }

    #[test]
    fn a_native_view_in_a_layer_is_covered_by_what_the_layer_paints_after_it() {
        let mut scene = Scene::default();
        scene.push_layer();
        scene.insert_primitive(quad(0.));
        scene.insert_primitive(PaintNativeView {
            order: 0,
            id: NativeViewId::for_test(1),
            hitbox_id: HitboxId::placeholder(),
            bounds: square(0.),
            content_mask: ContentMask { bounds: square(0.) },
            background: Hsla::default(),
        });
        scene.insert_primitive(quad(0.));
        // A quad beside the view shares nothing with it, so it isn't held back.
        scene.insert_primitive(quad(20.));
        scene.pop_layer();
        assert_eq!(
            batch_labels(&mut scene),
            ["quads (1)", "native views (1)", "quads (2)"]
        );
    }

    #[test]
    fn replayed_native_view_keeps_only_the_first_visible_paint() {
        let view = |x| PaintNativeView {
            order: 0,
            id: NativeViewId::for_test(1),
            hitbox_id: HitboxId::placeholder(),
            bounds: square(x),
            content_mask: ContentMask { bounds: square(x) },
            background: Hsla::default(),
        };
        for recording in [false, true] {
            let mut scene = Scene::default();
            scene.set_composite_recording(recording);
            scene.insert_primitive(PaintNativeView {
                content_mask: ContentMask {
                    bounds: square(90.),
                },
                ..view(0.)
            });
            let mut operations: PaintOperations = PaintOperations::default();
            operations.push_layer();
            operations.push_layer();
            operations.push_primitive(view(20.).into());
            operations.pop_layer(None);
            operations.push_primitive(view(40.).into());
            operations.pop_layer(None);
            scene.replay_operations(&operations, &mut |_, _| unreachable!());
            scene.finish();
            assert_eq!(scene.native_views.len(), 1);
            assert_eq!(scene.native_views[0].bounds, square(20.));

            scene.clear();
            scene.insert_primitive(view(60.));
            scene.finish();
            assert_eq!(scene.native_views.len(), 1);
            assert_eq!(scene.native_views[0].bounds, square(60.));
        }
    }

    #[test]
    fn repeated_native_views_are_filtered_across_inline_and_overflow_ids() {
        let mut scene = Scene::default();
        for _ in 0..2 {
            for offset in [0., 500.] {
                for id in 0..12 {
                    let bounds = square(offset + id as f32 * 20.);
                    scene.insert_primitive(PaintNativeView {
                        order: 0,
                        id: NativeViewId::for_test(id),
                        hitbox_id: HitboxId(id),
                        bounds,
                        content_mask: ContentMask { bounds },
                        background: Hsla::default(),
                    });
                }
            }
            scene.finish();
            assert_eq!(scene.native_views.len(), 12);
            for view in &scene.native_views {
                assert_eq!(view.bounds, square(view.id.0 as f32 * 20.));
            }
            scene.clear();
        }
    }

    #[test]
    fn a_native_view_painted_twice_is_kept_where_it_was_painted_first() {
        let native_view = |hitbox_id: HitboxId, x: f32| PaintNativeView {
            order: 0,
            id: NativeViewId::for_test(1),
            hitbox_id,
            bounds: square(x),
            content_mask: ContentMask { bounds: square(x) },
            background: Hsla::default(),
        };
        let first_hitbox = HitboxId::placeholder();
        let second_hitbox = first_hitbox.next();
        let mut scene = Scene::default();
        // The quad can't be drawn with the underline it covers, so the first
        // occurrence, painted over both, is drawn after the second, which
        // overlaps nothing.
        scene.insert_primitive(underline(0.));
        scene.insert_primitive(quad(0.));
        scene.insert_primitive(native_view(first_hitbox, 0.));
        scene.insert_primitive(native_view(second_hitbox, 20.));
        scene.finish();

        let shown = scene
            .native_views
            .iter()
            .map(|native_view| native_view.bounds)
            .collect::<Vec<_>>();
        assert_eq!(shown, [square(0.)]);
    }

    #[test]
    fn text_layer_bounds_only_include_its_visible_glyphs_after_transform() {
        let mut scene = Scene::default();
        for _ in 0..2 {
            scene.clear();
            scene.push_layer();
            scene.push_layer();
            scene.insert_primitive(quad(160.));
            scene.pop_layer();
            scene.insert_primitive(make_mono_at(-20., 0., 0));
            let mut first = make_mono_at(10., 0., 0);
            first.content_mask.bounds = square(12.);
            scene.insert_primitive(first);
            let mut last = make_mono_at(20., 0., 0);
            last.transformation.translation = [6., 0.];
            scene.insert_primitive(last);
            let layer = &scene.layers[0];
            assert_eq!(
                layer.bounds.origin,
                point(ScaledPixels(12.), ScaledPixels(0.))
            );
            assert_eq!(layer.bounds.size, size(ScaledPixels(22.), ScaledPixels(8.)));
            scene.pop_layer();
            scene.insert_primitive(quad(32.));
            scene.finish();
            assert_eq!(scene.monochrome_sprites.len(), 2);
            assert_eq!(scene.culled_primitives(), 1);
            let after = scene
                .quads
                .iter()
                .find(|q| q.bounds == square(32.))
                .unwrap();
            assert!(after.order > scene.monochrome_sprites[1].order);
        }
    }

    #[test]
    fn layers_are_drawn_in_paint_order() {
        // A quad painted after a layer goes above it.
        let mut scene = Scene::default();
        scene.insert_primitive(quad(0.));
        scene.push_layer();
        scene.insert_primitive(underline(0.));
        scene.insert_primitive(underline(5.));
        scene.pop_layer();
        scene.insert_primitive(quad(5.));
        assert_eq!(
            batch_labels(&mut scene),
            ["quads (1)", "underlines (2)", "quads (1)"]
        );

        // A layer goes above the layer painted before it.
        let mut scene = Scene::default();
        scene.push_layer();
        scene.insert_primitive(underline(0.));
        scene.pop_layer();
        scene.push_layer();
        scene.insert_primitive(quad(5.));
        scene.pop_layer();
        assert_eq!(batch_labels(&mut scene), ["underlines (1)", "quads (1)"]);
    }

    #[test]
    fn a_single_item_out_of_order_is_sorted() {
        let sorted: Vec<(u32, u32)> = (0..40).map(|i| (i / 8, i / 4 % 2)).collect();
        for from in 0..sorted.len() {
            for to in 0..sorted.len() {
                let mut items = sorted.clone();
                let item = items.remove(from);
                items.insert(to, item);
                sort_in_place(&mut items, &mut Default::default(), |item| *item);
                assert_eq!(items, sorted, "{from} moved to {to}");
            }
        }
    }

    #[test]
    fn nested_layers_are_drawn_above_their_parents() {
        // A layer has one draw order, so what it paints after a nested layer
        // still goes below that layer.
        let mut scene = Scene::default();
        scene.push_layer();
        scene.insert_primitive(underline(0.));
        scene.push_layer();
        scene.insert_primitive(quad(5.));
        scene.pop_layer();
        scene.insert_primitive(underline(5.));
        scene.pop_layer();
        assert_eq!(batch_labels(&mut scene), ["underlines (2)", "quads (1)"]);

        // The same holds when the nested layer shares its parent's order.
        let mut scene = Scene::default();
        scene.push_layer();
        scene.insert_primitive(quad(0.));
        scene.push_layer();
        scene.insert_primitive(quad(5.));
        scene.pop_layer();
        scene.insert_primitive(quad(8.));
        scene.pop_layer();
        assert_eq!(batch_labels(&mut scene), ["quads (3)"]);
        assert_eq!(
            scene
                .quads
                .iter()
                .map(|quad| quad.bounds)
                .collect::<Vec<_>>(),
            [square(0.), square(8.), square(5.)]
        );

        // A layer goes above the layers nested in the layer before it.
        let mut scene = Scene::default();
        scene.push_layer();
        scene.push_layer();
        scene.insert_primitive(underline(0.));
        scene.pop_layer();
        scene.pop_layer();
        scene.push_layer();
        scene.insert_primitive(quad(5.));
        scene.pop_layer();
        assert_eq!(batch_labels(&mut scene), ["underlines (1)", "quads (1)"]);
    }

    #[test]
    fn layers_skip_whole_subtrees_and_resume_between_siblings() {
        let mut scene = Scene::default();
        scene.push_layer();
        scene.insert_primitive(quad(0.));
        scene.push_layer();
        scene.push_layer();
        scene.insert_primitive(quad(1.));
        scene.pop_layer();
        scene.pop_layer();
        scene.insert_primitive(quad(2.));
        scene.push_layer();
        scene.insert_primitive(quad(3.));
        scene.pop_layer();
        scene.insert_primitive(quad(4.));
        scene.pop_layer();

        assert_eq!(batch_labels(&mut scene), ["quads (5)"]);
        assert_eq!(scene.culled_layers(), 1);
        assert_eq!(
            scene.quads.iter().map(|q| q.bounds).collect::<Vec<_>>(),
            [square(0.), square(2.), square(4.), square(1.), square(3.)]
        );
    }

    #[test]
    fn replaying_nested_sprite_runs_preserves_parent_and_sibling_order() {
        let mut recorded = PaintOperations::default();
        let mut direct = Scene::default();
        let begin = |scene: &mut Scene| {
            scene.push_layer();
            scene.insert_primitive(quad(0.));
            scene.push_layer();
            scene.insert_primitive(underline(2.));
        };
        let end = |scene: &mut Scene| {
            scene.insert_primitive(quad(4.));
            scene.pop_layer();
            scene.insert_primitive(underline(5.));
            scene.pop_layer();
            scene.insert_primitive(quad(6.));
        };
        begin(&mut direct);
        for x in [0., 4., 20.] {
            let mut layer = recorded.push_layer();
            direct.push_layer();
            let mut first = make_mono_at(x, 0., 1);
            first.content_mask.bounds = square(x + 2.);
            let mut subpixel = SubpixelSprite {
                order: 0,
                pad: 0,
                tile: first.tile,
                bounds: first.bounds,
                content_mask: first.content_mask,
                color: first.color,
                transformation: first.transformation,
            };
            subpixel.tile.texture_id.kind = crate::AtlasTextureKind::Subpixel;
            for primitive in [
                Primitive::from(first),
                make_mono_at(x + 3., 0., 0).into(),
                quad(x).into(),
                subpixel.into(),
            ] {
                layer.record_primitive(&primitive, primitive.clipped_bounds());
                direct.insert_primitive(primitive.clone());
                recorded.push_primitive(primitive);
            }
            direct.pop_layer();
            recorded.pop_layer(Some(layer));
            let empty = recorded.push_layer();
            recorded.pop_layer(Some(empty));
            direct.push_layer();
            direct.pop_layer();
        }
        end(&mut direct);
        let expected = batch_labels(&mut direct);
        let mut replayed = Scene::default();
        for _ in 0..2 {
            replayed.clear();
            begin(&mut replayed);
            replayed.replay_operations(&recorded, &mut |_, _: ()| unreachable!());
            end(&mut replayed);
            assert_eq!(batch_labels(&mut replayed), expected);
            assert_eq!(replayed.culled_layers(), direct.culled_layers());
            assert_eq!(replayed.quads, direct.quads);
            assert_eq!(replayed.underlines, direct.underlines);
            assert_eq!(replayed.monochrome_sprites, direct.monochrome_sprites);
            assert_eq!(replayed.subpixel_sprites, direct.subpixel_sprites);
        }
    }

    #[test]
    fn replayed_layers_preserve_batching_across_frames() {
        let native_view = PaintNativeView {
            order: 0,
            id: NativeViewId::for_test(1),
            hitbox_id: HitboxId::placeholder(),
            bounds: square(0.),
            content_mask: ContentMask { bounds: square(0.) },
            background: Hsla::default(),
        };

        let mut direct = Scene::default();
        direct.insert_primitive(quad(0.));
        // Flat layer (fast path on replay).
        direct.push_layer();
        direct.insert_primitive(underline(0.));
        direct.insert_primitive(underline(5.));
        direct.pop_layer();
        // Empty layer.
        direct.push_layer();
        direct.pop_layer();
        // Nested layer (fallback path on replay).
        direct.push_layer();
        direct.insert_primitive(underline(0.));
        direct.push_layer();
        direct.insert_primitive(quad(5.));
        direct.pop_layer();
        direct.insert_primitive(underline(5.));
        direct.pop_layer();
        // Layer with a native view (fallback path on replay).
        direct.push_layer();
        direct.insert_primitive(quad(0.));
        direct.insert_primitive(native_view);
        direct.insert_primitive(quad(0.));
        direct.pop_layer();

        let mut operations: PaintOperations = PaintOperations::default();
        let mut open_layers: Vec<OpenLayer> = Vec::new();
        let push_layer = |ops: &mut PaintOperations, layers: &mut Vec<OpenLayer>| {
            if let Some(outer) = layers.last_mut() {
                outer.invalidate();
            }
            layers.push(ops.push_layer());
        };
        let push_primitive =
            |ops: &mut PaintOperations, layers: &mut Vec<OpenLayer>, primitive: Primitive| {
                let clipped = primitive.clipped_bounds();
                if let Some(layer) = layers.last_mut() {
                    layer.record_primitive(&primitive, clipped);
                }
                ops.push_primitive(primitive);
            };
        let pop_layer = |ops: &mut PaintOperations, layers: &mut Vec<OpenLayer>| {
            ops.pop_layer(layers.pop());
        };

        push_primitive(&mut operations, &mut open_layers, quad(0.).into());
        // Flat layer (collapsed into FlatLayer header).
        push_layer(&mut operations, &mut open_layers);
        push_primitive(&mut operations, &mut open_layers, underline(0.).into());
        push_primitive(&mut operations, &mut open_layers, underline(5.).into());
        pop_layer(&mut operations, &mut open_layers);
        assert!(matches!(
            operations.operations[1],
            PaintOperation::FlatLayer(_)
        ));
        // Empty layer (collapsed into empty FlatLayer header).
        push_layer(&mut operations, &mut open_layers);
        pop_layer(&mut operations, &mut open_layers);
        // Nested layer (stays StartLayer).
        push_layer(&mut operations, &mut open_layers);
        push_primitive(&mut operations, &mut open_layers, underline(0.).into());
        push_layer(&mut operations, &mut open_layers);
        push_primitive(&mut operations, &mut open_layers, quad(5.).into());
        pop_layer(&mut operations, &mut open_layers);
        push_primitive(&mut operations, &mut open_layers, underline(5.).into());
        pop_layer(&mut operations, &mut open_layers);
        // Layer with a native view (stays StartLayer).
        push_layer(&mut operations, &mut open_layers);
        push_primitive(&mut operations, &mut open_layers, quad(0.).into());
        push_primitive(&mut operations, &mut open_layers, native_view.into());
        push_primitive(&mut operations, &mut open_layers, quad(0.).into());
        pop_layer(&mut operations, &mut open_layers);

        let expected = batch_labels(&mut direct);

        // Replay twice in a row to verify repeated replays preserve batching.
        for _ in 0..2 {
            let mut replayed = Scene::default();
            replayed.replay_operations(&operations, &mut |_, _| {});
            assert_eq!(batch_labels(&mut replayed), expected);
            assert_eq!(draw_orders(&replayed), draw_orders(&direct));
        }

        // Replaying a flat layer inside an already-open layer falls back cleanly.
        let mut nested = Scene::default();
        nested.push_layer();
        nested.replay_operations(&operations, &mut |_, _| {});
        nested.pop_layer();
        nested.finish();
        assert_eq!(nested.quads.len(), direct.quads.len());
        assert_eq!(nested.underlines.len(), direct.underlines.len());
        assert_eq!(nested.native_views.len(), direct.native_views.len());
    }

    #[gpui::test]
    fn views_report_culled_primitives_and_custom_passes(cx: &mut crate::TestAppContext) {
        use crate::{AppContext as _, IntoElement, Styled as _, px};

        struct Culled;
        impl crate::Render for Culled {
            fn render(
                &mut self,
                _: &mut crate::Window,
                _: &mut crate::Context<Self>,
            ) -> impl IntoElement {
                crate::canvas(
                    |_, _, _| {},
                    |_, _, window, _| {
                        window.paint_layer(|window| {
                            window.paint_quad(crate::fill(
                                Bounds::new(point(px(-100.), px(0.)), size(px(10.), px(10.))),
                                crate::red(),
                            ));
                        });
                    },
                )
                .size_full()
            }
        }

        let window = cx.add_window(|_, _| Culled);
        cx.update_window(window.into(), |_, window, cx| {
            window.refresh();
            window.draw(cx).clear(cx);
            let scene = &mut window.rendered_frame.scene;
            assert_eq!(scene.culled_primitives(), 1);
            assert_eq!(scene.culled_layers(), 1);

            let before = scene.len();
            let bounds = square(0.);
            scene.insert_primitive(PaintCustom {
                order: 0,
                bounds,
                content_mask: ContentMask { bounds },
                reads_target: false,
                data: Rc::new(()),
            });
            assert_eq!(scene.len(), before + 1);
            assert_eq!(scene.primitive_counts().customs, 1);
        })
        .unwrap();
    }

    #[test]
    fn fully_clipped_nested_layers_are_culled_without_disturbing_draw_order() {
        use crate::px;
        let mut scene = Scene::default();
        let mut reference = Scene::default();

        for i in 0..100 {
            scene.push_layer();
            let hidden = i % 2 == 0;
            let bounds = Bounds {
                origin: point(px(if hidden { 2500. } else { i as f32 }), px(0.)),
                size: size(px(10.), px(10.)),
            };
            let content_mask = ContentMask {
                bounds: Bounds {
                    origin: point(px(0.), px(0.)),
                    size: size(px(1920.), px(1080.)),
                },
            };
            scene.insert_primitive(Quad {
                order: 0,
                border_style: BorderStyle::Solid,
                corner_curve: Default::default(),
                bounds: bounds.scale(1.),
                content_mask: content_mask.scale(1.),
                background: Hsla::default().into(),
                border_color: Hsla::default(),
                corner_radii: Corners::default(),
                border_widths: Edges::default(),
            });
            scene.pop_layer();

            if !hidden {
                reference.push_layer();
                reference.insert_primitive(Quad {
                    order: 0,
                    border_style: BorderStyle::Solid,
                    corner_curve: Default::default(),
                    bounds: bounds.scale(1.),
                    content_mask: content_mask.scale(1.),
                    background: Hsla::default().into(),
                    border_color: Hsla::default(),
                    corner_radii: Corners::default(),
                    border_widths: Edges::default(),
                });
                reference.pop_layer();
            }
        }

        scene.finish();
        reference.finish();

        assert_eq!(scene.culled_primitives(), 50);
        assert_eq!(scene.culled_layers(), 50);
        assert_eq!(scene.quads.len(), 50);
        assert_eq!(scene.quads.len(), reference.quads.len());
        assert_eq!(draw_orders(&scene), draw_orders(&reference));

        scene.clear();
        assert_eq!(scene.culled_primitives(), 0);
        assert_eq!(scene.culled_layers(), 0);
    }

    fn test_quad(x: f32, y: f32, w: f32, h: f32, alpha: f32) -> Quad {
        Quad {
            bounds: Bounds {
                origin: point(ScaledPixels(x), ScaledPixels(y)),
                size: size(ScaledPixels(w), ScaledPixels(h)),
            },
            content_mask: ContentMask {
                bounds: Bounds {
                    origin: point(ScaledPixels(0.), ScaledPixels(0.)),
                    size: size(ScaledPixels(1920.), ScaledPixels(1080.)),
                },
            },
            background: Hsla {
                h: 0.55,
                s: 0.4,
                l: 0.5,
                a: alpha,
            }
            .into(),
            ..Default::default()
        }
    }

    #[test]
    fn composite_occlusion_respects_opacity_across_frames() {
        let mut scene = Scene::default();
        scene.set_composite_recording(true);
        let base = test_quad(10., 10., 20., 20., 1.);
        let cover = test_quad(0., 0., 100., 100., 1.);
        for opacity in [Some(0.5), None, Some(1.)] {
            scene.clear();
            scene.insert_primitive(base);
            if let Some(alpha) = opacity {
                scene.push_layer();
                scene.set_open_layer_opacity(alpha);
            }
            scene.insert_primitive(cover);
            if opacity.is_some() {
                scene.pop_layer();
            }
            scene.finish();
            let culled = usize::from(opacity != Some(0.5));
            assert_eq!(scene.culled_primitives(), culled);
            assert_eq!(scene.quads.len(), 2 - culled);
            assert_eq!(scene.quads[0].bounds, [base, cover][culled].bounds);
        }
    }

    #[test]
    fn composite_occlusion_respects_inherited_opacity() {
        let mut scene = Scene::default();
        scene.set_composite_recording(true);
        scene.insert_primitive(test_quad(10., 10., 20., 20., 1.));
        scene.push_layer();
        scene.set_open_layer_opacity(0.5);
        scene.push_layer();
        scene.set_open_layer_opacity(1.);
        scene.insert_primitive(test_quad(0., 0., 100., 100., 1.));
        scene.pop_layer();
        scene.pop_layer();
        scene.finish();
        assert_eq!(scene.composite_groups()[1].opacity, 0.5);
        assert_eq!(scene.culled_primitives(), 0);
        assert_eq!(scene.quads.len(), 2);
    }

    #[test]
    fn composite_occlusion_preserves_the_base_under_hidden_groups() {
        for (path, outside, culled) in [
            (CompositePath::Optimized, false, 1),
            (CompositePath::Reference, false, 0),
            (CompositePath::Optimized, true, 0),
        ] {
            let mut scene = Scene::default();
            scene.set_composite_recording(true);
            scene.set_composite_path(path);
            scene.insert_primitive(test_quad(10., 10., 20., 20., 1.));
            let base = scene.quads[0];
            scene.push_layer();
            if !outside {
                scene.set_open_layer_opacity(0.);
            }
            scene.insert_primitive(test_quad(0., 0., 100., 100., 1.));
            scene.pop_layer();
            if outside {
                scene.set_viewport(square(200.));
            }
            assert_eq!(scene.culled_primitives(), culled);
            scene.finish();
            assert!(scene.composite_groups()[0].hidden);
            assert_eq!(scene.culled_primitives(), culled);
            assert_eq!(scene.quads.len(), 2 - culled);
            assert_eq!(scene.quads[0], base);
        }
    }

    #[test]
    fn composite_occlusion_tracks_quads_through_layer_and_draw_order() {
        let mut scene = Scene::default();
        scene.set_composite_recording(true);
        scene.insert_primitive(test_quad(10., 10., 20., 20., 1.));
        scene.insert_primitive(test_quad(210., 10., 20., 20., 1.));
        scene.insert_primitive(underline(0.));
        scene.push_layer();
        scene.insert_primitive(test_quad(120., 0., 10., 10., 1.));
        scene.push_layer();
        scene.set_open_layer_opacity(0.5);
        scene.insert_primitive(test_quad(200., 0., 100., 100., 1.));
        scene.pop_layer();
        scene.insert_primitive(test_quad(0., 0., 100., 100., 1.));
        scene.pop_layer();
        assert!(scene.quads[3].order > scene.quads[4].order);
        scene.finish();
        let xs: Vec<_> = scene.quads.iter().map(|q| q.bounds.origin.x.0).collect();
        assert_eq!(xs, [210., 200., 120., 0.]);
        assert_eq!(scene.culled_primitives(), 1);
    }

    #[test]
    fn occluded_nested_layers_are_culled_preserving_draw_order() {
        let mut scene = Scene::default();
        for i in 0..100 {
            let x = 200. + (i % 10) as f32 * 40.;
            let y = 200. + (i / 10) as f32 * 30.;
            scene.push_layer();
            scene.insert_primitive(test_quad(x, y, 60., 40., 0.5));
            scene.insert_primitive(Underline {
                order: 0,
                wave_thickness: ScaledPixels(2.),
                bounds: Bounds {
                    origin: point(ScaledPixels(x + 4.), ScaledPixels(y + 10.)),
                    size: size(ScaledPixels(40.), ScaledPixels(2.)),
                },
                content_mask: ContentMask {
                    bounds: Bounds {
                        origin: point(ScaledPixels(0.), ScaledPixels(0.)),
                        size: size(ScaledPixels(1920.), ScaledPixels(1080.)),
                    },
                },
                color: Hsla {
                    h: 0.1,
                    s: 0.8,
                    l: 0.5,
                    a: 0.8,
                },
                thickness: ScaledPixels(2.),
                wavy: PaddedBool32(0),
            });
            scene.pop_layer();
        }
        // Visible quad outside the opaque cover.
        scene.insert_primitive(test_quad(10., 10., 50., 50., 0.7));
        // Opaque panel covering all 100 nested groups.
        scene.insert_primitive(test_quad(150., 150., 600., 400., 1.0));
        scene.finish();

        assert_eq!(scene.culled_primitives(), 200);
        assert_eq!(scene.quads.len(), 2);
        assert!(scene.underlines.is_empty());
        assert!(scene.quads[0].order < scene.quads[1].order);
    }

    #[test]
    fn only_earlier_backdrop_reads_prevent_a_quad_from_occluding() {
        let mut scene = Scene::default();
        let patch = test_quad(10., 2., 6., 6., 0.5);
        scene.insert_primitive(patch);
        scene.insert_primitive(effect_primitive(10.));
        scene.insert_primitive(test_quad(0., 0., 80., 80., 1.));

        scene.insert_primitive(test_quad(90., 2., 6., 6., 0.5));
        scene.insert_primitive(test_quad(80., 0., 80., 80., 1.));
        scene.insert_primitive(effect_primitive(90.));
        scene.finish();

        assert_eq!(scene.culled_primitives(), 1);
        assert_eq!(scene.quads.len(), 3);
        assert!(scene.quads.iter().any(|quad| quad.bounds == patch.bounds));
    }

    #[test]
    fn rounded_panel_culling_respects_corner_reach_and_backdrop_reads() {
        let culled = |curve, read| {
            let mut scene = Scene::default();
            scene.insert_primitive(test_quad(40., 2., 6., 6., 0.5));
            if read {
                scene.insert_primitive(effect_primitive(40.));
            }
            scene.insert_primitive(Quad {
                corner_radii: Corners::all(ScaledPixels(32.)),
                corner_curve: curve,
                ..test_quad(0., 0., 200., 120., 1.)
            });
            scene.finish();
            scene.culled_primitives()
        };
        assert_eq!(culled(CornerCurve::Circular, false), 1);
        assert_eq!(culled(CornerCurve::Continuous, false), 0);
        assert_eq!(culled(CornerCurve::Circular, true), 0);
    }

    #[test]
    fn rounded_panels_cull_only_their_clipped_opaque_interior() {
        for curve in [CornerCurve::Circular, CornerCurve::Continuous] {
            for portrait in [false, true] {
                let rect = |x, y, w, h, a| {
                    if portrait {
                        test_quad(y, x, h, w, a)
                    } else {
                        test_quad(x, y, w, h, a)
                    }
                };
                let mut scene = Scene::default();
                let mut cover = rect(10.25, 30.5, 400., 160., 1.);
                cover.content_mask.bounds = rect(0., 48.5, 360., 160., 1.).bounds;
                cover.corner_curve = curve;
                cover.corner_radii.top_left = ScaledPixels(32.);
                let outside = [
                    rect(11.5, 50., 5., 5., 0.6),
                    rect(80., 49., 10., 8., 0.4),
                    rect(354., 90., 10., 6., 0.5),
                ];
                for quad in outside {
                    scene.insert_primitive(quad);
                }
                scene.push_layer();
                scene.insert_primitive(rect(80., 60., 80., 70., 0.5));
                scene.push_layer();
                scene.insert_primitive(rect(90., 66., 32., 24., 0.75));
                scene.pop_layer();
                scene.pop_layer();
                scene.insert_primitive(cover);
                let front = rect(105., 70., 40., 42., 0.9);
                scene.insert_primitive(front);
                scene.finish();

                assert_eq!(scene.culled_primitives(), 2);
                assert_eq!(scene.quads.len(), 5);
                for kept in outside {
                    assert!(scene.quads.iter().any(|q| q.bounds == kept.bounds));
                }
                assert_eq!(scene.quads[3].bounds, cover.bounds);
                assert_eq!(scene.quads[4].bounds, front.bounds);
            }
        }
    }

    #[test]
    fn bordered_panels_occlude_only_the_fill_inside_all_four_edges() {
        for style in [BorderStyle::Solid, BorderStyle::Dashed] {
            let mut scene = Scene::default();
            let mut panel = test_quad(10., 10., 300., 200., 1.);
            panel.border_style = style;
            panel.border_widths = Edges {
                top: ScaledPixels(8.5),
                right: ScaledPixels(38.25),
                bottom: ScaledPixels(18.5),
                left: ScaledPixels(24.),
            };
            panel.corner_radii = Corners::all(ScaledPixels(12.));
            let exposed = [
                test_quad(30., 80., 8., 8., 0.5),
                test_quad(267., 80., 8., 8., 0.5),
                test_quad(100., 18.75, 8., 8., 0.5),
                test_quad(100., 183., 8., 8., 0.5),
            ];
            scene.push_layer();
            for quad in exposed {
                scene.insert_primitive(quad);
            }
            scene.insert_primitive(test_quad(90., 70., 80., 90., 0.5));
            scene.pop_layer();
            scene.insert_primitive(panel);
            scene.finish();
            assert_eq!(scene.culled_primitives(), 1);
            for (kept, original) in scene.quads.iter().zip(exposed) {
                assert_eq!(kept.bounds, original.bounds);
            }
        }
    }

    #[test]
    fn rounded_corners_borders_and_translucent_fills_do_not_occlude() {
        let mut scene = Scene::default();
        scene.insert_primitive(test_quad(50., 50., 40., 40., 0.5));
        let mut rounded = test_quad(48., 48., 120., 120., 1.0);
        rounded.corner_radii = Corners::all(ScaledPixels(16.));
        scene.insert_primitive(rounded);
        let mut bordered = test_quad(49.5, 49.5, 120., 120., 1.0);
        bordered.border_widths = Edges::all(ScaledPixels(1.));
        scene.insert_primitive(bordered);
        scene.insert_primitive(test_quad(20., 20., 120., 120., 0.99));
        scene.finish();

        assert_eq!(scene.culled_primitives(), 0);
        assert_eq!(scene.quads.len(), 4);
    }

    #[test]
    fn continuous_corners_do_not_occlude_their_cutouts() {
        let culled = |radii: [f32; 4]| {
            let mut scene = Scene::default();
            for (x, y) in [(22., 22.), (128., 22.), (128., 128.), (22., 128.)] {
                scene.insert_primitive(test_quad(x, y, 10., 10., 1.0));
            }
            let [top_left, top_right, bottom_right, bottom_left] = radii.map(ScaledPixels);
            scene.insert_primitive(Quad {
                corner_radii: Corners {
                    top_left,
                    top_right,
                    bottom_right,
                    bottom_left,
                },
                corner_curve: CornerCurve::Continuous,
                ..test_quad(20., 20., 120., 120., 1.0)
            });
            scene.finish();
            scene.culled_primitives()
        };
        assert_eq!(culled([0.; 4]), 4);
        assert_eq!(culled([40.; 4]), 0);
        for corner in 0..4 {
            let mut radii = [0.; 4];
            radii[corner] = 40.;
            assert_eq!(culled(radii), 0);
        }
    }

    #[test]
    fn partially_overlapping_and_edge_primitives_are_kept() {
        let mut scene = Scene::default();
        // Crosses the left edge of the 1 px inset occluder (x=101).
        scene.insert_primitive(test_quad(100., 120., 20., 20., 0.5));
        // Completely inside the 1 px inset occluder [101..199, 101..199].
        scene.insert_primitive(test_quad(102., 120., 20., 20., 0.5));
        // Opaque occluder [100..200, 100..200].
        scene.insert_primitive(test_quad(100., 100., 100., 100., 1.0));
        scene.finish();

        assert_eq!(scene.culled_primitives(), 1);
        assert_eq!(scene.quads.len(), 2);
    }

    #[test]
    fn native_view_disables_occlusion_culling() {
        let mut scene = Scene::default();
        scene.insert_primitive(test_quad(120., 120., 20., 20., 0.5));
        scene.insert_primitive(PaintNativeView {
            order: 0,
            id: NativeViewId(1),
            hitbox_id: HitboxId::FIRST,
            bounds: Bounds {
                origin: point(ScaledPixels(0.), ScaledPixels(0.)),
                size: size(ScaledPixels(10.), ScaledPixels(10.)),
            },
            content_mask: ContentMask {
                bounds: Bounds {
                    origin: point(ScaledPixels(0.), ScaledPixels(0.)),
                    size: size(ScaledPixels(1920.), ScaledPixels(1080.)),
                },
            },
            background: Hsla::default(),
        });
        scene.insert_primitive(test_quad(100., 100., 100., 100., 1.0));
        scene.finish();

        assert_eq!(scene.culled_primitives(), 0);
        assert_eq!(scene.quads.len(), 2);
    }

    #[test]
    fn animated_sprite_behind_opaque_quad_is_kept() {
        let mut scene = Scene::default();
        let sprite = MonochromeSprite {
            order: 0,
            animation: SpriteAnimationId::NONE,
            tile: AtlasTile {
                texture_id: AtlasTextureId {
                    index: 0,
                    kind: crate::AtlasTextureKind::Monochrome,
                },
                tile_id: crate::TileId(0),
                padding: 0,
                bounds: Bounds::default(),
            },
            bounds: Bounds {
                origin: point(ScaledPixels(120.), ScaledPixels(120.)),
                size: size(ScaledPixels(20.), ScaledPixels(20.)),
            },
            content_mask: ContentMask {
                bounds: Bounds {
                    origin: point(ScaledPixels(0.), ScaledPixels(0.)),
                    size: size(ScaledPixels(1920.), ScaledPixels(1080.)),
                },
            },
            color: Hsla {
                h: 0.0,
                s: 0.0,
                l: 1.0,
                a: 1.0,
            },
            transformation: TransformationMatrix::unit(),
        };
        let timed = crate::TimedTransformation::new(std::time::Duration::from_secs(2))
            .from(crate::Transformation::translate(point(
                crate::px(0.),
                crate::px(0.),
            )))
            .to(crate::Transformation::translate(point(
                crate::px(300.),
                crate::px(0.),
            )));
        let animation = SpriteAnimation::new(timed, point(crate::px(130.), crate::px(130.)), 1.0);
        scene.insert_animated_sprite(sprite, animation);
        scene.insert_primitive(test_quad(100., 100., 100., 100., 1.0));
        scene.finish();

        assert_eq!(scene.monochrome_sprites.len(), 1);
        assert_eq!(scene.culled_primitives(), 0);
        scene.advance_animations(std::time::Duration::from_secs(1));
        assert!(scene.monochrome_sprites[0].transformation.translation[0] > 100.0);
    }

    fn insert_sliding_sprite(scene: &mut Scene) {
        use crate::{AtlasTextureKind, Transformation, px};
        let bounds = square(0.);
        let timed = TimedTransformation::new(Duration::from_secs(1))
            .to(Transformation::translate(point(px(50.), px(0.))));
        scene.insert_animated_sprite(
            MonochromeSprite {
                order: 0,
                animation: SpriteAnimationId::NONE,
                tile: AtlasTile {
                    texture_id: AtlasTextureId {
                        index: 0,
                        kind: AtlasTextureKind::Monochrome,
                    },
                    tile_id: crate::TileId(0),
                    padding: 0,
                    bounds: Bounds::default(),
                },
                bounds,
                content_mask: ContentMask {
                    bounds: Bounds::new(bounds.origin, size(ScaledPixels(100.), ScaledPixels(10.))),
                },
                color: Hsla::default(),
                transformation: TransformationMatrix::unit(),
            },
            SpriteAnimation::new(timed, point(px(5.), px(5.)), 1.),
        );
    }

    #[test]
    fn animated_sprite_stays_below_a_later_quad_it_moves_under() {
        let mut scene = Scene::default();
        insert_sliding_sprite(&mut scene);
        scene.insert_primitive(quad(50.));
        assert_eq!(
            batch_labels(&mut scene),
            ["monochrome sprites (1) on atlas 0", "quads (1)"]
        );
    }

    #[test]
    fn recorded_group_keeps_an_animated_sprite_that_moves_into_its_clip() {
        for path in [CompositePath::Reference, CompositePath::Optimized] {
            let mut scene = Scene::default();
            scene.set_composite_recording(true);
            scene.set_composite_path(path);
            let clip = ContentMask {
                bounds: square(50.),
            };
            scene.push_composite_group();
            scene.set_open_layer_clip(clip);
            insert_sliding_sprite(&mut scene);
            scene.pop_composite_group();
            scene.insert_primitive(quad(50.));

            assert_eq!(
                batch_labels(&mut scene),
                ["monochrome sprites (1) on atlas 0", "quads (1)"]
            );
            assert_eq!(scene.monochrome_sprites[0].content_mask, clip);
            assert_eq!(scene.composite_groups()[0].visible_bounds, clip.bounds);
        }
    }

    #[test]
    fn large_panel_under_twelve_opaque_cards_still_culls_background() {
        let mut scene = Scene::default();
        for i in 0..100 {
            let x = 120. + ((i % 10) as f32) * 140.;
            let y = 100. + ((i / 10) as f32) * 78.;
            scene.push_layer();
            scene.insert_primitive(test_quad(x, y, 100., 60., 0.5));
            scene.insert_primitive(Underline {
                order: 0,
                wave_thickness: ScaledPixels(2.),
                bounds: Bounds {
                    origin: point(ScaledPixels(x + 8.), ScaledPixels(y + 20.)),
                    size: size(ScaledPixels(60.), ScaledPixels(2.)),
                },
                content_mask: ContentMask {
                    bounds: Bounds {
                        origin: point(ScaledPixels(0.), ScaledPixels(0.)),
                        size: size(ScaledPixels(1920.), ScaledPixels(1080.)),
                    },
                },
                color: Hsla {
                    h: 0.1,
                    s: 0.8,
                    l: 0.5,
                    a: 0.8,
                },
                thickness: ScaledPixels(2.),
                wavy: PaddedBool32(0),
            });
            scene.pop_layer();
        }
        // Large opaque panel covering all 100 nested groups.
        scene.insert_primitive(test_quad(80., 60., 1600., 960., 1.0));
        // Twelve smaller opaque cards drawn on top of the panel.
        for i in 0..12 {
            let x = 120. + ((i % 4) as f32) * 320.;
            let y = 120. + ((i / 4) as f32) * 260.;
            scene.insert_primitive(test_quad(x, y, 220., 190., 1.0));
        }
        scene.finish();

        assert_eq!(scene.culled_primitives(), 200);
        assert_eq!(scene.quads.len(), 13);
        assert!(scene.underlines.is_empty());
    }

    #[test]
    fn sort_in_place_matches_stable_sort_across_dense_sparse_and_small_inputs() {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        struct Item {
            major: u32,
            minor: u32,
            seq: usize,
        }

        let cases: [Vec<(u32, u32)>; 5] = [
            // Small (< 16): comparison-sort fallback.
            vec![(3, 1), (1, 0), (3, 0), (2, 2), (1, 0), (2, 0)],
            // Dense single-key (minor_span == 1): counting-sort path with ties.
            (0..96).map(|i| (((i * 37) % 11) as u32 + 1, 0)).collect(),
            // Dense two-key (order, texture_id): counting-sort path with ties.
            (0..200)
                .map(|i| (((i * 29) % 13) as u32 + 1, (i % 4) as u32))
                .collect(),
            // Sparse extreme keys (overflow-safe fallback).
            (0..32)
                .map(|i| {
                    let major = match i % 4 {
                        0 => u32::MAX,
                        1 => 0,
                        2 => u32::MAX - 1,
                        _ => 100_000,
                    };
                    (major, (i % 3) as u32)
                })
                .collect(),
            // Already sorted.
            (0..40).map(|i| (i / 4, i % 4)).collect(),
        ];

        let mut scratch = SortScratch::default();
        for case in cases {
            let mut actual: Vec<Item> = case
                .iter()
                .enumerate()
                .map(|(seq, &(major, minor))| Item { major, minor, seq })
                .collect();
            let mut expected = actual.clone();
            expected.sort_by_key(|item| (item.major, item.minor));
            let mut grouped = actual.clone();
            let mut groups: Vec<_> = (0..grouped.len() - 1).map(Some).collect();
            sort_with_payload(&mut grouped, &mut groups, &mut scratch, |item| {
                (item.major, item.minor)
            });
            assert_eq!(grouped, expected);
            for (index, item) in grouped.iter().enumerate() {
                let expected_group = (item.seq + 1 < grouped.len()).then_some(item.seq);
                assert_eq!(groups.get(index).copied().flatten(), expected_group);
            }

            sort_in_place(&mut actual, &mut scratch, |item| (item.major, item.minor));
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn occlusion_preserves_only_earlier_overlapping_target_reads() {
        let mut scene = Scene::default();
        let mut expected = Vec::new();
        for i in 0..320 {
            let x = (i % 32) as f32 * 96.;
            let y = (i / 32) as f32 * 96.;
            let mut base = test_quad(x + 16., y + 16., 8., 8., 0.5);
            base.order = 1;
            let mut cover = test_quad(x, y, 80., 80., 1.);
            cover.order = 3;
            cover.content_mask.bounds = cover.bounds;
            base.content_mask = cover.content_mask;
            scene.quads.extend([base, cover]);

            // Перебор перекрытий идёт с конца. Исключения оказываются в начале сетки.
            let mut custom = PaintCustom {
                order: 2,
                bounds: test_quad(x + 79.5, y, 12., 12., 1.).bounds,
                content_mask: cover.content_mask,
                reads_target: true,
                data: Rc::new(()),
            };
            match i {
                0 => custom.order = cover.order,
                1 => custom.order = cover.order + 1,
                2 => custom.reads_target = false,
                3 => custom.content_mask.bounds = test_quad(x + 80., y, 10., 10., 1.).bounds,
                4 => {
                    // При обрезке пустая область получает начало маски внутри перекрытия.
                    custom.bounds = test_quad(x - 13., y, 10., 10., 1.).bounds;
                    custom.content_mask.bounds = base.bounds;
                }
                _ => expected.push(base.bounds),
            }
            scene.customs.push(custom);
        }

        scene.finish();
        let bases: Vec<_> = scene
            .quads
            .iter()
            .filter(|quad| quad.order == 1)
            .map(|quad| quad.bounds)
            .collect();
        assert_eq!(bases, expected);
    }

    #[test]
    fn cull_occluded_prefix_and_active_occluders_preserve_tail_and_order_rules() {
        let viewport = ContentMask {
            bounds: Bounds {
                origin: point(ScaledPixels(0.), ScaledPixels(0.)),
                size: size(ScaledPixels(1920.), ScaledPixels(1080.)),
            },
        };
        let make_rect = |x: f32, y: f32, w: f32, h: f32| Bounds {
            origin: point(ScaledPixels(x), ScaledPixels(y)),
            size: size(ScaledPixels(w), ScaledPixels(h)),
        };
        let make_tile = |index: u32, kind: crate::AtlasTextureKind| AtlasTile {
            texture_id: AtlasTextureId { index, kind },
            tile_id: crate::TileId(index),
            padding: 0,
            bounds: Bounds::default(),
        };

        // Case 1: Single full-viewport background occluder at quad_index 0, order 1.
        // Nothing sits behind it, so every later primitive must survive untouched.
        let mut bg_only = Scene::default();
        bg_only.insert_primitive(test_quad(0., 0., 800., 600., 1.0));
        bg_only.insert_primitive(test_quad(40., 40., 50., 50., 0.5));
        bg_only.insert_primitive(Underline {
            order: 0,
            wave_thickness: ScaledPixels(1.),
            bounds: make_rect(40., 40., 50., 2.),
            content_mask: viewport,
            color: Hsla::default(),
            thickness: ScaledPixels(1.),
            wavy: PaddedBool32(0),
        });
        bg_only.finish();
        assert_eq!(bg_only.culled_primitives(), 0);
        assert_eq!(bg_only.quads.len(), 2);
        assert_eq!(bg_only.underlines.len(), 1);

        // Case 2: Multiple occluders at distinct orders with culled prefixes and kept tails
        // across shadows, quads, paths (non-Copy), underlines, and all sprite kinds.
        let mut scene = Scene::default();
        let make_path = |x: f32, y: f32, w: f32, h: f32| {
            let mut builder = crate::PathBuilder::fill();
            builder.move_to(point(crate::px(x), crate::px(y)));
            builder.line_to(point(crate::px(x + w), crate::px(y)));
            builder.line_to(point(crate::px(x + w), crate::px(y + h)));
            builder.close();
            PaintedPath::new(
                builder.build().unwrap(),
                1.0,
                ContentMask {
                    bounds: Bounds {
                        origin: point(crate::px(0.), crate::px(0.)),
                        size: size(crate::px(1920.), crate::px(1080.)),
                    },
                },
                Hsla::default().into(),
            )
        };

        // Early primitives inside occluder A [100..300, 100..300] (inset [101..299]).
        scene.insert_primitive(test_quad(120., 120., 40., 40., 0.5)); // culled by A
        scene.insert_primitive(make_path(120., 120., 40., 40.)); // culled by A
        scene.insert_primitive(Underline {
            order: 0,
            wave_thickness: ScaledPixels(1.),
            bounds: make_rect(120., 120., 40., 2.),
            content_mask: viewport,
            color: Hsla::default(),
            thickness: ScaledPixels(1.),
            wavy: PaddedBool32(0),
        }); // culled by A
        scene.insert_primitive(MonochromeSprite {
            order: 0,
            animation: SpriteAnimationId::NONE,
            tile: make_tile(0, crate::AtlasTextureKind::Monochrome),
            bounds: make_rect(120., 120., 20., 20.),
            content_mask: viewport,
            color: Hsla::default(),
            transformation: TransformationMatrix::unit(),
        }); // culled by A
        scene.insert_primitive(MonochromeSprite {
            order: 0,
            animation: SpriteAnimationId::NONE,
            tile: make_tile(1, crate::AtlasTextureKind::Monochrome),
            bounds: make_rect(120., 120., 20., 20.),
            content_mask: viewport,
            color: Hsla::default(),
            transformation: TransformationMatrix::unit()
                .translate(point(ScaledPixels(700.), ScaledPixels(0.))),
        }); // shifted outside A and B -> kept
        scene.insert_primitive(SubpixelSprite {
            order: 0,
            pad: 0,
            tile: make_tile(0, crate::AtlasTextureKind::Subpixel),
            bounds: make_rect(120., 120., 20., 20.),
            content_mask: viewport,
            color: Hsla::default(),
            transformation: TransformationMatrix::unit(),
        }); // culled by A
        scene.insert_primitive(PolychromeSprite {
            order: 0,
            corner_curve: CornerCurve::Circular,
            pad: 0,
            tile: make_tile(0, crate::AtlasTextureKind::Polychrome),
            bounds: make_rect(120., 120., 20., 20.),
            content_mask: viewport,
            corner_radii: Corners::default(),
            grayscale: PaddedBool32(0),
            opacity: 1.0,
        }); // culled by A

        // Occluder A covers [100..300, 100..300].
        scene.insert_primitive(test_quad(100., 100., 200., 200., 1.0));

        // Shadow at same order as occluder B (placed in a layer with B): shadows draw
        // before quads of the same order, so this shadow MUST be culled by B.
        scene.push_layer();
        scene.insert_primitive(Shadow {
            order: 0,
            blur_radius: ScaledPixels(2.),
            bounds: make_rect(420., 120., 40., 40.),
            corner_radii: Corners::default(),
            content_mask: viewport,
            color: Hsla::default(),
            shape_bounds: make_rect(420., 120., 40., 40.),
            shape_corner_radii: Corners::default(),
            inset: PaddedBool32(0),
            corner_curve: CornerCurve::Circular,
            pad: 0,
        });
        // Occluder B covers [280..580, 100..300], overlapping A so this layer gets a strictly higher order.
        scene.insert_primitive(test_quad(280., 100., 300., 200., 1.0));
        // Underline at the same order as B draws AFTER quads of that order -> kept!
        scene.insert_primitive(Underline {
            order: 0,
            wave_thickness: ScaledPixels(1.),
            bounds: make_rect(420., 120., 40., 2.),
            content_mask: viewport,
            color: Hsla::default(),
            thickness: ScaledPixels(1.),
            wavy: PaddedBool32(0),
        });
        scene.pop_layer();

        // Tail primitives painted AFTER occluder B (higher order than max_order) -> all kept!
        scene.insert_primitive(Shadow {
            order: 0,
            blur_radius: ScaledPixels(2.),
            bounds: make_rect(430., 130., 30., 30.),
            corner_radii: Corners::default(),
            content_mask: viewport,
            color: Hsla::default(),
            shape_bounds: make_rect(430., 130., 30., 30.),
            shape_corner_radii: Corners::default(),
            inset: PaddedBool32(0),
            corner_curve: CornerCurve::Circular,
            pad: 0,
        });
        scene.insert_primitive(make_path(430., 130., 30., 30.));
        scene.insert_primitive(test_quad(430., 130., 30., 30., 0.5));

        scene.finish();

        // Culled: 1 quad + 1 path + 1 underline + 1 mono + 1 subpixel + 1 poly (by A) + 1 shadow (by B) = 7.
        assert_eq!(scene.culled_primitives(), 7);
        assert_eq!(scene.shadows.len(), 1);
        assert_eq!(scene.quads.len(), 3); // A, B, tail quad
        assert_eq!(scene.paths.len(), 1); // tail path
        assert_eq!(scene.underlines.len(), 1); // equal-order underline on B
        assert_eq!(scene.monochrome_sprites.len(), 1); // translated sprite
        assert!(scene.subpixel_sprites.is_empty());
        assert!(scene.polychrome_sprites.is_empty());
    }

    #[test]
    fn a_batch_ends_at_the_first_sprite_with_another_texture_or_a_later_order() {
        let texture = |index| AtlasTextureId {
            index,
            kind: crate::AtlasTextureKind::Monochrome,
        };
        // How many sprites of each order and texture come after each other.
        for runs in [
            vec![(1, 0, 40)],
            vec![(1, 0, 1), (1, 1, 1), (2, 1, 1), (3, 1, 1), (3, 2, 1)],
            vec![(1, 0, 3), (2, 0, 17), (4, 0, 8), (4, 1, 5), (5, 1, 2)],
            vec![(1, 2, 7), (2, 0, 16), (2, 1, 1), (2, 2, 33), (7, 2, 4)],
        ] {
            let sprites: Vec<_> = runs
                .iter()
                .flat_map(|&(order, index, count)| vec![(order, texture(index)); count])
                .collect();
            for (start, &(order, texture)) in sprites.iter().enumerate() {
                for max_order in (order..9).chain([DrawOrder::MAX]) {
                    let is_other = |sprite: &(DrawOrder, AtlasTextureId)| {
                        sprite.0 > max_order || sprite.1 != texture
                    };
                    let length = sprites[start..].iter().position(is_other);
                    let expected = length.map_or(sprites.len(), |length| start + length);
                    let end = advance_sprite_batch_end(&sprites, start, max_order, texture, |s| *s);
                    assert_eq!(end, expected, "{runs:?} from {start} to order {max_order}");
                }
            }
        }
    }

    #[test]
    fn batches_groups_mixed_kinds_ties_and_textures_in_draw_order() {
        let viewport = ContentMask {
            bounds: Bounds {
                origin: point(ScaledPixels(0.), ScaledPixels(0.)),
                size: size(ScaledPixels(1920.), ScaledPixels(1080.)),
            },
        };
        let make_mono = |x: f32, tex: u32| MonochromeSprite {
            order: 0,
            animation: SpriteAnimationId::NONE,
            tile: AtlasTile {
                texture_id: AtlasTextureId {
                    index: tex,
                    kind: crate::AtlasTextureKind::Monochrome,
                },
                tile_id: crate::TileId(tex),
                padding: 0,
                bounds: Bounds::default(),
            },
            bounds: square(x),
            content_mask: viewport,
            color: Hsla::default(),
            transformation: TransformationMatrix::unit(),
        };

        let mut scene = Scene::default();
        // Order 1: shadow + 2 quads + 2 underlines + monochrome sprites across 2 textures.
        scene.push_layer();
        scene.insert_primitive(Shadow {
            order: 0,
            blur_radius: ScaledPixels(1.),
            bounds: square(0.),
            corner_radii: Corners::default(),
            content_mask: viewport,
            color: Hsla::default(),
            shape_bounds: square(0.),
            shape_corner_radii: Corners::default(),
            inset: PaddedBool32(0),
            corner_curve: CornerCurve::Circular,
            pad: 0,
        });
        scene.insert_primitive(quad(0.));
        scene.insert_primitive(quad(20.));
        scene.insert_primitive(underline(0.));
        scene.insert_primitive(underline(20.));
        scene.insert_primitive(make_mono(0., 1));
        scene.insert_primitive(make_mono(20., 0));
        scene.insert_primitive(make_mono(40., 1));
        scene.pop_layer();
        // Order 2: non-overlapping quads that each overlap the order-1 layer -> one tail batch of 3.
        scene.insert_primitive(quad(0.));
        scene.insert_primitive(quad(20.));
        scene.insert_primitive(quad(40.));
        scene.finish();

        let batches: Vec<PrimitiveBatch> = scene.batches().collect();
        assert_eq!(
            batches.iter().map(|b| b.label()).collect::<Vec<_>>(),
            [
                "shadows (1)",
                "quads (2)",
                "underlines (2)",
                "monochrome sprites (1) on atlas 0",
                "monochrome sprites (2) on atlas 1",
                "quads (3)",
            ]
        );
        // Verify exact texture grouping on monochrome sprites: tex 0 first (1 sprite), then tex 1 (2 sprites).
        match &batches[3] {
            PrimitiveBatch::MonochromeSprites { texture_id, range } => {
                assert_eq!(texture_id.index, 0);
                assert_eq!(*range, 0..1);
            }
            other => panic!("expected monochrome sprites batch, got {other:?}"),
        }
        match &batches[4] {
            PrimitiveBatch::MonochromeSprites { texture_id, range } => {
                assert_eq!(texture_id.index, 1);
                assert_eq!(*range, 1..3);
            }
            other => panic!("expected monochrome sprites batch, got {other:?}"),
        }
    }

    fn make_mono_at(x: f32, y: f32, tex: u32) -> MonochromeSprite {
        MonochromeSprite {
            order: 0,
            animation: SpriteAnimationId::NONE,
            tile: AtlasTile {
                texture_id: AtlasTextureId {
                    index: tex,
                    kind: crate::AtlasTextureKind::Monochrome,
                },
                tile_id: crate::TileId(0),
                padding: 0,
                bounds: Bounds::default(),
            },
            bounds: Bounds {
                origin: point(ScaledPixels(x), ScaledPixels(y)),
                size: size(ScaledPixels(8.), ScaledPixels(8.)),
            },
            content_mask: ContentMask {
                bounds: Bounds {
                    origin: point(ScaledPixels(0.), ScaledPixels(0.)),
                    size: size(ScaledPixels(100_000.), ScaledPixels(100_000.)),
                },
            },
            color: Hsla {
                h: 0.0,
                s: 0.0,
                l: 1.0,
                a: 1.0,
            },
            transformation: TransformationMatrix::unit(),
        }
    }

    #[test]
    fn scene_buffers_shrink_after_sustained_low_usage() {
        let mut scene = Scene::default();

        // Spike frame exercising quads, nested layers, monochrome sprites, bounds tree,
        // and counting-sort scratch (`perm` + `counts`).
        for i in 0..2_000 {
            let x = (i % 50) as f32 * 20.0;
            let y = (i / 50) as f32 * 20.0;
            scene.insert_primitive(test_quad(x, y, 10.0, 10.0, 0.5));
        }
        scene.push_layer();
        scene.push_layer();
        for i in 0..1_000 {
            let x = (i % 50) as f32 * 15.0;
            let y = 500.0 + (i / 50) as f32 * 15.0;
            scene.insert_primitive(test_quad(x, y, 10.0, 10.0, 0.5));
        }
        scene.pop_layer();
        scene.pop_layer();
        // Alternating texture indices in the same order trigger counting sort (`perm` > 16 KiB).
        for i in 0..5_000u32 {
            let x = (i % 100) as f32 * 10.0;
            let y = 4_000.0 + (i / 100) as f32 * 10.0;
            scene.insert_primitive(make_mono_at(x, y, (i + 1) % 2));
        }
        scene.finish();

        let peak_bytes = scene.allocated_bytes();
        let peak_quads_cap = scene.quads.capacity();
        let peak_layer_prims_cap = scene.layer_primitives.capacity();
        let peak_mono_cap = scene.monochrome_sprites.capacity();
        let peak_bounds_bytes = scene.primitive_bounds.allocated_bytes();
        let peak_perm_cap = scene.sort_scratch.perm.capacity();
        assert!(peak_bytes > 512 * 1024, "peak_bytes={peak_bytes}");
        assert!(
            peak_layer_prims_cap >= 1_000,
            "peak_layer_prims_cap={peak_layer_prims_cap}"
        );
        assert!(peak_perm_cap * size_of::<u32>() > MAX_IDLE_BUFFER_BYTES);

        // First clear records the spike frame without shrinking.
        scene.clear();
        assert_eq!(scene.allocated_bytes(), peak_bytes);

        let paint_small_frame = |scene: &mut Scene| {
            for i in 0..8 {
                scene.insert_primitive(test_quad(i as f32 * 20.0, 0.0, 10.0, 10.0, 0.5));
            }
            scene.push_layer();
            scene.push_layer();
            for i in 0..4 {
                scene.insert_primitive(test_quad(i as f32 * 20.0, 40.0, 10.0, 10.0, 0.5));
            }
            scene.pop_layer();
            scene.pop_layer();
            for i in 0..4u32 {
                scene.insert_primitive(make_mono_at(i as f32 * 10.0, 80.0, i % 2));
            }
            scene.finish();
            scene.clear();
        };

        for _ in 0..(SHRINK_FRAMES - 1) {
            paint_small_frame(&mut scene);
        }
        assert_eq!(scene.quads.capacity(), peak_quads_cap);
        assert_eq!(scene.layer_primitives.capacity(), peak_layer_prims_cap);
        assert_eq!(scene.monochrome_sprites.capacity(), peak_mono_cap);
        assert_eq!(scene.sort_scratch.perm.capacity(), peak_perm_cap);

        // Crossing the 64-frame threshold shrinks every over-allocated buffer.
        paint_small_frame(&mut scene);
        assert!(
            scene.quads.capacity() <= 24,
            "quads cap={}",
            scene.quads.capacity()
        );
        assert!(
            scene.layer_primitives.capacity() <= 8,
            "layer_primitives cap={}",
            scene.layer_primitives.capacity()
        );
        assert!(
            scene.monochrome_sprites.capacity() <= 8,
            "mono cap={}",
            scene.monochrome_sprites.capacity()
        );
        assert!(scene.primitive_bounds.allocated_bytes() < peak_bounds_bytes / 4);
        assert!(
            scene.sort_scratch.perm.capacity() <= 8,
            "perm cap={}",
            scene.sort_scratch.perm.capacity()
        );
        assert!(
            scene.allocated_bytes() < peak_bytes / 10,
            "expected >90% drop from {peak_bytes}, got {}",
            scene.allocated_bytes()
        );

        // Verify the scene still sorts and batches accurately after shrinking.
        scene.insert_primitive(test_quad(0.0, 0.0, 20.0, 20.0, 0.5));
        scene.insert_primitive(make_mono_at(0.0, 0.0, 1));
        scene.insert_primitive(make_mono_at(20.0, 0.0, 0));
        scene.finish();
        assert_eq!(scene.quads.len(), 1);
        assert_eq!(scene.monochrome_sprites.len(), 2);
        assert_eq!(scene.batches().count(), 3);
    }

    #[test]
    fn scene_does_not_shrink_when_occluded_primitives_need_capacity() {
        let mut scene = Scene::default();

        let paint_occluded_frame = |scene: &mut Scene| {
            for i in 0..1_000 {
                let x = 10.0 + (i % 40) as f32 * 10.0;
                let y = 10.0 + (i / 40) as f32 * 10.0;
                scene.insert_primitive(test_quad(x, y, 8.0, 8.0, 0.5));
            }
            // Full-cover opaque quad culls all 1,000 quads behind it during finish().
            scene.insert_primitive(test_quad(0.0, 0.0, 1_000.0, 1_000.0, 1.0));
            scene.finish();
            assert_eq!(scene.quads.len(), 1);
            assert_eq!(scene.culled_primitives(), 1_000);
            scene.clear();
        };

        paint_occluded_frame(&mut scene);
        let steady_quad_cap = scene.quads.capacity();
        assert!(steady_quad_cap * size_of::<Quad>() > MAX_IDLE_BUFFER_BYTES);

        for _ in 0..(SHRINK_FRAMES + 10) {
            paint_occluded_frame(&mut scene);
        }
        assert_eq!(scene.quads.capacity(), steady_quad_cap);
    }

    #[test]
    fn scene_redundant_clear_does_not_advance_shrink_window() {
        let mut scene = Scene::default();

        for i in 0..2_000 {
            scene.insert_primitive(test_quad(
                (i % 50) as f32 * 20.0,
                (i / 50) as f32 * 20.0,
                10.0,
                10.0,
                0.5,
            ));
        }
        scene.finish();
        let peak_quads_cap = scene.quads.capacity();
        scene.clear();

        // Back-to-back clears with no frame activity between them must not advance hysteresis.
        for _ in 0..(SHRINK_FRAMES * 2) {
            scene.clear();
        }
        assert_eq!(scene.quads.capacity(), peak_quads_cap);

        // Actual empty frames (finish + clear) do advance hysteresis and release idle memory.
        for _ in 0..SHRINK_FRAMES {
            scene.finish();
            scene.clear();
        }
        assert_eq!(scene.quads.capacity(), 0);
    }

    #[test]
    fn scene_sort_scratch_keys_shrink_after_comparison_sort_spike() {
        let mut scene = Scene::default();

        // Wide texture index spread exceeds counting sort's bucket limit and uses `scratch.keys`.
        for i in 0..2_000u32 {
            let tex = if i % 2 == 0 { 100_000 } else { 0 };
            scene.insert_primitive(make_mono_at(
                (i % 100) as f32 * 10.0,
                (i / 100) as f32 * 10.0,
                tex,
            ));
        }
        scene.finish();
        let peak_keys_cap = scene.sort_scratch.keys.capacity();
        assert!(
            peak_keys_cap * size_of::<(u64, u32)>() > MAX_IDLE_BUFFER_BYTES,
            "peak_keys_cap={peak_keys_cap}"
        );
        scene.clear();

        // Already-sorted small frames leave `scratch.keys` unused and release it after 64 frames.
        for _ in 0..(SHRINK_FRAMES - 1) {
            scene.insert_primitive(make_mono_at(0.0, 0.0, 0));
            scene.finish();
            scene.clear();
        }
        assert_eq!(scene.sort_scratch.keys.capacity(), peak_keys_cap);

        scene.insert_primitive(make_mono_at(0.0, 0.0, 0));
        scene.finish();
        scene.clear();
        assert_eq!(scene.sort_scratch.keys.capacity(), 0);
    }

    fn effect_primitive(x: f32) -> PaintCustom {
        PaintCustom::backdrop_effect(
            std::rc::Rc::new(crate::test_effects::inversion(
                [x, 0., 10., 10.],
                [100, 100],
            )),
            ContentMask { bounds: square(x) },
        )
    }

    fn quad_at(x: f32) -> Quad {
        Quad {
            bounds: square(x),
            content_mask: ContentMask { bounds: square(x) },
            background: crate::black().into(),
            ..Default::default()
        }
    }

    #[test]
    fn animated_sprite_stays_above_an_effect_it_moves_over_in_a_layer() {
        use crate::{Transformation, px};

        let mut scene = Scene::default();
        scene.push_layer();
        scene.insert_primitive(effect_primitive(50.));
        let timed = TimedTransformation::new(Duration::from_secs(1))
            .to(Transformation::translate(point(px(50.), px(0.))))
            .alternate();
        scene.insert_animated_sprite(
            make_mono_at(0., 0., 0),
            SpriteAnimation::new(timed, point(px(4.), px(4.)), 1.),
        );
        scene.pop_layer();
        scene.finish();

        scene.advance_animations(Duration::from_millis(500));
        let sprite = &scene.monochrome_sprites[0];
        let effect = &scene.customs[0];
        assert!(
            sprite
                .transformation
                .transform_bounds(sprite.bounds)
                .intersects(&effect.bounds)
        );
        assert!(
            effect.order < sprite.order,
            "effect {}, sprite {}",
            effect.order,
            sprite.order
        );
    }

    #[test]
    fn a_layer_with_an_effect_keeps_the_painting_order() {
        let mut scene = Scene::default();
        scene.push_layer();
        scene.insert_primitive(quad_at(0.));
        scene.insert_primitive(effect_primitive(0.));
        scene.insert_primitive(quad_at(0.));
        scene.pop_layer();
        scene.finish();

        let orders: Vec<_> = scene.quads.iter().map(|quad| quad.order).collect();
        let effect = scene.customs[0].order;
        assert!(
            orders[0] <= effect && effect < orders[1],
            "{orders:?} {effect}"
        );
    }

    #[test]
    fn a_replayed_layer_with_an_effect_is_not_flattened() {
        let primitives = [
            Primitive::from(quad_at(0.)),
            Primitive::from(effect_primitive(0.)),
        ];
        let mut operations: PaintOperations = PaintOperations::default();
        let mut layer = operations.push_layer();
        for primitive in &primitives {
            layer.record_primitive(primitive, primitive.clipped_bounds());
            operations.push_primitive(primitive.clone());
        }
        operations.pop_layer(Some(layer));
        assert!(matches!(
            operations.operations[0],
            PaintOperation::StartLayer
        ));
    }

    #[test]
    fn a_group_clip_limits_where_an_effect_draws_and_not_what_it_reads() {
        let bounds = |x: f32, width: f32| Bounds {
            origin: point(ScaledPixels(x), ScaledPixels(0.)),
            size: size(ScaledPixels(width), ScaledPixels(10.)),
        };
        let quad = |x: f32, width: f32| Quad {
            bounds: bounds(x, width),
            content_mask: ContentMask {
                bounds: bounds(x, width),
            },
            background: crate::black().into(),
            ..Default::default()
        };
        let mut scene = Scene::default();
        scene.set_composite_recording(true);
        // Below the effect, in the part that it reads and doesn't draw over.
        scene.insert_primitive(quad(30., 10.));
        scene.push_composite_group();
        scene.push_layer();
        scene.set_open_layer_clip(ContentMask {
            bounds: bounds(0., 20.),
        });
        scene.insert_primitive(PaintCustom::backdrop_effect(
            std::rc::Rc::new(crate::test_effects::inversion(
                [0., 0., 50., 10.],
                [100, 100],
            )),
            ContentMask {
                bounds: bounds(0., 100.),
            },
        ));
        scene.pop_layer();
        scene.pop_composite_group();
        scene.insert_primitive(quad(25., 20.));
        scene.finish();

        let custom = scene.customs.first().expect("the effect");
        assert_eq!(custom.content_mask.bounds, bounds(0., 50.));
        let placed = custom.effect().expect("an effect");
        assert_eq!(placed.clip.bounds, bounds(0., 20.));
        assert_eq!(scene.quads.len(), 2, "what the effect reads was culled");
        assert!(scene.quads[0].order <= custom.order && custom.order < scene.quads[1].order);
        let [parent, child] = scene.composite_groups() else {
            panic!("expected the two nested groups")
        };
        assert_eq!(child.content_bounds, placed.clip.bounds);
        assert_eq!(parent.visible_bounds, placed.clip.bounds);
    }

    #[test]
    fn repeated_path_paints_reuse_live_tiles_for_the_same_scale_and_mask() {
        use crate::{PathBuilder, black, px, white};

        let build_path = || {
            let mut builder = PathBuilder::fill();
            builder.move_to(point(px(4.), px(6.)));
            builder.line_to(point(px(260.), px(6.)));
            builder.line_to(point(px(260.), px(198.)));
            builder.line_to(point(px(4.), px(198.)));
            builder.close();
            builder.build().expect("прямоугольный контур")
        };
        let mask = |x: f32, width: f32| ContentMask {
            bounds: Bounds {
                origin: point(px(x), px(0.)),
                size: size(px(width), px(250.)),
            },
        };
        let left = mask(0., 96.).scale(1.);
        let right = mask(160., 120.).scale(1.);
        let path = build_path();
        let first = PaintedPath::scaled(path.clone(), 1., left, black().into());
        let expected_first = PaintedPath::scaled(build_path(), 1., left, black().into());
        assert!(first.tile_count() > 1);

        let recolored = PaintedPath::scaled(path.clone(), 1., left, white().into());
        assert!(Arc::ptr_eq(&first.tiles, &recolored.tiles));
        assert_eq!(
            recolored,
            PaintedPath::scaled(build_path(), 1., left, white().into())
        );

        let scaled = PaintedPath::scaled(path.clone(), 1.25, left, black().into());
        assert_ne!(scaled.tiles, first.tiles);
        assert_eq!(
            scaled,
            PaintedPath::scaled(build_path(), 1.25, left, black().into())
        );
        let clipped = PaintedPath::scaled(path.clone(), 1.25, right, black().into());
        assert_ne!(clipped.tiles, scaled.tiles);
        let expected = PaintedPath::scaled(build_path(), 1.25, right, black().into());
        assert_eq!(clipped, expected);
        assert_eq!(first, expected_first);

        let mut scene = Scene::default();
        scene.insert_primitive(clipped);
        scene.insert_primitive(expected.clone());
        let previous = scene.reusable_path_tiles();
        assert_eq!(previous.len(), 1);
        scene.clear();
        let next = PaintedPath::scaled(path.clone(), 1.25, right, white().into());
        assert!(Arc::ptr_eq(&previous[0], &next.tiles));
        let released = Arc::downgrade(&next.tiles);
        drop(previous);
        drop(next);
        assert!(released.upgrade().is_none());
        let partial = PaintedPath::scaled(path.clone(), 1.25, right, black().into());
        assert_eq!(partial, expected);

        let wide = mask(0., 360.).scale(1.);
        let narrower = mask(0., 340.).scale(1.);
        let full = PaintedPath::scaled(path.clone(), 1.25, wide, black().into());
        assert!(full.tile_count() > partial.tile_count());
        assert_eq!(
            full,
            PaintedPath::scaled(build_path(), 1.25, wide, black().into())
        );
        let resized = PaintedPath::scaled(path.clone(), 1.25, narrower, black().into());
        assert!(Arc::ptr_eq(&resized.tiles, &full.tiles));
        assert_eq!(
            resized,
            PaintedPath::scaled(build_path(), 1.25, narrower, black().into())
        );
        assert_eq!(
            PaintedPath::scaled(path, 1.25, right, black().into()),
            expected
        );
    }

    /// Paints a triangle through one mask below the other.
    fn paint_in_bands(path: &crate::Path, shift: f32, color: Hsla) -> Vec<PaintedPath> {
        use crate::px;

        (1..40)
            .map(|band| {
                let mask = ContentMask {
                    bounds: Bounds {
                        origin: point(px(0.), px(band as f32 * 5. + shift)),
                        size: size(px(300.), px(5.)),
                    },
                };
                PaintedPath::scaled(path.clone(), 1.25, mask.scale(1.25), color.into())
            })
            .collect()
    }

    fn triangle() -> crate::Path {
        use crate::{PathBuilder, px};

        let mut builder = PathBuilder::fill();
        builder.move_to(point(px(4.), px(6.)));
        builder.line_to(point(px(260.), px(90.)));
        builder.line_to(point(px(4.), px(198.)));
        builder.close();
        builder.build().expect("a triangle")
    }

    #[test]
    fn the_next_frame_reuses_the_tiles_of_a_path_behind_many_masks() {
        use crate::{black, path::BINNED_PATHS, white};

        let path = triangle();
        let first = paint_in_bands(&path, 0., black());
        BINNED_PATHS.set(0);
        let mut last = paint_in_bands(&path, 0., white());
        assert_eq!(
            BINNED_PATHS.get(),
            0,
            "the next frame binned the path again"
        );
        for (first, last) in first.iter().zip(&last) {
            assert!(Arc::ptr_eq(&first.tiles, &last.tiles));
            let mut tiles = path.bin(1.25);
            tiles.retain_visible(last.content_mask().bounds);
            assert_eq!(*last.tiles, tiles);
        }
        drop(first);

        // The masks that no frame holds anymore are forgotten.
        for frame in 1..20 {
            last = paint_in_bands(&path, frame as f32 / 4., black());
        }
        assert!(path.remembered_masks() <= 2 * last.len());
        let mut tiles = path.bin(1.25);
        tiles.retain_visible(last[7].content_mask().bounds);
        assert_eq!(*last[7].tiles, tiles);

        // A later frame can paint it through fewer masks.
        drop(paint_in_bands(&path, 19. / 4., black()));
        last.truncate(1);
        last = paint_in_bands(&path, 7., black());
        assert!(path.remembered_masks() <= last.len() + 1);
    }

    #[test]
    fn a_new_path_behind_many_masks_is_not_binned_for_each() {
        use crate::{black, path::BINNED_PATHS};

        let path = triangle();
        BINNED_PATHS.set(0);
        let painted = paint_in_bands(&path, 0., black());
        // Once for the first mask, and once for all others.
        assert_eq!(BINNED_PATHS.get(), 2);
        for painted in painted {
            let mut tiles = path.bin(1.25);
            tiles.retain_visible(painted.content_mask().bounds);
            assert_eq!(*painted.tiles, tiles);
        }
    }

    #[test]
    fn a_path_outside_its_mask_is_not_binned() {
        use crate::{PathBuilder, black, path::BINNED_PATHS, px};

        let mut builder = PathBuilder::stroke(px(3.));
        builder.move_to(point(px(40.3), px(60.7)));
        builder.cubic_bezier_to(
            point(px(120.), px(140.)),
            point(px(160.), px(50.)),
            point(px(20.), px(170.)),
        );
        let path = builder.build().expect("a curve");
        let bounds = path.bin(1.25).bounds();
        let mask = |left: f32, top: f32, width: f32, height: f32| ContentMask {
            bounds: Bounds {
                origin: bounds.origin + point(ScaledPixels(left), ScaledPixels(top)),
                size: size(ScaledPixels(width), ScaledPixels(height)),
            },
        };
        let (width, height) = (bounds.size.width.0, bounds.size.height.0);
        for (is_outside, mask) in [
            (true, mask(-20., 0., 19., height)),
            (true, mask(width + 1., 0., 20., height)),
            (true, mask(0., -20., width, 19.)),
            (true, mask(0., height + 1., width, 20.)),
            (true, mask(10., 10., 0., 20.)),
            // What reaches the antialiased edge can still show a part of the path.
            (false, mask(-20., 0., 19.75, height)),
            (false, mask(0., height + 0.25, width, 20.)),
            (false, mask(10., 10., 20., 20.)),
        ] {
            BINNED_PATHS.set(0);
            let painted = PaintedPath::scaled(path.clone(), 1.25, mask, black().into());
            assert_eq!(BINNED_PATHS.get(), usize::from(!is_outside), "{mask:?}");
            let mut tiles = path.bin(1.25);
            tiles.retain_visible(mask.bounds);
            assert_eq!(*painted.tiles, tiles, "{mask:?}");

            let mut scene = Scene::default();
            scene.insert_primitive(painted);
            assert_eq!(scene.paths.is_empty(), is_outside, "{mask:?}");
        }
    }

    #[gpui::test]
    fn uncached_root_reuses_path_tiles_across_frames(cx: &mut crate::TestAppContext) {
        use crate::{AppContext as _, IntoElement, PathBuilder, Styled as _, black, px, white};
        use std::sync::Weak;

        struct Root {
            path: Path,
            color: Hsla,
        }

        impl crate::Render for Root {
            fn render(
                &mut self,
                _: &mut crate::Window,
                _: &mut crate::Context<Self>,
            ) -> impl IntoElement {
                let path = self.path.clone();
                let color = self.color;
                crate::canvas(
                    |_, _, _| {},
                    move |_, _, window, _| window.paint_path(path, color),
                )
                .size_full()
            }
        }

        let mut builder = PathBuilder::fill();
        builder.move_to(point(px(4.), px(4.)));
        builder.line_to(point(px(64.), px(4.)));
        builder.line_to(point(px(4.), px(64.)));
        builder.close();
        let path = builder.build().expect("треугольный контур");
        let window = cx.add_window(|_, _| Root {
            path,
            color: black(),
        });
        cx.update_window(window.into(), |root, window, cx| {
            window.refresh();
            window.draw(cx).clear(cx);
            let first = &window.rendered_frame.scene.paths[0];
            assert_eq!(first.paint.color, Background::from(black()));
            let tiles = Arc::downgrade(&first.tiles);

            root.downcast::<Root>()
                .unwrap()
                .update(cx, |root, _| root.color = white());
            window.refresh();
            window.draw(cx).clear(cx);
            let second = &window.rendered_frame.scene.paths[0];
            assert_eq!(second.paint.color, Background::from(white()));
            assert!(Weak::ptr_eq(&tiles, &Arc::downgrade(&second.tiles)));
        })
        .unwrap();
    }

    #[test]
    fn paint_operation_is_compact_and_replays_merged_primitives_and_flat_layers() {
        assert!(
            std::mem::size_of::<PaintOperation<u64>>() <= 32,
            "PaintOperation<u64> grew to {} bytes",
            std::mem::size_of::<PaintOperation<u64>>()
        );
        assert!(
            std::mem::size_of::<FlatLayerHeader>() <= 24,
            "FlatLayerHeader grew to {} bytes",
            std::mem::size_of::<FlatLayerHeader>()
        );

        let bounds = Bounds {
            origin: point(ScaledPixels(10.), ScaledPixels(20.)),
            size: size(ScaledPixels(30.), ScaledPixels(40.)),
        };
        let mask = ContentMask { bounds };
        let make_tile = |id: u32, kind: crate::AtlasTextureKind| AtlasTile {
            texture_id: AtlasTextureId { index: 0, kind },
            tile_id: crate::TileId(id),
            padding: 0,
            bounds: Bounds::default(),
        };
        let mono_tile = make_tile(1, crate::AtlasTextureKind::Monochrome);
        let poly_tile = make_tile(2, crate::AtlasTextureKind::Polychrome);
        let anim_tile = make_tile(3, crate::AtlasTextureKind::Monochrome);
        let quad = Quad {
            order: 0,
            bounds,
            content_mask: mask,
            background: crate::black().into(),
            ..Default::default()
        };
        let shadow = Shadow {
            order: 0,
            blur_radius: ScaledPixels(4.),
            bounds,
            shape_bounds: bounds,
            content_mask: mask,
            color: crate::black(),
            corner_radii: Corners::default(),
            shape_corner_radii: Corners::default(),
            inset: Default::default(),
            corner_curve: Default::default(),
            pad: 0,
        };
        let mono = MonochromeSprite {
            order: 0,
            animation: SpriteAnimationId::NONE,
            tile: mono_tile,
            bounds,
            content_mask: mask,
            color: crate::white(),
            transformation: TransformationMatrix::unit(),
        };
        let poly = PolychromeSprite {
            order: 0,
            grayscale: false.into(),
            opacity: 1.,
            bounds,
            content_mask: mask,
            corner_radii: Corners::default(),
            tile: poly_tile,
            corner_curve: Default::default(),
            pad: 0,
        };
        let anim_sprite = MonochromeSprite {
            tile: anim_tile,
            ..mono
        };
        let timed = TimedTransformation::new(Duration::from_secs(1)).to(
            crate::Transformation::translate(point(crate::px(50.), crate::px(0.))),
        );
        let anim = SpriteAnimation::new(timed, point(crate::px(4.), crate::px(4.)), 1.);

        let mut ops: PaintOperations = PaintOperations::default();
        ops.push_primitive(quad.into());
        ops.push_primitive(shadow.into());
        ops.push_primitive(mono.into());
        let mut layer = ops.push_layer();
        layer.record_primitive(&quad.into(), bounds);
        ops.push_primitive(quad.into());
        layer.record_primitive(&shadow.into(), bounds);
        ops.push_primitive(shadow.into());
        layer.record_primitive(&mono.into(), bounds);
        ops.push_primitive(mono.into());
        ops.pop_layer(Some(layer));
        ops.push_primitive(poly.into());
        ops.push_animated_sprite(anim_sprite, anim);

        // Consecutive non-sprite primitives merge into one Primitives op both outside and inside FlatLayer.
        assert_eq!(ops.primitives.len(), 5);
        assert!(matches!(
            ops.operations.as_slice(),
            [
                PaintOperation::Primitives(SpriteRun { start: 0, end: 2 }),
                PaintOperation::MonochromeSprites(SpriteRun { start: 0, end: 1 }),
                PaintOperation::FlatLayer(FlatLayerHeader { len: 2, .. }),
                PaintOperation::Primitives(SpriteRun { start: 2, end: 4 }),
                PaintOperation::MonochromeSprites(SpriteRun { start: 1, end: 2 }),
                PaintOperation::EndLayer,
                PaintOperation::Primitives(SpriteRun { start: 4, end: 5 }),
                PaintOperation::AnimatedSprite(_),
            ]
        ));

        let tiles: Vec<_> = ops.tiles().collect();
        assert_eq!(tiles.len(), 4);
        assert!(tiles.contains(&mono_tile));
        assert!(tiles.contains(&poly_tile));
        assert!(tiles.contains(&anim_tile));

        let mut replayed = Scene::default();
        replayed.replay_operations(&ops, &mut |_, _| {});
        replayed.finish();
        assert_eq!(replayed.quads.len(), 2);
        assert_eq!(replayed.shadows.len(), 2);
        assert_eq!(replayed.monochrome_sprites.len(), 3);
        assert_eq!(replayed.polychrome_sprites.len(), 1);
    }

    #[test]
    fn direct_flat_layers_skip_staging_buffer_and_match_orders() {
        let mut scene = Scene::default();
        let mut staged = Scene::default();

        // Empty flat layer is culled on pop without touching staging buffers.
        scene.push_layer();
        scene.pop_layer();
        staged.push_staged_layer();
        staged.pop_layer();
        assert_eq!(scene.culled_layers(), 1);
        assert_eq!(scene.culled_layers(), staged.culled_layers());

        // Single-lane monochrome sprite layers (text lines).
        for row in 0..4 {
            scene.push_layer();
            staged.push_staged_layer();
            for col in 0..8u32 {
                let mut sprite = make_mono_at(col as f32 * 10.0, row as f32 * 20.0, 0);
                sprite.tile.tile_id = crate::TileId(row as u32 * 8 + col);
                scene.insert_primitive(sprite);
                staged.insert_primitive(sprite);
            }
            scene.pop_layer();
            staged.pop_layer();
        }

        // Single-lane quad layer overlapping row 0.
        scene.push_layer();
        staged.push_staged_layer();
        let overlap_quad = test_quad(0.0, 0.0, 40.0, 20.0, 0.5);
        scene.insert_primitive(overlap_quad);
        staged.insert_primitive(overlap_quad);
        scene.pop_layer();
        staged.pop_layer();

        // Multi-lane layer with quad, underline, and monochrome sprite.
        scene.push_layer();
        staged.push_staged_layer();
        let multi_quad = test_quad(10.0, 10.0, 30.0, 30.0, 0.5);
        let multi_underline = underline(10.0);
        let multi_sprite = make_mono_at(15.0, 15.0, 1);
        scene.insert_primitive(multi_quad);
        scene.insert_primitive(multi_underline);
        scene.insert_primitive(multi_sprite);
        staged.insert_primitive(multi_quad);
        staged.insert_primitive(multi_underline);
        staged.insert_primitive(multi_sprite);
        scene.pop_layer();
        staged.pop_layer();

        // Flat layers must never allocate staging buffers.
        assert_eq!(scene.layer_primitives.capacity(), 0);
        assert_eq!(scene.layers.capacity(), 0);
        assert_eq!(scene.layer_stack.capacity(), 0);

        scene.finish();
        staged.finish();
        assert_eq!(scene.quads, staged.quads);
        assert_eq!(scene.underlines, staged.underlines);
        assert_eq!(scene.monochrome_sprites, staged.monochrome_sprites);
    }

    #[test]
    fn direct_layer_spills_cleanly_on_nested_layers_barriers_and_replay() {
        let native_view = PaintNativeView {
            order: 0,
            id: NativeViewId::for_test(7),
            hitbox_id: HitboxId::placeholder(),
            bounds: square(0.),
            content_mask: ContentMask { bounds: square(0.) },
            background: Hsla::default(),
        };
        let backdrop = PaintCustom::backdrop_effect(
            Rc::new(BackdropEffect {
                bounds: square(0.),
                textures: Vec::new(),
                steps: Vec::new(),
            }),
            ContentMask { bounds: square(0.) },
        );

        let build = |use_staged: bool| {
            let mut scene = Scene::default();
            let open_root = |scene: &mut Scene| {
                if use_staged {
                    scene.push_staged_layer();
                } else {
                    scene.push_layer();
                }
            };

            // 1. Spill on nested push_layer with primitives before, inside, and after child.
            open_root(&mut scene);
            scene.insert_primitive(test_quad(0.0, 0.0, 20.0, 20.0, 0.5));
            scene.insert_primitive(make_mono_at(5.0, 5.0, 0));
            scene.push_layer();
            scene.insert_primitive(test_quad(2.0, 2.0, 15.0, 15.0, 0.5));
            scene.pop_layer();
            scene.insert_primitive(test_quad(4.0, 4.0, 10.0, 10.0, 0.5));
            scene.pop_layer();

            // 2. Spill on NativeView barrier (plus duplicate ID ignored) and animated sprite.
            open_root(&mut scene);
            scene.insert_primitive(test_quad(0.0, 0.0, 12.0, 12.0, 0.5));
            let timed = TimedTransformation::new(Duration::from_secs(1)).to(
                crate::Transformation::translate(point(crate::px(10.), crate::px(0.))),
            );
            scene.insert_animated_sprite(
                make_mono_at(0.0, 0.0, 0),
                SpriteAnimation::new(timed, point(crate::px(4.), crate::px(4.)), 1.),
            );
            scene.insert_primitive(native_view);
            scene.insert_primitive(native_view);
            scene.insert_primitive(test_quad(0.0, 0.0, 12.0, 12.0, 0.5));
            scene.pop_layer();

            // 3. Spill on backdrop PaintCustom barrier.
            open_root(&mut scene);
            scene.insert_primitive(test_quad(0.0, 0.0, 12.0, 12.0, 0.5));
            scene.insert_primitive(backdrop.clone());
            scene.insert_primitive(test_quad(0.0, 0.0, 12.0, 12.0, 0.5));
            scene.pop_layer();

            // 4. Spill when replaying a FlatLayer inside an open DirectLayer.
            let mut ops: PaintOperations = PaintOperations::default();
            let mut flat = ops.push_layer();
            let inner_quad = test_quad(0.0, 0.0, 8.0, 8.0, 0.5);
            flat.record_primitive(&inner_quad.into(), inner_quad.bounds);
            ops.push_primitive(inner_quad.into());
            ops.pop_layer(Some(flat));

            open_root(&mut scene);
            scene.insert_primitive(test_quad(0.0, 0.0, 12.0, 12.0, 0.5));
            scene.replay_operations(&ops, &mut |_, _| {});
            scene.pop_layer();

            scene.finish();
            scene
        };

        let direct = build(false);
        let staged = build(true);
        assert_eq!(direct.quads, staged.quads);
        assert_eq!(direct.monochrome_sprites, staged.monochrome_sprites);
        assert_eq!(direct.native_views.len(), 1);
        assert_eq!(direct.native_views[0].order, staged.native_views[0].order);
        assert_eq!(direct.customs.len(), 1);
        assert_eq!(direct.customs[0].order, staged.customs[0].order);
    }
}
