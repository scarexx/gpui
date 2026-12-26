pub(crate) mod a11y;
#[cfg(test)]
mod content_scale_tests;
mod dispatch;
#[cfg(test)]
mod dispatch_node_tests;
mod focus;
mod frame_records;
mod hover_readers;
mod image_atlas;
mod native_view;
mod painted_lines;
mod prompts;
#[cfg(test)]
mod redraw_tests;
mod replay;
#[cfg(test)]
mod scroll_tests;
mod style;
mod tab_reveal;
mod tab_stop;
mod waiting_text;

pub use a11y::A11ySubtreeBuilder;
pub(crate) use focus::{FocusGeneration, WindowFocusEvent};
pub use focus::{FocusOutEvent, Focusable};
pub use native_view::NativeView;
pub use prompts::*;
pub(crate) use replay::PrepaintedView;
#[cfg(debug_assertions)]
pub use style::DebugBelow;

#[cfg(feature = "profiler")]
use crate::DebugFrameOverlayMode;
#[cfg(any(feature = "inspector", debug_assertions))]
use crate::Inspector;
#[cfg(any(target_os = "linux", target_os = "freebsd"))]
use crate::WindowDecorations;
#[cfg(feature = "profiler")]
use crate::profiler;
use crate::subscription::SingleSubscriberSet;
use crate::taffy::{LeafMeasurement, TaffyLayoutEngine};
use crate::{
    Action, AnyElement, AnyImageCache, AnyTooltip, AnyView, App, AppContext, Asset,
    AsyncWindowContext, AtlasKey, AtlasTile, AvailableSpace, BackdropEffect, Background,
    BorderStyle, Bounds, BoxShadow, Capslock, ClipboardEntry, ContentMask, Context, CornerCurve,
    Corners, CursorHideMode, CursorStyle, Decorations, DevicePixels, DisplayId, Edges,
    EffectEntryPoints, EffectShader, EffectState, Entity, EntityId, EventEmitter, ExternalContent,
    ExternalContentKinds, FileDropEvent, FocusHandle, FocusId, FontId, Global, GlobalElementId,
    GlyphId, GpuSpecs, HitboxId, Hsla, InputHandler, InputPreference, IsZero, KeyBinding,
    KeyContext, KeyDownEvent, KeyEvent, Keystroke, LayoutId, Modifiers, ModifiersChangedEvent,
    MonochromeSprite, MouseButton, MouseEvent, MouseMoveEvent, MouseUpEvent, NativeViewId,
    OperatingSystem, PaintCustom, PaintedPath, Path, Pixels, PlatformAtlas, PlatformDisplay,
    PlatformInput, PlatformInputHandler, PlatformWindow, Point, PolychromeSprite, Priority,
    PromptButton, PromptLevel, Quad, Rems, Render, RenderGlyphParams, RenderImage, RenderSvgParams,
    ResizeEdge, SMOOTH_SVG_SCALE_FACTOR, SUBPIXEL_VARIANTS_X, SUBPIXEL_VARIANTS_Y, ScaledPixels,
    Scene, Shadow, SharedString, Size, SpriteAnimationId, StrikethroughStyle, Style,
    SubpixelSprite, Subscription, Task, TextInputConfiguration, TextInputStateChange,
    TextRenderingMode, TextStyle, TextStyleRefinement, ThermalState, TransformationMatrix,
    Underline, UnderlineStyle, WindowAppearance, WindowBackgroundAppearance, WindowBounds,
    WindowControls, WindowInsets, WindowOptions, WindowParams, WindowTextSystem, WindowVisibility,
    app::{AccessRecording, Effect},
    arena::Arena,
    buffer_retention::{BufferRetention, min_capacity_for, shrink_map, shrink_set, shrink_vec},
    element::PathHash,
    elements::{EnclosingGroup, GroupHitbox, GroupHitboxes},
    key_dispatch::{DispatchNodeId, DispatchResult, DispatchTree, Replay},
    point,
    prelude::*,
    px, rems,
    scene::{GlyphSprite, SpriteAnimation},
    size,
    svg_renderer::SvgContent,
    text_system::{GlyphKey, LineLayoutIndex},
    transparent_black,
};
#[cfg(target_os = "macos")]
use crate::{SystemWindowTab, SystemWindowTabController};

use crate::gestures::{GestureTuning, RecognizedTouchGesture, TouchGestureRecognizer};
use crate::interactive::TouchEvent;
use anyhow::{Context as _, Result, anyhow};
use derive_more::{Deref, DerefMut};
use futures::channel::oneshot;
use gpui_scheduler::Instant;
use gpui_util::{
    ResultExt,
    collections::{FxHashMap, FxHashSet},
    measure, post_inc,
};
#[cfg(any(target_os = "macos", target_os = "ios"))]
use objc2_core_foundation::CFRetained;
#[cfg(any(target_os = "macos", target_os = "ios"))]
use objc2_core_video::CVPixelBuffer;
use raw_window_handle::{HandleError, HasDisplayHandle, HasWindowHandle};
use refineable::Refineable;
use smallvec::SmallVec;
use std::{
    any::{Any, TypeId},
    borrow::Cow,
    cell::{Cell, LazyCell, RefCell},
    cmp::Reverse,
    collections::BinaryHeap,
    fmt::{Debug, Display},
    hash::{Hash, Hasher},
    marker::PhantomData,
    mem,
    ops::{ControlFlow, Index, IndexMut, Range},
    rc::Rc,
    sync::{Arc, atomic::AtomicBool},
    thread::AccessError,
    time::Duration,
};
use uuid::Uuid;

use dispatch::PathKeyboardListeners;
use focus::AnyWindowFocusListener;
use frame_records::{
    CheckoutSlot, DeferredDrawId, DragOverHoverBinding, ElementStateId, FrameRecordId,
    FrameRecords, FrameRecordsCheckpoint, FreedRecords, HoverStyleBinding,
};
use image_atlas::{ImageTileKey, MAX_INACTIVE_IMAGE_ATLAS_BYTES, WindowImageAtlasCache};
use native_view::NativeViewState;
use tab_stop::TabStopMap;

use self::a11y::A11y;
#[cfg(not(target_family = "wasm"))]
use self::a11y::ROOT_NODE_ID;
use crate::util::{
    ceil_to_device_pixel, floor_to_device_pixel, round_half_toward_zero,
    round_half_toward_zero_f64, round_stroke_to_device_pixel, round_to_device_pixel,
};

/// Default window size used when no explicit size is provided.
pub const DEFAULT_WINDOW_SIZE: Size<Pixels> = size(px(1536.), px(1095.));

impl Rems {
    /// Convert from pixels to Rem
    pub fn from_pixels(length: Pixels, window: &Window) -> Self {
        Self(length / window.rem_size())
    }
}

/// Represents the two different phases when dispatching events.
#[derive(Default, Copy, Clone, Debug, Eq, PartialEq)]
pub enum DispatchPhase {
    /// After the capture phase comes the bubble phase, in which mouse event listeners are
    /// invoked front to back and keyboard event listeners are invoked from the focused element
    /// to the root of the element tree. This is the phase you'll most commonly want to use when
    /// registering event listeners.
    #[default]
    Bubble,
    /// During the initial capture phase, mouse event listeners are invoked back to front, and keyboard
    /// listeners are invoked from the root of the tree downward toward the focused element. This phase
    /// is used for special purposes such as clearing the "pressed" state for click events. If
    /// you stop event propagation during this phase, you need to know what you're doing. Handlers
    /// outside of the immediate region may rely on detecting non-local events during this phase.
    Capture,
}

impl DispatchPhase {
    /// Returns true if this represents the "bubble" phase.
    #[inline]
    pub fn bubble(self) -> bool {
        self == DispatchPhase::Bubble
    }

    /// Returns true if this represents the "capture" phase.
    #[inline]
    pub fn capture(self) -> bool {
        self == DispatchPhase::Capture
    }
}

struct WindowInvalidatorInner {
    #[cfg(feature = "profiler")]
    window_id: WindowId,
    dirty: bool,
    draw_phase: DrawPhase,
    notified_views: Vec<EntityId>,
    notified_views_retention: BufferRetention,
    notified_view_ids: FxHashSet<EntityId>,
    notified_view_ids_retention: BufferRetention,
    update_count: usize,
    #[cfg(feature = "profiler")]
    frame_dirty: FrameDirtyAccumulator,
    platform_waker: Option<Rc<dyn Fn()>>,
}

/// Per-frame invalidation bookkeeping, drained at draw time and emitted to the
/// frame profiler. Tracks when the current frame first became dirty and how
/// many invalidations were coalesced into it, whenever the profiler is
/// compiled in. Retention of the resulting per-frame records is what
/// `profiler::trace_enabled()` controls, not this measurement.
#[cfg(feature = "profiler")]
#[derive(Default)]
struct FrameDirtyAccumulator {
    dirty_at: Option<Instant>,
    invalidations: u64,
}

#[derive(Clone)]
pub(crate) struct WindowInvalidator {
    inner: Rc<RefCell<WindowInvalidatorInner>>,
}

impl WindowInvalidator {
    pub(crate) fn new(#[allow(unused_variables)] window_id: WindowId) -> Self {
        WindowInvalidator {
            inner: Rc::new(RefCell::new(WindowInvalidatorInner {
                #[cfg(feature = "profiler")]
                window_id,
                dirty: true,
                draw_phase: DrawPhase::None,
                notified_views: Vec::new(),
                notified_views_retention: BufferRetention::default(),
                notified_view_ids: FxHashSet::default(),
                notified_view_ids_retention: BufferRetention::default(),
                update_count: 0,
                #[cfg(feature = "profiler")]
                frame_dirty: FrameDirtyAccumulator::default(),
                platform_waker: None,
            })),
        }
    }

    pub(crate) fn invalidate_view(&self, entity: EntityId, cx: &mut App) -> bool {
        // Observers still need the change when this frame can render it.
        cx.push_effect(Effect::Notify { emitter: entity });
        self.invalidate_view_locally(entity, cx)
    }

    pub(crate) fn invalidate_view_locally(&self, entity: EntityId, _cx: &mut App) -> bool {
        let mut inner = self.inner.borrow_mut();
        inner.update_count += 1;
        if inner.notified_view_ids.insert(entity) {
            inner.notified_views.push(entity);
        }
        if inner.draw_phase.can_schedule_frame() {
            #[cfg(feature = "profiler")]
            let dirty_at = Self::record_frame_dirty(&mut inner, || _cx.background_executor().now());
            let became_dirty = !inner.dirty;
            inner.dirty = true;
            let waker = became_dirty.then(|| inner.platform_waker.clone()).flatten();
            #[cfg(feature = "profiler")]
            let window_id = inner.window_id;
            drop(inner);
            #[cfg(feature = "profiler")]
            if became_dirty {
                profiler::journal::record_frame_pending(window_id, dirty_at);
            }
            if let Some(waker) = waker {
                waker();
            }
            true
        } else {
            false
        }
    }

    pub(crate) fn is_dirty(&self) -> bool {
        self.inner.borrow().dirty
    }

    /// Marks the window dirty or clean. `now` reads the clock of the window's
    /// app scheduler, for timestamping when the frame became dirty.
    pub(crate) fn set_dirty(
        &self,
        dirty: bool,
        #[cfg(feature = "profiler")] now: impl FnOnce() -> Instant,
    ) {
        let mut inner = self.inner.borrow_mut();
        let became_dirty = dirty && !inner.dirty;
        inner.dirty = dirty;
        if dirty {
            inner.update_count += 1;
        }
        #[cfg(feature = "profiler")]
        let dirty_at = dirty.then(|| Self::record_frame_dirty(&mut inner, now));
        let waker = became_dirty.then(|| inner.platform_waker.clone()).flatten();
        #[cfg(feature = "profiler")]
        let window_id = inner.window_id;
        drop(inner);
        #[cfg(feature = "profiler")]
        if became_dirty && let Some(dirty_at) = dirty_at {
            profiler::journal::record_frame_pending(window_id, dirty_at);
        }
        if let Some(waker) = waker {
            waker();
        }
    }

    pub(crate) fn set_platform_waker(&self, waker: Option<Rc<dyn Fn()>>) {
        let mut inner = self.inner.borrow_mut();
        inner.platform_waker = waker;
        let waker = inner.dirty.then(|| inner.platform_waker.clone()).flatten();
        drop(inner);
        if let Some(waker) = waker {
            waker();
        }
    }

    /// Wakes the platform's frame-request source so a frame request is
    /// delivered even if the platform stops requesting frames for idle
    /// windows. No-op on platforms without a frame waker.
    pub(crate) fn wake_platform(&self) {
        let waker = self.inner.borrow().platform_waker.clone();
        if let Some(waker) = waker {
            waker();
        }
    }

    pub(crate) fn set_phase(&self, phase: DrawPhase) {
        self.inner.borrow_mut().draw_phase = phase
    }

    pub(crate) fn update_count(&self) -> usize {
        self.inner.borrow().update_count
    }

    #[cfg(feature = "profiler")]
    fn record_frame_dirty(
        inner: &mut WindowInvalidatorInner,
        now: impl FnOnce() -> Instant,
    ) -> Instant {
        let dirty_at = *inner.frame_dirty.dirty_at.get_or_insert_with(now);
        inner.frame_dirty.invalidations += 1;
        dirty_at
    }

    #[cfg(feature = "profiler")]
    fn take_frame_dirty(&self) -> FrameDirtyAccumulator {
        mem::take(&mut self.inner.borrow_mut().frame_dirty)
    }

    pub(crate) fn not_drawing(&self) -> bool {
        self.inner.borrow().draw_phase == DrawPhase::None
    }

    /// See [`DrawPhase::can_schedule_frame`].
    pub(crate) fn can_schedule_frame(&self) -> bool {
        self.inner.borrow().draw_phase.can_schedule_frame()
    }

    pub(crate) fn is_paint(&self) -> bool {
        matches!(self.inner.borrow().draw_phase, DrawPhase::Paint)
    }

    #[track_caller]
    pub(crate) fn debug_assert_paint(&self) {
        debug_assert!(
            matches!(self.inner.borrow().draw_phase, DrawPhase::Paint),
            "this method can only be called during paint"
        );
    }

    #[track_caller]
    pub(crate) fn debug_assert_prepaint(&self) {
        debug_assert!(
            matches!(self.inner.borrow().draw_phase, DrawPhase::Prepaint),
            "this method can only be called during request_layout, or prepaint"
        );
    }

    #[track_caller]
    pub(crate) fn debug_assert_paint_or_prepaint(&self) {
        debug_assert!(
            matches!(
                self.inner.borrow().draw_phase,
                DrawPhase::Paint | DrawPhase::Prepaint
            ),
            "this method can only be called during request_layout, prepaint, or paint"
        );
    }
}

/// The views laid out inside an element.
pub(crate) type LaidOutViews = SmallVec<[EntityId; 2]>;

type AnyObserver = Box<dyn FnMut(&mut Window, &mut App) -> bool + 'static>;

impl SingleSubscriberSet<AnyObserver> {
    pub(crate) fn observe_view<T: 'static>(
        &self,
        cx: &Context<T>,
        mut callback: impl FnMut(&mut T, &mut Window, &mut Context<T>) + 'static,
    ) -> Subscription {
        let view = cx.weak_entity();
        self.insert(Box::new(move |window, cx| {
            view.update(cx, |view, cx| callback(view, window, cx))
                .is_ok()
        }))
    }
}

thread_local! {
    /// Fallback arena used when no app-specific arena is active.
    /// In production, each window draw sets CURRENT_ELEMENT_ARENA to the app's arena.
    pub(crate) static ELEMENT_ARENA: RefCell<Arena> = RefCell::new(Arena::new(1024 * 1024));

    /// Points to the current App's element arena during draw operations.
    /// This allows multiple test Apps to have isolated arenas, preventing
    /// cross-session corruption when the scheduler interleaves their tasks.
    static CURRENT_ELEMENT_ARENA: Cell<Option<*const RefCell<Arena>>> = const { Cell::new(None) };
}

/// Whether a window draw is currently in progress on this thread.
///
/// This holds exactly while an `ElementArenaScope` is active: nested scopes
/// restore the previous (still set) arena pointer, so `CURRENT_ELEMENT_ARENA`
/// is `Some` from the outermost draw's start to its end.
///
/// The `on_request_frame` callback uses this to defer draw requests that
/// arrive re-entrantly while a draw is already on the stack (e.g. via nested
/// message pumping in the Windows window procedure), instead of running a
/// nested draw or panicking on the already-borrowed App.
pub(crate) fn draw_in_progress() -> bool {
    CURRENT_ELEMENT_ARENA.with(|current| current.get().is_some())
}

/// Allocates an element in the current arena. Uses the app-specific arena if one
/// is active (during draw), otherwise falls back to the thread-local ELEMENT_ARENA.
#[inline(always)]
pub(crate) fn with_element_arena<R>(callback: impl FnOnce(&mut Arena) -> R) -> R {
    let mut callback = Some(callback);
    let mut result = None;
    let access = with_element_arena_erased(&mut |arena| {
        result = Some(callback.take().expect("arena callback runs once")(arena));
    });
    drop(callback);
    access.expect("cannot access a Thread Local Storage value during or after destruction");
    result.expect("arena callback produces a result")
}

/// Scope guard that sets CURRENT_ELEMENT_ARENA for the duration of a draw
/// operation and tracks the arena's scope depth, so that a nested draw's
/// `ArenaClearNeeded::clear` is deferred rather than freeing memory the outer
/// draw still references (see `Arena::clear`).
///
/// Call [`ElementArenaScope::exit`] with the same arena that was entered to
/// obtain the [`ArenaClearNeeded`] token the draw now owes; requiring `exit`
/// makes it impossible to request a clear before the scope has ended. The
/// scope's teardown — restoring the thread-local and balancing `begin_scope`
/// with `end_scope` — happens in `Drop`, so the arena's scope depth stays
/// balanced on every path, including when a panic unwinds a draw before `exit`
/// is reached. (If teardown lived only in `exit`, such a panic would leave the
/// scope depth permanently elevated and defer every future clear, leaking
/// memory unboundedly.)
pub(crate) struct ElementArenaScope {
    /// The entered arena: compared against the argument in `exit`, and
    /// dereferenced in `Drop` to end its scope (see the SAFETY note there).
    entered: *const RefCell<Arena>,
    previous: Option<*const RefCell<Arena>>,
    exited: bool,
}

impl ElementArenaScope {
    /// Enter a scope where element allocations use the given arena.
    pub(crate) fn enter(arena: &RefCell<Arena>) -> Self {
        arena.borrow_mut().begin_scope();
        let previous = CURRENT_ELEMENT_ARENA.with(|current| {
            let prev = current.get();
            current.set(Some(arena as *const RefCell<Arena>));
            prev
        });
        Self {
            entered: arena as *const RefCell<Arena>,
            previous,
            exited: false,
        }
    }

    /// End the scope: restores the previously-current arena and ends the
    /// arena's clear-deferral scope. Returns the token for the arena clear the
    /// draw now owes; producing it here makes it impossible to request a clear
    /// before the scope has ended (which would be silently deferred forever).
    ///
    /// Panics if passed a different arena than was entered: ending the scope
    /// of the wrong arena would unbalance two arenas' scope depths, allowing
    /// one of them to clear while a draw still references its memory.
    pub(crate) fn exit(mut self, arena: &RefCell<Arena>) -> ArenaClearNeeded {
        assert!(
            std::ptr::eq(self.entered, arena),
            "ElementArenaScope::exit called with a different arena than was entered"
        );
        self.exited = true;
        // Teardown (restoring the thread-local and ending the arena's
        // clear-deferral scope) runs in `Drop`, which fires both here — `self`
        // is dropped as `exit` returns, before the token reaches the caller —
        // and when a panic unwinds the draw before `exit` is reached.
        ArenaClearNeeded::new(arena)
    }
}

impl Drop for ElementArenaScope {
    fn drop(&mut self) {
        // Teardown lives here (rather than in `exit`) so it runs exactly once on
        // every path: `exit` consumes and drops the guard on the normal path,
        // and unwinding drops it on the panic path. Balancing `begin_scope` here
        // keeps the arena's scope depth correct even when a draw panics; if this
        // only happened in `exit`, a panic between `enter` and `exit` would leave
        // the depth elevated and defer every future clear.
        CURRENT_ELEMENT_ARENA.with(|current| {
            current.set(self.previous);
        });
        // SAFETY: `entered` came from a `&RefCell<Arena>` in `enter`, and the
        // arena (owned by the `App` being drawn) outlives this guard on both the
        // normal and unwinding paths, since the guard is a local of the draw.
        unsafe { &*self.entered }.borrow_mut().end_scope();
        if !self.exited && !std::thread::panicking() {
            debug_assert!(false, "ElementArenaScope dropped without calling exit()");
            log::error!(
                "ElementArenaScope dropped without calling exit(); \
                 the arena clear for this draw was never requested"
            );
        }
    }
}

/// Returned when the element arena has been used and so must be cleared before the next draw.
#[must_use]
pub struct ArenaClearNeeded {
    /// Identity of the arena that was drawn into. Only ever compared against
    /// another pointer in `clear`; never dereferenced.
    arena: *const RefCell<Arena>,
}

impl ArenaClearNeeded {
    /// Create a new ArenaClearNeeded token for the App whose arena was drawn
    /// into. Private: the only way to obtain one is [`ElementArenaScope::exit`].
    fn new(arena: &RefCell<Arena>) -> Self {
        Self {
            arena: arena as *const RefCell<Arena>,
        }
    }

    /// Clear the element arena of the App the draw ran against. If an enclosing
    /// draw is still in progress (this draw was nested inside it), the clear is
    /// deferred to the enclosing draw's own `ArenaClearNeeded` so that its live
    /// allocations aren't freed.
    ///
    /// Panics if passed a different App than the draw ran against, since
    /// clearing another App's arena could free memory its draws still
    /// reference.
    pub fn clear(self, cx: &mut App) {
        assert!(
            std::ptr::eq(self.arena, &*cx.element_arena),
            "ArenaClearNeeded::clear called with a different App than the draw ran against"
        );
        RefCell::borrow_mut(&cx.element_arena).clear();
    }
}

/// ManagedView is a view (like a Modal, Popover, Menu, etc.)
/// where the lifecycle of the view is handled by another view.
pub trait ManagedView: Focusable + EventEmitter<DismissEvent> + Render {}

impl<M: Focusable + EventEmitter<DismissEvent> + Render> ManagedView for M {}

/// Emitted by implementers of [`ManagedView`] to indicate the view should be dismissed, such as when a view is presented as a modal.
pub struct DismissEvent;

type FrameCallback = Box<dyn FnOnce(&mut Window, &mut App)>;

pub(crate) enum AnyMouseListener {
    Window(Box<dyn FnMut(&dyn Any, DispatchPhase, &mut Window, &mut App)>),
    Element(Box<ElementMouseListener>),
}

/// Keep the prepainted hitbox with its exact clip edges in the callback's allocation.
pub(crate) struct ElementMouseListener<
    F: ?Sized = dyn Fn(&dyn Any, DispatchPhase, &RecordedHitbox, &mut Window, &mut App),
> {
    pub(crate) hitbox: Option<RecordedHitbox>,
    callback: F,
}

impl ElementMouseListener {
    pub(crate) fn new<E: MouseEvent>(
        listener: impl Fn(&E, DispatchPhase, &RecordedHitbox, &mut Window, &mut App) + 'static,
    ) -> Box<Self> {
        Box::new(ElementMouseListener {
            hitbox: None,
            callback: move |event: &dyn Any,
                            phase,
                            hitbox: &RecordedHitbox,
                            window: &mut Window,
                            cx: &mut App| {
                if let Some(event) = event.downcast_ref() {
                    listener(event, phase, hitbox, window, cx);
                }
            },
        })
    }
}

impl AnyMouseListener {
    fn dispatch(
        &mut self,
        event: &dyn Any,
        phase: DispatchPhase,
        window: &mut Window,
        cx: &mut App,
    ) {
        match self {
            Self::Window(listener) => listener(event, phase, window, cx),
            Self::Element(listener) => {
                let hitbox = listener
                    .hitbox
                    .as_ref()
                    .expect("listener registered without a hitbox");
                (listener.callback)(event, phase, hitbox, window, cx);
            }
        }
    }
}

#[derive(Clone)]
pub(crate) struct CursorStyleRequest {
    pub(crate) hitbox_id: Option<HitboxId>,
    pub(crate) style: CursorStyle,
}

#[derive(Default)]
pub(crate) struct HitTest {
    pub(crate) ids: SmallVec<[HitboxId; 8]>,
    pub(crate) hover_hitbox_count: usize,
    remaining_comparisons: Cell<usize>,
    positions: RefCell<FxHashMap<HitboxId, usize>>,
}

impl HitTest {
    fn contains(&self, id: HitboxId, count: usize) -> bool {
        // Для небольших перекрытий линейный поиск обходится без выделения памяти.
        const LINEAR_SEARCH_LIMIT: usize = 32;
        if count <= LINEAR_SEARCH_LIMIT {
            return self.ids[..count].contains(&id);
        }

        // Строим индекс, только когда суммарный поиск уже стоил полного прохода.
        let remaining = self.remaining_comparisons.get();
        if remaining > 0 {
            let found = self.ids[..count]
                .iter()
                .position(|&candidate| candidate == id);
            let compared = found.map_or(count, |index| index + 1);
            self.remaining_comparisons
                .set(remaining.saturating_sub(compared));
            return found.is_some();
        }

        // Прокрутка видит весь список, наведение только его начало. Порядок нужен инспектору.
        let mut positions = self.positions.borrow_mut();
        if positions.is_empty() {
            positions.reserve(self.ids.len());
            for (index, &id) in self.ids.iter().enumerate() {
                positions.entry(id).or_insert(index);
            }
        }
        positions.get(&id).is_some_and(|&index| index < count)
    }
}

/// A type of window control area that corresponds to the platform window.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WindowControlArea {
    /// An area that allows dragging of the platform window.
    Drag,
    /// An area that allows closing of the platform window.
    Close,
    /// An area that allows maximizing of the platform window.
    Max,
    /// An area that allows minimizing of the platform window.
    Min,
}

/// The element whose hitbox has captured the pointer. It gets another hitbox when it's drawn again.
#[derive(Clone, Copy)]
struct CapturedElement {
    /// The hitbox that the pointer was captured for.
    captured: HitboxId,
    /// The hitbox that the element has now.
    current: HitboxId,
    /// The place of that hitbox among those with the same element IDs around them.
    index: usize,
    count: usize,
}

impl HitboxId {
    /// Checks if the hitbox with this ID is currently hovered. Returns `false` during keyboard
    /// input modality so that keyboard navigation suppresses hover highlights. Except when handling
    /// `ScrollEvent`, this is typically what you want when determining whether to handle mouse
    /// events or paint hover styles.
    ///
    /// See [`Hitbox::is_hovered`] for details.
    pub fn is_hovered(self, window: &Window) -> bool {
        if let Some(current) = window.captured_hitbox_after_redraw(self) {
            return current.is_hovered(window);
        }
        // If this hitbox has captured the pointer, it's always considered hovered
        if window.captured_hitbox == Some(self) {
            window.record_hover_reader();
            return true;
        }
        if !self.hit_test(window) {
            return false;
        }
        // Records that the view draws differently while the keyboard is in use.
        !window.last_input_was_keyboard()
    }

    /// Like [`Self::is_hovered`], for a caller that draws the same while the keyboard is in use.
    pub(crate) fn is_hovered_unrecorded(self, window: &Window) -> bool {
        window.captured_hitbox == Some(self)
            || (self.hit_test(window) && window.last_input_modality != InputModality::Keyboard)
    }

    /// Checks if the hitbox with this ID is currently hovered, regardless of the last
    /// input modality used.
    ///
    /// See [`HitboxId::is_hovered`] for more details.
    pub(crate) fn is_hovered_ignoring_last_input(self, window: &Window) -> bool {
        // If this hitbox has captured the pointer, it's always considered hovered
        if window.captured_hitbox == Some(self) {
            return true;
        }
        self.hit_test(window)
    }

    /// See [`Hitbox::is_hovered_at`].
    pub(crate) fn is_hovered_at(self, position: Point<Pixels>, window: &Window) -> bool {
        let mut hovered = false;
        window.rendered_frame.records.hitboxes_rev(|hitbox| {
            // На наведение влияют только сама цель и перекрывающие её преграды.
            let blocks_hover = match hitbox.behavior {
                HitboxBehavior::Normal => false,
                HitboxBehavior::BlockMouse | HitboxBehavior::BlockMouseExceptScroll => true,
            };
            if (hitbox.id == self || blocks_hover) && hitbox.contains(position) {
                hovered = hitbox.id == self;
                return ControlFlow::Break(());
            }
            ControlFlow::Continue(())
        });
        hovered
    }

    fn hit_test(self, window: &Window) -> bool {
        if window.pointer_left {
            return false;
        }
        let hit_test = &window.mouse_hit_test;
        hit_test.contains(self, hit_test.hover_hitbox_count)
    }

    /// Checks if the hitbox with this ID contains the mouse and should handle scroll events.
    /// Typically this should only be used when handling `ScrollEvent`, and otherwise
    /// `is_hovered` should be used. See the documentation of `Hitbox::is_hovered` for details about
    /// this distinction.
    pub fn should_handle_scroll(self, window: &Window) -> bool {
        let hit_test = window
            .scroll_hit_test
            .as_ref()
            .unwrap_or(&window.mouse_hit_test);
        hit_test.contains(self, hit_test.ids.len())
    }
}

/// A rectangular region that can block hitboxes behind it.
/// See [Window::insert_hitbox] for more details.
#[derive(Clone, Debug, Deref)]
pub struct Hitbox {
    /// A unique identifier for the hitbox.
    pub id: HitboxId,
    /// The bounds of the hitbox.
    #[deref]
    pub bounds: Bounds<Pixels>,
    /// The content mask when the hitbox was inserted.
    pub content_mask: ContentMask<Pixels>,
    /// Flags that specify hitbox behavior.
    pub behavior: HitboxBehavior,
}

// Храним оба края отдельно, чтобы перевод в логические пиксели и пересечение
// масок не восстанавливали дальний край через округлённую ширину.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ClipBounds {
    min: Point<Pixels>,
    max: Point<Pixels>,
}

impl ClipBounds {
    pub(crate) fn new(min: Point<Pixels>, max: Point<Pixels>) -> Self {
        Self { min, max }
    }

    pub(crate) fn content_mask(self) -> ContentMask<Pixels> {
        ContentMask {
            bounds: Bounds::from_corners(self.min, self.max),
        }
    }

    pub(crate) fn intersect(self, other: Self) -> Self {
        let min = self.min.max(&other.min);
        let max = self.max.min(&other.max).max(&min);
        Self { min, max }
    }

    fn has_same_sides(&self, other: &Self) -> bool {
        self.min.x == other.min.x && self.max.x == other.max.x
    }

    pub(crate) fn contains(self, point: Point<Pixels>) -> bool {
        self.min.x <= point.x
            && point.x < self.max.x
            && self.min.y <= point.y
            && point.y < self.max.y
    }

    fn is_empty(self) -> bool {
        self.max.x <= self.min.x || self.max.y <= self.min.y
    }
}

impl From<Bounds<Pixels>> for ClipBounds {
    fn from(bounds: Bounds<Pixels>) -> Self {
        Self::new(bounds.origin, bounds.bottom_right())
    }
}

#[derive(Clone, Copy)]
pub(crate) struct RecordedHitbox {
    pub(crate) id: HitboxId,
    pub(crate) bounds: Bounds<Pixels>,
    clip: ClipBounds,
    pub(crate) behavior: HitboxBehavior,
}

impl RecordedHitbox {
    pub(crate) fn contains(&self, position: Point<Pixels>) -> bool {
        self.clip.contains(position) && self.bounds.contains(&position)
    }

    pub(crate) fn public_hitbox(self) -> Hitbox {
        Hitbox {
            id: self.id,
            bounds: self.bounds,
            content_mask: self.clip.content_mask(),
            behavior: self.behavior,
        }
    }
}

impl Hitbox {
    /// Checks if the hitbox is currently hovered. Returns `false` during keyboard input modality
    /// so that keyboard navigation suppresses hover highlights. Except when handling
    /// `ScrollEvent`, this is typically what you want when determining whether to handle mouse
    /// events or paint hover styles.
    ///
    /// This can return `false` even when the hitbox contains the mouse, if a hitbox in front of
    /// this sets `HitboxBehavior::BlockMouse` (`InteractiveElement::occlude`) or
    /// `HitboxBehavior::BlockMouseExceptScroll` (`InteractiveElement::block_mouse_except_scroll`),
    /// or if the current input modality is keyboard (see [`Window::last_input_was_keyboard`]).
    ///
    /// Handling of `ScrollEvent` should typically use `should_handle_scroll` instead.
    /// Concretely, this is due to use-cases like overlays that cause the elements under to be
    /// non-interactive while still allowing scrolling. More abstractly, this is because
    /// `is_hovered` is about element interactions directly under the mouse - mouse moves, clicks,
    /// hover styling, etc. In contrast, scrolling is about finding the current outer scrollable
    /// container.
    pub fn is_hovered(&self, window: &Window) -> bool {
        self.id.is_hovered(window)
    }

    /// Checks whether this hitbox would be hovered at `position`, regardless of the current input
    /// modality or mouse position.
    pub fn is_hovered_at(&self, position: Point<Pixels>, window: &Window) -> bool {
        self.id.is_hovered_at(position, window)
    }

    /// Checks if the hitbox contains the mouse and should handle scroll events. Typically this
    /// should only be used when handling `ScrollEvent`, and otherwise `is_hovered` should be
    /// used. See the documentation of `Hitbox::is_hovered` for details about this distinction.
    ///
    /// This can return `false` even when the hitbox contains the mouse, if a hitbox in front of
    /// this sets `HitboxBehavior::BlockMouse` (`InteractiveElement::occlude`).
    pub fn should_handle_scroll(&self, window: &Window) -> bool {
        self.id.should_handle_scroll(window)
    }
}

/// How the hitbox affects mouse behavior.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum HitboxBehavior {
    /// Normal hitbox mouse behavior, doesn't affect mouse handling for other hitboxes.
    #[default]
    Normal,

    /// All hitboxes behind this hitbox will be ignored and so will have `hitbox.is_hovered() ==
    /// false` and `hitbox.should_handle_scroll() == false`. Typically for elements this causes
    /// skipping of all mouse events, hover styles, and tooltips. This flag is set by
    /// [`InteractiveElement::occlude`].
    ///
    /// For mouse handlers that check those hitboxes, this behaves the same as registering a
    /// bubble-phase handler for every mouse event type:
    ///
    /// ```ignore
    /// window.on_mouse_event(move |_: &EveryMouseEventTypeHere, phase, window, cx| {
    ///     if phase == DispatchPhase::Capture && hitbox.is_hovered(window) {
    ///         cx.stop_propagation();
    ///     }
    /// })
    /// ```
    ///
    /// This has effects beyond event handling - any use of hitbox checking, such as hover
    /// styles and tooltips. These other behaviors are the main point of this mechanism. An
    /// alternative might be to not affect mouse event handling - but this would allow
    /// inconsistent UI where clicks and moves interact with elements that are not considered to
    /// be hovered.
    BlockMouse,

    /// All hitboxes behind this hitbox will have `hitbox.is_hovered() == false`, even when
    /// `hitbox.should_handle_scroll() == true`. Typically for elements this causes all mouse
    /// interaction except scroll events to be ignored - see the documentation of
    /// [`Hitbox::is_hovered`] for details. This flag is set by
    /// [`InteractiveElement::block_mouse_except_scroll`].
    ///
    /// For mouse handlers that check those hitboxes, this behaves the same as registering a
    /// bubble-phase handler for every mouse event type **except** `ScrollEvent`:
    ///
    /// ```ignore
    /// window.on_mouse_event(move |_: &EveryMouseEventTypeExceptScroll, phase, window, cx| {
    ///     if phase == DispatchPhase::Bubble && hitbox.should_handle_scroll(window) {
    ///         cx.stop_propagation();
    ///     }
    /// })
    /// ```
    ///
    /// See the documentation of [`Hitbox::is_hovered`] for details of why `ScrollEvent` is
    /// handled differently than other mouse events. If also blocking these scroll events is
    /// desired, then a `cx.stop_propagation()` handler like the one above can be used.
    ///
    /// This has effects beyond event handling - this affects any use of `is_hovered`, such as
    /// hover styles and tooltips. These other behaviors are the main point of this mechanism.
    /// An alternative might be to not affect mouse event handling - but this would allow
    /// inconsistent UI where clicks and moves interact with elements that are not considered to
    /// be hovered.
    BlockMouseExceptScroll,
}

/// An identifier for a tooltip.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct TooltipId(usize);

impl TooltipId {
    /// Checks if the tooltip is currently hovered.
    pub fn is_hovered(&self, window: &Window) -> bool {
        window
            .tooltip_bounds
            .as_ref()
            .is_some_and(|tooltip_bounds| {
                tooltip_bounds.id == *self
                    && tooltip_bounds.bounds.contains(&window.mouse_position())
            })
    }
}

pub(crate) struct TooltipBounds {
    id: TooltipId,
    bounds: Bounds<Pixels>,
    contains_mouse: bool,
}

#[derive(Clone)]
pub(crate) struct TooltipRequest {
    id: TooltipId,
    tooltip: AnyTooltip,
}

/// The ids of the elements being drawn, root first, with the hash of every
/// prefix alongside: a [`GlobalElementId`] for the current element is then
/// the ids cloned out and the hash on top of the stack, without walking the
/// path — the ids of every ancestor, string names byte by byte — for each
/// element on every frame.
#[derive(Clone, Default)]
pub(crate) struct ElementIdStack {
    ids: SmallVec<[ElementId; 32]>,
    hashes: SmallVec<[PathHash; 32]>,
}

impl ElementIdStack {
    pub(crate) fn push(&mut self, id: ElementId) {
        let hash = self.hash().extend(&id);
        self.push_with_hash(id, hash);
    }

    pub(crate) fn push_with_hash(&mut self, id: ElementId, hash: PathHash) {
        self.hashes.push(hash);
        self.ids.push(id);
    }

    pub(crate) fn pop(&mut self) -> Option<ElementId> {
        self.hashes.pop();
        self.ids.pop()
    }

    pub(crate) fn clear(&mut self) {
        self.ids.clear();
        self.hashes.clear();
    }

    /// The hash of the whole path on the stack.
    fn hash(&self) -> PathHash {
        self.hashes.last().copied().unwrap_or(PathHash::EMPTY)
    }

    pub(crate) fn global_id(&self) -> GlobalElementId {
        GlobalElementId::with_hash(&self.ids, self.hash())
    }

    pub(crate) fn to_boxed_slice(&self) -> Box<[ElementId]> {
        self.ids.as_slice().into()
    }

    pub(crate) fn restore_from_slice(&mut self, ids: &[ElementId]) {
        self.clear();
        for id in ids {
            self.push(id.clone());
        }
    }
}

impl crate::element::ElementPath for ElementIdStack {
    fn ids_and_hash(&self) -> (&[ElementId], PathHash) {
        (&self.ids, self.hash())
    }
}

impl std::ops::Deref for ElementIdStack {
    type Target = [ElementId];

    fn deref(&self) -> &Self::Target {
        &self.ids
    }
}

/// Resolved prefix cache for [`TextStyleStack`].
///
/// Only `styles[..valid_len]` reflects the current `refinements` stack. Entries in
/// `styles[valid_len..]` are kept allocated so sibling push/pop cycles overwrite them in place
/// via [`TextStyle::assign_refined_from`] instead of dropping and re-cloning on every pop.
struct ResolvedTextStyles {
    styles: Vec<TextStyle>,
    valid_len: usize,
}

struct TextStyleStack {
    refinements: Vec<TextStyleRefinement>,
    resolved: RefCell<ResolvedTextStyles>,
}

impl TextStyleStack {
    fn new() -> Self {
        Self {
            refinements: Vec::new(),
            resolved: RefCell::new(ResolvedTextStyles {
                styles: Vec::new(),
                valid_len: 0,
            }),
        }
    }

    #[inline]
    fn push(&mut self, style: TextStyleRefinement) {
        self.refinements.push(style);
    }

    #[inline]
    fn pop(&mut self) -> Option<TextStyleRefinement> {
        let popped = self.refinements.pop();
        let resolved = self.resolved.get_mut();
        resolved.valid_len = resolved.valid_len.min(self.refinements.len());
        popped
    }

    #[inline]
    fn pop_into(&mut self, dest: &mut TextStyleRefinement) {
        if let Some(popped) = self.refinements.pop() {
            *dest = popped;
        }
        let resolved = self.resolved.get_mut();
        resolved.valid_len = resolved.valid_len.min(self.refinements.len());
    }

    #[inline]
    fn pop_discard(&mut self) {
        self.refinements.pop();
        let resolved = self.resolved.get_mut();
        resolved.valid_len = resolved.valid_len.min(self.refinements.len());
    }

    fn clear(&mut self) {
        self.refinements.clear();
        let resolved = self.resolved.get_mut();
        resolved.styles.clear();
        resolved.valid_len = 0;
    }

    fn clone(&self) -> Vec<TextStyleRefinement> {
        self.refinements.clone()
    }

    fn clone_from(&mut self, source: &[TextStyleRefinement]) {
        self.refinements.clear();
        self.refinements.extend_from_slice(source);
        self.resolved.get_mut().valid_len = 0;
    }

    fn ensure_resolved(&self, resolved: &mut ResolvedTextStyles) {
        let target_len = self.refinements.len();
        while resolved.valid_len < target_len {
            let idx = resolved.valid_len;
            let refinement = &self.refinements[idx];
            if idx < resolved.styles.len() {
                if idx == 0 {
                    let default_style = TextStyle::default();
                    resolved.styles[0].assign_refined_from(&default_style, refinement);
                } else {
                    let (prev, rest) = resolved.styles.split_at_mut(idx);
                    rest[0].assign_refined_from(&prev[idx - 1], refinement);
                }
            } else {
                let mut next = if idx == 0 {
                    TextStyle::default()
                } else {
                    resolved.styles[idx - 1].clone()
                };
                next.refine(refinement);
                resolved.styles.push(next);
            }
            resolved.valid_len = idx + 1;
        }
    }

    fn current(&self) -> TextStyle {
        if self.refinements.is_empty() {
            return TextStyle::default();
        }
        let mut resolved = self.resolved.borrow_mut();
        self.ensure_resolved(&mut resolved);
        resolved
            .styles
            .get(resolved.valid_len.saturating_sub(1))
            .cloned()
            .unwrap_or_default()
    }

    #[inline]
    fn text_align(&self) -> crate::TextAlign {
        self.refinements
            .iter()
            .rev()
            .find_map(|refinement| refinement.text_align)
            .unwrap_or_default()
    }
}

pub(crate) struct DeferredDraw {
    current_view: EntityId,
    priority: usize,
    parent_node: DispatchNodeId,
    a11y_focus_inherited: bool,
    element_ids: Box<[ElementId]>,
    text_style_stack: Vec<TextStyleRefinement>,
    image_cache_stack: Vec<AnyImageCache>,
    groups: SmallVec<[EnclosingGroup; 2]>,
    content_mask: Option<ContentMask<Pixels>>,
    rem_size: Pixels,
    opacity: f32,
    drag_opacity: Option<DeferredOpacity>,
    element: Option<AnyElement>,
    absolute_offset: Point<Pixels>,
    record: Option<FrameRecordId>,
    /// The entities the deferred element accessed while it was last drawn, in
    /// any phase, restored when its prepaint is reused.
    accessed_entities: AccessRecording,
}

#[derive(Clone)]
struct DeferredOpacity {
    scope: Option<Rc<DeferredOpacityScope>>,
    factor: f32,
}

impl DeferredOpacity {
    fn resolve(&self) -> Option<f32> {
        if let Some(scope) = &self.scope {
            Some(scope.resolve()? * self.factor)
        } else {
            Some(self.factor)
        }
    }
}

pub(crate) struct DeferredOpacityScope {
    inherited: DeferredOpacity,
    value: Cell<DeferredOpacityValue>,
}

#[derive(Clone, Copy)]
enum DeferredOpacityValue {
    Unpainted,
    Painted(f32),
    Resolved(f32),
}

impl DeferredOpacityScope {
    pub(crate) fn set_painted(&self, opacity: Option<f32>) {
        self.value
            .set(DeferredOpacityValue::Painted(opacity.unwrap_or(1.0)));
    }

    fn resolve(&self) -> Option<f32> {
        let local = match self.value.get() {
            DeferredOpacityValue::Unpainted => return None,
            DeferredOpacityValue::Painted(opacity) => opacity,
            DeferredOpacityValue::Resolved(opacity) => return Some(opacity),
        };
        let opacity = self.inherited.resolve()? * local;
        self.value.set(DeferredOpacityValue::Resolved(opacity));
        Some(opacity)
    }
}

pub(crate) struct ElementStateSlot {
    pub(crate) global_id: GlobalElementId,
    value: CheckoutSlot<ElementStateBox>,
    owner: FrameRecordId,
}

enum ElementStateHandle {
    Existing(ElementStateId),
    New((GlobalElementId, TypeId)),
}

pub(crate) trait CompactSlotKey: Copy + Eq {
    fn new(index: u32, generation: u32) -> Self;
    fn index(self) -> u32;
    fn generation(self) -> u32;
}

impl CompactSlotKey for DeferredDrawId {
    #[inline]
    fn new(index: u32, generation: u32) -> Self {
        Self { index, generation }
    }

    #[inline]
    fn index(self) -> u32 {
        self.index
    }

    #[inline]
    fn generation(self) -> u32 {
        self.generation
    }
}

impl CompactSlotKey for ElementStateId {
    #[inline]
    fn new(index: u32, generation: u32) -> Self {
        Self { index, generation }
    }

    #[inline]
    fn index(self) -> u32 {
        self.index
    }

    #[inline]
    fn generation(self) -> u32 {
        self.generation
    }
}

impl CompactSlotKey for FrameRecordId {
    #[inline]
    fn new(index: u32, generation: u32) -> Self {
        Self { index, generation }
    }

    #[inline]
    fn index(self) -> u32 {
        self.index
    }

    #[inline]
    fn generation(self) -> u32 {
        self.generation
    }
}

struct CompactSlot<V> {
    generation: u32,
    value: Option<V>,
}

const COMPACT_SLOT_MIN_IDLE_BYTES: usize = 16 * 1024;

/// Generational slot storage that reuses lowest freed indices first and
/// truncates unused tail capacity after sustained low usage.
pub(crate) struct CompactSlotMap<K, V> {
    slots: Vec<CompactSlot<V>>,
    free_indices: BinaryHeap<Reverse<u32>>,
    len: usize,
    max_generation: u32,
    tail_base_generation: u32,
    slots_retention: BufferRetention,
    free_indices_retention: BufferRetention,
    _key: PhantomData<K>,
}

impl<K: CompactSlotKey, V> CompactSlotMap<K, V> {
    pub(crate) fn new() -> Self {
        Self {
            slots: Vec::new(),
            free_indices: BinaryHeap::new(),
            len: 0,
            max_generation: 1,
            tail_base_generation: 1,
            slots_retention: BufferRetention::default(),
            free_indices_retention: BufferRetention::default(),
            _key: PhantomData,
        }
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[cfg(test)]
    pub(crate) fn capacity(&self) -> usize {
        self.slots.capacity()
    }

    #[cfg(test)]
    pub(crate) fn free_indices_capacity(&self) -> usize {
        self.free_indices.capacity()
    }

    pub(crate) fn insert(&mut self, value: V) -> K {
        self.len += 1;
        if let Some(Reverse(index)) = self.free_indices.pop() {
            let slot = &mut self.slots[index as usize];
            debug_assert!(slot.value.is_none());
            slot.value = Some(value);
            K::new(index, slot.generation)
        } else {
            let index = u32::try_from(self.slots.len()).expect("CompactSlotMap index overflow");
            let generation = self.tail_base_generation;
            self.slots.push(CompactSlot {
                generation,
                value: Some(value),
            });
            K::new(index, generation)
        }
    }

    pub(crate) fn get(&self, key: K) -> Option<&V> {
        let slot = self.slots.get(key.index() as usize)?;
        if slot.generation != key.generation() {
            return None;
        }
        slot.value.as_ref()
    }

    pub(crate) fn get_mut(&mut self, key: K) -> Option<&mut V> {
        let slot = self.slots.get_mut(key.index() as usize)?;
        if slot.generation != key.generation() {
            return None;
        }
        slot.value.as_mut()
    }

    /// Returns the values of two different keys, the second one mutably.
    pub(crate) fn get_pair(&mut self, key: K, other: K) -> Option<(&V, &mut V)> {
        let indices = [key.index() as usize, other.index() as usize];
        let [slot, other_slot] = self.slots.get_disjoint_mut(indices).ok()?;
        if slot.generation != key.generation() || other_slot.generation != other.generation() {
            return None;
        }
        Some((slot.value.as_ref()?, other_slot.value.as_mut()?))
    }

    pub(crate) fn remove(&mut self, key: K) -> Option<V> {
        let slot = self.slots.get_mut(key.index() as usize)?;
        if slot.generation != key.generation() {
            return None;
        }
        let value = slot.value.take()?;
        slot.generation = slot.generation.wrapping_add(1).max(1);
        self.max_generation = self.max_generation.max(slot.generation);
        self.free_indices.push(Reverse(key.index()));
        self.len -= 1;
        Some(value)
    }

    pub(crate) fn values(&self) -> impl Iterator<Item = &V> {
        self.slots.iter().filter_map(|slot| slot.value.as_ref())
    }

    #[cfg(test)]
    pub(crate) fn iter(&self) -> impl Iterator<Item = (K, &V)> {
        self.slots.iter().enumerate().filter_map(|(index, slot)| {
            slot.value
                .as_ref()
                .map(|value| (K::new(index as u32, slot.generation), value))
        })
    }

    pub(crate) fn compact_after_frame(&mut self) {
        if let Some(target) = self.slots_retention.shrink_target(
            self.len,
            self.slots.capacity(),
            min_capacity_for::<CompactSlot<V>>(),
        ) {
            let mut free = mem::take(&mut self.free_indices).into_vec();
            free.sort_unstable_by_key(|Reverse(index)| *index);
            let mut popped_any = false;
            while let Some(&Reverse(last)) = free.last() {
                if last as usize + 1 == self.slots.len() {
                    free.pop();
                    let popped = self.slots.pop();
                    debug_assert!(popped.is_some_and(|slot| slot.value.is_none()));
                    popped_any = true;
                } else {
                    break;
                }
            }
            // Advance the base generation for newly pushed tail slots so stale keys
            // referencing truncated slots can never match a future allocation at the
            // same index.
            if popped_any {
                self.tail_base_generation = self.max_generation.wrapping_add(1).max(1);
                self.max_generation = self.tail_base_generation;
            }
            if free.capacity().saturating_mul(size_of::<Reverse<u32>>())
                > COMPACT_SLOT_MIN_IDLE_BYTES
                && free.len() <= free.capacity() / 4
            {
                let free_target = free.len().saturating_mul(2);
                if free_target < free.capacity() {
                    free.shrink_to(free_target);
                }
            }
            self.free_indices = BinaryHeap::from(free);
            self.free_indices_retention = BufferRetention::default();
            if self.slots.len().max(target) < self.slots.capacity() {
                self.slots.shrink_to(target);
            }
        }

        if let Some(free_target) = self.free_indices_retention.shrink_target(
            self.free_indices.len(),
            self.free_indices.capacity(),
            min_capacity_for::<Reverse<u32>>(),
        ) {
            self.free_indices.shrink_to(free_target);
        }
    }
}

impl<K: CompactSlotKey, V> Index<K> for CompactSlotMap<K, V> {
    type Output = V;

    fn index(&self, key: K) -> &Self::Output {
        self.get(key).expect("invalid CompactSlotMap key")
    }
}

impl<K: CompactSlotKey, V> IndexMut<K> for CompactSlotMap<K, V> {
    fn index_mut(&mut self, key: K) -> &mut Self::Output {
        self.get_mut(key).expect("invalid CompactSlotMap key")
    }
}

pub(crate) struct Frame {
    focus: Option<FocusId>,
    window_active: bool,
    pub(crate) element_states: CompactSlotMap<ElementStateId, ElementStateSlot>,
    element_state_ids: FxHashMap<GlobalElementId, SmallVec<[(TypeId, ElementStateId); 1]>>,
    element_state_ids_retention: BufferRetention,
    pub(crate) records: FrameRecords,
    dispatch_tree: DispatchTree,
    pub(crate) scene: Scene,
    window_control_hitboxes: Vec<(WindowControlArea, HitboxId)>,
    window_control_hitboxes_retention: BufferRetention,
    pub(crate) deferred_draws: CompactSlotMap<DeferredDrawId, DeferredDraw>,
    active_deferred_draws: Vec<DeferredDrawId>,
    active_deferred_draws_retention: BufferRetention,
    painted_images: Vec<ImageTileKey>,
    painted_images_retention: BufferRetention,
    #[cfg(any(test, all(debug_assertions, feature = "test-support")))]
    pub(crate) debug_bounds: FxHashMap<String, Bounds<Pixels>>,
    #[cfg(any(feature = "inspector", debug_assertions))]
    next_inspector_instance_ids: FxHashMap<Rc<crate::InspectorElementPath>, usize>,
    #[cfg(any(feature = "inspector", debug_assertions))]
    inspector_hitboxes: FxHashMap<HitboxId, crate::InspectorElementId>,
    tab_stops: TabStopMap,
}

#[cfg(test)]
#[derive(Debug, PartialEq)]
pub(crate) struct FrameOracleSnapshot {
    pub(crate) dispatch: Vec<crate::key_dispatch::DispatchSnapshot>,
    pub(crate) tabs: Vec<tab_stop::TabStopSnapshot>,
    pub(crate) focus: Option<usize>,
    pub(crate) cursor_styles: Vec<(Option<usize>, CursorStyle)>,
    pub(crate) tooltips: Vec<bool>,
    pub(crate) input_handlers: Vec<bool>,
    pub(crate) images: Vec<(crate::ImageId, usize)>,
    pub(crate) mouse_listeners: usize,
}

/// Snapshot of prepaint progress for [`Window::transact`] rollback.
struct PrepaintCheckpoint {
    records: FrameRecordsCheckpoint,
    dispatch_updates: usize,
    active_deferred_draws: usize,
    focus: Option<FocusId>,
    line_layout_index: LineLayoutIndex,
    a11y: Option<a11y::A11yCheckpoint>,
}

impl PrepaintCheckpoint {
    fn begin(window: &mut Window) -> Self {
        Self {
            records: window.rendered_frame.records.checkpoint(),
            dispatch_updates: window.rendered_frame.dispatch_tree.pending_updates_len(),
            active_deferred_draws: window.rendered_frame.active_deferred_draws.len(),
            focus: window.rendered_frame.focus,
            line_layout_index: window.text_system.layout_index(),
            a11y: window
                .a11y
                .is_active()
                .then(|| window.a11y.begin_transaction()),
        }
    }

    fn finish<T, E>(self, window: &mut Window, result: &Result<T, E>) {
        let Self {
            records,
            dispatch_updates,
            active_deferred_draws,
            focus,
            line_layout_index,
            a11y,
        } = self;
        if let Some(checkpoint) = a11y {
            if result.is_err() {
                window.a11y.rollback(checkpoint);
            }
            window.a11y.end_transaction();
        }
        if result.is_ok() {
            window.rendered_frame.records.commit_checkpoint();
            return;
        }

        let freed = window.rendered_frame.records.rollback_checkpoint(records);
        window
            .rendered_frame
            .dispatch_tree
            .truncate_pending_updates(dispatch_updates);
        window
            .rendered_frame
            .dispatch_tree
            .free_nodes(freed.dispatch_nodes);
        for dd_id in freed.deferred_draws {
            window.rendered_frame.deferred_draws.remove(dd_id);
        }
        window
            .rendered_frame
            .records
            .extend_layout_scopes(freed.layout_scopes);
        for (state_id, prev_owner) in freed.rolled_back_element_states.into_iter().rev() {
            if let Some(slot) = window.rendered_frame.element_states.get_mut(state_id) {
                slot.owner = prev_owner;
            }
        }
        window
            .freed_records
            .element_states
            .extend(freed.element_states);
        window
            .rendered_frame
            .active_deferred_draws
            .truncate(active_deferred_draws);
        window.rendered_frame.focus = focus;
        window.text_system.truncate_layouts(line_layout_index);
    }
}

impl Frame {
    #[inline]
    pub(crate) fn push_layer(&mut self) {
        if self.records.is_at_root() {
            self.scene.push_layer();
        } else {
            self.records.push_layer();
        }
    }

    #[inline]
    pub(crate) fn pop_layer(&mut self) {
        if self.records.is_at_root() {
            self.scene.pop_layer();
        } else {
            self.records.pop_layer();
        }
    }

    #[inline]
    pub(crate) fn insert_primitive(&mut self, primitive: impl Into<crate::scene::Primitive>) {
        if self.records.is_at_root() {
            self.scene.insert_primitive(primitive);
        } else if !self.records.insert_primitive(primitive) {
            self.scene.record_culled_primitive();
        }
    }

    #[inline]
    pub(crate) fn insert_animated_sprite(
        &mut self,
        sprite: MonochromeSprite,
        animation: SpriteAnimation,
    ) {
        if self.records.is_at_root() {
            self.scene.insert_animated_sprite(sprite, animation);
        } else {
            self.records.insert_animated_sprite(sprite, animation);
        }
    }

    #[cfg(any(test, all(debug_assertions, feature = "test-support")))]
    pub(crate) fn record_debug_bounds(&mut self, selector: String, bounds: Bounds<Pixels>) {
        self.records.push_debug_bounds(selector, bounds);
    }

    pub(crate) fn new(dispatch_tree: DispatchTree) -> Self {
        Frame {
            focus: None,
            window_active: false,
            element_states: CompactSlotMap::new(),
            element_state_ids: FxHashMap::default(),
            element_state_ids_retention: BufferRetention::default(),
            records: FrameRecords::default(),
            dispatch_tree,
            scene: Scene::default(),
            window_control_hitboxes: Vec::new(),
            window_control_hitboxes_retention: BufferRetention::default(),
            deferred_draws: CompactSlotMap::new(),
            active_deferred_draws: Vec::new(),
            active_deferred_draws_retention: BufferRetention::default(),
            painted_images: Vec::new(),
            painted_images_retention: BufferRetention::default(),

            #[cfg(any(test, all(debug_assertions, feature = "test-support")))]
            debug_bounds: FxHashMap::default(),

            #[cfg(any(feature = "inspector", debug_assertions))]
            next_inspector_instance_ids: FxHashMap::default(),

            #[cfg(any(feature = "inspector", debug_assertions))]
            inspector_hitboxes: FxHashMap::default(),
            tab_stops: TabStopMap::default(),
        }
    }

    pub(crate) fn cursor_style(&self, window: &Window) -> Option<CursorStyle> {
        let mut style = None;
        self.records
            .cursor_styles_rev(|request| match request.hitbox_id {
                None => {
                    style = Some(request.style);
                    ControlFlow::Break(())
                }
                Some(hitbox_id) => {
                    if style.is_none() && hitbox_id.is_hovered_ignoring_last_input(window) {
                        style = Some(request.style);
                    }
                    ControlFlow::Continue(())
                }
            });
        style
    }

    /// Snapshot private frame state for cross-window oracle comparisons.
    #[cfg(test)]
    pub(crate) fn oracle_snapshot(&self) -> FrameOracleSnapshot {
        let hitboxes = self.records.hitboxes();
        let hitbox_indices: FxHashMap<_, _> = hitboxes
            .iter()
            .enumerate()
            .map(|(ix, hitbox)| (hitbox.id, ix))
            .collect();
        let live_dispatch = self.records.live_dispatch_nodes();
        let (dispatch, dispatch_indices) = self.dispatch_tree.snapshot_live_nodes(&live_dispatch);
        let focus_index = |id| {
            self.dispatch_tree
                .focusable_node_id(id)
                .and_then(|node| dispatch_indices.get(&node).copied())
        };
        FrameOracleSnapshot {
            dispatch,
            tabs: self.tab_stops.snapshot(focus_index),
            focus: self
                .focus
                .map(|id| focus_index(id).expect("focused node missing")),
            cursor_styles: self
                .records
                .cursor_styles_in_order()
                .into_iter()
                .map(|request| {
                    (
                        request.hitbox_id.map(|id| hitbox_indices[&id]),
                        request.style,
                    )
                })
                .collect(),
            tooltips: self.records.tooltip_presence_in_order(),
            input_handlers: self.records.input_handler_presence_in_order(),
            images: self
                .painted_images
                .iter()
                .map(|image| image.frame_id())
                .collect(),
            mouse_listeners: self.records.count_mouse_listeners(),
        }
    }

    pub(crate) fn hit_test(&self, position: Point<Pixels>) -> HitTest {
        let mut hit_test = HitTest::default();
        self.hit_test_into(position, &mut hit_test);
        hit_test
    }

    fn hit_test_into(&self, position: Point<Pixels>, hit_test: &mut HitTest) {
        hit_test.ids.clear();
        let mut set_hover_hitbox_count = false;
        self.records.hitboxes_rev(|hitbox| {
            if hitbox.contains(position) {
                hit_test.ids.push(hitbox.id);
                if !set_hover_hitbox_count
                    && hitbox.behavior == HitboxBehavior::BlockMouseExceptScroll
                {
                    hit_test.hover_hitbox_count = hit_test.ids.len();
                    set_hover_hitbox_count = true;
                }
                if hitbox.behavior == HitboxBehavior::BlockMouse {
                    return ControlFlow::Break(());
                }
            }
            ControlFlow::Continue(())
        });
        if !set_hover_hitbox_count {
            hit_test.hover_hitbox_count = hit_test.ids.len();
        }
        hit_test.remaining_comparisons.set(hit_test.ids.len());
        // Переиспользуем память между событиями, но не держим буферы пикового перекрытия.
        let positions = hit_test.positions.get_mut();
        let capacity_limit = hit_test.ids.len().saturating_mul(4);
        if positions.capacity() > capacity_limit {
            *positions = FxHashMap::default();
        } else {
            positions.clear();
        }
        if hit_test.ids.spilled() && hit_test.ids.capacity() > capacity_limit {
            hit_test.ids.shrink_to_fit();
        }
    }

    pub(crate) fn focus_path(&self) -> SmallVec<[FocusId; 8]> {
        self.focus
            .map(|focus_id| self.dispatch_tree.focus_path(focus_id))
            .unwrap_or_default()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Ord, PartialOrd)]
enum InputModality {
    Mouse,
    Keyboard,
    Touch,
}

/// What painting a glyph needs from the window.
pub(crate) struct GlyphPaintState {
    content_mask: ContentMask<ScaledPixels>,
    resolved_font: Option<(FontId, Pixels)>,
    subpixel_rendering: bool,
    raw_color: Option<Hsla>,
    color: Hsla,
    dilation: u8,
}

/// The resolved rendering parameters shared by a span of glyphs with one font and color.
pub(crate) struct PreparedGlyphRun {
    content_mask: ContentMask<ScaledPixels>,
    color: Hsla,
    /// Without a glyph and its subpixel variant.
    params: RenderGlyphParams,
}

/// The radius of a shadow's corner whose edges are `spread` outside the element's, as in
/// [CSS](https://drafts.csswg.org/css-backgrounds/#shadow-shape).
fn spread_corner_radius(radius: Pixels, spread: Pixels) -> Pixels {
    // A radius smaller than the spread grows by less, so that sharp corners stay sharp.
    let growth = if radius < spread {
        1. + (radius / spread - 1.).powi(3)
    } else {
        1.
    };
    // A negative radius would break the SDF in the shader.
    (radius + spread * growth).max(Pixels::ZERO)
}

/// Subpixel text needs both platform support and an opaque background to blend against.
fn can_use_subpixel_rendering(platform_window: &dyn PlatformWindow) -> bool {
    platform_window.is_subpixel_rendering_supported()
        && platform_window.background_appearance() == WindowBackgroundAppearance::Opaque
}

const MAX_GLYPH_CACHE_ENTRIES: usize = 16_384;
const HOT_GLYPH_SLOTS: usize = 512;
const HOT_GLYPH_MASK: usize = HOT_GLYPH_SLOTS - 1;
const MIN_CLIPPED_RUN_GLYPHS: usize = 32;

const _: () = assert!(SUBPIXEL_VARIANTS_X == 4);
const _: () = assert!(SUBPIXEL_VARIANTS_Y == 1);

#[inline(always)]
fn quantize_glyph_x(origin_x: Pixels, scale_factor: f32) -> (ScaledPixels, u8) {
    let scaled = origin_x.0 * scale_factor;
    let steps = round_half_toward_zero(scaled * SUBPIXEL_VARIANTS_X as f32);
    if steps.abs() < 8_388_608.0 {
        let steps = steps as i32;
        return (ScaledPixels((steps >> 2) as f32), (steps & 3) as u8);
    }
    quantize_glyph_x_slow(steps)
}

#[cold]
fn quantize_glyph_x_slow(steps: f32) -> (ScaledPixels, u8) {
    let quantized = steps / SUBPIXEL_VARIANTS_X as f32;
    let integer = quantized.floor();
    let fraction = quantized - integer;
    (
        ScaledPixels(integer),
        (fraction * SUBPIXEL_VARIANTS_X as f32) as u8,
    )
}

#[cold]
fn alloc_hot_glyph_entries() -> Box<[HotGlyphEntry; HOT_GLYPH_SLOTS]> {
    vec![HotGlyphEntry::EMPTY; HOT_GLYPH_SLOTS]
        .into_boxed_slice()
        .try_into()
        .ok()
        .expect("hot glyph table length matches HOT_GLYPH_SLOTS")
}

/// Whether any of `bounds` is inside `mask`. Never for a glyph without a finite position.
// Compares plain floats, unlike `Bounds::intersects`, since this runs for each glyph.
#[inline(always)]
fn is_visible(bounds: &Bounds<ScaledPixels>, mask: &Bounds<ScaledPixels>) -> bool {
    bounds.left().0 < mask.right().0
        && bounds.right().0 > mask.left().0
        && bounds.top().0 < mask.bottom().0
        && bounds.bottom().0 > mask.top().0
}

#[inline(always)]
fn is_above_or_below(bounds: &Bounds<ScaledPixels>, mask: &Bounds<ScaledPixels>) -> bool {
    bounds.bottom().0 <= mask.top().0 || bounds.top().0 >= mask.bottom().0
}

#[derive(Clone, Copy)]
struct CachedGlyph {
    raster_bounds: Bounds<DevicePixels>,
    tile: Option<AtlasTile>,
}

#[derive(Clone, Copy)]
struct HotGlyphEntry {
    key: GlyphKey,
    generation: u32,
    raster_origin: Point<ScaledPixels>,
    /// Pre-converted tile size and atlas tile, or `None` for confirmed zero-ink glyphs.
    tile: Option<(Size<ScaledPixels>, AtlasTile)>,
}

impl HotGlyphEntry {
    const EMPTY: Self = Self {
        key: GlyphKey::EMPTY,
        generation: 0,
        raster_origin: Point {
            x: ScaledPixels(0.0),
            y: ScaledPixels(0.0),
        },
        tile: None,
    };
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct FontMarginKey {
    font_id: FontId,
    font_size_bits: u32,
    scale_factor_bits: u32,
}

#[derive(Clone, Copy)]
struct FontMargins {
    left: f32,
    right: f32,
}

/// Foreground-only cache for glyph raster bounds and atlas tiles.
///
/// Every entry in the cache is valid; the window clears it on scale-factor
/// changes or when [`PlatformAtlas::take_glyphs_invalidated`] reports that the
/// atlas was cleared or glyph tiles were removed.
struct WindowGlyphCache {
    entries: FxHashMap<GlyphKey, CachedGlyph>,
    hot_entries: Option<Box<[HotGlyphEntry; HOT_GLYPH_SLOTS]>>,
    hot_generation: u32,
    font_margins: FxHashMap<FontMarginKey, FontMargins>,
    /// Bytes of glyph and SVG tiles added to the atlas since unused ones were last evicted.
    added_tile_bytes: usize,
    /// How many bytes may be added before unused tiles are evicted again.
    max_added_tile_bytes: usize,
    /// Goes up when glyphs that were painted before can't be copied: their tiles may be gone, or
    /// they would look different now.
    generation: u32,
    /// Whether the line that is being painted can have glyphs above or below the clip.
    hides_glyphs: bool,
}

impl WindowGlyphCache {
    fn new() -> Self {
        Self {
            entries: FxHashMap::default(),
            hot_entries: None,
            hot_generation: 1,
            font_margins: FxHashMap::default(),
            added_tile_bytes: 0,
            max_added_tile_bytes: image_atlas::MIN_SPRITE_EVICTION_BYTES,
            generation: 0,
            hides_glyphs: false,
        }
    }

    fn clear(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        self.entries = FxHashMap::default();
        self.hot_entries = None;
        self.hot_generation = 1;
        self.font_margins = FxHashMap::default();
        self.added_tile_bytes = 0;
    }

    #[cold]
    pub(super) fn invalidate_hot_cache(&mut self) {
        self.hot_generation = self.hot_generation.wrapping_add(1);
        if self.hot_generation == 0 {
            self.hot_entries = None;
            self.hot_generation = 1;
        }
    }

    /// Conservative logical-pixel overhang margins around a glyph's origin for horizontal
    /// culling of x-ordered glyph runs.
    fn horizontal_clip_margins(
        &mut self,
        font_id: FontId,
        font_size: Pixels,
        scale_factor: f32,
        text_system: &WindowTextSystem,
    ) -> Option<FontMargins> {
        if !(scale_factor > 0.0 && scale_factor.is_finite() && font_size.0.is_finite()) {
            return None;
        }
        let key = FontMarginKey {
            font_id,
            font_size_bits: if font_size.0 == 0.0 {
                0
            } else {
                font_size.0.to_bits()
            },
            scale_factor_bits: scale_factor.to_bits(),
        };
        if let Some(&margins) = self.font_margins.get(&key) {
            return Some(margins);
        }
        let bbox = text_system.bounding_box(font_id, font_size);
        if !bbox.origin.x.0.is_finite() || !bbox.size.width.0.is_finite() {
            return None;
        }
        // Variable fonts and hinted/dilated outlines can extend past the OpenType `head`
        // table bounding box, so pad generously and expand further if a rasterized glyph
        // ever exceeds these bounds.
        let extra = 4.0 / scale_factor;
        let em_pad = font_size.0.abs() * 2.0;
        let margins = FontMargins {
            left: (-bbox.left().0).max(0.0) * 2.0 + em_pad + extra,
            right: bbox.right().0.max(0.0) * 2.0 + em_pad + extra,
        };
        self.font_margins.insert(key, margins);
        Some(margins)
    }

    /// Resolve visible ink at the snapped baseline.
    fn resolve_glyph(
        &mut self,
        params: RenderGlyphParams,
        origin: Point<ScaledPixels>,
        mask: Bounds<ScaledPixels>,
        text_system: &WindowTextSystem,
        sprite_atlas: &dyn PlatformAtlas,
    ) -> Result<Option<(Bounds<ScaledPixels>, AtlasTile)>> {
        if mask.is_empty() {
            return Ok(None);
        }
        match self.cached_glyph(&params.key(), origin, &mask) {
            Some(glyph) => Ok(glyph),
            None => self.resolve_new_glyph(params, origin, mask, text_system, sprite_atlas),
        }
    }

    /// The visible ink of a glyph that has a tile or no ink at all, or `None` for other glyphs.
    #[inline(always)]
    fn cached_glyph(
        &self,
        key: &GlyphKey,
        origin: Point<ScaledPixels>,
        mask: &Bounds<ScaledPixels>,
    ) -> Option<Option<(Bounds<ScaledPixels>, AtlasTile)>> {
        let glyph = self.entries.get(key)?;
        let Some(tile) = glyph.tile else {
            return glyph.raster_bounds.is_zero().then_some(None);
        };
        let origin = origin + glyph.raster_bounds.origin.map(Into::into);
        let bounds = Bounds::new(origin, tile.bounds.size.map(Into::into));
        Some(is_visible(&bounds, mask).then_some((bounds, tile)))
    }

    /// Calls `paint` for each visible glyph of a run.
    #[inline(always)]
    fn resolve_run(
        &mut self,
        run: &PreparedGlyphRun,
        glyphs: impl IntoIterator<Item = (Point<Pixels>, GlyphId)>,
        text_system: &WindowTextSystem,
        sprite_atlas: &dyn PlatformAtlas,
        mut paint: impl FnMut(Bounds<ScaledPixels>, AtlasTile),
    ) -> Result<()> {
        let mask = run.content_mask.bounds;
        if mask.is_empty() {
            return Ok(());
        }
        if self.hot_entries.is_none() {
            self.hot_entries = Some(alloc_hot_glyph_entries());
        }
        let run_key = run.params.key();
        let run_hash = run_key.run_hash();
        let scale_factor = run.params.scale_factor;
        let mut last_raw_y = f32::NAN;
        let mut last_origin_y = ScaledPixels(0.0);
        for (origin, glyph_id) in glyphs {
            let (origin_x, subpixel_x) = quantize_glyph_x(origin.x, scale_factor);
            let origin_y = if origin.y.0 == last_raw_y {
                last_origin_y
            } else {
                last_raw_y = origin.y.0;
                last_origin_y = ScaledPixels(round_to_device_pixel(origin.y.0, scale_factor));
                last_origin_y
            };
            let origin = Point::new(origin_x, origin_y);
            let subpixel_variant = Point::new(subpixel_x, 0);
            let key = run_key.with_glyph(glyph_id, subpixel_variant);
            let slot_ix = (run_hash ^ ((glyph_id.0 as usize) << 2) ^ usize::from(subpixel_x))
                & HOT_GLYPH_MASK;
            if let Some(hot_entries) = self.hot_entries.as_deref() {
                let hot = hot_entries[slot_ix];
                if hot.generation == self.hot_generation && hot.key == key {
                    if let Some((tile_size, tile)) = hot.tile {
                        let bounds = Bounds::new(origin + hot.raster_origin, tile_size);
                        if is_visible(&bounds, &mask) {
                            paint(bounds, tile);
                        } else {
                            self.hides_glyphs |= is_above_or_below(&bounds, &mask);
                        }
                    }
                    continue;
                }
            }
            if let Some(&glyph) = self.entries.get(&key) {
                if let Some(tile) = glyph.tile {
                    let raster_origin = glyph.raster_bounds.origin.map(ScaledPixels::from);
                    let tile_size = tile.bounds.size.map(ScaledPixels::from);
                    if let Some(hot_entries) = self.hot_entries.as_deref_mut() {
                        hot_entries[slot_ix] = HotGlyphEntry {
                            key,
                            generation: self.hot_generation,
                            raster_origin,
                            tile: Some((tile_size, tile)),
                        };
                    }
                    let bounds = Bounds::new(origin + raster_origin, tile_size);
                    if is_visible(&bounds, &mask) {
                        paint(bounds, tile);
                    } else {
                        self.hides_glyphs |= is_above_or_below(&bounds, &mask);
                    }
                    continue;
                } else if glyph.raster_bounds.is_zero() {
                    if let Some(hot_entries) = self.hot_entries.as_deref_mut() {
                        hot_entries[slot_ix] = HotGlyphEntry {
                            key,
                            generation: self.hot_generation,
                            raster_origin: Point::default(),
                            tile: None,
                        };
                    }
                    continue;
                }
            }
            let params = RenderGlyphParams {
                glyph_id,
                subpixel_variant,
                ..run.params
            };
            if let Some((bounds, tile)) =
                self.resolve_new_glyph(params, origin, mask, text_system, sprite_atlas)?
            {
                let hot_entries = self.hot_entries.get_or_insert_with(alloc_hot_glyph_entries);
                let raster_origin = bounds.origin - origin;
                let tile_size = tile.bounds.size.map(ScaledPixels::from);
                hot_entries[slot_ix] = HotGlyphEntry {
                    key,
                    generation: self.hot_generation,
                    raster_origin,
                    tile: Some((tile_size, tile)),
                };
                paint(bounds, tile);
            }
        }
        Ok(())
    }

    /// Before the tile exists, allow one extra pixel on each fractional axis for subpixel
    /// rasterization.
    #[cold]
    fn resolve_new_glyph(
        &mut self,
        params: RenderGlyphParams,
        origin: Point<ScaledPixels>,
        mask: Bounds<ScaledPixels>,
        text_system: &WindowTextSystem,
        sprite_atlas: &dyn PlatformAtlas,
    ) -> Result<Option<(Bounds<ScaledPixels>, AtlasTile)>> {
        let key = params.key();
        let raster_params = LazyCell::new(|| RenderGlyphParams {
            font_size: text_system.glyph_raster_size(&params),
            ..params
        });
        let entry = match self.entries.get_mut(&key) {
            Some(entry) => entry,
            None => {
                if self.entries.len() >= MAX_GLYPH_CACHE_ENTRIES {
                    self.entries = FxHashMap::default();
                    self.hot_entries = None;
                    self.hot_generation = 1;
                    self.font_margins = FxHashMap::default();
                }
                let raster_bounds = text_system.raster_bounds(&raster_params)?;
                self.entries.entry(key).or_insert(CachedGlyph {
                    raster_bounds,
                    tile: None,
                })
            }
        };
        let raster_bounds = entry.raster_bounds;
        let origin = origin + raster_bounds.origin.map(Into::into);
        if raster_bounds.is_zero() {
            return Ok(None);
        }
        let mut size = raster_bounds.size.map(ScaledPixels::from);
        size.width += ScaledPixels(f32::from(params.subpixel_variant.x != 0));
        size.height += ScaledPixels(f32::from(params.subpixel_variant.y != 0));
        let bounds = Bounds::new(origin, size);
        if !is_visible(&bounds, &mask) {
            self.hides_glyphs |= is_above_or_below(&bounds, &mask);
            return Ok(None);
        }
        let tile = sprite_atlas
            .get_or_insert_with((*raster_params).clone().into(), &mut || {
                let (size, bytes) =
                    text_system.rasterize_glyph_with_bounds(&raster_params, raster_bounds)?;
                self.added_tile_bytes += bytes.len();
                Ok(Some((size, Cow::Owned(bytes))))
            })?
            .context("missing atlas tile for glyph")?;
        entry.tile = Some(tile);
        if params.scale_factor > 0.0
            && params.scale_factor.is_finite()
            && params.font_size.0.is_finite()
            && let Some(margins) = self.font_margins.get_mut(&FontMarginKey {
                font_id: params.font_id,
                font_size_bits: if params.font_size.0 == 0.0 {
                    0
                } else {
                    params.font_size.0.to_bits()
                },
                scale_factor_bits: params.scale_factor.to_bits(),
            })
        {
            let left = (-(raster_bounds.origin.x.0 as f32) + 2.0) / params.scale_factor;
            let right = ((raster_bounds.origin.x.0 + tile.bounds.size.width.0 + 2) as f32)
                / params.scale_factor;
            margins.left = margins.left.max(left);
            margins.right = margins.right.max(right);
        }
        Ok(Some((
            Bounds::new(origin, tile.bounds.size.map(Into::into)),
            tile,
        )))
    }
}

/// How the window system shows a window. Platforms can report a change of it as a move.
#[derive(Clone, Copy, PartialEq)]
struct WindowMode {
    display_id: Option<DisplayId>,
    maximized: bool,
    fullscreen: bool,
    decorations: Decorations,
}

impl WindowMode {
    fn of(window: &dyn PlatformWindow) -> Self {
        Self {
            display_id: window.display().map(|display| display.id()),
            maximized: window.is_maximized(),
            fullscreen: window.is_fullscreen(),
            decorations: window.window_decorations(),
        }
    }
}

/// Holds the state for a specific window.
pub struct Window {
    pub(crate) handle: AnyWindowHandle,
    pub(crate) invalidator: WindowInvalidator,
    pub(crate) removed: bool,
    native_close_requested: Rc<Cell<bool>>,
    pub(crate) platform_window: Box<dyn PlatformWindow>,
    pub(crate) display_id: Option<DisplayId>,
    pub(crate) display_observers: SingleSubscriberSet<AnyObserver>,
    is_resizable: bool,
    is_minimizable: bool,
    sprite_atlas: Rc<dyn PlatformAtlas>,
    image_atlas_cache: WindowImageAtlasCache,
    idle_image_eviction: Option<crate::Task<()>>,
    last_atlas_scale_factor: f32,
    text_system: Rc<WindowTextSystem>,
    glyph_cache: WindowGlyphCache,
    text_rendering_mode: Rc<Cell<TextRenderingMode>>,
    /// Whether the platform window can show subpixel text, read once per frame because some
    /// platforms borrow or lock the window to answer.
    can_use_subpixel_rendering: bool,
    corner_curve: CornerCurve,
    /// The application's text rendering mode at the start of the last frame.
    drawn_text_rendering_mode: TextRenderingMode,
    /// Whether font smoothing was on at the start of the last frame.
    drawn_font_smoothing: bool,
    rem_size: Pixels,
    /// The stack of override values for the window's rem size.
    ///
    /// This is used by `with_rem_size` to allow rendering an element tree with
    /// a given rem size.
    rem_size_override_stack: SmallVec<[Pixels; 8]>,
    /// Дальний край текущей маски до преобразования в origin и size.
    content_clip_end: Option<Point<Pixels>>,
    viewport_size: Size<Pixels>,
    mode: WindowMode,
    /// Whether a view read [`Self::bounds`] since the last full redraw.
    shows_position: Cell<bool>,
    /// Whether a view asked, while it was drawn, if the pointer is over the window.
    shows_hover_status: Cell<bool>,
    layout_engine: Option<TaffyLayoutEngine>,
    prepaint_layout_id: Option<LayoutId>,
    pub(crate) root: Option<AnyView>,
    pub(crate) element_id_stack: ElementIdStack,
    text_style_stack: TextStyleStack,
    rendered_entity_stack: Vec<EntityId>,
    element_offset_stack: Vec<Point<Pixels>>,
    deferred_drag_opacity: Option<DeferredOpacity>,
    pending_drag_over_updates: FxHashSet<EntityId>,
    element_opacity: f32,
    /// Whether an element around the one being prepainted won't be painted.
    in_invisible_element: bool,
    /// The views laid out so far in the innermost [`Self::collect_laid_out_views`].
    laid_out_views: Option<LaidOutViews>,
    pub(crate) prepaint_group_hover: SmallVec<[EnclosingGroup; 2]>,
    content_mask_stack: Vec<ContentMask<Pixels>>,
    requested_autoscroll: Option<Bounds<Pixels>>,
    /// The [`TextInputConfiguration`] most recently forwarded to the platform
    /// window, so that only actual changes are forwarded (reconfiguring a live
    /// input session can restart the IME connection).
    last_text_input_configuration: Option<TextInputConfiguration>,
    focused_text_input: Option<FocusId>,
    image_cache_stack: Vec<AnyImageCache>,
    pub(crate) rendered_frame: Frame,
    freed_records: FreedRecords,
    next_hitbox_id: HitboxId,
    native_views: Vec<std::rc::Weak<NativeViewState>>,
    next_native_view_id: NativeViewId,
    next_tooltip_id: TooltipId,
    tooltip_bounds: Option<TooltipBounds>,
    pub(crate) next_frame_callbacks: Rc<RefCell<Vec<FrameCallback>>>,
    dirty_views: FxHashSet<EntityId>,
    dirty_views_retention: BufferRetention,
    processed_view_notifications: usize,
    focus_listeners: SingleSubscriberSet<AnyWindowFocusListener>,
    focus_lost_listeners: SingleSubscriberSet<AnyObserver>,
    focus_lost_path: SmallVec<[FocusId; 8]>,
    /// How often focus-lost listeners have restored the focus since the last input event of the
    /// platform and got a frame for it that could lead to a loop.
    focus_restores: u8,
    default_prevented: bool,
    scroll_gesture: Option<crate::gestures::ScrollGesture>,
    /// The axis that the scroll event being dispatched is limited to, because an element with
    /// `restrict_scroll_to_axis` scrolled along it.
    pub(crate) locked_scroll_axis: Option<crate::Axis>,
    mouse_position: Point<Pixels>,
    mouse_hit_test: HitTest,
    /// What a scroll event hits while its gesture stays in the pane where it started.
    scroll_hit_test: Option<HitTest>,
    /// Whether the pointer left the window after `mouse_position`, so that nothing is hovered.
    pub(crate) pointer_left: bool,
    /// Поколения кнопок, нажатие которых окно получило и ещё не получило отпускания.
    pressed_buttons: FxHashMap<MouseButton, u64>,
    button_press_sequence: u64,
    /// Меняется при отпускании кнопки или деактивации окна и завершает активные стили.
    pub(crate) mouse_press_generation: u64,
    modifiers: Modifiers,
    capslock: Capslock,
    scale_factor: f32,
    content_scale: f32,
    pub(crate) bounds_observers: SingleSubscriberSet<AnyObserver>,
    appearance: WindowAppearance,
    pub(crate) appearance_observers: SingleSubscriberSet<AnyObserver>,
    pub(crate) button_layout_observers: SingleSubscriberSet<AnyObserver>,
    active: Rc<Cell<bool>>,
    visibility: WindowVisibility,
    pub(crate) visibility_observers:
        SingleSubscriberSet<Box<dyn FnMut(WindowVisibility, &mut Window, &mut App) -> bool>>,
    hovered: Rc<Cell<bool>>,
    pub(crate) needs_present: Rc<Cell<bool>>,
    /// The rendered scene's [`Scene::animation_frame_interval`]. While it is
    /// `Some`, the scene must keep being presented even when nothing is redrawn.
    scene_animation_interval: Rc<Cell<Option<Duration>>>,
    /// Tracks recent input event timestamps to determine if input is arriving at a high rate.
    /// Used to selectively enable VRR optimization only when input rate exceeds 60fps.
    input_rate_tracker: Rc<RefCell<InputRateTracker>>,
    hover_readers: hover_readers::HoverReaders,
    #[cfg(feature = "profiler")]
    window_profiler: profiler::WindowProfiler,
    last_input_modality: InputModality,
    touch_gestures: TouchGestureRecognizer,
    steps_touch_momentum: bool,
    /// The bounds of the scroll container that moved last since a touch pan started. A fling is
    /// caught on them, because hitbox ids change with every drawn frame.
    pub(crate) scrolled_bounds: Option<Bounds<Pixels>>,
    touch_prediction_enabled: bool,
    long_press_timer: Option<Task<()>>,
    long_press_capture: Option<EntityId>,
    long_press_cleanup: Option<Box<dyn FnOnce(&mut Window)>>,
    refreshing: bool,
    /// Whether every view on screen was drawn during the active drag.
    drag_drawn: bool,
    pub(crate) activation_observers: SingleSubscriberSet<AnyObserver>,
    focus: Option<FocusId>,
    focus_enabled: bool,
    /// Incremented every time focus moves or the window is deactivated. Used
    /// to invalidate a pending keyboard activation state when focus changes.
    focus_generation: FocusGeneration,
    pub(crate) tab_stop_reveal: tab_reveal::TabStopReveal,
    pending_input: Option<PendingInput>,
    pending_modifier: ModifierState,
    /// The focus generation in which each key last went down.
    key_press_generations: FxHashMap<String, FocusGeneration>,
    pub(crate) pending_input_observers: SingleSubscriberSet<AnyObserver>,
    /// The last [`Self::binding_waits_after_shortcut`] that the platform knows of.
    binding_waited_after_shortcut: bool,
    prompt: Option<RenderablePromptHandle>,
    pub(crate) client_inset: Option<Pixels>,
    captured_element: Option<CapturedElement>,
    /// The hitbox that has captured the pointer, if any.
    /// While captured, mouse events route to this hitbox regardless of hit testing.
    captured_hitbox: Option<HitboxId>,
    /// The button whose release ends the capture, if the capture started on its press.
    capture_button: Option<MouseButton>,
    /// The button of the mouse down event that is being dispatched.
    dispatched_mouse_down: Option<MouseButton>,
    /// Дополнительные кнопки, удерживаемые во время перетаскивания.
    secondary_drag_buttons: SmallVec<[MouseButton; 2]>,
    #[cfg(any(feature = "inspector", debug_assertions))]
    inspector: Option<Entity<Inspector>>,
    #[cfg(feature = "profiler")]
    debug_frame_overlay: crate::debug_overlay::DebugFrameOverlay,
    pub(crate) a11y: A11y,
}

#[derive(Clone, Debug, Default)]
struct ModifierState {
    modifiers: Modifiers,
    saw_other_input: bool,
}

impl ModifierState {
    fn reset(&mut self, modifiers: Modifiers) {
        self.modifiers = modifiers;
        self.saw_other_input = true;
    }
}

/// Tracks input event timestamps to determine if input is arriving at a high rate.
/// Used for selective VRR (Variable Refresh Rate) optimization.
#[derive(Clone, Debug)]
struct InputRateTracker {
    timestamps: Vec<Instant>,
    window: Duration,
    inputs_per_second: u32,
    sustain_until: Instant,
    sustain_duration: Duration,
}

const FRAME_INTERVAL_TOLERANCE: Duration = Duration::from_millis(1);

/// Keeps throttled frames on a stable cadence despite callback delivery jitter.
#[derive(Default)]
struct FramePacer {
    last_frame: Option<Instant>,
}

impl FramePacer {
    fn should_defer(&mut self, now: Instant, minimum_interval: Option<Duration>) -> bool {
        if let Some(interval) = minimum_interval
            && let Some(last_frame) = self.last_frame
        {
            let deadline = last_frame + interval;
            if now + FRAME_INTERVAL_TOLERANCE < deadline {
                return true;
            }
            // Correct small dispatch delays without shifting subsequent deadlines,
            // but bound the correction to a quarter interval. Larger delays restart
            // the cadence so recovery cannot produce closely spaced catch-up frames.
            self.last_frame = Some(if now.saturating_duration_since(deadline) <= interval / 4 {
                deadline
            } else {
                now
            });
        } else {
            self.last_frame = Some(now);
        }
        false
    }
}

fn minimum_frame_interval(
    should_throttle: bool,
    inactive_without_high_rate_input: bool,
    inactive_frame_interval: Option<Duration>,
    low_power_frame_interval: Option<Duration>,
    thermal_frame_interval: Option<Duration>,
    thermal_state: ThermalState,
    power_mode: crate::PowerMode,
) -> Option<Duration> {
    if !should_throttle {
        return None;
    }

    [
        inactive_frame_interval.filter(|_| inactive_without_high_rate_input),
        low_power_frame_interval.filter(|_| power_mode == crate::PowerMode::LowPower),
        thermal_frame_interval.filter(|_| {
            matches!(
                thermal_state,
                ThermalState::Critical | ThermalState::Serious
            )
        }),
    ]
    .into_iter()
    .flatten()
    .max()
}

impl InputRateTracker {
    fn new(now: Instant) -> Self {
        Self {
            timestamps: Vec::new(),
            window: Duration::from_millis(100),
            inputs_per_second: 60,
            sustain_until: now,
            sustain_duration: Duration::from_secs(1),
        }
    }

    fn record_input(&mut self, now: Instant) {
        self.timestamps.push(now);
        self.prune_old_timestamps(now);

        let min_events = self.inputs_per_second as u128 * self.window.as_millis() / 1000;
        if self.timestamps.len() as u128 >= min_events {
            self.sustain_until = now + self.sustain_duration;
        }
    }

    fn is_high_rate(&self, now: Instant) -> bool {
        now < self.sustain_until
    }

    fn prune_old_timestamps(&mut self, now: Instant) {
        self.timestamps
            .retain(|&t| now.duration_since(t) <= self.window);
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum DrawPhase {
    None,
    Prepaint,
    Paint,
    Focus,
}

impl DrawPhase {
    /// Whether a change made in this phase needs another frame, instead of being part of the
    /// current one. The frame is complete when focus listeners run.
    fn can_schedule_frame(self) -> bool {
        match self {
            DrawPhase::None | DrawPhase::Focus => true,
            DrawPhase::Prepaint | DrawPhase::Paint => false,
        }
    }
}

pub(crate) const PENDING_INPUT_TIMEOUT: Duration = Duration::from_secs(1);

/// Pending input for a potential multi-stroke key binding.
pub struct PendingInputStatus<'a> {
    keystrokes: &'a [Keystroke],
    timeout: Option<PendingInputTimeoutStatus>,
}

impl<'a> PendingInputStatus<'a> {
    /// Returns the keystrokes entered so far.
    pub fn keystrokes(&self) -> &'a [Keystroke] {
        self.keystrokes
    }

    /// Returns the timeout state for flushing this input, if it needs a timeout.
    pub fn timeout(&self) -> Option<PendingInputTimeoutStatus> {
        self.timeout
    }
}

/// The timeout state for pending input.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PendingInputTimeoutStatus {
    duration: Duration,
    remaining: Duration,
    started_at: Option<Instant>,
    paused: bool,
}

impl PendingInputTimeoutStatus {
    /// Returns the full timeout duration.
    pub fn duration(&self) -> Duration {
        self.duration
    }

    /// Returns the duration remaining before pending input is flushed.
    pub fn remaining(&self, cx: &App) -> Duration {
        self.started_at
            .map(|started_at| {
                self.remaining
                    .saturating_sub(cx.background_executor().now() - started_at)
            })
            .unwrap_or(self.remaining)
    }

    /// Returns whether the timeout is paused.
    pub fn is_paused(&self) -> bool {
        self.paused
    }
}

#[derive(Debug)]
struct PendingInputTimeout {
    duration: Duration,
    remaining: Duration,
    state: PendingInputTimeoutState,
}

#[derive(Debug)]
enum PendingInputTimeoutState {
    Running { started_at: Instant, task: Task<()> },
    Paused { pause: PendingInputTimeoutPause },
}

#[derive(Debug)]
struct PendingInputTimeoutPause {
    owner_id: EntityId,
    _release_subscription: Subscription,
}

impl PendingInputTimeout {
    fn is_paused(&self) -> bool {
        matches!(&self.state, PendingInputTimeoutState::Paused { .. })
    }

    fn pause(&mut self, pause: PendingInputTimeoutPause, now: Instant) -> bool {
        match std::mem::replace(&mut self.state, PendingInputTimeoutState::Paused { pause }) {
            PendingInputTimeoutState::Running { started_at, task } => {
                self.remaining = self.remaining.saturating_sub(now - started_at);
                drop(task);
                true
            }
            previous_state @ PendingInputTimeoutState::Paused { .. } => {
                self.state = previous_state;
                false
            }
        }
    }

    fn pause_owner_id(&self) -> Option<EntityId> {
        match &self.state {
            PendingInputTimeoutState::Running { .. } => None,
            PendingInputTimeoutState::Paused { pause } => Some(pause.owner_id),
        }
    }

    fn resume(&mut self, owner_id: EntityId, started_at: Instant, task: Task<()>) -> bool {
        match std::mem::replace(
            &mut self.state,
            PendingInputTimeoutState::Running { started_at, task },
        ) {
            PendingInputTimeoutState::Paused { pause } if pause.owner_id == owner_id => true,
            previous_state @ (PendingInputTimeoutState::Running { .. }
            | PendingInputTimeoutState::Paused { .. }) => {
                self.state = previous_state;
                false
            }
        }
    }

    fn reset_duration(&mut self, duration: Duration) {
        self.duration = duration;
        self.remaining = duration;
    }

    fn status(&self) -> PendingInputTimeoutStatus {
        let (started_at, paused) = match &self.state {
            PendingInputTimeoutState::Running { started_at, .. } => (Some(*started_at), false),
            PendingInputTimeoutState::Paused { .. } => (None, true),
        };
        PendingInputTimeoutStatus {
            duration: self.duration,
            remaining: self.remaining,
            started_at,
            paused,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct PendingKeyFlags {
    // A tapped modifier is pending without a key press.
    is_key_down: bool,
    is_held: bool,
    prefer_character_input: bool,
}

#[derive(Default, Debug)]
struct PendingInput {
    keystrokes: SmallVec<[Keystroke; 1]>,
    // Preserve the original platform flags, even if focus or the input handler changes.
    key_flags: SmallVec<[PendingKeyFlags; 4]>,
    focus: Option<FocusId>,
    timeout: Option<PendingInputTimeout>,
}

/// Whether pressing a key with these modifiers types its `key_char` into the focused input.
fn types_key_char(modifiers: Modifiers, os: OperatingSystem) -> bool {
    match os {
        // These platforms leave `key_char` empty for shortcuts and type with Option.
        OperatingSystem::Mac | OperatingSystem::Ios => true,
        // AltGr is not one of these modifiers, so Control and Alt always make a shortcut.
        OperatingSystem::Linux | OperatingSystem::FreeBsd | OperatingSystem::Illumos => {
            !modifiers.platform && !modifiers.control && !modifiers.alt
        }
        // AltGr arrives as Control and Alt, while either one alone makes a shortcut.
        OperatingSystem::Windows | OperatingSystem::Android | OperatingSystem::Unknown => {
            !modifiers.platform && modifiers.control == modifiers.alt
        }
    }
}

pub(crate) struct ElementStateBox {
    pub(crate) inner: Box<dyn Any>,
    #[cfg(debug_assertions)]
    pub(crate) type_name: &'static str,
}

fn default_bounds(
    active_window_bounds: Option<WindowBounds>,
    display: Option<&dyn PlatformDisplay>,
) -> WindowBounds {
    const CASCADE_OFFSET: f32 = 25.0;

    let default_placement = || Bounds::new(point(px(0.), px(0.)), DEFAULT_WINDOW_SIZE);

    // Use visible_bounds to exclude taskbar/dock areas
    let visible_bounds = display.map(|d| d.visible_bounds());
    let display_bounds = visible_bounds.unwrap_or_else(default_placement);

    let (
        Bounds {
            origin: base_origin,
            size: base_size,
        },
        window_bounds_ctor,
    ): (_, fn(Bounds<Pixels>) -> WindowBounds) = match active_window_bounds {
        Some(bounds) => match bounds {
            WindowBounds::Windowed(bounds) => (bounds, WindowBounds::Windowed),
            WindowBounds::Maximized(bounds) => (bounds, WindowBounds::Maximized),
            WindowBounds::Fullscreen(bounds) => (bounds, WindowBounds::Fullscreen),
        },
        None => (
            display
                .map(|d| d.default_bounds())
                .unwrap_or_else(default_placement),
            WindowBounds::Windowed,
        ),
    };

    let base_size = visible_bounds.map_or(base_size, |visible| base_size.min(&visible.size));

    let cascade_offset = point(px(CASCADE_OFFSET), px(CASCADE_OFFSET));
    let proposed_origin = base_origin + cascade_offset;
    let proposed_bounds = Bounds::new(proposed_origin, base_size);

    let display_right = display_bounds.origin.x + display_bounds.size.width;
    let display_bottom = display_bounds.origin.y + display_bounds.size.height;
    let window_right = proposed_bounds.origin.x + proposed_bounds.size.width;
    let window_bottom = proposed_bounds.origin.y + proposed_bounds.size.height;

    let fits_horizontally = window_right <= display_right;
    let fits_vertically = window_bottom <= display_bottom;

    let final_origin = match (fits_horizontally, fits_vertically) {
        (true, true) => proposed_origin,
        (false, true) => point(display_bounds.origin.x, base_origin.y),
        (true, false) => point(base_origin.x, display_bounds.origin.y),
        (false, false) => display_bounds.origin,
    };
    // A taskbar or dock along the top or left also has to stay clear of the window.
    let final_origin =
        visible_bounds.map_or(final_origin, |visible| final_origin.max(&visible.origin));
    window_bounds_ctor(Bounds::new(final_origin, base_size))
}

/// How far a drop shadow stays visible beyond its shape, in blur radii.
///
/// The blur never ends, but pixels it changes by less than half of an 8-bit step keep
/// their color, so they don't need shading. The fainter the shadow, the sooner that is.
fn visible_blur_reach(alpha: f32) -> f32 {
    const MAX_REACH: f32 = 3.;
    const STEP: f32 = 0.125;
    const INVISIBLE: f32 = 0.4 / 255.;

    // The approximation of the error function that the shaders use.
    let coverage = |reach: f32| {
        let x = reach * std::f32::consts::FRAC_2_SQRT_PI / std::f32::consts::SQRT_2;
        let xx = x * x;
        let x = x + (0.24295 + (0.03395 + 0.0104 * xx) * xx) * (x * xx);
        0.5 - 0.5 * x / (1. + x * x).sqrt()
    };
    let mut reach = MAX_REACH;
    while reach > 0. && alpha * coverage(reach - STEP) < INVISIBLE {
        reach -= STEP;
    }
    reach
}

impl Window {
    pub(crate) fn new(
        handle: AnyWindowHandle,
        options: WindowOptions,
        cx: &mut App,
    ) -> Result<Self> {
        let WindowOptions {
            window_bounds,
            titlebar,
            focus,
            show,
            kind,
            is_movable,
            app_owns_titlebar_drag,
            inactive_frame_interval,
            low_power_frame_interval,
            thermal_frame_interval,
            is_resizable,
            is_minimizable,
            display_id,
            window_background,
            app_id,
            window_min_size,
            #[cfg_attr(
                not(any(target_os = "linux", target_os = "freebsd")),
                allow(unused_variables)
            )]
            window_decorations,
            #[cfg_attr(
                not(any(target_os = "linux", target_os = "freebsd")),
                allow(unused_variables)
            )]
            icon,
            #[cfg_attr(not(target_os = "macos"), allow(unused_variables))]
            tabbing_identifier,
            #[cfg_attr(not(target_os = "macos"), allow(unused_variables))]
            use_display_p3,
        } = options;

        let initial_window_title = titlebar
            .as_ref()
            .and_then(|titlebar| titlebar.title.clone());

        // Explicit bounds only make sense on the display they were computed for.
        let active_window = cx
            .active_window()
            .filter(|_| window_bounds.is_none())
            .and_then(|handle| cx.windows.get(handle.window_id())?.as_deref());
        let target_display_id = display_id.or_else(|| active_window.and_then(Window::display_id));
        let display = target_display_id
            .and_then(|display_id| cx.find_display(display_id))
            .or_else(|| cx.primary_display());
        let display_id = display
            .as_ref()
            .map(|display| display.id())
            .or(target_display_id);
        // The Windows backend looks for the display of the bounds, if the app named none.
        let requested_display_id = if cfg!(target_os = "windows") {
            target_display_id.filter(|target| Some(*target) == display_id)
        } else {
            display_id
        };
        #[cfg(all(any(target_os = "linux", target_os = "freebsd"), feature = "x11"))]
        let explicit_window_position = window_bounds.is_some() && kind != crate::WindowKind::PopUp;
        let window_bounds = window_bounds.unwrap_or_else(|| {
            let active_window_bounds = active_window
                .filter(|window| window.display_id() == display_id)
                .map(Window::window_bounds);
            default_bounds(active_window_bounds, display.as_deref())
        });
        let kind = match kind {
            crate::WindowKind::AnchoredPopup(mut options) => {
                let parent = cx.windows.get(options.parent.window_id());
                if let Some(Some(parent)) = parent {
                    let scale = parent.content_scale;
                    options.anchor_rect = options.anchor_rect.map(|value| value * scale);
                    options.offset *= scale;
                }
                crate::WindowKind::AnchoredPopup(options)
            }
            kind => kind,
        };
        let mut platform_window = cx.platform.open_window(
            handle,
            WindowParams {
                window_bounds,
                titlebar,
                kind,
                is_movable,
                app_owns_titlebar_drag,
                is_resizable,
                is_minimizable,
                focus,
                show,
                display_id: requested_display_id,
                window_min_size,
                app_id: app_id.clone(),
                icon,
                #[cfg(target_os = "macos")]
                tabbing_identifier,
                #[cfg(target_os = "macos")]
                use_display_p3,
            },
        )?;

        #[cfg(target_os = "macos")]
        {
            SystemWindowTabController::init_visible(cx, platform_window.tab_bar_visible());
            if let Some(tabs) = platform_window.tabbed_windows() {
                SystemWindowTabController::add_tab(cx, handle.window_id(), tabs);
            }
        }

        let display_id = platform_window.display().map(|display| display.id());
        let sprite_atlas = platform_window.sprite_atlas();
        let mouse_position = platform_window.mouse_position();
        let modifiers = platform_window.modifiers();
        let capslock = platform_window.capslock();
        let content_size = platform_window.content_size();
        let scale_factor = platform_window.scale_factor();
        let appearance = platform_window.appearance();
        let text_system = Rc::new(WindowTextSystem::new(cx.text_system().clone()));
        #[cfg(feature = "profiler")]
        let clock = cx.background_executor().clock();
        let invalidator = WindowInvalidator::new(handle.window_id());
        let active = Rc::new(Cell::new(platform_window.is_active()));
        let visibility = platform_window.visibility();
        #[cfg(feature = "profiler")]
        profiler::journal::record_window_visibility(handle.window_id(), visibility);
        let hovered = Rc::new(Cell::new(platform_window.is_hovered()));
        let needs_present = Rc::new(Cell::new(false));
        let scene_animation_interval = Rc::new(Cell::new(None::<Duration>));
        let next_frame_callbacks: Rc<RefCell<Vec<FrameCallback>>> = Default::default();
        let input_rate_tracker = Rc::new(RefCell::new(InputRateTracker::new(
            cx.background_executor().now(),
        )));

        #[cfg(any(target_os = "linux", target_os = "freebsd"))]
        platform_window
            .request_decorations(window_decorations.unwrap_or(WindowDecorations::Server));
        platform_window.set_background_appearance(window_background);

        let accessibility_force_disabled = cx.accessibility_force_disabled;
        let can_use_subpixel_rendering = can_use_subpixel_rendering(platform_window.as_ref());
        let a11y_active_flag = Arc::new(AtomicBool::new(false));

        #[cfg(not(target_family = "wasm"))]
        if !accessibility_force_disabled {
            use std::sync::atomic::Ordering::SeqCst;

            let mut initial_root_node = accesskit::Node::new(accesskit::Role::Window);
            if let Some(title) = &initial_window_title {
                initial_root_node.set_label(title.to_string());
            }
            let initial_tree = accesskit::TreeUpdate {
                nodes: vec![(ROOT_NODE_ID, initial_root_node)],
                tree: Some(accesskit::TreeInfo::new(ROOT_NODE_ID)),
                tree_id: accesskit::TreeId::ROOT,
                focus: ROOT_NODE_ID,
            };
            enum A11yEvent {
                Refresh,
                Action(accesskit::ActionRequest),
            }
            let window_id = handle.window_id();
            let (sender, receiver) = async_channel::unbounded();
            let enqueue = move |event| {
                sender
                    .try_send(event)
                    .with_context(|| {
                        format!("queuing accessibility event for window {window_id:?}")
                    })
                    .log_err();
            };
            let set_active = {
                let active_flag = a11y_active_flag.clone();
                let enqueue = enqueue.clone();
                move |active| {
                    active_flag.store(active, SeqCst);
                    enqueue(A11yEvent::Refresh);
                }
            };
            platform_window.a11y_init(crate::A11yCallbacks {
                activation: {
                    let set_active = set_active.clone();
                    Box::new(move || {
                        log::info!("Accessibility activated");
                        set_active(true);
                        Some(initial_tree.clone())
                    })
                },
                action: Box::new(move |request| enqueue(A11yEvent::Action(request))),
                deactivation: {
                    Box::new(move || {
                        log::info!("Accessibility deactivated");
                        set_active(false);
                    })
                },
            });
            platform_window.a11y_update_window_bounds();

            // A11y can be activated at any time, and so we cannot compute a
            // correct `TreeUpdate` on-demand. When this happens, we return a
            // default empty `TreeUpdate`.
            //
            // So we force a new frame, which will then send a correct `TreeUpdate`.
            let mut async_cx = cx.to_async();
            cx.foreground_executor()
                .spawn(async move {
                    while let Ok(event) = receiver.recv().await {
                        handle
                            .update(&mut async_cx, |_, window, cx| match event {
                                A11yEvent::Refresh => window.refresh(),
                                A11yEvent::Action(request) => {
                                    window.handle_a11y_action(request, cx)
                                }
                            })
                            .with_context(|| {
                                format!("handling accessibility event for window {window_id:?}")
                            })
                            .log_err();
                    }
                })
                .detach();
        }

        let native_close_requested = Rc::new(Cell::new(false));
        platform_window.on_close(Box::new({
            let native_close_requested = native_close_requested.clone();
            let window_id = handle.window_id();
            let cx = cx.to_async();
            move || {
                native_close_requested.set(true);
                // Native destruction can re-enter while the app is borrowed.
                // Schedule both operations without borrowing the app here.
                cx.spawn(async move |cx| {
                    cx.update(|cx| {
                        // App-driven closure may already have removed the window.
                        if cx.windows.contains_key(window_id) {
                            handle
                                .update(cx, |_, window, _| window.remove_window())
                                .with_context(|| format!("handling close for window {window_id:?}"))
                                .log_err();
                        }
                        #[cfg(target_os = "macos")]
                        SystemWindowTabController::remove_tab(cx, window_id);
                    });
                })
                .detach();
            }
        }));
        platform_window.on_request_frame(Box::new({
            let mut cx = cx.to_async();
            let invalidator = invalidator.clone();
            let active = active.clone();
            let needs_present = needs_present.clone();
            let scene_animation_interval = scene_animation_interval.clone();
            let next_frame_callbacks = next_frame_callbacks.clone();
            let input_rate_tracker = input_rate_tracker.clone();
            let mut deferred_force_render = false;
            let mut frame_pacer = FramePacer::default();
            #[cfg(feature = "profiler")]
            let clock = clock.clone();
            move |request_frame_options| {
                let _stage = crate::enter_frame_stage(crate::FrameStage::Frame);
                #[cfg(feature = "profiler")]
                let (_foreground_turn, window_id) = {
                    let foreground_turn = profiler::journal::foreground_turn();
                    let window_id = handle.window_id();
                    profiler::journal::record_platform_signal(profiler::journal::PlatformSignal {
                        window_id,
                        signal_at: request_frame_options.signal_at,
                        handled_at: clock.now(),
                        source: request_frame_options.signal_source,
                    });
                    (foreground_turn, window_id)
                };
                // This must be checked before accessing App: if this request
                // arrived re-entrantly while a draw or any other App borrow is
                // active on this thread's stack (e.g. via a nested Win32/COM
                // message pump dispatched from an input handler), drawing would
                // nest borrows and every App update below would fail with
                // `RefCell already borrowed`. Defer without borrowing App or
                // draining `next_frame_callbacks`, and wake the platform frame
                // source so the frame retries once the outer borrow unwinds.
                // Preserve `force_render` and `require_presentation` so the
                // deferred frame still bypasses caches / throttling.
                //
                // Returning here skips `complete_frame`, which on Wayland would
                // stall the window's frame callbacks (no `surface.commit()`) —
                // but calling it would hit the App borrow conflict above, and
                // this branch is unreachable there in practice: only Windows
                // pumps platform events (and thus requests frames) mid-update.
                if draw_in_progress() || cx.is_borrowed() {
                    log::debug!("deferring re-entrant window frame request");
                    deferred_force_render |= request_frame_options.force_render;
                    if request_frame_options.require_presentation {
                        needs_present.set(true);
                    }
                    invalidator.wake_platform();
                    #[cfg(feature = "profiler")]
                    profiler::journal::record_reentrant_frame_skipped(window_id, clock.now());
                    return;
                }
                // Take the deferred flag first: `||` short-circuits, and leaving
                // the flag set when this request already forces a render would
                // force a second, redundant render on the next frame.
                let force_render =
                    mem::take(&mut deferred_force_render) || request_frame_options.force_render;

                let power_state = handle
                    .update(&mut cx, |_, _, cx| (cx.thermal_state(), cx.power_mode()))
                    .with_context(|| {
                        format!(
                            "reading power state for frame request for window {:?}",
                            handle.window_id()
                        )
                    })
                    .log_err();

                // Keep presenting briefly after high-rate input to prevent display
                // underclocking, but subject to the same power limits as redraws.
                let now = cx.background_executor().now();
                let high_rate_input = input_rate_tracker.borrow().is_high_rate(now);
                let has_next_frame_callbacks = !next_frame_callbacks.borrow().is_empty();
                let has_demand_besides_animation = invalidator.is_dirty()
                    || force_render
                    || has_next_frame_callbacks
                    || request_frame_options.require_presentation
                    || needs_present.get()
                    || high_rate_input;
                let has_frame_demand =
                    has_demand_besides_animation || scene_animation_interval.get().is_some();

                // A scene already built but not yet presented (for example,
                // deferred while waiting for a drawable) bypasses throttling so
                // it reaches the screen as soon as the platform can present it.
                let should_throttle =
                    !request_frame_options.require_presentation && !needs_present.get();
                let inactive_without_high_rate_input = should_throttle
                    && !request_frame_options.bypass_inactive_throttling
                    && !active.get()
                    && !high_rate_input;
                let (thermal_state, power_mode) =
                    power_state.unwrap_or((ThermalState::Nominal, crate::PowerMode::Unknown));
                let min_frame_interval = minimum_frame_interval(
                    should_throttle,
                    inactive_without_high_rate_input,
                    inactive_frame_interval,
                    low_power_frame_interval,
                    thermal_frame_interval,
                    thermal_state,
                    power_mode,
                );
                let animation_frame_interval = scene_animation_interval
                    .get()
                    .filter(|interval| !has_demand_besides_animation && !interval.is_zero());
                let min_frame_interval = min_frame_interval.max(animation_frame_interval);

                // Idle display-link ticks must neither consume a frame slot nor
                // wake a demand-driven frame source.
                if has_frame_demand && frame_pacer.should_defer(now, min_frame_interval) {
                    // Don't lose a pending forced render to throttling.
                    deferred_force_render |= force_render;
                    // Deferred by throttling: ask demand-driven platforms to retry.
                    handle
                        .update(&mut cx, |_, window, _| {
                            // Animation limits only apply without other demand,
                            // so no input or invalidation waits on them.
                            #[cfg(feature = "profiler")]
                            if animation_frame_interval.is_none()
                                || animation_frame_interval != min_frame_interval
                            {
                                window.window_profiler.record_frame_throttled();
                            }
                            window.platform_window.schedule_frame();
                        })
                        .with_context(|| {
                            format!(
                                "rescheduling throttled frame for window {:?}",
                                handle.window_id()
                            )
                        })
                        .log_err();
                    // The demand is still unserved; platforms that stop
                    // requesting frames for idle windows need a wakeup to retry.
                    invalidator.wake_platform();
                    #[cfg(feature = "profiler")]
                    profiler::journal::record_frame_skipped(
                        window_id,
                        clock.now(),
                        if animation_frame_interval.is_some()
                            && animation_frame_interval == min_frame_interval
                        {
                            profiler::journal::FrameSkipReason::AnimationFrameRateLimit
                        } else if inactive_without_high_rate_input
                            && inactive_frame_interval == min_frame_interval
                        {
                            profiler::journal::FrameSkipReason::InactiveFrameRateLimit
                        } else if power_mode == crate::PowerMode::LowPower
                            && low_power_frame_interval == min_frame_interval
                        {
                            profiler::journal::FrameSkipReason::LowPowerFrameRateLimit
                        } else {
                            profiler::journal::FrameSkipReason::ThermalFrameRateLimit
                        },
                    );
                    return;
                }

                if !next_frame_callbacks.borrow().is_empty() {
                    handle
                        .update(&mut cx, |_, window, cx| {
                            let pending_next_frame_callbacks = window.next_frame_callbacks.take();
                            for callback in pending_next_frame_callbacks {
                                callback(window, cx);
                            }
                        })
                        .with_context(|| {
                            format!(
                                "running next-frame callbacks for window {:?}",
                                handle.window_id()
                            )
                        })
                        .log_err();
                }

                let should_draw = invalidator.is_dirty() || force_render;
                let should_present = request_frame_options.require_presentation
                    || needs_present.get()
                    || scene_animation_interval.get().is_some()
                    || high_rate_input;
                let mut draw_outcome = None;
                if should_draw {
                    measure("frame duration", || {
                        handle
                            .update(&mut cx, |_, window, cx| {
                                #[cfg(feature = "profiler")]
                                window
                                    .window_profiler
                                    .record_frame_signal(request_frame_options.signal_at);
                                if force_render {
                                    // Bypass cached view reuse so we don't replay stale
                                    // atlas tile references after a GPU device recovery. The
                                    // desktop may also have another way to smooth text now.
                                    window.refresh_glyphs();
                                }
                                let arena_clear_needed = window.draw(cx);
                                draw_outcome = Some(window.present(should_present || force_render));
                                arena_clear_needed.clear(cx);
                            })
                            .with_context(|| {
                                format!(
                                    "drawing and presenting frame for window {:?}",
                                    handle.window_id()
                                )
                            })
                            .log_err();
                    })
                } else if should_present {
                    handle
                        .update(&mut cx, |_, window, cx| {
                            window.advance_scene_animations(cx);
                            draw_outcome = Some(window.present(true));
                        })
                        .with_context(|| {
                            format!("presenting frame for window {:?}", handle.window_id())
                        })
                        .log_err();
                }

                handle
                    .update(&mut cx, |_, window, _| {
                        if window.invalidator.is_dirty()
                            || !window.next_frame_callbacks.borrow().is_empty()
                            || window.scene_animation_interval.get().is_some()
                            || window.needs_present.get()
                        {
                            window.platform_window.schedule_frame();
                        }
                    })
                    .with_context(|| {
                        format!(
                            "scheduling follow-up frame for window {:?}",
                            handle.window_id()
                        )
                    })
                    .log_err();

                // Platforms that stop requesting frames for idle windows only
                // deliver another request after a wakeup. If demand remains
                // after this frame (the window was re-invalidated mid-draw,
                // presentation was deferred, or animations scheduled next-frame
                // callbacks), re-arm the frame source explicitly.
                if invalidator.is_dirty()
                    || !next_frame_callbacks.borrow().is_empty()
                    || scene_animation_interval.get().is_some()
                    || needs_present.get()
                {
                    invalidator.wake_platform();
                }
                #[cfg(feature = "profiler")]
                if !should_draw && !matches!(draw_outcome, Some(crate::DrawOutcome::Deferred)) {
                    profiler::journal::record_frame_skipped(
                        window_id,
                        clock.now(),
                        profiler::journal::FrameSkipReason::NoRenderNeeded,
                    );
                }
                #[cfg(not(feature = "profiler"))]
                let _ = draw_outcome;
            }
        }));
        invalidator.set_platform_waker(platform_window.frame_waker());
        platform_window.on_visual_viewport_changed(Box::new({
            let mut cx = cx.to_async();
            move || {
                handle
                    .update(&mut cx, |_, window, _| window.refresh())
                    .with_context(|| {
                        format!(
                            "handling visual viewport change for window {:?}",
                            handle.window_id()
                        )
                    })
                    .log_err();
            }
        }));
        platform_window.on_insets_changed(Box::new({
            let mut cx = cx.to_async();
            move |_| {
                handle
                    .update(&mut cx, |_, window, _| window.refresh())
                    .with_context(|| {
                        format!("handling insets change for window {:?}", handle.window_id())
                    })
                    .log_err();
            }
        }));
        platform_window.on_resize(Box::new({
            let mut cx = cx.to_async();
            move |_, _| {
                handle
                    .update(&mut cx, |_, window, cx| window.bounds_changed(cx))
                    .with_context(|| format!("handling resize for window {:?}", handle.window_id()))
                    .log_err();
            }
        }));
        platform_window.on_moved(Box::new({
            let mut cx = cx.to_async();
            move || {
                handle
                    .update(&mut cx, |_, window, cx| window.moved(cx))
                    .with_context(|| format!("handling move for window {:?}", handle.window_id()))
                    .log_err();
            }
        }));
        platform_window.on_display_changed(Box::new({
            let cx = cx.to_async();
            move || cx.update(|cx| Window::display_changed(handle, cx))
        }));
        platform_window.on_appearance_changed(Box::new({
            let cx = cx.to_async();
            let foreground_executor = cx.foreground_executor().clone();
            move || {
                let mut cx = cx.clone();
                // Defer the update because changing the AppKit appearance may
                // synchronously invoke this callback while App is already borrowed.
                foreground_executor
                    .spawn(async move {
                        handle
                            .update(&mut cx, |_, window, cx| window.appearance_changed(cx))
                            .with_context(|| {
                                format!(
                                    "handling appearance change for window {:?}",
                                    handle.window_id()
                                )
                            })
                            .log_err();
                    })
                    .detach();
            }
        }));
        platform_window.on_button_layout_changed(Box::new({
            let mut cx = cx.to_async();
            move || {
                handle
                    .update(&mut cx, |_, window, cx| window.button_layout_changed(cx))
                    .with_context(|| {
                        format!(
                            "handling button layout change for window {:?}",
                            handle.window_id()
                        )
                    })
                    .log_err();
            }
        }));
        platform_window.on_active_status_change(Box::new({
            let mut cx = cx.to_async();
            move |active| {
                handle
                    .update(&mut cx, |_, window, cx| {
                        window.active.set(active);
                        if !active {
                            window.long_press_timer.take();
                            if let Some(gesture) = window.touch_gestures.cancel_touches(None) {
                                window.dispatch_recognized_touch_gesture(gesture, cx);
                            }
                            // The release of a key that is down goes to another window.
                            window.focus_generation.advance();
                            window.mouse_press_generation =
                                window.mouse_press_generation.wrapping_add(1);
                            window.button_press_sequence =
                                window.button_press_sequence.wrapping_add(1);
                            for generation in window.pressed_buttons.values_mut() {
                                *generation = window.button_press_sequence;
                            }
                        }
                        #[cfg(target_os = "macos")]
                        if active && let Some(tabs) = window.platform_window.tabbed_windows() {
                            SystemWindowTabController::sync_tab_group(cx, tabs);
                        }
                        window.modifiers = window.platform_window.modifiers();
                        window.capslock = window.platform_window.capslock();
                        window.pending_modifier.reset(window.modifiers);
                        // Without a timeout, a binding would still wait when the user comes back.
                        if !active
                            && let Some(pending) = &window.pending_input
                            && pending.timeout.is_none()
                        {
                            window.clear_pending_keystrokes(cx);
                        }
                        window
                            .activation_observers
                            .clone()
                            .retain(|callback| callback(window, cx));

                        window.bounds_changed(cx);
                        window.refresh();

                        #[cfg(target_os = "macos")]
                        SystemWindowTabController::update_last_active(cx, window.handle.id);
                    })
                    .with_context(|| {
                        format!(
                            "handling active status change for window {:?}",
                            handle.window_id()
                        )
                    })
                    .log_err();
            }
        }));
        platform_window.on_visibility_change(Box::new({
            let mut cx = cx.to_async();
            move |_| {
                handle
                    .update(&mut cx, |_, window, cx| {
                        window.refresh_visibility(cx);
                    })
                    .with_context(|| {
                        format!(
                            "handling visibility change for window {:?}",
                            handle.window_id()
                        )
                    })
                    .log_err();
            }
        }));
        platform_window.on_hover_status_change(Box::new({
            let mut cx = cx.to_async();
            move |active| {
                handle
                    .update(&mut cx, |_, window, cx| {
                        window.hovered.set(active);
                        window.refresh_pointer_presence(cx);
                        window.reset_cursor_style(cx);
                    })
                    .with_context(|| {
                        format!(
                            "handling hover status change for window {:?}",
                            handle.window_id()
                        )
                    })
                    .log_err();
            }
        }));
        platform_window.on_input({
            let mut cx = cx.to_async();
            Box::new(move |mut event| {
                handle
                    .update(&mut cx, |_, window, cx| {
                        event.unscale(window.content_scale);
                        window.focus_restores = 0;
                        window.dispatch_event(event, cx)
                    })
                    .with_context(|| {
                        format!("dispatching input for window {:?}", handle.window_id())
                    })
                    .log_err()
                    .unwrap_or(DispatchEventResult::default())
            })
        });
        platform_window.on_hit_test_window_control({
            let mut cx = cx.to_async();
            Box::new(move |position| {
                handle
                    .update(&mut cx, |_, window, _cx| {
                        let areas = &window.rendered_frame.window_control_hitboxes;
                        // Hit hitboxes are ordered front to back, so a button wins over the
                        // drag area behind it. Those past the hover count are hit for scrolling
                        // only.
                        let position = position / window.content_scale;
                        let hit_test = window.rendered_frame.hit_test(position);
                        hit_test.ids[..hit_test.hover_hitbox_count]
                            .iter()
                            .find_map(|hit_id| {
                                areas
                                    .iter()
                                    .find(|(_, hitbox_id)| hitbox_id == hit_id)
                                    .map(|(area, _)| *area)
                            })
                    })
                    .with_context(|| {
                        format!(
                            "hit-testing window controls for window {:?}",
                            handle.window_id()
                        )
                    })
                    .log_err()
                    .unwrap_or(None)
            })
        });
        platform_window.on_hit_test_native_view({
            let mut cx = cx.to_async();
            Box::new(move |position| {
                // The platform can ask while this window is already being
                // updated, in which case the event stays with GPUI.
                handle
                    .update(&mut cx, |_, window, _| {
                        window.hit_test_native_view(position / window.content_scale)
                    })
                    .ok()
                    .flatten()
            })
        });
        platform_window.on_key_down_before_native_view({
            let mut cx = cx.to_async();
            Box::new(move |event| {
                handle
                    .update(&mut cx, |_, window, cx| {
                        window.dispatch_key_down_before_native_view(event, cx)
                    })
                    .unwrap_or(false)
            })
        });
        platform_window.on_native_view_focused({
            let mut cx = cx.to_async();
            Box::new(move |id| {
                handle
                    .update(&mut cx, |_, window, cx| window.focus_native_view(id, cx))
                    .with_context(|| {
                        format!("focusing a native view in window {:?}", handle.window_id())
                    })
                    .log_err();
            })
        });
        #[cfg(target_os = "macos")]
        Self::register_tab_callbacks(platform_window.as_ref(), handle, cx);

        if let Some(app_id) = app_id {
            platform_window.set_app_id(&app_id);
        }

        #[cfg(all(any(target_os = "linux", target_os = "freebsd"), feature = "x11"))]
        {
            if explicit_window_position {
                platform_window.set_initial_position_hint().log_err();
            }
            platform_window.map_window().unwrap();
        }

        Ok(Window {
            handle,
            invalidator,
            removed: false,
            native_close_requested,
            mode: WindowMode::of(&*platform_window),
            shows_position: Cell::new(false),
            shows_hover_status: Cell::new(false),
            platform_window,
            display_id,
            display_observers: SingleSubscriberSet::new(),
            is_resizable,
            is_minimizable,
            sprite_atlas,
            image_atlas_cache: WindowImageAtlasCache::new(MAX_INACTIVE_IMAGE_ATLAS_BYTES),
            idle_image_eviction: None,
            last_atlas_scale_factor: scale_factor,
            text_system,
            glyph_cache: WindowGlyphCache::new(),
            text_rendering_mode: cx.text_rendering_mode.clone(),
            can_use_subpixel_rendering,
            corner_curve: CornerCurve::default(),
            drawn_text_rendering_mode: cx.text_rendering_mode.get(),
            drawn_font_smoothing: cx.text_system().font_smoothing(),
            rem_size: px(16.),
            rem_size_override_stack: SmallVec::new(),
            content_clip_end: None,
            viewport_size: content_size,
            layout_engine: Some(TaffyLayoutEngine::new()),
            prepaint_layout_id: None,
            root: None,
            element_id_stack: ElementIdStack::default(),
            text_style_stack: TextStyleStack::new(),
            rendered_entity_stack: Vec::new(),
            element_offset_stack: Vec::new(),
            content_mask_stack: Vec::new(),
            deferred_drag_opacity: None,
            pending_drag_over_updates: FxHashSet::default(),
            element_opacity: 1.0,
            in_invisible_element: false,
            laid_out_views: None,
            prepaint_group_hover: SmallVec::new(),
            requested_autoscroll: None,
            last_text_input_configuration: None,
            focused_text_input: None,
            rendered_frame: Frame::new(DispatchTree::new(cx.keymap.clone(), cx.actions.clone())),
            freed_records: FreedRecords::default(),
            next_frame_callbacks,
            next_hitbox_id: HitboxId::FIRST,
            native_views: Vec::new(),
            next_native_view_id: NativeViewId::FIRST,
            next_tooltip_id: TooltipId::default(),
            tooltip_bounds: None,
            dirty_views: FxHashSet::default(),
            dirty_views_retention: BufferRetention::default(),
            processed_view_notifications: 0,
            focus_listeners: SingleSubscriberSet::new(),
            focus_lost_listeners: SingleSubscriberSet::new(),
            focus_lost_path: SmallVec::new(),
            focus_restores: 0,
            default_prevented: true,
            scroll_gesture: None,
            locked_scroll_axis: None,
            mouse_position,
            mouse_hit_test: HitTest::default(),
            scroll_hit_test: None,
            pointer_left: false,
            pressed_buttons: FxHashMap::default(),
            button_press_sequence: 0,
            mouse_press_generation: 0,
            modifiers,
            capslock,
            scale_factor,
            content_scale: 1.,
            bounds_observers: SingleSubscriberSet::new(),
            appearance,
            appearance_observers: SingleSubscriberSet::new(),
            button_layout_observers: SingleSubscriberSet::new(),
            active,
            visibility,
            visibility_observers: SingleSubscriberSet::new(),
            hovered,
            needs_present,
            scene_animation_interval,
            input_rate_tracker,
            hover_readers: hover_readers::HoverReaders::default(),
            #[cfg(feature = "profiler")]
            window_profiler: profiler::WindowProfiler::with_clock(handle.window_id(), clock)?,
            last_input_modality: InputModality::Mouse,
            steps_touch_momentum: false,
            touch_gestures: TouchGestureRecognizer::new(
                cx.platform
                    .gestures()
                    .map_or_else(GestureTuning::default, |gestures| gestures.tuning()),
            ),
            scrolled_bounds: None,
            touch_prediction_enabled: true,
            long_press_timer: None,
            long_press_capture: None,
            long_press_cleanup: None,
            refreshing: false,
            drag_drawn: false,
            activation_observers: SingleSubscriberSet::new(),
            focus: None,
            focus_enabled: true,
            focus_generation: FocusGeneration::INITIAL,
            tab_stop_reveal: tab_reveal::TabStopReveal::Idle,
            pending_input: None,
            pending_modifier: ModifierState::default(),
            key_press_generations: FxHashMap::default(),
            pending_input_observers: SingleSubscriberSet::new(),
            binding_waited_after_shortcut: false,
            prompt: None,
            client_inset: None,
            image_cache_stack: Vec::new(),
            captured_element: None,
            captured_hitbox: None,
            capture_button: None,
            dispatched_mouse_down: None,
            secondary_drag_buttons: SmallVec::new(),
            #[cfg(any(feature = "inspector", debug_assertions))]
            inspector: None,
            #[cfg(feature = "profiler")]
            debug_frame_overlay: crate::debug_overlay::DebugFrameOverlay::new(),
            a11y: A11y::new(
                a11y_active_flag,
                accessibility_force_disabled,
                initial_window_title,
            ),
        })
    }

    #[cfg(target_os = "macos")]
    fn register_tab_callbacks(platform: &dyn PlatformWindow, handle: AnyWindowHandle, cx: &App) {
        let callback = |operation: &'static str, action: fn(&mut Window, &mut App)| {
            let cx = cx.to_async();
            Box::new(move || {
                cx.spawn(async move |cx| {
                    handle
                        .update(cx, |_, window, cx| action(window, cx))
                        .with_context(|| format!("{operation} for window {:?}", handle.window_id()))
                        .log_err();
                })
                .detach();
            })
        };
        platform.on_move_tab_to_new_window(callback("moving tab to new window", |window, cx| {
            SystemWindowTabController::move_tab_to_new_window(cx, window.handle.id);
        }));
        platform.on_merge_all_windows(callback("merging all windows", |window, cx| {
            SystemWindowTabController::merge_all_windows(cx, window.handle.id);
        }));
        platform.on_select_next_tab(callback("selecting next tab", |window, cx| {
            SystemWindowTabController::select_next_tab(cx, window.handle.id);
        }));
        platform.on_select_previous_tab(callback("selecting previous tab", |window, cx| {
            SystemWindowTabController::select_previous_tab(cx, window.handle.id);
        }));
        platform.on_toggle_tab_bar(callback("toggling tab bar", |window, cx| {
            SystemWindowTabController::set_visible(cx, window.platform_window.tab_bar_visible());
        }));
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[expect(missing_docs)]
pub struct DispatchEventResult {
    pub propagate: bool,
    pub default_prevented: bool,
}

impl Window {
    pub(crate) fn was_view_rendered(&self, view_id: EntityId) -> bool {
        self.rendered_frame
            .dispatch_tree
            .view_path_reversed(view_id)
            .next()
            .is_some()
    }

    pub(crate) fn refresh_visibility(&mut self, cx: &mut App) {
        let visibility = self.platform_window.visibility();
        if self.visibility != visibility {
            self.visibility = visibility;
            #[cfg(feature = "profiler")]
            profiler::journal::record_window_visibility(self.handle.window_id(), visibility);
            self.visibility_observers
                .clone()
                .retain(|callback| callback(visibility, self, cx));
        }
        #[cfg(feature = "profiler")]
        if self.invalidator.is_dirty() || self.needs_present.get() {
            profiler::journal::record_frame_pending(
                self.handle.window_id(),
                self.window_profiler.now(),
            );
        }
    }

    /// This window's part of [`App::debug_state`].
    ///
    /// Values GPUI caches are reported next to what the platform reports now,
    /// so a stale cache shows up as a mismatch.
    pub(crate) fn debug_state(&self) -> serde_json::Value {
        let platform_window = &self.platform_window;
        serde_json::json!({
            "id": self.handle.window_id().as_u64(),
            "title": platform_window.get_title(),
            "bounds": platform_window.bounds(),
            "window_bounds": format!("{:?}", platform_window.window_bounds()),
            "content_size": platform_window.content_size(),
            "viewport_size": self.viewport_size,
            "scale_factor": {
                "cached": self.scale_factor,
                "platform": platform_window.scale_factor(),
            },
            "display_id": {
                "cached": self.display_id.map(u64::from),
                "platform": platform_window.display().map(|display| u64::from(display.id())),
            },
            "active": {
                "cached": self.active.get(),
                "platform": platform_window.is_active(),
            },
            "hovered": {
                "cached": self.hovered.get(),
                "platform": platform_window.is_hovered(),
            },
            "visibility": {
                "cached": format!("{:?}", self.visibility),
                "platform": format!("{:?}", platform_window.visibility()),
            },
            "appearance": {
                "cached": format!("{:?}", self.appearance),
                "platform": format!("{:?}", platform_window.appearance()),
            },
            "is_fullscreen": platform_window.is_fullscreen(),
            "is_maximized": platform_window.is_maximized(),
            "mouse_position": {
                "cached": self.mouse_position,
                "platform": platform_window.mouse_position(),
            },
            "modifiers": {
                "cached": self.modifiers,
                "platform": platform_window.modifiers(),
            },
            "cursor_style": self.rendered_frame.cursor_style(self),
            "frame": {
                "dirty": self.invalidator.is_dirty(),
                "needs_present": self.needs_present.get(),
                "refreshing": self.refreshing,
                "next_frame_callbacks": self.next_frame_callbacks.borrow().len(),
            },
            "gpu": platform_window.gpu_specs(),
            "platform": platform_window.debug_state(),
        })
    }

    /// Whether the platform is presenting this window's frames (see
    /// [`WindowVisibility`]).
    pub fn visibility(&self) -> WindowVisibility {
        self.visibility
    }

    /// Whether frames drawn for this window will be shown.
    ///
    /// This is not the window's shown/hidden state: a shown window that is
    /// fully behind another window, minimized, or on a sleeping display is not
    /// visible here.
    pub fn is_visible(&self) -> bool {
        self.visibility.is_visible()
    }

    /// Registers a callback to be invoked when the window's visibility changes.
    pub fn observe_window_visibility(
        &self,
        mut callback: impl FnMut(WindowVisibility, &mut Window, &mut App) + 'static,
    ) -> Subscription {
        self.visibility_observers
            .insert(Box::new(move |visibility, window, cx| {
                callback(visibility, window, cx);
                true
            }))
    }

    /// Registers a callback to be invoked when the window appearance changes.
    pub fn observe_window_appearance(
        &self,
        mut callback: impl FnMut(&mut Window, &mut App) + 'static,
    ) -> Subscription {
        self.appearance_observers
            .insert(Box::new(move |window, cx| {
                callback(window, cx);
                true
            }))
    }

    /// Registers a callback to be invoked when the window button layout changes.
    pub fn observe_button_layout_changed(
        &self,
        mut callback: impl FnMut(&mut Window, &mut App) + 'static,
    ) -> Subscription {
        self.button_layout_observers
            .insert(Box::new(move |window, cx| {
                callback(window, cx);
                true
            }))
    }

    /// Replaces the root entity of the window with a new one.
    pub fn replace_root<E>(
        &mut self,
        cx: &mut App,
        build_view: impl FnOnce(&mut Window, &mut Context<E>) -> E,
    ) -> Entity<E>
    where
        E: 'static + Render,
    {
        let view = cx.new(|cx| build_view(self, cx));
        self.root = Some(view.clone().into());
        self.refresh();
        view
    }

    /// Returns the root entity of the window, if it has one.
    pub fn root<E>(&self) -> Option<Option<Entity<E>>>
    where
        E: 'static + Render,
    {
        self.root
            .as_ref()
            .map(|view| view.clone().downcast::<E>().ok())
    }

    /// Obtain a handle to the window that belongs to this context.
    pub fn window_handle(&self) -> AnyWindowHandle {
        self.handle
    }

    /// Mark the window as dirty, scheduling it to be redrawn on the next frame.
    pub fn refresh(&mut self) {
        if self.invalidator.can_schedule_frame() {
            self.invalidate_for_refresh();
        }
    }

    /// Like [`Self::refresh`], but also paints text anew that didn't change, for when its glyphs
    /// may look different now.
    fn refresh_glyphs(&mut self) {
        self.refresh();
        self.glyph_cache.generation = self.glyph_cache.generation.wrapping_add(1);
    }

    pub(crate) fn invalidate_for_refresh(&mut self) {
        self.refreshing = true;
        self.mark_dirty();
    }

    /// Schedules a frame that keeps cached views unless they were notified.
    fn mark_dirty(&self) {
        self.invalidator.set_dirty(
            true,
            #[cfg(feature = "profiler")]
            || self.window_profiler.now(),
        );
    }

    pub(crate) fn is_native_close_requested(&self) -> bool {
        self.native_close_requested.get()
    }

    /// Close this window.
    pub fn remove_window(&mut self) {
        self.removed = true;
    }

    /// Accessor for the text system.
    pub fn text_system(&self) -> &Rc<WindowTextSystem> {
        &self.text_system
    }

    /// The current text style. Which is composed of all the style refinements provided to `with_text_style`.
    pub fn text_style(&self) -> TextStyle {
        self.text_style_stack.current()
    }

    pub(crate) fn text_align(&self) -> crate::TextAlign {
        self.text_style_stack.text_align()
    }

    /// Check if the platform window is maximized.
    ///
    /// On some platforms (namely Windows) this is different than the bounds being the size of the display
    pub fn is_maximized(&self) -> bool {
        self.platform_window.is_maximized()
    }

    /// Requests a window decoration style on X11 or Wayland.
    #[cfg(any(target_os = "linux", target_os = "freebsd"))]
    pub fn request_decorations(&self, decorations: WindowDecorations) {
        self.platform_window.request_decorations(decorations);
    }

    /// Set the exclusive zone for a layer-shell surface: how much screen space it
    /// reserves so other surfaces avoid occluding it (e.g. a panel reserving space).
    /// Positive values reserve that distance from the anchored edge, 0 lets the
    /// surface be moved out of others' exclusive zones, and -1 ignores reserved
    /// space and may extend under other surfaces. (Wayland layer-shell windows only)
    #[cfg(all(any(target_os = "linux", target_os = "freebsd"), feature = "wayland"))]
    pub fn set_exclusive_zone(&self, zone: Pixels) {
        // 0 and -1 aren't distances.
        let zone = if zone > px(0.) {
            zone * self.content_scale
        } else {
            zone
        };
        self.platform_window.set_exclusive_zone(zone);
    }

    /// Set which anchored edge a layer-shell surface's exclusive zone applies to.
    /// This is only needed to disambiguate a corner-anchored surface; otherwise the
    /// edge is deduced from the anchor. The edge must be a single edge the surface
    /// is anchored to, or it is ignored. (Wayland layer-shell windows only)
    #[cfg(all(any(target_os = "linux", target_os = "freebsd"), feature = "wayland"))]
    pub fn set_exclusive_edge(&self, edge: crate::layer_shell::Anchor) {
        self.platform_window.set_exclusive_edge(edge);
    }

    /// Start an interactive window resize operation if this window is resizable.
    pub fn start_window_resize(&self, edge: ResizeEdge) {
        if self.is_resizable {
            self.platform_window.start_window_resize(edge);
        }
    }

    /// Sets the window's input region, the area that receives pointer
    /// and touch input. Events outside it pass through to whatever is below the window.
    /// Supported on macOS, Windows, Wayland, and X11 with the SHAPE input extension.
    ///
    /// On macOS and Windows, only a window with an empty region lets events through to other
    /// applications. Around the rectangles of any other region, clicks reach neither this window nor
    /// another application.
    ///
    /// - `Some(rects)` restricts input to the union of `rects`, in window coordinates.
    /// - `Some(&[])` is an empty region, so the window receives no pointer or touch input.
    /// - `None` resets the region to the default, so the whole window receives input again.
    pub fn set_input_region(&self, region: Option<&[Bounds<Pixels>]>) {
        let scaled = region.map(|region| {
            let scale = |bounds: &Bounds<Pixels>| bounds.map(|value| value * self.content_scale);
            region.iter().map(scale).collect::<Vec<_>>()
        });
        self.platform_window.set_input_region(scaled.as_deref());
    }

    /// Returns the [`WindowBounds`] to use when reopening this window.
    ///
    /// The bounds use the same terms as [`Self::bounds`]. On Windows, maximized
    /// and fullscreen windows report their restore frame in the logical pixels
    /// of the display they restore to. On macOS, a zoomed window reports its
    /// current frame as [`WindowBounds::Windowed`].
    pub fn window_bounds(&self) -> WindowBounds {
        self.platform_window.window_bounds()
    }

    pub(crate) fn display_id(&self) -> Option<DisplayId> {
        self.display_id
    }

    /// Returns the window bounds excluding client-side decoration insets.
    pub fn inner_window_bounds(&self) -> WindowBounds {
        self.platform_window.inner_window_bounds()
    }

    /// Encode the window's native restorable state into an opaque blob.
    /// Returns `None` on platforms without native state restoration or if encoding fails.
    pub fn native_window_state(&self) -> Option<Vec<u8>> {
        self.platform_window.native_window_state()
    }

    /// Restore the window's native state from a blob previously produced
    /// by [`Window::native_window_state`]. A no-op on platforms without native state restoration.
    pub fn restore_native_window_state(&self, state: &[u8]) {
        self.platform_window.restore_native_window_state(state);
    }

    /// Dispatch the given action on the currently focused element.
    pub fn dispatch_action(&mut self, action: Box<dyn Action>, cx: &mut App) {
        let focus_id = self.focused(cx).map(|handle| handle.id);

        let window = self.handle;
        cx.defer(move |cx| {
            window
                .update(cx, |_, window, cx| {
                    // An element that was shown and focused just now has not been drawn yet.
                    if window.invalidator.is_dirty()
                        && focus_id.is_some_and(|focus_id| {
                            let dispatch_tree = &window.rendered_frame.dispatch_tree;
                            dispatch_tree.focusable_node_id(focus_id).is_none()
                        })
                    {
                        window.draw(cx).clear(cx);
                    }
                    let node_id = window.focus_node_id_in_rendered_frame(focus_id);
                    window.dispatch_action_on_node(node_id, action.as_ref(), cx);
                })
                .with_context(|| format!("dispatching action for window {:?}", window.window_id()))
                .log_err();
        })
    }

    /// Schedules the given function to be run at the end of the current effect cycle, allowing entities
    /// that are currently on the stack to be returned to the app.
    pub fn defer(&self, cx: &mut App, f: impl FnOnce(&mut Window, &mut App) + 'static) {
        let handle = self.handle;
        cx.defer(move |cx| {
            handle.update(cx, |_, window, cx| f(window, cx)).ok();
        });
    }

    /// Subscribe to events emitted by a entity.
    /// The entity to which you're subscribing must implement the [`EventEmitter`] trait.
    /// The callback will be invoked a handle to the emitting entity, the event, and a window context for the current window.
    pub fn observe<T: 'static>(
        &mut self,
        observed: &Entity<T>,
        cx: &mut App,
        mut on_notify: impl FnMut(Entity<T>, &mut Window, &mut App) + 'static,
    ) -> Subscription {
        let entity_id = observed.entity_id();
        let observed = observed.downgrade();
        let window_handle = self.handle;
        cx.new_observer(
            entity_id,
            Box::new(move |cx| {
                window_handle
                    .update(cx, |_, window, cx| {
                        if let Some(handle) = observed.upgrade() {
                            on_notify(handle, window, cx);
                            true
                        } else {
                            false
                        }
                    })
                    .unwrap_or(false)
            }),
        )
    }

    /// Subscribe to events emitted by a entity.
    /// The entity to which you're subscribing must implement the [`EventEmitter`] trait.
    /// The callback will be invoked a handle to the emitting entity, the event, and a window context for the current window.
    pub fn subscribe<Emitter, Evt>(
        &mut self,
        entity: &Entity<Emitter>,
        cx: &mut App,
        mut on_event: impl FnMut(Entity<Emitter>, &Evt, &mut Window, &mut App) + 'static,
    ) -> Subscription
    where
        Emitter: EventEmitter<Evt>,
        Evt: 'static,
    {
        let entity_id = entity.entity_id();
        let handle = entity.downgrade();
        let window_handle = self.handle;
        cx.new_subscription(
            entity_id,
            (
                TypeId::of::<Evt>(),
                Box::new(move |event, cx| {
                    window_handle
                        .update(cx, |_, window, cx| {
                            if let Some(entity) = handle.upgrade() {
                                let event = event.downcast_ref().expect("invalid event type");
                                on_event(entity, event, window, cx);
                                true
                            } else {
                                false
                            }
                        })
                        .unwrap_or(false)
                }),
            ),
        )
    }

    /// Register a callback to be invoked when the given `Entity` is released.
    pub fn observe_release<T>(
        &self,
        entity: &Entity<T>,
        cx: &mut App,
        on_release: impl FnOnce(&mut T, &mut Window, &mut App) + 'static,
    ) -> Subscription
    where
        T: 'static,
    {
        cx.observe_release_in(entity, self, on_release)
    }

    /// Creates an [`AsyncWindowContext`], which has a static lifetime and can be held across
    /// await points in async code.
    pub fn to_async(&self, cx: &App) -> AsyncWindowContext {
        AsyncWindowContext::new_context(cx.to_async(), self.handle)
    }

    /// Schedule the given closure to be run directly after the current frame is rendered.
    pub fn on_next_frame(&self, callback: impl FnOnce(&mut Window, &mut App) + 'static) {
        RefCell::borrow_mut(&self.next_frame_callbacks).push(Box::new(callback));
        self.platform_window.schedule_frame();
        // Next-frame callbacks create frame demand without dirtying the
        // window, so the platform's frame source must be woken explicitly.
        self.invalidator.wake_platform();
    }

    /// Schedule a frame to be drawn on the next animation frame.
    ///
    /// This is useful for elements that need to animate continuously, such as a video player or an animated GIF.
    /// It will cause the window to redraw on the next frame, even if no other changes have occurred.
    ///
    /// If called from within a view, it will notify that view on the next frame. Otherwise, it will refresh the entire window.
    ///
    /// Callers driving purely decorative animations (spinners, pulses, and the
    /// like) should prefer [`AnimationExt::with_animation`](crate::AnimationExt::with_animation),
    /// which automatically respects [`App::reduce_motion`]. When using this
    /// method directly for decorative motion, check [`App::reduce_motion`]
    /// and skip the frame request when it is set.
    pub fn request_animation_frame(&self) {
        match self.rendered_entity_stack.last().copied() {
            Some(entity) => self.on_next_frame(move |_, cx| cx.notify(entity)),
            None => self.on_next_frame(|window, _| window.refresh()),
        }
    }

    pub(crate) fn advance_scene_animations(&mut self, cx: &App) {
        let elapsed = cx.background_executor().now() - cx.synced_animation_epoch;
        self.rendered_frame.scene.advance_animations(elapsed);
    }

    /// Runs all callbacks scheduled via [`Self::on_next_frame`], returning how many ran.
    ///
    /// This only runs callbacks. Use [`crate::TestAppContext::run_frame`]
    /// to deliver a scheduled platform frame including drawing and presentation.
    #[cfg(any(test, feature = "test-support"))]
    pub fn run_next_frame_callbacks(&mut self, cx: &mut App) -> usize {
        let callbacks = self.next_frame_callbacks.take();
        let count = callbacks.len();
        for callback in callbacks {
            callback(self, cx);
        }
        count
    }

    /// Runs queued callbacks without delivering a platform frame.
    #[cfg(any(test, feature = "test-support"))]
    #[deprecated(
        since = "0.4.0",
        note = "use run_next_frame_callbacks for callbacks only, or TestAppContext::run_frame between updates for scheduled frames"
    )]
    pub fn simulate_next_frame(&mut self, cx: &mut App) -> usize {
        self.run_next_frame_callbacks(cx)
    }

    /// Spawn the future returned by the given closure on the application thread pool.
    /// The closure is provided a handle to the current window and an `AsyncWindowContext` for
    /// use within your future.
    #[track_caller]
    pub fn spawn<AsyncFn, R>(&self, cx: &App, f: AsyncFn) -> Task<R>
    where
        R: 'static,
        AsyncFn: AsyncFnOnce(&mut AsyncWindowContext) -> R + 'static,
    {
        let handle = self.handle;
        cx.spawn(async move |app| {
            let mut async_window_cx = AsyncWindowContext::new_context(app.clone(), handle);
            f(&mut async_window_cx).await
        })
    }

    /// Spawn the future returned by the given closure on the application thread
    /// pool, with the given priority. The closure is provided a handle to the
    /// current window and an `AsyncWindowContext` for use within your future.
    #[track_caller]
    pub fn spawn_with_priority<AsyncFn, R>(
        &self,
        priority: Priority,
        cx: &App,
        f: AsyncFn,
    ) -> Task<R>
    where
        R: 'static,
        AsyncFn: AsyncFnOnce(&mut AsyncWindowContext) -> R + 'static,
    {
        let handle = self.handle;
        cx.spawn_with_priority(priority, async move |app| {
            let mut async_window_cx = AsyncWindowContext::new_context(app.clone(), handle);
            f(&mut async_window_cx).await
        })
    }

    /// Notify the window that its bounds have changed.
    ///
    /// This updates internal state like `viewport_size` and `scale_factor` from
    /// the platform window, then notifies observers. Normally called automatically
    /// by the platform's resize callback, but exposed publicly for test infrastructure.
    pub fn bounds_changed(&mut self, cx: &mut App) {
        self.update_bounds(cx);
        self.refresh();
        self.notify_bounds_observers(cx);
    }

    /// Called when the platform window got another position. The frame on screen stays valid
    /// unless it shows the position, so this draws a new one only if something else changed too:
    /// platforms also report a window that was maximized in place as moved.
    fn moved(&mut self, cx: &mut App) {
        let (scale_factor, viewport_size, mode) =
            (self.scale_factor, self.viewport_size, self.mode);
        self.update_bounds(cx);
        let hit_test = self.rendered_frame.hit_test(self.mouse_position);
        if self.shows_position.get()
            || self.scale_factor != scale_factor
            || self.viewport_size != viewport_size
            || self.mode != mode
            || hit_test.ids != self.mouse_hit_test.ids
            || hit_test.hover_hitbox_count != self.mouse_hit_test.hover_hitbox_count
            || cx.has_active_drag()
        {
            self.refresh();
        }
        self.notify_bounds_observers(cx);
    }

    fn update_bounds(&mut self, cx: &mut App) {
        let scale_factor = self.platform_window.scale_factor() * self.content_scale;
        if self.scale_factor != scale_factor {
            self.scale_factor = scale_factor;
            if let Some(layout_engine) = self.layout_engine.as_mut() {
                layout_engine.clear_layout_cache();
            }
        }
        let content_size = self.platform_window.content_size();
        self.viewport_size = content_size.map(|value| value / self.content_scale);
        self.mode = WindowMode::of(&*self.platform_window);
        self.platform_window.a11y_update_window_bounds();
        cx.sync_window_update_display(self);
        self.mouse_position = self.platform_window.mouse_position() / self.content_scale;
    }

    fn notify_bounds_observers(&mut self, cx: &mut App) {
        self.bounds_observers
            .clone()
            .retain(|callback| callback(self, cx));
    }

    fn display_changed(handle: AnyWindowHandle, cx: &mut App) {
        let moved_to = handle
            .update(cx, |_, window, _| {
                let display_id = window.platform_window.display().map(|display| display.id());
                let moved = display_id != window.display_id;
                window.display_id = display_id;
                moved.then_some(display_id)
            })
            .with_context(|| {
                format!(
                    "handling display change for window {:?}",
                    handle.window_id()
                )
            })
            .log_err()
            .flatten();
        let Some(display_id) = moved_to else {
            return;
        };
        // The platform's notifications about the window and about displays
        // arrive in no guaranteed order, so make sure App knows the display
        // before the window's observers read its state.
        if let Some(display_id) = display_id
            && !cx.knows_display(display_id)
        {
            cx.displays_changed();
        }
        handle
            .update(cx, |_, window, cx| window.notify_display_observers(cx))
            .with_context(|| {
                format!(
                    "notifying display observers for window {:?}",
                    handle.window_id()
                )
            })
            .log_err();
    }

    pub(crate) fn notify_display_observers(&mut self, cx: &mut App) {
        self.display_observers
            .clone()
            .retain(|callback| callback(self, cx));
    }

    /// The time between refreshes of the display the window is on, as of the
    /// platform's last display change notification. Variable refresh rate
    /// displays report their maximum rate. Returns `None` when the platform
    /// doesn't report it.
    pub fn refresh_interval(&self, cx: &App) -> Option<Duration> {
        cx.display_refresh_interval(self.display_id?)
    }

    /// Registers a callback invoked when the window moves to another display
    /// or its display's properties change, for example its refresh
    /// interval. [`Self::refresh_interval`] already returns the new value
    /// when the callback runs.
    pub fn observe_window_display(
        &self,
        mut callback: impl FnMut(&mut Window, &mut App) + 'static,
    ) -> Subscription {
        self.display_observers.insert(Box::new(move |window, cx| {
            callback(window, cx);
            true
        }))
    }

    /// Returns the window's bounds as the platform reports them.
    ///
    /// What they cover and which coordinate space they use depends on the
    /// platform:
    /// - macOS: the outer frame, including a native titlebar, relative to the
    ///   window's display.
    /// - Windows: the visible frame, including a native titlebar and the thin
    ///   visible border but not the invisible resize borders, in the scaled
    ///   virtual-desktop coordinates that [`PlatformDisplay::bounds`] also uses.
    /// - X11: the window including client-side decoration insets, in X screen
    ///   coordinates.
    /// - Wayland: the surface. Compositors don't report where they place a
    ///   window, so the origin can be the one requested at creation rather than
    ///   the actual position.
    /// - Web: the canvas, with a zero origin.
    ///
    /// The bounds don't depend on [`Self::content_scale`].
    ///
    /// The size can exceed [`Self::viewport_size`] by the window's frame: a
    /// native titlebar on macOS and Windows, and the visible border on Windows.
    ///
    /// The window is drawn again when it moves only if this was called while drawing it.
    pub fn bounds(&self) -> Bounds<Pixels> {
        if !self.rendered_entity_stack.is_empty() {
            self.shows_position.set(true);
        }
        self.platform_window.bounds()
    }

    /// Returns the regions of this window obscured by system UI and the keyboard.
    pub fn insets(&self) -> WindowInsets {
        let insets = self.platform_window.insets();
        let scale = |value: &Pixels| *value / self.content_scale;
        WindowInsets {
            safe_area: insets.safe_area.map(scale),
            ime: insets.ime.map(scale),
            corner_radii: insets.corner_radii.map(scale),
        }
    }

    /// Renders the current frame's scene to a texture and returns the pixel data as a BGRA image.
    /// This does not present the frame to screen - useful for visual testing where we want
    /// to capture what would be rendered without displaying it or requiring the window to be visible.
    #[cfg(any(test, feature = "test-support"))]
    pub fn render_to_image(&self) -> anyhow::Result<crate::BgraImage> {
        self.platform_window
            .render_to_image(&self.rendered_frame.scene)
    }

    /// Redraws pending changes before capturing the scene of an offscreen window.
    #[cfg(any(test, feature = "test-support"))]
    pub fn capture_screenshot(&mut self, cx: &mut App) -> anyhow::Result<crate::BgraImage> {
        self.draw_if_dirty(cx);
        self.render_to_image()
    }

    /// Borrows the most recently rendered frame's scene, so benchmarks can validate their
    /// output and report batch counts without cloning it.
    #[cfg(feature = "bench-support")]
    pub fn rendered_scene(&self) -> &Scene {
        &self.rendered_frame.scene
    }

    /// Returns the quads in the most recently rendered frame's scene, so tests can assert on
    /// painted output without rasterizing the frame. Quad bounds are in scaled pixels and are
    /// not clipped; each quad carries the content mask it will be clipped to when drawn. Quads
    /// whose bounds don't intersect their content mask are culled at paint time and won't appear.
    #[cfg(any(test, feature = "test-support"))]
    pub fn painted_quads(&self) -> Vec<Quad> {
        self.rendered_frame.scene.quads.clone()
    }

    /// Returns the underlines in the most recently rendered frame's scene.
    #[cfg(any(test, feature = "test-support"))]
    pub fn painted_underlines(&self) -> Vec<Underline> {
        self.rendered_frame.scene.underlines.clone()
    }

    /// Requests a new size for the window's content area without requesting a
    /// move.
    ///
    /// The size has the same meaning as [`Self::viewport_size`]. The platform
    /// or window manager may still move the window. To restore geometry read
    /// from [`Self::bounds`], use [`Self::set_bounds`] instead.
    pub fn resize(&mut self, size: Size<Pixels>) {
        self.platform_window
            .resize(size.map(|value| value * self.content_scale));
    }

    /// Requests new bounds (origin and size) for the window.
    ///
    /// `bounds` uses the same terms as [`Self::bounds`], so passing back saved
    /// bounds restores them. The size can therefore differ from the one
    /// [`Self::resize`] takes. How `display_id` is used depends on the platform:
    /// - macOS: `bounds` is relative to that display (the window's current
    ///   display when `None`), so it chooses where the window goes.
    /// - Windows: `bounds` is in virtual-desktop coordinates, so its origin
    ///   chooses where the window goes. `display_id` only selects the scale
    ///   factor used to convert it (the window's current one when `None`).
    /// - X11: ignored. The move is best-effort within the window's X screen.
    ///
    /// Bounds updates are asynchronous on native desktop backends and subject
    /// to platform and window-manager constraints. On backends that honor
    /// `display_id` (macOS, Windows, and `TestWindow`), ignored when an
    /// explicit `Some(display_id)` is not currently connected. Ignored while
    /// the window is fullscreen (and while maximized or minimized on Windows,
    /// or maximized on X11 and `TestWindow`). Platforms that cannot position top-level windows
    /// (such as Wayland, web, and iOS) delegate to [`Self::resize`] when not
    /// fullscreen, which may itself be a no-op (for example on iOS).
    pub fn set_bounds(&mut self, bounds: Bounds<Pixels>, display_id: Option<DisplayId>) {
        self.platform_window.set_bounds(bounds, display_id);
    }

    /// Sets the window's minimum content size in display pixels, like
    /// [`WindowOptions::window_min_size`], or removes the limit with `None`.
    ///
    /// If the window is resizable and smaller than the new minimum while
    /// neither maximized nor fullscreen, this requests a resize to meet it.
    pub fn set_min_size(&mut self, size: Option<Size<Pixels>>) {
        self.platform_window.set_min_size(size);
        if let Some(min_size) = size
            && self.is_resizable
            && !self.is_fullscreen()
            && !self.platform_window.is_maximized()
        {
            let current = self.platform_window.content_size();
            let grown = current.max(&min_size);
            if grown != current {
                self.platform_window.resize(grown);
            }
        }
    }

    /// Returns whether or not the window is currently fullscreen
    pub fn is_fullscreen(&self) -> bool {
        self.platform_window.is_fullscreen()
    }

    /// Returns whether the window is currently in simple (borderless) fullscreen,
    /// where it covers the entire screen including the menu bar and notch area.
    /// Always `false` on platforms other than macOS.
    #[cfg(target_os = "macos")]
    pub fn is_simple_fullscreen(&self) -> bool {
        self.platform_window.is_simple_fullscreen()
    }

    pub(crate) fn appearance_changed(&mut self, cx: &mut App) {
        let appearance = self.platform_window.appearance();
        if self.appearance != appearance {
            self.appearance = appearance;
            self.refresh();
        }

        self.appearance_observers
            .clone()
            .retain(|callback| callback(self, cx));
    }

    pub(crate) fn button_layout_changed(&mut self, cx: &mut App) {
        self.refresh();
        self.button_layout_observers
            .clone()
            .retain(|callback| callback(self, cx));
    }

    /// Returns the appearance of the current window.
    pub fn appearance(&self) -> WindowAppearance {
        self.appearance
    }

    /// Returns the size of the drawable area within the window.
    pub fn viewport_size(&self) -> Size<Pixels> {
        self.viewport_size
    }

    /// Returns the platform's visible viewport in window-local logical pixels.
    ///
    /// Unlike `viewport_size`, this can shrink or move when the keyboard opens.
    /// During drawing this is a consistent frame snapshot. Outside drawing it
    /// reflects the latest platform sample, not a synchronous geometry query.
    pub fn visual_viewport_bounds(&self) -> Bounds<Pixels> {
        let bounds = self.platform_window.visual_viewport_bounds();
        bounds.map(|value| value / self.content_scale)
    }

    /// Returns a conservative rectangle avoiding platform-known obscured content.
    ///
    /// Intersects the visual viewport with the full layout area inset by system
    /// safe areas and keyboard occlusion. Unknown overlays cannot be excluded.
    pub fn fully_visible_bounds(&self) -> Bounds<Pixels> {
        let insets = self.insets().effective();
        let viewport = self.viewport_size();
        let left = insets.left.max(Pixels::ZERO).min(viewport.width);
        let top = insets.top.max(Pixels::ZERO).min(viewport.height);
        let right = (viewport.width - insets.right.max(Pixels::ZERO)).max(left);
        let bottom = (viewport.height - insets.bottom.max(Pixels::ZERO)).max(top);
        let safe_bounds = Bounds::from_corners(point(left, top), point(right, bottom));
        let mut visible = safe_bounds.intersect(&self.visual_viewport_bounds());
        visible.size.width = visible.size.width.max(Pixels::ZERO);
        visible.size.height = visible.size.height.max(Pixels::ZERO);
        visible
    }

    /// Requests the virtual keyboard for the currently focused text input.
    ///
    /// Call from a user gesture on platforms that require one. The platform may
    /// decline the request; this does not change focus or the layout viewport.
    pub fn request_virtual_keyboard(&self) {
        self.platform_window.show_soft_keyboard();
    }

    /// Requests dismissal of the virtual keyboard without changing GPUI focus.
    pub fn dismiss_virtual_keyboard(&self) {
        self.platform_window.hide_soft_keyboard();
    }

    /// Returns whether this window is focused by the operating system (receiving key events).
    pub fn is_window_active(&self) -> bool {
        self.active.get()
    }

    /// Returns whether this window is considered to be the window
    /// that currently owns the mouse cursor.
    /// On iOS, which doesn't track the pointer, this follows window activation.
    pub fn is_window_hovered(&self) -> bool {
        if !self.rendered_entity_stack.is_empty() {
            self.shows_hover_status.set(true);
        }
        self.hovered.get()
    }

    /// Toggle zoom on the window.
    pub fn zoom_window(&self) {
        self.platform_window.zoom();
    }

    /// Opens the native window menu at a position relative to the client area on Windows,
    /// Wayland and X11.
    pub fn show_window_menu(&self, position: Point<Pixels>) {
        self.platform_window
            .show_window_menu(position * self.content_scale)
    }

    /// Hands an active pointer press to the window system to move the window.
    ///
    /// Events may not be received during a move operation.
    pub fn start_window_move(&self) {
        self.platform_window.start_window_move()
    }

    /// Lets other applications drop these kinds of content on the window, such as an image from a
    /// web page. Its elements get it as [`ExternalContent`]. By default, a window takes only files.
    ///
    /// Drags that are already over the window are not affected. On macOS, images that the source only
    /// promises as files are not offered.
    pub fn accept_external_content(&self, kinds: ExternalContentKinds) {
        self.platform_window.accept_external_content(kinds);
    }

    /// Sets the width of invisible client-side decorations.
    pub fn set_client_inset(&mut self, inset: Pixels) {
        self.client_inset = Some(inset);
        self.platform_window
            .set_client_inset(inset * self.content_scale);
    }

    /// Sets the client-drawn corner radii so platform effects can match the window's shape.
    #[cfg(all(any(target_os = "linux", target_os = "freebsd"), feature = "wayland"))]
    pub fn set_client_corner_radii(&mut self, radii: Corners<Pixels>) {
        self.platform_window
            .set_client_corner_radii(radii.map(|value| *value * self.content_scale));
    }

    /// Returns the client_inset value by [`Self::set_client_inset`].
    pub fn client_inset(&self) -> Option<Pixels> {
        self.client_inset
    }

    /// Returns whether the application or the window system draws the decorations.
    pub fn window_decorations(&self) -> Decorations {
        self.platform_window.window_decorations()
    }

    /// Returns whether this window is resizable.
    pub fn is_resizable(&self) -> bool {
        self.is_resizable
    }

    /// Returns whether this window is minimizable.
    pub fn is_minimizable(&self) -> bool {
        self.is_minimizable
    }

    /// Returns the controls supported by the platform.
    pub fn window_controls(&self) -> WindowControls {
        self.platform_window.window_controls()
    }

    /// Updates the window's title at the platform level.
    pub fn set_window_title(&mut self, title: &str) {
        self.platform_window.set_title(title);
        if self.a11y.set_window_title(title) && self.a11y.is_active() {
            // Assistive technology reads the title from the root node, which only a new frame
            // updates.
            self.refresh();
        }
    }

    /// Sets the position of the macOS traffic light buttons.
    #[cfg(target_os = "macos")]
    pub fn set_traffic_light_position(&self, position: Point<Pixels>) {
        self.platform_window
            .set_traffic_light_position(position * self.content_scale);
    }

    /// Shows or hides the native titlebar where supported. Currently only macOS
    /// supports this, and the change includes the traffic light buttons.
    pub fn set_native_titlebar_visibility(&self, visible: bool) {
        self.platform_window.set_native_titlebar_visibility(visible);
    }

    /// Sets the application identifier.
    pub fn set_app_id(&mut self, app_id: &str) {
        self.platform_window.set_app_id(app_id);
    }

    /// Sets the window background appearance.
    ///
    /// Text is drawn with the rendering mode chosen for the appearance at the start of the frame,
    /// so a change made while painting applies to text from the next frame.
    pub fn set_background_appearance(&self, background_appearance: WindowBackgroundAppearance) {
        self.platform_window
            .set_background_appearance(background_appearance);
        // The text on screen was drawn for the previous appearance. The next draw notices the
        // change and redraws cached views too.
        if self.can_use_subpixel_rendering
            != can_use_subpixel_rendering(self.platform_window.as_ref())
        {
            self.invalidator.set_dirty(
                true,
                #[cfg(feature = "profiler")]
                || self.window_profiler.now(),
            );
        }
    }

    /// Mark the window as dirty at the platform level.
    #[cfg(target_os = "macos")]
    pub fn set_window_edited(&mut self, edited: bool) {
        self.platform_window.set_edited(edited);
    }

    /// Set the path of the file this window represents.
    /// On macOS, this sets the window's accessibility document property (AXDocument).
    #[cfg(target_os = "macos")]
    pub fn set_document_path(&self, path: Option<&std::path::Path>) {
        self.platform_window.set_document_path(path);
    }

    /// Returns whether `preview_file` can show a preview in this window.
    pub fn can_preview_files(&self) -> bool {
        self.platform_window.can_preview_files()
    }

    /// Shows the platform's preview of a local file. Does nothing on platforms without one.
    /// Relative paths are resolved against the current working directory.
    /// Previewing the same file again closes the preview, and so do single-keystroke
    /// bindings for `toggle_action` while the preview has focus.
    /// On macOS, calls made during a key repeat are ignored, so holding the shortcut
    /// doesn't reopen the preview it just closed.
    pub fn preview_file(&self, path: &std::path::Path, toggle_action: &dyn Action) {
        // `Window::bindings_for_action` uses the stack from building the frame, which is
        // empty in an action handler, so look up the focused element's contexts instead.
        let dismiss_keystrokes = self
            .rendered_frame
            .dispatch_tree
            .bindings_for_action(toggle_action, &self.context_stack())
            .into_iter()
            .filter_map(|binding| match binding.keystrokes() {
                [keystroke] => Some(keystroke.clone()),
                _ => None,
            })
            .collect();
        if let Some(path) = App::path_for_system(path) {
            self.platform_window.preview_file(&path, dismiss_keystrokes);
        }
    }

    /// Determine the display on which the window is visible.
    pub fn display(&self, cx: &App) -> Option<Rc<dyn PlatformDisplay>> {
        cx.platform
            .displays()
            .into_iter()
            .find(|display| Some(display.id()) == self.display_id)
    }

    /// Show the platform character palette.
    #[cfg(target_os = "macos")]
    pub fn show_character_palette(&self) {
        self.platform_window.show_character_palette();
    }

    /// The number of device pixels in a logical pixel: the scale factor of the display
    /// associated with the window times [`Self::content_scale`]. For example, it could
    /// return 2.0 for a "retina" display, indicating that each logical pixel should actually
    /// be rendered as two pixels on screen.
    pub fn scale_factor(&self) -> f32 {
        self.scale_factor
    }

    /// How much larger the window's content is than the display's scale factor makes it. The
    /// default is 1.
    pub fn content_scale(&self) -> f32 {
        self.content_scale
    }

    /// Enlarges or shrinks everything the window draws, as the zoom of a browser does, and keeps
    /// the size of the window. Text and shapes stay sharp.
    ///
    /// The content is laid out in a [`Self::viewport_size`] that is smaller by this scale.
    /// Everything in window coordinates is in the scaled pixels of the content: elements, the
    /// positions of events, insets, and the size [`Self::resize`] takes. [`Self::bounds`],
    /// [`Self::set_bounds`] and [`Self::set_min_size`] stay in the pixels of the display, and so
    /// do the bounds and the minimum size in [`WindowOptions`].
    ///
    /// The scale is for this window only: a popup keeps its place at its anchor, but is shown
    /// at its own scale. Set the input region, the exclusive zone, the client corner radii and
    /// the position of the traffic lights again after a change, if the app uses them.
    ///
    /// Scales that aren't finite or positive are ignored.
    pub fn set_content_scale(&mut self, scale: f32, cx: &mut App) {
        if !scale.is_finite() || scale <= 0. || scale == self.content_scale {
            return;
        }
        self.content_scale = scale;
        if let Some(inset) = self.client_inset {
            self.set_client_inset(inset);
        }
        self.bounds_changed(cx);
        // The next frame lays the text out anew, so the caret has its place only after it.
        self.on_next_frame(|window, _| window.invalidate_character_coordinates());
    }

    /// Overrides the display scale factor for tests.
    #[cfg(any(test, feature = "test-support"))]
    pub fn set_scale_factor(&mut self, scale_factor: f32) {
        if self.scale_factor != scale_factor {
            self.scale_factor = scale_factor;
            if let Some(layout_engine) = self.layout_engine.as_mut() {
                layout_engine.clear_layout_cache();
            }
        }
        self.refresh();
    }

    /// The active size of one rem, including any [`Self::with_rem_size`] override.
    /// Changing an element's text size does not change this value.
    pub fn rem_size(&self) -> Pixels {
        self.rem_size_override_stack
            .last()
            .copied()
            .unwrap_or(self.rem_size)
    }

    /// Sets the window's base rem size, which defaults to 16px.
    pub fn set_rem_size(&mut self, rem_size: impl Into<Pixels>) {
        let rem_size = rem_size.into();
        if self.rem_size == rem_size {
            return;
        }
        self.rem_size = rem_size;
        // Views set it while rendering too, which needs no further frame. Cached views have
        // the rem size in their reuse keys, so a frame is enough and a refresh isn't needed.
        if self.invalidator.can_schedule_frame() {
            self.invalidator.set_dirty(
                true,
                #[cfg(feature = "profiler")]
                || self.window_profiler.now(),
            );
        }
    }

    /// Acquire a globally unique identifier for the given ElementId.
    /// Only valid for the duration of the provided closure.
    pub fn with_global_id<R>(
        &mut self,
        element_id: ElementId,
        f: impl FnOnce(&GlobalElementId, &mut Self) -> R,
    ) -> R {
        self.with_id(element_id, |this| {
            let global_id = this.current_global_id();

            f(&global_id, this)
        })
    }

    /// The ID of the element whose path is on the ID stack. An element that kept state in an
    /// earlier frame gets the ID stored with the state, so its path isn't copied again.
    pub(crate) fn current_global_id(&self) -> GlobalElementId {
        let path: &dyn crate::element::ElementPath = &self.element_id_stack;
        match self.rendered_frame.element_state_ids.get_key_value(path) {
            Some((global_id, _)) => global_id.clone(),
            None => self.element_id_stack.global_id(),
        }
    }

    /// Calls the provided closure with the element ID pushed on the stack.
    #[inline]
    pub fn with_id<R>(
        &mut self,
        element_id: impl Into<ElementId>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.element_id_stack.push(element_id.into());
        let result = f(self);
        self.element_id_stack.pop();
        result
    }

    /// Executes the provided function with the specified rem size.
    ///
    /// This method must only be called as part of element drawing.
    // This function is called in a highly recursive manner in editor
    // prepainting, make sure its inlined to reduce the stack burden
    #[inline]
    pub fn with_rem_size<F, R>(&mut self, rem_size: Option<impl Into<Pixels>>, f: F) -> R
    where
        F: FnOnce(&mut Self) -> R,
    {
        self.invalidator.debug_assert_paint_or_prepaint();

        if let Some(rem_size) = rem_size {
            self.rem_size_override_stack.push(rem_size.into());
            let result = f(self);
            self.rem_size_override_stack.pop();
            result
        } else {
            f(self)
        }
    }

    /// The line height associated with the current text style.
    pub fn line_height(&self) -> Pixels {
        self.text_style().line_height_in_pixels(self.rem_size())
    }

    /// Rounds a logical value to the nearest device pixel.
    #[inline]
    pub fn pixel_snap(&self, value: Pixels) -> Pixels {
        px(round_to_device_pixel(value.0, self.scale_factor()) / self.scale_factor())
    }

    /// f64 variant of [`Self::pixel_snap`].
    #[inline]
    pub fn pixel_snap_f64(&self, value: f64) -> f64 {
        let scale_factor = f64::from(self.scale_factor());
        round_half_toward_zero_f64(value * scale_factor) / scale_factor
    }

    /// Snaps a bounds' origin and size to the nearest device pixel.
    #[inline]
    pub fn pixel_snap_bounds(&self, bounds: Bounds<Pixels>) -> Bounds<Pixels> {
        bounds.map(|c| self.pixel_snap(c))
    }

    /// Snaps a point's coordinates to the nearest device pixel.
    #[inline]
    pub fn pixel_snap_point(&self, position: Point<Pixels>) -> Point<Pixels> {
        position.map(|c| self.pixel_snap(c))
    }

    /// Returns the device-space bounds used to paint an underline.
    ///
    /// The origin, the width and a straight underline's height snap to device pixels. A wavy
    /// underline is three times its unrounded thickness tall, so its wave scales with the
    /// requested thickness rather than with the rounded stroke.
    pub fn underline_bounds(
        &self,
        origin: Point<Pixels>,
        width: Pixels,
        style: &UnderlineStyle,
    ) -> Bounds<ScaledPixels> {
        let scale_factor = self.scale_factor();
        let height = if style.wavy {
            self.wave_thickness(style.thickness) * 3.
        } else {
            self.snap_stroke(style.thickness)
        };
        Bounds {
            origin: origin.map(|c| ScaledPixels(round_to_device_pixel(c.0, scale_factor))),
            size: size(self.snap_stroke(width), height),
        }
    }

    /// Paints an underline excluding absolute device-space horizontal spans.
    pub fn paint_underline_with_exclusions(
        &mut self,
        origin: Point<Pixels>,
        width: Pixels,
        style: &UnderlineStyle,
        exclusions: &[Range<ScaledPixels>],
    ) {
        self.invalidator.debug_assert_paint();
        let underline = self.underline(origin, width, style);
        if exclusions.is_empty() {
            self.rendered_frame.insert_primitive(underline);
            return;
        }

        let bounds = underline.bounds.intersect(&underline.content_mask.bounds);
        if bounds.is_empty() {
            return;
        }

        let mut exclusions = exclusions
            .iter()
            .filter_map(|span| {
                let start = span.start.max(bounds.left());
                let end = span.end.min(bounds.right());
                (start < end).then_some(start..end)
            })
            .collect::<SmallVec<[_; 4]>>();
        if exclusions.is_empty() {
            self.rendered_frame.insert_primitive(underline);
            return;
        }
        exclusions.sort_unstable_by_key(|span| span.start);

        let mut paint_span = |start, end| {
            self.rendered_frame.insert_primitive(Underline {
                content_mask: ContentMask {
                    bounds: Bounds::from_corners(
                        point(start, bounds.top()),
                        point(end, bounds.bottom()),
                    ),
                },
                ..underline
            });
        };
        let mut start = bounds.left();
        for exclusion in exclusions {
            if start < exclusion.start {
                paint_span(start, exclusion.start);
            }
            start = start.max(exclusion.end);
        }
        if start < bounds.right() {
            paint_span(start, bounds.right());
        }
    }

    fn underline(&self, origin: Point<Pixels>, width: Pixels, style: &UnderlineStyle) -> Underline {
        Underline {
            order: 0,
            wave_thickness: self.wave_thickness(style.thickness),
            bounds: self.underline_bounds(origin, width, style),
            content_mask: self.snapped_content_mask(),
            color: style
                .color
                .unwrap_or_default()
                .opacity(self.element_opacity()),
            thickness: self.snap_stroke(style.thickness),
            wavy: style.wavy.into(),
        }
    }

    #[inline]
    fn snap_bounds(&self, bounds: Bounds<Pixels>) -> Bounds<ScaledPixels> {
        let scale_factor = self.scale_factor();
        let left = round_to_device_pixel(bounds.left().0, scale_factor);
        let top = round_to_device_pixel(bounds.top().0, scale_factor);
        let right = round_to_device_pixel(bounds.right().0, scale_factor).max(left);
        let bottom = round_to_device_pixel(bounds.bottom().0, scale_factor).max(top);
        Bounds::from_corners(
            point(ScaledPixels(left), ScaledPixels(top)),
            point(ScaledPixels(right), ScaledPixels(bottom)),
        )
    }

    /// Rounds half-to-zero and clamps positive input up to at least 1 dp so thin strokes do not
    /// disappear. Zero, negative, and `NaN` inputs return 0 dp.
    #[inline]
    fn snap_stroke(&self, value: Pixels) -> ScaledPixels {
        ScaledPixels(round_stroke_to_device_pixel(value.0, self.scale_factor()))
    }

    /// Scales a stroke to device pixels without rounding, for the geometry of a wavy underline.
    #[inline]
    fn wave_thickness(&self, value: Pixels) -> ScaledPixels {
        value.max(px(0.)).scale(self.scale_factor())
    }

    /// Scales `corner_radii` to device pixels. Radii that fit within `size` are clamped to fit
    /// within `snapped_size`, since rounding the edges can make the painted quad smaller. Larger
    /// radii are kept, as `paint_quad` allows radii to exceed the bounds.
    #[inline]
    fn snap_corner_radii(
        &self,
        corner_radii: Corners<Pixels>,
        size: Size<Pixels>,
        snapped_size: Size<ScaledPixels>,
    ) -> Corners<ScaledPixels> {
        if corner_radii == Corners::default() {
            return Corners::default();
        }
        let scale_factor = self.scale_factor();
        let max = size.width.min(size.height) / 2.;
        let snapped_max = snapped_size.width.min(snapped_size.height) / 2.;
        corner_radii.map(|radius| {
            let scaled = radius.scale(scale_factor);
            if *radius <= max {
                scaled.min(snapped_max)
            } else {
                scaled
            }
        })
    }

    #[inline]
    fn snap_border_widths(&self, edges: Edges<Pixels>) -> Edges<ScaledPixels> {
        if edges == Edges::default() {
            return Edges::default();
        }
        edges.map(|e| self.snap_stroke(*e))
    }

    pub(crate) fn overflow_clip(
        &self,
        bounds: Bounds<Pixels>,
        style: &Style,
    ) -> Option<ClipBounds> {
        style.overflow_clip(bounds, || {
            let bounds = self.snap_bounds(bounds);
            let widths = self.snap_border_widths(style.border_widths.to_pixels(self.rem_size()));
            let scale = self.scale_factor();
            let unscale = |point: Point<ScaledPixels>| point.map(|edge| px(edge.0 / scale));
            ClipBounds::new(
                unscale(bounds.origin + point(widths.left, widths.top)),
                unscale(bounds.bottom_right() - point(widths.right, widths.bottom)),
            )
        })
    }

    /// Floors the near edge and ceils the far edge, producing a strict superset of the raw region.
    #[inline]
    fn cover_bounds(&self, bounds: Bounds<Pixels>) -> Bounds<ScaledPixels> {
        Self::cover_clip(bounds.into(), self.scale_factor())
    }

    #[inline]
    fn cover_clip(clip: ClipBounds, scale_factor: f32) -> Bounds<ScaledPixels> {
        let left = floor_to_device_pixel(clip.min.x.0, scale_factor);
        let top = floor_to_device_pixel(clip.min.y.0, scale_factor);
        // Rounding outward would turn an empty region into a 1px strip at
        // fractional positions, so return a zero size instead. Negative
        // sizes become zero too, because the blurred shadow shader draws a
        // negative-size hole the same as a positive one.
        if clip.is_empty() {
            return Bounds::new(
                point(ScaledPixels(left), ScaledPixels(top)),
                Size::default(),
            );
        }
        let right = ceil_to_device_pixel(clip.max.x.0, scale_factor).max(left);
        let bottom = ceil_to_device_pixel(clip.max.y.0, scale_factor).max(top);
        Bounds::from_corners(
            point(ScaledPixels(left), ScaledPixels(top)),
            point(ScaledPixels(right), ScaledPixels(bottom)),
        )
    }

    #[inline]
    fn snapped_content_mask(&self) -> ContentMask<ScaledPixels> {
        ContentMask {
            bounds: Self::cover_clip(self.content_clip(), self.scale_factor()),
        }
    }

    /// Call to prevent the default action of an event. Currently only used to prevent
    /// parent elements from becoming focused on mouse down.
    pub fn prevent_default(&mut self) {
        self.default_prevented = true;
    }

    /// Obtain whether default has been prevented for the event currently being dispatched.
    pub fn default_prevented(&self) -> bool {
        self.default_prevented
    }

    #[inline]
    pub(crate) fn content_mask_snapped(&self) -> ContentMask<ScaledPixels> {
        self.snapped_content_mask()
    }

    /// Determine whether the given action is available along the dispatch path to the currently
    /// focused element, or is handled by a global action listener.
    pub fn is_action_available(&self, action: &dyn Action, cx: &App) -> bool {
        let node_id =
            self.focus_node_id_in_rendered_frame(self.focused(cx).map(|handle| handle.id));
        self.is_action_available_on_node(action, node_id, cx)
    }

    /// Determine whether the given action is available along the dispatch path to the given
    /// focus_handle, or is handled by a global action listener. Returns false if the focus_handle
    /// was not rendered in the last frame, since actions can't be dispatched to it.
    pub fn is_action_available_in(
        &self,
        action: &dyn Action,
        focus_handle: &FocusHandle,
        cx: &App,
    ) -> bool {
        self.rendered_frame
            .dispatch_tree
            .focusable_node_id(focus_handle.id)
            .is_some_and(|node_id| self.is_action_available_on_node(action, Some(node_id), cx))
    }

    fn is_action_available_on_node(
        &self,
        action: &dyn Action,
        node_id: Option<DispatchNodeId>,
        cx: &App,
    ) -> bool {
        self.rendered_frame
            .dispatch_tree
            .is_action_available(action, node_id)
            || cx.has_global_action_listener(action)
    }

    /// The position of the mouse relative to the window.
    pub fn mouse_position(&self) -> Point<Pixels> {
        self.mouse_position
    }

    /// Captures the pointer for the given hitbox. While captured, all mouse move and mouse up
    /// events will be routed to listeners that check this hitbox's `is_hovered` status,
    /// regardless of actual hit testing. This enables drag operations that continue
    /// even when the pointer moves outside the element's bounds. An element that is drawn again gets
    /// another hitbox, which takes over the capture. It's found by the element IDs around it and its
    /// position among the hitboxes that share them, so give the element an ID if the number of
    /// hitboxes next to it can change meanwhile.
    ///
    /// The capture is automatically released on mouse up. If it started on a button press, a click
    /// of another button doesn't release it while that button is held.
    pub fn capture_pointer(&mut self, hitbox_id: HitboxId) {
        self.captured_element = None;
        self.captured_hitbox = Some(hitbox_id);
        self.capture_button = self.dispatched_mouse_down;
    }

    /// Releases any active pointer capture.
    pub fn release_pointer(&mut self) {
        if self.captured_hitbox.take().is_some() {
            self.refresh();
        }
    }

    /// Returns the hitbox that has captured the pointer, if any. It stays the one that was passed to
    /// [`Self::capture_pointer`] when its element is drawn again.
    pub fn captured_hitbox(&self) -> Option<HitboxId> {
        let current = self.captured_hitbox?;
        let element = self.captured_element;
        let element = element.filter(|element| element.current == current);
        Some(element.map_or(current, |element| element.captured))
    }

    /// The hitbox that holds the capture that `captured` started, if its element was drawn again.
    fn captured_hitbox_after_redraw(&self, captured: HitboxId) -> Option<HitboxId> {
        let element = self.captured_element?;
        let current = self.captured_hitbox?;
        (element.captured == captured && element.current == current && current != captured)
            .then_some(current)
    }

    /// Notes where the hitbox with the capture is, before the next frame replaces it.
    fn locate_captured_element(&mut self) {
        let Some(current) = self.captured_hitbox else {
            return;
        };
        let hitboxes = self.hitboxes_beside(current);
        if let Some(index) = hitboxes.iter().position(|hitbox| *hitbox == current) {
            self.captured_element = Some(CapturedElement {
                captured: self.captured_hitbox().unwrap_or(current),
                current,
                index,
                count: hitboxes.len(),
            });
        }
    }

    /// Hands the capture over to the hitbox that the element has got in this frame.
    fn hand_over_capture(&mut self) {
        let Some(element) = &self.captured_element else {
            return;
        };
        if self.captured_hitbox != Some(element.current) {
            return;
        }
        let hitboxes = self.hitboxes_beside(element.current);
        if hitboxes.len() == element.count {
            let current = hitboxes[element.index];
            self.captured_element = Some(CapturedElement {
                current,
                ..*element
            });
            self.captured_hitbox = Some(current);
        }
    }

    /// The hitboxes of this frame with the same element IDs around them as `hitbox`.
    fn hitboxes_beside(&self, hitbox: HitboxId) -> SmallVec<[HitboxId; 4]> {
        let mut hitboxes = SmallVec::new();
        self.rendered_frame.records.hitboxes_rev(|other| {
            if other.id.has_path_of(hitbox) {
                hitboxes.push(other.id);
            }
            ControlFlow::Continue(())
        });
        hitboxes
    }

    pub(crate) fn button_press_generation(&self, button: MouseButton) -> Option<u64> {
        self.pressed_buttons.get(&button).copied()
    }

    pub(crate) fn is_mouse_button_pressed(&self, button: MouseButton) -> bool {
        self.pressed_buttons.contains_key(&button)
    }

    pub(crate) fn forget_pressed_buttons(&mut self) {
        if !self.pressed_buttons.is_empty() {
            self.pressed_buttons.clear();
            self.secondary_drag_buttons.clear();
            self.captured_hitbox = None;
            self.refresh();
        }
    }

    pub(crate) fn track_preheld_drag_buttons(&mut self, drag_button: MouseButton) {
        self.secondary_drag_buttons.clear();
        self.secondary_drag_buttons.extend(
            self.pressed_buttons
                .keys()
                .copied()
                .filter(|&button| button != drag_button),
        );
    }

    pub(crate) fn releases_drag(&self, button: MouseButton) -> bool {
        !self.secondary_drag_buttons.contains(&button)
    }

    /// Captures the current long press for the given entity.
    ///
    /// The capture is released when the gesture ends or is cancelled, or when
    /// a replacement touch begins. A listener must also call
    /// [`Self::prevent_default`] on the started event to claim the gesture.
    pub fn capture_long_press<T: 'static>(&mut self, entity: &Entity<T>) {
        self.long_press_capture = Some(entity.entity_id());
    }

    /// Returns whether the given entity has captured the current long press.
    pub fn has_long_press_capture<T: 'static>(&self, entity: &Entity<T>) -> bool {
        self.long_press_capture == Some(entity.entity_id())
    }

    pub(crate) fn set_long_press_cleanup(&mut self, cleanup: impl FnOnce(&mut Window) + 'static) {
        self.long_press_cleanup = Some(Box::new(cleanup));
    }

    fn finish_long_press(&mut self) {
        self.long_press_capture = None;
        if let Some(cleanup) = self.long_press_cleanup.take() {
            cleanup(self);
        }
    }

    /// The current state of the keyboard's modifiers
    pub fn modifiers(&self) -> Modifiers {
        self.modifiers
    }

    /// Returns true if the last input event was keyboard-based (key press, tab navigation, etc.)
    /// This is used for focus-visible styling to show focus indicators only for keyboard navigation.
    pub fn last_input_was_keyboard(&self) -> bool {
        self.record_hover_reader();
        self.last_input_modality == InputModality::Keyboard
    }

    /// Returns whether the last input event came from a touch screen.
    pub fn last_input_was_touch(&self) -> bool {
        self.last_input_modality == InputModality::Touch
    }

    /// The current state of the keyboard's capslock
    pub fn capslock(&self) -> Capslock {
        self.capslock
    }

    /// Produces a new frame and assigns it to `rendered_frame`. To actually show
    /// the contents of the new [`Scene`], use [`Self::present`].
    #[profiling::function]
    pub fn draw(&mut self, cx: &mut App) -> ArenaClearNeeded {
        let _stage = crate::enter_frame_stage(crate::FrameStage::Draw);
        // Drain every draw in profiler builds so a previous frame's
        // first-invalidation timestamp can't be attributed to this one.
        #[cfg(feature = "profiler")]
        let frame_dirty = self.invalidator.take_frame_dirty();
        #[cfg(feature = "profiler")]
        self.window_profiler.begin_draw();

        // Set up the per-App arena for element allocation during this draw.
        // This ensures that multiple test Apps have isolated arenas.
        let arena_scope = ElementArenaScope::enter(&cx.element_arena);

        self.sprite_atlas.trim_tile_index();
        if self.platform_window.prepare_frame() {
            self.refresh();
        }
        let can_use_subpixel_rendering = can_use_subpixel_rendering(self.platform_window.as_ref());
        let text_rendering_mode = self.text_rendering_mode.get();
        let font_smoothing = self.text_system.font_smoothing();
        if self.can_use_subpixel_rendering != can_use_subpixel_rendering
            || self.drawn_text_rendering_mode != text_rendering_mode
            || self.drawn_font_smoothing != font_smoothing
        {
            // Cached views hold glyphs that were painted for the previous mode.
            self.refresh_glyphs();
        }
        self.can_use_subpixel_rendering = can_use_subpixel_rendering;
        self.drawn_text_rendering_mode = text_rendering_mode;
        self.drawn_font_smoothing = font_smoothing;
        self.invalidate_entities();
        self.invalidate_hover_readers();
        cx.clear_accessed_entities();
        debug_assert!(self.rendered_entity_stack.is_empty());
        self.invalidator.set_dirty(
            false,
            #[cfg(feature = "profiler")]
            || self.window_profiler.now(),
        );
        self.requested_autoscroll = None;
        self.tab_stop_reveal.begin_frame();

        if let Some(mut input_handler) = self.platform_window.take_input_handler() {
            if input_handler.focus_id() == self.focus {
                // A reused record still needs its input handler.
                self.rendered_frame
                    .records
                    .restore_input_handler(input_handler);
            } else {
                // A keystroke interceptor can move focus and trigger a draw before
                // the deferred focus cleanup runs. Keep the outgoing handler alive
                // until it is safe to update its entity, without replacing the new one.
                self.defer(cx, move |window, cx| {
                    if input_handler.focus_id() != window.focus {
                        input_handler.unmark_text_during_update(window, cx);
                    }
                });
            }
        }

        let previous_focus_path = self.rendered_frame.focus_path();
        let previous_window_active = self.rendered_frame.window_active;
        let focus_at_draw_start = self.focus;
        self.rendered_frame.focus = None;

        #[cfg(any(feature = "inspector", debug_assertions))]
        {
            self.rendered_frame.next_inspector_instance_ids.clear();
            self.rendered_frame.inspector_hitboxes.clear();
        }

        self.locate_captured_element();
        let full_refresh = self.refreshing;
        if full_refresh {
            self.shows_position.set(false);
            self.shows_hover_status.set(false);
        }
        self.drag_drawn = cx.has_active_drag() && (full_refresh || self.drag_drawn);
        let prev_root = self.rendered_frame.records.begin_frame();
        let active_deferred_draws_used = self.rendered_frame.active_deferred_draws.len();
        self.rendered_frame.active_deferred_draws.clear();
        shrink_vec(
            &mut self.rendered_frame.active_deferred_draws,
            &mut self.rendered_frame.active_deferred_draws_retention,
            active_deferred_draws_used,
        );
        self.freed_records.clear();
        self.rendered_frame.dispatch_tree.deactivate();

        self.layout_engine
            .as_mut()
            .unwrap()
            .clear_if_scale_factor_changed(self.scale_factor);
        if self.scale_factor != self.last_atlas_scale_factor && full_refresh {
            let scale_factor = self.scale_factor;
            self.sprite_atlas.remove_where(&mut |key| match key {
                AtlasKey::Glyph(params) => params.scale_factor != scale_factor,
                AtlasKey::Svg(_) => true,
                AtlasKey::Image(_) => false,
            });
            self.sprite_atlas.take_glyphs_invalidated();
            self.glyph_cache.clear();
            self.last_atlas_scale_factor = scale_factor;
        } else if self.sprite_atlas.take_glyphs_invalidated() {
            self.glyph_cache.clear();
        }
        #[cfg(any(feature = "inspector", debug_assertions))]
        let was_inspector_picking = self.is_inspector_picking(cx);
        self.draw_roots(cx);

        self.sweep_freed_records(prev_root);
        if !full_refresh && let Some(dragged) = cx.active_drag_value() {
            self.schedule_drag_over_updates(dragged.as_ref().type_id());
        }
        let records = &self.rendered_frame.records;
        let hover_listeners: Vec<_> = records
            .reused_hover_bindings()
            .flat_map(|bindings| bindings.hover_listeners.iter().cloned())
            .collect();
        for listener in hover_listeners {
            listener(self, cx);
        }
        // A drag hides hover styles, and its end redraws them all.
        if !cx.has_active_drag() {
            self.update_reused_hover_styles(cx);
        }

        let dirty_views_used = self.dirty_views.len();
        self.dirty_views.clear();
        shrink_set(
            &mut self.dirty_views,
            &mut self.dirty_views_retention,
            dirty_views_used,
        );
        self.rendered_frame.window_active = self.active.get();

        self.update_input_handler(cx);

        if full_refresh {
            self.layout_engine.as_mut().unwrap().clear();
        } else {
            self.layout_engine
                .as_mut()
                .unwrap()
                .clear_dropping(&self.freed_records.layout_scopes);
        }
        self.rasterize_requested_svgs(cx);
        self.text_system().finish_frame();

        #[cfg(feature = "profiler")]
        {
            let viewport_size = self.viewport_size;
            let scale_factor = self.scale_factor();
            self.debug_frame_overlay.paint(
                &mut self.rendered_frame.scene,
                viewport_size,
                scale_factor,
            );
        }
        self.rendered_frame.scene.finish();
        self.advance_scene_animations(cx);
        let painted_images_used = self.rendered_frame.painted_images.len();
        self.rendered_frame.painted_images.clear();
        shrink_vec(
            &mut self.rendered_frame.painted_images,
            &mut self.rendered_frame.painted_images_retention,
            painted_images_used,
        );
        self.rendered_frame
            .records
            .collect_painted_images(&mut self.rendered_frame.painted_images);
        let window_control_hitboxes_used = self.rendered_frame.window_control_hitboxes.len();
        self.rendered_frame.window_control_hitboxes.clear();
        shrink_vec(
            &mut self.rendered_frame.window_control_hitboxes,
            &mut self.rendered_frame.window_control_hitboxes_retention,
            window_control_hitboxes_used,
        );
        self.rendered_frame
            .records
            .collect_window_control_hitboxes(&mut self.rendered_frame.window_control_hitboxes);
        #[cfg(any(test, all(debug_assertions, feature = "test-support")))]
        self.rendered_frame
            .records
            .collect_debug_bounds(&mut self.rendered_frame.debug_bounds);

        // Prepaint predicts native-view blocking for hover while painting;
        // after scene finish, the kept scene copy decides event delivery.
        if self.rendered_frame.records.has_native_view_hitboxes() {
            let kept: FxHashSet<_> = self
                .rendered_frame
                .scene
                .native_views
                .iter()
                .map(|p| p.hitbox_id)
                .collect();
            if self
                .rendered_frame
                .records
                .reconcile_native_view_hitboxes(&kept)
            {
                self.rendered_frame
                    .hit_test_into(self.mouse_position, &mut self.mouse_hit_test);
            }
        }

        self.invalidator.set_phase(DrawPhase::Focus);
        self.scene_animation_interval
            .set(self.rendered_frame.scene.animation_frame_interval());
        self.schedule_idle_image_eviction(cx);
        self.image_atlas_cache.finish_frame(
            self.sprite_atlas.as_ref(),
            &self.rendered_frame.painted_images,
        );
        self.evict_unused_sprites();
        debug_assert!(self.rendered_entity_stack.is_empty());
        // Focus listeners may notify views that this frame drew for the first time.
        cx.record_frame_entity_accesses(self.handle, self.invalidator.clone());
        // Elements may move focus after the focused one was already prepainted.
        let focus_missed_by_frame =
            self.focus != focus_at_draw_start && self.focus != self.rendered_frame.focus;
        // Focus listeners may refresh the window again.
        self.refreshing = false;
        let focus_before_listeners =
            self.dispatch_focus_events(previous_focus_path, previous_window_active, cx);

        self.reset_cursor_style(cx);
        self.invalidator.set_phase(DrawPhase::None);
        // Elements and focus listeners may move focus (e.g. a dock forwarding focus to
        // its active panel). `Window::focus` doesn't refresh while a draw is in progress, so
        // schedule another frame here to render the new focus state and dispatch the
        // resulting focus events.
        if focus_missed_by_frame || self.focus != focus_before_listeners {
            self.refresh();
        }
        self.needs_present.set(true);

        #[cfg(feature = "profiler")]
        {
            self.window_profiler
                .set_refresh_interval(self.refresh_interval(cx));
            let draw_duration = self
                .window_profiler
                .end_draw(frame_dirty.dirty_at, frame_dirty.invalidations);
            self.debug_frame_overlay.record_frame(draw_duration);
        }

        #[cfg(any(feature = "inspector", debug_assertions))]
        if was_inspector_picking {
            self.clear_missing_inspector_hover(cx);
        }

        // Exit the scope to obtain the arena-clear token this draw owes; the
        // scope's teardown itself happens in `ElementArenaScope::drop`.
        arena_scope.exit(&cx.element_arena)
    }

    fn sweep_freed_records(&mut self, prev_root: FrameRecordId) {
        self.rendered_frame
            .records
            .finish_frame(prev_root, &mut self.freed_records);
        self.rendered_frame
            .dispatch_tree
            .clear_paint_state(self.freed_records.cleared_paint_dispatch_nodes.drain(..));
        self.rendered_frame
            .dispatch_tree
            .free_nodes(self.freed_records.dispatch_nodes.drain(..));
        let root_dispatch = self
            .rendered_frame
            .records
            .first_dispatch_node(self.rendered_frame.records.root());
        self.rendered_frame.dispatch_tree.publish(root_dispatch);
        // Уведомления остаются до следующего кадра, но пути к предкам могли измениться.
        self.processed_view_notifications = 0;
        for dd_id in self.freed_records.deferred_draws.drain(..) {
            self.rendered_frame.deferred_draws.remove(dd_id);
        }
        for id in self.freed_records.element_states.drain(..) {
            if let Some(slot) = self.rendered_frame.element_states.get(id)
                && self.rendered_frame.records.get(slot.owner).is_none()
            {
                let slot = self.rendered_frame.element_states.remove(id).unwrap();
                let ids = &mut self.rendered_frame.element_state_ids;
                if let Some(entries) = ids.get_mut(&slot.global_id) {
                    entries.retain(|&mut (_, entry_id)| entry_id != id);
                    if entries.is_empty() {
                        ids.remove(&slot.global_id);
                    }
                }
            }
        }
        let used = self.rendered_frame.element_state_ids.len();
        shrink_map(
            &mut self.rendered_frame.element_state_ids,
            &mut self.rendered_frame.element_state_ids_retention,
            used,
        );
        self.rendered_frame.deferred_draws.compact_after_frame();
        self.rendered_frame.element_states.compact_after_frame();
    }

    fn invalidate_entities(&mut self) {
        self.apply_view_notifications();
        let invalidator = &mut *self.invalidator.inner.borrow_mut();
        let used = invalidator.notified_views.len();
        invalidator.notified_views.clear();
        invalidator.notified_view_ids.clear();
        shrink_vec(
            &mut invalidator.notified_views,
            &mut invalidator.notified_views_retention,
            used,
        );
        shrink_set(
            &mut invalidator.notified_view_ids,
            &mut invalidator.notified_view_ids_retention,
            used,
        );
        self.processed_view_notifications = 0;
    }

    fn apply_view_notifications(&mut self) {
        let invalidator = self.invalidator.inner.borrow();
        let views = &invalidator.notified_views;
        // До публикации дерева все проверки кэша видят одни и те же пути.
        for &entity in &views[self.processed_view_notifications..] {
            self.dirty_views
                .extend(self.rendered_frame.dispatch_tree.view_path_reversed(entity));
        }
        self.processed_view_notifications = views.len();
    }

    /// Whether `view_id` or a view inside it was notified since it was last drawn, including
    /// by views that rendered earlier in this frame.
    fn is_view_dirty(&mut self, view_id: EntityId) -> bool {
        if self.dirty_views.contains(&view_id) {
            return true;
        }
        // Keep the notifications for the next frame, as these views may already be drawn.
        self.apply_view_notifications();
        self.dirty_views.contains(&view_id)
    }

    /// Presents the current scene. Unless `required`, the platform may leave the screen as
    /// it is when it already shows the same picture.
    #[profiling::function]
    fn present(&mut self, required: bool) -> crate::DrawOutcome {
        #[cfg(feature = "profiler")]
        let _foreground_turn = profiler::journal::foreground_turn();
        let _stage = crate::enter_frame_stage(crate::FrameStage::Encode);
        #[cfg(feature = "profiler")]
        let present_start = self.window_profiler.now();
        let scene = &self.rendered_frame.scene;
        let outcome = if required {
            self.platform_window.draw(scene)
        } else {
            self.platform_window.draw_if_changed(scene)
        };
        match outcome {
            crate::DrawOutcome::Presented => {
                #[cfg(feature = "profiler")]
                self.window_profiler.record_present(
                    present_start,
                    self.window_profiler.now(),
                    self.active.get(),
                    !self.next_frame_callbacks.borrow().is_empty()
                        || self.scene_animation_interval.get().is_some(),
                    self.scene_animation_interval.get().is_some(),
                );
                self.needs_present.set(false);
                profiling::finish_frame!();
            }
            crate::DrawOutcome::Deferred => {
                #[cfg(feature = "profiler")]
                profiler::journal::record_presentation_deferred(
                    self.handle.id,
                    self.window_profiler.now(),
                );
                self.needs_present.set(true);
            }
            crate::DrawOutcome::Unchanged => {
                #[cfg(feature = "profiler")]
                {
                    self.window_profiler.discard_unchanged_frame();
                    profiler::journal::record_frame_skipped(
                        self.handle.id,
                        self.window_profiler.now(),
                        profiler::journal::FrameSkipReason::Unchanged,
                    );
                }
                self.needs_present.set(false);
            }
        }
        outcome
    }

    /// Presents the most recently drawn frame if it hasn't been presented yet.
    #[cfg(all(test, feature = "profiler"))]
    pub fn present_if_needed(&mut self) {
        if self.needs_present.get() {
            self.present(true);
        }
    }

    /// Returns a snapshot of the current input-latency histograms.
    #[cfg(feature = "profiler")]
    pub fn input_latency_snapshot(&self) -> profiler::InputLatencySnapshot {
        self.window_profiler.input_latency_snapshot()
    }

    /// Returns a snapshot of the current frame-duration histograms.
    #[cfg(feature = "profiler")]
    pub fn frame_duration_snapshot(&self) -> profiler::FrameDurationSnapshot {
        self.window_profiler.frame_duration_snapshot()
    }

    /// Returns the current mode of the debug frame overlay.
    #[cfg(feature = "profiler")]
    pub fn debug_frame_overlay_mode(&self) -> DebugFrameOverlayMode {
        self.debug_frame_overlay.mode()
    }

    /// Sets the mode of the debug frame overlay and schedules a redraw.
    #[cfg(feature = "profiler")]
    pub fn set_debug_frame_overlay_mode(&mut self, mode: DebugFrameOverlayMode) {
        self.debug_frame_overlay.set_mode(mode);
        self.refresh();
    }

    /// Advances the debug frame overlay through its hidden, frame-time-only,
    /// and detailed modes.
    #[cfg(feature = "profiler")]
    pub fn cycle_debug_frame_overlay_mode(&mut self) {
        self.set_debug_frame_overlay_mode(self.debug_frame_overlay.mode().next());
    }

    /// Clears the debug frame overlay's frame-time statistics, except for the
    /// total frame count, and schedules a redraw.
    #[cfg(feature = "profiler")]
    pub fn reset_debug_frame_overlay_stats(&mut self) {
        self.debug_frame_overlay.reset_stats();
        self.refresh();
    }

    fn draw_roots(&mut self, cx: &mut App) {
        self.invalidator.set_phase(DrawPhase::Prepaint);
        self.tooltip_bounds.take();

        self.a11y.sync_active_flag();
        if self.a11y.is_active() {
            let scale = self.scale_factor();
            self.a11y.begin_frame(accesskit::Rect {
                x0: 0.0,
                y0: 0.0,
                x1: (self.viewport_size.width.0 * scale) as f64,
                y1: (self.viewport_size.height.0 * scale) as f64,
            });
        } else {
            self.a11y.clear_frame();
        }

        let _inspector_width: Pixels = rems(30.0).to_pixels(self.rem_size());
        let root_size = {
            #[cfg(any(feature = "inspector", debug_assertions))]
            {
                if self.inspector.is_some() {
                    let mut size = self.viewport_size;
                    size.width = (size.width - _inspector_width).max(px(0.0));
                    size
                } else {
                    self.viewport_size
                }
            }
            #[cfg(not(any(feature = "inspector", debug_assertions)))]
            {
                self.viewport_size
            }
        };

        // Layout all root elements. Like the root element on the web, which
        // stretches to fill the viewport unless explicitly sized, window roots
        // fill the window when their size is `auto`.
        let scale_factor = self.scale_factor();
        // The surface is a whole number of device pixels, with a half rounded
        // up, so the roots must not round it down.
        let root_size = root_size.map(|d| px((d.0 * scale_factor).round() / scale_factor));
        #[cfg(feature = "profiler")]
        let request_layout_start = self.window_profiler.now();
        let mut root_element = self.root.as_ref().unwrap().clone().into_any_element();
        let root_layout_id = root_element.request_layout(self, cx);
        #[cfg(feature = "profiler")]
        let prepaint_start = self.window_profiler.now();
        self.layout_engine
            .as_mut()
            .unwrap()
            .stretch_auto_size_to_fill(root_layout_id, root_size, scale_factor);
        root_element.prepaint_as_root(Point::default(), root_size.into(), self, cx);

        #[cfg(any(feature = "inspector", debug_assertions))]
        let inspector_element = self.prepaint_inspector(_inspector_width, cx);

        self.prepaint_deferred_draws(0, cx);

        let overlay_deferred_start = self.rendered_frame.active_deferred_draws.len();
        let mut prompt_element = None;
        let mut active_drag_element = None;
        let mut tooltip_element = None;
        if let Some(prompt) = self.prompt.take() {
            let mut element = prompt.view.as_ref().clone().into_any_element();
            let prompt_layout_id = element.request_layout(self, cx);
            self.layout_engine
                .as_mut()
                .unwrap()
                .stretch_auto_size_to_fill(prompt_layout_id, root_size, scale_factor);
            element.prepaint_as_root(Point::default(), root_size.into(), self, cx);
            prompt_element = Some(element);
            self.prompt = Some(prompt);
        }
        self.prepaint_deferred_draws(overlay_deferred_start, cx);

        // The preview follows the pointer, so it goes above the prompt.
        let drag_deferred_start = self.rendered_frame.active_deferred_draws.len();
        if let Some(element) = cx.prepaint_drag_preview(self) {
            active_drag_element = Some(element);
        }
        self.prepaint_deferred_draws(drag_deferred_start, cx);

        // After the prompt, whose elements can ask for a tooltip too.
        let tooltip_deferred_start = self.rendered_frame.active_deferred_draws.len();
        if active_drag_element.is_none() {
            tooltip_element = self.prepaint_tooltip(cx);
        }
        self.prepaint_deferred_draws(tooltip_deferred_start, cx);

        self.rendered_frame.records.prepare_native_view_hitboxes();
        self.rendered_frame
            .hit_test_into(self.mouse_position, &mut self.mouse_hit_test);

        self.hand_over_capture();
        // Now actually paint the elements.
        #[cfg(feature = "profiler")]
        let paint_start = self.window_profiler.now();
        self.invalidator.set_phase(DrawPhase::Paint);
        // Корневые примитивы не попадают в записи представлений. Оставим
        // доступные через Path тайлы в живых на время отрисовки нового кадра.
        let previous_path_tiles = self.rendered_frame.scene.reusable_path_tiles();
        self.rendered_frame.scene.clear();
        self.rendered_frame.scene.set_viewport(Bounds {
            origin: point(ScaledPixels(0.), ScaledPixels(0.)),
            size: self.viewport_size.scale(self.scale_factor()),
        });
        root_element.paint(self, cx);

        #[cfg(any(feature = "inspector", debug_assertions))]
        self.paint_inspector(inspector_element, cx);

        self.paint_deferred_draws(0..overlay_deferred_start, cx);

        if let Some(mut prompt_element) = prompt_element {
            self.rendered_frame
                .records
                .push_tab_stop(tab_stop::TabStopOperation::Cover);
            prompt_element.paint(self, cx);
        }
        self.paint_deferred_draws(overlay_deferred_start..drag_deferred_start, cx);
        if let Some(mut drag_element) = active_drag_element {
            drag_element.paint(self, cx);
        }
        self.paint_deferred_draws(drag_deferred_start..tooltip_deferred_start, cx);
        if let Some(mut tooltip_element) = tooltip_element {
            tooltip_element.paint(self, cx);
        }
        self.paint_deferred_draws(
            tooltip_deferred_start..self.rendered_frame.active_deferred_draws.len(),
            cx,
        );

        #[cfg(any(feature = "inspector", debug_assertions))]
        self.paint_inspector_hitbox(cx);

        drop(previous_path_tiles);
        crate::path::finish_frame();

        self.rendered_frame
            .records
            .replay_tab_stops(&mut self.rendered_frame.tab_stops);

        #[cfg(feature = "profiler")]
        self.window_profiler
            .record_draw_phases(profiler::DrawPhases {
                request_layout: prepaint_start.duration_since(request_layout_start),
                prepaint: paint_start.duration_since(prepaint_start),
                paint: self.window_profiler.now().duration_since(paint_start),
            });

        // a11y may have been activated/deactivated halfway through the frame
        let a11y_active_start_of_frame = self.a11y.is_active();
        self.a11y.sync_active_flag();
        let a11y_active_end_of_frame = self.a11y.is_active();

        let should_send_a11y_update = a11y_active_start_of_frame && a11y_active_end_of_frame;

        if a11y_active_start_of_frame {
            // Harvest frame metadata for the debug dump only when it is retained.
            let frame_info = if self.a11y.debug_capture_enabled() {
                crate::window::a11y::debug::FrameDebugInfo {
                    viewport_size: self.viewport_size,
                    scale_factor: self.scale_factor,
                    tab_stop_count: self.rendered_frame.tab_stops.tab_stop_count(),
                }
            } else {
                Default::default()
            };
            // clear the builder state regardless
            let tree_update = self.a11y.end_frame(frame_info);

            if should_send_a11y_update {
                log::debug!(
                    "Sending a11y tree update: {} nodes",
                    tree_update.nodes.len()
                );
                self.platform_window.a11y_tree_update(tree_update);
            }
        }
    }

    fn prepaint_tooltip(&mut self, cx: &mut App) -> Option<AnyElement> {
        let requests = self.rendered_frame.records.tooltip_requests_rev();
        for tooltip_request in requests {
            let mut element = tooltip_request.tooltip.view.clone().into_any_element();
            let mouse_position = tooltip_request.tooltip.mouse_position;
            let tooltip_size = element.layout_as_root(AvailableSpace::min_size(), self, cx);

            let mut tooltip_bounds =
                Bounds::new(mouse_position + point(px(1.), px(1.)), tooltip_size);
            let window_bounds = Bounds {
                origin: Point::default(),
                size: self.viewport_size(),
            }
            .inset(self.client_inset.unwrap_or(px(0.)));

            if tooltip_bounds.right() > window_bounds.right() {
                let new_x = mouse_position.x - tooltip_bounds.size.width - px(1.);
                if new_x >= window_bounds.left() {
                    tooltip_bounds.origin.x = new_x;
                }
            }

            if tooltip_bounds.bottom() > window_bounds.bottom() {
                let new_y = mouse_position.y - tooltip_bounds.size.height - px(1.);
                if new_y >= window_bounds.top() {
                    tooltip_bounds.origin.y = new_y;
                }
            }

            // The original pointer position can be outside the resized window even after
            // flipping the tooltip. Prefer the top left if the tooltip exceeds the viewport.
            let last_origin = window_bounds.bottom_right() - Point::from(tooltip_size);
            tooltip_bounds.origin = tooltip_bounds
                .origin
                .min(&last_origin)
                .max(&window_bounds.origin);

            // It's possible for an element to have an active tooltip while not being painted (e.g.
            // via the `visible_on_hover` method). Since mouse listeners are not active in this
            // case, instead update the tooltip's visibility here.
            let layout_origin = tooltip_bounds.origin;
            tooltip_bounds.origin = self.pixel_snap_point(layout_origin);
            let is_visible =
                (tooltip_request.tooltip.check_visible_and_update)(tooltip_bounds, self, cx);
            if !is_visible {
                continue;
            }

            self.with_absolute_element_offset(layout_origin, |window| element.prepaint(window, cx));

            self.tooltip_bounds = Some(TooltipBounds {
                id: tooltip_request.id,
                bounds: tooltip_bounds,
                contains_mouse: tooltip_bounds.contains(&self.mouse_position()),
            });
            return Some(element);
        }
        None
    }

    fn prepaint_deferred_draws(&mut self, start_ix: usize, cx: &mut App) {
        assert_eq!(self.element_id_stack.len(), 0);

        // Process deferred draws in multiple rounds to support nesting.
        // Each round processes all newly discovered active deferred draws, which
        // may register nested deferred draws (either fresh or via reused records).
        // Each deferred draw owns a standalone FrameRecord, which is attached to
        // the root in global priority order once all rounds complete.
        let mut round_start = start_ix;
        let mut depth = 0;
        loop {
            let round_end = self.rendered_frame.active_deferred_draws.len();
            if round_start == round_end {
                break;
            }
            // Limit maximum nesting depth to prevent infinite loops.
            assert!(depth < 10, "Exceeded maximum (10) deferred depth");
            depth += 1;

            let deferred_draws = &self.rendered_frame.deferred_draws;
            self.rendered_frame.active_deferred_draws[round_start..round_end]
                .sort_by_key(|&id| deferred_draws[id].priority);

            for index in round_start..round_end {
                let draw_id = self.rendered_frame.active_deferred_draws[index];
                let element = self.rendered_frame.deferred_draws[draw_id].element.take();
                if let Some(mut element) = element {
                    let (
                        parent_node,
                        current_view,
                        rem_size,
                        absolute_offset,
                        content_mask,
                        opacity,
                        drag_opacity,
                    ) = {
                        let deferred_draw = &self.rendered_frame.deferred_draws[draw_id];
                        self.element_id_stack
                            .restore_from_slice(&deferred_draw.element_ids);
                        self.text_style_stack
                            .clone_from(&deferred_draw.text_style_stack);
                        self.a11y.nodes.focus_inherited = deferred_draw.a11y_focus_inherited;
                        self.image_cache_stack
                            .clone_from(&deferred_draw.image_cache_stack);
                        self.prepaint_group_hover = deferred_draw
                            .groups
                            .iter()
                            .map(EnclosingGroup::outside_records)
                            .collect();
                        (
                            deferred_draw.parent_node,
                            deferred_draw.current_view,
                            deferred_draw.rem_size,
                            deferred_draw.absolute_offset,
                            deferred_draw.content_mask,
                            deferred_draw.opacity,
                            deferred_draw.drag_opacity.clone(),
                        )
                    };
                    self.rendered_frame
                        .dispatch_tree
                        .set_active_node(parent_node);
                    let layout_start = self.text_system.layout_index();
                    let record_id = self.rendered_frame.records.begin_standalone_prepaint();
                    let ((), accessed_entities) = cx.detect_accessed_entities(|cx| {
                        self.with_rendered_view(current_view, |window| {
                            window.with_rem_size(Some(rem_size), |window| {
                                window.with_absolute_element_offset(absolute_offset, |window| {
                                    window.with_content_mask(content_mask, |window| {
                                        window.with_element_opacity(Some(opacity), |window| {
                                            window.with_deferred_drag_opacity(
                                                drag_opacity,
                                                |window| {
                                                    element.prepaint(window, cx);
                                                },
                                            );
                                        });
                                    });
                                });
                            });
                        });
                    });
                    self.rendered_frame.records.end_record();
                    self.rendered_frame.records.push_line_layouts(
                        record_id,
                        layout_start..self.text_system.layout_index(),
                    );
                    let deferred_draw = &mut self.rendered_frame.deferred_draws[draw_id];
                    deferred_draw.record = Some(record_id);
                    deferred_draw.accessed_entities = accessed_entities;
                    deferred_draw.element = Some(element);
                    self.a11y.nodes.focus_inherited = false;
                    self.element_id_stack.clear();
                    self.text_style_stack.clear();
                    self.image_cache_stack.clear();
                    self.prepaint_group_hover.clear();
                } else {
                    let deferred_draw = &self.rendered_frame.deferred_draws[draw_id];
                    let record_id = deferred_draw
                        .record
                        .expect("reused deferred draw must have a record");
                    let parent_node = deferred_draw.parent_node;
                    cx.replay_accessed_entities(&deferred_draw.accessed_entities);
                    self.prepaint_group_hover = deferred_draw
                        .groups
                        .iter()
                        .map(EnclosingGroup::outside_records)
                        .collect();
                    self.rendered_frame.records.mark_used(record_id);
                    self.attach_reused_prepaint_subtree(record_id, Some(parent_node));
                    self.prepaint_group_hover.clear();
                }
            }

            round_start = round_end;
        }

        // Keep the prompt and other roots drawn next out of the last deferred draw's parent.
        self.rendered_frame.dispatch_tree.clear_active_node();

        // Attach this batch's active deferred draw records to the root in priority
        // order so hit-testing, tooltips, and native views respect priority directly.
        let deferred_draws = &self.rendered_frame.deferred_draws;
        self.rendered_frame.active_deferred_draws[start_ix..]
            .sort_by_key(|&id| deferred_draws[id].priority);
        for index in start_ix..self.rendered_frame.active_deferred_draws.len() {
            let draw_id = self.rendered_frame.active_deferred_draws[index];
            let record_id = self.rendered_frame.deferred_draws[draw_id]
                .record
                .expect("prepainted deferred draw must have a record");
            self.rendered_frame.records.attach_prepaint_child(record_id);
        }
    }

    fn paint_deferred_draws(&mut self, range: Range<usize>, cx: &mut App) {
        assert_eq!(self.element_id_stack.len(), 0);

        for index in range {
            let draw_id = self.rendered_frame.active_deferred_draws[index];
            let element = self.rendered_frame.deferred_draws[draw_id].element.take();
            let record_id = self.rendered_frame.deferred_draws[draw_id]
                .record
                .expect("prepainted deferred draw must have a record");
            let groups = self.rendered_frame.deferred_draws[draw_id].groups.clone();
            for group in &groups {
                GroupHitboxes::push_enclosing(group, cx);
            }

            if let Some(mut element) = element {
                let (parent_node, current_view, content_mask, rem_size, opacity) = {
                    let deferred_draw = &mut self.rendered_frame.deferred_draws[draw_id];
                    // Taken, not cloned, so the frame doesn't keep the caches alive.
                    self.image_cache_stack = mem::take(&mut deferred_draw.image_cache_stack);
                    self.element_id_stack
                        .restore_from_slice(&deferred_draw.element_ids);
                    self.text_style_stack
                        .clone_from(&deferred_draw.text_style_stack);
                    (
                        deferred_draw.parent_node,
                        deferred_draw.current_view,
                        deferred_draw.content_mask,
                        deferred_draw.rem_size,
                        // Ключ кэша view не учитывает частично вычисленное произведение.
                        deferred_draw
                            .drag_opacity
                            .as_ref()
                            .and_then(DeferredOpacity::resolve)
                            .unwrap_or(deferred_draw.opacity),
                    )
                };
                self.rendered_frame
                    .dispatch_tree
                    .set_active_node(parent_node);
                let accessed_entities = self.rendered_frame.deferred_draws[draw_id]
                    .accessed_entities
                    .clone();
                self.record_paint(record_id, |window| {
                    cx.extend_accessed_entities(&accessed_entities, |cx| {
                        window.with_rendered_view(current_view, |window| {
                            window.with_content_mask(content_mask, |window| {
                                window.with_rem_size(Some(rem_size), |window| {
                                    window.with_element_opacity(Some(opacity), |window| {
                                        element.paint(window, cx);
                                    });
                                });
                            });
                        });
                    });
                });
                self.element_id_stack.clear();
                self.text_style_stack.clear();
                self.image_cache_stack.clear();
            } else {
                let current_view = self.rendered_frame.deferred_draws[draw_id].current_view;
                self.reuse_paint_record(record_id);
                self.with_rendered_view(current_view, |window| {
                    window.rebind_reused_outer_groups(record_id, cx)
                });
            }

            for group in &groups {
                GroupHitboxes::pop(&group.name, cx);
            }
        }
    }

    #[inline]
    pub(super) fn record_prepaint<R>(
        &mut self,
        f: impl FnOnce(&mut Self) -> R,
    ) -> (FrameRecordId, R) {
        let layout_start = self.text_system.layout_index();
        let id = self.rendered_frame.records.begin_prepaint();
        let result = f(self);
        self.rendered_frame.records.end_record();
        self.rendered_frame
            .records
            .push_line_layouts(id, layout_start..self.text_system.layout_index());
        (id, result)
    }

    #[inline]
    pub(super) fn record_paint<R>(
        &mut self,
        id: FrameRecordId,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        let layout_start = self.text_system.layout_index();
        self.rendered_frame.records.begin_paint(id);
        let result = f(self);
        self.rendered_frame.records.end_record();
        self.rendered_frame
            .records
            .push_line_layouts(id, layout_start..self.text_system.layout_index());
        if self.rendered_frame.records.is_at_root() {
            self.rendered_frame
                .records
                .flatten_record(id, &mut self.rendered_frame.scene);
        }
        result
    }

    pub(super) fn reuse_prepaint_record(&mut self, id: FrameRecordId) {
        self.rendered_frame.records.reuse_prepaint(id);
        let parent = self.rendered_frame.dispatch_tree.active_node_id();
        self.attach_reused_prepaint_subtree(id, parent);
    }

    fn attach_reused_prepaint_subtree(
        &mut self,
        id: FrameRecordId,
        parent: Option<DispatchNodeId>,
    ) {
        if let Some(root_dispatch) = self.rendered_frame.records.first_dispatch_node(id) {
            self.rendered_frame
                .dispatch_tree
                .set_parent(root_dispatch, parent);
            if self.rendered_frame.focus.is_none()
                && let Some(focus_id) = self.focus
                && self
                    .rendered_frame
                    .dispatch_tree
                    .focus_is_within(focus_id, root_dispatch)
            {
                self.rendered_frame.focus = Some(focus_id);
            }
        }
        let first_reused_draw = self.rendered_frame.active_deferred_draws.len();
        self.rendered_frame
            .records
            .deferred_draws_in(id, &mut self.rendered_frame.active_deferred_draws);
        // Groups declared outside the reused subtree have new hitboxes in this frame.
        let depth = self.rendered_frame.records.depth() as u32;
        for &draw_id in &self.rendered_frame.active_deferred_draws[first_reused_draw..] {
            let groups = &mut self.rendered_frame.deferred_draws[draw_id].groups;
            groups.retain(|group| group.depth > depth);
            groups.insert_many(0, self.prepaint_group_hover.iter().cloned());
        }
    }

    pub(super) fn outer_groups_match(&self, id: FrameRecordId) -> bool {
        let cur_depth = self.rendered_frame.records.depth() as u32;
        self.rendered_frame.records.outer_groups_match(
            id,
            cur_depth,
            &|hitbox_id| hitbox_id.is_hovered(self),
            &|name| {
                self.prepaint_group_hover
                    .iter()
                    .rev()
                    .find(|group| group.name == *name)
                    .map(|group| (group.depth, group.contains_mouse))
            },
        )
    }

    pub(super) fn rebind_reused_outer_groups(&mut self, id: FrameRecordId, cx: &App) {
        let cur_depth = self.rendered_frame.records.depth() as u32;
        let mut hover_changed = false;
        let mut min_outer_depth: Option<u32> = None;
        self.rendered_frame.records.rebind_outer_groups(
            id,
            cur_depth,
            &mut |name, cell, was_hovered, push_depth| {
                if push_depth < cur_depth {
                    min_outer_depth =
                        Some(min_outer_depth.map_or(push_depth, |min| min.min(push_depth)));
                }
                if let Some(cell) = cell
                    && let Some(hitbox_id) = GroupHitboxes::current_hitbox(name, cx)
                {
                    cell.set(hitbox_id);
                    if hitbox_id.is_hovered(self) != was_hovered {
                        hover_changed = true;
                    }
                }
            },
        );
        if let Some(depth) = min_outer_depth {
            self.rendered_frame
                .records
                .mark_ancestors_have_outer_groups(depth as usize);
        }
        if hover_changed {
            self.request_animation_frame();
        }
    }

    pub(super) fn reuse_paint_record(&mut self, id: FrameRecordId) {
        self.rendered_frame.records.reuse_paint(id);
        if self.rendered_frame.records.is_at_root() {
            self.rendered_frame
                .records
                .flatten_record(id, &mut self.rendered_frame.scene);
        }
        for previous in self.rendered_frame.records.previous_line_layouts(id) {
            let start = self.text_system.layout_index();
            self.text_system.reuse_layouts(previous.clone());
            self.rendered_frame.records.move_line_layouts(
                id,
                &previous,
                &(start..self.text_system.layout_index()),
            );
        }
    }

    /// Calls `listener` after each frame that reuses the current view without painting it.
    pub(crate) fn on_hit_test_while_reused(
        &mut self,
        listener: impl Fn(&mut Window, &mut App) + 'static,
    ) {
        self.record_hover_follower();
        if !self.rendered_frame.records.is_at_root() {
            let listener = Rc::new(listener);
            self.rendered_frame.records.record_hover_listener(listener);
        }
    }

    /// Remembers whether a hover style of the current view was painted, to draw the view again if
    /// a later frame reuses it while the hover has changed.
    pub(crate) fn record_hover_style(&mut self, hitbox: GroupHitbox) {
        if !self.rendered_frame.records.is_at_root() {
            let was_hovered = hitbox.is_hovered(self);
            let owner = self.current_view();
            self.rendered_frame
                .records
                .record_hover_style(HoverStyleBinding {
                    owner,
                    hitbox,
                    was_hovered,
                });
        }
    }

    fn update_reused_hover_styles(&self, cx: &mut App) {
        for style in self
            .rendered_frame
            .records
            .reused_hover_bindings()
            .flat_map(|bindings| &bindings.hover_styles)
        {
            if style.hitbox.is_hovered(self) != style.was_hovered {
                let owner = style.owner;
                self.defer(cx, move |_, cx| cx.notify(owner));
            }
        }
    }

    pub(crate) fn record_drag_over_hover(&mut self, hitbox_id: HitboxId, dragged_type: TypeId) {
        if self.invalidator.is_paint()
            && !self.rendered_frame.records.is_at_root()
            && let Some(owner) = self.rendered_entity_stack.last().copied()
        {
            let was_hovered = hitbox_id.is_hovered(self);
            self.rendered_frame
                .records
                .record_drag_over_hover(DragOverHoverBinding {
                    owner,
                    hitbox_id,
                    dragged_type,
                    was_hovered,
                });
        }
    }

    fn schedule_drag_over_updates(&mut self, dragged_type: TypeId) {
        // После очистки старых записей здесь остаются только hitbox текущей сцены.
        let mut pending = mem::take(&mut self.pending_drag_over_updates);
        let needs_callback = pending.is_empty();
        for binding in self
            .rendered_frame
            .records
            .reused_hover_bindings()
            .flat_map(|bindings| &bindings.hitboxes)
        {
            if binding.dragged_type == dragged_type
                && binding.hitbox_id.is_hovered(self) != binding.was_hovered
            {
                pending.insert(binding.owner);
            }
        }
        self.pending_drag_over_updates = pending;
        if needs_callback && !self.pending_drag_over_updates.is_empty() {
            self.on_next_frame(|window, cx| {
                let pending = mem::take(&mut window.pending_drag_over_updates);
                if cx.has_active_drag() {
                    for owner in pending {
                        window.invalidator.invalidate_view_locally(owner, cx);
                    }
                }
            });
        }
    }

    /// Push a text style onto the stack, and call a function with that style active.
    /// Use [`Window::text_style`] to get the current, combined text style. This method
    /// should only be called as part of element drawing.
    pub fn with_text_style<F, R>(&mut self, style: Option<TextStyleRefinement>, f: F) -> R
    where
        F: FnOnce(&mut Self) -> R,
    {
        self.invalidator.debug_assert_paint_or_prepaint();
        if let Some(style) = style {
            self.text_style_stack.push(style);
            let result = f(self);
            self.text_style_stack.pop_discard();
            result
        } else {
            f(self)
        }
    }

    /// Updates the cursor style at the platform level. This method should only be called
    /// during the paint phase of element drawing.
    pub fn set_cursor_style(&mut self, style: CursorStyle, hitbox: &Hitbox) {
        self.invalidator.debug_assert_paint();
        self.rendered_frame
            .records
            .push_cursor_style(CursorStyleRequest {
                hitbox_id: Some(hitbox.id),
                style,
            });
    }

    /// Shows the cursor of an element's style over the element, unless something is dragged.
    pub(crate) fn set_element_cursor(
        &mut self,
        cursor: Option<CursorStyle>,
        hitbox: Option<&Hitbox>,
        cx: &App,
    ) {
        if let Some((cursor, hitbox)) = cursor.zip(hitbox)
            && !cx.has_active_drag()
        {
            self.set_cursor_style(cursor, hitbox);
        }
    }

    /// Updates the cursor style for the entire window at the platform level. A cursor
    /// style using this method will have precedence over any cursor style set using
    /// `set_cursor_style`. This method should only be called during the paint
    /// phase of element drawing.
    pub fn set_window_cursor_style(&mut self, style: CursorStyle) {
        self.invalidator.debug_assert_paint();
        self.rendered_frame
            .records
            .push_cursor_style(CursorStyleRequest {
                hitbox_id: None,
                style,
            });
    }

    /// Sets a tooltip to be rendered for the upcoming frame. This method should only be called
    /// during the paint phase of element drawing.
    pub fn set_tooltip(&mut self, tooltip: AnyTooltip) -> TooltipId {
        self.invalidator.debug_assert_prepaint();
        self.record_hover_follower();
        let id = TooltipId(post_inc(&mut self.next_tooltip_id.0));
        self.rendered_frame
            .records
            .push_tooltip_request(TooltipRequest { id, tooltip });
        id
    }

    /// Paints the rounded corners of the quads, shadows and images in `f` with `curve`.
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn with_corner_curve<R>(
        &mut self,
        curve: CornerCurve,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        let previous = mem::replace(&mut self.corner_curve, curve);
        let result = f(self);
        self.corner_curve = previous;
        result
    }

    /// Invoke the given function with the given content mask after intersecting it
    /// with the current mask. This method should only be called during element drawing.
    // This function is called in a highly recursive manner in editor
    // prepainting, make sure its inlined to reduce the stack burden
    #[inline]
    pub fn with_content_mask<R>(
        &mut self,
        mask: Option<ContentMask<Pixels>>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.with_content_clip(mask.map(|mask| mask.bounds.into()), f)
    }

    #[inline]
    pub(crate) fn with_content_clip<R>(
        &mut self,
        clip: Option<ClipBounds>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.invalidator.debug_assert_paint_or_prepaint();
        if let Some(clip) = clip {
            let clip = clip.intersect(self.content_clip());
            let previous_end = self.content_clip_end.replace(clip.max);
            self.content_mask_stack.push(clip.content_mask());
            let record_group = self.invalidator.is_paint()
                && self.rendered_frame.records.is_at_root()
                && self.rendered_frame.scene.composite_recording();
            if record_group {
                self.rendered_frame.scene.push_composite_group();
                self.rendered_frame
                    .scene
                    .set_open_layer_clip(self.snapped_content_mask());
            }
            let result = f(self);
            if record_group {
                self.rendered_frame.scene.pop_composite_group();
            }
            self.content_mask_stack.pop();
            self.content_clip_end = previous_end;
            result
        } else {
            f(self)
        }
    }

    pub(crate) fn layout_parent_origin(&mut self, layout_id: LayoutId) -> Option<Point<Pixels>> {
        let parent = self.layout_engine.as_ref()?.parent(layout_id)?;
        Some(self.layout_bounds(parent).origin)
    }

    /// Updates the global element offset relative to the current offset. This is used to implement
    /// scrolling. This method should only be called during the prepaint phase of element drawing.
    pub fn with_element_offset<R>(
        &mut self,
        offset: Point<Pixels>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.invalidator.debug_assert_prepaint();

        if offset.is_zero() {
            return f(self);
        };

        let abs_offset = self.element_offset() + offset;
        self.with_absolute_element_offset(abs_offset, f)
    }

    /// Updates the global element offset based on the given offset. This is used to implement
    /// drag handles and other manual painting of elements. This method should only be called during
    /// the prepaint phase of element drawing.
    pub fn with_absolute_element_offset<R>(
        &mut self,
        offset: Point<Pixels>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.invalidator.debug_assert_prepaint();
        self.element_offset_stack.push(offset);
        let result = f(self);
        self.element_offset_stack.pop();
        result
    }

    /// Multiplies the opacity of what `f` paints by `opacity`, or leaves it alone when that is `None`.
    pub fn with_element_opacity<R>(
        &mut self,
        opacity: Option<f32>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.invalidator.debug_assert_paint_or_prepaint();

        let Some(opacity) = opacity else {
            return f(self);
        };

        let previous_opacity = self.element_opacity;
        self.element_opacity = previous_opacity * opacity;
        let previous_deferred_factor = self.deferred_drag_opacity.as_mut().map(|deferred| {
            let previous = deferred.factor;
            deferred.factor *= opacity;
            previous
        });
        let record_group = self.invalidator.is_paint()
            && self.rendered_frame.records.is_at_root()
            && self.rendered_frame.scene.composite_recording();
        if record_group {
            self.rendered_frame.scene.push_composite_group();
            self.rendered_frame.scene.set_open_layer_opacity(opacity);
        }
        let result = f(self);
        if record_group {
            self.rendered_frame.scene.pop_composite_group();
        }
        self.element_opacity = previous_opacity;
        if let Some(previous) = previous_deferred_factor {
            self.deferred_drag_opacity
                .as_mut()
                .expect("область opacity должна восстановиться после prepaint")
                .factor = previous;
        }
        result
    }

    pub(crate) fn with_drag_opacity_scope<R>(
        &mut self,
        opacity: Option<f32>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> (R, Rc<DeferredOpacityScope>) {
        let inherited = self
            .deferred_drag_opacity
            .clone()
            .unwrap_or(DeferredOpacity {
                scope: None,
                factor: self.element_opacity(),
            });
        let scope = Rc::new(DeferredOpacityScope {
            inherited,
            value: Cell::new(DeferredOpacityValue::Unpainted),
        });
        // Локальный множитель хранится отдельно, чтобы paint мог заменить даже ноль.
        let deferred = DeferredOpacity {
            scope: Some(scope.clone()),
            factor: 1.0,
        };
        let result = self.with_element_opacity(opacity, |window| {
            window.with_deferred_drag_opacity(Some(deferred), f)
        });
        (result, scope)
    }

    fn with_deferred_drag_opacity<R>(
        &mut self,
        opacity: Option<DeferredOpacity>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        let previous = mem::replace(&mut self.deferred_drag_opacity, opacity);
        let result = f(self);
        self.deferred_drag_opacity = previous;
        result
    }

    /// Whether the element being prepainted won't be painted because of one around it.
    pub(crate) fn in_invisible_element(&self) -> bool {
        self.in_invisible_element
    }

    /// Runs `layout`, and also returns the views that it laid out.
    pub(crate) fn collect_laid_out_views<R>(
        &mut self,
        layout: impl FnOnce(&mut Self) -> R,
    ) -> (R, LaidOutViews) {
        let outer = self.laid_out_views.replace(LaidOutViews::new());
        let result = layout(self);
        let views = mem::replace(&mut self.laid_out_views, outer).unwrap_or_default();
        if let Some(outer) = &mut self.laid_out_views {
            outer.extend_from_slice(&views);
        }
        (result, views)
    }

    pub(crate) fn record_laid_out_view(&mut self, view_id: EntityId) {
        if let Some(views) = &mut self.laid_out_views {
            views.push(view_id);
        }
    }

    /// Makes a change in one of `views`, which aren't prepainted, still draw the cached views
    /// around the current element again.
    pub(crate) fn keep_view_paths(&mut self, views: &[EntityId], cx: &mut App) {
        self.invalidator.debug_assert_prepaint();
        let tree = &mut self.rendered_frame.dispatch_tree;
        let nodes = &mut self.rendered_frame.records.current().dispatch_nodes;
        for &view_id in views {
            nodes.push(tree.push_node());
            tree.set_view_id(view_id);
            tree.pop_node();
            // A cached view does this when it renders, which it doesn't do here.
            cx.record_accessed_entity(view_id);
        }
    }

    /// Prepaints the contents of an element that won't be painted if `invisible` is set. The
    /// pointer doesn't find them, and what they defer is dropped, because nothing else keeps it
    /// from being painted.
    pub(crate) fn with_invisible_contents<R>(
        &mut self,
        invisible: bool,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.invalidator.debug_assert_prepaint();
        let previous = self.in_invisible_element;
        self.in_invisible_element |= invisible;
        let mask = invisible.then(ContentMask::default);
        let result = self.with_content_mask(mask, f);
        self.in_invisible_element = previous;
        result
    }

    /// Perform prepaint on child elements in a "retryable" manner, so that any side effects
    /// of prepaints can be discarded before prepainting again. This is used to support autoscroll
    /// where we need to prepaint children to detect the autoscroll bounds, then adjust the
    /// element offset and prepaint again. See [`crate::List`] for an example. This method should only be
    /// called during the prepaint phase of element drawing.
    pub fn transact<T, U>(&mut self, f: impl FnOnce(&mut Self) -> Result<T, U>) -> Result<T, U> {
        self.invalidator.debug_assert_prepaint();
        let checkpoint = PrepaintCheckpoint::begin(self);
        let result = f(self);
        checkpoint.finish(self, &result);
        result
    }

    /// When you call this method during [`Element::prepaint`], containing elements will attempt to
    /// scroll to cause the specified bounds to become visible. When they decide to autoscroll, they will call
    /// [`Element::prepaint`] again with a new set of bounds. See [`crate::List`] for an example of an element
    /// that supports this method being called on the elements it contains. This method should only be
    /// called during the prepaint phase of element drawing.
    pub fn request_autoscroll(&mut self, bounds: Bounds<Pixels>) {
        self.invalidator.debug_assert_prepaint();
        self.requested_autoscroll = Some(bounds);
    }

    /// This method can be called from a containing element such as [`crate::List`] to support the autoscroll behavior
    /// described in [`Self::request_autoscroll`].
    pub fn take_autoscroll(&mut self) -> Option<Bounds<Pixels>> {
        self.invalidator.debug_assert_prepaint();
        self.requested_autoscroll.take()
    }

    /// Asynchronously load an asset, if the asset hasn't finished loading this will return None.
    /// Your view will be re-drawn once the asset has finished loading.
    ///
    /// Note that the multiple calls to this method will only result in one `Asset::load` call at a
    /// time.
    pub fn use_asset<A: Asset>(&mut self, source: &A::Source, cx: &mut App) -> Option<A::Output> {
        cx.asset_entry::<A>(source).use_by(self.current_view())
    }

    /// Asynchronously load an asset, if the asset hasn't finished loading or doesn't exist this will return None.
    /// Your view will not be re-drawn once the asset has finished loading.
    ///
    /// Note that the multiple calls to this method will only result in one `Asset::load` call at a
    /// time.
    pub fn get_asset<A: Asset>(&mut self, source: &A::Source, cx: &mut App) -> Option<A::Output> {
        cx.fetch_asset::<A>(source)
    }
    /// Obtain the current element offset. This method should only be called during the
    /// prepaint phase of element drawing.
    pub fn element_offset(&self) -> Point<Pixels> {
        self.invalidator.debug_assert_prepaint();
        self.element_offset_stack
            .last()
            .copied()
            .unwrap_or_default()
    }

    /// Obtain the current element opacity. This method should only be called during the
    /// prepaint phase of element drawing.
    #[inline]
    pub(crate) fn element_opacity(&self) -> f32 {
        self.invalidator.debug_assert_paint_or_prepaint();
        self.element_opacity
    }

    /// Obtain the current content mask. This method should only be called during element drawing.
    pub fn content_mask(&self) -> ContentMask<Pixels> {
        self.invalidator.debug_assert_paint_or_prepaint();
        self.content_mask_stack
            .last()
            .copied()
            .unwrap_or_else(|| ContentMask {
                bounds: Bounds::new(Point::default(), self.viewport_size),
            })
    }

    pub(crate) fn content_clip(&self) -> ClipBounds {
        let bounds = self.content_mask().bounds;
        let end = self
            .content_clip_end
            .unwrap_or_else(|| bounds.bottom_right());
        ClipBounds::new(bounds.origin, end)
    }

    /// Provide elements in the called function with a new namespace in which their identifiers must be unique.
    /// This can be used within a custom element to distinguish multiple sets of child elements.
    pub fn with_element_namespace<R>(
        &mut self,
        element_id: impl Into<ElementId>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.element_id_stack.push(element_id.into());
        let result = f(self);
        self.element_id_stack.pop();
        result
    }

    /// Use a piece of state that exists as long this element is being rendered in consecutive frames.
    pub fn use_keyed_state<S: 'static>(
        &mut self,
        key: impl Into<ElementId>,
        cx: &mut App,
        init: impl FnOnce(&mut Self, &mut Context<S>) -> S,
    ) -> Entity<S> {
        let current_view = self.current_view();
        self.with_global_id(key.into(), |global_id, window| {
            window.with_element_state_mut(global_id, |state, window| {
                state
                    .get_or_insert_with(|| {
                        let state = cx.new(|cx| init(window, cx));
                        Self::observe_keyed_state(&state, current_view, cx);
                        state
                    })
                    .clone()
            })
        })
    }

    /// Use a piece of state that exists as long this element is being rendered in consecutive frames, without needing to specify a key
    ///
    /// NOTE: This method uses the location of the caller to generate an ID for this state.
    ///       If this is not sufficient to identify your state (e.g. you're rendering a list item),
    ///       you can provide a custom ElementID using the `use_keyed_state` method.
    #[track_caller]
    pub fn use_state<S: 'static>(
        &mut self,
        cx: &mut App,
        init: impl FnOnce(&mut Self, &mut Context<S>) -> S,
    ) -> Entity<S> {
        self.use_keyed_state(
            ElementId::CodeLocation(*core::panic::Location::caller()),
            cx,
            init,
        )
    }

    /// Updates or initializes state for an element with the given id that lives across multiple
    /// frames. If an element with this ID existed in the rendered frame, its state will be passed
    /// to the given closure. The state returned by the closure will be stored so it can be referenced
    /// when drawing the next frame. This method should only be called as part of element drawing.
    #[inline(always)]
    pub fn with_element_state<S, R>(
        &mut self,
        global_id: &GlobalElementId,
        f: impl FnOnce(Option<S>, &mut Self) -> (R, S),
    ) -> R
    where
        S: 'static,
    {
        self.with_element_state_mut(global_id, |slot, window| {
            let (result, state) = f(slot.take(), window);
            *slot = Some(state);
            result
        })
    }

    /// Borrows an element's state during drawing without moving it out of storage.
    /// The slot is `None` on first use. Initialize it with [`Option::get_or_insert_with`]
    /// or [`Option::get_or_insert_default`] to reuse the value across frames.
    ///
    /// # Panics
    ///
    /// Panics if the callback leaves the slot empty.
    #[inline(always)]
    pub fn with_element_state_mut<S: 'static, R>(
        &mut self,
        global_id: &GlobalElementId,
        f: impl FnOnce(&mut Option<S>, &mut Self) -> R,
    ) -> R {
        self.invalidator.debug_assert_paint_or_prepaint();

        let (key, state) = self.take_element_state(global_id, TypeId::of::<S>());
        let mut state = state.unwrap_or_else(|| ElementStateBox {
            inner: Box::new(None::<S>),
            #[cfg(debug_assertions)]
            type_name: std::any::type_name::<S>(),
        });
        let slot = state.inner.downcast_mut::<Option<S>>().unwrap_or_else(|| {
            #[cfg(debug_assertions)]
            panic!(
                "invalid element state type for id, requested {:?}, actual: {:?}",
                std::any::type_name::<S>(),
                state.type_name
            );
            #[cfg(not(debug_assertions))]
            panic!(
                "invalid element state type for id, requested {:?}",
                std::any::type_name::<S>()
            );
        });
        let result = f(slot, self);
        assert!(
            slot.is_some(),
            "element state must be initialized before returning"
        );
        self.insert_element_state(key, state);
        result
    }

    /// Borrow default-initialized state for an identified element, or pass `None`
    /// for an anonymous element. Keep ownership out of the drawing callback.
    pub(crate) fn with_optional_state_mut<S: Default + 'static, R>(
        &mut self,
        global_id: Option<&GlobalElementId>,
        f: impl FnOnce(Option<&mut S>, &mut Self) -> R,
    ) -> R {
        self.invalidator.debug_assert_paint_or_prepaint();
        match global_id {
            Some(id) => self.with_element_state_mut(id, |state, window| {
                f(Some(state.get_or_insert_default()), window)
            }),
            None => f(None, self),
        }
    }

    /// Borrows existing state for an identified element without allocating a slot
    /// when none has been stored yet.
    pub(crate) fn with_existing_state_mut<S: 'static, R>(
        &mut self,
        global_id: Option<&GlobalElementId>,
        f: impl FnOnce(Option<&mut S>, &mut Self) -> R,
    ) -> R {
        self.invalidator.debug_assert_paint_or_prepaint();
        let Some(global_id) = global_id else {
            return f(None, self);
        };
        let Some((id, mut state)) = self.take_existing_element_state(global_id, TypeId::of::<S>())
        else {
            return f(None, self);
        };
        let slot = state.inner.downcast_mut::<Option<S>>().unwrap_or_else(|| {
            #[cfg(debug_assertions)]
            panic!(
                "invalid element state type for id, requested {:?}, actual: {:?}",
                std::any::type_name::<S>(),
                state.type_name
            );
            #[cfg(not(debug_assertions))]
            panic!(
                "invalid element state type for id, requested {:?}",
                std::any::type_name::<S>()
            );
        });
        let result = f(slot.as_mut(), self);
        assert!(
            slot.is_some(),
            "element state must be initialized before returning"
        );
        self.insert_element_state(ElementStateHandle::Existing(id), state);
        result
    }

    /// A variant of `with_element_state` that allows the element's id to be optional. This is a convenience
    /// method for elements where the element id may or may not be assigned. Prefer using `with_element_state`
    /// when the element is guaranteed to have an id.
    ///
    /// The first option means 'no ID provided'
    /// The second option means 'not yet initialized'
    pub fn with_optional_element_state<S, R>(
        &mut self,
        global_id: Option<&GlobalElementId>,
        f: impl FnOnce(Option<Option<S>>, &mut Self) -> (R, Option<S>),
    ) -> R
    where
        S: 'static,
    {
        self.invalidator.debug_assert_paint_or_prepaint();

        if let Some(global_id) = global_id {
            self.with_element_state(global_id, |state, cx| {
                let (result, state) = f(Some(state), cx);
                let state =
                    state.expect("you must return some state when you pass some element id");
                (result, state)
            })
        } else {
            let (result, state) = f(None, self);
            debug_assert!(
                state.is_none(),
                "you must not return an element state when passing None for the global id"
            );
            result
        }
    }

    /// Registers the container before painting its children, inside the optional group,
    /// so advancing from the container enters its group rather than a sibling group.
    pub(crate) fn with_element_tab_group<R>(
        &mut self,
        index: Option<isize>,
        focus_handle: Option<FocusHandle>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.with_tab_group(index, |window| {
            if let Some(focus_handle) = focus_handle {
                let operation = match index {
                    Some(_) => tab_stop::TabStopOperation::InsertContainer(focus_handle),
                    None => tab_stop::TabStopOperation::Insert(focus_handle),
                };
                window.rendered_frame.records.push_tab_stop(operation);
            }
            f(window)
        })
    }

    /// Executes the given closure within the context of a tab group.
    #[inline]
    pub fn with_tab_group<R>(&mut self, index: Option<isize>, f: impl FnOnce(&mut Self) -> R) -> R {
        if let Some(index) = index {
            self.rendered_frame
                .records
                .push_tab_stop(tab_stop::TabStopOperation::Group(index));
            let result = f(self);
            self.rendered_frame
                .records
                .push_tab_stop(tab_stop::TabStopOperation::GroupEnd);
            result
        } else {
            f(self)
        }
    }

    /// Defers the drawing of the given element, scheduling it to be painted on top of the currently-drawn tree
    /// at a later time. The `priority` parameter determines the drawing order relative to other deferred elements,
    /// with higher values being drawn on top.
    ///
    /// When `content_mask` is provided, the deferred element will be clipped to that region during
    /// both prepaint and paint. When `None`, no additional clipping is applied.
    ///
    /// Nothing is drawn for an element inside an [invisible](crate::Styled::invisible) one.
    ///
    /// This method should only be called as part of the prepaint phase of element drawing.
    pub fn defer_draw(
        &mut self,
        element: AnyElement,
        absolute_offset: Point<Pixels>,
        priority: usize,
        content_mask: Option<ContentMask<Pixels>>,
    ) {
        self.invalidator.debug_assert_prepaint();
        if self.in_invisible_element {
            return;
        }
        let parent_node = self.rendered_frame.dispatch_tree.active_node_id().unwrap();
        let draw_id = self.rendered_frame.deferred_draws.insert(DeferredDraw {
            current_view: self.current_view(),
            parent_node,
            a11y_focus_inherited: self.a11y.nodes.focus_contains_current(),
            element_ids: self.element_id_stack.to_boxed_slice(),
            text_style_stack: self.text_style_stack.clone(),
            image_cache_stack: self.image_cache_stack.clone(),
            groups: self.prepaint_group_hover.clone(),
            content_mask,
            rem_size: self.rem_size(),
            opacity: self.element_opacity(),
            drag_opacity: self.deferred_drag_opacity.clone(),
            priority,
            element: Some(element),
            absolute_offset,
            record: None,
            accessed_entities: AccessRecording::default(),
        });
        self.rendered_frame.records.push_deferred_draw(draw_id);
        self.rendered_frame.active_deferred_draws.push(draw_id);
    }

    /// Creates a new painting layer. A "layer" is a batch of geometry that are
    /// non-overlapping and have the same draw order. This is typically used
    /// for performance reasons.
    ///
    /// Layers painted inside `f` are drawn above this layer, including above
    /// what `f` paints after them.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn paint_layer<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R {
        self.invalidator.debug_assert_paint();

        self.rendered_frame.push_layer();
        if self.rendered_frame.records.is_at_root()
            && self.rendered_frame.scene.composite_recording()
        {
            self.rendered_frame
                .scene
                .set_open_layer_clip(self.snapped_content_mask());
            self.rendered_frame
                .scene
                .replace_open_layer_opacity(self.element_opacity());
        }
        let result = f(self);
        self.rendered_frame.pop_layer();
        result
    }

    /// Paint an effect that reads what was painted below it. See [`BackdropEffect`].
    ///
    /// The current content mask limits where the effect draws, not what it reads. The current element opacity isn't
    /// applied: read it with [`Self::effect_opacity`] and build it into the effect.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn paint_backdrop_effect(&mut self, effect: Rc<BackdropEffect>) {
        self.invalidator.debug_assert_paint();
        let clip = self.snapped_content_mask();
        let bounds = effect.bounds;
        if bounds.intersect(&clip.bounds).is_empty() {
            return;
        }
        self.rendered_frame
            .insert_primitive(PaintCustom::backdrop_effect(effect, clip));
    }

    /// The opacity to give an effect painted with [`Self::paint_backdrop_effect`].
    pub fn effect_opacity(&self) -> f32 {
        self.element_opacity()
    }

    /// Paint the drop (non-inset) shadows from `shadows` into the scene at the current
    /// z-index. Inset shadows are skipped; paint those with [`Self::paint_inset_shadows`]
    /// after the element's background so they layer on top of the fill.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn paint_drop_shadows(
        &mut self,
        bounds: Bounds<Pixels>,
        corner_radii: Corners<Pixels>,
        shadows: &[BoxShadow],
    ) {
        self.invalidator.debug_assert_paint();
        if shadows.is_empty() {
            return;
        }

        let scale_factor = self.scale_factor();
        let content_mask = self.snapped_content_mask();
        let opacity = self.element_opacity();
        // Shadows are measured from the snapped edges, so they are as wide on opposite sides of
        // the element's background. An element that snaps to nothing still casts its shadow.
        let mut element_bounds = self.snap_bounds(bounds);
        if element_bounds.is_empty() {
            element_bounds = self.cover_bounds(bounds);
        }
        let snapped_bounds = element_bounds.map(|value| px(value.0 / scale_factor));
        let corner_radii = self
            .snap_corner_radii(corner_radii, bounds.size, element_bounds.size)
            .map(|radius| px(radius.0 / scale_factor));
        for shadow in shadows {
            let color = shadow.color.opacity(opacity);
            if shadow.inset || color.is_transparent() {
                continue;
            }
            let shape_bounds =
                self.cover_bounds((snapped_bounds + shadow.offset).dilate(shadow.spread_radius));
            if shape_bounds.is_empty() {
                continue;
            }
            let blur_radius = shadow.blur_radius.scale(scale_factor);
            let color = shadow.color.opacity(opacity);
            self.rendered_frame.insert_primitive(Shadow {
                order: 0,
                blur_radius,
                bounds: shape_bounds.dilate(blur_radius * visible_blur_reach(color.a)),
                content_mask,
                corner_radii: Corners::default(),
                color,
                shape_bounds,
                shape_corner_radii: corner_radii
                    .map(|radius| spread_corner_radius(*radius, shadow.spread_radius))
                    .scale(scale_factor),
                inset: false.into(),
                corner_curve: self.corner_curve,
                pad: 0,
            });
        }
    }

    /// Paint the inset shadows from `layers` into the scene at the current z-index. Should
    /// be called after the element's background so the shadow layers on top of the fill.
    /// Drop shadows are skipped; paint those with [`Self::paint_drop_shadows`] before the background.
    pub fn paint_inset_shadows(
        &mut self,
        element: Bounds<Pixels>,
        radii: Corners<Pixels>,
        layers: &[BoxShadow],
    ) {
        self.invalidator.debug_assert_paint();
        for run in layers.split(|shadow| {
            shadow.inset
                && shadow.offset == Point::default()
                && shadow.blur_radius == Pixels::ZERO
                && shadow.spread_radius == Pixels::ZERO
        }) {
            if !run.is_empty() {
                self.paint_inset_shadow_run(element, radii, run);
            }
        }
    }

    fn paint_inset_shadow_run(
        &mut self,
        bounds: Bounds<Pixels>,
        corner_radii: Corners<Pixels>,
        shadows: &[BoxShadow],
    ) {
        self.invalidator.debug_assert_paint();
        if shadows.is_empty() {
            return;
        }

        let scale_factor = self.scale_factor();
        let content_mask = self.snapped_content_mask();
        let opacity = self.element_opacity();
        // The shadow is clipped to the element, so it snaps like the element's background.
        let element_bounds = self.snap_bounds(bounds);
        let element_corner_radii =
            self.snap_corner_radii(corner_radii, bounds.size, element_bounds.size);
        // Holes are measured from the snapped edges, so the shadow is as wide on opposite sides.
        let snapped_bounds = element_bounds.map(|value| px(value.0 / scale_factor));
        for shadow in shadows {
            let color = shadow.color.opacity(opacity);
            if !shadow.inset || color.is_transparent() {
                continue;
            }
            let hole = (snapped_bounds + shadow.offset).dilate(-shadow.spread_radius);
            let hole_corner_radii =
                corner_radii.map(|radius| spread_corner_radius(*radius, -shadow.spread_radius));
            self.rendered_frame.insert_primitive(Shadow {
                order: 0,
                blur_radius: shadow.blur_radius.scale(scale_factor),
                bounds: element_bounds,
                content_mask,
                corner_radii: element_corner_radii,
                color,
                shape_bounds: self.cover_bounds(hole),
                shape_corner_radii: hole_corner_radii.scale(scale_factor),
                inset: true.into(),
                corner_curve: self.corner_curve,
                pad: 0,
            });
        }
    }

    fn largest_border_interior(quad: &Quad) -> Bounds<ScaledPixels> {
        let size = quad.bounds.size;
        let diagonal = (size.width.0 * size.width.0 + size.height.0 * size.height.0).sqrt();
        if diagonal == 0. {
            return Bounds::default();
        }
        // The interior's corners sit on the corner arcs. Taking the angle along
        // the arc whose tangent is the quad's aspect ratio stays within 1% of
        // the largest interior for circular corners.
        let cos = size.height.0 / diagonal;
        let sin = size.width.0 / diagonal;

        // A corner's inner border edge is a quarter ellipse around the
        // corner's center, with the border widths taken off its radius. A
        // continuous corner starts farther out, and the ellipse that starts at
        // the same points lies inside it.
        let corner_inset = |radius: ScaledPixels, width_x: ScaledPixels, width_y: ScaledPixels| {
            let radius_x = quad.corner_curve.reach(radius, size.width);
            let radius_y = quad.corner_curve.reach(radius, size.height);
            point(
                width_x.max(radius_x - (radius_x - width_x) * cos),
                width_y.max(radius_y - (radius_y - width_y) * sin),
            )
        };

        let radii = &quad.corner_radii;
        let widths = &quad.border_widths;
        let top_left = corner_inset(radii.top_left, widths.left, widths.top);
        let top_right = corner_inset(radii.top_right, widths.right, widths.top);
        let bottom_right = corner_inset(radii.bottom_right, widths.right, widths.bottom);
        let bottom_left = corner_inset(radii.bottom_left, widths.left, widths.bottom);

        let antialias_inset = point(ScaledPixels(1.0), ScaledPixels(1.0));
        Bounds::from_corners(
            quad.bounds.origin
                + point(top_left.x.max(bottom_left.x), top_left.y.max(top_right.y))
                + antialias_inset,
            quad.bounds.bottom_right()
                - point(
                    top_right.x.max(bottom_right.x),
                    bottom_left.y.max(bottom_right.y),
                )
                - antialias_inset,
        )
    }

    /// Paint one or more quads into the scene for the next frame at the current stacking context.
    /// Quads are colored rectangular regions with an optional background, border, and corner radius.
    /// see [`fill`], [`outline`], and [`quad`] to construct this type.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    ///
    /// Note that the `quad.corner_radii` are allowed to exceed the bounds, creating sharp corners
    /// where the circular arcs meet. This will not display well when combined with dashed borders.
    /// Use `Corners::clamp_radii_for_quad_size` if the radii should fit within the bounds.
    /// Radii that fit within the bounds also fit within the painted quad after its edges are
    /// rounded to device pixels.
    pub fn paint_quad(&mut self, quad: PaintQuad) {
        self.invalidator.debug_assert_paint();

        let opacity = self.element_opacity();
        let snapped_bounds = self.snap_bounds(quad.bounds);
        // A scrolled container paints all of its children, and most of them are outside the clip.
        // The scene drops a hidden quad, so its border and corners aren't snapped and split first.
        let content_mask = self.snapped_content_mask();
        if snapped_bounds.intersect(&content_mask.bounds).is_empty() {
            self.rendered_frame.insert_primitive(Quad {
                bounds: snapped_bounds,
                content_mask,
                ..Quad::default()
            });
            return;
        }
        let snapped_border_widths = self.snap_border_widths(quad.border_widths);
        let corner_radii =
            self.snap_corner_radii(quad.corner_radii, quad.bounds.size, snapped_bounds.size);
        let quad = Quad {
            order: 0,
            bounds: snapped_bounds,
            content_mask: self.snapped_content_mask(),
            background: quad.background.opacity(opacity).scale(self.scale_factor()),
            border_color: quad.border_color.opacity(opacity),
            corner_radii,
            border_widths: snapped_border_widths,
            border_style: quad.border_style,
            corner_curve: self.corner_curve,
        };
        self.insert_quad(quad);
    }

    fn insert_quad(&mut self, quad: Quad) {
        let has_background = !quad.background.is_transparent();
        let has_border =
            quad.border_widths != Edges::default() && !quad.border_color.is_transparent();
        if !has_background && !has_border {
            return;
        }

        // Splitting a small box costs more than shading its interior saves, and the scene
        // culls nothing behind one that is smaller than this.
        let is_small = quad.bounds.size.width.0 < 65.5 || quad.bounds.size.height.0 < 65.5;
        if !has_border && (quad.corner_radii == Corners::default() || is_small) {
            self.rendered_frame.insert_primitive(Quad {
                border_widths: Edges::default(),
                ..quad
            });
            return;
        }

        let plain_border = quad.corner_radii == Corners::default()
            && quad.border_style == BorderStyle::Solid
            && (!has_background || quad.border_color.is_opaque());

        // Splitting off the interior leaves only the strips around it for the
        // border and corner shading.
        let outer_bounds = quad.bounds;
        let inner_bounds = if plain_border {
            quad.bounds.extend(quad.border_widths.map(|width| -*width))
        } else {
            Self::largest_border_interior(&quad)
        };

        // A plain border's strips can be plain rectangles of the border color.
        // Otherwise, each strip is the whole quad masked to the strip, so the
        // border, corners and gradients are still shaded relative to the full quad.
        let strip_quad = if plain_border {
            Quad {
                background: quad.border_color.into(),
                border_widths: Edges::default(),
                ..quad
            }
        } else {
            quad
        };

        if inner_bounds.is_empty() {
            self.rendered_frame.insert_primitive(strip_quad);
            return;
        }

        if has_background {
            self.rendered_frame.insert_primitive(Quad {
                content_mask: ContentMask {
                    bounds: quad.content_mask.bounds.intersect(&inner_bounds),
                },
                border_widths: Edges::default(),
                corner_radii: Corners::default(),
                ..quad
            });
        }

        let strips = [
            // Top
            Bounds::from_corners(
                outer_bounds.origin,
                point(outer_bounds.right(), inner_bounds.top()),
            ),
            // Bottom
            Bounds::from_corners(
                point(outer_bounds.left(), inner_bounds.bottom()),
                outer_bounds.bottom_right(),
            ),
            // Left
            Bounds::from_corners(
                point(outer_bounds.left(), inner_bounds.top()),
                inner_bounds.bottom_left(),
            ),
            // Right
            Bounds::from_corners(
                inner_bounds.top_right(),
                point(outer_bounds.right(), inner_bounds.bottom()),
            ),
        ];

        for strip in strips {
            self.rendered_frame.insert_primitive(Quad {
                content_mask: ContentMask {
                    bounds: quad.content_mask.bounds.intersect(&strip),
                },
                ..strip_quad
            });
        }
    }

    /// Paint the given `Path` into the scene for the next frame at the current z-index.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn paint_path(&mut self, path: Path, color: impl Into<Background>) {
        self.invalidator.debug_assert_paint();

        let scale_factor = self.scale_factor();
        let content_mask = self.snapped_content_mask();
        let opacity = self.element_opacity();
        if opacity <= 0. {
            return;
        }
        let color: Background = color.into();
        self.rendered_frame.insert_primitive(PaintedPath::scaled(
            path,
            scale_factor,
            content_mask,
            color.opacity(opacity).scale(scale_factor),
        ));
    }

    /// Paint an underline into the scene for the next frame at the current z-index.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn paint_underline(
        &mut self,
        origin: Point<Pixels>,
        width: Pixels,
        style: &UnderlineStyle,
    ) {
        self.invalidator.debug_assert_paint();
        let underline = self.underline(origin, width, style);
        self.rendered_frame.insert_primitive(underline);
    }

    /// Paint a strikethrough into the scene for the next frame at the current z-index.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn paint_strikethrough(
        &mut self,
        origin: Point<Pixels>,
        width: Pixels,
        style: &StrikethroughStyle,
    ) {
        self.invalidator.debug_assert_paint();

        let scale_factor = self.scale_factor();
        let height = style.thickness;
        let bounds = Bounds {
            origin: origin.map(|c| ScaledPixels(round_to_device_pixel(c.0, scale_factor))),
            size: size(self.snap_stroke(width), self.snap_stroke(height)),
        };
        let opacity = self.element_opacity();

        self.rendered_frame.insert_primitive(Underline {
            order: 0,
            wave_thickness: self.wave_thickness(style.thickness),
            bounds,
            content_mask: self.snapped_content_mask(),
            thickness: self.snap_stroke(style.thickness),
            color: style.color.unwrap_or_default().opacity(opacity),
            wavy: false.into(),
        });
    }

    /// Paints a monochrome (non-emoji) glyph into the scene for the next frame at the current z-index.
    ///
    /// The y component of the origin is the baseline of the glyph.
    /// You should generally prefer to use the [`ShapedLine::paint`](crate::ShapedLine::paint) or
    /// [`WrappedLine::paint`](crate::WrappedLine::paint) methods in the [`TextSystem`](crate::TextSystem).
    /// This method is only useful if you need to paint a single glyph that has already been shaped.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn paint_glyph(
        &mut self,
        origin: Point<Pixels>,
        font_id: FontId,
        glyph_id: GlyphId,
        font_size: Pixels,
        color: Hsla,
    ) -> Result<()> {
        self.invalidator.debug_assert_paint();

        let mut state = self.glyph_paint_state();
        let run = self.prepare_glyph_run(&mut state, font_id, font_size, color);
        self.paint_glyph_run(&run, [(origin, glyph_id)])
    }

    /// Captures what painting glyphs needs from the window, so that painting a line computes
    /// it once rather than for every glyph.
    pub(crate) fn glyph_paint_state(&self) -> GlyphPaintState {
        GlyphPaintState {
            // Glyphs without opacity are skipped like those outside the mask.
            content_mask: if self.element_opacity() <= 0. {
                ContentMask::default()
            } else {
                self.snapped_content_mask()
            },
            resolved_font: None,
            subpixel_rendering: false,
            raw_color: None,
            color: Hsla::default(),
            dilation: 0,
        }
    }

    pub(crate) fn prepare_glyph_run(
        &self,
        state: &mut GlyphPaintState,
        font_id: FontId,
        font_size: Pixels,
        color: Hsla,
    ) -> PreparedGlyphRun {
        if state.resolved_font != Some((font_id, font_size)) {
            state.resolved_font = Some((font_id, font_size));
            state.subpixel_rendering = self.can_use_subpixel_rendering
                && match self.text_rendering_mode.get() {
                    TextRenderingMode::PlatformDefault => self
                        .text_system()
                        .recommended_rendering_mode(font_id, font_size),
                    mode @ (TextRenderingMode::Subpixel | TextRenderingMode::Grayscale) => mode,
                } == TextRenderingMode::Subpixel;
        }
        if state.raw_color != Some(color) {
            state.raw_color = Some(color);
            state.dilation = self.text_system().glyph_dilation_for_color(color);
            state.color = color.opacity(self.element_opacity);
        }
        PreparedGlyphRun {
            content_mask: state.content_mask,
            color: state.color,
            params: RenderGlyphParams {
                font_id,
                glyph_id: GlyphId(0),
                font_size,
                subpixel_variant: Point::default(),
                scale_factor: self.scale_factor,
                is_emoji: false,
                subpixel_rendering: state.subpixel_rendering,
                dilation: state.dilation,
            },
        }
    }

    /// Narrows a non-decreasing-x glyph slice to the range whose ink can intersect the
    /// active horizontal content mask.
    #[inline]
    pub(crate) fn clip_ordered_glyph_slice<'a>(
        &mut self,
        state: &GlyphPaintState,
        font_id: FontId,
        font_size: Pixels,
        x_offset: Pixels,
        glyphs: &'a [crate::ShapedGlyph],
    ) -> &'a [crate::ShapedGlyph] {
        let mask = state.content_mask.bounds;
        if mask.is_empty() {
            return &[];
        }
        if glyphs.len() < MIN_CLIPPED_RUN_GLYPHS
            || !(self.scale_factor > 0.0 && self.scale_factor.is_finite() && x_offset.0.is_finite())
        {
            return glyphs;
        }
        let inv_scale = 1.0 / self.scale_factor;
        let mask_left = mask.left().0 * inv_scale;
        let mask_right = mask.right().0 * inv_scale;
        let first_x = x_offset.0 + glyphs[0].position.x.0;
        let last_x = x_offset.0 + glyphs[glyphs.len() - 1].position.x.0;
        if first_x >= mask_left && last_x <= mask_right {
            return glyphs;
        }
        let Some(margins) = self.glyph_cache.horizontal_clip_margins(
            font_id,
            font_size,
            self.scale_factor,
            &self.text_system,
        ) else {
            return glyphs;
        };
        let min_x = mask_left - margins.right - x_offset.0;
        let max_x = mask_right + margins.left - x_offset.0;
        let start = glyphs.partition_point(|glyph| glyph.position.x.0 <= min_x);
        if start >= glyphs.len() {
            return &[];
        }
        let end = start + glyphs[start..].partition_point(|glyph| glyph.position.x.0 < max_x);
        &glyphs[start..end]
    }

    /// Paints glyphs that share a font and color. The record they go to is found once for all.
    pub(crate) fn paint_glyph_run(
        &mut self,
        run: &PreparedGlyphRun,
        glyphs: impl IntoIterator<Item = (Point<Pixels>, GlyphId)>,
    ) -> Result<()> {
        let PreparedGlyphRun {
            content_mask,
            color,
            ..
        } = *run;
        if run.params.subpixel_rendering {
            self.paint_glyph_sprites(run, glyphs, |bounds, tile| SubpixelSprite {
                order: 0,
                pad: 0,
                bounds,
                content_mask,
                color,
                tile,
                transformation: TransformationMatrix::unit(),
            })
        } else {
            self.paint_glyph_sprites(run, glyphs, |bounds, tile| MonochromeSprite {
                order: 0,
                animation: SpriteAnimationId::NONE,
                bounds,
                content_mask,
                color,
                tile,
                transformation: TransformationMatrix::unit(),
            })
        }
    }

    fn paint_glyph_sprites<S: GlyphSprite>(
        &mut self,
        run: &PreparedGlyphRun,
        glyphs: impl IntoIterator<Item = (Point<Pixels>, GlyphId)>,
        sprite: impl Fn(Bounds<ScaledPixels>, AtlasTile) -> S,
    ) -> Result<()> {
        if self.rendered_frame.records.is_at_root() {
            let scene = &mut self.rendered_frame.scene;
            return self.glyph_cache.resolve_run(
                run,
                glyphs,
                &self.text_system,
                self.sprite_atlas.as_ref(),
                |bounds, tile| scene.insert_primitive(sprite(bounds, tile)),
            );
        }
        let mut recorder = self.rendered_frame.records.record_sprites();
        self.glyph_cache.resolve_run(
            run,
            glyphs,
            &self.text_system,
            self.sprite_atlas.as_ref(),
            |bounds, tile| recorder.push(sprite(bounds, tile)),
        )
    }

    /// Paints an emoji glyph into the scene for the next frame at the current z-index.
    ///
    /// The y component of the origin is the baseline of the glyph.
    /// You should generally prefer to use the [`ShapedLine::paint`](crate::ShapedLine::paint) or
    /// [`WrappedLine::paint`](crate::WrappedLine::paint) methods in the [`TextSystem`](crate::TextSystem).
    /// This method is only useful if you need to paint a single emoji that has already been shaped.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn paint_emoji(
        &mut self,
        origin: Point<Pixels>,
        font_id: FontId,
        glyph_id: GlyphId,
        font_size: Pixels,
    ) -> Result<()> {
        self.invalidator.debug_assert_paint();

        let state = self.glyph_paint_state();
        self.paint_emoji_with_state(&state, origin, font_id, glyph_id, font_size)
    }

    pub(crate) fn paint_emoji_with_state(
        &mut self,
        state: &GlyphPaintState,
        origin: Point<Pixels>,
        font_id: FontId,
        glyph_id: GlyphId,
        font_size: Pixels,
    ) -> Result<()> {
        // A prepared text run already includes the element opacity. Direct calls have no run.
        let opacity = if state.raw_color.is_some() {
            state.color.a
        } else {
            self.element_opacity
        };
        if opacity == 0. {
            return Ok(());
        }

        let scale_factor = self.scale_factor;
        let integer_origin = origin.map(|c| ScaledPixels(round_to_device_pixel(c.0, scale_factor)));
        let params = RenderGlyphParams {
            font_id,
            glyph_id,
            font_size,
            subpixel_variant: Default::default(),
            scale_factor,
            is_emoji: true,
            subpixel_rendering: false,
            dilation: 0,
        };

        if let Some((bounds, tile)) = self.glyph_cache.resolve_glyph(
            params,
            integer_origin,
            state.content_mask.bounds,
            &self.text_system,
            self.sprite_atlas.as_ref(),
        )? {
            self.rendered_frame.insert_primitive(PolychromeSprite {
                order: 0,
                corner_curve: self.corner_curve,
                pad: 0,
                grayscale: false.into(),
                bounds,
                corner_radii: Default::default(),
                content_mask: state.content_mask,
                tile,
                opacity,
            });
        }
        Ok(())
    }

    /// Paint a monochrome SVG into the scene for the next frame at the current stacking context.
    ///
    /// When `data` is provided, the bytes identify the SVG in the atlas. Otherwise
    /// `path` identifies an embedded asset.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn paint_svg(
        &mut self,
        bounds: Bounds<Pixels>,
        path: SharedString,
        data: Option<&[u8]>,
        transformation: TransformationMatrix,
        color: Hsla,
        cx: &App,
    ) -> Result<()> {
        let content = data.map_or(SvgContent::Embedded(&path), SvgContent::Bytes);
        self.paint_animated_svg(bounds, content, |_| (transformation, None), color, cx)
    }

    /// Like [`Self::paint_svg`], with a transform and optional animation relative to
    /// the center of the painted sprite.
    pub(crate) fn paint_animated_svg(
        &mut self,
        bounds: Bounds<Pixels>,
        content: SvgContent<'_>,
        transform: impl FnOnce(Point<Pixels>) -> (TransformationMatrix, Option<SpriteAnimation>),
        color: Hsla,
        cx: &App,
    ) -> Result<()> {
        self.invalidator.debug_assert_paint();

        let color = color.opacity(self.element_opacity());
        if color.is_transparent() {
            return Ok(());
        }
        let bounds = self.snap_bounds(bounds);

        let mask_size = bounds
            .size
            .map(|pixels| DevicePixels::from((pixels.0 * SMOOTH_SVG_SCALE_FACTOR).ceil() as i32));
        if mask_size.is_zero() {
            return Ok(());
        }
        let key = RenderSvgParams {
            path: content.atlas_path(),
            size: mask_size,
        };
        let max_dimension = self.sprite_atlas.max_texture_dimension();
        let Some(entry) = self.sprite_atlas.get_or_insert_svg_with(key, &mut || {
            cx.svg_renderer.with_svg(content, |svg| {
                let mask = svg.render_alpha_mask(mask_size, max_dimension)?;
                self.glyph_cache.added_tile_bytes += mask.bytes.len();
                Ok(mask)
            })
        })?
        else {
            return Ok(());
        };
        let intrinsic = match entry.svg_size {
            Some(size) => size,
            None => {
                let Some(size) = cx
                    .svg_renderer
                    .with_svg(content, |svg| Ok(svg.intrinsic_size()))?
                else {
                    return Ok(());
                };
                size
            }
        };
        let width = bounds.size.width;
        let height = ScaledPixels(
            (f64::from(width.0) * f64::from(intrinsic.height) / f64::from(intrinsic.width)) as f32,
        );
        let content_mask = self.snapped_content_mask();
        let svg_bounds = Bounds::centered_at(bounds.center(), size(width, height));
        let final_bounds = svg_bounds
            .map_origin(|value| ScaledPixels(round_half_toward_zero(value.0)))
            .map_size(|size| size.ceil());
        // Rounding the fitted height and origin can move the center by half a pixel.
        let center = final_bounds
            .center()
            .map(|value| px(value.0 / self.scale_factor()));
        let (transformation, animation) = transform(center);

        let sprite = MonochromeSprite {
            order: 0,
            animation: SpriteAnimationId::NONE,
            bounds: final_bounds,
            content_mask,
            color,
            tile: entry.tile,
            transformation,
        };
        match animation {
            Some(animation) => self
                .rendered_frame
                .insert_animated_sprite(sprite, animation),
            None => self.rendered_frame.insert_primitive(sprite),
        }

        Ok(())
    }

    /// Paint an image into the scene for the next frame at the current z-index.
    /// This method will panic if the frame_index is not valid
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    /// Paint an image into `bounds`, positioning and scaling it according to `image_bounds`.
    ///
    /// The visible region rendered is `bounds.intersect(&image_bounds)`, with `corner_radii`
    /// applied to `bounds`.
    pub fn paint_image(
        &mut self,
        bounds: Bounds<Pixels>,
        image_bounds: Bounds<Pixels>,
        corner_radii: Corners<Pixels>,
        data: Arc<RenderImage>,
        frame_index: usize,
        grayscale: bool,
    ) -> Result<()> {
        self.invalidator.debug_assert_paint();

        let opacity = self.element_opacity();
        if opacity <= 0. {
            return Ok(());
        }
        let visible_bounds = bounds.intersect(&image_bounds);
        if visible_bounds.size.width <= Pixels::ZERO || visible_bounds.size.height <= Pixels::ZERO {
            return Ok(());
        }
        if image_bounds.size.width <= Pixels::ZERO || image_bounds.size.height <= Pixels::ZERO {
            return Ok(());
        }

        let cropped = visible_bounds != image_bounds;
        let image_bounds_snapped = self.snap_bounds(image_bounds);
        let visible_bounds_snapped = if cropped {
            self.snap_bounds(bounds).intersect(&image_bounds_snapped)
        } else {
            image_bounds_snapped
        };
        let mut content_mask = self.snapped_content_mask();
        if visible_bounds_snapped
            .intersect(&content_mask.bounds)
            .is_empty()
        {
            return Ok(());
        }

        let svg_size = data
            .svg
            .as_ref()
            .map(|_| image_bounds_snapped.size.map(DevicePixels::from));
        let Some(tile) = self.image_tile_for_paint(&data, frame_index, svg_size)? else {
            return Ok(());
        };

        let mut sprite_bounds = visible_bounds_snapped;
        let sub_tile = if !cropped {
            tile
        } else if tile.bounds.size == image_bounds_snapped.size.map(DevicePixels::from) {
            // Crop at the device-pixel edges the sprite is drawn at, so the raster stays
            // texel for texel instead of stretching by a pixel.
            let offset = (visible_bounds_snapped.origin - image_bounds_snapped.origin)
                .map(DevicePixels::from);
            AtlasTile {
                bounds: Bounds {
                    origin: tile.bounds.origin + offset,
                    size: visible_bounds_snapped.size.map(DevicePixels::from),
                },
                ..tile
            }
        } else {
            let x_offset_ratio =
                (visible_bounds.origin.x - image_bounds.origin.x) / image_bounds.size.width;
            let y_offset_ratio =
                (visible_bounds.origin.y - image_bounds.origin.y) / image_bounds.size.height;
            let width_ratio = visible_bounds.size.width / image_bounds.size.width;
            let height_ratio = visible_bounds.size.height / image_bounds.size.height;

            let tile_origin_x = tile.bounds.origin.x.0;
            let tile_origin_y = tile.bounds.origin.y.0;
            let tile_width = tile.bounds.size.width.0;
            let tile_height = tile.bounds.size.height.0;

            // A fractional crop can need samples from both sides of a texel boundary.
            // Beyond the first or last texel center the sampler clamps to the edge color.
            let is_between_texels = |offset: f32, extent: f32, texels: i32| {
                let texels = texels as f32;
                let start = offset * texels;
                let end = start + extent * texels;
                start < texels - 0.5 && end > 0.5 && (start.fract() != 0. || end.fract() != 0.)
            };
            let crops_between_texels = data.svg.is_none()
                && (is_between_texels(x_offset_ratio, width_ratio, tile_width)
                    || is_between_texels(y_offset_ratio, height_ratio, tile_height));
            if crops_between_texels && corner_radii == Corners::default() {
                sprite_bounds = image_bounds_snapped;
                content_mask.bounds = content_mask.bounds.intersect(&visible_bounds_snapped);
                tile
            } else if crops_between_texels {
                // The corners are rounded where the sprite ends, so it has to end with the crop.
                let fraction = |position: Point<ScaledPixels>| {
                    let offset = position - image_bounds_snapped.origin;
                    point(
                        offset.x / image_bounds_snapped.size.width,
                        offset.y / image_bounds_snapped.size.height,
                    )
                };
                tile.part(
                    fraction(visible_bounds_snapped.origin),
                    fraction(visible_bounds_snapped.bottom_right()),
                )
            } else {
                let sub_origin_x =
                    tile_origin_x + (x_offset_ratio * tile_width as f32).round() as i32;
                let sub_origin_y =
                    tile_origin_y + (y_offset_ratio * tile_height as f32).round() as i32;
                let sub_width = (width_ratio * tile_width as f32).round() as i32;
                let sub_height = (height_ratio * tile_height as f32).round() as i32;

                let max_x = tile_origin_x + tile_width;
                let max_y = tile_origin_y + tile_height;

                let clamped_origin_x = sub_origin_x.clamp(tile_origin_x, max_x - 1);
                let clamped_origin_y = sub_origin_y.clamp(tile_origin_y, max_y - 1);
                let clamped_width = sub_width.clamp(1, max_x - clamped_origin_x);
                let clamped_height = sub_height.clamp(1, max_y - clamped_origin_y);

                AtlasTile {
                    bounds: Bounds {
                        origin: point(
                            DevicePixels(clamped_origin_x),
                            DevicePixels(clamped_origin_y),
                        ),
                        size: size(DevicePixels(clamped_width), DevicePixels(clamped_height)),
                    },
                    ..tile
                }
            }
        };

        let corner_radii = corner_radii
            .scale(self.scale_factor())
            .clamp_radii_for_quad_size(visible_bounds_snapped.size);

        let sprite = PolychromeSprite {
            order: 0,
            corner_curve: self.corner_curve,
            pad: 0,
            grayscale: grayscale.into(),
            bounds: sprite_bounds,
            content_mask,
            corner_radii,
            tile: sub_tile,
            opacity,
        };
        self.rendered_frame
            .insert_primitive(sprite.with_premultiplied_alpha());
        Ok(())
    }

    /// Paint a surface into the scene for the next frame at the current z-index.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    pub fn paint_surface(
        &mut self,
        bounds: Bounds<Pixels>,
        image_buffer: CFRetained<CVPixelBuffer>,
    ) {
        use crate::PaintSurface;

        self.invalidator.debug_assert_paint();

        let bounds = self.snap_bounds(bounds);
        let content_mask = self.snapped_content_mask();
        self.rendered_frame.insert_primitive(PaintSurface {
            order: 0,
            bounds,
            content_mask,
            image_buffer,
        });
    }

    /// Add a node to the layout tree for the current frame. Takes the `Style` of the element for which
    /// layout is being requested, along with the layout ids of any children. This method is called during
    /// calls to the [`Element::request_layout`] trait method and enables any element to participate in layout.
    ///
    /// This method should only be called as part of the request_layout or prepaint phase of element drawing.
    #[must_use]
    pub fn request_layout(
        &mut self,
        style: Style,
        children: impl IntoIterator<Item = LayoutId>,
        cx: &mut App,
    ) -> LayoutId {
        self.request_layout_with_style(&style, children, cx)
    }

    /// Like [`Self::request_layout`], for callers that go on using the style.
    pub(crate) fn request_layout_with_style<'a>(
        &mut self,
        style: impl Into<crate::taffy::LayoutRequest<'a>>,
        children: impl IntoIterator<Item = LayoutId>,
        cx: &mut App,
    ) -> LayoutId {
        self.invalidator.debug_assert_prepaint();

        cx.layout_id_buffer.clear();
        cx.layout_id_buffer.extend(children);
        let rem_size = self.rem_size();
        let scale_factor = self.scale_factor();

        let scope = self
            .element_id_stack
            .hash()
            .mix_depth(self.rendered_frame.records.depth());
        let layout_engine = self.layout_engine.as_mut().unwrap();
        let scopes_before = layout_engine.requested_scope_count();
        let id = layout_engine.request_layout(
            scope,
            style.into(),
            rem_size,
            scale_factor,
            &cx.layout_id_buffer,
        );
        if layout_engine.requested_scope_count() > scopes_before {
            self.rendered_frame.records.push_layout_scope(scope);
        }
        id
    }

    /// Add a node to the layout tree for the current frame. Instead of taking a `Style` and children,
    /// this variant takes a function that is invoked during layout so you can use arbitrary logic to
    /// determine the element's size.
    ///
    /// The given closure is invoked at layout time with the known dimensions and available space and
    /// returns a `Size`. It is invoked every frame; see [`Self::request_keyed_measured_layout`] to
    /// keep the measured sizes while what they depend on is unchanged.
    ///
    /// This method should only be called as part of the request_layout or prepaint phase of element drawing.
    pub fn request_measured_layout<F>(&mut self, style: Style, measure: F) -> LayoutId
    where
        F: Fn(Size<Option<Pixels>>, Size<AvailableSpace>, &mut Window, &mut App) -> Size<Pixels>
            + 'static,
    {
        self.request_keyed_measure(
            &style,
            (),
            |_, _| false,
            move |_, known_dimensions, available_space, _, window, cx| LeafMeasurement {
                size: measure(known_dimensions, available_space, window, cx),
                first_baseline: None,
            },
        )
    }

    /// Like [`Self::request_measured_layout`], but `key` must describe everything the size depends
    /// on besides the known dimensions and available space: while it equals the key the element's
    /// node was last measured with, the sizes measured then can be used without calling `measure`
    /// again, and the node doesn't need to be laid out again.
    ///
    /// Do not pass a constant key such as `()` unless the measure function's result truly never
    /// changes for a given available space; use [`Self::request_measured_layout`] instead.
    ///
    /// This method should only be called as part of the request_layout or prepaint phase of element drawing.
    pub fn request_keyed_measured_layout<K, F>(
        &mut self,
        style: Style,
        key: K,
        measure: F,
    ) -> LayoutId
    where
        K: PartialEq + 'static,
        F: Fn(Size<Option<Pixels>>, Size<AvailableSpace>, &mut Window, &mut App) -> Size<Pixels>
            + 'static,
    {
        self.request_keyed_measure(
            &style,
            key,
            |key, previous| key == previous,
            move |_, known_dimensions, available_space, _, window, cx| LeafMeasurement {
                size: measure(known_dimensions, available_space, window, cx),
                first_baseline: None,
            },
        )
    }

    /// Like [`Self::request_keyed_measured_layout`], but `reuse` decides whether a key measures
    /// the same as the previous one, and `measure` is given the key and whether this is
    /// the node's final measurement rather than a sizing probe, and can report the first
    /// baseline of the content along with its size.
    pub(crate) fn request_keyed_measure<'a, K, F>(
        &mut self,
        style: impl Into<crate::taffy::LayoutRequest<'a>>,
        key: K,
        reuse: fn(&mut K, &mut K) -> bool,
        measure: F,
    ) -> LayoutId
    where
        K: 'static,
        F: FnMut(
                &K,
                Size<Option<Pixels>>,
                Size<AvailableSpace>,
                bool,
                &mut Window,
                &mut App,
            ) -> LeafMeasurement
            + 'static,
    {
        self.invalidator.debug_assert_prepaint();

        let rem_size = self.rem_size();
        let scale_factor = self.scale_factor();
        let scope = self
            .element_id_stack
            .hash()
            .mix_depth(self.rendered_frame.records.depth());
        let layout_engine = self.layout_engine.as_mut().unwrap();
        let scopes_before = layout_engine.requested_scope_count();
        let id = layout_engine.request_keyed_measure(
            scope,
            style.into(),
            rem_size,
            scale_factor,
            key,
            reuse,
            measure,
        );
        if layout_engine.requested_scope_count() > scopes_before {
            self.rendered_frame.records.push_layout_scope(scope);
        }
        id
    }

    /// Like [`Self::request_keyed_measure`], with default layout style (`Style::default()`)
    /// and a classified reuse check.
    pub(crate) fn request_default_measure<K, F>(
        &mut self,
        key: K,
        reuse: fn(&mut K, &mut K) -> crate::taffy::MeasureReuse,
        measure: F,
    ) -> LayoutId
    where
        K: 'static,
        F: FnMut(
                &K,
                Size<Option<Pixels>>,
                Size<AvailableSpace>,
                bool,
                &mut Window,
                &mut App,
            ) -> LeafMeasurement
            + 'static,
    {
        self.invalidator.debug_assert_prepaint();

        let rem_size = self.rem_size();
        let scale_factor = self.scale_factor();
        let scope = self
            .element_id_stack
            .hash()
            .mix_depth(self.rendered_frame.records.depth());
        let layout_engine = self.layout_engine.as_mut().unwrap();
        let scopes_before = layout_engine.requested_scope_count();
        let id = layout_engine.request_default_measure(
            scope,
            rem_size,
            scale_factor,
            key,
            reuse,
            measure,
        );
        if layout_engine.requested_scope_count() > scopes_before {
            self.rendered_frame.records.push_layout_scope(scope);
        }
        id
    }

    pub(crate) fn with_layout_measure_key_mut<K, F, R>(
        &mut self,
        id: LayoutId,
        f: impl FnOnce(&mut K) -> R,
    ) -> Option<R>
    where
        K: 'static,
        F: FnMut(
                &K,
                Size<Option<Pixels>>,
                Size<AvailableSpace>,
                bool,
                &mut Window,
                &mut App,
            ) -> LeafMeasurement
            + 'static,
    {
        self.layout_engine
            .as_mut()?
            .with_measure_key_mut::<K, F, R>(id, f)
    }

    /// Drops the layout nodes kept from earlier frames, so the next frame builds its
    /// layout tree from scratch.
    #[cfg(test)]
    pub(crate) fn clear_layout_cache(&mut self) {
        self.layout_engine.as_mut().unwrap().clear_layout_cache();
    }

    #[cfg(test)]
    pub(crate) fn layout_node_count(&self) -> usize {
        self.layout_engine.as_ref().unwrap().node_count()
    }

    #[cfg(test)]
    pub(crate) fn layout_node_capacity(&self) -> usize {
        self.layout_engine.as_ref().unwrap().node_capacity()
    }

    #[cfg(test)]
    pub(crate) fn layout_aux_allocated_bytes(&self) -> usize {
        self.layout_engine.as_ref().unwrap().aux_allocated_bytes()
    }

    /// Compute the layout for the given id within the given available space.
    /// This method is called for its side effect, typically by the framework prior to painting.
    /// After calling it, you can request the bounds of the given layout node id or any descendant.
    ///
    /// This method should only be called as part of the prepaint phase of element drawing.
    pub fn compute_layout(
        &mut self,
        layout_id: LayoutId,
        available_space: Size<AvailableSpace>,
        cx: &mut App,
    ) {
        self.invalidator.debug_assert_prepaint();

        let mut layout_engine = self.layout_engine.take().unwrap();
        layout_engine.compute_layout(layout_id, available_space, self, cx);
        self.layout_engine = Some(layout_engine);
    }

    pub(crate) fn element_is_hidden(&self) -> bool {
        let layout_id = self
            .prepaint_layout_id
            .expect("element visibility requires prepaint");
        self.layout_is_hidden(layout_id)
    }

    pub(crate) fn element_padding(&mut self) -> Edges<Pixels> {
        let layout_id = self
            .prepaint_layout_id
            .expect("element padding requires prepaint");
        let scale_factor = self.scale_factor();
        self.layout_engine
            .as_mut()
            .unwrap()
            .snapped_padding(layout_id, scale_factor)
    }

    pub(crate) fn element_border(&self) -> Edges<Pixels> {
        let layout_id = self
            .prepaint_layout_id
            .expect("element border requires prepaint");
        self.layout_engine
            .as_ref()
            .unwrap()
            .snapped_border(layout_id, self.scale_factor())
    }

    /// Границы содержимого и стороны, где вычисленный отступ отрицателен.
    pub(crate) fn element_content_layout(&mut self) -> (Bounds<Pixels>, Edges<bool>) {
        let layout_id = self
            .prepaint_layout_id
            .expect("границы содержимого доступны во время prepaint");
        let scale_factor = self.scale_factor();
        let (mut bounds, negative_padding) = self
            .layout_engine
            .as_mut()
            .unwrap()
            .content_layout(layout_id, scale_factor);
        bounds.origin += self.pixel_snap_point(self.element_offset());
        (bounds, negative_padding)
    }

    pub(crate) fn element_scrollbar_gutter(&self) -> Size<Pixels> {
        let layout_id = self
            .prepaint_layout_id
            .expect("element scrollbar gutter requires prepaint");
        self.layout_engine
            .as_ref()
            .unwrap()
            .scrollbar_gutter(layout_id, self.scale_factor())
    }

    pub(crate) fn layout_is_hidden(&self, layout_id: LayoutId) -> bool {
        self.invalidator.debug_assert_prepaint();
        self.layout_engine
            .as_ref()
            .expect("движок раскладки доступен во время prepaint")
            .layout_is_hidden(layout_id)
    }

    /// How far the margins of a laid out element reach past its bottom right corner.
    pub(crate) fn layout_end_margin(&mut self, layout_id: LayoutId) -> Size<Pixels> {
        self.invalidator.debug_assert_prepaint();
        let scale_factor = self.scale_factor();
        self.layout_engine
            .as_mut()
            .unwrap()
            .snapped_end_margin(layout_id, scale_factor)
    }

    /// Obtain the bounds computed for the given LayoutId relative to the window. This method will usually be invoked by
    /// GPUI itself automatically in order to pass your element its `Bounds` automatically.
    ///
    /// This method should only be called as part of element drawing.
    pub fn layout_bounds(&mut self, layout_id: LayoutId) -> Bounds<Pixels> {
        self.invalidator.debug_assert_prepaint();

        let scale_factor = self.scale_factor();
        let mut bounds = self
            .layout_engine
            .as_mut()
            .unwrap()
            .layout_bounds(layout_id, scale_factor)
            .map(Into::into);
        if !self.element_offset_stack.is_empty() {
            let snapped_offset = self.pixel_snap_point(self.element_offset());
            bounds.origin += snapped_offset;
        }
        bounds
    }

    /// The space that an element laid out as a root takes up, including its margins.
    pub(crate) fn layout_root_size(&self, layout_id: LayoutId) -> Size<Pixels> {
        self.invalidator.debug_assert_prepaint();
        self.layout_engine
            .as_ref()
            .unwrap()
            .snapped_root_size(layout_id, self.scale_factor())
    }

    /// This method should be called during `prepaint`. You can use
    /// the returned [Hitbox] during `paint` or in an event handler
    /// to determine whether the inserted hitbox was the topmost.
    ///
    /// This method should only be called as part of the prepaint phase of element drawing.
    pub fn insert_hitbox(&mut self, bounds: Bounds<Pixels>, behavior: HitboxBehavior) -> Hitbox {
        self.insert_recorded_hitbox(bounds, self.content_clip(), behavior)
            .public_hitbox()
    }

    pub(crate) fn insert_recorded_hitbox(
        &mut self,
        bounds: Bounds<Pixels>,
        clip: ClipBounds,
        behavior: HitboxBehavior,
    ) -> RecordedHitbox {
        self.invalidator.debug_assert_prepaint();

        let id = self.next_hitbox_id;
        let id = id.with_path(self.element_id_stack.hash());
        self.next_hitbox_id = self.next_hitbox_id.next();
        let hitbox = RecordedHitbox {
            id,
            bounds,
            clip,
            behavior,
        };
        self.rendered_frame.records.current().hitboxes.push(hitbox);
        hitbox
    }

    /// Inserts a hitbox between the content of a scroll container and what is in front of the
    /// container, because a row can block the pointer just like an element that covers the row.
    pub(crate) fn end_scrolled_content(&mut self, bounds: Bounds<Pixels>) {
        self.insert_hitbox(bounds, HitboxBehavior::Normal);
    }

    /// Registers an existing hitbox as a control area of the platform window.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn insert_window_control_hitbox(&mut self, area: WindowControlArea, hitbox_id: HitboxId) {
        self.invalidator.debug_assert_paint();
        self.rendered_frame
            .records
            .push_window_control_hitbox(area, hitbox_id);
    }

    /// Prepaints an element and returns its dispatch node. An element that doesn't need one of
    /// its own shares the node of its closest ancestor that has one.
    #[inline]
    pub(crate) fn prepaint_dispatch_node<R>(
        &mut self,
        layout_id: LayoutId,
        needs_node: bool,
        prepaint: impl FnOnce(&mut Self) -> R,
    ) -> (DispatchNodeId, R) {
        let tree = &mut self.rendered_frame.dispatch_tree;
        let nodes = &mut self.rendered_frame.records.current().dispatch_nodes;
        // Reusing a record moves its first node to another parent, so that one can't be shared.
        let shared_node = if needs_node || nodes.is_empty() {
            None
        } else {
            tree.active_node_id()
        };
        let node_id = shared_node.unwrap_or_else(|| {
            let node_id = tree.push_node();
            nodes.push(node_id);
            node_id
        });
        let parent = self.prepaint_layout_id.replace(layout_id);
        let result = prepaint(self);
        self.prepaint_layout_id = parent;
        if shared_node.is_none() {
            self.rendered_frame.dispatch_tree.pop_node();
        }
        (node_id, result)
    }

    #[inline]
    pub(crate) fn paint_dispatch_node(
        &mut self,
        node_id: DispatchNodeId,
        paint: impl FnOnce(&mut Self),
    ) {
        self.rendered_frame.dispatch_tree.set_active_node(node_id);
        paint(self);
    }

    #[inline]
    pub(crate) fn prepaint_and_find_focus(
        &mut self,
        cx: &mut App,
        prepaint: impl FnOnce(&mut Self, &mut App),
    ) -> Option<FocusHandle> {
        let focus_assigned = self.rendered_frame.focus.is_some();
        prepaint(self, cx);
        if focus_assigned {
            return None;
        }
        cx.focus_handle_for_id(self.rendered_frame.focus?)
    }

    /// Sets the key context for the current element. This context will be used to translate
    /// keybindings into actions.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn set_key_context(&mut self, context: KeyContext) {
        self.invalidator.debug_assert_paint();
        self.rendered_frame.dispatch_tree.set_key_context(context);
    }

    /// Sets the focus handle for the current element. This handle will be used to manage focus state
    /// and keyboard event dispatch for the element.
    ///
    /// This method should only be called as part of the prepaint phase of element drawing.
    pub fn set_focus_handle(&mut self, focus_handle: &FocusHandle, _: &App) {
        self.invalidator.debug_assert_prepaint();
        if focus_handle.is_focused(self) {
            self.rendered_frame.focus = Some(focus_handle.id);
            self.found_focused_element();
        }
        self.rendered_frame
            .dispatch_tree
            .set_focus_id(focus_handle.id);
    }

    /// Sets the view id for the current element, which will be used to manage view caching.
    ///
    /// This method should only be called as part of element prepaint. We plan on removing this
    /// method eventually when we solve some issues that require us to construct editor elements
    /// directly instead of always using editors via views.
    pub fn set_view_id(&mut self, view_id: EntityId) {
        self.invalidator.debug_assert_prepaint();
        self.rendered_frame.dispatch_tree.set_view_id(view_id);
    }

    /// Get the entity ID for the currently rendering view
    pub fn current_view(&self) -> EntityId {
        self.invalidator.debug_assert_paint_or_prepaint();
        self.rendered_entity_stack.last().copied().unwrap()
    }

    #[inline]
    pub(crate) fn with_rendered_view<R>(
        &mut self,
        id: EntityId,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.rendered_entity_stack.push(id);
        let result = f(self);
        self.rendered_entity_stack.pop();
        result
    }

    pub(crate) fn resolve_image_cache(
        &self,
        explicit: Option<&AnyImageCache>,
    ) -> Option<AnyImageCache> {
        explicit.or_else(|| self.image_cache_stack.last()).cloned()
    }

    #[cfg(debug_assertions)]
    pub(crate) fn record_a11y_view_type(&mut self, view_id: EntityId, name: &'static str) {
        self.a11y.view_type_names.insert(view_id, name);
    }

    #[cfg(feature = "profiler")]
    #[inline]
    pub(crate) fn begin_view_profile(&mut self) -> Instant {
        self.window_profiler.begin_view()
    }

    #[cfg(feature = "profiler")]
    #[inline]
    pub(crate) fn end_view_profile(
        &mut self,
        start: Instant,
        name: &'static str,
        phase: profiler::ViewPhase,
    ) {
        self.window_profiler.end_view(start, name, phase);
    }

    /// Executes the provided function with the specified image cache.
    pub fn with_image_cache<F, R>(&mut self, image_cache: Option<AnyImageCache>, f: F) -> R
    where
        F: FnOnce(&mut Self) -> R,
    {
        if let Some(image_cache) = image_cache {
            self.image_cache_stack.push(image_cache);
            let result = f(self);
            self.image_cache_stack.pop();
            result
        } else {
            f(self)
        }
    }

    /// Sets an input handler, such as [`ElementInputHandler`][element_input_handler], which interfaces with the
    /// platform to receive textual input with proper integration with concerns such
    /// as IME interactions. This handler will be active for the upcoming frame until the following frame is
    /// rendered.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    ///
    /// [element_input_handler]: crate::ElementInputHandler
    pub fn handle_input(
        &mut self,
        focus_handle: &FocusHandle,
        input_handler: impl InputHandler,
        cx: &App,
    ) {
        self.invalidator.debug_assert_paint();

        if focus_handle.is_focused(self) {
            let cx = self.to_async(cx);
            self.rendered_frame.records.push_input_handler(
                PlatformInputHandler::new(cx, Box::new(input_handler)).with_focus(focus_handle.id),
            );
        }
    }

    /// Notifies native text services that the focused component's text changed.
    ///
    /// Text components should call this after application-driven edits, in addition
    /// to notifying GPUI to redraw. Unfocused or unregistered components are ignored.
    pub fn notify_text_input_changed(&self, focus_handle: &FocusHandle) {
        if self.focused_text_input == Some(focus_handle.id) && focus_handle.is_focused(self) {
            self.platform_window
                .text_input_state_changed(TextInputStateChange::ContentChanged);
        }
    }

    /// Notifies native text services that the focused component's selection changed.
    ///
    /// Text components should call this after application-driven selection changes,
    /// in addition to notifying GPUI to redraw.
    pub fn notify_text_selection_changed(&self, focus_handle: &FocusHandle) {
        if self.focused_text_input == Some(focus_handle.id) && focus_handle.is_focused(self) {
            self.platform_window
                .text_input_state_changed(TextInputStateChange::SelectionChanged);
        }
    }

    fn update_input_handler(&mut self, cx: &mut App) {
        let focused_text_input = match self.rendered_frame.records.take_input_handler() {
            Some(CheckoutSlot::Present(mut handler)) => {
                let accepts_text_input = handler.accepts_text_input(self, cx);
                self.platform_window.set_input_handler(handler);
                self.focus.filter(|_| accepts_text_input)
            }
            Some(CheckoutSlot::CheckedOut) => return,
            None => {
                self.platform_window.callbacks().input_handler.clear();
                None
            }
        };
        self.apply_text_input_configuration(cx);
        let previous = mem::replace(&mut self.focused_text_input, focused_text_input);
        if previous.is_some() != focused_text_input.is_some() {
            self.platform_window
                .text_input_state_changed(if focused_text_input.is_some() {
                    TextInputStateChange::FocusGained
                } else {
                    TextInputStateChange::FocusLost
                });
        }
    }

    /// Forwards the focused input handler's [`TextInputConfiguration`] to the
    /// platform window when it differs from the last forwarded value. With no
    /// input handler the default configuration applies, so a field's
    /// preferences don't outlive its focus.
    fn apply_text_input_configuration(&mut self, cx: &mut App) {
        let configuration = match self.platform_window.take_input_handler() {
            Some(mut input_handler) => {
                let configuration = input_handler.text_input_configuration(self, cx);
                self.platform_window.set_input_handler(input_handler);
                configuration
            }
            None => TextInputConfiguration::default(),
        };
        if self.last_text_input_configuration.as_ref() != Some(&configuration) {
            self.platform_window
                .set_text_input_configuration(configuration.clone());
            self.last_text_input_configuration = Some(configuration);
        }
    }

    /// Register a mouse event listener on the window for the next frame. The type of event
    /// is determined by the first parameter of the given listener. When the next frame is rendered
    /// the listener will be cleared.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn on_mouse_event<Event: MouseEvent>(
        &mut self,
        mut listener: impl FnMut(&Event, DispatchPhase, &mut Window, &mut App) + 'static,
    ) {
        self.on_any_mouse_event(
            move |event: &dyn Any, phase: DispatchPhase, window: &mut Window, cx: &mut App| {
                if let Some(event) = event.downcast_ref() {
                    listener(event, phase, window, cx)
                }
            },
        );
    }

    pub(crate) fn on_any_mouse_event(
        &mut self,
        listener: impl FnMut(&dyn Any, DispatchPhase, &mut Window, &mut App) + 'static,
    ) {
        self.invalidator.debug_assert_paint();

        self.rendered_frame
            .records
            .current()
            .mouse_listeners
            .push(AnyMouseListener::Window(Box::new(listener)));
    }

    pub(crate) fn on_hover_input(&mut self, listener: impl Fn(&mut Window, &mut App) + 'static) {
        self.on_any_mouse_event(move |event, phase, window, cx| {
            if phase == DispatchPhase::Capture
                && (event.is::<MouseMoveEvent>()
                    || event
                        .downcast_ref::<crate::ScrollEvent>()
                        .is_some_and(|scroll| scroll.source == crate::ScrollSource::Pointer))
            {
                listener(window, cx);
            }
        });
    }

    pub(crate) fn on_element_mouse_events(
        &mut self,
        hitbox: &Hitbox,
        mut listeners: impl Iterator<Item = Box<ElementMouseListener>>,
    ) {
        self.invalidator.debug_assert_paint();
        let Some(first) = listeners.next() else {
            return;
        };
        // A custom element can supply or adjust its own hitbox for paint.
        let clip = first
            .hitbox
            .filter(|record| record.id == hitbox.id)
            .or_else(|| self.rendered_frame.records.find_recorded_hitbox(hitbox.id))
            .filter(|record| record.clip.content_mask() == hitbox.content_mask)
            .map_or_else(|| hitbox.content_mask.bounds.into(), |record| record.clip);
        let hitbox = RecordedHitbox {
            id: hitbox.id,
            bounds: hitbox.bounds,
            clip,
            behavior: hitbox.behavior,
        };
        let frame = self.rendered_frame.records.current();
        for mut listener in std::iter::once(first).chain(listeners) {
            listener.hitbox = Some(hitbox);
            frame
                .mouse_listeners
                .push(AnyMouseListener::Element(listener));
        }
    }

    /// Register a key event listener on this node for the next frame. The type of event
    /// is determined by the first parameter of the given listener. When the next frame is rendered
    /// the listener will be cleared.
    ///
    /// This is a fairly low-level method, so prefer using event handlers on elements unless you have
    /// a specific need to register a listener yourself.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn on_key_event<Event: KeyEvent>(
        &mut self,
        listener: impl Fn(&Event, DispatchPhase, &mut Window, &mut App) + 'static,
    ) {
        self.invalidator.debug_assert_paint();

        self.rendered_frame.dispatch_tree.on_key_event(Rc::new(
            move |event: &dyn Any, phase, window: &mut Window, cx: &mut App| {
                if let Some(event) = event.downcast_ref::<Event>() {
                    listener(event, phase, window, cx)
                }
            },
        ));
    }

    /// Register a modifiers changed event listener on the window for the next frame.
    ///
    /// This is a fairly low-level method, so prefer using event handlers on elements unless you have
    /// a specific need to register a global listener.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn on_modifiers_changed(
        &mut self,
        listener: impl Fn(&ModifiersChangedEvent, &mut Window, &mut App) + 'static,
    ) {
        self.invalidator.debug_assert_paint();

        self.rendered_frame
            .dispatch_tree
            .on_modifiers_changed(Rc::new(
                move |event: &ModifiersChangedEvent, window: &mut Window, cx: &mut App| {
                    listener(event, window, cx)
                },
            ));
    }

    fn reset_cursor_style(&self, cx: &mut App) {
        // The web cursor is set on the page body, so a focused page also changes it off the canvas.
        if self.is_window_hovered() || (cfg!(target_family = "wasm") && self.is_window_active()) {
            // A drag can start before the next paint records its cursor in the frame.
            let style = cx
                .active_drag_cursor_style()
                .or_else(|| self.rendered_frame.cursor_style(self))
                .unwrap_or(CursorStyle::Arrow);
            cx.platform.set_cursor_style(style);
        }
    }

    /// Dispatch a given keystroke as though the user had typed it.
    /// You can create a keystroke with Keystroke::parse("").
    pub fn dispatch_keystroke(&mut self, keystroke: Keystroke, cx: &mut App) -> bool {
        let keystroke = keystroke.with_simulated_ime();
        let result = self.dispatch_event(
            PlatformInput::KeyDown(KeyDownEvent {
                keystroke: keystroke.clone(),
                is_held: false,
                prefer_character_input: false,
            }),
            cx,
        );
        if !result.propagate {
            return true;
        }

        keystroke
            .key_char
            .as_deref()
            .is_some_and(|input| self.dispatch_key_char(input, cx))
    }

    fn dispatch_key_char(&mut self, input: &str, cx: &mut App) -> bool {
        let Some(mut input_handler) = self.platform_window.take_input_handler() else {
            return false;
        };
        // A handler can stop accepting text while a multi-key binding is pending.
        let accepts = input_handler.accepts_text_input(self, cx);
        if accepts {
            input_handler.dispatch_input(input, self, cx);
        }
        self.platform_window.set_input_handler(input_handler);
        accepts
    }

    /// Return a key binding string for an action, to display in the UI. Uses the highest precedence
    /// binding for the action (last binding added to the keymap).
    pub fn keystroke_text_for(&self, action: &dyn Action, cx: &App) -> String {
        self.highest_precedence_binding_for_action(action)
            .map(|binding| {
                binding
                    .keystrokes()
                    .iter()
                    .map(|keystroke| keystroke.display(cx.platform_info().os).to_string())
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .unwrap_or_else(|| action.name().to_string())
    }

    /// Drops what the source of an external drag has delivered.
    fn drop_delivered<T: Render + Clone>(
        &mut self,
        position: Point<Pixels>,
        value: T,
        cx: &mut App,
    ) -> PlatformInput {
        cx.activate(true);
        self.mouse_position = position;
        cx.abandon_undelivered_drag();
        let is_free = !cx.has_active_drag();
        if is_free {
            cx.enter_platform_file_drag(self.handle.window_id(), position, value);
        }
        if is_free && cx.is_external_drag::<T>() {
            PlatformInput::MouseUp(MouseUpEvent {
                button: MouseButton::Left,
                position,
                modifiers: Modifiers::default(),
                click_count: 1,
            })
        } else {
            // Another drag began before the source delivered it.
            PlatformInput::FileDrop(FileDropEvent::Exited)
        }
    }

    /// Dispatch a mouse, keyboard, or touch event on the window.
    #[profiling::function]
    pub fn dispatch_event(&mut self, event: PlatformInput, cx: &mut App) -> DispatchEventResult {
        #[cfg(feature = "profiler")]
        self.window_profiler.begin_input(event.kind_name());
        // A listener can dispatch another event, which must not change how this one goes on.
        let (outer_propagates, outer_default_prevented) =
            (cx.is_propagating(), self.default_prevented);
        let update_count_before = self.invalidator.update_count();
        // A wheel, a trackpad or a mouse press takes over from a touch fling. Scrolls with a
        // touch source are the fling's own steps, forwarded by a listener.
        if matches!(
            event,
            PlatformInput::Scroll(crate::ScrollEvent {
                source: crate::ScrollSource::Pointer,
                ..
            }) | PlatformInput::MouseDown(_)
        ) && let Some(scroll_end) = self.touch_gestures.end_momentum()
        {
            self.dispatch_recognized_touch_gesture(scroll_end, cx);
        }
        // Track input modality for focus-visible styling and hover suppression.
        // Hover is suppressed during keyboard modality so that keyboard navigation
        // doesn't show hover highlights on the item under the mouse cursor.
        let old_modality = self.last_input_modality;
        self.last_input_modality = match &event {
            PlatformInput::KeyDown(_) => InputModality::Keyboard,
            // A key pressed or repeating while a mouse button is down must not make the release
            // find nothing hovered, which would drop the click.
            PlatformInput::MouseMove(_)
            | PlatformInput::MouseDown(_)
            | PlatformInput::MouseUp(_) => InputModality::Mouse,
            // The platform reports a file dragged in from another application through these
            // events instead of mouse events, so without this a drop after a key press would
            // find nothing hovered.
            PlatformInput::FileDrop(
                FileDropEvent::Entered { .. }
                | FileDropEvent::ContentEntered { .. }
                | FileDropEvent::Pending { .. }
                | FileDropEvent::Submit { .. }
                | FileDropEvent::ContentSubmit { .. }
                | FileDropEvent::PromiseEntered { .. }
                | FileDropEvent::PromiseSubmit { .. },
            ) => InputModality::Mouse,
            PlatformInput::Touch(_) => InputModality::Touch,
            PlatformInput::KeyUp(_)
            | PlatformInput::ModifiersChanged(_)
            | PlatformInput::MousePressure(_)
            | PlatformInput::MouseExited(_)
            | PlatformInput::Scroll(_)
            | PlatformInput::Pinch(_)
            | PlatformInput::LongPress(_)
            | PlatformInput::TouchDrag(_)
            | PlatformInput::BackGesture(_)
            | PlatformInput::FileDrop(FileDropEvent::Exited | FileDropEvent::Ended) => {
                self.last_input_modality
            }
        };
        if self.last_input_modality != old_modality {
            // A press or a file drag can hover something that no mouse move has reached.
            if matches!(
                event,
                PlatformInput::KeyDown(_) | PlatformInput::MouseMove(_)
            ) {
                self.refresh_hover_readers(old_modality, cx);
            } else {
                self.refresh();
            }
        }

        cx.propagate();
        // Handlers may set this to true by calling `prevent_default`.
        self.default_prevented = false;

        // macOS also reports an exit after a drop, when the pointer is still in the window.
        let file_drag_left =
            matches!(event, PlatformInput::FileDrop(FileDropEvent::Exited)) && cx.has_active_drag();

        if matches!(
            event,
            PlatformInput::MouseDown(_) | PlatformInput::MouseUp(_)
        ) && cx.abandon_undelivered_drag()
        {
            self.refresh();
        }

        let event = match event {
            // Track the mouse position with our own state, since accessing the platform
            // API for the mouse position can only occur on the main thread.
            PlatformInput::MouseMove(mouse_move) => {
                self.mouse_position = mouse_move.position;
                self.modifiers = mouse_move.modifiers;
                // The window missed the release, for example because the window manager took over the
                // pointer to move the window. Drawing drops the presses of buttons that are up.
                if mouse_move.pressed_button.is_none() {
                    cx.cancel_local_drag(self);
                    self.forget_pressed_buttons();
                }
                PlatformInput::MouseMove(mouse_move)
            }
            PlatformInput::MouseDown(mouse_down) => {
                self.mouse_position = mouse_down.position;
                self.modifiers = mouse_down.modifiers;
                // Новое нажатие заменяет предыдущее, даже если его отпускание не дошло.
                self.button_press_sequence = self.button_press_sequence.wrapping_add(1);
                if self
                    .pressed_buttons
                    .insert(mouse_down.button, self.button_press_sequence)
                    .is_some()
                {
                    self.refresh();
                }
                PlatformInput::MouseDown(mouse_down)
            }
            PlatformInput::MouseUp(mouse_up) => {
                self.mouse_position = mouse_up.position;
                self.modifiers = mouse_up.modifiers;
                PlatformInput::MouseUp(mouse_up)
            }
            PlatformInput::MousePressure(pressure) => {
                self.mouse_position = pressure.position;
                self.modifiers = pressure.modifiers;
                PlatformInput::MousePressure(pressure)
            }
            PlatformInput::MouseExited(mouse_exited) => {
                self.modifiers = mouse_exited.modifiers;
                PlatformInput::MouseExited(mouse_exited)
            }
            PlatformInput::ModifiersChanged(modifiers_changed) => {
                if self.capslock != modifiers_changed.capslock {
                    self.pending_modifier.reset(modifiers_changed.modifiers);
                }
                self.modifiers = modifiers_changed.modifiers;
                self.capslock = modifiers_changed.capslock;
                PlatformInput::ModifiersChanged(modifiers_changed)
            }
            PlatformInput::Scroll(scroll_wheel) => {
                self.mouse_position = scroll_wheel.position;
                self.modifiers = scroll_wheel.modifiers;
                PlatformInput::Scroll(scroll_wheel)
            }
            PlatformInput::Pinch(pinch) => {
                self.mouse_position = pinch.position;
                self.modifiers = pinch.modifiers;
                PlatformInput::Pinch(pinch)
            }
            // Translate dragging and dropping of external files from the operating system
            // to internal drag and drop events.
            PlatformInput::FileDrop(file_drop) => match file_drop {
                FileDropEvent::Entered { position, paths } => {
                    self.mouse_position = position;
                    cx.enter_platform_file_drag(self.handle.window_id(), position, paths);
                    PlatformInput::MouseMove(MouseMoveEvent {
                        position,
                        pressed_button: Some(MouseButton::Left),
                        modifiers: Modifiers::default(),
                    })
                }
                FileDropEvent::ContentEntered { position, kinds } => {
                    self.mouse_position = position;
                    let content = ExternalContent { kinds, item: None };
                    cx.enter_undelivered_drag(self.handle.window_id(), position, content);
                    PlatformInput::MouseMove(MouseMoveEvent {
                        position,
                        pressed_button: Some(MouseButton::Left),
                        modifiers: Modifiers::default(),
                    })
                }
                FileDropEvent::PromiseEntered { position, paths } => {
                    self.mouse_position = position;
                    cx.enter_undelivered_drag(self.handle.window_id(), position, paths);
                    PlatformInput::MouseMove(MouseMoveEvent {
                        position,
                        pressed_button: Some(MouseButton::Left),
                        modifiers: Modifiers::default(),
                    })
                }
                FileDropEvent::Pending { position } => {
                    self.mouse_position = position;
                    PlatformInput::MouseMove(MouseMoveEvent {
                        position,
                        pressed_button: Some(MouseButton::Left),
                        modifiers: Modifiers::default(),
                    })
                }
                FileDropEvent::Submit { position } => {
                    cx.activate(true);
                    self.mouse_position = position;
                    PlatformInput::MouseUp(MouseUpEvent {
                        button: MouseButton::Left,
                        position,
                        modifiers: Modifiers::default(),
                        click_count: 1,
                    })
                }
                FileDropEvent::ContentSubmit { position, item } => {
                    let has =
                        |is_kind: fn(&ClipboardEntry) -> bool| item.entries().iter().any(is_kind);
                    let kinds = ExternalContentKinds {
                        image: has(|entry| matches!(entry, ClipboardEntry::Image(_))),
                        text: has(|entry| matches!(entry, ClipboardEntry::String(_))),
                    };
                    let item = Some(item);
                    self.drop_delivered(position, ExternalContent { kinds, item }, cx)
                }
                FileDropEvent::PromiseSubmit { position, paths } => {
                    self.drop_delivered(position, paths, cx)
                }
                FileDropEvent::Exited => {
                    cx.exit_platform_file_drag(self.handle.window_id());
                    self.refresh();
                    PlatformInput::FileDrop(FileDropEvent::Exited)
                }
                FileDropEvent::Ended => {
                    cx.end_platform_drag(self.handle.window_id());
                    self.refresh();
                    PlatformInput::FileDrop(FileDropEvent::Ended)
                }
            },
            PlatformInput::LongPress(long_press) => {
                self.mouse_position = if long_press.phase == crate::TouchPhase::Started {
                    long_press.start_position
                } else {
                    long_press.position
                };
                if long_press.phase == crate::TouchPhase::Started {
                    self.finish_long_press();
                }
                PlatformInput::LongPress(long_press)
            }
            PlatformInput::TouchDrag(touch_drag) => {
                self.mouse_position = touch_drag.start_position;
                PlatformInput::TouchDrag(touch_drag)
            }
            PlatformInput::BackGesture(back) => {
                self.mouse_position = back.start_position;
                PlatformInput::BackGesture(back)
            }
            PlatformInput::Touch(_) | PlatformInput::KeyDown(_) | PlatformInput::KeyUp(_) => event,
        };

        self.pending_modifier.saw_other_input |= match &event {
            PlatformInput::MouseMove(event) => event.pressed_button.is_some(),
            PlatformInput::MouseDown(_)
            | PlatformInput::MouseUp(_)
            | PlatformInput::MousePressure(_)
            | PlatformInput::Scroll(_)
            | PlatformInput::Pinch(_)
            | PlatformInput::Touch(_)
            | PlatformInput::LongPress(_)
            | PlatformInput::TouchDrag(_)
            | PlatformInput::BackGesture(_)
            | PlatformInput::KeyDown(_) => true,
            PlatformInput::KeyUp(event) => !event.keystroke.is_modifier_key(),
            PlatformInput::MouseExited(_)
            | PlatformInput::FileDrop(_)
            | PlatformInput::ModifiersChanged(_) => false,
        };

        if matches!(&event, PlatformInput::MouseUp(_)) {
            self.mouse_press_generation = self.mouse_press_generation.wrapping_add(1);
        }
        if let Some(any_mouse_event) = event.mouse_event() {
            self.dispatch_mouse_event(any_mouse_event, cx);
        } else if let Some(any_key_event) = event.keyboard_event() {
            self.dispatch_key_event(any_key_event, cx);
        } else if let Some(touch_event) = event.touch_event() {
            self.dispatch_touch_event(touch_event, cx);
        }
        // Runs after the listeners, which check whether they were hovered.
        if file_drag_left {
            self.pointer_left = true;
        }

        // A release of a button that was never pressed is a held button's release under another
        // name, so no press can still be held afterwards.
        if let PlatformInput::MouseUp(mouse_up) = &event
            && self.pressed_buttons.remove(&mouse_up.button).is_none()
        {
            self.pressed_buttons.clear();
            self.secondary_drag_buttons.clear();
        }
        if let PlatformInput::LongPress(long_press) = &event {
            match long_press.phase {
                crate::TouchPhase::Started if !self.default_prevented => {
                    self.long_press_capture = None;
                }
                crate::TouchPhase::Ended | crate::TouchPhase::Cancelled => {
                    self.finish_long_press();
                }
                crate::TouchPhase::Started | crate::TouchPhase::Moved => {}
            }
        }

        // Must run after the move is dispatched: the platform owns the gesture afterwards, so this
        // is the last chance for drag listeners to see the pointer leave and reset their state.
        self.promote_external_drag_to_platform(&event, cx);

        let caused_invalidation = self.invalidator.update_count() > update_count_before;
        if caused_invalidation {
            self.input_rate_tracker
                .borrow_mut()
                .record_input(cx.background_executor().now());
        }
        #[cfg(feature = "profiler")]
        self.window_profiler.end_input(caused_invalidation);

        let result = DispatchEventResult {
            propagate: cx.is_propagating(),
            default_prevented: self.default_prevented,
        };
        self.default_prevented = outer_default_prevented;
        if outer_propagates {
            cx.propagate();
        } else {
            cx.stop_propagation();
        }
        result
    }

    fn promote_external_drag_to_platform(&mut self, event: &PlatformInput, cx: &mut App) {
        let PlatformInput::MouseMove(mouse_move) = event else {
            return;
        };
        if mouse_move.pressed_button != Some(MouseButton::Left) {
            return;
        }
        if Bounds::new(Point::default(), self.viewport_size).contains(&mouse_move.position) {
            return;
        }
        if !self.platform_window.can_start_external_drag() {
            return;
        }
        cx.promote_active_drag(self, |window, payload| {
            window.platform_window.start_external_drag(payload)
        });
    }

    /// Whether recognized touch pans may use the platform's predicted touch
    /// positions ([`TouchEvent::predicted_position`]) to compensate for input
    /// latency. Defaults to true.
    pub fn touch_prediction_enabled(&self) -> bool {
        self.touch_prediction_enabled
    }

    /// Sets whether recognized touch pans may use the platform's predicted
    /// touch positions. Disabling drops [`TouchEvent::predicted_position`]
    /// before gesture recognition, so pans track only raw touch positions.
    pub fn set_touch_prediction_enabled(&mut self, enabled: bool) {
        self.touch_prediction_enabled = enabled;
    }

    /// Runs the portable gesture recognizer over a raw touch event and
    /// dispatches whatever it resolves (scroll steps, synthesized taps)
    /// through the ordinary mouse-event path.
    fn dispatch_touch_event(&mut self, event: &TouchEvent, cx: &mut App) {
        let mut event = event.clone();
        if !self.touch_prediction_enabled {
            event.predicted_position = None;
        }
        // Only a touch on the content that a fling moves catches it. Anywhere else it stops the
        // fling and can still tap.
        if event.phase == crate::TouchPhase::Started
            && !self.is_over_scrolled_content(event.position)
            && let Some(scroll_end) = self.touch_gestures.end_momentum()
        {
            self.dispatch_recognized_touch_gesture(scroll_end, cx);
        }
        let had_momentum = self.touch_gestures.has_momentum();
        let now = cx.background_executor().now();
        let recognized_gestures = self.touch_gestures.handle_event_at(&event, now);
        if event.phase == crate::TouchPhase::Started
            && let Some(touch_drag) = self.touch_gestures.offer_touch_drag(event.id)
        {
            self.dispatch_recognized_touch_gesture(touch_drag, cx);
        }
        if event.phase == crate::TouchPhase::Started
            && self.touch_gestures.pending_long_press(now).is_some()
        {
            self.finish_long_press();
        }
        let mut tapped = false;
        for gesture in recognized_gestures {
            tapped |= matches!(gesture, RecognizedTouchGesture::Tap { .. });
            self.dispatch_recognized_touch_gesture(gesture, cx);
        }
        if event.phase == crate::TouchPhase::Started {
            self.schedule_long_press_timer(cx);
        } else if self.touch_gestures.pending_long_press(now).is_none() {
            self.long_press_timer.take();
        }
        // The platform's touch-release handler may inspect the input handler
        // as soon as this dispatch returns (the web platform decides virtual
        // keyboard visibility there, inside the user gesture). Input handlers
        // are registered during draw, so draw now to make them reflect any
        // focus change the tap just caused.
        if tapped && self.invalidator.is_dirty() {
            self.draw(cx).clear(cx);
        }
        // A running fling already schedules its own ticks.
        if !had_momentum && self.touch_gestures.has_momentum() {
            self.schedule_touch_momentum_tick();
        }
    }

    /// Whether the scroll container that moved last is at `position`, with nothing in front of it
    /// that takes the pointer. Every position counts if a listener moved the content itself, or if
    /// the container has other bounds since then.
    fn is_over_scrolled_content(&self, position: Point<Pixels>) -> bool {
        let Some(scrolled_bounds) = self.scrolled_bounds else {
            return true;
        };
        let mut is_over = true;
        let mut is_covered = false;
        self.rendered_frame.records.hitboxes_rev(|hitbox| {
            if hitbox.behavior != HitboxBehavior::Normal {
                is_covered |= hitbox.contains(position);
            } else if hitbox.bounds == scrolled_bounds {
                is_over = !is_covered && hitbox.contains(position);
                return ControlFlow::Break(());
            }
            ControlFlow::Continue(())
        });
        is_over
    }

    fn dispatch_recognized_touch_gesture(&mut self, gesture: RecognizedTouchGesture, cx: &mut App) {
        match gesture {
            RecognizedTouchGesture::Scroll(mut scroll_wheel) => {
                if scroll_wheel.touch_phase == crate::TouchPhase::Started {
                    self.scrolled_bounds = None;
                }
                scroll_wheel.modifiers = self.modifiers;
                self.mouse_position = scroll_wheel.position;
                cx.propagate();
                self.default_prevented = false;
                self.dispatch_mouse_event(&scroll_wheel, cx);
            }
            RecognizedTouchGesture::Tap { mut down, mut up } => {
                self.mouse_position = up.position;
                down.modifiers = self.modifiers;
                up.modifiers = self.modifiers;
                cx.propagate();
                self.dispatch_mouse_event(&down, cx);
                cx.propagate();
                // The platform gets one result for the whole tap.
                let press_prevented = mem::replace(&mut self.default_prevented, false);
                self.dispatch_mouse_event(&up, cx);
                self.default_prevented |= press_prevented;
            }
            RecognizedTouchGesture::TouchDrag(touch_drag) => {
                self.mouse_position = touch_drag.start_position;
                cx.propagate();
                self.default_prevented = false;
                let started = touch_drag.phase == crate::TouchPhase::Started;
                self.dispatch_mouse_event(&touch_drag, cx);
                if started {
                    self.touch_gestures
                        .resolve_touch_drag(self.default_prevented);
                }
            }
            RecognizedTouchGesture::LongPress(long_press) => {
                self.mouse_position = if long_press.phase == crate::TouchPhase::Started {
                    long_press.start_position
                } else {
                    long_press.position
                };
                cx.propagate();
                self.default_prevented = false;
                let started = long_press.phase == crate::TouchPhase::Started;
                let ended = matches!(
                    long_press.phase,
                    crate::TouchPhase::Ended | crate::TouchPhase::Cancelled
                );
                self.dispatch_mouse_event(&long_press, cx);
                if started {
                    let claimed = self.default_prevented;
                    self.touch_gestures.resolve_long_press(claimed);
                    if !claimed {
                        self.long_press_capture = None;
                    }
                }
                if ended {
                    self.finish_long_press();
                }
            }
            RecognizedTouchGesture::Pinch {
                start_position,
                event: mut pinch,
            } => {
                self.mouse_position = start_position;
                pinch.modifiers = self.modifiers;
                cx.propagate();
                self.default_prevented = false;
                self.dispatch_mouse_event(&pinch, cx);
            }
        }
    }

    fn schedule_long_press_timer(&mut self, cx: &mut App) {
        self.long_press_timer.take();
        let now = cx.background_executor().now();
        let Some((touch_id, duration)) = self.touch_gestures.pending_long_press(now) else {
            return;
        };
        let timer = cx.background_executor().timer(duration);
        self.long_press_timer = Some(self.spawn(cx, async move |cx| {
            timer.await;
            cx.update(move |window, cx| {
                window.long_press_timer.take();
                if let Some(gesture) = window.touch_gestures.offer_long_press(touch_id) {
                    window.dispatch_recognized_touch_gesture(gesture, cx);
                }
            })
            .with_context(|| {
                format!(
                    "handling long-press timer for window {:?}",
                    cx.window_handle().window_id()
                )
            })
            .log_err();
        }));
    }

    fn schedule_touch_momentum_tick(&mut self) {
        // The tick of a fling that just ended may still be waiting for the frame.
        if !mem::replace(&mut self.steps_touch_momentum, true) {
            self.step_touch_momentum_on_next_frame();
        }
    }

    fn step_touch_momentum_on_next_frame(&mut self) {
        self.on_next_frame(|window, cx| {
            window.tick_touch_momentum(cx.background_executor().now(), cx);
            if window.touch_gestures.has_momentum() {
                window.step_touch_momentum_on_next_frame();
            } else {
                window.steps_touch_momentum = false;
            }
        });
    }

    /// Steps the fling to `now` and dispatches the step as a scroll. A fling
    /// whose steps move nothing ends after a few of them, see
    /// [`TouchGestureRecognizer::end_idle_momentum`].
    fn tick_touch_momentum(&mut self, now: Instant, cx: &mut App) {
        let Some(gesture) = self.touch_gestures.tick_momentum_at(now) else {
            return;
        };
        let told_before = self.touch_momentum_changes(cx);
        self.dispatch_recognized_touch_gesture(gesture, cx);
        let moved = self.touch_momentum_changes(cx) != told_before;
        if let Some(ended) = self.touch_gestures.end_idle_momentum(moved) {
            self.dispatch_recognized_touch_gesture(ended, cx);
        }
    }

    /// What tells that a momentum step changed something, as three counts:
    /// the window's invalidations, the frames it asked for and the changes the
    /// app was told of ([`App::changes_told`]). A step that moved content
    /// notifies its view or asks for a frame, and a scroll that moves nothing
    /// does neither. Each count only grows during a step, so a difference
    /// between two readings means something was told of a change.
    fn touch_momentum_changes(&self, cx: &App) -> [u64; 3] {
        [
            self.invalidator.update_count() as u64,
            self.next_frame_callbacks.borrow().len() as u64,
            cx.changes_told(),
        ]
    }

    fn dispatch_mouse_event(&mut self, event: &dyn Any, cx: &mut App) {
        // The press can move the focus or the caret, so type a waiting character before it.
        if event.is::<crate::MouseDownEvent>()
            && self.pending_input.as_ref().is_some_and(|pending| {
                let timeout = pending.timeout.as_ref();
                timeout.is_some_and(|timeout| !timeout.is_paused())
            })
        {
            let default_prevented = self.default_prevented;
            self.flush_pending_input(cx);
            // Listeners turn the pointer position into a caret with the last layout.
            if self.invalidator.is_dirty() {
                self.draw(cx).clear(cx);
            }
            self.default_prevented = default_prevented;
            cx.propagate();
        }

        self.rendered_frame
            .hit_test_into(self.mouse_position(), &mut self.mouse_hit_test);
        // Завершение переноса не означает, что указатель вернулся в окно.
        // Для Exited обработчикам ещё нужна последняя позиция над элементом.
        let drag_ended = matches!(
            event.downcast_ref::<FileDropEvent>(),
            Some(FileDropEvent::Ended)
        );
        if !drag_ended && mem::take(&mut self.pointer_left) {
            // Elements under the pointer notice a move themselves, but no other event.
            if event.is::<MouseMoveEvent>() {
                self.refresh_pointer_presence(cx);
            } else {
                self.refresh();
            }
        }

        #[cfg(any(feature = "inspector", debug_assertions))]
        if self.is_inspector_picking(cx) {
            self.reset_cursor_style(cx);
            self.handle_inspector_mouse_event(event, cx);
            // When inspector is picking, all other mouse handling is skipped.
            return;
        }

        // An exit says the pointer is no longer here, so it can't claim the drag preview.
        if !event.is::<FileDropEvent>() && !event.is::<crate::MouseExitEvent>() {
            cx.move_drag_pointer(self.handle.window_id());
        }

        if let Some(mouse_down) = event.downcast_ref::<crate::MouseDownEvent>() {
            self.secondary_drag_buttons
                .retain(|button| *button != mouse_down.button);
            // Drags use the left button, so pressing it again means that its release was lost.
            if cx.has_active_drag() && mouse_down.button != MouseButton::Left {
                self.secondary_drag_buttons.push(mouse_down.button);
            }
        }

        let dispatched_mouse_down = event
            .downcast_ref::<crate::MouseDownEvent>()
            .map(|mouse_down| mouse_down.button);
        let outer_dispatched_mouse_down =
            mem::replace(&mut self.dispatched_mouse_down, dispatched_mouse_down);

        let root = self.rendered_frame.records.root();
        let scroll_hit_test = self.follow_scroll_gesture(event, cx);
        // A listener of the event that is dispatched right now can send this one.
        let outer_scroll_hit_test = mem::replace(&mut self.scroll_hit_test, scroll_hit_test);
        self.locked_scroll_axis = None;

        let had_capture = self.captured_hitbox.is_some();

        // Capture phase, events bubble from back to front. Handlers for this phase are used for
        // special purposes, such as detecting events outside of a given Bounds.
        self.dispatch_mouse_listeners_capture(root, event, cx);
        let captured = !cx.is_propagating();

        // Bubble phase, where most normal handlers do their work.
        if cx.is_propagating() {
            self.dispatch_mouse_listeners_bubble(root, event, cx);
        }

        self.dispatched_mouse_down = outer_dispatched_mouse_down;

        if let Some(mouse_up) = event.downcast_ref::<MouseUpEvent>() {
            if self.releases_drag(mouse_up.button) {
                cx.finish_mouse_drag(self);
            }
            self.secondary_drag_buttons
                .retain(|button| *button != mouse_up.button);
        } else if event.is::<MouseMoveEvent>() && cx.has_active_drag() {
            // The preview is drawn outside the views, and drag-over styles notify theirs. A capture
            // listener that stopped the event may have kept it from them.
            if !self.drag_drawn || captured {
                self.refresh();
            } else if cx.draws_drag_preview() {
                self.mark_dirty();
            }
        }

        // An element that isn't painted has no mouse listeners to update its hoverable tooltip, so
        // draw again and let prepaint do it.
        if event.is::<MouseMoveEvent>()
            && self.tooltip_bounds.as_ref().is_some_and(|tooltip| {
                tooltip.bounds.contains(&self.mouse_position()) != tooltip.contains_mouse
            })
        {
            self.refresh();
        }

        // Runs after the listeners, which check whether they were hovered.
        if event.is::<crate::MouseExitEvent>() {
            self.pointer_left = true;
            self.refresh_pointer_presence(cx);
        }

        // Auto-release pointer capture on mouse up
        if let Some(mouse_up) = event.downcast_ref::<MouseUpEvent>()
            && !self.capture_button.is_some_and(|button| {
                button != mouse_up.button
                    && self.is_mouse_button_pressed(button)
                    && self.is_mouse_button_pressed(mouse_up.button)
            })
        {
            self.captured_hitbox = None;
        }

        self.scroll_hit_test = outer_scroll_hit_test;

        // Runs after the listeners so that a drag they start takes effect in this event. Resolving
        // the cursor any earlier would briefly select whatever is under the pointer instead.
        self.reset_cursor_style(cx);

        // The hitbox was hovered wherever the pointer was, and no mouse move reports the change.
        if had_capture && self.captured_hitbox.is_none() {
            self.refresh();
        }
    }

    fn dispatch_mouse_listeners_capture(
        &mut self,
        record_id: FrameRecordId,
        event: &dyn Any,
        cx: &mut App,
    ) {
        let Some((mut listeners, child_count)) =
            self.rendered_frame.records.take_mouse_listeners(record_id)
        else {
            return;
        };
        let mut start = 0;
        'dispatch: {
            for child_ix in 0..child_count {
                let Some(child) = self.rendered_frame.records.paint_child(record_id, child_ix)
                else {
                    break 'dispatch;
                };
                let end = (child.offset as usize).min(listeners.len());
                for listener in &mut listeners[start..end] {
                    listener.dispatch(event, DispatchPhase::Capture, self, cx);
                    if !cx.is_propagating() {
                        break 'dispatch;
                    }
                }
                start = end;
                self.dispatch_mouse_listeners_capture(child.record, event, cx);
                if !cx.is_propagating() {
                    break 'dispatch;
                }
            }
            for listener in &mut listeners[start..] {
                listener.dispatch(event, DispatchPhase::Capture, self, cx);
                if !cx.is_propagating() {
                    break;
                }
            }
        }
        self.rendered_frame
            .records
            .restore_mouse_listeners(record_id, listeners);
    }

    fn dispatch_mouse_listeners_bubble(
        &mut self,
        record_id: FrameRecordId,
        event: &dyn Any,
        cx: &mut App,
    ) {
        let Some((mut listeners, child_count)) =
            self.rendered_frame.records.take_mouse_listeners(record_id)
        else {
            return;
        };
        let mut end = listeners.len();
        'dispatch: {
            for child_ix in (0..child_count).rev() {
                let Some(child) = self.rendered_frame.records.paint_child(record_id, child_ix)
                else {
                    break 'dispatch;
                };
                let start = (child.offset as usize).min(end);
                for listener in listeners[start..end].iter_mut().rev() {
                    listener.dispatch(event, DispatchPhase::Bubble, self, cx);
                    if !cx.is_propagating() {
                        break 'dispatch;
                    }
                }
                end = start;
                self.dispatch_mouse_listeners_bubble(child.record, event, cx);
                if !cx.is_propagating() {
                    break 'dispatch;
                }
            }
            for listener in listeners[..end].iter_mut().rev() {
                listener.dispatch(event, DispatchPhase::Bubble, self, cx);
                if !cx.is_propagating() {
                    break;
                }
            }
        }
        self.rendered_frame
            .records
            .restore_mouse_listeners(record_id, listeners);
    }

    // If modifiers are not excessive (e.g. AltGr), and the input handler is accepting text input,
    // we prefer the text input over bindings.
    fn input_preference(&mut self, prefer_character_input: bool, cx: &mut App) -> InputPreference {
        if !prefer_character_input {
            return InputPreference::KeyBindings;
        }
        let Some(mut input_handler) = self.platform_window.take_input_handler() else {
            return InputPreference::KeyBindings;
        };
        let accepts_text_input = input_handler.accepts_text_input(self, cx);
        self.platform_window.set_input_handler(input_handler);
        if accepts_text_input {
            InputPreference::CharacterInput
        } else {
            InputPreference::KeyBindings
        }
    }

    pub(crate) fn draw_if_dirty(&mut self, cx: &mut App) {
        if self.invalidator.is_dirty() {
            self.draw(cx).clear(cx);
        }
    }

    fn dispatch_key_event(&mut self, event: &dyn Any, cx: &mut App) {
        self.draw_if_dirty(cx);

        let mut keystroke: Option<Keystroke> = None;

        if let Some(event) = event.downcast_ref::<ModifiersChangedEvent>() {
            if !self.active.get() {
                self.pending_modifier.reset(event.modifiers);
            } else {
                if event.modifiers.number_of_modifiers() == 0
                    && self.pending_modifier.modifiers.number_of_modifiers() == 1
                    && !self.pending_modifier.saw_other_input
                {
                    let key = match self.pending_modifier.modifiers {
                        modifiers if modifiers.shift => Some("shift"),
                        modifiers if modifiers.control => Some("control"),
                        modifiers if modifiers.alt => Some("alt"),
                        modifiers if modifiers.platform => Some("platform"),
                        modifiers if modifiers.function => Some("function"),
                        _ => None,
                    };
                    if let Some(key) = key {
                        keystroke = Some(Keystroke {
                            key: key.to_string(),
                            key_char: None,
                            modifiers: Modifiers::default(),
                        });
                        if self.last_input_modality != InputModality::Keyboard {
                            let old_modality = self.last_input_modality;
                            self.last_input_modality = InputModality::Keyboard;
                            self.refresh_hover_readers(old_modality, cx);
                        }
                    }
                }

                if self.pending_modifier.modifiers.number_of_modifiers() == 0
                    && event.modifiers.number_of_modifiers() == 1
                {
                    self.pending_modifier.saw_other_input = false
                } else if event.modifiers.number_of_modifiers() > 1 {
                    self.pending_modifier.saw_other_input = true
                }
                self.pending_modifier.modifiers = event.modifiers
            }
        } else if let Some(key_down_event) = event.downcast_ref::<KeyDownEvent>() {
            if !key_down_event.is_held {
                self.key_press_generations
                    .insert(key_down_event.keystroke.key.clone(), self.focus_generation);
            }
            keystroke = Some(key_down_event.keystroke.clone());
            if key_down_event.keystroke.key_char.is_some()
                && CursorHideMode::hides_on_typing(cx.cursor_hide_mode)
            {
                cx.platform.hide_cursor_until_mouse_moves();
            }
        }

        let Some(keystroke) = keystroke else {
            let node_id = self.focus_node_id_in_rendered_frame(self.focus);
            self.finish_dispatch_key_event(
                event,
                None,
                InputPreference::KeyBindings,
                &self.keyboard_listeners(node_id),
                self.context_stack(),
                cx,
            );
            return;
        };

        let key_down = event.downcast_ref::<KeyDownEvent>();
        let prefer_character_input = key_down.is_some_and(|event| event.prefer_character_input);
        let input_preference = self.input_preference(prefer_character_input, cx);

        cx.propagate();
        cx.dispatch_keystroke_interceptors(
            &keystroke,
            input_preference,
            self.context_stack(),
            self,
        );
        if !cx.is_propagating() {
            // The tap was consumed, but listeners still track which modifiers are held.
            let node_id = self.focus_node_id_in_rendered_frame(self.focus);
            cx.propagate();
            self.dispatch_modifiers_changed_event(event, &self.keyboard_listeners(node_id), cx);
            cx.stop_propagation();
            return;
        }

        // Interceptors can move focus or redraw the window before this key is resolved.
        if self.invalidator.is_dirty() {
            self.draw(cx).clear(cx);
        }
        let mut node_id = self.focus_node_id_in_rendered_frame(self.focus);
        let mut dispatch_path = self.rendered_frame.dispatch_tree.dispatch_path(node_id);

        let mut currently_pending = self.pending_input.take().unwrap_or_default();
        if currently_pending.focus.is_some() && currently_pending.focus != self.focus {
            currently_pending = PendingInput::default();
        }
        // A modifier tapped between the keys of a binding doesn't break it off.
        let waits_for_key = currently_pending.keystrokes.last();
        if event.is::<ModifiersChangedEvent>()
            && waits_for_key.is_some_and(|key| !key.is_modifier_key())
        {
            let mut input = currently_pending.keystrokes.clone();
            input.push(keystroke.clone());
            let tree = &self.rendered_frame.dispatch_tree;
            let is_bound = |input| {
                let (bindings, pending, _) = tree.bindings_for_input(input, &dispatch_path);
                pending || !bindings.is_empty()
            };
            if !is_bound(&input[..]) && !is_bound(&input[input.len() - 1..]) {
                self.pending_input = Some(currently_pending);
                self.finish_dispatch_key_event(
                    event,
                    Some(&keystroke),
                    input_preference,
                    &self.keyboard_listeners(node_id),
                    self.context_stack(),
                    cx,
                );
                return;
            }
        }

        let mut match_result = self.rendered_frame.dispatch_tree.dispatch_key(
            currently_pending.keystrokes,
            keystroke.clone(),
            &dispatch_path,
        );

        let (input_preference, listeners) = loop {
            while let Some(replay) = match_result.to_replay.take() {
                self.replay_pending_input(
                    replay,
                    &mut match_result.pending,
                    &mut currently_pending.key_flags,
                    cx,
                );
                cx.propagate();

                // Replayed keys can move focus or change key contexts, so match the rest again.
                if self.invalidator.is_dirty() {
                    self.draw(cx).clear(cx);
                }
                node_id = self.focus_node_id_in_rendered_frame(self.focus);
                dispatch_path = self.rendered_frame.dispatch_tree.dispatch_path(node_id);
                match_result = self.rendered_frame.dispatch_tree.dispatch_key(
                    match_result.pending,
                    keystroke.clone(),
                    &dispatch_path,
                );
            }

            let listeners = self.keyboard_listeners(node_id);
            if !match_result.pending.is_empty() {
                let previous_timeout = currently_pending.timeout.take();
                currently_pending.keystrokes = match_result.pending;
                currently_pending.key_flags.push(PendingKeyFlags {
                    is_key_down: key_down.is_some(),
                    is_held: key_down.is_some_and(|event| event.is_held),
                    prefer_character_input,
                });
                currently_pending.focus = self.focus;

                let text_input_requires_timeout = event
                    .downcast_ref::<KeyDownEvent>()
                    .filter(|key_down| key_down.keystroke.key_char.is_some())
                    .and_then(|_| self.platform_window.take_input_handler())
                    .map_or(false, |mut input_handler| {
                        let accepts = input_handler.accepts_text_input(self, cx);
                        self.platform_window.set_input_handler(input_handler);
                        accepts
                    });

                let standalone_modifier = matches!(currently_pending.keystrokes.as_slice(), [keystroke] if keystroke.is_modifier_key());
                // A single pending keystroke starts a new chord, even if it broke off an earlier one.
                let continues_timed_chord =
                    previous_timeout.is_some() && currently_pending.keystrokes.len() > 1;
                let needs_timeout = continues_timed_chord
                    || match_result.pending_has_binding
                    || text_input_requires_timeout
                    || standalone_modifier;
                currently_pending.timeout = if needs_timeout {
                    match previous_timeout {
                        Some(mut timeout) if timeout.is_paused() => {
                            timeout.reset_duration(PENDING_INPUT_TIMEOUT);
                            Some(timeout)
                        }
                        previous_timeout => {
                            drop(previous_timeout);
                            Some(self.new_pending_input_timeout(PENDING_INPUT_TIMEOUT, cx))
                        }
                    }
                } else {
                    None
                };
                self.pending_input = Some(currently_pending);
                self.pending_input_changed(cx);
                self.dispatch_modifiers_changed_event(event, &listeners, cx);
                cx.stop_propagation();
                return;
            }

            // Interceptors or replayed actions may have changed whether the input handler accepts text.
            let input_preference = self.input_preference(prefer_character_input, cx);
            if input_preference == InputPreference::KeyBindings
                && let Some(binding) =
                    self.dispatch_bindings_on_node(node_id, match_result.bindings, cx)
            {
                // The action handled the tap, but listeners still track which modifiers are held.
                cx.propagate();
                self.dispatch_modifiers_changed_event(event, &listeners, cx);
                cx.stop_propagation();
                cx.dispatch_keystroke_observers(
                    &keystroke,
                    input_preference,
                    Some(binding.action.as_ref()),
                    match_result.context_stack,
                    self,
                );
                self.pending_input_changed(cx);
                return;
            }

            // Nothing handled the binding, so its earlier keys act as if it did not exist.
            if match_result.prefix.is_empty() {
                break (input_preference, listeners);
            }
            if self.invalidator.is_dirty() {
                self.draw(cx).clear(cx);
            }
            node_id = self.focus_node_id_in_rendered_frame(self.focus);
            dispatch_path = self.rendered_frame.dispatch_tree.dispatch_path(node_id);
            let (pending, replay) = self
                .rendered_frame
                .dispatch_tree
                .replay_prefix(match_result.prefix, &dispatch_path);
            match_result = DispatchResult {
                pending,
                to_replay: Some(replay),
                ..Default::default()
            };
        };

        self.finish_dispatch_key_event(
            event,
            Some(&keystroke),
            input_preference,
            &listeners,
            match_result.context_stack,
            cx,
        );
        self.pending_input_changed(cx);
    }

    fn new_pending_input_timeout(&self, duration: Duration, cx: &App) -> PendingInputTimeout {
        let (started_at, task) = self.start_pending_input_timeout(duration, cx);
        PendingInputTimeout {
            duration,
            remaining: duration,
            state: PendingInputTimeoutState::Running { started_at, task },
        }
    }

    fn start_pending_input_timeout(&self, remaining: Duration, cx: &App) -> (Instant, Task<()>) {
        let started_at = cx.background_executor().now();
        let timer = cx.background_executor().timer(remaining);
        let task = self.spawn(cx, async move |cx| {
            timer.await;
            cx.update(move |window, cx| window.flush_pending_input(cx))
                .with_context(|| {
                    format!(
                        "handling pending input timeout for window {:?}",
                        cx.window_handle().window_id()
                    )
                })
                .log_err();
        });
        (started_at, task)
    }

    /// Ends a pending multi-key binding before an app menu opens.
    pub(crate) fn finish_pending_keystrokes(&mut self, cx: &mut App) {
        let pending = self.pending_input.as_ref();
        if pending.is_some_and(|pending| pending.timeout.is_some()) {
            self.flush_pending_input(cx);
        } else {
            self.clear_pending_keystrokes(cx);
        }
    }

    /// Ends a pending multi-key binding as its timeout does, dispatching what
    /// the keys pressed so far are bound to on their own.
    fn flush_pending_input(&mut self, cx: &mut App) {
        let Some(mut currently_pending) = self
            .pending_input
            .take()
            .filter(|pending| pending.focus == self.focus)
        else {
            return;
        };

        self.pending_input_changed(cx);

        while !currently_pending.keystrokes.is_empty() {
            // The previous key can have moved focus or changed key contexts.
            if self.invalidator.is_dirty() {
                self.draw(cx).clear(cx);
            }
            let node_id = self.focus_node_id_in_rendered_frame(self.focus);
            let dispatch_tree = &self.rendered_frame.dispatch_tree;
            let (keystrokes, replay) = dispatch_tree.replay_prefix(
                currently_pending.keystrokes,
                &dispatch_tree.dispatch_path(node_id),
            );
            currently_pending.keystrokes = keystrokes;
            self.replay_pending_input(
                replay,
                &mut currently_pending.keystrokes,
                &mut currently_pending.key_flags,
                cx,
            );
        }
    }

    fn finish_dispatch_key_event(
        &mut self,
        event: &dyn Any,
        recognized_keystroke: Option<&Keystroke>,
        input_preference: InputPreference,
        listeners: &PathKeyboardListeners,
        context_stack: Vec<KeyContext>,
        cx: &mut App,
    ) {
        self.dispatch_key_down_up_event(event, listeners, cx);
        if !cx.is_propagating() {
            return;
        }

        self.dispatch_modifiers_changed_event(event, listeners, cx);
        if !cx.is_propagating() {
            return;
        }

        if let Some(keystroke) = recognized_keystroke {
            cx.dispatch_keystroke_observers(keystroke, input_preference, None, context_stack, self);
        }
    }

    pub(crate) fn pending_input_changed(&mut self, cx: &mut App) {
        let waits = self.binding_waits_after_shortcut(cx);
        if mem::replace(&mut self.binding_waited_after_shortcut, waits) != waits {
            // Platforms ask in their frames whether the input method gets the keys.
            self.on_next_frame(|_, _| {});
        }
        self.pending_input_observers
            .clone()
            .retain(|callback| callback(self, cx));
    }

    fn defer_pending_input_changed(&self, cx: &mut App) {
        // Avoid re-entrant entity updates by deferring observer notifications to the end of the
        // current effect cycle, and only for this window.
        let window_handle = self.handle;
        cx.defer(move |cx| {
            window_handle
                .update(cx, |_, window, cx| {
                    window.pending_input_changed(cx);
                })
                .ok();
        });
    }

    fn dispatch_key_down_up_event(
        &mut self,
        event: &dyn Any,
        listeners: &PathKeyboardListeners,
        cx: &mut App,
    ) {
        for key_listener in listeners.iter().flat_map(|listeners| &listeners.keys) {
            key_listener(event, DispatchPhase::Capture, self, cx);
            if !cx.is_propagating() {
                return;
            }
        }
        for key_listener in listeners.iter().rev().flat_map(|listeners| &listeners.keys) {
            key_listener(event, DispatchPhase::Bubble, self, cx);
            if !cx.is_propagating() {
                return;
            }
        }
    }

    fn dispatch_modifiers_changed_event(
        &mut self,
        event: &dyn Any,
        listeners: &PathKeyboardListeners,
        cx: &mut App,
    ) {
        let Some(event) = event.downcast_ref::<ModifiersChangedEvent>() else {
            return;
        };
        for listener in listeners
            .iter()
            .rev()
            .flat_map(|listeners| &listeners.modifiers)
        {
            listener(event, self, cx);
            if !cx.is_propagating() {
                return;
            }
        }
    }

    /// Determine whether a potential multi-stroke key binding is in progress on this window.
    pub fn has_pending_keystrokes(&self) -> bool {
        self.pending_input().is_some()
    }

    /// Whether a multi-key binding that began with a shortcut waits for its next key.
    ///
    /// Only a shortcut passes an input method that composes letters. A letter that reached the
    /// window shows that it doesn't compose, and a tap of a modifier may switch it on or off.
    pub(crate) fn binding_waits_after_shortcut(&self, cx: &App) -> bool {
        use crate::OperatingSystem::{Ios, Mac, Windows};

        self.pending_input_keystrokes().is_some_and(|keystrokes| {
            let os = cx.platform_info().os;
            keystrokes.iter().any(|keystroke| {
                let modifiers = keystroke.modifiers;
                let has_shortcut_modifier = match os {
                    // Option types, and `key_char` is empty for shortcuts.
                    Mac | Ios => false,
                    // AltGr arrives as Control and Alt.
                    Windows => modifiers.platform || modifiers.control != modifiers.alt,
                    _ => modifiers.platform || modifiers.control || modifiers.alt,
                };
                (keystroke.key_char.is_none() || has_shortcut_modifier)
                    && !keystroke.is_modifier_key()
            })
        })
    }

    #[cfg(test)]
    pub(crate) fn pending_input_is_none(&self) -> bool {
        self.pending_input.is_none()
    }

    pub(crate) fn clear_pending_keystrokes(&mut self, cx: &mut App) {
        if self.pending_input.take().is_some() {
            self.defer_pending_input_changed(cx);
        }
    }

    /// Returns pending input that can still complete a multi-stroke key binding. Input left over
    /// from a previous focus can never complete one.
    pub fn pending_input(&self) -> Option<PendingInputStatus<'_>> {
        self.pending_input
            .as_ref()
            .filter(|pending_input| pending_input.focus == self.focus)
            .map(|pending_input| PendingInputStatus {
                keystrokes: pending_input.keystrokes.as_slice(),
                timeout: pending_input
                    .timeout
                    .as_ref()
                    .map(PendingInputTimeout::status),
            })
    }

    /// Pauses or resumes the current pending input timeout on behalf of `owner`.
    ///
    /// A paused timeout resumes automatically if `owner` is released. Returns whether the timeout
    /// state changed. A timeout paused by one owner cannot be resumed by another.
    pub fn set_pending_input_timeout_paused<T: 'static>(
        &mut self,
        owner: &Entity<T>,
        paused: bool,
        cx: &mut App,
    ) -> bool {
        let owner_id = owner.entity_id();
        if !paused {
            return self.resume_pending_input_timeout(owner_id, cx);
        }

        let timeout = self
            .pending_input
            .as_ref()
            .filter(|pending_input| pending_input.focus == self.focus)
            .and_then(|pending_input| pending_input.timeout.as_ref());
        let Some(timeout) = timeout else {
            return false;
        };
        if timeout.is_paused() {
            return false;
        }

        let release_subscription = self.observe_release(owner, cx, move |_, window, cx| {
            window.resume_pending_input_timeout(owner_id, cx);
        });
        let now = cx.background_executor().now();
        let changed = self
            .pending_input
            .as_mut()
            .filter(|pending_input| pending_input.focus == self.focus)
            .and_then(|pending_input| pending_input.timeout.as_mut())
            .is_some_and(|timeout| {
                timeout.pause(
                    PendingInputTimeoutPause {
                        owner_id,
                        _release_subscription: release_subscription,
                    },
                    now,
                )
            });

        if changed {
            self.defer_pending_input_changed(cx);
        }
        changed
    }

    fn resume_pending_input_timeout(&mut self, owner_id: EntityId, cx: &mut App) -> bool {
        let Some(remaining) = self
            .pending_input
            .as_ref()
            .and_then(|pending_input| pending_input.timeout.as_ref())
            .filter(|timeout| timeout.pause_owner_id() == Some(owner_id))
            .map(|timeout| timeout.remaining)
        else {
            return false;
        };

        let (started_at, task) = self.start_pending_input_timeout(remaining, cx);
        let changed = self
            .pending_input
            .as_mut()
            .and_then(|pending_input| pending_input.timeout.as_mut())
            .is_some_and(|timeout| timeout.resume(owner_id, started_at, task));

        if changed {
            self.defer_pending_input_changed(cx);
        }
        changed
    }

    /// Returns the currently pending input keystrokes that might result in a multi-stroke key binding.
    pub fn pending_input_keystrokes(&self) -> Option<&[Keystroke]> {
        self.pending_input()
            .map(|pending_input| pending_input.keystrokes())
    }

    /// Dispatches keys that were pending. The rendered frame must be up to date.
    ///
    /// Keys of a binding that nothing handles go back to the front of `pending`, except for the
    /// ones that a shorter binding or the first key consumes.
    fn replay_pending_input(
        &mut self,
        replay: Replay,
        pending: &mut SmallVec<[Keystroke; 1]>,
        key_flags: &mut SmallVec<[PendingKeyFlags; 4]>,
        cx: &mut App,
    ) {
        let keystroke_count = replay.prefix.len() + 1;
        let flags = key_flags[keystroke_count - 1];
        let node_id = self.focus_node_id_in_rendered_frame(self.focus);
        let default_prevented = self.default_prevented;
        let listeners = self.keyboard_listeners(node_id);
        let context_stack = self.context_stack();

        let event = KeyDownEvent {
            keystroke: replay.keystroke.clone(),
            is_held: flags.is_held,
            prefer_character_input: flags.prefer_character_input,
        };

        cx.propagate();
        let input_preference = self.input_preference(event.prefer_character_input, cx);
        if input_preference == InputPreference::KeyBindings
            && let Some(binding) = self.dispatch_bindings_on_node(node_id, replay.bindings, cx)
        {
            key_flags.drain(..keystroke_count);
            cx.dispatch_keystroke_observers(
                &replay.keystroke,
                input_preference,
                Some(binding.action.as_ref()),
                context_stack,
                self,
            );
            return;
        }

        if !replay.prefix.is_empty() {
            if self.invalidator.is_dirty() {
                self.draw(cx).clear(cx);
            }
            let node_id = self.focus_node_id_in_rendered_frame(self.focus);
            let dispatch_tree = &self.rendered_frame.dispatch_tree;
            let (mut rest, shorter_replay) =
                dispatch_tree.replay_prefix(replay.prefix, &dispatch_tree.dispatch_path(node_id));
            rest.push(replay.keystroke);
            pending.insert_many(0, rest);
            self.replay_pending_input(shorter_replay, pending, key_flags, cx);
            return;
        }

        key_flags.remove(0);
        if flags.is_key_down {
            self.dispatch_key_down_up_event(&event, &listeners, cx);
            // The key dispatched next has a default of its own, which an interceptor may have
            // prevented already.
            self.default_prevented = default_prevented;
            if !cx.is_propagating() {
                return;
            }
        }
        cx.dispatch_keystroke_observers(
            &replay.keystroke,
            input_preference,
            None,
            context_stack,
            self,
        );
        if let Some(input) = replay.keystroke.key_char.as_deref()
            && types_key_char(replay.keystroke.modifiers, cx.platform_info().os)
        {
            self.dispatch_key_char(input, cx);
        }
    }

    fn focus_node_id_in_rendered_frame(&self, focus_id: Option<FocusId>) -> Option<DispatchNodeId> {
        focus_id
            .and_then(|focus_id| {
                self.rendered_frame
                    .dispatch_tree
                    .focusable_node_id(focus_id)
            })
            .or_else(|| self.rendered_frame.dispatch_tree.root_node_id())
    }

    /// Register the given handler to be invoked whenever the global of the given type
    /// is updated.
    pub fn observe_global<G: Global>(
        &mut self,
        cx: &mut App,
        f: impl Fn(&mut Window, &mut App) + 'static,
    ) -> Subscription {
        let window_handle = self.handle;
        cx.new_global_observer(
            TypeId::of::<G>(),
            Box::new(move |cx| {
                window_handle
                    .update(cx, |_, window, cx| f(window, cx))
                    .is_ok()
            }),
        )
    }

    /// Focus the current window and bring it to the foreground at the platform level.
    pub fn activate_window(&self) {
        self.platform_window.activate();
    }

    pub(crate) fn cancel_modifier_tap(&mut self) {
        self.pending_modifier.saw_other_input = true;
    }

    /// Requests that the operating system draw attention to this window.
    pub fn request_attention(&self) {
        self.platform_window.request_attention();
    }

    /// Minimize the current window at the platform level.
    pub fn minimize_window(&self) {
        self.platform_window.minimize();
    }

    /// Toggle full screen status on the current window at the platform level.
    pub fn toggle_fullscreen(&self) {
        self.platform_window.toggle_fullscreen();
    }

    /// Toggle simple (borderless) fullscreen, where the window covers the entire
    /// screen including the menu bar and, on notched displays, the area around the
    /// notch. Unlike [`Window::toggle_fullscreen`], this does not move the window
    /// into its own Mission Control space. Only has an effect on macOS.
    #[cfg(target_os = "macos")]
    pub fn toggle_simple_fullscreen(&self) {
        self.platform_window.toggle_simple_fullscreen();
    }

    /// Updates the IME panel position suggestions for languages like japanese, chinese.
    pub fn invalidate_character_coordinates(&self) {
        self.on_next_frame(|window, cx| {
            if let Some(mut input_handler) = window.platform_window.take_input_handler() {
                if let Some(bounds) = input_handler.selected_bounds(window, cx) {
                    window.platform_window.update_ime_position(bounds);
                }
                window.platform_window.set_input_handler(input_handler);
            }
        });
    }

    /// Present a platform dialog.
    /// The provided message will be presented, along with buttons for each answer.
    /// When a button is clicked, the returned Receiver will receive the index of the clicked button.
    /// При замене диалога, отрисованного в окне GPUI, его канал ответа отменяется.
    pub fn prompt<T>(
        &mut self,
        level: PromptLevel,
        message: &str,
        detail: Option<&str>,
        answers: &[T],
        cx: &mut App,
    ) -> oneshot::Receiver<usize>
    where
        T: Clone + Into<PromptButton>,
    {
        let prompt_builder = cx.prompt_builder.take();
        let Some(prompt_builder) = prompt_builder else {
            unreachable!("Re-entrant window prompting is not supported by GPUI");
        };

        let answers = answers
            .iter()
            .map(|answer| answer.clone().into())
            .collect::<Vec<_>>();

        let receiver = match &prompt_builder {
            PromptBuilder::Default => self
                .platform_window
                .prompt(level, message, detail, &answers)
                .unwrap_or_else(|| {
                    self.build_custom_prompt(&prompt_builder, level, message, detail, &answers, cx)
                }),
            PromptBuilder::Custom(_) => {
                self.build_custom_prompt(&prompt_builder, level, message, detail, &answers, cx)
            }
        };

        cx.prompt_builder = Some(prompt_builder);

        receiver
    }

    fn build_custom_prompt(
        &mut self,
        prompt_builder: &PromptBuilder,
        level: PromptLevel,
        message: &str,
        detail: Option<&str>,
        answers: &[PromptButton],
        cx: &mut App,
    ) -> oneshot::Receiver<usize> {
        let (sender, receiver) = oneshot::channel();
        // Focusing the prompt only redraws if the focus moves.
        self.refresh();
        let handle = PromptHandle::new(sender);
        let handle = (prompt_builder)(level, message, detail, answers, handle, self, cx);
        drop(self.prompt.replace(handle));
        receiver
    }

    /// Returns whether a prompt rendered by GPUI is currently active in this window.
    ///
    /// This is only true for prompts rendered in the window (see
    /// [`App::set_prompt_builder`]), not for platform-native prompt dialogs.
    pub fn has_active_prompt(&self) -> bool {
        self.prompt.is_some()
    }

    /// Returns the current context stack.
    pub fn context_stack(&self) -> Vec<KeyContext> {
        let node_id = self.focus_node_id_in_rendered_frame(self.focus);
        let dispatch_tree = &self.rendered_frame.dispatch_tree;
        dispatch_tree
            .dispatch_path(node_id)
            .iter()
            .filter_map(move |&node_id| dispatch_tree.node(node_id).context.clone())
            .collect()
    }

    /// Returns all available actions for the focused element.
    pub fn available_actions(&self, cx: &App) -> Vec<Box<dyn Action>> {
        let node_id = self.focus_node_id_in_rendered_frame(self.focus);
        let mut actions = self.rendered_frame.dispatch_tree.available_actions(node_id);
        cx.include_global_actions(&mut actions);
        actions
    }

    /// Returns key bindings that invoke an action on the currently focused element. Bindings are
    /// returned in the order they were added. For display, the last binding should take precedence.
    pub fn bindings_for_action(&self, action: &dyn Action) -> Vec<KeyBinding> {
        self.rendered_frame
            .dispatch_tree
            .bindings_for_action(action, &self.context_stack())
    }

    /// Returns the highest precedence key binding that invokes an action on the currently focused
    /// element. This is more efficient than getting the last result of `bindings_for_action`.
    pub fn highest_precedence_binding_for_action(&self, action: &dyn Action) -> Option<KeyBinding> {
        self.rendered_frame
            .dispatch_tree
            .highest_precedence_binding_for_action(action, &self.context_stack())
    }

    /// Returns the key bindings for an action in a context.
    pub fn bindings_for_action_in_context(
        &self,
        action: &dyn Action,
        context: KeyContext,
    ) -> Vec<KeyBinding> {
        let dispatch_tree = &self.rendered_frame.dispatch_tree;
        dispatch_tree.bindings_for_action(action, &[context])
    }

    /// Returns the highest precedence key binding for an action in a context. This is more
    /// efficient than getting the last result of `bindings_for_action_in_context`.
    pub fn highest_precedence_binding_for_action_in_context(
        &self,
        action: &dyn Action,
        context: KeyContext,
    ) -> Option<KeyBinding> {
        let dispatch_tree = &self.rendered_frame.dispatch_tree;
        dispatch_tree.highest_precedence_binding_for_action(action, &[context])
    }

    /// Returns any bindings that would invoke an action on the given focus handle if it were
    /// focused. Bindings are returned in the order they were added. For display, the last binding
    /// should take precedence.
    pub fn bindings_for_action_in(
        &self,
        action: &dyn Action,
        focus_handle: &FocusHandle,
    ) -> Vec<KeyBinding> {
        let dispatch_tree = &self.rendered_frame.dispatch_tree;
        let Some(context_stack) = self.context_stack_for_focus_handle(focus_handle) else {
            return vec![];
        };
        dispatch_tree.bindings_for_action(action, &context_stack)
    }

    /// Returns the highest precedence key binding that would invoke an action on the given focus
    /// handle if it were focused. This is more efficient than getting the last result of
    /// `bindings_for_action_in`.
    pub fn highest_precedence_binding_for_action_in(
        &self,
        action: &dyn Action,
        focus_handle: &FocusHandle,
    ) -> Option<KeyBinding> {
        let dispatch_tree = &self.rendered_frame.dispatch_tree;
        let context_stack = self.context_stack_for_focus_handle(focus_handle)?;
        dispatch_tree.highest_precedence_binding_for_action(action, &context_stack)
    }

    /// Find the bindings that can follow the current input sequence for the current context stack.
    pub fn possible_bindings_for_input(&self, input: &[Keystroke]) -> Vec<KeyBinding> {
        self.rendered_frame
            .dispatch_tree
            .possible_next_bindings_for_input(input, &self.context_stack())
    }

    fn context_stack_for_focus_handle(
        &self,
        focus_handle: &FocusHandle,
    ) -> Option<Vec<KeyContext>> {
        let dispatch_tree = &self.rendered_frame.dispatch_tree;
        let node_id = dispatch_tree.focusable_node_id(focus_handle.id)?;
        let context_stack: Vec<_> = dispatch_tree
            .dispatch_path(Some(node_id))
            .into_iter()
            .filter_map(|node_id| dispatch_tree.node(node_id).context.clone())
            .collect();
        Some(context_stack)
    }

    /// Returns a generic event listener that invokes the given listener with the view and context associated with the given view handle.
    pub fn listener_for<T: 'static, E>(
        &self,
        view: &Entity<T>,
        f: impl Fn(&mut T, &E, &mut Window, &mut Context<T>) + 'static,
    ) -> impl Fn(&E, &mut Window, &mut App) + 'static {
        let view = view.downgrade();
        move |e: &E, window: &mut Window, cx: &mut App| {
            view.update(cx, |view, cx| f(view, e, window, cx)).ok();
        }
    }

    /// Returns a generic handler that invokes the given handler with the view and context associated with the given view handle.
    pub fn handler_for<E: 'static, Callback: Fn(&mut E, &mut Window, &mut Context<E>) + 'static>(
        &self,
        entity: &Entity<E>,
        f: Callback,
    ) -> impl Fn(&mut Window, &mut App) + 'static {
        let entity = entity.downgrade();
        move |window: &mut Window, cx: &mut App| {
            entity.update(cx, |entity, cx| f(entity, window, cx)).ok();
        }
    }

    /// Register a callback that can interrupt the closing of the current window based the returned boolean.
    /// If the callback returns false, the window won't be closed.
    pub fn on_window_should_close(
        &self,
        cx: &App,
        f: impl Fn(&mut Window, &mut App) -> bool + 'static,
    ) {
        let mut cx = self.to_async(cx);
        self.platform_window.on_should_close(Box::new(move || {
            cx.update(|window, cx| f(window, cx)).unwrap_or(true)
        }))
    }

    /// Register an action listener on this node for the next frame. The type of action
    /// is determined by the first parameter of the given listener. When the next frame is rendered
    /// the listener will be cleared.
    ///
    /// This is a fairly low-level method, so prefer using action handlers on elements unless you have
    /// a specific need to register a listener yourself.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn on_action(
        &mut self,
        action_type: TypeId,
        listener: impl Fn(&dyn Any, DispatchPhase, &mut Window, &mut App) + 'static,
    ) {
        self.invalidator.debug_assert_paint();

        self.rendered_frame
            .dispatch_tree
            .on_action(action_type, Rc::new(listener));
    }

    /// Register a capturing action listener on this node for the next frame if the condition is true.
    /// The type of action is determined by the first parameter of the given listener. When the next
    /// frame is rendered the listener will be cleared.
    ///
    /// This is a fairly low-level method, so prefer using action handlers on elements unless you have
    /// a specific need to register a listener yourself.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn on_action_when(
        &mut self,
        condition: bool,
        action_type: TypeId,
        listener: impl Fn(&dyn Any, DispatchPhase, &mut Window, &mut App) + 'static,
    ) {
        self.invalidator.debug_assert_paint();

        if condition {
            self.rendered_frame
                .dispatch_tree
                .on_action(action_type, Rc::new(listener));
        }
    }

    /// Read information about the GPU backing this window.
    /// Currently returns None on Mac and Windows.
    pub fn gpu_specs(&self) -> Option<GpuSpecs> {
        self.platform_window.gpu_specs()
    }

    /// Whether this window draws what is painted with [`Self::paint_backdrop_effect`]. Paint something else if it
    /// doesn't. Ask when painting: the answer can change when the renderer recovers from a lost device, and with
    /// Direct3D also when the effects' shaders are compiled, after which the window is drawn again.
    pub fn supports_backdrop_effects(&self) -> bool {
        self.platform_window.supports_backdrop_effects()
    }

    /// Starts to compile a shader of a [`crate::BackdropEffect`] in the background, before the effect is painted.
    /// Call this when the app's first window opens, with the slowest shaders first: until a shader is compiled,
    /// [`Self::supports_backdrop_effects`] is false for the frames that need it. If effects that share an
    /// [`crate::EffectContents::Kept`] image lack a shader while another effect of the frame can be drawn, the window
    /// shows its last frame for up to 250 ms before that. All windows share the result. Only Direct3D does this, the
    /// other renderers compile when they first draw.
    pub fn prepare_effect_shader(&self, shader: EffectShader, entry_points: EffectEntryPoints) {
        self.platform_window
            .prepare_effect_shader(shader, entry_points);
    }

    /// Whether `effect` can be painted now, and if something that it runs isn't built yet, starts to build that in the
    /// background. Ask with the effect that is about to be painted, in every frame, and paint something else until the
    /// answer is [`EffectState::Ready`]: an effect that is painted earlier is built while the window waits.
    ///
    /// Everything that is built stays for later effects, in all windows. Other numbers, sizes and images of the same
    /// format need nothing new. After a lost device the effect is built again. Only the renderer for Vulkan builds effects
    /// in the background, the others answer [`EffectState::Failed`].
    pub fn prepare_backdrop_effect(&self, effect: &BackdropEffect, cx: &App) -> EffectState {
        let (state, build) = self.platform_window.prepare_backdrop_effect(effect);
        if let Some(build) = build {
            let build = cx.background_spawn(async move { build() });
            cx.spawn(async move |cx| {
                build.await;
                cx.update(|cx| cx.refresh_windows())
            })
            .detach();
        }
        state
    }

    /// Performs the platform's titlebar double-click action where supported.
    pub fn titlebar_double_click(&self) {
        self.platform_window
            .titlebar_double_click(self.is_resizable, self.is_minimizable);
    }

    /// Returns the platform window's title, or an empty string if unavailable.
    pub fn window_title(&self) -> String {
        self.platform_window.get_title()
    }

    /// Returns a list of all tabbed windows and their titles.
    /// This is macOS specific.
    #[cfg(target_os = "macos")]
    pub fn tabbed_windows(&self) -> Option<Vec<SystemWindowTab>> {
        self.platform_window.tabbed_windows()
    }

    /// Returns the tab bar visibility.
    /// This is macOS specific.
    #[cfg(target_os = "macos")]
    pub fn tab_bar_visible(&self) -> bool {
        self.platform_window.tab_bar_visible()
    }

    /// Merges all open windows into a single tabbed window.
    /// This is macOS specific.
    #[cfg(target_os = "macos")]
    pub fn merge_all_windows(&self) {
        self.platform_window.merge_all_windows()
    }

    /// Moves the tab to a new containing window.
    /// This is macOS specific.
    #[cfg(target_os = "macos")]
    pub fn move_tab_to_new_window(&self) {
        self.platform_window.move_tab_to_new_window()
    }

    /// Shows or hides the window tab overview.
    /// This is macOS specific.
    #[cfg(target_os = "macos")]
    pub fn toggle_window_tab_overview(&self) {
        self.platform_window.toggle_window_tab_overview()
    }

    /// Sets the tabbing identifier for the window.
    /// This is macOS specific.
    #[cfg(target_os = "macos")]
    pub fn set_tabbing_identifier(&self, tabbing_identifier: Option<String>) {
        self.platform_window
            .set_tabbing_identifier(tabbing_identifier)
    }

    /// Request the OS to play an alert sound. On some platforms this is associated
    /// with the window, for others it's just a simple global function call.
    pub fn play_system_bell(&self) {
        self.platform_window.play_system_bell()
    }

    /// Returns whether accessibility support is enabled for this window.
    ///
    /// This is false when the app was created with [`crate::Application::new_inaccessible`].
    /// Unlike [`Self::is_a11y_active`], this does not depend on whether assistive
    /// technology is currently connected, so it can be used to gate subscriptions
    /// that are only needed for accessibility.
    pub fn is_a11y_enabled(&self) -> bool {
        self.a11y.is_enabled()
    }

    /// Returns whether accessibility features are active for this frame,
    /// i.e. whether assistive technology (such as a screen reader) is
    /// connected and an accessibility tree is being built.
    ///
    /// Use this to skip computing data during rendering that is only
    /// observable through the accessibility tree. When accessibility is
    /// activated, a redraw is forced, so gated work is recomputed before the
    /// next tree update is sent to the platform.
    ///
    /// See the [accessibility guide](https://gpui.rs/docs/app/accessibility/) for an overview.
    pub fn is_a11y_active(&self) -> bool {
        self.a11y.is_active()
    }

    /// Debug representation of the last captured frame's accessibility information.
    ///
    /// Debug builds and tests capture accessibility frames automatically.
    /// Release builds do not retain a second copy of every accessibility update unless
    /// capture is enabled with [`Self::set_a11y_debug_capture`]; this returns `None` until a
    /// captured frame completes.
    pub fn debug_a11y_tree_json(&self) -> Option<String> {
        self.a11y.debug_tree_json()
    }

    /// Controls whether accessibility frames are retained for [`Self::debug_a11y_tree_json`].
    /// Disabling capture also drops the previously retained frame.
    pub fn set_a11y_debug_capture(&mut self, enabled: bool) {
        self.a11y.set_debug_capture(enabled);
    }

    /// Register a listener for an accessibility action on a specific node.
    /// The listener will be called when a screen reader requests the given
    /// action on the node identified by `node_id`.
    ///
    /// See the [accessibility guide](https://gpui.rs/docs/app/accessibility/) for an overview.
    pub fn on_a11y_action(
        &mut self,
        node_id: accesskit::NodeId,
        action: accesskit::Action,
        listener: impl FnMut(Option<&accesskit::ActionData>, &mut Window, &mut App) + 'static,
    ) {
        // Only an active frame clears the listeners.
        if self.a11y.is_active() {
            self.a11y
                .add_action_listener(node_id, action, Box::new(listener));
        }
    }

    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn handle_a11y_action(&mut self, request: accesskit::ActionRequest, cx: &mut App) {
        let has_listener = self
            .a11y
            .action_listeners
            .get(&request.target_node)
            .is_some_and(|listeners| {
                listeners
                    .iter()
                    .any(|(action, _)| *action == request.action)
            });
        // For a control that says whether it is expanded, UI Automation offers these instead
        // of a click.
        let requested_action = match request.action {
            accesskit::Action::Expand | accesskit::Action::Collapse if !has_listener => {
                accesskit::Action::Click
            }
            action => action,
        };

        // Take listeners out temporarily so the closures can borrow Window
        // mutably, then restore them afterward.
        if let Some(mut listeners) = self.a11y.action_listeners.remove(&request.target_node) {
            let extra_data = request.data.as_ref();
            let mut matched = false;
            for (action, listener) in &mut listeners {
                if *action == requested_action {
                    listener(extra_data, self, cx);
                    matched = true;
                }
            }
            self.a11y
                .action_listeners
                .insert(request.target_node, listeners);
            if matched {
                return;
            }
        }

        // Fall back to built-in action handling.
        match requested_action {
            accesskit::Action::Click => {
                let visible_bounds = self
                    .a11y
                    .node_bounds
                    .get(&request.target_node)
                    .zip(self.a11y.node_content_masks.get(&request.target_node))
                    .map(|(bounds, content_mask)| bounds.intersect(&content_mask.bounds))
                    .filter(|bounds| !bounds.is_empty());
                if let Some(bounds) = visible_bounds {
                    let center = bounds.center();
                    // Something in front of the node, such as the backdrop of a dialog, or
                    // behind it when it is invisible would receive the click in its place.
                    match self.a11y.node_hitboxes.get(&request.target_node) {
                        Some(a11y::NodeHitbox::Painted(hitbox_id)) => {
                            let hit_test = self.rendered_frame.hit_test(center);
                            if !hit_test.ids[..hit_test.hover_hitbox_count].contains(hitbox_id) {
                                return;
                            }
                        }
                        Some(a11y::NodeHitbox::Prepainted(_)) => return,
                        None => {}
                    }
                    let mouse_down = PlatformInput::MouseDown(crate::MouseDownEvent {
                        button: MouseButton::Left,
                        position: center,
                        modifiers: Modifiers::default(),
                        click_count: 1,
                        first_mouse: false,
                    });
                    let mouse_up = PlatformInput::MouseUp(MouseUpEvent {
                        button: MouseButton::Left,
                        position: center,
                        modifiers: Modifiers::default(),
                        click_count: 1,
                    });
                    // Only the synthetic click needs mouse hit testing and unmodified input.
                    let pointer_position = self.mouse_position;
                    let pointer_left = self.pointer_left;
                    let input_modality = self.last_input_modality;
                    let modifiers = self.modifiers;
                    self.dispatch_event(mouse_down, cx);
                    self.dispatch_event(mouse_up, cx);
                    self.mouse_position = pointer_position;
                    self.pointer_left = pointer_left;
                    self.last_input_modality = input_modality;
                    self.modifiers = modifiers;
                    self.mouse_hit_test = self.rendered_frame.hit_test(pointer_position);
                    self.reset_cursor_style(cx);
                }
            }
            accesskit::Action::Focus => {
                // Keys must stay in a prompt, so a screen reader can't focus what it covers.
                if self.prompt.is_some() && self.is_a11y_node_covered(request.target_node) {
                    return;
                }
                if let Some(focus_id) = self.a11y.focus_ids.get(&request.target_node).copied()
                    && let Some(handle) = cx.focus_handle_for_id(focus_id)
                {
                    self.focus(&handle, cx);
                }
            }
            accesskit::Action::Blur => {
                self.blur(cx);
            }
            _ => {
                log::debug!(
                    "Unhandled a11y action: {:?} on {:?}",
                    request.action,
                    request.target_node
                );
            }
        }
    }

    /// Whether something else is in front of the middle of the visible part of the node, or no
    /// part of it is visible because it is in an invisible element.
    #[cfg(not(target_family = "wasm"))]
    fn is_a11y_node_covered(&self, node_id: accesskit::NodeId) -> bool {
        let Some(hitbox) = self.a11y.node_hitboxes.get(&node_id) else {
            return false;
        };
        let visible_bounds = self
            .a11y
            .node_bounds
            .get(&node_id)
            .zip(self.a11y.node_content_masks.get(&node_id))
            .map(|(bounds, content_mask)| bounds.intersect(&content_mask.bounds))
            .filter(|bounds| !bounds.is_empty());
        match (visible_bounds, hitbox) {
            (
                Some(bounds),
                a11y::NodeHitbox::Prepainted(hitbox_id) | a11y::NodeHitbox::Painted(hitbox_id),
            ) => {
                let hit_test = self.rendered_frame.hit_test(bounds.center());
                !hit_test.ids[..hit_test.hover_hitbox_count].contains(hitbox_id)
            }
            (None, a11y::NodeHitbox::Prepainted(_)) => true,
            // Scrolled out of view.
            (None, a11y::NodeHitbox::Painted(_)) => false,
        }
    }

    /// Toggles the inspector mode on this window.
    #[cfg(any(feature = "inspector", debug_assertions))]
    pub fn toggle_inspector(&mut self, cx: &mut App) {
        self.inspector = match self.inspector {
            None => Some(cx.new(|_| Inspector::new())),
            Some(_) => {
                self.rendered_frame.next_inspector_instance_ids = FxHashMap::default();
                self.rendered_frame.inspector_hitboxes = FxHashMap::default();
                None
            }
        };
        self.refresh();
    }

    /// Returns true if the window is in inspector mode.
    pub fn is_inspector_picking(&self, _cx: &App) -> bool {
        #[cfg(any(feature = "inspector", debug_assertions))]
        {
            if let Some(inspector) = &self.inspector {
                return inspector.read(_cx).is_picking();
            }
        }
        false
    }

    /// Executes the provided function with mutable access to an inspector state.
    #[cfg(any(feature = "inspector", debug_assertions))]
    pub fn with_inspector_state<T: 'static, R>(
        &mut self,
        inspector_id: Option<&crate::InspectorElementId>,
        cx: &mut App,
        f: impl FnOnce(&mut Option<T>, &mut Self) -> R,
    ) -> Option<R> {
        let inspector_id = inspector_id?;
        let inspector = self.inspector.as_ref()?;
        if inspector.read(cx).active_element_id() != Some(inspector_id) {
            return None;
        }
        let inspector = inspector.clone();
        Some(inspector.update(cx, |inspector, _cx| {
            inspector.with_active_element_state(self, f)
        }))
    }

    #[cfg(any(feature = "inspector", debug_assertions))]
    pub(crate) fn inspector_enabled(&self) -> bool {
        self.inspector.is_some()
    }

    #[cfg(any(feature = "inspector", debug_assertions))]
    pub(crate) fn build_inspector_element_id(
        &mut self,
        path: crate::InspectorElementPath,
    ) -> crate::InspectorElementId {
        self.invalidator.debug_assert_paint_or_prepaint();
        let path = Rc::new(path);
        let next_instance_id = self
            .rendered_frame
            .next_inspector_instance_ids
            .entry(path.clone())
            .or_insert(0);
        let instance_id = *next_instance_id;
        *next_instance_id += 1;
        crate::InspectorElementId { path, instance_id }
    }

    #[cfg(any(feature = "inspector", debug_assertions))]
    fn clear_missing_inspector_hover(&mut self, cx: &mut App) {
        let Some(inspector) = self.inspector.as_ref() else {
            return;
        };
        let state = inspector.read(cx);
        if state.is_picking()
            && let Some(id) = state.active_element_id()
            && self
                .rendered_frame
                .next_inspector_instance_ids
                .get(&id.path)
                .is_none_or(|count| id.instance_id >= *count)
        {
            let inspector = inspector.clone();
            inspector.update(cx, |inspector, _| inspector.clear_hovered_element());
            self.refresh();
        }
    }

    #[cfg(any(feature = "inspector", debug_assertions))]
    fn prepaint_inspector(&mut self, inspector_width: Pixels, cx: &mut App) -> Option<AnyElement> {
        if let Some(inspector) = self.inspector.take() {
            let mut inspector_element = AnyView::from(inspector.clone()).into_any_element();
            inspector_element.prepaint_as_root(
                point(self.viewport_size.width - inspector_width, px(0.0)),
                size(inspector_width, self.viewport_size.height).into(),
                self,
                cx,
            );
            self.inspector = Some(inspector);
            Some(inspector_element)
        } else {
            None
        }
    }

    #[cfg(any(feature = "inspector", debug_assertions))]
    fn paint_inspector(&mut self, inspector_element: Option<AnyElement>, cx: &mut App) {
        if let Some(mut inspector_element) = inspector_element {
            inspector_element.paint(self, cx);
        };
    }

    /// Registers a hitbox that can be used for inspector picking mode, allowing users to select and
    /// inspect UI elements by clicking on them.
    #[cfg(any(feature = "inspector", debug_assertions))]
    pub fn insert_inspector_hitbox(
        &mut self,
        hitbox_id: HitboxId,
        inspector_id: Option<&crate::InspectorElementId>,
        cx: &App,
    ) {
        self.invalidator.debug_assert_paint_or_prepaint();
        if !self.is_inspector_picking(cx) {
            return;
        }
        if let Some(inspector_id) = inspector_id {
            self.rendered_frame
                .inspector_hitboxes
                .insert(hitbox_id, inspector_id.clone());
        }
    }

    #[cfg(any(feature = "inspector", debug_assertions))]
    fn paint_inspector_hitbox(&mut self, cx: &App) {
        if let Some(inspector) = self.inspector.as_ref() {
            let inspector = inspector.read(cx);
            if let Some((hitbox_id, _)) =
                self.hovered_inspector_hitbox(inspector, &self.rendered_frame)
                && let Some(hitbox) = self.rendered_frame.records.find_hitbox(hitbox_id)
            {
                self.paint_quad(crate::fill(hitbox.bounds, crate::rgba(0x61afef4d)));
            }
        }
    }

    /// Returns what is under the place where a trackpad gesture started, for a scroll event of
    /// that gesture that comes while the pointer is somewhere else.
    fn follow_scroll_gesture(&mut self, event: &dyn Any, cx: &App) -> Option<HitTest> {
        let scroll = event.downcast_ref::<crate::ScrollEvent>()?;
        let now = cx.background_executor().now();
        self.scroll_gesture =
            crate::gestures::ScrollGesture::follow(self.scroll_gesture, scroll, now);
        let start = self.scroll_gesture?.position;
        (start != scroll.position).then(|| self.rendered_frame.hit_test(start))
    }

    #[cfg(any(feature = "inspector", debug_assertions))]
    fn handle_inspector_mouse_event(&mut self, event: &dyn Any, cx: &mut App) {
        let Some(inspector) = self.inspector.clone() else {
            return;
        };
        if event.downcast_ref::<MouseMoveEvent>().is_some() {
            inspector.update(cx, |inspector, _cx| {
                if let Some((_, inspector_id)) =
                    self.hovered_inspector_hitbox(inspector, &self.rendered_frame)
                    && inspector.hover(inspector_id, self)
                    && let Some((_, inspector_id)) =
                        self.hovered_inspector_hitbox(inspector, &self.rendered_frame)
                {
                    inspector.set_active_element_id(inspector_id, self);
                }
            });
        } else if event.downcast_ref::<crate::MouseDownEvent>().is_some() {
            inspector.update(cx, |inspector, _cx| {
                if let Some((_, inspector_id)) =
                    self.hovered_inspector_hitbox(inspector, &self.rendered_frame)
                {
                    inspector.select(inspector_id, self);
                }
            });
        } else if let Some(event) = event.downcast_ref::<crate::ScrollEvent>() {
            // This should be kept in sync with SCROLL_LINES in x11 platform.
            const SCROLL_LINES: f32 = 3.0;
            const SCROLL_PIXELS_PER_LAYER: f32 = 36.0;
            let delta_y = event
                .delta
                .pixel_delta(
                    px(SCROLL_PIXELS_PER_LAYER / SCROLL_LINES),
                    size(px(SCROLL_PIXELS_PER_LAYER), px(SCROLL_PIXELS_PER_LAYER)),
                )
                .y;
            inspector.update(cx, |inspector, _cx| {
                if let Some(depth) = inspector.pick_depth.as_mut() {
                    *depth += f32::from(delta_y) / SCROLL_PIXELS_PER_LAYER;
                    let max_depth = self.mouse_hit_test.ids.len() as f32 - 0.5;
                    if *depth < 0.0 {
                        *depth = 0.0;
                    } else if *depth > max_depth {
                        *depth = max_depth;
                    }
                    if let Some((_, inspector_id)) =
                        self.hovered_inspector_hitbox(inspector, &self.rendered_frame)
                    {
                        inspector.set_active_element_id(inspector_id, self);
                    }
                }
            });
        }
    }

    #[cfg(any(feature = "inspector", debug_assertions))]
    fn hovered_inspector_hitbox(
        &self,
        inspector: &Inspector,
        frame: &Frame,
    ) -> Option<(HitboxId, crate::InspectorElementId)> {
        if let Some(pick_depth) = inspector.pick_depth {
            let depth = (pick_depth as i64).try_into().unwrap_or(0);
            let max_skipped = self.mouse_hit_test.ids.len().saturating_sub(1);
            let skip_count = (depth as usize).min(max_skipped);
            for hitbox_id in self.mouse_hit_test.ids.iter().skip(skip_count) {
                if let Some(inspector_id) = frame.inspector_hitboxes.get(hitbox_id) {
                    return Some((*hitbox_id, inspector_id.clone()));
                }
            }
        }
        None
    }

    /// For testing: set the current modifier keys state.
    /// This does not generate any events.
    #[cfg(any(test, feature = "test-support"))]
    #[deprecated(
        since = "0.4.0",
        note = "use `VisualTestContext::simulate_modifiers_change` to deliver a modifier event"
    )]
    pub fn set_modifiers(&mut self, modifiers: Modifiers) {
        self.modifiers = modifiers;
    }

    /// Dispatches a mouse move directly, without changing platform cursor state.
    #[cfg(any(test, feature = "test-support"))]
    #[deprecated(
        since = "0.4.0",
        note = "use `dispatch_mouse_move` for direct dispatch or `VisualTestContext::simulate_mouse_move` for platform input"
    )]
    pub fn simulate_mouse_move(&mut self, position: Point<Pixels>, cx: &mut App) {
        self.dispatch_mouse_move(position, cx);
    }

    /// Dispatches mouse motion inside a window update to exercise hover and tooltip
    /// handlers without changing cursor visibility. For simulated platform input,
    /// use [`crate::VisualTestContext::simulate_mouse_move`].
    #[cfg(any(test, feature = "test-support"))]
    pub fn dispatch_mouse_move(&mut self, position: Point<Pixels>, cx: &mut App) {
        let event = PlatformInput::MouseMove(MouseMoveEvent {
            position,
            modifiers: self.modifiers,
            pressed_button: None,
        });
        let _ = self.dispatch_event(event, cx);
    }

    #[inline(never)]
    fn take_existing_element_state(
        &mut self,
        global_id: &GlobalElementId,
        state_type: TypeId,
    ) -> Option<(ElementStateId, ElementStateBox)> {
        let id = self
            .rendered_frame
            .element_state_ids
            .get(global_id)
            .and_then(|entries| {
                entries
                    .iter()
                    .find_map(|&(ty, id)| (ty == state_type).then_some(id))
            })?;
        let current_record = self.rendered_frame.records.current_id();
        let slot = &mut self.rendered_frame.element_states[id];
        let state = slot.value.checkout()?;
        if slot.owner != current_record {
            let prev_owner = slot.owner;
            slot.owner = current_record;
            self.rendered_frame
                .records
                .push_element_state(id, prev_owner);
        }
        Some((id, state))
    }

    #[inline(never)]
    fn take_element_state(
        &mut self,
        global_id: &GlobalElementId,
        state_type: TypeId,
    ) -> (ElementStateHandle, Option<ElementStateBox>) {
        if let Some(id) = self
            .rendered_frame
            .element_state_ids
            .get(global_id)
            .and_then(|entries| {
                entries
                    .iter()
                    .find_map(|&(ty, id)| (ty == state_type).then_some(id))
            })
        {
            let current_record = self.rendered_frame.records.current_id();
            let slot = &mut self.rendered_frame.element_states[id];
            let state = slot.value.checkout();
            if slot.owner != current_record {
                let prev_owner = slot.owner;
                slot.owner = current_record;
                self.rendered_frame
                    .records
                    .push_element_state(id, prev_owner);
            }
            return (ElementStateHandle::Existing(id), state);
        }
        (
            ElementStateHandle::New((global_id.clone(), state_type)),
            None,
        )
    }

    #[inline(never)]
    fn insert_element_state(&mut self, handle: ElementStateHandle, state: ElementStateBox) {
        match handle {
            ElementStateHandle::Existing(id) => {
                if let Some(slot) = self.rendered_frame.element_states.get_mut(id) {
                    slot.value.set(state);
                }
            }
            ElementStateHandle::New((global_id, state_type)) => {
                let current_record = self.rendered_frame.records.current_id();
                if let Some(id) = self
                    .rendered_frame
                    .element_state_ids
                    .get(&global_id)
                    .and_then(|entries| {
                        entries
                            .iter()
                            .find_map(|&(ty, id)| (ty == state_type).then_some(id))
                    })
                {
                    let slot = &mut self.rendered_frame.element_states[id];
                    slot.value.set(state);
                    if slot.owner != current_record {
                        let prev_owner = slot.owner;
                        slot.owner = current_record;
                        self.rendered_frame
                            .records
                            .push_element_state(id, prev_owner);
                    }
                    return;
                }
                let id = self.rendered_frame.element_states.insert(ElementStateSlot {
                    global_id: global_id.clone(),
                    value: CheckoutSlot::Present(state),
                    owner: current_record,
                });
                self.rendered_frame
                    .element_state_ids
                    .entry(global_id)
                    .or_default()
                    .push((state_type, id));
                self.rendered_frame
                    .records
                    .push_element_state(id, FrameRecordId::default());
            }
        }
    }

    /// Returns the last painted bounds of an element with this debug selector.
    /// Returns `None` when debug selectors are not recorded.
    #[cfg(any(test, feature = "test-support"))]
    pub fn debug_bounds(&self, selector: &str) -> Option<Bounds<Pixels>> {
        cfg_select! {
            any(test, debug_assertions) => self.rendered_frame.debug_bounds.get(selector).copied(),
            _ => {
                let _ = selector;
                None
            }
        }
    }

    /// Paints an isolated element into the window for input and layout tests.
    #[cfg(any(test, feature = "test-support"))]
    pub fn draw_element_for_test<E: Element>(
        &mut self,
        origin: Point<Pixels>,
        space: Size<AvailableSpace>,
        f: impl FnOnce(&mut Window, &mut App) -> E,
        cx: &mut App,
    ) -> (E::RequestLayoutState, E::PrepaintState) {
        let arena_scope = ElementArenaScope::enter(&cx.element_arena);

        let previous_focus_path = self.rendered_frame.focus_path();
        let previous_window_active = self.rendered_frame.window_active;
        self.rendered_frame.focus = None;

        let prev_root = self.rendered_frame.records.begin_frame();
        self.rendered_frame.active_deferred_draws.clear();
        self.freed_records.clear();
        self.rendered_frame.dispatch_tree.deactivate();

        self.invalidator.set_phase(DrawPhase::Prepaint);
        let mut element = crate::Drawable::new(f(self, cx));
        element.layout_as_root(space, self, cx);
        self.with_absolute_element_offset(origin, |window| element.prepaint(window, cx));
        self.prepaint_deferred_draws(0, cx);
        self.rendered_frame.records.prepare_native_view_hitboxes();
        self.rendered_frame
            .hit_test_into(self.mouse_position, &mut self.mouse_hit_test);

        self.invalidator.set_phase(DrawPhase::Paint);
        self.rendered_frame.scene.clear();
        self.rendered_frame.scene.set_viewport(Bounds {
            origin: point(ScaledPixels(0.), ScaledPixels(0.)),
            size: self.viewport_size.scale(self.scale_factor()),
        });
        let (request_layout_state, prepaint_state) = element.paint(self, cx);
        self.paint_deferred_draws(0..self.rendered_frame.active_deferred_draws.len(), cx);
        self.rendered_frame
            .records
            .replay_tab_stops(&mut self.rendered_frame.tab_stops);

        self.sweep_freed_records(prev_root);

        self.layout_engine.as_mut().unwrap().clear();
        self.text_system().finish_frame();
        self.rendered_frame.scene.finish();
        self.rendered_frame
            .records
            .collect_painted_images(&mut self.rendered_frame.painted_images);
        self.rendered_frame
            .records
            .collect_window_control_hitboxes(&mut self.rendered_frame.window_control_hitboxes);
        #[cfg(any(test, debug_assertions))]
        self.rendered_frame
            .records
            .collect_debug_bounds(&mut self.rendered_frame.debug_bounds);

        self.rendered_frame.window_active = self.active.get();
        self.invalidator.set_phase(DrawPhase::Focus);
        self.dispatch_focus_events(previous_focus_path, previous_window_active, cx);
        self.invalidator.set_phase(DrawPhase::None);

        drop(element);
        arena_scope.exit(&cx.element_arena).clear(cx);

        (request_layout_state, prepaint_state)
    }

    #[cfg(test)]
    pub(crate) fn clear_painted_scene(&mut self) {
        self.rendered_frame.scene.clear();
    }

    #[cfg(test)]
    pub(crate) fn flatten_painted_scene(&mut self) -> &Scene {
        &self.rendered_frame.scene
    }

    #[inline(never)]
    fn observe_keyed_state<S: 'static>(state: &Entity<S>, current_view: EntityId, cx: &mut App) {
        cx.observe(state, move |_, cx| {
            cx.notify(current_view);
        })
        .detach();
    }
}

// #[derive(Clone, Copy, Eq, PartialEq, Hash)]
slotmap::new_key_type! {
    /// A unique identifier for a window.
    pub struct WindowId;
}

impl WindowId {
    /// Converts this window ID to a `u64`.
    pub fn as_u64(&self) -> u64 {
        self.0.as_ffi()
    }
}

impl From<u64> for WindowId {
    fn from(value: u64) -> Self {
        WindowId(slotmap::KeyData::from_ffi(value))
    }
}

/// A handle to a window with a specific root view type.
/// Note that this does not keep the window alive on its own.
#[derive(Deref, DerefMut)]
pub struct WindowHandle<V> {
    #[deref]
    #[deref_mut]
    pub(crate) any_handle: AnyWindowHandle,
    state_type: PhantomData<fn(V) -> V>,
}

impl<V> Debug for WindowHandle<V> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WindowHandle")
            .field("any_handle", &self.any_handle.id.as_u64())
            .finish()
    }
}

impl<V: 'static + Render> WindowHandle<V> {
    /// Creates a new handle from a window ID.
    /// This does not check if the root type of the window is `V`.
    pub fn new(id: WindowId) -> Self {
        WindowHandle {
            any_handle: AnyWindowHandle {
                id,
                state_type: TypeId::of::<V>(),
                root_entity_type_name: std::any::type_name::<V>(),
            },
            state_type: PhantomData,
        }
    }

    /// Compatibility alias for [`Self::entity`]. Prefer `entity` for new code.
    #[cfg(any(test, feature = "test-support"))]
    pub fn root<C>(&self, cx: &mut C) -> Result<Entity<V>>
    where
        C: AppContext,
    {
        self.entity(cx)
    }

    /// Updates the root view of this window.
    ///
    /// This will fail if the window has been closed or if the root view's type does not match
    #[track_caller]
    pub fn update<C, R>(
        &self,
        cx: &mut C,
        update: impl FnOnce(&mut V, &mut Window, &mut Context<V>) -> R,
    ) -> Result<R>
    where
        C: AppContext,
    {
        cx.update_window(self.any_handle, |root_view, window, cx| {
            let view = root_view
                .downcast::<V>()
                .map_err(|_| anyhow!("the type of the window's root view has changed"))?;

            Ok(view.update(cx, |view, cx| update(view, window, cx)))
        })?
    }

    /// Borrows the window's root view without starting an update.
    ///
    /// Returns an error if the window is closed, is already being updated,
    /// or does not have a root view of type `V`.
    pub fn read<'a>(&self, cx: &'a App) -> Result<&'a V> {
        Ok(cx.window_root(self)?.read(cx))
    }

    /// Reads the window's root view with a callback, without starting an update.
    ///
    /// Returns an error if the window is closed, is already being updated,
    /// or does not have a root view of type `V`.
    pub fn read_with<C, R>(&self, cx: &C, read_with: impl FnOnce(&V, &App) -> R) -> Result<R>
    where
        C: AppContext,
    {
        cx.read_window(self, |root_view, cx| read_with(root_view.read(cx), cx))
    }

    /// Gets the window's root entity without starting an update.
    ///
    /// Returns an error if the window is closed, is already being updated,
    /// or does not have a root view of type `V`.
    pub fn entity<C>(&self, cx: &C) -> Result<Entity<V>>
    where
        C: AppContext,
    {
        cx.read_window(self, |root_view, _cx| root_view)
    }

    /// Check if this window is 'active'.
    ///
    /// Will return `None` if the window is closed or currently
    /// borrowed.
    pub fn is_active(&self, cx: &mut App) -> Option<bool> {
        cx.update_window(self.any_handle, |_, window, _| window.is_window_active())
            .ok()
    }
}

impl<V> Copy for WindowHandle<V> {}

impl<V> Clone for WindowHandle<V> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<V> PartialEq for WindowHandle<V> {
    fn eq(&self, other: &Self) -> bool {
        self.any_handle == other.any_handle
    }
}

impl<V> Eq for WindowHandle<V> {}

impl<V> Hash for WindowHandle<V> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.any_handle.hash(state);
    }
}

impl<V: 'static> From<WindowHandle<V>> for AnyWindowHandle {
    fn from(val: WindowHandle<V>) -> Self {
        val.any_handle
    }
}

/// A handle to a window with any root view type, which can be downcast to a window with a specific root view type.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub struct AnyWindowHandle {
    pub(crate) id: WindowId,
    state_type: TypeId,
    root_entity_type_name: &'static str,
}

impl AnyWindowHandle {
    /// Creates a view in this window. Panics if the window is unavailable.
    #[cfg(any(test, feature = "test-support"))]
    #[track_caller]
    pub fn build_entity<V: Render + 'static>(
        &self,
        cx: &mut impl AppContext,
        build_view: impl FnOnce(&mut Window, &mut Context<V>) -> V,
    ) -> Entity<V> {
        self.update(cx, |_, window, cx| cx.new(|cx| build_view(window, cx)))
            .expect("failed to build entity in test window")
    }

    /// Get the ID of this window.
    pub fn window_id(&self) -> WindowId {
        self.id
    }

    /// Returns the name of the window's declared root entity type.
    pub fn root_entity_type_name(&self) -> &'static str {
        self.root_entity_type_name
    }

    /// Attempt to convert this handle to a window handle with a specific root view type.
    /// If the types do not match, this will return `None`.
    pub fn downcast<T: 'static>(&self) -> Option<WindowHandle<T>> {
        if TypeId::of::<T>() == self.state_type {
            Some(WindowHandle {
                any_handle: *self,
                state_type: PhantomData,
            })
        } else {
            None
        }
    }

    /// Updates the state of the root view of this window.
    ///
    /// This will fail if the window has been closed.
    #[track_caller]
    pub fn update<C, R>(
        self,
        cx: &mut C,
        update: impl FnOnce(AnyView, &mut Window, &mut App) -> R,
    ) -> Result<R>
    where
        C: AppContext,
    {
        cx.update_window(self, update)
    }

    /// Read the state of the root view of this window.
    ///
    /// This will fail if the window has been closed.
    pub fn read<T, C, R>(self, cx: &C, read: impl FnOnce(Entity<T>, &App) -> R) -> Result<R>
    where
        C: AppContext,
        T: 'static,
    {
        let view = self
            .downcast::<T>()
            .context("the type of the window's root view has changed")?;

        cx.read_window(&view, read)
    }
}

impl HasWindowHandle for Window {
    fn window_handle(&self) -> Result<raw_window_handle::WindowHandle<'_>, HandleError> {
        self.platform_window.window_handle()
    }
}

impl HasDisplayHandle for Window {
    fn display_handle(
        &self,
    ) -> std::result::Result<raw_window_handle::DisplayHandle<'_>, HandleError> {
        self.platform_window.display_handle()
    }
}

/// An identifier for an [`Element`].
///
/// Can be constructed with a string, a number, or both, as well
/// as other internal representations.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum ElementId {
    /// The ID of a View element
    View(EntityId),
    /// An integer ID.
    Integer(u64),
    /// A string based ID.
    Name(SharedString),
    /// A UUID.
    Uuid(Uuid),
    /// An ID that's equated with a focus handle.
    FocusHandle(FocusId),
    /// A combination of a name and an integer.
    NamedInteger(SharedString, u64),
    /// A path.
    Path(Arc<std::path::Path>),
    /// A code location.
    CodeLocation(core::panic::Location<'static>),
    /// A labeled child of an element.
    NamedChild(Arc<ElementId>, SharedString),
    /// A byte array ID (used for text-anchors)
    OpaqueId([u8; 20]),
}

impl ElementId {
    /// Constructs an `ElementId::NamedInteger` from a name and `usize`.
    pub fn named_usize(name: impl Into<SharedString>, integer: usize) -> ElementId {
        Self::NamedInteger(name.into(), integer as u64)
    }
}

impl Display for ElementId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ElementId::View(entity_id) => write!(f, "view-{}", entity_id)?,
            ElementId::Integer(ix) => write!(f, "{}", ix)?,
            ElementId::Name(name) => write!(f, "{}", name)?,
            ElementId::FocusHandle(_) => write!(f, "FocusHandle")?,
            ElementId::NamedInteger(s, i) => write!(f, "{}-{}", s, i)?,
            ElementId::Uuid(uuid) => write!(f, "{}", uuid)?,
            ElementId::Path(path) => write!(f, "{}", path.display())?,
            ElementId::CodeLocation(location) => write!(f, "{}", location)?,
            ElementId::NamedChild(id, name) => write!(f, "{}-{}", id, name)?,
            ElementId::OpaqueId(opaque_id) => write!(f, "{:x?}", opaque_id)?,
        }

        Ok(())
    }
}

impl TryInto<SharedString> for ElementId {
    type Error = anyhow::Error;

    fn try_into(self) -> anyhow::Result<SharedString> {
        if let ElementId::Name(name) = self {
            Ok(name)
        } else {
            anyhow::bail!("element id is not string")
        }
    }
}

impl From<u64> for ElementId {
    fn from(id: u64) -> Self {
        ElementId::Integer(id)
    }
}

impl From<usize> for ElementId {
    fn from(id: usize) -> Self {
        ElementId::Integer(id as u64)
    }
}

impl From<i32> for ElementId {
    fn from(id: i32) -> Self {
        Self::Integer(id as u64)
    }
}

impl From<SharedString> for ElementId {
    fn from(name: SharedString) -> Self {
        ElementId::Name(name)
    }
}

impl From<String> for ElementId {
    fn from(name: String) -> Self {
        ElementId::Name(name.into())
    }
}

impl From<Arc<str>> for ElementId {
    fn from(name: Arc<str>) -> Self {
        ElementId::Name(name.into())
    }
}

impl From<Arc<std::path::Path>> for ElementId {
    fn from(path: Arc<std::path::Path>) -> Self {
        ElementId::Path(path)
    }
}

impl From<&'static str> for ElementId {
    fn from(name: &'static str) -> Self {
        ElementId::Name(SharedString::new_static(name))
    }
}

impl<'a> From<&'a FocusHandle> for ElementId {
    fn from(handle: &'a FocusHandle) -> Self {
        ElementId::FocusHandle(handle.id)
    }
}

impl From<(&'static str, EntityId)> for ElementId {
    fn from((name, id): (&'static str, EntityId)) -> Self {
        ElementId::NamedInteger(SharedString::new_static(name), id.as_u64())
    }
}

impl From<(&'static str, usize)> for ElementId {
    fn from((name, id): (&'static str, usize)) -> Self {
        ElementId::NamedInteger(SharedString::new_static(name), id as u64)
    }
}

impl From<(SharedString, usize)> for ElementId {
    fn from((name, id): (SharedString, usize)) -> Self {
        ElementId::NamedInteger(name, id as u64)
    }
}

impl From<(&'static str, u64)> for ElementId {
    fn from((name, id): (&'static str, u64)) -> Self {
        ElementId::NamedInteger(SharedString::new_static(name), id)
    }
}

impl From<Uuid> for ElementId {
    fn from(value: Uuid) -> Self {
        Self::Uuid(value)
    }
}

impl From<(&'static str, u32)> for ElementId {
    fn from((name, id): (&'static str, u32)) -> Self {
        ElementId::NamedInteger(SharedString::new_static(name), u64::from(id))
    }
}

impl<T: Into<SharedString>> From<(ElementId, T)> for ElementId {
    fn from((id, name): (ElementId, T)) -> Self {
        ElementId::NamedChild(Arc::new(id), name.into())
    }
}

impl From<&'static core::panic::Location<'static>> for ElementId {
    fn from(location: &'static core::panic::Location<'static>) -> Self {
        ElementId::CodeLocation(*location)
    }
}

impl From<[u8; 20]> for ElementId {
    fn from(opaque_id: [u8; 20]) -> Self {
        ElementId::OpaqueId(opaque_id)
    }
}

/// A rectangle to be rendered in the window at the given position and size.
/// Passed as an argument [`Window::paint_quad`].
#[derive(Clone)]
pub struct PaintQuad {
    /// The bounds of the quad within the window.
    pub bounds: Bounds<Pixels>,
    /// The radii of the quad's corners.
    pub corner_radii: Corners<Pixels>,
    /// The background color of the quad.
    pub background: Background,
    /// The widths of the quad's borders.
    pub border_widths: Edges<Pixels>,
    /// The color of the quad's borders.
    pub border_color: Hsla,
    /// The style of the quad's borders.
    pub border_style: BorderStyle,
}

impl PaintQuad {
    /// Sets the corner radii of the quad.
    pub fn corner_radii(self, corner_radii: impl Into<Corners<Pixels>>) -> Self {
        PaintQuad {
            corner_radii: corner_radii.into(),
            ..self
        }
    }

    /// Sets the border widths of the quad.
    pub fn border_widths(self, border_widths: impl Into<Edges<Pixels>>) -> Self {
        PaintQuad {
            border_widths: border_widths.into(),
            ..self
        }
    }

    /// Sets the border color of the quad.
    pub fn border_color(self, border_color: impl Into<Hsla>) -> Self {
        PaintQuad {
            border_color: border_color.into(),
            ..self
        }
    }

    /// Sets the background color of the quad.
    pub fn background(self, background: impl Into<Background>) -> Self {
        PaintQuad {
            background: background.into(),
            ..self
        }
    }
}

/// Creates a quad with the given parameters.
pub fn quad(
    bounds: Bounds<Pixels>,
    corner_radii: impl Into<Corners<Pixels>>,
    background: impl Into<Background>,
    border_widths: impl Into<Edges<Pixels>>,
    border_color: impl Into<Hsla>,
    border_style: BorderStyle,
) -> PaintQuad {
    PaintQuad {
        bounds,
        corner_radii: corner_radii.into(),
        background: background.into(),
        border_widths: border_widths.into(),
        border_color: border_color.into(),
        border_style,
    }
}

/// Creates a filled quad with the given bounds and background color.
pub fn fill(bounds: impl Into<Bounds<Pixels>>, background: impl Into<Background>) -> PaintQuad {
    PaintQuad {
        bounds: bounds.into(),
        corner_radii: (0.).into(),
        background: background.into(),
        border_widths: (0.).into(),
        border_color: transparent_black(),
        border_style: BorderStyle::default(),
    }
}

/// Creates a rectangle outline with the given bounds, border color, and a 1px border width
pub fn outline(
    bounds: impl Into<Bounds<Pixels>>,
    border_color: impl Into<Hsla>,
    border_style: BorderStyle,
) -> PaintQuad {
    PaintQuad {
        bounds: bounds.into(),
        corner_radii: (0.).into(),
        background: transparent_black().into(),
        border_widths: (1.).into(),
        border_color: border_color.into(),
        border_style,
    }
}

#[inline(never)]
fn with_element_arena_erased(callback: &mut dyn FnMut(&mut Arena)) -> Result<(), AccessError> {
    if let Some(arena_pointer) = CURRENT_ELEMENT_ARENA.try_with(Cell::get)? {
        // SAFETY: The pointer is valid for the duration of the draw operation
        // that set it, and we're being called during that same draw.
        let arena_cell = unsafe { &*arena_pointer };
        callback(&mut arena_cell.borrow_mut());
        Ok(())
    } else {
        ELEMENT_ARENA.try_with(|arena| callback(&mut arena.borrow_mut()))
    }
}

#[cfg(test)]
mod tests {
    use futures::channel::oneshot;
    use std::{
        cell::{Cell, RefCell},
        path::PathBuf,
        rc::Rc,
        sync::Arc,
        time::Duration,
    };

    use crate::executor::TaskExt as _;
    use crate::{
        AnyWindowHandle, AppContext as _, BackGestureEvent, BackGesturePhase, Bounds,
        ClipboardItem, ContentMask, Context, Corners, CursorStyle, DispatchPhase, DragMoveEvent,
        Empty, Entity, ExternalContent, ExternalContentKinds, ExternalDragPayload, ExternalPaths,
        FileDragPaths, FileDropEvent, FocusHandle, InputEvent as _, InteractiveElement as _,
        IntoElement, KeyDownEvent, Keystroke, LongPressEvent, Modifiers, MouseButton,
        MouseDownEvent, MouseMoveEvent, MouseUpEvent, ParentElement, Pixels, PlatformInput, Point,
        Render, RequestFrameOptions, ScaledPixels, StatefulInteractiveElement as _, Styled,
        TestAppContext, TextDrag, ThermalState, TouchDragEvent, TouchEvent, TouchId, TouchPhase,
        Underline, UnderlineStyle, Window, WindowAppearance, WindowBounds, WindowOptions, canvas,
        div, hsla, point, prelude::FluentBuilder as _, px, size,
    };

    #[gpui::test]
    fn borrowed_and_owned_element_state_share_a_slot(cx: &mut TestAppContext) {
        struct Counter(usize);

        cx.add_empty_window()
            .draw(Point::default(), size(px(10.), px(10.)), |_, _| {
                canvas(
                    |_, window, _| {
                        window.with_global_id("counter".into(), |id, window| {
                            window.with_element_state_mut(id, |slot, _| {
                                assert!(slot.is_none());
                                *slot = Some(Counter(1));
                            });
                        });
                    },
                    |_, _, window, _| {
                        window.with_global_id("counter".into(), |id, window| {
                            window.with_element_state::<Counter, _>(id, |state, _| {
                                ((), Counter(state.unwrap().0 + 1))
                            });
                            let count =
                                window.with_element_state_mut::<Counter, _>(id, |slot, _| {
                                    let state = slot.as_mut().unwrap();
                                    state.0 += 1;
                                    state.0
                                });
                            assert_eq!(count, 3);
                        });
                    },
                )
            });
    }

    #[gpui::test]
    #[should_panic(expected = "element state must be initialized")]
    fn borrowed_element_state_cannot_be_left_empty(cx: &mut TestAppContext) {
        cx.add_empty_window()
            .draw(Point::default(), size(px(10.), px(10.)), |_, _| {
                canvas(
                    |_, window, _| {
                        window.with_global_id("empty".into(), |id, window| {
                            window.with_element_state_mut::<usize, _>(id, |_, _| {});
                        });
                    },
                    |_, _, _, _| {},
                )
            });
    }

    #[gpui::test]
    fn test_dropped_focus_handle_blurs_only_its_windows(cx: &mut TestAppContext) {
        let windows = [
            cx.add_window(|_, _| EmptyView),
            cx.add_window(|_, _| EmptyView),
            cx.add_window(|_, _| EmptyView),
            cx.add_window(|_, _| EmptyView),
            cx.add_window(|_, _| EmptyView),
        ];
        let (handle, other_handle, survivor) =
            cx.update(|cx| (cx.focus_handle(), cx.focus_handle(), cx.focus_handle()));
        for window in &windows[..2] {
            window
                .update(cx, |_, window, cx| window.focus(&handle, cx))
                .expect("window exists");
        }
        windows[2]
            .update(cx, |_, window, cx| window.focus(&other_handle, cx))
            .expect("window exists");
        let survivor_generation = windows[3]
            .update(cx, |_, window, cx| {
                window.focus(&survivor, cx);
                window.focus_generation()
            })
            .expect("window exists");
        let unfocused_generation = windows[4]
            .update(cx, |_, window, _| window.focus_generation())
            .expect("window exists");

        cx.update(|cx| {
            for _ in 0..1_000 {
                drop(cx.focus_handle());
            }
            drop((handle, other_handle));
        });
        for window in &windows[..3] {
            window
                .update(cx, |_, window, _| assert_eq!(window.focus, None))
                .expect("window exists");
        }
        windows[3]
            .update(cx, |_, window, cx| {
                assert_eq!(window.focused(cx).as_ref(), Some(&survivor));
                assert_eq!(window.focus_generation(), survivor_generation);
            })
            .expect("window exists");
        windows[4]
            .update(cx, |_, window, _| {
                assert_eq!(window.focus, None);
                assert_eq!(window.focus_generation(), unfocused_generation);
            })
            .expect("window exists");
    }

    #[gpui::test]
    fn test_native_close_defers_app_access(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| EmptyView);
        let platform_window = cx.platform().expect_window(window.into());
        cx.update(|app| {
            platform_window.simulate_close();
            assert!(app.windows.contains_key(window.window_id()));
        });
        cx.run_until_parked();
        assert!(!cx.windows().contains(&window.into()));
    }

    #[cfg(feature = "profiler")]
    #[gpui::test]
    fn test_frame_requests_and_skips_are_journaled(cx: &mut TestAppContext) {
        use crate::FrameRequestSource;
        use crate::profiler::journal::{
            self, ForegroundJournalEntry, FrameSkipReason, IntervalBoundary,
        };

        let window = cx.add_window(|_, _| EmptyView);
        let platform_window = cx.platform().expect_window(window.into());
        platform_window.simulate_active_status_change(true);
        platform_window.simulate_frame_request(RequestFrameOptions::default());
        let (journal, _guard) =
            journal::install_test_foreground_journal(64, 4, cx.executor().into());
        let mut collector = journal.collector();

        for (signal_at, source) in [
            (
                Some(cx.executor().now()),
                FrameRequestSource::NativeCallback,
            ),
            (Some(cx.executor().now()), FrameRequestSource::LocalSchedule),
            (None, FrameRequestSource::NativeCallback),
        ] {
            platform_window.simulate_frame_request(RequestFrameOptions {
                signal_at,
                signal_source: source,
                require_presentation: true,
                ..Default::default()
            });
            let entries = collector.collect_unseen().entries;
            let signal_index = entries
                .iter()
                .position(|entry| {
                    matches!(
                        entry,
                        ForegroundJournalEntry::PlatformSignal(signal)
                            if signal.window_id == window.window_id()
                                && signal.signal_at == signal_at
                                && signal.source == source
                                && signal_at.is_none_or(|at| signal.handled_at >= at)
                    )
                })
                .expect("frame request metadata");
            let skip_index = entries
                .iter()
                .position(|entry| {
                    matches!(
                        entry,
                        ForegroundJournalEntry::Boundary(IntervalBoundary::FrameSkipped(skipped))
                            if skipped.window_id == window.window_id()
                                && skipped.reason == FrameSkipReason::NoRenderNeeded
                    )
                })
                .expect("completed no-render boundary");
            assert!(signal_index < skip_index);
        }
    }

    #[cfg(feature = "profiler")]
    #[gpui::test]
    fn test_frame_demand_survives_throttling(cx: &mut TestAppContext) {
        use crate::profiler::journal::{
            self, ForegroundJournalEntry, FrameSkipReason, IntervalBoundary,
        };
        use gpui_scheduler::Instant;

        let (journal, _guard) =
            journal::install_test_foreground_journal(256, 4, cx.executor().into());
        let mut collector = journal.collector();
        for (initially_dirty, schedule_callback) in [(true, false), (false, true)] {
            // Keep the throttle closed without depending on short wall-clock deadlines.
            let window = cx
                .application_handle()
                .open_window(
                    WindowOptions {
                        inactive_frame_interval: Some(Duration::from_secs(3600)),
                        ..Default::default()
                    },
                    |_, cx| cx.new(|_| EmptyView),
                )
                .expect("open inactive test window");
            let platform_window = cx.platform().expect_window(window.into());
            platform_window.simulate_active_status_change(false);
            platform_window.simulate_frame_request(RequestFrameOptions::default());
            let callback_ran = Rc::new(Cell::new(false));
            let draws_before = window
                .update(cx, |_, window, _| {
                    let draws_before = window
                        .frame_duration_snapshot()
                        .draw_duration_histogram
                        .len();
                    if initially_dirty {
                        window.refresh();
                    }
                    if schedule_callback {
                        window.on_next_frame({
                            let callback_ran = callback_ran.clone();
                            move |window, _| {
                                callback_ran.set(true);
                                window.refresh();
                            }
                        });
                    }
                    draws_before
                })
                .expect("schedule throttled frame");
            // Skips only seal retained work, so give the throttled skip some.
            let input_at = Instant::now();
            journal::record_input(journal::InputTiming {
                kind: "test",
                start: input_at,
                end: input_at,
                caused_invalidation: false,
            });
            collector.collect_unseen();
            let wakes_before = platform_window.frame_wake_count();
            platform_window.simulate_frame_request(RequestFrameOptions {
                signal_at: Some(Instant::now()),
                ..Default::default()
            });
            window
                .update(cx, |_, window, _| {
                    assert_eq!(
                        window
                            .frame_duration_snapshot()
                            .draw_duration_histogram
                            .len(),
                        draws_before,
                    );
                })
                .expect("inspect deferred frame");
            assert!(!callback_ran.get());
            assert!(platform_window.frame_scheduled());
            assert!(platform_window.frame_wake_count() > wakes_before);
            assert!(collector.collect_unseen().entries.iter().any(|entry| {
                matches!(
                    entry,
                    ForegroundJournalEntry::Boundary(IntervalBoundary::FrameSkipped(skipped))
                        if skipped.window_id == window.window_id()
                            && skipped.reason == FrameSkipReason::InactiveFrameRateLimit
                )
            }));
            platform_window.simulate_frame_request(RequestFrameOptions {
                signal_at: Some(Instant::now()),
                require_presentation: true,
                ..Default::default()
            });
            window
                .update(cx, |_, window, _| {
                    assert_eq!(
                        window
                            .frame_duration_snapshot()
                            .draw_duration_histogram
                            .len(),
                        draws_before + 1,
                    );
                })
                .expect("inspect presented frame");
            assert_eq!(callback_ran.get(), schedule_callback);
        }
    }

    #[cfg(feature = "profiler")]
    #[gpui::test]
    fn test_deferred_presentation_retries_without_redraw_and_journals_once(
        cx: &mut TestAppContext,
    ) {
        use crate::DrawOutcome;
        use crate::profiler::journal::{
            self, ForegroundJournalEntry as Entry, FrameSkipReason, IntervalBoundary as Boundary,
        };
        use gpui_scheduler::Instant;

        let (journal, _guard) =
            journal::install_test_foreground_journal(256, 4, cx.executor().into());
        let mut collector = journal.collector();

        // Use an inactive window with a long throttle interval so retrying a
        // deferred presentation also proves it bypasses throttling.
        let options = WindowOptions {
            inactive_frame_interval: Some(Duration::from_secs(3600)),
            ..Default::default()
        };
        let window = cx
            .application_handle()
            .open_window(options, |_, cx| cx.new(|_| EmptyView))
            .expect("open inactive test window");
        let platform_window = cx.platform().expect_window(window.into());
        let window_id = window.window_id();
        let request_frame = |require_presentation| {
            platform_window.simulate_frame_request(RequestFrameOptions {
                signal_at: Some(Instant::now()),
                require_presentation,
                ..Default::default()
            });
        };
        platform_window.simulate_active_status_change(false);
        request_frame(true);

        let sample_counts = |cx: &mut TestAppContext| {
            window
                .update(cx, |_, w, _| {
                    let s = w.frame_duration_snapshot();
                    (
                        s.draw_duration_histogram.len(),
                        s.dirty_to_present_histogram.len(),
                    )
                })
                .expect("read frame duration snapshot")
        };
        let is_presented = |e: &Entry| matches!(e, Entry::Boundary(Boundary::Presented(p)) if p.frame.window_id == window_id);
        let is_no_render = |e: &Entry| matches!(e, Entry::Boundary(Boundary::FrameSkipped(s)) if s.reason == FrameSkipReason::NoRenderNeeded);

        let (draws_before, presents_before) = sample_counts(cx);
        window.update(cx, |_, w, _| w.refresh()).unwrap();
        collector.collect_unseen();

        // Tick 1 builds the scene, then defers presentation in the backend.
        platform_window.set_next_draw_outcome(DrawOutcome::Deferred);
        let draw_calls = platform_window.draw_count();
        let wakes_before = platform_window.frame_wake_count();
        request_frame(true);

        assert_eq!(platform_window.draw_count(), draw_calls + 1);
        assert!(platform_window.frame_wake_count() > wakes_before);
        assert_eq!(sample_counts(cx), (draws_before + 1, presents_before));
        let deferred = collector.collect_unseen().entries;
        assert!(deferred.iter().any(|e| matches!(
            e,
            Entry::PresentationDeferred { window_id: id, .. } if *id == window_id
        )));
        assert!(!deferred.iter().any(|e| is_presented(e) || is_no_render(e)));

        // Tick 2 arrives immediately while inactive with no invalidation or
        // `require_presentation`: it must bypass throttling and present without redrawing.
        let wakes_before_retry = platform_window.frame_wake_count();
        request_frame(false);

        assert_eq!(platform_window.draw_count(), draw_calls + 2);
        assert_eq!(platform_window.frame_wake_count(), wakes_before_retry);
        assert_eq!(sample_counts(cx), (draws_before + 1, presents_before + 1));
        let presented = collector.collect_unseen().entries;
        assert_eq!(presented.iter().filter(|e| is_presented(e)).count(), 1);
        assert!(!presented.iter().any(is_no_render));

        // Tick 3 without invalidation stays idle.
        request_frame(false);
        assert_eq!(platform_window.draw_count(), draw_calls + 2);
    }

    #[cfg(feature = "profiler")]
    #[gpui::test]
    fn test_unchanged_frame_is_not_presented_or_retried(cx: &mut TestAppContext) {
        let window = cx
            .application_handle()
            .open_window(WindowOptions::default(), |_, cx| cx.new(|_| EmptyView))
            .expect("open test window");
        let platform_window = cx.platform().expect_window(window.into());
        // An inactive window would throttle the frames instead.
        platform_window.simulate_active_status_change(true);
        let request_frame = |require_presentation| {
            platform_window.simulate_frame_request(RequestFrameOptions {
                require_presentation,
                ..Default::default()
            });
        };
        let drawn_and_presented = |cx: &mut TestAppContext| {
            window
                .update(cx, |_, w, _| {
                    let s = w.frame_duration_snapshot();
                    (
                        s.draw_duration_histogram.len(),
                        s.dirty_to_present_histogram.len(),
                    )
                })
                .expect("read frame duration snapshot")
        };
        window.update(cx, |_, w, _| w.refresh()).unwrap();
        request_frame(true);
        let (drawn, presented) = drawn_and_presented(cx);
        let submitted = platform_window.draw_count();

        // The rebuilt scene is already on screen, so it isn't submitted.
        platform_window.keep_unchanged_frames(true);
        window.update(cx, |_, w, _| w.refresh()).unwrap();
        request_frame(false);
        assert_eq!(drawn_and_presented(cx), (drawn + 1, presented));
        assert_eq!(platform_window.draw_count(), submitted);

        // Nothing is left to present on the next tick.
        request_frame(false);
        assert_eq!(drawn_and_presented(cx), (drawn + 1, presented));
        assert_eq!(platform_window.draw_count(), submitted);

        // A platform that asks for a presentation gets one.
        window.update(cx, |_, w, _| w.refresh()).unwrap();
        request_frame(true);
        assert_eq!(drawn_and_presented(cx), (drawn + 2, presented + 1));
        assert_eq!(platform_window.draw_count(), submitted + 1);
    }

    #[cfg(feature = "profiler")]
    #[gpui::test]
    fn test_throttled_input_records_no_input_latency(cx: &mut TestAppContext) {
        struct NotifiesOnMouseMove;

        impl Render for NotifiesOnMouseMove {
            fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
                div()
                    .size_full()
                    .on_mouse_move(cx.listener(|_, _, _, cx| cx.notify()))
            }
        }

        let window = cx
            .application_handle()
            .open_window(
                WindowOptions {
                    // Keep the throttle closed without depending on short
                    // wall-clock deadlines.
                    inactive_frame_interval: Some(Duration::from_secs(3600)),
                    ..Default::default()
                },
                |_, cx| cx.new(|_| NotifiesOnMouseMove),
            )
            .expect("open test window");
        let platform_window = cx.platform().expect_window(window.into());
        let unthrottled_frame = RequestFrameOptions {
            require_presentation: true,
            ..Default::default()
        };
        let move_mouse = |x| {
            platform_window.simulate_input(PlatformInput::MouseMove(MouseMoveEvent {
                position: point(px(x), px(10.)),
                pressed_button: None,
                modifiers: Default::default(),
            }));
        };
        // Input latency, dirty-to-present and draw sample counts.
        let samples = |cx: &mut TestAppContext| {
            window
                .update(cx, |_, window, _| {
                    let frames = window.frame_duration_snapshot();
                    (
                        window.input_latency_snapshot().latency_histogram.len(),
                        frames.dirty_to_present_histogram.len(),
                        frames.draw_duration_histogram.len(),
                    )
                })
                .expect("read window profiler")
        };

        platform_window.simulate_active_status_change(false);
        platform_window.simulate_frame_request(unthrottled_frame);
        let (_, dirty_before, draws_before) = samples(cx);

        move_mouse(10.);
        platform_window.simulate_frame_request(RequestFrameOptions::default());
        assert_eq!(
            samples(cx),
            (0, dirty_before, draws_before),
            "the inactive window's frame should be throttled"
        );
        move_mouse(20.);
        platform_window.simulate_frame_request(unthrottled_frame);
        assert_eq!(samples(cx), (0, dirty_before, draws_before + 1));

        platform_window.simulate_active_status_change(true);
        platform_window.simulate_frame_request(unthrottled_frame);
        move_mouse(30.);
        platform_window.simulate_frame_request(RequestFrameOptions::default());
        let (input_samples, dirty_samples, _) = samples(cx);
        assert_eq!(input_samples, 1);
        assert!(dirty_samples > dirty_before);
    }

    /// A stale cache is only visible if the snapshot reports GPUI's cached
    /// value separately from what the platform reports now.
    #[gpui::test]
    fn test_debug_state_reports_cached_and_platform_values(cx: &mut TestAppContext) {
        use crate::WindowVisibility;

        let window = cx.add_window(|_, _| EmptyView);
        let window_id = window.window_id().as_u64();
        let window_state = |cx: &mut TestAppContext| {
            let state = cx.update(|cx| cx.debug_state());
            state["windows"]
                .as_array()
                .and_then(|windows| windows.iter().find(|window| window["id"] == window_id))
                .cloned()
                .expect("the open window is listed")
        };

        let state = window_state(cx);
        assert_eq!(state["visibility"]["cached"], "Visible");
        assert_eq!(state["visibility"]["platform"], "Visible");

        cx.platform()
            .expect_window(window.into())
            .simulate_visibility_change(WindowVisibility::Hidden);
        let state = window_state(cx);
        assert_eq!(state["visibility"]["cached"], "Hidden");
        assert_eq!(state["visibility"]["platform"], "Hidden");
    }

    /// Visibility transitions reach observers exactly once each, with the new
    /// state already stored on the window, and never wake the platform for a
    /// frame: the platform requests one itself when it resumes presenting.
    #[gpui::test]
    fn test_window_visibility(cx: &mut TestAppContext) {
        use crate::WindowVisibility;

        let window = cx.add_window(|_, _| EmptyView);
        let observed = Rc::new(RefCell::new(Vec::new()));
        let _subscription = window
            .update(cx, {
                let observed = observed.clone();
                move |_, window, _| {
                    assert_eq!(window.visibility(), WindowVisibility::Visible);
                    assert!(window.is_visible());
                    window.observe_window_visibility(move |visibility, window, _| {
                        assert_eq!(window.visibility(), visibility);
                        observed.borrow_mut().push(visibility);
                    })
                }
            })
            .unwrap();
        let test_window = cx.platform().expect_window(window.into());
        let frame_wake_count = test_window.frame_wake_count();

        test_window.simulate_visibility_change(WindowVisibility::Hidden);
        assert_eq!(*observed.borrow(), [WindowVisibility::Hidden]);
        window
            .update(cx, |_, window, _| assert!(!window.is_visible()))
            .unwrap();

        // Platforms may report the same state again; observers only see changes.
        test_window.simulate_visibility_change(WindowVisibility::Hidden);
        assert_eq!(observed.borrow().len(), 1);

        test_window.simulate_visibility_change(WindowVisibility::Visible);
        assert_eq!(
            *observed.borrow(),
            [WindowVisibility::Hidden, WindowVisibility::Visible]
        );
        window
            .update(cx, |_, window, _| assert!(window.is_visible()))
            .unwrap();
        assert_eq!(test_window.frame_wake_count(), frame_wake_count);
    }

    #[gpui::test]
    fn bounds_observer_does_not_keep_its_view_alive(cx: &mut TestAppContext) {
        let mut cx = cx.add_empty_window();
        let view =
            cx.update(|window, cx| cx.new(|cx| cx.observe_window_bounds(window, |_, _, _| {})));
        let weak = view.downgrade();
        drop(view);
        cx.update(|_, _| {});
        weak.assert_released();
    }

    /// App learns display state from the platform's display notifications,
    /// and a window from the platform's report of which display it is on.
    #[gpui::test]
    fn test_display_tracking(cx: &mut TestAppContext) {
        use crate::{DisplayChanges, DisplayEvent, DisplayId, Subscription};

        let sixty_hertz = Duration::from_secs(1) / 60;
        let one_hundred_twenty_hertz = Duration::from_secs(1) / 120;
        let one_hundred_forty_four_hertz = Duration::from_secs(1) / 144;

        let display_events = Rc::new(RefCell::new(Vec::new()));
        let _display_subscription = cx.update({
            let display_events = display_events.clone();
            move |cx| cx.observe_displays(move |event, _| display_events.borrow_mut().push(event))
        });

        let window = cx.add_window(|window, cx| DisplayTracker {
            refresh_intervals: Vec::new(),
            _subscription: cx.observe_window_display(
                window,
                |tracker: &mut DisplayTracker, window, cx| {
                    tracker.refresh_intervals.push(window.refresh_interval(cx));
                },
            ),
        });
        let window_notifications = Rc::new(RefCell::new(Vec::new()));
        let _window_subscription = window
            .update(cx, {
                let window_notifications = window_notifications.clone();
                move |_, window, cx| {
                    assert_eq!(window.refresh_interval(cx), Some(sixty_hertz));
                    window.observe_window_display(move |window, cx| {
                        window_notifications
                            .borrow_mut()
                            .push((window.display_id, window.refresh_interval(cx)));
                    })
                }
            })
            .unwrap();
        let test_window = cx.platform().expect_window(window.into());

        // The window may hear that it moved before App hears the display was
        // connected. App learns about the display before the window's
        // observers run, and the platform's later notification changes
        // nothing.
        cx.platform()
            .connect_display(DisplayId(2), Some(one_hundred_twenty_hertz));
        test_window.simulate_move_to_display(DisplayId(2));
        assert_eq!(
            window_notifications.take(),
            [(Some(DisplayId(2)), Some(one_hundred_twenty_hertz))]
        );
        assert_eq!(display_events.take(), [DisplayEvent::Added(DisplayId(2))]);
        cx.platform()
            .simulate_display_refresh_interval_change(DisplayId(2), Some(one_hundred_twenty_hertz));
        assert!(window_notifications.borrow().is_empty());

        // Platforms may report a move that isn't one.
        test_window.simulate_move_to_display(DisplayId(2));
        assert!(window_notifications.borrow().is_empty());

        cx.platform().simulate_display_refresh_interval_change(
            DisplayId(2),
            Some(one_hundred_forty_four_hertz),
        );
        assert_eq!(
            window_notifications.take(),
            [(Some(DisplayId(2)), Some(one_hundred_forty_four_hertz))]
        );

        // Changes to a display the window isn't on don't notify it.
        cx.platform()
            .simulate_display_refresh_interval_change(DisplayId(1), Some(one_hundred_twenty_hertz));
        cx.platform().simulate_display_removed(DisplayId(1));
        assert!(window_notifications.borrow().is_empty());

        assert_eq!(
            display_events.take(),
            [
                DisplayEvent::Changed {
                    id: DisplayId(2),
                    changes: DisplayChanges::REFRESH_INTERVAL,
                },
                DisplayEvent::Changed {
                    id: DisplayId(1),
                    changes: DisplayChanges::REFRESH_INTERVAL,
                },
                DisplayEvent::Removed(DisplayId(1)),
            ]
        );
        window
            .update(cx, |tracker, _, _| {
                assert_eq!(
                    tracker.refresh_intervals,
                    [
                        Some(one_hundred_twenty_hertz),
                        Some(one_hundred_forty_four_hertz)
                    ]
                );
            })
            .unwrap();

        struct DisplayTracker {
            refresh_intervals: Vec<Option<Duration>>,
            _subscription: Subscription,
        }

        impl Render for DisplayTracker {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                Empty
            }
        }
    }

    #[test]
    fn default_bounds_uses_visible_bounds() {
        use crate::PlatformDisplay;

        #[derive(Debug)]
        struct Display(Bounds<Pixels>);

        impl PlatformDisplay for Display {
            fn id(&self) -> crate::DisplayId {
                crate::DisplayId::new(1)
            }

            fn uuid(&self) -> anyhow::Result<uuid::Uuid> {
                Ok(uuid::Uuid::nil())
            }

            fn bounds(&self) -> Bounds<Pixels> {
                Bounds::new(Point::default(), size(px(1920.), px(1080.)))
            }

            fn visible_bounds(&self) -> Bounds<Pixels> {
                self.0
            }

            fn refresh_interval(&self) -> Option<Duration> {
                None
            }
        }

        for (visible, expected) in [
            (
                Bounds::new(point(px(60.), px(38.)), size(px(1380.), px(862.))),
                Bounds::new(point(px(60.), px(38.)), size(px(1380.), px(862.))),
            ),
            (
                Bounds::new(point(px(80.), px(38.)), size(px(1840.), px(1042.))),
                Bounds::new(point(px(232.), px(38.)), size(px(1536.), px(1042.))),
            ),
            (
                Bounds::new(Point::default(), size(px(1700.), px(1080.))),
                Bounds::new(point(px(82.), px(0.)), size(px(1536.), px(1080.))),
            ),
        ] {
            let display = Display(visible);
            assert_eq!(display.default_bounds(), expected);
            assert_eq!(
                super::default_bounds(None, Some(&display)).get_bounds(),
                expected
            );
        }
    }

    #[gpui::test]
    fn test_window_set_bounds_and_stable_display_uuid(cx: &mut TestAppContext) {
        use crate::{Bounds, DisplayId, WindowBounds, WindowOptions, point, px, size};

        let second_id = DisplayId::new(2);
        let display_uuid = |cx: &mut TestAppContext, id| {
            cx.update(|cx| {
                cx.displays()
                    .into_iter()
                    .find(|display| display.id() == id)
                    .unwrap()
                    .uuid()
                    .unwrap()
            })
        };

        // Removing and re-adding the same simulated display keeps its UUID.
        cx.platform().simulate_display_added(second_id, None);
        let original_uuid = display_uuid(cx, second_id);
        cx.platform().simulate_display_removed(second_id);
        cx.platform().simulate_display_added(second_id, None);
        assert_eq!(original_uuid, display_uuid(cx, second_id));

        let moved_to = Rc::new(RefCell::new(Vec::new()));
        let observed_bounds = Rc::new(RefCell::new(Vec::new()));
        let window = cx.add_window({
            let observed_bounds = observed_bounds.clone();
            move |window, cx| {
                cx.observe_window_bounds(window, move |_, window, _| {
                    observed_bounds
                        .borrow_mut()
                        .push((window.bounds(), window.viewport_size()));
                })
                .detach();
                Empty
            }
        });
        let _display_sub = window
            .update(cx, {
                let moved_to = moved_to.clone();
                move |_, window, _| {
                    window.observe_window_display(move |window, cx| {
                        moved_to
                            .borrow_mut()
                            .push(window.display(cx).map(|display| display.id()));
                    })
                }
            })
            .unwrap();

        let apply_bounds = |cx: &mut TestAppContext, bounds, display_id| {
            window
                .update(cx, |_, window, _| window.set_bounds(bounds, display_id))
                .unwrap();
            cx.run_until_parked();
            window
                .update(cx, |_, window, cx| {
                    (
                        window.bounds(),
                        window.viewport_size(),
                        window.display(cx).map(|display| display.id()),
                    )
                })
                .unwrap()
        };

        // Cross-display move + resize updates bounds, viewport, and display.
        let target = Bounds::new(point(px(120.), px(80.)), size(px(1604.), px(1318.)));
        assert_eq!(
            apply_bounds(cx, target, Some(second_id)),
            (target, target.size, Some(second_id))
        );
        assert_eq!(*moved_to.borrow(), vec![Some(second_id)]);
        assert_eq!(observed_bounds.take(), vec![(target, target.size)]);

        // Same-display resize updates viewport_size and notifies bounds observers.
        let resized = Bounds::new(point(px(120.), px(80.)), size(px(900.), px(700.)));
        assert_eq!(
            apply_bounds(cx, resized, None),
            (resized, resized.size, Some(second_id))
        );
        assert_eq!(observed_bounds.take(), vec![(resized, resized.size)]);

        // Move-only update notifies bounds observers without changing viewport_size.
        let moved = Bounds::new(point(px(240.), px(160.)), resized.size);
        assert_eq!(
            apply_bounds(cx, moved, None),
            (moved, moved.size, Some(second_id))
        );
        assert_eq!(observed_bounds.take(), vec![(moved, moved.size)]);

        // Explicit disconnected display ID is a no-op.
        let missing = Bounds::new(point(px(15.), px(25.)), size(px(500.), px(400.)));
        assert_eq!(
            apply_bounds(cx, missing, Some(DisplayId::new(999))),
            (moved, moved.size, Some(second_id))
        );
        assert!(observed_bounds.borrow().is_empty());

        // Fullscreen windows ignore set_bounds rather than desyncing restore state.
        window
            .update(cx, |_, window, _| window.toggle_fullscreen())
            .unwrap();
        cx.run_until_parked();
        observed_bounds.borrow_mut().clear();
        let ignored = Bounds::new(point(px(10.), px(10.)), size(px(400.), px(300.)));
        assert_eq!(
            apply_bounds(cx, ignored, None),
            (moved, moved.size, Some(second_id))
        );
        assert!(observed_bounds.borrow().is_empty());

        // Opening a window targeting a specific display binds it to that display.
        let second_window = cx
            .application_handle()
            .open_window(
                WindowOptions {
                    window_bounds: Some(WindowBounds::Windowed(target)),
                    display_id: Some(second_id),
                    ..Default::default()
                },
                |_, cx| cx.new(|_| Empty),
            )
            .unwrap();
        let opened_display = second_window
            .update(cx, |_, window, cx| window.display(cx).map(|d| d.id()))
            .unwrap();
        assert_eq!(opened_display, Some(second_id));
    }

    #[gpui::test]
    fn windows_learns_which_display_the_app_named(cx: &mut TestAppContext) {
        use crate::DisplayId;

        let primary = cx.update(|cx| cx.primary_display().unwrap().id());
        let bounds = Bounds::new(point(px(20.), px(20.)), size(px(400.), px(300.)));
        // Saved bounds can be on another display. Only the Windows backend looks for it, and a
        // maximized window covers the primary display if the app named that one.
        let unnamed = (!cfg!(target_os = "windows")).then_some(primary);
        let disconnected = DisplayId::new(999);
        for (named, expected) in [
            (None, unnamed),
            (Some(primary), Some(primary)),
            (Some(disconnected), unnamed),
        ] {
            let options = WindowOptions {
                window_bounds: Some(WindowBounds::Maximized(bounds)),
                display_id: named,
                ..Default::default()
            };
            let window = cx
                .application_handle()
                .open_window(options, |_, cx| cx.new(|_| Empty))
                .unwrap();
            let window = cx.platform().expect_window(window.into());
            assert_eq!(window.requested_display_id(), expected, "named {named:?}");
        }
    }

    #[gpui::test]
    async fn test_window_opened_from_bounds_observer_uses_new_bounds(cx: &mut TestAppContext) {
        use crate::Subscription;

        struct BoundsObserver {
            _subscription: Subscription,
        }

        impl Render for BoundsObserver {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                Empty
            }
        }

        let opened_window = Rc::new(Cell::new(None));
        let window = cx.add_window({
            let opened_window = opened_window.clone();
            move |window, cx| BoundsObserver {
                _subscription: cx.observe_window_bounds(window, move |_, _, cx| {
                    opened_window.set(Some(
                        cx.open_window(WindowOptions::default(), |_, cx| cx.new(|_| EmptyView)),
                    ));
                }),
            }
        });
        window
            .update(cx, |_, window, _| window.activate_window())
            .unwrap();

        let new_size = size(px(400.), px(300.));
        cx.platform()
            .expect_window(window.into())
            .simulate_resize(new_size);

        let opened_window = opened_window
            .take()
            .expect("bounds observer should have requested a window")
            .await
            .expect("requested window should open");
        let opened_size = opened_window
            .update(cx, |_, window, _| window.bounds().size)
            .unwrap();
        assert_eq!(opened_size, new_size);
    }

    #[gpui::test]
    fn a_flick_during_a_fling_keeps_one_fling_step_per_frame(cx: &mut TestAppContext) {
        struct Page;

        impl Render for Page {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div()
                    .id("page")
                    .size_full()
                    .overflow_y_scroll()
                    .child(div().flex_none().h(px(100_000.)))
            }
        }

        let window = cx.add_window(|_, _| Page);
        let flick = |cx: &mut TestAppContext| {
            let started = cx.executor().now() - Duration::from_millis(80);
            for (step, y) in [300., 267., 234., 201., 200.].into_iter().enumerate() {
                let phase = match step {
                    0 => TouchPhase::Started,
                    4 => TouchPhase::Ended,
                    _ => TouchPhase::Moved,
                };
                let event = TouchEvent {
                    id: TouchId(1),
                    phase,
                    position: point(px(100.), px(y)),
                    predicted_position: None,
                    force: None,
                    timestamp: Some(started + Duration::from_millis(20) * step as u32),
                };
                cx.update_window(window.into(), |_, window, cx| {
                    window.dispatch_event(event.to_platform_input(), cx);
                })
                .unwrap();
            }
        };
        let callbacks_of_a_frame = |cx: &mut TestAppContext| {
            window
                .update(cx, |_, window, cx| {
                    let callbacks = window.next_frame_callbacks.take();
                    let count = callbacks.len();
                    for callback in callbacks {
                        callback(window, cx);
                    }
                    count
                })
                .unwrap()
        };

        flick(cx);
        let one_fling = callbacks_of_a_frame(cx);
        assert!(one_fling > 0);
        flick(cx);
        flick(cx);
        assert_eq!(callbacks_of_a_frame(cx), one_fling);
        assert_eq!(callbacks_of_a_frame(cx), one_fling);
    }

    #[gpui::test]
    fn a_prompt_is_drawn_when_opening_it_does_not_move_the_focus(cx: &mut TestAppContext) {
        struct Prompt(FocusHandle);

        impl crate::EventEmitter<crate::PromptResponse> for Prompt {}

        impl crate::Focusable for Prompt {
            fn focus_handle(&self, _: &crate::App) -> FocusHandle {
                self.0.clone()
            }
        }

        impl Render for Prompt {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div().debug_selector(|| "prompt".into()).size_full()
            }
        }

        cx.update(|cx| {
            cx.set_prompt_builder(|_, _, _, _, handle, window, cx| {
                let prompt = cx.new(|cx| Prompt(cx.focus_handle()));
                handle.with_view(prompt, window, cx)
            });
        });
        let window = cx.add_window(|_, _| Empty);
        let mut cx = crate::VisualTestContext::from_window(window.into(), cx);
        let draw_if_needed = |cx: &mut crate::VisualTestContext| {
            cx.run_until_parked();
            cx.update(|window, cx| {
                if window.invalidator.is_dirty() {
                    window.draw(cx).clear(cx);
                }
            });
        };
        cx.update(|window, cx| window.disable_focus(cx));
        draw_if_needed(&mut cx);

        let _answer = cx.update(|window, cx| {
            window.prompt(crate::PromptLevel::Info, "message", None, &["Ok"], cx)
        });
        draw_if_needed(&mut cx);

        assert!(cx.debug_bounds("prompt").is_some());
    }

    #[gpui::test]
    fn test_fully_visible_bounds_preserve_layout_viewport(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| EmptyView);
        let platform_window = cx.platform().expect_window(window.into());
        platform_window.simulate_resize(size(px(400.), px(800.)));
        window
            .update(cx, |_, window, _| {
                assert_eq!(
                    window.visual_viewport_bounds(),
                    Bounds::new(Point::default(), size(px(400.), px(800.)))
                );
                assert_eq!(
                    window.fully_visible_bounds(),
                    window.visual_viewport_bounds()
                );
            })
            .unwrap();

        platform_window.simulate_scheduled_frame();
        let wakes = platform_window.frame_wake_count();
        let visual_bounds = Bounds::new(point(px(10.), px(40.)), size(px(380.), px(460.)));
        platform_window.simulate_visual_viewport_change(visual_bounds);
        assert!(platform_window.frame_wake_count() > wakes);
        platform_window.simulate_scheduled_frame();
        let wakes = platform_window.frame_wake_count();
        let insets = crate::WindowInsets {
            safe_area: crate::Edges {
                top: px(60.),
                right: px(20.),
                bottom: px(30.),
                left: px(-10.),
            },
            ime: crate::Edges {
                bottom: px(350.),
                ..Default::default()
            },
            ..Default::default()
        };
        platform_window.simulate_insets_change(insets.clone());
        assert!(platform_window.frame_wake_count() > wakes);
        window
            .update(cx, |_, window, cx| {
                let focus = cx.focus_handle();
                window.focus(&focus, cx);
                assert_eq!(window.insets(), insets);
                assert_eq!(window.viewport_size(), size(px(400.), px(800.)));
                assert_eq!(window.visual_viewport_bounds(), visual_bounds);
                assert_eq!(
                    window.fully_visible_bounds(),
                    Bounds::new(point(px(10.), px(60.)), size(px(370.), px(390.)))
                );
                window.request_virtual_keyboard();
                window.dismiss_virtual_keyboard();
                assert!(focus.is_focused(window));
                assert_eq!(window.viewport_size(), size(px(400.), px(800.)));
            })
            .unwrap();
        assert_eq!(platform_window.virtual_keyboard_requests(), 1);
        assert_eq!(platform_window.virtual_keyboard_dismissals(), 1);

        platform_window.simulate_insets_change(crate::WindowInsets {
            safe_area: crate::Edges {
                top: px(900.),
                left: px(500.),
                ..Default::default()
            },
            ..Default::default()
        });
        window
            .update(cx, |_, window, _| {
                assert_eq!(
                    window.fully_visible_bounds().size,
                    size(Pixels::ZERO, Pixels::ZERO)
                );
            })
            .unwrap();

        // Some backends update geometry snapshots without delivering inset callbacks.
        use crate::PlatformWindow as _;
        platform_window.on_insets_changed(Box::new(|_| {}));
        platform_window.simulate_insets_change(crate::WindowInsets::default());
        window
            .update(cx, |_, window, _| {
                assert_eq!(window.insets(), crate::WindowInsets::default());
            })
            .unwrap();
    }

    #[test]
    fn frame_throttle_tracks_display_refreshes() {
        let start = super::Instant::now();
        for (elapsed, interval) in [
            (Duration::from_micros(16_666), Duration::from_micros(16_667)),
            (Duration::from_micros(33_332), Duration::from_micros(33_333)),
        ] {
            let mut pacer = super::FramePacer::default();
            assert!(!pacer.should_defer(start, Some(interval)));
            assert!(pacer.should_defer(start + elapsed / 2, Some(interval)));
            assert!(!pacer.should_defer(start + elapsed, Some(interval)));
        }
    }

    #[test]
    fn frame_throttle_preserves_cadence_without_catching_up_after_stalls() {
        let start = super::Instant::now();
        let interval = Duration::from_micros(33_333);
        let mut pacer = super::FramePacer::default();
        assert!(!pacer.should_defer(start, Some(interval)));
        let delayed_frame = start + interval + Duration::from_millis(5);
        assert!(!pacer.should_defer(delayed_frame, Some(interval)));
        assert!(pacer.should_defer(start + interval + interval / 2, Some(interval)));
        assert!(!pacer.should_defer(start + interval * 2, Some(interval)));

        // Even a stall just short of another full interval must not cause a burst.
        let after_stall = start + interval * 4 - Duration::from_millis(1);
        assert!(!pacer.should_defer(after_stall, Some(interval)));
        assert!(pacer.should_defer(after_stall + interval / 2, Some(interval)));
        assert!(!pacer.should_defer(after_stall + interval, Some(interval)));
        // Mandatory presentation bypasses the limit and establishes a fresh cadence.
        let mandatory_frame = after_stall + interval + Duration::from_millis(2);
        assert!(!pacer.should_defer(mandatory_frame, None));
        assert!(pacer.should_defer(mandatory_frame + interval / 2, Some(interval)));
    }

    #[test]
    fn power_modes_preserve_frame_limits() {
        let options = WindowOptions::default();
        for (power_mode, active_interval, thermal_interval) in [
            (
                crate::PowerMode::LowPower,
                Some(Duration::from_micros(33_333)),
                Duration::from_micros(33_333),
            ),
            (
                crate::PowerMode::Unknown,
                None,
                Duration::from_micros(16_667),
            ),
            (
                crate::PowerMode::Balanced,
                None,
                Duration::from_micros(16_667),
            ),
            (
                crate::PowerMode::HighPower,
                None,
                Duration::from_micros(16_667),
            ),
        ] {
            assert_eq!(
                super::minimum_frame_interval(
                    true,
                    false,
                    options.inactive_frame_interval,
                    options.low_power_frame_interval,
                    options.thermal_frame_interval,
                    ThermalState::Nominal,
                    power_mode,
                ),
                active_interval,
            );
            assert_eq!(
                super::minimum_frame_interval(
                    true,
                    false,
                    options.inactive_frame_interval,
                    options.low_power_frame_interval,
                    options.thermal_frame_interval,
                    ThermalState::Serious,
                    power_mode,
                ),
                Some(thermal_interval),
            );
        }
    }

    #[test]
    fn frame_limits_combine_enabled_intervals() {
        let short = Some(Duration::from_millis(10));
        let long = Some(Duration::from_millis(100));
        for (inactive, low_power, thermal, expected) in [
            (long, short, short, long),
            (short, long, short, long),
            (short, short, long, long),
            (long, None, None, long),
            (None, long, None, long),
            (None, None, long, long),
            (None, None, None, None),
        ] {
            assert_eq!(
                super::minimum_frame_interval(
                    true,
                    true,
                    inactive,
                    low_power,
                    thermal,
                    ThermalState::Critical,
                    crate::PowerMode::LowPower,
                ),
                expected,
            );
        }
        assert_eq!(
            super::minimum_frame_interval(
                false,
                true,
                long,
                long,
                long,
                ThermalState::Critical,
                crate::PowerMode::LowPower,
            ),
            None,
        );
    }

    #[gpui::test]
    fn negative_glyph_origins_reuse_the_matching_subpixel_variant(cx: &mut TestAppContext) {
        use crate::{FontId, GlyphId, text_system::font_resolution_tests::CountingTextSystem};
        use std::sync::Arc;

        let mut cx = cx
            .new_app_builder()
            .with_text_system(Arc::new(CountingTextSystem::new(1)))
            .build();
        test_paint_at_scales(&mut cx, |window| {
            let scale = window.scale_factor();
            for x in [-0.25, 0.75, 0.] {
                window
                    .paint_glyph(
                        point(px(x / scale), px(12.)),
                        FontId(1),
                        GlyphId(42),
                        px(14.),
                        crate::black(),
                    )
                    .unwrap();
            }
            let sprites = &window.flatten_painted_scene().monochrome_sprites;
            assert_eq!(sprites.len(), 3);
            assert_eq!(sprites[0].tile, sprites[1].tile);
            assert_ne!(sprites[0].tile, sprites[2].tile);
            assert_eq!(
                sprites[1].bounds.left() - sprites[0].bounds.left(),
                ScaledPixels(1.)
            );
        });
        cx.quit();
    }

    #[gpui::test]
    fn boxes_and_glyphs_scroll_by_whole_device_pixels(cx: &mut TestAppContext) {
        use crate::{FontId, GlyphId, text_system::font_resolution_tests::CountingTextSystem};
        use std::sync::Arc;

        let mut cx = cx
            .new_app_builder()
            .with_text_system(Arc::new(CountingTextSystem::new(1)))
            .build();
        test_paint_at_scales(&mut cx, |window| {
            let scale = window.scale_factor();
            for step in 0..100 {
                let top = px(20. + step as f32 * 0.5);
                let mut paint = |scrolled: f32| {
                    let origin = point(px(8.), top - px(scrolled / scale));
                    let bounds = Bounds::new(origin, size(px(20.), px(21.)));
                    window.clear_painted_scene();
                    window.paint_quad(crate::fill(bounds, crate::black()));
                    window
                        .paint_glyph(origin, FontId(1), GlyphId(42), px(14.), crate::black())
                        .unwrap();
                    window
                        .paint_emoji(origin, FontId(1), GlyphId(43), px(14.))
                        .unwrap();
                    let scene = window.flatten_painted_scene();
                    let quad = scene.quads[0].bounds;
                    let glyph = scene.monochrome_sprites[0].bounds;
                    let emoji = scene.polychrome_sprites[0].bounds;
                    [quad.top(), quad.bottom(), glyph.top(), emoji.top()]
                        .map(|edge| edge.0 + scrolled)
                };
                let still = paint(0.);
                for scrolled in (1..=20).map(|pixels| pixels as f32) {
                    assert_eq!(
                        paint(scrolled),
                        still,
                        "scale={scale}, top={top:?}, scrolled={scrolled}"
                    );
                }
            }
        });
        cx.quit();
    }

    #[gpui::test]
    fn corner_curve_applies_inside_its_scope(cx: &mut TestAppContext) {
        use crate::CornerCurve;

        test_paint_at_scales(cx, |window| {
            let bounds = Bounds::new(point(px(1.), px(1.)), size(px(20.), px(20.)));
            window.with_corner_curve(CornerCurve::Continuous, |window| {
                window.paint_quad(crate::fill(bounds, crate::black()));
            });
            window.paint_quad(crate::fill(bounds, crate::black()));
            let quads = &window.flatten_painted_scene().quads;
            assert_eq!(
                quads.iter().map(|q| q.corner_curve).collect::<Vec<_>>(),
                [CornerCurve::Continuous, CornerCurve::Circular]
            );
        });
    }

    #[test]
    fn glyph_cache_reuses_tiles_until_cleared() {
        use crate::{
            AtlasKey, AtlasTextureId, AtlasTile, DevicePixels, FontId, GlyphId, HeadlessAtlas,
            PlatformAtlas, RenderGlyphParams, Result, Size, TextSystem, WindowTextSystem,
            text_system::font_resolution_tests::CountingTextSystem,
        };
        use std::{
            borrow::Cow,
            cell::Cell,
            sync::{Arc, atomic::Ordering},
        };

        struct CountingAtlas {
            inner: HeadlessAtlas,
            lookup_calls: Cell<usize>,
        }

        impl CountingAtlas {
            fn clear(&self) {
                self.inner.remove_where(&mut |_| true);
            }
        }

        impl PlatformAtlas for CountingAtlas {
            fn get_or_insert_with<'a>(
                &self,
                key: AtlasKey,
                build: &mut dyn FnMut() -> Result<Option<(Size<DevicePixels>, Cow<'a, [u8]>)>>,
            ) -> Result<Option<AtlasTile>> {
                self.lookup_calls.set(self.lookup_calls.get() + 1);
                self.inner.get_or_insert_with(key, build)
            }

            fn remove(&self, key: &AtlasKey) {
                self.inner.remove(key);
            }

            fn remove_where(&self, predicate: &mut dyn FnMut(&AtlasKey) -> bool) {
                self.inner.remove_where(predicate);
            }

            fn texture_bytes(&self, texture_id: AtlasTextureId) -> usize {
                self.inner.texture_bytes(texture_id)
            }

            fn take_glyphs_invalidated(&self) -> bool {
                self.inner.take_glyphs_invalidated()
            }
        }

        let platform = Arc::new(CountingTextSystem::new(1));
        let text_system = WindowTextSystem::new(Arc::new(TextSystem::new(platform.clone())));
        let atlas = CountingAtlas {
            inner: HeadlessAtlas::default(),
            lookup_calls: Cell::new(0),
        };
        let mut cache = super::WindowGlyphCache::new();

        let visible_glyph = RenderGlyphParams {
            font_id: FontId(1),
            glyph_id: GlyphId(42),
            font_size: px(14.),
            subpixel_variant: Point::default(),
            scale_factor: 2.0,
            is_emoji: false,
            subpixel_rendering: false,
            dilation: 0,
        };
        let empty_glyph = RenderGlyphParams {
            glyph_id: GlyphId(0),
            ..visible_glyph
        };

        let mask = Bounds::new(Point::default(), size(ScaledPixels(20.), ScaledPixels(20.)));
        let resolve = |cache: &mut super::WindowGlyphCache, params, origin| {
            cache
                .resolve_glyph(params, origin, mask, &text_system, &atlas)
                .unwrap()
        };
        let check_empty_masks = |cache: &mut super::WindowGlyphCache| {
            for (width, height) in [(0., 1.), (1., 0.), (0., 0.)] {
                let empty = Bounds::new(
                    point(ScaledPixels(2.), ScaledPixels(3.)),
                    size(ScaledPixels(width), ScaledPixels(height)),
                );
                let glyph = cache
                    .resolve_glyph(
                        visible_glyph.clone(),
                        Point::default(),
                        empty,
                        &text_system,
                        &atlas,
                    )
                    .unwrap();
                assert!(glyph.is_none(), "{empty:?}");
            }
        };
        check_empty_masks(&mut cache);
        assert_eq!(platform.raster_bounds_calls.load(Ordering::SeqCst), 0);
        let outside = point(ScaledPixels(20.), ScaledPixels(0.));
        assert!(resolve(&mut cache, visible_glyph.clone(), outside).is_none());
        assert_eq!(atlas.lookup_calls.get(), 0);
        assert_eq!(platform.rasterize_calls.load(Ordering::SeqCst), 0);
        let origin = Point::default();
        let (bounds, tile) = resolve(&mut cache, visible_glyph.clone(), origin).unwrap();
        check_empty_masks(&mut cache);
        assert!(resolve(&mut cache, visible_glyph.clone(), outside).is_none());
        for _ in 0..4 {
            assert_eq!(
                resolve(&mut cache, visible_glyph.clone(), origin),
                Some((bounds, tile))
            );
        }
        assert_eq!(platform.raster_bounds_calls.load(Ordering::SeqCst), 1);
        assert_eq!(platform.rasterize_calls.load(Ordering::SeqCst), 1);
        assert_eq!(atlas.lookup_calls.get(), 1);
        assert!(!atlas.take_glyphs_invalidated());

        for _ in 0..3 {
            assert!(resolve(&mut cache, empty_glyph.clone(), origin).is_none());
        }
        assert_eq!(platform.raster_bounds_calls.load(Ordering::SeqCst), 2);
        assert_eq!(atlas.lookup_calls.get(), 1);

        atlas.clear();
        assert!(atlas.take_glyphs_invalidated());
        assert!(!atlas.take_glyphs_invalidated());
        cache.clear();
        let (rechecked_bounds, _) = resolve(&mut cache, visible_glyph.clone(), origin).unwrap();
        assert_eq!(rechecked_bounds, bounds);
        assert_eq!(platform.raster_bounds_calls.load(Ordering::SeqCst), 2);
        assert_eq!(platform.rasterize_calls.load(Ordering::SeqCst), 2);
        assert_eq!(atlas.lookup_calls.get(), 2);

        for glyph_index in 1..=(super::MAX_GLYPH_CACHE_ENTRIES as u32 + 16) {
            let params = RenderGlyphParams {
                glyph_id: GlyphId(glyph_index),
                ..visible_glyph
            };
            resolve(&mut cache, params, origin);
        }
        assert!(cache.entries.len() <= super::MAX_GLYPH_CACHE_ENTRIES);
    }

    #[test]
    fn sizes_with_the_same_pixels_share_a_tile() {
        use crate::{
            FontId, GlyphId, HeadlessAtlas, RenderGlyphParams, TextSystem, WindowTextSystem,
            text_system::font_resolution_tests::CountingTextSystem,
        };
        use std::sync::{Arc, atomic::Ordering};

        let platform = Arc::new(CountingTextSystem::new(1));
        let text_system = WindowTextSystem::new(Arc::new(TextSystem::new(platform.clone())));
        let atlas = HeadlessAtlas::default();
        let mut cache = super::WindowGlyphCache::new();
        let mask = Bounds::new(Point::default(), size(ScaledPixels(20.), ScaledPixels(20.)));
        let mut resolve = |font_size, x| {
            let params = RenderGlyphParams {
                font_id: FontId(1),
                glyph_id: GlyphId(42),
                font_size: px(font_size),
                subpixel_variant: Point::default(),
                scale_factor: 1.,
                is_emoji: false,
                subpixel_rendering: false,
                dilation: 0,
            };
            let origin = point(ScaledPixels(x), ScaledPixels(0.));
            cache
                .resolve_glyph(params, origin, mask, &text_system, &atlas)
                .unwrap()
        };

        // A glyph gets its tile once it's visible.
        assert_eq!(resolve(13.75, 20.), None);
        let glyph = resolve(13.75, 0.);
        assert!(glyph.is_some());
        for font_size in [14., 14.25] {
            assert_eq!(resolve(font_size, 0.), glyph);
        }
        assert_eq!(platform.raster_bounds_calls.load(Ordering::SeqCst), 1);
        assert_eq!(platform.rasterize_calls.load(Ordering::SeqCst), 1);
        assert_ne!(resolve(14.75, 0.), glyph);
        assert_eq!(platform.rasterize_calls.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn glyph_cache_releases_capacity_on_clear_and_cap_reset() {
        use crate::{
            Bounds, DevicePixels, FontId, GlyphId, HeadlessAtlas, Point, RenderGlyphParams,
            ScaledPixels, Size, TextSystem, WindowTextSystem, px, size,
            text_system::font_resolution_tests::CountingTextSystem,
        };
        use std::sync::Arc;

        let base = RenderGlyphParams {
            font_id: FontId(1),
            glyph_id: GlyphId(0),
            font_size: px(14.),
            subpixel_variant: Point::default(),
            scale_factor: 2.0,
            is_emoji: false,
            subpixel_rendering: false,
            dilation: 0,
        };
        let fill = |cache: &mut super::WindowGlyphCache| {
            let empty_glyph = super::CachedGlyph {
                raster_bounds: Bounds::new(
                    Point::default(),
                    Size {
                        width: DevicePixels(0),
                        height: DevicePixels(0),
                    },
                ),
                tile: None,
            };
            for glyph_index in 0..super::MAX_GLYPH_CACHE_ENTRIES as u32 {
                cache.entries.insert(
                    RenderGlyphParams {
                        glyph_id: GlyphId(glyph_index),
                        ..base
                    }
                    .key(),
                    empty_glyph,
                );
            }
        };

        let mut cache = super::WindowGlyphCache::new();
        fill(&mut cache);
        let peak_capacity = cache.entries.capacity();
        assert!(peak_capacity >= super::MAX_GLYPH_CACHE_ENTRIES);

        cache.clear();
        assert!(cache.entries.is_empty());
        assert_eq!(cache.entries.capacity(), 0);

        fill(&mut cache);
        let peak_capacity = cache.entries.capacity();
        assert!(peak_capacity >= super::MAX_GLYPH_CACHE_ENTRIES);

        let platform = Arc::new(CountingTextSystem::new(1));
        let text_system = WindowTextSystem::new(Arc::new(TextSystem::new(platform)));
        let atlas = HeadlessAtlas::default();
        let mask = Bounds::new(Point::default(), size(ScaledPixels(20.), ScaledPixels(20.)));
        let overflow_glyph = RenderGlyphParams {
            glyph_id: GlyphId(super::MAX_GLYPH_CACHE_ENTRIES as u32),
            ..base
        };
        let _ = cache
            .resolve_glyph(overflow_glyph, Point::default(), mask, &text_system, &atlas)
            .unwrap();
        assert_eq!(cache.entries.len(), 1);
        assert!(
            cache.entries.capacity() < peak_capacity / 4,
            "expected capacity < {}, got {}",
            peak_capacity / 4,
            cache.entries.capacity()
        );
    }

    #[test]
    fn fast_quantize_glyph_x_matches_reference() {
        let reference = |origin_x: Pixels, scale_factor: f32| {
            let scaled = origin_x.0 * scale_factor;
            let quantized =
                crate::util::round_half_toward_zero(scaled * crate::SUBPIXEL_VARIANTS_X as f32)
                    / crate::SUBPIXEL_VARIANTS_X as f32;
            let integer = quantized.floor();
            let fraction = quantized - integer;
            (
                ScaledPixels(integer),
                (fraction * crate::SUBPIXEL_VARIANTS_X as f32) as u8,
            )
        };
        let samples = [
            -1e10_f32,
            -8_388_608.0,
            -1024.375,
            -2.5,
            -1.25,
            -0.625,
            -0.5,
            -0.375,
            -0.25,
            -0.125,
            -0.01,
            -0.0,
            0.0,
            0.01,
            0.125,
            0.25,
            0.375,
            0.5,
            0.625,
            1.25,
            2.5,
            1024.375,
            8_388_608.0,
            1e10_f32,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        for scale in [1.0_f32, 1.25, 1.5, 2.0, 3.0] {
            for value in samples {
                let (actual_x, actual_sub) = super::quantize_glyph_x(px(value), scale);
                let (expected_x, expected_sub) = reference(px(value), scale);
                assert_eq!(
                    actual_sub, expected_sub,
                    "subpixel mismatch for value={value}, scale={scale}"
                );
                if expected_x.0.is_nan() {
                    assert!(actual_x.0.is_nan());
                } else {
                    assert_eq!(
                        actual_x.0, expected_x.0,
                        "origin mismatch for value={value}, scale={scale}"
                    );
                }
            }
        }
    }

    #[test]
    fn glyph_cache_l1_tracks_eviction_empty_glyphs_and_clear() {
        use crate::{
            ContentMask, FontId, GlyphId, HeadlessAtlas, RenderGlyphParams, TextSystem,
            WindowTextSystem, text_system::font_resolution_tests::CountingTextSystem,
        };
        use std::sync::{Arc, atomic::Ordering};

        let platform = Arc::new(CountingTextSystem::new(1));
        let text_system = WindowTextSystem::new(Arc::new(TextSystem::new(platform.clone())));
        let atlas = HeadlessAtlas::default();
        let mut cache = super::WindowGlyphCache::new();
        let run = super::PreparedGlyphRun {
            content_mask: ContentMask {
                bounds: Bounds::new(Point::default(), size(ScaledPixels(64.), ScaledPixels(64.))),
            },
            color: crate::black(),
            params: RenderGlyphParams {
                font_id: FontId(1),
                glyph_id: GlyphId(0),
                font_size: px(14.),
                subpixel_variant: Point::default(),
                scale_factor: 2.0,
                is_emoji: false,
                subpixel_rendering: false,
                dilation: 0,
            },
        };

        // First call populates L1 for both visible glyph (42) and zero-ink glyph (0),
        // while keeping an offscreen unrasterized glyph (43) out of L1.
        let mut painted = Vec::new();
        cache
            .resolve_run(
                &run,
                [
                    (point(px(2.), px(10.)), GlyphId(42)),
                    (point(px(6.), px(10.)), GlyphId(0)),
                    (point(px(200.), px(10.)), GlyphId(43)),
                ],
                &text_system,
                &atlas,
                |bounds, tile| painted.push((bounds, tile)),
            )
            .unwrap();
        assert_eq!(painted.len(), 1);
        assert_eq!(platform.rasterize_calls.load(Ordering::SeqCst), 1);

        // Second call hits L1 for 42 & 0, and now rasterizes 43 once it moves on-screen.
        painted.clear();
        cache
            .resolve_run(
                &run,
                [
                    (point(px(2.), px(10.)), GlyphId(42)),
                    (point(px(6.), px(10.)), GlyphId(0)),
                    (point(px(10.), px(10.)), GlyphId(43)),
                ],
                &text_system,
                &atlas,
                |bounds, tile| painted.push((bounds, tile)),
            )
            .unwrap();
        assert_eq!(painted.len(), 2);
        assert_eq!(platform.rasterize_calls.load(Ordering::SeqCst), 2);

        // Evict glyph 42 from both the atlas and `entries` while retaining glyph 43.
        let evicted_tile = painted[0].1;
        let kept_tile = painted[1].1;
        let evicted_params = RenderGlyphParams {
            glyph_id: GlyphId(42),
            ..run.params
        };
        crate::platform::PlatformAtlas::remove(&atlas, &evicted_params.into());
        cache
            .entries
            .retain(|_, entry| entry.tile == Some(kept_tile));
        cache.invalidate_hot_cache();
        assert_eq!(cache.entries.len(), 1);

        // Paint a new glyph through `resolve_glyph` so `entries.len()` returns to 2.
        let new_glyph = RenderGlyphParams {
            glyph_id: GlyphId(44),
            ..run.params
        };
        let resolved_new = cache
            .resolve_glyph(
                new_glyph,
                point(ScaledPixels(16.), ScaledPixels(20.)),
                run.content_mask.bounds,
                &text_system,
                &atlas,
            )
            .unwrap();
        assert!(resolved_new.is_some());
        assert_eq!(cache.entries.len(), 2);
        assert_eq!(platform.rasterize_calls.load(Ordering::SeqCst), 3);

        // Painting the evicted glyph via `resolve_run` must miss L1 and re-rasterize.
        painted.clear();
        cache
            .resolve_run(
                &run,
                [
                    (point(px(2.), px(10.)), GlyphId(42)),
                    (point(px(10.), px(10.)), GlyphId(43)),
                ],
                &text_system,
                &atlas,
                |bounds, tile| painted.push((bounds, tile)),
            )
            .unwrap();
        assert_eq!(painted.len(), 2);
        assert_ne!(painted[0].1.tile_id, evicted_tile.tile_id);
        assert_eq!(painted[1].1, kept_tile);
        assert_eq!(platform.rasterize_calls.load(Ordering::SeqCst), 4);
        assert_eq!(cache.entries.len(), 3);

        // Clearing releases L1 and font margin storage.
        cache.clear();
        assert!(cache.hot_entries.is_none());
        assert!(cache.font_margins.is_empty());
    }

    struct EmptyView;

    impl Render for EmptyView {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            div()
        }
    }

    struct OpensWindowOnPaint {
        opened: Rc<Cell<bool>>,
    }

    impl Render for OpensWindowOnPaint {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            let opened = self.opened.clone();
            div()
                .size_full()
                .child(canvas(
                    |_, _, _| {},
                    move |_, _, _window, cx| {
                        if !opened.replace(true) {
                            cx.open_window(WindowOptions::default(), |_, cx| cx.new(|_| EmptyView))
                                .detach_and_log_err(cx);
                        }
                    },
                ))
                .child(div().child("after"))
        }
    }

    #[test]
    fn test_window_requested_during_draw() {
        let mut cx = TestAppContext::single();

        let opened = Rc::new(Cell::new(false));
        // add_window draws once, which requests the second window mid-draw.
        let window = cx.add_window({
            let opened = opened.clone();
            move |_, _| OpensWindowOnPaint { opened }
        });

        assert!(opened.get());
        assert_eq!(cx.windows().len(), 1);
        cx.run_until_parked();
        assert_eq!(cx.windows().len(), 2);

        cx.update_window(window.into(), |_, window, cx| window.draw(cx).clear(cx))
            .unwrap();
    }

    #[gpui::test]
    fn nested_window_draw_defers_arena_clear(cx: &mut TestAppContext) {
        let inner = cx.add_window(|_, _| EmptyView);
        let painted = Rc::new(Cell::new(false));
        cx.add_empty_window()
            .draw(Point::default(), size(px(10.), px(10.)), |_, _| {
                let marker = super::with_element_arena(|arena| arena.alloc(|| painted.clone()));
                canvas(
                    |_, _, _| {},
                    move |_, _, _, cx| {
                        cx.update_window(inner.into(), |_, window, cx| window.draw(cx).clear(cx))
                            .expect("draw inner window");
                        marker.set(true);
                    },
                )
            });
        assert!(painted.get());
        assert_eq!(Rc::strong_count(&painted), 1);
    }

    #[gpui::test]
    async fn test_open_window_cascades_after_active_window_update(cx: &mut TestAppContext) {
        let first = cx.open_window(size(px(300.), px(300.)), |_, _| EmptyView);
        first
            .update(cx, |_, window, _| window.activate_window())
            .expect("first window exists");
        let first_bounds = first
            .update(cx, |_, window, _| window.window_bounds())
            .expect("first window exists");
        let task = first
            .update(cx, |_, _, cx| {
                assert_eq!(cx.active_window(), Some(first.into()));
                let task = cx.open_window(WindowOptions::default(), |_, cx| cx.new(|_| EmptyView));
                assert_eq!(cx.windows().len(), 1);
                task
            })
            .expect("first window exists");
        let second = task.await.expect("second window opens");
        assert_eq!(cx.windows().len(), 2);
        let second_bounds = second
            .update(cx, |_, window, _| window.window_bounds())
            .expect("second window exists");

        assert!(matches!(second_bounds, WindowBounds::Windowed(_)));
        assert_eq!(
            second_bounds.get_bounds().size,
            first_bounds.get_bounds().size
        );
        assert_eq!(
            second_bounds.get_bounds().origin,
            first_bounds.get_bounds().origin + point(px(25.), px(25.))
        );
    }

    #[gpui::test]
    async fn default_window_fits_in_the_visible_area_of_its_display(cx: &mut TestAppContext) {
        // A taskbar along the bottom, then along the top of the 1920x1080 test display.
        for top in [px(0.), px(48.)] {
            let visible_bounds = Bounds::new(point(px(0.), top), size(px(1920.), px(1032.)));
            cx.platform()
                .set_display_visible_bounds(crate::DisplayId(1), visible_bounds);
            let window = cx
                .update(|cx| cx.open_window(WindowOptions::default(), |_, cx| cx.new(|_| Empty)))
                .await
                .unwrap();
            window
                .update(cx, |_, window, _| {
                    let bounds = window.bounds();
                    assert_eq!(bounds.intersect(&visible_bounds), bounds);
                    window.remove_window();
                })
                .unwrap();
        }
    }

    #[gpui::test]
    fn test_dropped_open_window_task_does_not_create_window(cx: &mut TestAppContext) {
        let task =
            cx.update(|cx| cx.open_window(WindowOptions::default(), |_, cx| cx.new(|_| EmptyView)));
        drop(task);
        cx.run_until_parked();
        assert!(cx.windows().is_empty());
    }

    #[gpui::test]
    fn test_dropping_completed_open_window_task_keeps_window(cx: &mut TestAppContext) {
        let task =
            cx.update(|cx| cx.open_window(WindowOptions::default(), |_, cx| cx.new(|_| EmptyView)));
        cx.run_until_parked();
        assert_eq!(cx.windows().len(), 1);
        drop(task);
        assert_eq!(cx.windows().len(), 1);
    }

    #[gpui::test]
    async fn test_async_app_open_window(cx: &mut TestAppContext) {
        let async_app = cx.update(|cx| cx.to_async());
        let task = async_app.open_window(WindowOptions::default(), |_, cx| cx.new(|_| EmptyView));
        drop(async_app);
        assert!(cx.windows().is_empty());
        let window = task.await.expect("window opens without retaining AsyncApp");
        assert_eq!(cx.windows(), vec![window.into()]);
    }

    #[test]
    fn test_scale_factor_change_preserves_bounds_and_survives_resize() {
        let mut cx = TestAppContext::single();
        let window = cx.add_window(|_, _| EmptyView);
        let handle: AnyWindowHandle = window.into();
        let window_state = |cx: &mut TestAppContext| {
            cx.update_window(handle, |_, window, _| {
                (
                    window.scale_factor(),
                    window.bounds(),
                    window.viewport_size(),
                )
            })
            .unwrap()
        };

        let (scale_factor, mut expected_bounds, _) = window_state(&mut cx);
        assert_eq!(scale_factor, 2.0);

        let platform_window = cx.platform().expect_window(handle);
        for (scale_factor, resized_size) in [
            (1.0, size(px(800.), px(600.))),
            (1.25, size(px(640.), px(480.))),
            (2.0, size(px(1024.), px(768.))),
        ] {
            platform_window.simulate_scale_factor_change(scale_factor);
            assert_eq!(
                window_state(&mut cx),
                (scale_factor, expected_bounds, expected_bounds.size)
            );

            platform_window.simulate_resize(resized_size);
            expected_bounds.size = resized_size;
            assert_eq!(
                window_state(&mut cx),
                (scale_factor, expected_bounds, resized_size)
            );
        }
    }

    #[gpui::test]
    fn test_window_resize_updates_viewport_size(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| EmptyView);
        let notifications = Rc::new(Cell::new(0));
        window
            .update(cx, {
                let notifications = notifications.clone();
                |_, window, cx| {
                    cx.observe_window_bounds(window, move |_, _, _| {
                        notifications.set(notifications.get() + 1)
                    })
                    .detach();
                }
            })
            .unwrap();
        let resized_size = size(px(800.), px(600.));

        window
            .update(cx, |_, window, _| window.resize(resized_size))
            .unwrap();
        cx.run_until_parked();

        let viewport_size = window
            .update(cx, |_, window, _| window.viewport_size())
            .unwrap();
        assert_eq!(viewport_size, resized_size);
        assert_eq!(notifications.get(), 1);
    }

    struct AnswerablePrompt(FocusHandle);

    impl crate::EventEmitter<crate::PromptResponse> for AnswerablePrompt {}

    impl crate::Focusable for AnswerablePrompt {
        fn focus_handle(&self, _: &crate::App) -> FocusHandle {
            self.0.clone()
        }
    }

    impl Render for AnswerablePrompt {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div().track_focus(&self.0)
        }
    }

    #[gpui::test]
    fn only_the_active_prompt_can_close_and_restore_focus(cx: &mut TestAppContext) {
        let prompts = Rc::new(RefCell::new(Vec::new()));
        cx.update(|cx| {
            let prompts = prompts.clone();
            cx.set_prompt_builder(move |_, _, _, _, handle, window, cx| {
                let prompt = cx.new(|cx| AnswerablePrompt(cx.focus_handle()));
                prompts.borrow_mut().push(prompt.clone());
                handle.with_view(prompt, window, cx)
            });
        });
        let window = cx.add_window(|_, _| Empty);
        let (original_focus, mut first_response, mut second_response) = window
            .update(cx, |_, window, cx| {
                let original_focus = cx.focus_handle();
                window.focus(&original_focus, cx);
                let first = window.prompt(crate::PromptLevel::Info, "First", None, &["Ok"], cx);
                let second =
                    window.prompt(crate::PromptLevel::Info, "Second", None, &["Yes", "No"], cx);
                (original_focus, first, second)
            })
            .unwrap();

        let first = prompts.borrow()[0].clone();
        let second = prompts.borrow()[1].clone();
        cx.update(|cx| first.update(cx, |_, cx| cx.emit(crate::PromptResponse(0))));
        assert_eq!(first_response.try_recv(), Err(oneshot::Canceled));
        assert_eq!(second_response.try_recv(), Ok(None));

        let other_focus = window
            .update(cx, |_, window, cx| {
                assert!(window.has_active_prompt());
                assert_eq!(window.focused(cx), Some(second.read(cx).0.clone()));
                let other_focus = cx.focus_handle();
                window.focus(&other_focus, cx);
                other_focus
            })
            .unwrap();

        cx.update(|cx| second.update(cx, |_, cx| cx.emit(crate::PromptResponse(1))));
        assert_eq!(second_response.try_recv(), Ok(Some(1)));

        window
            .update(cx, |_, window, cx| {
                assert!(!window.has_active_prompt());
                assert_eq!(window.focused(cx), Some(original_focus.clone()));
            })
            .unwrap();
        drop(other_focus);

        let mut canceled_response = window
            .update(cx, |_, window, cx| {
                let response = window.prompt(crate::PromptLevel::Info, "Third", None, &["Ok"], cx);
                prompts.borrow_mut().clear();
                drop(window.prompt(crate::PromptLevel::Info, "Fourth", None, &["Ok"], cx));
                response
            })
            .unwrap();
        assert_eq!(canceled_response.try_recv(), Err(oneshot::Canceled));

        let fourth = prompts.borrow()[0].clone();
        cx.update(|cx| fourth.update(cx, |_, cx| cx.emit(crate::PromptResponse(0))));
        window
            .update(cx, |_, window, cx| {
                assert!(!window.has_active_prompt());
                assert_eq!(window.focused(cx), Some(original_focus));
            })
            .unwrap();
    }

    #[gpui::test]
    fn a_reused_prompt_view_only_answers_the_active_request(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| Empty);
        let replacement = Rc::new(RefCell::new(None));
        let replace_during_dispatch = Rc::new(Cell::new(false));
        let prompt = cx.update(|cx| {
            let prompt = cx.new(|cx| AnswerablePrompt(cx.focus_handle()));
            let replacement = replacement.clone();
            let replace_during_dispatch = replace_during_dispatch.clone();
            cx.subscribe(&prompt, move |_, _: &crate::PromptResponse, cx| {
                if replace_during_dispatch.replace(false) {
                    let response = window
                        .update(cx, |_, window, cx| {
                            window.prompt(
                                crate::PromptLevel::Info,
                                "Third",
                                None,
                                &["Yes", "No"],
                                cx,
                            )
                        })
                        .unwrap();
                    *replacement.borrow_mut() = Some(response);
                }
            })
            .detach();
            let view = prompt.clone();
            cx.set_prompt_builder(move |_, _, _, _, handle, window, cx| {
                handle.with_view(view.clone(), window, cx)
            });
            prompt
        });
        let (mut first, mut second) = window
            .update(cx, |_, window, cx| {
                let first = window.prompt(crate::PromptLevel::Info, "First", None, &["Ok"], cx);
                prompt.update(cx, |_, cx| cx.emit(crate::PromptResponse(0)));
                let second = window.prompt(crate::PromptLevel::Info, "Second", None, &["Ok"], cx);
                (first, second)
            })
            .unwrap();
        assert_eq!(first.try_recv(), Err(oneshot::Canceled));
        assert_eq!(second.try_recv(), Ok(None));

        replace_during_dispatch.set(true);
        cx.update(|cx| prompt.update(cx, |_, cx| cx.emit(crate::PromptResponse(0))));
        assert_eq!(second.try_recv(), Err(oneshot::Canceled));
        assert_eq!(
            replacement.borrow_mut().as_mut().unwrap().try_recv(),
            Ok(None)
        );

        cx.update(|cx| prompt.update(cx, |_, cx| cx.emit(crate::PromptResponse(1))));
        assert_eq!(
            replacement.borrow_mut().as_mut().unwrap().try_recv(),
            Ok(Some(1))
        );
        assert!(
            !window
                .update(cx, |_, window, _| window.has_active_prompt())
                .unwrap()
        );
    }

    #[gpui::test]
    fn a_prompt_can_respond_before_its_builder_returns(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| Empty);
        let mut response = window
            .update(cx, |_, window, cx| {
                cx.set_prompt_builder(|_, _, _, _, handle, window, cx| {
                    let view = cx.new(|cx| AnswerablePrompt(cx.focus_handle()));
                    let handle = handle.with_view(view.clone(), window, cx);
                    view.update(cx, |_, cx| cx.emit(crate::PromptResponse(0)));
                    handle
                });
                window.prompt(crate::PromptLevel::Info, "Prompt", None, &["Ok"], cx)
            })
            .unwrap();

        assert_eq!(response.try_recv(), Ok(Some(0)));
        assert!(
            !window
                .update(cx, |_, window, _| window.has_active_prompt())
                .unwrap()
        );
    }

    #[gpui::test]
    fn test_fullscreen_toggle_reports_current_bounds(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| EmptyView);
        let handle = AnyWindowHandle::from(window);
        let notifications = Rc::new(Cell::new(0));
        window
            .update(cx, {
                let notifications = notifications.clone();
                |_, window, cx| {
                    cx.observe_window_bounds(window, move |_, _, _| {
                        notifications.set(notifications.get() + 1)
                    })
                    .detach();
                }
            })
            .unwrap();
        let window_state = |cx: &mut TestAppContext| {
            cx.update_window(handle, |_, window, _| {
                (
                    window.is_fullscreen(),
                    window.bounds().size,
                    window.viewport_size(),
                )
            })
            .unwrap()
        };
        let initial_size = window_state(cx).1;

        window
            .update(cx, |_, window, _| window.toggle_fullscreen())
            .unwrap();
        cx.run_until_parked();
        assert_eq!(window_state(cx), (true, initial_size, initial_size));
        assert_eq!(notifications.get(), 1);

        let resized_size = size(px(800.), px(600.));
        window
            .update(cx, |_, window, _| window.toggle_fullscreen())
            .unwrap();
        cx.platform()
            .expect_window(handle)
            .simulate_resize(resized_size);
        cx.run_until_parked();
        assert_eq!(window_state(cx), (false, resized_size, resized_size));
    }

    /// Platforms that stop requesting frames for idle windows (currently web)
    /// rely on the frame waker firing whenever frame demand arises; a demand
    /// source that skips the waker shows up there as a window that silently
    /// stops repainting until unrelated activity wakes it.
    #[gpui::test]
    fn test_frame_waker_fires_on_frame_demand(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| EmptyView);
        let test_window = cx.platform().expect_window(window.into());
        // This test exercises idle wakeups, not the inactive-window frame limit.
        test_window.simulate_active_status_change(true);

        // Windows start dirty, and that can predate waker installation;
        // installing the waker must deliver the pending wake or the first
        // frame would never be requested.
        assert!(
            test_window.frame_wake_count() >= 1,
            "opening a window must wake the frame source for the initial frame"
        );

        // Serve outstanding demand (present the frame drawn by `add_window`).
        test_window.simulate_frame_request(RequestFrameOptions::default());

        // An idle window must not wake on clean frames or plain updates, or
        // the frame source could never stop.
        let baseline = test_window.frame_wake_count();
        test_window.simulate_frame_request(RequestFrameOptions::default());
        window.update(cx, |_, _, _| {}).unwrap();
        assert_eq!(
            test_window.frame_wake_count(),
            baseline,
            "clean frames and non-notifying updates must not wake the frame source"
        );

        // Notifying a view in an idle window is the core demand signal.
        window.update(cx, |_, _, cx| cx.notify()).unwrap();
        assert!(
            test_window.frame_wake_count() > baseline,
            "notifying a view in an idle window must wake the frame source"
        );

        // Serving that demand returns to idle without further wakes.
        test_window.simulate_frame_request(RequestFrameOptions::default());
        let baseline = test_window.frame_wake_count();
        test_window.simulate_frame_request(RequestFrameOptions::default());
        assert_eq!(
            test_window.frame_wake_count(),
            baseline,
            "serving demand must return the window to idle"
        );

        // Next-frame callbacks create demand without dirtying the window.
        window
            .update(cx, |_, window, _| window.on_next_frame(|_, _| {}))
            .unwrap();
        assert!(
            test_window.frame_wake_count() > baseline,
            "scheduling a next-frame callback in an idle window must wake the frame source"
        );
    }

    #[gpui::test]
    async fn scheduled_frames_redraw_inactive_app_windows_without_advancing_time(
        cx: &mut TestAppContext,
    ) {
        let window = cx
            .update(|cx| cx.open_window(WindowOptions::default(), |_, cx| cx.new(|_| EmptyView)))
            .await
            .unwrap();
        let platform_window = cx.platform().expect_window(window.into());
        cx.run_frame();
        let start = cx.executor().now();
        let draws = platform_window.draw_count();
        window
            .update(cx, |_, window, _| {
                window.on_next_frame(|window, _| window.refresh());
            })
            .unwrap();
        cx.run_frame();
        assert_eq!(platform_window.draw_count(), draws + 1);
        assert_eq!(cx.executor().now(), start);
        cx.run_frame();
        assert_eq!(platform_window.draw_count(), draws + 1);
    }

    /// Throttling must re-arm the frame source so pending callbacks can run
    /// once the scheduler clock reaches the next frame deadline.
    #[gpui::test]
    fn test_pending_next_frame_callbacks_are_not_stranded(cx: &mut TestAppContext) {
        let interval = Duration::from_secs(60);
        let window = cx
            .application_handle()
            .open_window(
                WindowOptions {
                    inactive_frame_interval: Some(interval),
                    ..Default::default()
                },
                |_, cx| cx.new(|_| EmptyView),
            )
            .unwrap();
        let test_window = cx.platform().expect_window(window.into());
        test_window.simulate_frame_request(Default::default());

        let callback_ran = Rc::new(Cell::new(false));
        window
            .update(cx, {
                let callback_ran = callback_ran.clone();
                move |_, window, _| {
                    window.on_next_frame(move |_, _| callback_ran.set(true));
                }
            })
            .unwrap();

        let baseline = test_window.frame_wake_count();
        test_window.simulate_frame_request(Default::default());
        assert!(!callback_ran.get());
        assert!(test_window.frame_wake_count() > baseline);
        cx.advance_clock(interval);
        test_window.simulate_frame_request(Default::default());
        assert!(callback_ran.get());
    }

    /// A platform message pump nested inside an active `App` borrow (such as a Win32 COM/STA call
    /// during input handling) can deliver a frame request before the outer borrow ends. Deferring
    /// without touching `App` must keep queued `on_next_frame` callbacks intact and re-arm the
    /// platform frame source so the next frame runs them.
    #[gpui::test]
    fn reentrant_frame_request_during_app_borrow_keeps_next_frame_callbacks_and_wakes_platform(
        cx: &mut TestAppContext,
    ) {
        let window = cx.add_window(|_, _| EmptyView);
        let test_window = cx.platform().expect_window(window.into());
        test_window.simulate_active_status_change(true);
        test_window.simulate_frame_request(RequestFrameOptions::default());

        let callback_ran = Rc::new(Cell::new(false));
        let draws_before = test_window.draw_count();
        window
            .update(cx, {
                let callback_ran = callback_ran.clone();
                let test_window = test_window.clone();
                move |_, window, _| {
                    window.on_next_frame({
                        let callback_ran = callback_ran.clone();
                        move |window, _| {
                            callback_ran.set(true);
                            window.refresh();
                        }
                    });
                    let baseline = test_window.frame_wake_count();
                    test_window.simulate_frame_request(RequestFrameOptions::default());
                    assert!(
                        !callback_ran.get(),
                        "re-entrant frame request must defer while App is borrowed"
                    );
                    assert!(
                        test_window.frame_wake_count() > baseline,
                        "re-entrant frame request must re-arm the platform frame source"
                    );
                }
            })
            .unwrap();

        test_window.simulate_frame_request(RequestFrameOptions::default());
        assert!(
            callback_ran.get(),
            "queued next-frame callback must survive a re-entrant frame request"
        );
        assert_eq!(test_window.draw_count(), draws_before + 1);
    }

    #[gpui::test]
    fn reentrant_frame_request_during_app_borrow_preserves_force_render_and_require_presentation(
        cx: &mut TestAppContext,
    ) {
        let interval = Duration::from_secs(60);
        let window = cx
            .application_handle()
            .open_window(
                WindowOptions {
                    inactive_frame_interval: Some(interval),
                    ..Default::default()
                },
                |_, cx| cx.new(|_| EmptyView),
            )
            .unwrap();
        let test_window = cx.platform().expect_window(window.into());
        test_window.simulate_frame_request(RequestFrameOptions::default());

        let draws_before = test_window.draw_count();
        window
            .update(cx, {
                let test_window = test_window.clone();
                move |_, _, _| {
                    let baseline = test_window.frame_wake_count();
                    test_window.simulate_frame_request(RequestFrameOptions {
                        force_render: true,
                        require_presentation: true,
                        ..Default::default()
                    });
                    assert!(test_window.frame_wake_count() > baseline);
                }
            })
            .unwrap();

        // Without advancing the clock past the 60s inactive frame interval, the deferred
        // `require_presentation` + `force_render` must still bypass throttling and draw.
        test_window.simulate_frame_request(RequestFrameOptions::default());
        assert_eq!(test_window.draw_count(), draws_before + 1);
    }

    #[gpui::test]
    fn reentrant_frame_request_during_shared_app_borrow_defers_cleanly(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| EmptyView);
        let test_window = cx.platform().expect_window(window.into());
        test_window.simulate_active_status_change(true);
        test_window.simulate_frame_request(RequestFrameOptions::default());

        let callback_ran = Rc::new(Cell::new(false));
        window
            .update(cx, {
                let callback_ran = callback_ran.clone();
                move |_, window, _| {
                    window.on_next_frame(move |_, _| callback_ran.set(true));
                }
            })
            .unwrap();

        cx.read(|_| {
            let baseline = test_window.frame_wake_count();
            test_window.simulate_frame_request(RequestFrameOptions::default());
            assert!(!callback_ran.get());
            assert!(test_window.frame_wake_count() > baseline);
        });

        test_window.simulate_frame_request(RequestFrameOptions::default());
        assert!(callback_ran.get());
    }

    #[gpui::test]
    fn animation_frame_requested_outside_a_view_draw_redraws_the_window(cx: &mut TestAppContext) {
        struct View(Rc<Cell<usize>>);

        impl Render for View {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                self.0.set(self.0.get() + 1);
                div()
            }
        }

        let render_count = Rc::new(Cell::new(0));
        let (_, mut cx) = cx.add_window_view(|_, _| View(render_count.clone()));
        let cx = &mut cx;
        cx.run_until_parked();
        let initial_render_count = render_count.get();

        cx.update(|window, cx| {
            window.request_animation_frame();
            window.run_next_frame_callbacks(cx);
        });
        cx.run_until_parked_with_frame();
        assert_eq!(render_count.get(), initial_render_count + 1);
    }

    #[gpui::test]
    fn view_that_does_not_read_its_entity_redraws_when_notified(cx: &mut TestAppContext) {
        use crate::{Animation, AnimationExt as _};

        struct Spinner {
            entity: Entity<()>,
            renders: Rc<Cell<usize>>,
            animated: bool,
        }

        impl crate::View for Spinner {
            fn entity_id(&self) -> Option<crate::EntityId> {
                Some(self.entity.entity_id())
            }

            fn render(self, _: &mut Window, _: &mut crate::App) -> impl IntoElement {
                self.renders.set(self.renders.get() + 1);
                if self.animated {
                    div()
                        .with_animation(
                            "spin",
                            Animation::new(Duration::from_secs(1)).repeat(),
                            |this, _| this,
                        )
                        .into_any_element()
                } else {
                    div().into_any_element()
                }
            }
        }

        for animated in [false, true] {
            let renders = Rc::new(Cell::new(0));
            let entity = cx.new(|_| ());
            let (_, mut cx) = cx.add_window_view({
                let (entity, renders) = (entity.clone(), renders.clone());
                move |_, cx| {
                    let panel = fn_view(cx, move |_, _| {
                        div()
                            .child(crate::ViewElement::new(Spinner {
                                entity: entity.clone(),
                                renders: renders.clone(),
                                animated,
                            }))
                            .into_any_element()
                    });
                    FnView(Box::new(move |_, _| cached_box(&panel, 40.)))
                }
            });
            let cx = &mut cx;

            for _ in 0..3 {
                let before = renders.get();
                if !animated {
                    entity.update(cx, |_, cx| cx.notify());
                }
                cx.run_frame();
                assert_eq!(renders.get(), before + 1, "animated: {animated}");
            }
        }
    }

    #[gpui::test]
    fn test_window_reports_no_raw_handle_instead_of_panicking(cx: &mut TestAppContext) {
        use raw_window_handle::{HandleError, HasDisplayHandle as _, HasWindowHandle as _};

        let window = cx.add_window(|_, _| EmptyView);
        window
            .update(cx, |_, window, _| {
                assert!(matches!(
                    window.window_handle(),
                    Err(HandleError::NotSupported)
                ));
                assert!(matches!(
                    window.display_handle(),
                    Err(HandleError::NotSupported)
                ));
            })
            .unwrap();
    }

    #[gpui::test]
    fn cached_view_follows_the_window_appearance(cx: &mut TestAppContext) {
        let seen = Rc::new(Cell::new(None));
        let (root, mut cx) = cx.add_window_view({
            let seen = seen.clone();
            move |_, cx| {
                let child = fn_view(cx, move |window, _| {
                    seen.set(Some(window.appearance()));
                    div().size_full().into_any_element()
                });
                FnView(Box::new(move |_, _| cached_box(&child, 40.)))
            }
        });
        let cx = &mut cx;
        // Only the root hears about the change, so the child is drawn again only if it
        // can't be reused.
        let _subscription = root.update_in(cx, |_, window, cx| {
            cx.observe_window_appearance(window, |_, _, cx| cx.notify())
        });
        cx.run_until_parked();
        assert_eq!(seen.get(), Some(WindowAppearance::Light));

        let handle = cx.update(|window, _| window.window_handle());
        cx.platform()
            .expect_window(handle)
            .simulate_appearance_change(WindowAppearance::Dark);
        cx.run_until_parked_with_frame();
        assert_eq!(seen.get(), Some(WindowAppearance::Dark));
    }

    #[gpui::test]
    fn test_appearance_change_runs_after_app_update(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| EmptyView);
        let observed_appearance = Rc::new(Cell::new(None));
        let _subscription = window
            .update(cx, {
                let observed_appearance = observed_appearance.clone();
                move |_, window, _| {
                    window.observe_window_appearance(move |window, _| {
                        observed_appearance.set(Some(window.appearance()));
                    })
                }
            })
            .unwrap();
        let test_window = cx.platform().expect_window(window.into());

        cx.update(|_| {
            test_window.simulate_appearance_change(WindowAppearance::Dark);
            assert_eq!(observed_appearance.get(), None);
        });
        cx.run_until_parked();

        assert_eq!(observed_appearance.get(), Some(WindowAppearance::Dark));
    }

    #[gpui::test]
    fn queued_frame_callback_wakes_a_parked_render_loop(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| Empty);
        let test_window = cx.platform().expect_window(window.into());

        assert!(test_window.simulate_scheduled_frame());
        assert!(test_window.simulate_scheduled_frame());
        assert!(!test_window.frame_scheduled());

        cx.update_window(window.into(), |_, window, _| {
            window.active.set(true);
            window.on_next_frame(|_, _| {});
        })
        .unwrap();
        assert!(
            test_window.frame_scheduled(),
            "queuing work on a parked window must wake the render loop"
        );

        assert!(test_window.simulate_scheduled_frame());
        assert!(
            test_window.frame_scheduled(),
            "presenting the frame must await one compositor callback"
        );
        assert!(test_window.simulate_scheduled_frame());
        assert!(!test_window.frame_scheduled());
    }

    #[gpui::test]
    fn pending_presentation_wakes_a_parked_render_loop(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| Empty);
        let test_window = cx.platform().expect_window(window.into());

        assert!(test_window.simulate_scheduled_frame());
        assert!(test_window.simulate_scheduled_frame());
        assert!(!test_window.frame_scheduled());

        cx.update_window(window.into(), |_, window, cx| window.draw(cx).clear(cx))
            .unwrap();

        assert!(
            test_window.frame_scheduled(),
            "a rendered scene awaiting presentation must wake the render loop"
        );
    }

    #[gpui::test]
    fn callback_queued_during_a_frame_requests_a_follow_up(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| Empty);
        let test_window = cx.platform().expect_window(window.into());

        let callback_ran = Rc::new(Cell::new(false));
        cx.update_window(window.into(), |_, window, _| {
            let callback_ran = callback_ran.clone();
            window.on_next_frame(move |window, _| {
                window.on_next_frame(move |_, _| callback_ran.set(true));
            });
        })
        .unwrap();

        cx.run_frame();
        assert!(!callback_ran.get());
        assert!(
            test_window.frame_scheduled(),
            "a callback queued mid-frame must schedule a follow-up before the loop parks"
        );

        cx.run_frame();
        assert!(callback_ran.get());
    }

    struct RootView {
        explicit_size: bool,
        child_bounds: Rc<Cell<Bounds<Pixels>>>,
    }

    impl Render for RootView {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let child_bounds = self.child_bounds.clone();
            let root = div().flex().flex_col().child(
                canvas(
                    move |bounds, _, _| child_bounds.set(bounds),
                    |_, _, _, _| {},
                )
                .size_full(),
            );
            if self.explicit_size {
                root.w(px(300.)).h(px(200.))
            } else {
                root
            }
        }
    }

    #[test]
    fn auto_sized_window_root_fills_the_window() {
        let mut cx = TestAppContext::single();
        let child_bounds = Rc::new(Cell::new(Bounds::default()));
        let window = cx.add_window({
            let child_bounds = child_bounds.clone();
            move |_, _| RootView {
                explicit_size: false,
                child_bounds,
            }
        });

        let viewport_size = cx
            .update_window(window.into(), |_, window, cx| {
                window.draw(cx).clear(cx);
                window.viewport_size()
            })
            .unwrap();

        assert_eq!(child_bounds.get().size, viewport_size);
    }

    #[gpui::test]
    fn window_root_reaches_the_surface_edge_at_half_a_device_pixel(cx: &mut TestAppContext) {
        struct Filled;
        impl Render for Filled {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div().size_full().bg(crate::red())
            }
        }
        let (_, mut cx) = cx.add_window_view(|_, _| Filled);
        let cx = &mut cx;
        // 301.5 by 151.5 device pixels, and the surface has 302 by 152.
        cx.simulate_resize(size(px(201.), px(101.)));
        cx.simulate_scale_factor_change(1.5);
        let quads = cx.update(|window, cx| {
            window.draw(cx).clear(cx);
            window.painted_quads()
        });
        assert_eq!(quads[0].bounds.size, size(px(302.), px(152.)).scale(1.));
    }

    #[test]
    fn explicitly_sized_window_root_keeps_its_size() {
        let mut cx = TestAppContext::single();
        let child_bounds = Rc::new(Cell::new(Bounds::default()));
        let window = cx.add_window({
            let child_bounds = child_bounds.clone();
            move |_, _| RootView {
                explicit_size: true,
                child_bounds,
            }
        });

        cx.update_window(window.into(), |_, window, cx| {
            window.draw(cx).clear(cx);
        })
        .unwrap();

        assert_eq!(child_bounds.get().size, size(px(300.), px(200.)));
    }

    #[cfg(not(target_family = "wasm"))]
    #[gpui::test]
    fn a11y_adapter_is_told_about_the_window_bounds(cx: &mut TestAppContext) {
        let (_, mut cx) = cx.add_window_view(|_, _| crate::EmptyView);
        let cx = &mut cx;
        let platform_window = cx.platform_window();
        let opened = cx.update(|window, _| window.bounds());
        assert_eq!(platform_window.a11y_window_bounds(), Some(opened));

        // A move without a resize, as when the user drags the title bar.
        let moved = Bounds::new(opened.origin + point(px(40.), px(60.)), opened.size);
        cx.update(|window, _| window.set_bounds(moved, None));
        cx.run_until_parked();
        assert_eq!(platform_window.a11y_window_bounds(), Some(moved));
    }

    #[gpui::test]
    fn a11y_debug_capture_can_be_disabled_and_reenabled(cx: &mut TestAppContext) {
        let (_, mut cx) = cx.add_window_view(|_, _| crate::EmptyView);
        let cx = &mut cx;
        cx.simulate_accessibility_activation();
        cx.run_until_parked();

        cx.update(|window, cx| {
            window.set_a11y_debug_capture(false);
            window.draw(cx).clear(cx);
            assert_eq!(window.last_a11y_tree_update(), None);
            assert_eq!(window.debug_a11y_tree_json(), None);

            window.set_a11y_debug_capture(true);
            window.draw(cx).clear(cx);
            assert!(window.last_a11y_tree_update().is_some());
            assert!(window.debug_a11y_tree_json().is_some());
        });
    }

    #[gpui::test]
    fn a11y_root_node_covers_the_window(cx: &mut TestAppContext) {
        let (_, mut cx) = cx.add_window_view(|_, _| crate::EmptyView);
        cx.simulate_accessibility_activation();

        for window_size in [size(px(400.), px(300.)), size(px(250.), px(500.))] {
            cx.simulate_resize(window_size);
            cx.update(|window, cx| {
                window.draw(cx).clear(cx);
                let update = window.last_a11y_tree_update().unwrap();
                let (_, root) = update
                    .nodes
                    .iter()
                    .find(|(id, _)| *id == super::a11y::ROOT_NODE_ID)
                    .unwrap();
                let scale_factor = window.scale_factor();
                assert_eq!(
                    root.bounds(),
                    Some(accesskit::Rect {
                        x0: 0.,
                        y0: 0.,
                        x1: f64::from(window_size.width.0 * scale_factor),
                        y1: f64::from(window_size.height.0 * scale_factor),
                    })
                );
            });
        }
    }

    #[gpui::test]
    fn a11y_root_node_follows_the_window_title(cx: &mut TestAppContext) {
        struct TitledView {
            title: &'static str,
        }

        impl Render for TitledView {
            fn render(&mut self, window: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                if !self.title.is_empty() {
                    window.set_window_title(self.title);
                }
                Empty
            }
        }

        let (view, mut cx) = cx.add_window_view(|_, _| TitledView { title: "" });
        let cx = &mut cx;
        cx.simulate_accessibility_activation();
        cx.run_until_parked();

        let root_label = |cx: &mut crate::VisualTestContext| {
            cx.update(|window, _| {
                let update = window.last_a11y_tree_update().unwrap();
                let (_, root) = update
                    .nodes
                    .iter()
                    .find(|(id, _)| *id == super::a11y::ROOT_NODE_ID)
                    .unwrap();
                root.label().map(str::to_string)
            })
        };

        // Nothing else redraws the window after this change.
        cx.update(|window, _| window.set_window_title("Inbox"));
        cx.run_until_parked_with_frame();
        assert_eq!(root_label(cx).as_deref(), Some("Inbox"));

        view.update(cx, |view, cx| {
            view.title = "Drafts";
            cx.notify();
        });
        cx.run_until_parked_with_frame();
        assert_eq!(root_label(cx).as_deref(), Some("Drafts"));
    }

    struct ClippedButtonView {
        clicked: Rc<RefCell<Vec<&'static str>>>,
    }

    impl Render for ClippedButtonView {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let button = |name: &'static str| {
                let clicked = self.clicked.clone();
                div()
                    .id(name)
                    .role(accesskit::Role::Button)
                    .aria_label(name)
                    .flex_none()
                    .w_full()
                    .h(px(20.))
                    .on_click(move |_, _, _| clicked.borrow_mut().push(name))
            };

            div()
                .size_full()
                .flex()
                .flex_col()
                .child(
                    div()
                        .id("scroll")
                        .flex()
                        .flex_col()
                        .flex_none()
                        .w_full()
                        .h(px(40.))
                        .overflow_y_scroll()
                        .child(div().flex_none().h(px(30.)))
                        .child(button("partly visible"))
                        .child(button("scrolled out")),
                )
                .child(button("underneath").h(px(60.)))
        }
    }

    #[cfg(not(target_family = "wasm"))]
    #[gpui::test]
    fn a11y_click_only_reaches_the_visible_part_of_a_node(cx: &mut TestAppContext) {
        let clicked = Rc::new(RefCell::new(Vec::new()));
        let (_, mut cx) = cx.add_window_view({
            let clicked = clicked.clone();
            move |_, _| ClippedButtonView { clicked }
        });
        let cx = &mut cx;
        cx.simulate_accessibility_activation();

        for (label, expected) in [
            ("partly visible", vec!["partly visible"]),
            ("scrolled out", vec![]),
            ("underneath", vec!["underneath"]),
        ] {
            cx.update(|window, cx| {
                window.draw(cx).clear(cx);
                let update = window.last_a11y_tree_update().unwrap();
                let (target_node, target_tree) = update
                    .nodes
                    .iter()
                    .find(|(_, node)| node.label() == Some(label))
                    .map(|(id, _)| (*id, update.tree_id))
                    .unwrap();
                window.handle_a11y_action(
                    accesskit::ActionRequest {
                        action: accesskit::Action::Click,
                        target_tree,
                        target_node,
                        data: None,
                    },
                    cx,
                );
            });
            assert_eq!(*clicked.borrow(), expected, "clicking {label:?}");
            clicked.borrow_mut().clear();
        }
    }

    struct CoveredButtonView {
        clicked: Rc<RefCell<Vec<&'static str>>>,
    }

    impl Render for CoveredButtonView {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let button = |name: &'static str| {
                let clicked = self.clicked.clone();
                div()
                    .id(name)
                    .role(accesskit::Role::Button)
                    .aria_label(name)
                    .on_click(move |_, _, _| clicked.borrow_mut().push(name))
            };
            let dismissed = self.clicked.clone();

            div()
                .size_full()
                .child(button("covered").size(px(40.)))
                .child(
                    div()
                        .absolute()
                        .inset_0()
                        .occlude()
                        .on_mouse_down(MouseButton::Left, move |_, _, _| {
                            dismissed.borrow_mut().push("backdrop")
                        })
                        .child(button("in dialog").mt(px(100.)).size(px(40.)).occlude()),
                )
        }
    }

    #[cfg(not(target_family = "wasm"))]
    #[gpui::test]
    fn a11y_click_does_not_reach_what_covers_a_node(cx: &mut TestAppContext) {
        let clicked = Rc::new(RefCell::new(Vec::new()));
        let (_, mut cx) = cx.add_window_view({
            let clicked = clicked.clone();
            move |_, _| CoveredButtonView { clicked }
        });
        let cx = &mut cx;
        cx.simulate_accessibility_activation();

        for (label, expected) in [("covered", vec![]), ("in dialog", vec!["in dialog"])] {
            cx.update(|window, cx| {
                window.draw(cx).clear(cx);
                let update = window.last_a11y_tree_update().unwrap();
                let (target_node, target_tree) = update
                    .nodes
                    .iter()
                    .find(|(_, node)| node.label() == Some(label))
                    .map(|(id, _)| (*id, update.tree_id))
                    .unwrap();
                window.handle_a11y_action(
                    accesskit::ActionRequest {
                        action: accesskit::Action::Click,
                        target_tree,
                        target_node,
                        data: None,
                    },
                    cx,
                );
            });
            assert_eq!(*clicked.borrow(), expected, "clicking {label:?}");
            clicked.borrow_mut().clear();
        }
    }

    struct InvisibleButtonView {
        clicked: Rc<RefCell<Vec<&'static str>>>,
    }

    impl Render for InvisibleButtonView {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let button = |name: &'static str| {
                let clicked = self.clicked.clone();
                div()
                    .id(name)
                    .role(accesskit::Role::Button)
                    .aria_label(name)
                    .size(px(20.))
                    .on_click(move |_, _, cx| {
                        cx.stop_propagation();
                        clicked.borrow_mut().push(name)
                    })
            };

            button("row")
                .size_full()
                .child(button("delete").invisible())
                .child(div().invisible().child(button("nested")))
                .child(button("reply"))
        }
    }

    #[cfg(not(target_family = "wasm"))]
    #[gpui::test]
    fn a11y_click_on_an_invisible_node_does_not_reach_what_is_behind_it(cx: &mut TestAppContext) {
        let clicked = Rc::new(RefCell::new(Vec::new()));
        let (_, mut cx) = cx.add_window_view({
            let clicked = clicked.clone();
            move |_, _| InvisibleButtonView { clicked }
        });
        let cx = &mut cx;
        cx.simulate_accessibility_activation();

        for (label, expected) in [
            ("delete", vec![]),
            ("nested", vec![]),
            ("reply", vec!["reply"]),
            ("row", vec!["row"]),
        ] {
            cx.update(|window, cx| {
                window.draw(cx).clear(cx);
                let update = window.last_a11y_tree_update().unwrap();
                let (target_node, target_tree) = update
                    .nodes
                    .iter()
                    .find(|(_, node)| node.label() == Some(label))
                    .map(|(id, _)| (*id, update.tree_id))
                    .unwrap();
                window.handle_a11y_action(
                    accesskit::ActionRequest {
                        action: accesskit::Action::Click,
                        target_tree,
                        target_node,
                        data: None,
                    },
                    cx,
                );
            });
            assert_eq!(*clicked.borrow(), expected, "clicking {label:?}");
            clicked.borrow_mut().clear();
        }
    }

    #[cfg(not(target_family = "wasm"))]
    fn click_accessible_button(window: &mut Window, cx: &mut crate::App) {
        let update = window.last_a11y_tree_update().unwrap();
        let (target_node, _) = update
            .nodes
            .iter()
            .find(|(_, node)| node.role() == accesskit::Role::Button)
            .unwrap();
        window.handle_a11y_action(
            accesskit::ActionRequest {
                action: accesskit::Action::Click,
                target_tree: update.tree_id,
                target_node: *target_node,
                data: None,
            },
            cx,
        );
    }

    #[cfg(not(target_family = "wasm"))]
    #[gpui::test]
    fn a11y_expand_and_collapse_click_a_node_without_its_own_listener(cx: &mut TestAppContext) {
        struct DisclosureView {
            events: Rc<RefCell<Vec<&'static str>>>,
        }

        impl Render for DisclosureView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let disclosure = |name: &'static str| {
                    div()
                        .id(name)
                        .role(accesskit::Role::Button)
                        .aria_label(name)
                        .aria_expanded(false)
                        .size(px(20.))
                };
                let record = |event: &'static str| {
                    let events = self.events.clone();
                    move || events.borrow_mut().push(event)
                };
                let (clicked, click_action) = (record("clicked"), record("click action"));
                let (expand_action, clicked_too) = (record("expand action"), record("clicked"));

                div()
                    .size_full()
                    .child(disclosure("on_click").on_click(move |_, _, _| clicked()))
                    .child(
                        disclosure("click action")
                            .on_a11y_action(accesskit::Action::Click, move |_, _, _| {
                                click_action()
                            }),
                    )
                    .child(
                        disclosure("expand action")
                            .on_click(move |_, _, _| clicked_too())
                            .on_a11y_action(accesskit::Action::Expand, move |_, _, _| {
                                expand_action()
                            }),
                    )
            }
        }

        let events = Rc::new(RefCell::new(Vec::new()));
        let (_, mut cx) = cx.add_window_view({
            let events = events.clone();
            move |_, _| DisclosureView { events }
        });
        let cx = &mut cx;
        cx.simulate_accessibility_activation();

        for (label, action, expected) in [
            ("on_click", accesskit::Action::Expand, "clicked"),
            ("on_click", accesskit::Action::Collapse, "clicked"),
            ("click action", accesskit::Action::Expand, "click action"),
            ("expand action", accesskit::Action::Expand, "expand action"),
        ] {
            cx.update(|window, cx| {
                window.draw(cx).clear(cx);
                let update = window.last_a11y_tree_update().unwrap();
                let (target_node, target_tree) = update
                    .nodes
                    .iter()
                    .find(|(_, node)| node.label() == Some(label))
                    .map(|(id, _)| (*id, update.tree_id))
                    .unwrap();
                window.handle_a11y_action(
                    accesskit::ActionRequest {
                        action,
                        target_tree,
                        target_node,
                        data: None,
                    },
                    cx,
                );
            });
            assert_eq!(*events.borrow(), [expected], "{action:?} on {label:?}");
            events.borrow_mut().clear();
        }
    }

    #[gpui::test]
    fn a11y_listeners_are_not_kept_while_accessibility_is_inactive(cx: &mut TestAppContext) {
        struct CustomControlView {
            captured: Rc<()>,
        }

        impl Render for CustomControlView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let captured = self.captured.clone();
                canvas(
                    |_, _, _| {},
                    move |_, _, window, _| {
                        window.on_a11y_action(
                            accesskit::NodeId(1),
                            accesskit::Action::Increment,
                            move |_, _, _| drop(captured.clone()),
                        );
                    },
                )
                .size_full()
            }
        }

        let captured = Rc::new(());
        let (_, mut cx) = cx.add_window_view({
            let captured = captured.clone();
            move |_, _| CustomControlView { captured }
        });
        let cx = &mut cx;
        for _ in 0..3 {
            cx.update(|window, cx| {
                window.refresh();
                window.draw(cx).clear(cx);
            });
        }

        // Only this test and the view hold the value.
        assert_eq!(Rc::strong_count(&captured), 2);
    }

    #[cfg(not(target_family = "wasm"))]
    #[gpui::test]
    fn a11y_click_does_not_move_the_pointer(cx: &mut TestAppContext) {
        struct ButtonView {
            clicks: Rc<Cell<usize>>,
            hovered: Rc<Cell<bool>>,
        }

        impl Render for ButtonView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let clicks = self.clicks.clone();
                let hovered = self.hovered.clone();
                div()
                    .id("button")
                    .role(accesskit::Role::Button)
                    .on_click(move |_, _, _| clicks.set(clicks.get() + 1))
                    .size(px(40.))
                    .child(
                        canvas(
                            |bounds, window, _| {
                                window.insert_hitbox(bounds, crate::HitboxBehavior::Normal)
                            },
                            move |_, hitbox, window, _| hovered.set(hitbox.is_hovered(window)),
                        )
                        .size_full(),
                    )
            }
        }

        let clicks = Rc::new(Cell::new(0));
        let hovered = Rc::new(Cell::new(false));
        let (_, mut cx) = cx.add_window_view({
            let (clicks, hovered) = (clicks.clone(), hovered.clone());
            move |_, _| ButtonView { clicks, hovered }
        });
        let cx = &mut cx;
        cx.simulate_accessibility_activation();
        let pointer = point(px(200.), px(200.));
        cx.simulate_mouse_move(pointer, None, crate::Modifiers::default());

        cx.update(|window, cx| {
            window.draw(cx).clear(cx);
            click_accessible_button(window, cx);
            assert_eq!(clicks.get(), 1);

            window.draw(cx).clear(cx);
            assert!(!hovered.get(), "the button looks hovered");
            assert_eq!(window.mouse_position(), pointer);
        });

        let position = point(px(10.), px(10.));
        cx.simulate_mouse_move(position, None, crate::Modifiers::none());
        cx.simulate_event(crate::MouseExitEvent {
            position,
            ..Default::default()
        });
        cx.update(|window, cx| {
            window.draw(cx).clear(cx);
            assert!(!hovered.get());
            click_accessible_button(window, cx);
            assert_eq!(clicks.get(), 2);
            window.draw(cx).clear(cx);
            assert!(!hovered.get(), "the pointer is still outside the window");
        });
    }

    #[cfg(not(target_family = "wasm"))]
    #[gpui::test]
    fn a11y_click_preserves_keyboard_focus_styling_and_modifiers(cx: &mut TestAppContext) {
        struct InputView {
            focus: FocusHandle,
            clicked: Rc<Cell<Option<crate::Modifiers>>>,
        }

        impl Render for InputView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let clicked = self.clicked.clone();
                div()
                    .size_full()
                    .child(
                        div()
                            .id("input")
                            .role(accesskit::Role::TextInput)
                            .track_focus(&self.focus)
                            .size(px(40.))
                            .focus_visible(|style| style.w(px(80.))),
                    )
                    .child(
                        div()
                            .id("button")
                            .role(accesskit::Role::Button)
                            .focusable()
                            .size(px(40.))
                            .on_mouse_down(MouseButton::Left, |_, window, _| {
                                window.prevent_default()
                            })
                            .on_click(move |event, _, _| clicked.set(Some(event.modifiers()))),
                    )
            }
        }

        let clicked = Rc::new(Cell::new(None));
        let (_, mut cx) = cx.add_window_view(|window, cx| {
            let focus = cx.focus_handle();
            window.focus(&focus, cx);
            InputView {
                focus,
                clicked: clicked.clone(),
            }
        });
        let cx = &mut cx;
        cx.simulate_accessibility_activation();
        cx.simulate_keystrokes("left");
        cx.simulate_modifiers_change(crate::Modifiers::shift());
        cx.update(|window, cx| {
            window.draw(cx).clear(cx);
            let focused = window.last_a11y_tree_update().unwrap().focus;
            assert_eq!(window.a11y.node_bounds[&focused].size.width, px(80.));
            assert_eq!(window.modifiers(), crate::Modifiers::shift());
            click_accessible_button(window, cx);
            assert_eq!(clicked.get(), Some(crate::Modifiers::none()));
            window.draw(cx).clear(cx);
            assert_eq!(window.last_a11y_tree_update().unwrap().focus, focused);
            assert_eq!(window.a11y.node_bounds[&focused].size.width, px(80.));
            assert_eq!(window.modifiers(), crate::Modifiers::shift());
        });
    }

    struct FileDragView {
        path: PathBuf,
        observed_drag_moves: Rc<RefCell<Vec<Point<Pixels>>>>,
        observed_drops: Rc<RefCell<Vec<PathBuf>>>,
    }

    struct FileDropExitView(Rc<Cell<usize>>);

    impl Render for FileDropExitView {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div().size_full().on_file_drop_exit({
                let observed_file_drop_exit = self.0.clone();
                move |_, _, _| observed_file_drop_exit.set(observed_file_drop_exit.get() + 1)
            })
        }
    }

    impl Render for FileDragView {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div()
                .id("file-drag")
                .size_full()
                .on_drag(self.path.clone(), |_, _, _, cx| {
                    assert!(!cx.has_active_drag());
                    cx.new(|_| Empty)
                })
                .external_drag_payload(|path: &PathBuf, _, cx| {
                    assert!(cx.has_active_drag());
                    Some(ExternalDragPayload::Files(FileDragPaths::new([(
                        path.clone(),
                        true,
                    )])))
                })
                .on_drag_move({
                    let observed_drag_moves = self.observed_drag_moves.clone();
                    move |event: &DragMoveEvent<PathBuf>, _, cx| {
                        assert_eq!(event.dragged_item().downcast_ref(), Some(event.drag(cx)));
                        observed_drag_moves.borrow_mut().push(event.event.position);
                    }
                })
                .can_drop(|_, _, cx| {
                    assert!(!cx.has_active_drag());
                    true
                })
                .on_drop({
                    let observed_drops = self.observed_drops.clone();
                    move |path: &PathBuf, _, cx| {
                        assert!(!cx.has_active_drag());
                        observed_drops.borrow_mut().push(path.clone());
                    }
                })
        }
    }

    struct Drag {
        window: AnyWindowHandle,
        observed_drag_moves: Rc<RefCell<Vec<Point<Pixels>>>>,
        observed_drops: Rc<RefCell<Vec<PathBuf>>>,
    }

    fn start_drag(cx: &mut TestAppContext, path: PathBuf, platform_result: bool) -> Drag {
        start_drag_with_preheld_buttons(cx, path, platform_result, &[])
    }

    fn start_drag_with_preheld_buttons(
        cx: &mut TestAppContext,
        path: PathBuf,
        platform_result: bool,
        preheld_buttons: &[MouseButton],
    ) -> Drag {
        let observed_drag_moves = Rc::new(RefCell::new(Vec::new()));
        let observed_drops = Rc::new(RefCell::new(Vec::new()));
        let window: AnyWindowHandle = cx
            .add_window({
                let observed_drag_moves = observed_drag_moves.clone();
                let observed_drops = observed_drops.clone();
                move |_, _| FileDragView {
                    path,
                    observed_drag_moves,
                    observed_drops,
                }
            })
            .into();
        cx.platform()
            .expect_window(window)
            .set_start_external_drag_result(platform_result);

        let update_result = cx.update_window(window, |_, window, cx| {
            window.draw(cx).clear(cx);
            for button in preheld_buttons.iter().copied().chain([MouseButton::Left]) {
                window.dispatch_event(
                    MouseDownEvent {
                        position: point(px(10.), px(10.)),
                        button,
                        modifiers: Default::default(),
                        click_count: 1,
                        first_mouse: false,
                    }
                    .to_platform_input(),
                    cx,
                );
            }
            window.dispatch_event(
                MouseMoveEvent {
                    position: point(px(20.), px(20.)),
                    pressed_button: Some(MouseButton::Left),
                    modifiers: Default::default(),
                }
                .to_platform_input(),
                cx,
            );
            assert!(cx.has_active_drag());
        });
        assert!(
            update_result.is_ok(),
            "failed to start drag: {update_result:?}"
        );

        assert!(
            cx.platform()
                .expect_window(window)
                .external_drag_files()
                .is_empty()
        );
        Drag {
            window,
            observed_drag_moves,
            observed_drops,
        }
    }

    #[gpui::test]
    fn file_drag_hands_the_platform_absolute_paths(cx: &mut TestAppContext) {
        let current_dir = std::env::current_dir().unwrap();
        for (path, expected) in [
            (
                PathBuf::from("relative-drag"),
                vec![(current_dir.join("relative-drag"), true)],
            ),
            (PathBuf::new(), Vec::new()),
        ] {
            let drag = start_drag(cx, path, true);
            let update_result = cx.update_window(drag.window, |_, window, cx| {
                window.dispatch_event(
                    MouseMoveEvent {
                        position: point(px(-1.), px(20.)),
                        pressed_button: Some(MouseButton::Left),
                        modifiers: Default::default(),
                    }
                    .to_platform_input(),
                    cx,
                );
            });
            assert!(
                update_result.is_ok(),
                "failed to promote drag: {update_result:?}"
            );
            assert_eq!(
                cx.platform()
                    .expect_window(drag.window)
                    .external_drag_files(),
                expected
            );
        }
    }

    #[gpui::test]
    fn text_drag_leaves_the_window_and_comes_back(cx: &mut TestAppContext) {
        struct TextDragView(Rc<Cell<usize>>);

        impl Render for TextDragView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let drops = self.0.clone();
                div()
                    .id("text-drag")
                    .size_full()
                    .on_drag("text", |_, _, _, cx| cx.new(|_| Empty))
                    .external_drag_payload(|text: &&str, _, _| {
                        let text = TextDrag::new(*text).with_format("text/html", *b"<b>text</b>");
                        Some(ExternalDragPayload::Text(text))
                    })
                    .on_drop(move |_: &&str, _, _| drops.set(drops.get() + 1))
            }
        }

        let drops = Rc::new(Cell::new(0));
        let window: AnyWindowHandle = cx
            .add_window({
                let drops = drops.clone();
                move |_, _| TextDragView(drops)
            })
            .into();
        let platform_window = cx.platform().expect_window(window);
        platform_window.set_start_external_drag_result(true);
        let update_result = cx.update_window(window, |_, window, cx| {
            window.draw(cx).clear(cx);
            let press = MouseDownEvent {
                position: point(px(10.), px(10.)),
                button: MouseButton::Left,
                modifiers: Default::default(),
                click_count: 1,
                first_mouse: false,
            };
            window.dispatch_event(press.to_platform_input(), cx);
            for x in [20., -1.] {
                let drag = MouseMoveEvent {
                    position: point(px(x), px(20.)),
                    pressed_button: Some(MouseButton::Left),
                    modifiers: Default::default(),
                };
                window.dispatch_event(drag.to_platform_input(), cx);
            }
            assert!(!cx.has_active_drag());

            let position = point(px(30.), px(30.));
            let paths = ExternalPaths::default();
            let entered = FileDropEvent::Entered { position, paths };
            window.dispatch_event(entered.to_platform_input(), cx);
            assert!(
                cx.active_drag_value()
                    .is_some_and(|value| value.is::<&str>())
            );
            let dropped = FileDropEvent::Submit { position };
            window.dispatch_event(dropped.to_platform_input(), cx);
            window.dispatch_event(FileDropEvent::Ended.to_platform_input(), cx);
            assert!(!cx.has_active_drag());
        });
        assert!(
            update_result.is_ok(),
            "failed to drag text: {update_result:?}"
        );
        let text = platform_window.external_drag_text().expect("dragged text");
        assert_eq!(text.text(), "text");
        assert_eq!(
            text.formats(),
            [("text/html".to_owned(), Arc::from(*b"<b>text</b>"))]
        );
        assert!(platform_window.external_drag_files().is_empty());
        assert_eq!(drops.get(), 1);
    }

    #[gpui::test]
    fn file_drag_is_promoted_once_and_restored_in_source_window(cx: &mut TestAppContext) {
        let successful_path = std::env::temp_dir().join("successful-drag");
        let successful = start_drag(cx, successful_path.clone(), true);
        let outside_position = point(px(-1.), px(20.));
        let update_result = cx.update_window(successful.window, |_, window, cx| {
            window.dispatch_event(
                MouseMoveEvent {
                    position: outside_position,
                    pressed_button: Some(MouseButton::Left),
                    modifiers: Default::default(),
                }
                .to_platform_input(),
                cx,
            );
            assert!(!cx.has_active_drag());
        });
        assert!(
            update_result.is_ok(),
            "failed to promote drag: {update_result:?}"
        );
        assert_eq!(
            cx.platform()
                .expect_window(successful.window)
                .external_drag_files(),
            [(successful_path.clone(), true)]
        );
        // Views must still see the move that leaves the window, otherwise they never learn to tear
        // down the drag state they built up while the pointer was inside.
        assert_eq!(
            successful.observed_drag_moves.borrow().last(),
            Some(&outside_position)
        );

        let first_destination_exit_count = Rc::new(Cell::new(0));
        let first_destination: AnyWindowHandle = cx
            .add_window({
                let first_destination_exit_count = first_destination_exit_count.clone();
                move |_, _| FileDropExitView(first_destination_exit_count)
            })
            .into();
        let second_destination_exit_count = Rc::new(Cell::new(0));
        let second_destination: AnyWindowHandle = cx
            .add_window({
                let second_destination_exit_count = second_destination_exit_count.clone();
                move |_, _| FileDropExitView(second_destination_exit_count)
            })
            .into();
        let reentry_position = point(px(30.), px(30.));
        let external_paths = || ExternalPaths([successful_path.clone()].into_iter().collect());
        let update_result = cx.update_window(first_destination, |_, window, cx| {
            window.draw(cx).clear(cx);
            window.dispatch_event(
                FileDropEvent::Entered {
                    position: reentry_position,
                    paths: external_paths(),
                }
                .to_platform_input(),
                cx,
            );
            assert!(
                cx.active_drag_value()
                    .is_some_and(|value| value.is::<ExternalPaths>())
            );
            // Выход мыши может прийти раньше уведомления о выходе файла.
            window.dispatch_event(
                crate::MouseExitEvent {
                    position: reentry_position,
                    ..Default::default()
                }
                .to_platform_input(),
                cx,
            );
            window.dispatch_event(FileDropEvent::Exited.to_platform_input(), cx);
            assert!(!cx.has_active_drag());
            assert_eq!(first_destination_exit_count.get(), 1);
            assert_eq!(second_destination_exit_count.get(), 0);
        });
        assert!(
            update_result.is_ok(),
            "failed to handle drag in first destination window: {update_result:?}"
        );

        let update_result = cx.update_window(second_destination, |_, window, cx| {
            window.draw(cx).clear(cx);
            window.dispatch_event(
                PlatformInput::KeyDown(KeyDownEvent {
                    keystroke: Keystroke::parse("down").expect("valid keystroke"),
                    is_held: false,
                    prefer_character_input: false,
                }),
                cx,
            );
            window.dispatch_event(
                FileDropEvent::Entered {
                    position: reentry_position,
                    paths: external_paths(),
                }
                .to_platform_input(),
                cx,
            );
            assert!(
                cx.active_drag_value()
                    .is_some_and(|value| value.is::<ExternalPaths>())
            );
            assert_eq!(first_destination_exit_count.get(), 1);
            assert_eq!(second_destination_exit_count.get(), 0);

            window.dispatch_event(FileDropEvent::Exited.to_platform_input(), cx);
            assert!(!cx.has_active_drag());
            assert_eq!(first_destination_exit_count.get(), 1);
            assert_eq!(second_destination_exit_count.get(), 1);
        });
        assert!(
            update_result.is_ok(),
            "failed to handle drag in second destination window: {update_result:?}"
        );

        let update_result = cx.update_window(successful.window, |_, window, cx| {
            window.dispatch_event(
                FileDropEvent::Entered {
                    position: reentry_position,
                    paths: external_paths(),
                }
                .to_platform_input(),
                cx,
            );
            assert!(
                cx.active_drag_value()
                    .is_some_and(|value| value.is::<PathBuf>())
            );
            assert_eq!(
                successful.observed_drag_moves.borrow().last(),
                Some(&reentry_position)
            );

            cx.exit_platform_file_drag(second_destination.window_id());
            assert!(cx.has_active_drag());

            window.dispatch_event(FileDropEvent::Exited.to_platform_input(), cx);
            assert!(!cx.has_active_drag());

            window.dispatch_event(
                FileDropEvent::Entered {
                    position: reentry_position,
                    paths: external_paths(),
                }
                .to_platform_input(),
                cx,
            );
            assert!(
                cx.active_drag_value()
                    .is_some_and(|value| value.is::<PathBuf>())
            );

            window.dispatch_event(
                FileDropEvent::Submit {
                    position: reentry_position,
                }
                .to_platform_input(),
                cx,
            );
            assert_eq!(
                successful.observed_drops.borrow().as_slice(),
                std::slice::from_ref(&successful_path)
            );
            assert!(!cx.has_active_drag());

            window.dispatch_event(FileDropEvent::Exited.to_platform_input(), cx);
            assert!(!cx.has_active_drag());
            window.dispatch_event(FileDropEvent::Ended.to_platform_input(), cx);
            assert!(!cx.has_active_drag());

            window.dispatch_event(
                FileDropEvent::Entered {
                    position: reentry_position,
                    paths: external_paths(),
                }
                .to_platform_input(),
                cx,
            );
            assert!(
                cx.active_drag_value()
                    .is_some_and(|value| value.is::<ExternalPaths>())
            );
            window.dispatch_event(FileDropEvent::Exited.to_platform_input(), cx);
        });
        assert!(
            update_result.is_ok(),
            "failed to restore drag in source window: {update_result:?}"
        );

        let cancelled_path = PathBuf::from("/tmp/cancelled-drag");
        let cancelled = start_drag(cx, cancelled_path.clone(), true);
        let update_result = cx.update_window(cancelled.window, |_, window, cx| {
            window.dispatch_event(
                MouseMoveEvent {
                    position: outside_position,
                    pressed_button: Some(MouseButton::Left),
                    modifiers: Default::default(),
                }
                .to_platform_input(),
                cx,
            );
            assert!(!cx.has_active_drag());

            window.dispatch_event(
                FileDropEvent::Entered {
                    position: reentry_position,
                    paths: ExternalPaths([cancelled_path].into_iter().collect()),
                }
                .to_platform_input(),
                cx,
            );
            assert!(
                cx.active_drag_value()
                    .is_some_and(|value| value.is::<PathBuf>())
            );
            assert!(cx.stop_active_drag(window));
            assert!(!cx.has_active_drag());
        });
        assert!(
            update_result.is_ok(),
            "failed to cancel restored drag: {update_result:?}"
        );
        assert!(!cx.update(|cx| cx.end_platform_drag(cancelled.window.window_id())));

        let removed_path = PathBuf::from("/tmp/removed-window-drag");
        let removed = start_drag(cx, removed_path, true);
        let removed_window_id = removed.window.window_id();
        let update_result = cx.update_window(removed.window, |_, window, cx| {
            window.dispatch_event(
                MouseMoveEvent {
                    position: outside_position,
                    pressed_button: Some(MouseButton::Left),
                    modifiers: Default::default(),
                }
                .to_platform_input(),
                cx,
            );
            assert!(!cx.has_active_drag());
            window.remove_window();
        });
        assert!(
            update_result.is_ok(),
            "failed to remove drag source window: {update_result:?}"
        );
        assert!(!cx.update(|cx| cx.end_platform_drag(removed_window_id)));

        let failed_path = std::env::temp_dir().join("failed-drag");
        let failed = start_drag(cx, failed_path.clone(), false);
        let update_result = cx.update_window(failed.window, |_, window, cx| {
            for x_position in [-1., -2.] {
                window.dispatch_event(
                    MouseMoveEvent {
                        position: point(px(x_position), px(20.)),
                        pressed_button: Some(MouseButton::Left),
                        modifiers: Default::default(),
                    }
                    .to_platform_input(),
                    cx,
                );
            }
            assert!(cx.has_active_drag());
        });
        assert!(
            update_result.is_ok(),
            "failed to retain drag after platform failure: {update_result:?}"
        );
        assert_eq!(
            cx.platform()
                .expect_window(failed.window)
                .external_drag_files(),
            [(failed_path, true)]
        );
    }

    #[gpui::test]
    fn closing_the_source_window_keeps_its_file_drag_over_another_window(cx: &mut TestAppContext) {
        let path = std::env::temp_dir().join("torn-off-drag");
        let drag = start_drag(cx, path.clone(), true);
        let (_, mut target) = cx.add_window_view(|_, _| Empty);
        let target = &mut target;

        target
            .update_window(drag.window, |_, window, cx| {
                window.dispatch_event(
                    MouseMoveEvent {
                        position: point(px(-1.), px(20.)),
                        pressed_button: Some(MouseButton::Left),
                        modifiers: Default::default(),
                    }
                    .to_platform_input(),
                    cx,
                );
                assert!(!cx.has_active_drag());
            })
            .unwrap();
        target.update(|window, cx| {
            window.dispatch_event(
                FileDropEvent::Entered {
                    position: point(px(20.), px(20.)),
                    paths: ExternalPaths([path].into_iter().collect()),
                }
                .to_platform_input(),
                cx,
            );
        });
        target
            .update_window(drag.window, |_, window, _| window.remove_window())
            .unwrap();

        assert!(target.update(|_, cx| cx.has_active_drag()));
    }

    #[gpui::test]
    fn closing_only_the_source_window_cancels_a_local_drag(cx: &mut TestAppContext) {
        let unrelated = cx.add_window(|_, _| Empty);
        let drag = start_drag(cx, std::env::temp_dir().join("local-drag"), false);
        let moves = Rc::new(RefCell::new(Vec::new()));
        let drops = Rc::new(RefCell::new(Vec::new()));
        let (_, mut target) = cx.add_window_view(|_, _| FileDragView {
            path: std::env::temp_dir().join("target"),
            observed_drag_moves: moves.clone(),
            observed_drops: drops.clone(),
        });
        let target = &mut target;

        unrelated
            .update(target, |_, window, _| window.remove_window())
            .unwrap();
        assert!(target.update(|_, cx| cx.has_active_drag()));

        target
            .update_window(drag.window, |_, window, _| window.remove_window())
            .unwrap();
        let still_dragging = target.update(|_, cx| cx.has_active_drag());
        let position = point(px(20.), px(20.));
        target.simulate_mouse_move(position, MouseButton::Left, Default::default());
        target.simulate_mouse_up(position, MouseButton::Left, Default::default());
        assert!(drops.borrow().is_empty(), "unexpected drops: {drops:?}");
        assert!(moves.borrow().is_empty());
        assert!(!still_dragging);
    }

    #[gpui::test]
    fn file_drag_exit_only_ends_the_drag_in_its_current_target(cx: &mut TestAppContext) {
        let first = cx.add_window(|_, _| Empty).window_id();
        let second = cx.add_window(|_, _| Empty).window_id();
        cx.update(|cx| {
            for target in [first, second] {
                cx.enter_platform_file_drag(target, Point::default(), ExternalPaths::default());
            }
            cx.exit_platform_file_drag(first);
            assert!(cx.has_active_drag());
            cx.exit_platform_file_drag(second);
            assert!(!cx.has_active_drag());
        });
    }

    #[gpui::test]
    fn external_content_is_dropped_with_what_the_source_delivered(cx: &mut TestAppContext) {
        #[derive(Default)]
        struct Heard {
            moves: Vec<ExternalContent>,
            drops: Vec<ExternalContent>,
        }
        struct ContentView(Rc<RefCell<Heard>>);

        impl Render for ContentView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let (moved, dropped) = (self.0.clone(), self.0.clone());
                div()
                    .size_full()
                    .on_drop(|_: &ExternalPaths, _, _| panic!("there are no files"))
                    .on_drag_move(move |event: &DragMoveEvent<ExternalContent>, _, cx| {
                        moved.borrow_mut().moves.push(event.drag(cx).clone());
                    })
                    .on_drop(move |content: &ExternalContent, _, _| {
                        dropped.borrow_mut().drops.push(content.clone());
                    })
            }
        }

        let heard = Rc::new(RefCell::new(Heard::default()));
        let (_, mut cx) = cx.add_window_view(|_, _| ContentView(heard.clone()));
        let cx = &mut cx;
        let position = point(px(30.), px(30.));
        let kinds = ExternalContentKinds {
            image: true,
            text: true,
        };
        let text = ClipboardItem::new_string("a cat".into());
        let enter = || FileDropEvent::ContentEntered { position, kinds };
        let submit = || FileDropEvent::ContentSubmit {
            position,
            item: text.clone(),
        };

        cx.simulate_event(enter());
        cx.simulate_event(FileDropEvent::Pending { position });
        let offered = ExternalContent { kinds, item: None };
        assert_eq!(heard.take().moves, [offered.clone(), offered]);
        cx.simulate_event(FileDropEvent::Exited);
        assert!(!cx.update(|_, cx| cx.has_active_drag()));

        // The image could not be read, so there is only text.
        let delivered = ExternalContent {
            kinds: ExternalContentKinds {
                image: false,
                text: true,
            },
            item: Some(text.clone()),
        };
        cx.simulate_event(enter());
        cx.simulate_event(submit());
        assert_eq!(heard.take().drops, std::slice::from_ref(&delivered));
        assert!(!cx.update(|_, cx| cx.has_active_drag()));

        // A click before the source has delivered anything ends the drag, but drops nothing. The
        // content still arrives.
        cx.simulate_event(enter());
        cx.simulate_mouse_down(position, MouseButton::Left, Modifiers::default());
        assert!(!cx.update(|_, cx| cx.has_active_drag()));
        cx.simulate_mouse_up(position, MouseButton::Left, Modifiers::default());
        assert!(heard.take().drops.is_empty());
        cx.simulate_event(submit());
        assert_eq!(heard.take().drops, [delivered]);
    }

    #[gpui::test]
    fn promised_files_are_dropped_once_they_are_on_disk(cx: &mut TestAppContext) {
        struct FileDropView(Rc<RefCell<Vec<ExternalPaths>>>);

        impl Render for FileDropView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let drops = self.0.clone();
                div()
                    .size_full()
                    .on_drop(move |paths: &ExternalPaths, _, _| {
                        drops.borrow_mut().push(paths.clone())
                    })
            }
        }

        let drops = Rc::new(RefCell::new(Vec::new()));
        let (_, mut cx) = cx.add_window_view(|_, _| FileDropView(drops.clone()));
        let cx = &mut cx;
        let position = point(px(30.), px(30.));
        let paths = |path: &str| ExternalPaths([PathBuf::from(path)].into_iter().collect());
        let enter = || FileDropEvent::PromiseEntered {
            position,
            paths: paths("/tmp/promised"),
        };
        let submit = || FileDropEvent::PromiseSubmit {
            position,
            paths: paths("/tmp/written"),
        };

        cx.simulate_event(enter());
        cx.simulate_event(submit());
        assert_eq!(drops.take(), [paths("/tmp/written")]);

        // A click while the source still writes doesn't drop files that aren't there.
        cx.simulate_event(enter());
        cx.simulate_mouse_down(position, MouseButton::Left, Modifiers::default());
        cx.simulate_mouse_up(position, MouseButton::Left, Modifiers::default());
        assert!(drops.take().is_empty());
        cx.simulate_event(submit());
        assert_eq!(drops.take(), [paths("/tmp/written")]);
        assert!(!cx.update(|_, cx| cx.has_active_drag()));

        // Late files don't end another drag in its place.
        let other = paths("/tmp/other");
        cx.simulate_event(enter());
        cx.simulate_event(FileDropEvent::Exited);
        cx.simulate_event(FileDropEvent::Entered {
            position,
            paths: other.clone(),
        });
        cx.simulate_event(submit());
        assert!(drops.take().is_empty());
        cx.simulate_event(FileDropEvent::Submit { position });
        assert_eq!(drops.take(), [other]);
    }

    #[gpui::test]
    fn closing_the_window_under_an_external_file_drag_ends_it(cx: &mut TestAppContext) {
        struct FileDropView(Rc<RefCell<Vec<PathBuf>>>);

        impl Render for FileDropView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let drops = self.0.clone();
                div()
                    .size_full()
                    .on_drop(move |paths: &ExternalPaths, _, _| {
                        drops.borrow_mut().extend(paths.paths().iter().cloned())
                    })
            }
        }

        let first = cx.add_window(|_, _| Empty);
        let second = cx.add_window(|_, _| Empty);
        let drops = Rc::new(RefCell::new(Vec::new()));
        let (_, mut target) = cx.add_window_view(|_, _| FileDropView(drops.clone()));
        let target = &mut target;
        let position = point(px(30.), px(30.));
        let enter = |path: &str| FileDropEvent::Entered {
            position,
            paths: ExternalPaths([PathBuf::from(path)].into_iter().collect()),
        };

        // The drag moves on from the first window to the second one.
        for window in [first, second] {
            window
                .update(target, |_, window, cx| {
                    window.dispatch_event(enter("/tmp/first").to_platform_input(), cx)
                })
                .unwrap();
        }
        first
            .update(target, |_, window, _| window.remove_window())
            .unwrap();
        assert!(target.update(|_, cx| cx.has_active_drag()));
        second
            .update(target, |_, window, _| window.remove_window())
            .unwrap();
        assert!(!target.update(|_, cx| cx.has_active_drag()));

        target.simulate_event(enter("/tmp/second"));
        target.simulate_event(FileDropEvent::Submit { position });
        assert_eq!(*drops.borrow(), [PathBuf::from("/tmp/second")]);
    }

    #[gpui::test]
    fn closing_the_drag_source_in_can_drop_does_not_restore_the_drag(cx: &mut TestAppContext) {
        struct Target {
            source: AnyWindowHandle,
            dropped: Rc<RefCell<Option<PathBuf>>>,
        }

        impl Render for Target {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let source = self.source;
                let dropped = self.dropped.clone();
                div()
                    .size_full()
                    .can_drop(move |_, _, cx| {
                        if cx.windows().contains(&source) {
                            source
                                .update(cx, |_, window, _| window.remove_window())
                                .unwrap();
                        }
                        true
                    })
                    .on_drop(move |path: &PathBuf, _, _| *dropped.borrow_mut() = Some(path.clone()))
            }
        }

        let drag = start_drag(cx, std::env::temp_dir().join("local-drag"), false);
        let dropped = Rc::new(RefCell::new(None));
        let (_, mut target) = cx.add_window_view(|_, _| Target {
            source: drag.window,
            dropped: dropped.clone(),
        });
        let target = &mut target;
        let still_dragging = target.update(|_, cx| {
            assert!(!cx.windows().contains(&drag.window));
            cx.has_active_drag()
        });
        target.simulate_mouse_up(
            point(px(20.), px(20.)),
            MouseButton::Left,
            Default::default(),
        );
        assert_eq!(*dropped.borrow(), None);
        assert!(!still_dragging);
    }

    #[gpui::test]
    fn drag_survives_a_click_of_another_button(cx: &mut TestAppContext) {
        let path = std::env::temp_dir().join("drag-with-second-button");
        let drag = start_drag(cx, path.clone(), false);
        let position = point(px(20.), px(20.));
        let release = |button| {
            MouseUpEvent {
                position,
                button,
                modifiers: Default::default(),
                click_count: 1,
            }
            .to_platform_input()
        };

        cx.update_window(drag.window, |_, window, cx| {
            window.dispatch_event(
                MouseDownEvent {
                    position,
                    button: MouseButton::Right,
                    modifiers: Default::default(),
                    click_count: 1,
                    first_mouse: false,
                }
                .to_platform_input(),
                cx,
            );
            window.dispatch_event(release(MouseButton::Right), cx);
            assert_eq!(*drag.observed_drops.borrow(), Vec::<PathBuf>::new());
            assert!(cx.has_active_drag());

            window.dispatch_event(release(MouseButton::Left), cx);
            assert!(!cx.has_active_drag());
        })
        .unwrap();
        assert_eq!(*drag.observed_drops.borrow(), [path]);
    }

    #[gpui::test]
    fn click_ends_a_drag_whose_release_was_lost(cx: &mut TestAppContext) {
        let path = std::env::temp_dir().join("drag-with-lost-release");
        let drag = start_drag(cx, path.clone(), false);
        let position = point(px(20.), px(20.));

        // The left button is released where the window can't see it, for example while the
        // compositor shows its overview, and is then clicked over the window.
        cx.update_window(drag.window, |_, window, cx| {
            window.dispatch_event(
                MouseDownEvent {
                    position,
                    button: MouseButton::Left,
                    modifiers: Default::default(),
                    click_count: 1,
                    first_mouse: false,
                }
                .to_platform_input(),
                cx,
            );
            window.dispatch_event(
                MouseUpEvent {
                    position,
                    button: MouseButton::Left,
                    modifiers: Default::default(),
                    click_count: 1,
                }
                .to_platform_input(),
                cx,
            );
            assert!(!cx.has_active_drag());
        })
        .unwrap();
        assert_eq!(*drag.observed_drops.borrow(), [path]);
    }

    #[gpui::test]
    fn a_move_with_no_button_held_ends_a_drag_whose_release_was_lost(cx: &mut TestAppContext) {
        let path = std::env::temp_dir().join("drag-without-a-button");
        let drag = start_drag(cx, path, false);
        let position = point(px(30.), px(30.));

        let mut window = crate::VisualTestContext::from_window(drag.window, cx);
        window.simulate_mouse_move(position, None, Default::default());
        assert!(!window.update(|_, cx| cx.has_active_drag()));
        assert_eq!(*drag.observed_drag_moves.borrow(), []);

        window.simulate_click(position, Default::default());
        assert_eq!(*drag.observed_drops.borrow(), Vec::<PathBuf>::new());
    }

    #[gpui::test]
    fn a_move_with_no_button_held_in_another_window_ends_the_press_of_a_drag(
        cx: &mut TestAppContext,
    ) {
        let drag = start_drag(cx, std::env::temp_dir().join("drag-to-a-window"), false);
        let other_window = cx.add_window(|_, _| Empty).into();
        let is_pressed = |cx: &mut TestAppContext| {
            cx.update_window(drag.window, |_, window, _| {
                window.is_mouse_button_pressed(MouseButton::Left)
            })
            .unwrap()
        };
        assert!(is_pressed(cx));

        let mut other_window = crate::VisualTestContext::from_window(other_window, cx);
        other_window.simulate_mouse_move(point(px(30.), px(30.)), None, Default::default());
        assert!(!cx.update(|cx| cx.has_active_drag()));
        assert!(!is_pressed(cx));
    }

    #[gpui::test]
    fn drag_survives_release_of_a_button_held_before_it_started(cx: &mut TestAppContext) {
        let path = std::env::temp_dir().join("drag-with-preheld-button");
        let drag = start_drag_with_preheld_buttons(cx, path.clone(), false, &[MouseButton::Right]);
        let release = |button| {
            MouseUpEvent {
                position: point(px(20.), px(20.)),
                button,
                modifiers: Default::default(),
                click_count: 1,
            }
            .to_platform_input()
        };

        cx.update_window(drag.window, |_, window, cx| {
            window.dispatch_event(release(MouseButton::Right), cx);
            assert!(drag.observed_drops.borrow().is_empty());
            assert!(cx.has_active_drag());

            window.dispatch_event(release(MouseButton::Left), cx);
            assert!(!cx.has_active_drag());
        })
        .unwrap();
        assert_eq!(*drag.observed_drops.borrow(), [path]);
    }

    #[gpui::test]
    fn pointer_capture_survives_a_click_of_another_button(cx: &mut TestAppContext) {
        struct Slider;

        impl Render for Slider {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                canvas(
                    |bounds, window, _| window.insert_hitbox(bounds, crate::HitboxBehavior::Normal),
                    |_, hitbox, window, _| {
                        window.on_mouse_event(move |event: &MouseDownEvent, phase, window, _| {
                            if phase.bubble()
                                && event.button == MouseButton::Left
                                && hitbox.is_hovered(window)
                            {
                                window.capture_pointer(hitbox.id);
                            }
                        });
                    },
                )
                .size(px(50.))
            }
        }

        let (_, mut cx) = cx.add_window_view(|_, _| Slider);
        let cx = &mut cx;
        let inside = point(px(10.), px(10.));
        let outside = point(px(200.), px(10.));
        let captured = |cx: &mut crate::VisualTestContext| {
            cx.update(|window, _| window.captured_hitbox().is_some())
        };
        let none = crate::Modifiers::none();

        cx.simulate_mouse_down(inside, MouseButton::Left, none);
        cx.simulate_mouse_down(outside, MouseButton::Right, none);
        cx.simulate_mouse_up(outside, MouseButton::Right, none);
        assert!(captured(cx), "released by a click of another button");
        cx.simulate_mouse_up(outside, MouseButton::Left, none);
        assert!(!captured(cx));

        cx.simulate_mouse_down(outside, MouseButton::Right, none);
        cx.simulate_mouse_down(inside, MouseButton::Left, none);
        cx.simulate_mouse_up(outside, MouseButton::Right, none);
        assert!(captured(cx), "released by a button pressed before");
        cx.simulate_mouse_up(outside, MouseButton::Left, none);
        assert!(!captured(cx));

        // A release of a button that was never pressed stands for the held one.
        cx.simulate_mouse_down(inside, MouseButton::Left, none);
        cx.simulate_mouse_up(outside, MouseButton::Right, none);
        assert!(!captured(cx));
    }

    #[gpui::test]
    fn pointer_capture_keeps_its_button_when_a_listener_dispatches_a_mouse_move(
        cx: &mut TestAppContext,
    ) {
        struct Slider;

        impl Render for Slider {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                canvas(
                    |bounds, window, _| window.insert_hitbox(bounds, crate::HitboxBehavior::Normal),
                    |_, hitbox, window, _| {
                        window.on_mouse_event(move |event: &MouseDownEvent, phase, window, cx| {
                            if phase.bubble()
                                && event.button == MouseButton::Left
                                && hitbox.is_hovered(window)
                            {
                                window.dispatch_event(
                                    MouseMoveEvent {
                                        position: event.position,
                                        pressed_button: Some(MouseButton::Left),
                                        modifiers: event.modifiers,
                                    }
                                    .to_platform_input(),
                                    cx,
                                );
                                window.capture_pointer(hitbox.id);
                            }
                        });
                    },
                )
                .size(px(50.))
            }
        }

        let (_, mut cx) = cx.add_window_view(|_, _| Slider);
        let cx = &mut cx;
        let inside = point(px(10.), px(10.));
        let outside = point(px(200.), px(10.));
        let captured = |cx: &mut crate::VisualTestContext| {
            cx.update(|window, _| window.captured_hitbox().is_some())
        };
        let none = crate::Modifiers::none();

        cx.simulate_mouse_down(inside, MouseButton::Left, none);
        assert!(captured(cx));
        cx.simulate_mouse_down(outside, MouseButton::Right, none);
        cx.simulate_mouse_up(outside, MouseButton::Right, none);
        assert!(captured(cx), "released by a click of another button");
        cx.simulate_mouse_up(outside, MouseButton::Left, none);
        assert!(!captured(cx));
    }

    #[gpui::test]
    fn pointer_capture_from_a_move_ends_with_its_button(cx: &mut TestAppContext) {
        struct Dragged;

        impl Render for Dragged {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                canvas(
                    |bounds, window, _| window.insert_hitbox(bounds, crate::HitboxBehavior::Normal),
                    |_, hitbox, window, _| {
                        window.on_mouse_event(
                            move |event: &crate::MouseMoveEvent, phase, window, _| {
                                if phase.bubble() && event.pressed_button == Some(MouseButton::Left)
                                {
                                    window.capture_pointer(hitbox.id);
                                }
                            },
                        );
                    },
                )
                .size(px(50.))
            }
        }

        let (_, mut cx) = cx.add_window_view(|_, _| Dragged);
        let cx = &mut cx;
        let inside = point(px(10.), px(10.));
        let none = crate::Modifiers::none();
        cx.simulate_mouse_down(inside, MouseButton::Left, none);
        cx.simulate_mouse_move(point(px(20.), px(10.)), Some(MouseButton::Left), none);
        assert!(cx.update(|window, _| window.captured_hitbox().is_some()));
        cx.simulate_mouse_down(inside, MouseButton::Right, none);
        cx.simulate_mouse_up(inside, MouseButton::Left, none);
        assert!(cx.update(|window, _| window.captured_hitbox().is_none()));
    }

    #[gpui::test]
    fn release_reported_as_an_unpressed_button_completes_the_drag(cx: &mut TestAppContext) {
        let path = std::env::temp_dir().join("drag-with-renamed-release");
        let drag = start_drag(cx, path.clone(), false);

        cx.update_window(drag.window, |_, window, cx| {
            window.dispatch_event(
                MouseUpEvent {
                    position: point(px(20.), px(20.)),
                    button: MouseButton::Right,
                    modifiers: Default::default(),
                    click_count: 1,
                }
                .to_platform_input(),
                cx,
            );
            assert!(!cx.has_active_drag());
        })
        .unwrap();
        assert_eq!(*drag.observed_drops.borrow(), [path]);
    }

    #[gpui::test]
    fn pointer_capture_ends_when_the_window_missed_the_release(cx: &mut TestAppContext) {
        struct Slider;

        impl Render for Slider {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                canvas(
                    |bounds, window, _| window.insert_hitbox(bounds, crate::HitboxBehavior::Normal),
                    |_, hitbox, window, _| {
                        window.on_mouse_event(move |_: &MouseDownEvent, phase, window, _| {
                            if phase.bubble() {
                                window.capture_pointer(hitbox.id);
                            }
                        });
                    },
                )
                .size(px(50.))
            }
        }

        let (_, mut cx) = cx.add_window_view(|_, _| Slider);
        let cx = &mut cx;
        let inside = point(px(10.), px(10.));
        let outside = point(px(200.), px(10.));
        let captured = |cx: &mut crate::VisualTestContext| {
            cx.update(|window, _| window.captured_hitbox().is_some())
        };
        let none = crate::Modifiers::none();

        cx.simulate_mouse_down(inside, MouseButton::Left, none);
        cx.simulate_mouse_move(outside, Some(MouseButton::Left), none);
        assert!(captured(cx));
        cx.simulate_mouse_move(outside, None, none);
        assert!(!captured(cx));
    }

    #[gpui::test]
    fn left_release_with_control_completes_drag_while_right_is_held(cx: &mut TestAppContext) {
        let path = std::env::temp_dir().join("drag-with-control-and-held-right-button");
        let drag = start_drag_with_preheld_buttons(cx, path.clone(), false, &[MouseButton::Right]);

        cx.update_window(drag.window, |_, window, cx| {
            window.dispatch_event(
                PlatformInput::ModifiersChanged(crate::ModifiersChangedEvent {
                    modifiers: crate::Modifiers {
                        control: true,
                        ..Default::default()
                    },
                    capslock: Default::default(),
                }),
                cx,
            );
            window.dispatch_event(
                MouseUpEvent {
                    position: point(px(20.), px(20.)),
                    button: MouseButton::Left,
                    modifiers: crate::Modifiers {
                        control: true,
                        ..Default::default()
                    },
                    click_count: 1,
                }
                .to_platform_input(),
                cx,
            );
            assert_eq!(drag.observed_drops.borrow().as_slice(), [path]);
            assert!(!cx.has_active_drag());
        })
        .unwrap();
    }

    #[gpui::test]
    fn test_external_file_drop_after_key_down(cx: &mut TestAppContext) {
        struct FileDropView(Rc<RefCell<Vec<PathBuf>>>);

        impl Render for FileDropView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div().size_full().on_drop({
                    let observed_drops = self.0.clone();
                    move |paths: &ExternalPaths, _, _| {
                        observed_drops
                            .borrow_mut()
                            .extend(paths.paths().iter().cloned())
                    }
                })
            }
        }

        let observed_drops = Rc::new(RefCell::new(Vec::new()));
        let window: AnyWindowHandle = cx
            .add_window({
                let observed_drops = observed_drops.clone();
                move |_, _| FileDropView(observed_drops)
            })
            .into();
        let dropped_path = PathBuf::from("/tmp/dropped-after-key-down");
        let position = point(px(30.), px(30.));

        let update_result = cx.update_window(window, |_, window, cx| {
            window.draw(cx).clear(cx);
            window.dispatch_event(
                PlatformInput::KeyDown(KeyDownEvent {
                    keystroke: Keystroke::parse("down").expect("valid keystroke"),
                    is_held: false,
                    prefer_character_input: false,
                }),
                cx,
            );
            assert!(window.last_input_was_keyboard());

            window.dispatch_event(
                FileDropEvent::Entered {
                    position,
                    paths: ExternalPaths([dropped_path.clone()].into_iter().collect()),
                }
                .to_platform_input(),
                cx,
            );
            window.dispatch_event(FileDropEvent::Pending { position }.to_platform_input(), cx);
            window.dispatch_event(FileDropEvent::Submit { position }.to_platform_input(), cx);
        });
        assert!(
            update_result.is_ok(),
            "failed to drop files: {update_result:?}"
        );
        assert_eq!(observed_drops.borrow().as_slice(), [dropped_path]);
    }

    struct FocusForwarder {
        a: FocusHandle,
        b: FocusHandle,
    }

    impl Render for FocusForwarder {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div()
                .size_full()
                .child(
                    div()
                        .size(px(50.))
                        .track_focus(&self.a)
                        .on_key_down(|_, window, cx| window.blur(cx)),
                )
                .child(
                    div()
                        .size(px(50.))
                        .track_focus(&self.b)
                        .focus(|style| style.bg(crate::red())),
                )
        }
    }

    /// When a focus listener moves focus again (e.g. a dock forwarding focus to its
    /// active panel), the resulting focus events must be dispatched without waiting
    /// for an unrelated redraw of the window.
    #[gpui::test]
    fn test_focus_moved_by_focus_listener_is_dispatched(cx: &mut TestAppContext) {
        let b_focus_count = Rc::new(Cell::new(0));
        let window = cx.add_window({
            let b_focus_count = b_focus_count.clone();
            move |window, cx| {
                let a = cx.focus_handle();
                let b = cx.focus_handle();
                cx.on_focus(&a, window, |this: &mut FocusForwarder, window, cx| {
                    let b = this.b.clone();
                    window.focus(&b, cx);
                })
                .detach();
                cx.on_focus(&b, window, move |_, _, _| {
                    b_focus_count.set(b_focus_count.get() + 1);
                })
                .detach();
                FocusForwarder { a, b }
            }
        });

        window
            .update(cx, |_, window, _| window.activate_window())
            .unwrap();
        cx.run_until_parked();

        window
            .update(cx, |this, window, cx| {
                let a = this.a.clone();
                window.focus(&a, cx);
            })
            .unwrap();
        cx.run_frame();

        window
            .update(cx, |this, window, _| {
                assert!(this.b.is_focused(window));
            })
            .unwrap();
        cx.run_frame();
        assert_eq!(b_focus_count.get(), 1);
    }

    #[gpui::test]
    fn focus_restored_after_explicit_blur_is_rendered(cx: &mut TestAppContext) {
        for forward_back in [false, true] {
            let count = Rc::new(Cell::new(0));
            let (view, mut cx) = cx.add_window_view({
                let count = count.clone();
                move |window, cx| {
                    let a = cx.focus_handle();
                    let b = cx.focus_handle();
                    window.focus(&a, cx);
                    cx.on_focus_lost(window, |this: &mut FocusForwarder, window, cx| {
                        window.focus(&this.b, cx);
                    })
                    .detach();
                    cx.on_focus(&b, window, move |this, window, cx| {
                        count.set(count.get() + 1);
                        if forward_back {
                            window.focus(&this.a, cx);
                        }
                    })
                    .detach();
                    FocusForwarder { a, b }
                }
            });
            let cx = &mut cx;
            cx.update(|window, _| window.activate_window());
            cx.run_until_parked();
            cx.simulate_keystrokes("escape");
            let platform = cx.platform_window();
            for _ in 0..20 {
                platform.simulate_scheduled_frame();
            }
            assert!(!platform.frame_scheduled(), "the window keeps redrawing");
            cx.update(|window, cx| {
                let view = view.read(cx);
                let target = if forward_back { &view.a } else { &view.b };
                assert!(target.is_focused(window));
                assert_eq!(count.get(), 1);
                let focus_style = crate::red().into();
                let quads = &window.rendered_frame.scene.quads;
                assert_eq!(
                    quads.iter().any(|quad| quad.background == focus_style),
                    !forward_back
                );
            });
        }
    }

    #[gpui::test]
    fn restoring_focus_to_a_missing_element_after_blur_does_not_request_a_frame(
        cx: &mut TestAppContext,
    ) {
        let (_, mut cx) = cx.add_window_view(|window, cx| {
            let a = cx.focus_handle();
            let missing = cx.focus_handle();
            window.focus(&a, cx);
            cx.on_focus_lost(window, move |_, window, cx| window.focus(&missing, cx))
                .detach();
            FocusForwarder {
                a,
                b: cx.focus_handle(),
            }
        });
        let cx = &mut cx;
        cx.update(|window, _| window.activate_window());
        cx.run_until_parked();
        cx.update(|window, cx| {
            window.blur(cx);
            window.draw(cx).clear(cx);
            assert!(window.focused(cx).is_some());
            assert!(!window.invalidator.is_dirty());
        });
    }

    /// Whether an element is drawn with the focus style of `FocusForwarder` or `Menus`.
    fn draws_focus(window: &Window) -> bool {
        let focus_style = crate::red().into();
        let quads = &window.rendered_frame.scene.quads;
        quads.iter().any(|quad| quad.background == focus_style)
    }

    #[gpui::test]
    fn focus_restored_while_the_old_element_is_shown_is_rendered(cx: &mut TestAppContext) {
        let (view, mut cx) = cx.add_window_view(|window, cx| {
            let a = cx.focus_handle();
            let b = cx.focus_handle();
            window.focus(&b, cx);
            cx.on_focus_lost(window, |this: &mut FocusForwarder, window, cx| {
                window.focus(&this.b, cx);
            })
            .detach();
            FocusForwarder { a, b }
        });
        let cx = &mut cx;
        cx.run_frame();
        let missing = cx.update(|_, cx| cx.focus_handle());

        // Input in between lets this go on forever.
        for round in 0..2 {
            // A blur that ends with another element isn't a possible loop and doesn't count.
            for (from_a, is_blurred) in [
                (true, true),
                (true, true),
                (true, true),
                (true, false),
                (false, true),
                (false, false),
            ] {
                view.update_in(cx, |view, window, cx| {
                    if from_a {
                        window.focus(&view.a, cx);
                    }
                });
                cx.run_frame();
                cx.update(|window, cx| {
                    if is_blurred {
                        window.blur(cx);
                    } else {
                        window.focus(&missing, cx);
                    }
                });
                cx.run_frame();
                cx.run_frame();
                cx.update(|window, cx| {
                    assert!(view.read(cx).b.is_focused(window));
                    assert!(
                        draws_focus(window),
                        "round {round}, from a: {from_a}, blurred: {is_blurred}"
                    );
                });
            }
            cx.simulate_mouse_move(point(px(1.), px(1.)), None, crate::Modifiers::none());
        }
    }

    /// Elements that hand the focus on from the last one to the first one.
    struct Menus {
        handles: Vec<FocusHandle>,
        open: usize,
    }

    impl Render for Menus {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div().children(self.handles.iter().take(self.open).map(|handle| {
                div()
                    .size(px(10.))
                    .track_focus(handle)
                    .focus(|style| style.bg(crate::red()))
            }))
        }
    }

    #[gpui::test]
    fn focus_restored_from_menu_to_menu_is_rendered(cx: &mut TestAppContext) {
        #[derive(Clone, Copy, Debug)]
        enum PassOn {
            Blur,
            Close,
            FocusMissing,
        }

        // Only the last way counts as a possible loop.
        for (pass_on, menus) in [
            (PassOn::Blur, 9),
            (PassOn::Close, 9),
            (PassOn::FocusMissing, 3),
        ] {
            let (view, mut cx) = cx.add_window_view(|window, cx| {
                let missing = cx.focus_handle();
                let handles: Vec<_> = (0..menus).map(|_| cx.focus_handle()).collect();
                window.focus(&handles[menus - 1], cx);
                let next = Cell::new(menus - 1);
                cx.on_focus_lost(window, move |this: &mut Menus, window, cx| {
                    next.set(next.get() - 1);
                    window.focus(&this.handles[next.get()], cx);
                })
                .detach();
                for handle in &handles[1..] {
                    let missing = missing.clone();
                    cx.on_focus(handle, window, move |this, window, cx| match pass_on {
                        PassOn::Blur => window.blur(cx),
                        PassOn::Close => {
                            this.open -= 1;
                            cx.notify();
                        }
                        PassOn::FocusMissing => window.focus(&missing, cx),
                    })
                    .detach();
                }
                Menus {
                    handles,
                    open: menus,
                }
            });
            let cx = &mut cx;
            cx.update(|window, _| window.activate_window());
            for _ in 0..2 * menus {
                cx.run_until_parked_with_frame();
            }

            cx.update(|window, cx| {
                assert!(view.read(cx).handles[0].is_focused(window));
                assert!(draws_focus(window), "menus pass the focus on: {pass_on:?}");
            });
        }
    }

    #[gpui::test]
    fn focus_that_is_passed_on_and_lost_does_not_redraw_forever(cx: &mut TestAppContext) {
        type PassOn = fn(FocusHandle, &mut Window, &mut Context<FocusForwarder>);
        let at_once: PassOn = |target, window, cx| window.focus(&target, cx);
        let deferred: PassOn = |target, window, cx| {
            window.defer(cx, move |window, cx| window.focus(&target, cx));
        };
        let after_two_frames: PassOn = |target, window, cx| {
            cx.notify();
            window.on_next_frame(move |window, _| {
                window.on_next_frame(move |window, cx| window.focus(&target, cx));
            });
        };
        // The key handler of the element blurs.
        let with_a_key: PassOn = |_, window, cx| {
            window.dispatch_keystroke(crate::Keystroke::parse("escape").unwrap(), cx);
        };

        for (name, pass_on) in [
            ("at once", at_once),
            ("deferred", deferred),
            ("after two frames", after_two_frames),
            ("with a key", with_a_key),
        ] {
            let (view, mut cx) = cx.add_window_view(|window, cx| {
                let a = cx.focus_handle();
                let b = cx.focus_handle();
                let missing = cx.focus_handle();
                window.focus(&a, cx);
                cx.on_focus_lost(window, |this: &mut FocusForwarder, window, cx| {
                    window.focus(&this.a, cx);
                })
                .detach();
                for (from, to) in [(&a, b.clone()), (&b, missing)] {
                    cx.on_focus(from, window, move |_, window, cx| {
                        pass_on(to.clone(), window, cx);
                    })
                    .detach();
                }
                FocusForwarder { a, b }
            });
            let cx = &mut cx;
            cx.update(|window, _| window.activate_window());
            cx.run_until_parked();

            let platform = cx.platform_window();
            for _ in 0..40 {
                platform.simulate_scheduled_frame();
            }
            assert!(
                !platform.frame_scheduled(),
                "the window keeps redrawing, focus moves {name}"
            );
            cx.update(|window, cx| assert!(view.read(cx).a.is_focused(window)));
        }
    }

    struct InlineEditor {
        row: FocusHandle,
        editor: FocusHandle,
        editing: bool,
    }

    impl Render for InlineEditor {
        fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
            div()
                .size_full()
                .track_focus(&self.row)
                .focus(|style| style.bg(crate::red()))
                .when(self.editing, |row| {
                    row.child(div().track_focus(&self.editor).on_key_down(cx.listener(
                        |this, _: &KeyDownEvent, _, cx| {
                            this.editing = false;
                            cx.notify();
                        },
                    )))
                })
        }
    }

    /// Closes a focused inline editor with a key press, so that the focus-lost listener
    /// focuses its row, then delivers the frames that the window asks for.
    fn close_inline_editor(
        cx: &mut TestAppContext,
        on_row_focus: impl FnMut(&mut InlineEditor, &mut Window, &mut Context<InlineEditor>) + 'static,
    ) -> crate::VisualTestContext {
        let (view, mut cx) = cx.add_window_view(|window, cx| {
            let row = cx.focus_handle();
            let editor = cx.focus_handle();
            window.focus(&editor, cx);
            cx.on_focus(&row, window, on_row_focus).detach();
            cx.on_focus_lost(window, |this: &mut InlineEditor, window, cx| {
                window.focus(&this.row, cx);
            })
            .detach();
            InlineEditor {
                row,
                editor,
                editing: true,
            }
        });
        cx.update(|window, _| window.activate_window());
        cx.run_until_parked();
        cx.simulate_keystrokes("escape");

        let platform_window = cx.platform_window();
        for _ in 0..20 {
            platform_window.simulate_scheduled_frame();
        }
        assert!(
            !platform_window.frame_scheduled(),
            "the window keeps redrawing"
        );
        cx.update(|window, cx| assert!(view.read(cx).row.is_focused(window)));
        cx
    }

    #[gpui::test]
    fn test_focus_restored_from_a_removed_element_is_rendered(cx: &mut TestAppContext) {
        let row_focus_count = Rc::new(Cell::new(0));
        let mut cx = close_inline_editor(cx, {
            let row_focus_count = row_focus_count.clone();
            move |_, _, _| row_focus_count.set(row_focus_count.get() + 1)
        });
        let cx = &mut cx;

        assert_eq!(row_focus_count.get(), 1);
        cx.update(|window, _| {
            let quads = &window.rendered_frame.scene.quads;
            let focus_style = crate::red().into();
            assert!(quads.iter().any(|quad| quad.background == focus_style));
        });
    }

    #[gpui::test]
    fn test_restored_focus_that_is_lost_again_does_not_redraw_forever(cx: &mut TestAppContext) {
        close_inline_editor(cx, |_, window, cx| window.blur(cx));
        close_inline_editor(cx, |this, window, cx| window.focus(&this.editor, cx));
        close_inline_editor(cx, |_, window, cx| {
            cx.defer_in(window, |this, window, cx| window.focus(&this.editor, cx));
        });
    }

    #[gpui::test]
    fn claimed_touch_drag_receives_movement_and_release(cx: &mut TestAppContext) {
        let events = Rc::new(RefCell::new(Vec::new()));
        let window = cx.add_window({
            let events = events.clone();
            move |_, _| TouchDragListener { events }
        });
        let touch = TouchId(1);

        dispatch_touch(window, cx, touch, TouchPhase::Started, 10.);
        dispatch_touch(window, cx, touch, TouchPhase::Moved, 30.);
        dispatch_touch(window, cx, touch, TouchPhase::Ended, 40.);

        assert_eq!(
            events.borrow().as_slice(),
            [
                (TouchPhase::Started, px(10.)),
                (TouchPhase::Moved, px(30.)),
                (TouchPhase::Ended, px(40.)),
            ]
        );
    }

    #[gpui::test]
    fn two_fingers_zoom_the_element_that_they_land_on(cx: &mut TestAppContext) {
        use crate::Modifiers;

        type Heard = Rc<RefCell<Vec<(&'static str, TouchPhase)>>>;

        struct Photos(Heard);

        impl Render for Photos {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let photo = |name: &'static str| {
                    let (pinches, scrolls, clicks) =
                        (self.0.clone(), self.0.clone(), self.0.clone());
                    div()
                        .id(name)
                        .size(px(100.))
                        .on_pinch(move |event, _, _| {
                            assert!(event.modifiers.control);
                            pinches.borrow_mut().push((name, event.phase))
                        })
                        .on_scroll(move |event, _, _| {
                            scrolls.borrow_mut().push(("scroll", event.touch_phase))
                        })
                        .on_click(move |_, _, _| {
                            clicks.borrow_mut().push(("click", TouchPhase::Ended))
                        })
                };
                div().flex().child(photo("left")).child(photo("right"))
            }
        }

        let heard = Heard::default();
        let (_, mut cx) = cx.add_window_view(|_, _| Photos(heard.clone()));
        let cx = &mut cx;
        cx.update(|window, _| window.activate_window());
        cx.run_until_parked();
        cx.simulate_modifiers_change(Modifiers::control());
        for (id, phase, x, expected) in [
            (1, TouchPhase::Started, 10., &[][..]),
            (
                1,
                TouchPhase::Moved,
                30.,
                &[("scroll", TouchPhase::Started)],
            ),
            (
                2,
                TouchPhase::Started,
                70.,
                &[
                    ("scroll", TouchPhase::Cancelled),
                    ("left", TouchPhase::Started),
                ],
            ),
            (2, TouchPhase::Moved, 190., &[("left", TouchPhase::Moved)]),
            (2, TouchPhase::Ended, 190., &[("left", TouchPhase::Ended)]),
            (1, TouchPhase::Moved, 90., &[]),
            (1, TouchPhase::Ended, 90., &[]),
        ] {
            cx.simulate_event(TouchEvent {
                id: TouchId(id),
                phase,
                position: point(px(x), px(50.)),
                ..Default::default()
            });
            assert_eq!(heard.take(), expected, "touch {id} {phase:?}");
        }
        for (id, phase, x) in [
            (3, TouchPhase::Started, 80.),
            (4, TouchPhase::Started, 180.),
            (3, TouchPhase::Moved, 10.),
        ] {
            cx.simulate_event(TouchEvent {
                id: TouchId(id),
                phase,
                position: point(px(x), px(50.)),
                ..Default::default()
            });
        }
        cx.deactivate_window();
        assert_eq!(
            heard.take(),
            [
                ("right", TouchPhase::Started),
                ("right", TouchPhase::Moved),
                ("right", TouchPhase::Cancelled),
            ]
        );
        cx.advance_clock(Duration::from_secs(1));
        assert!(heard.take().is_empty());
    }

    #[gpui::test]
    fn a_resting_finger_does_not_multiply_momentum_ticks(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| crate::Empty);
        let start = cx.executor().now() - Duration::from_millis(100);
        let events = [
            (1, TouchPhase::Started, 100.),
            (2, TouchPhase::Started, 200.),
            (3, TouchPhase::Started, 300.),
            (1, TouchPhase::Ended, 100.),
            (2, TouchPhase::Ended, 200.),
            (4, TouchPhase::Started, 100.),
            (4, TouchPhase::Moved, 70.),
            (4, TouchPhase::Moved, 40.),
            (4, TouchPhase::Ended, 40.),
            (3, TouchPhase::Moved, 301.),
            (3, TouchPhase::Moved, 302.),
            (3, TouchPhase::Ended, 302.),
        ];

        window
            .update(cx, |_, window, cx| {
                for (step, (id, phase, y)) in events.into_iter().enumerate() {
                    let event = TouchEvent {
                        id: TouchId(id),
                        phase,
                        position: point(px(0.), px(y)),
                        predicted_position: None,
                        force: None,
                        timestamp: Some(start + Duration::from_millis(step as u64 * 10)),
                    };
                    window.dispatch_event(event.to_platform_input(), cx);
                }

                assert_eq!(window.run_next_frame_callbacks(cx), 1);
            })
            .unwrap();
    }

    #[gpui::test]
    fn tap_after_a_fling_reached_the_end_is_a_click(cx: &mut TestAppContext) {
        use crate::{ListAlignment, ListState, VisualTestContext, list};

        struct Scroller {
            list: Option<ListState>,
            content_height: Pixels,
            clicks: Rc<Cell<usize>>,
        }

        impl Render for Scroller {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let height = self.content_height;
                let clicks = self.clicks.clone();
                let content = match &self.list {
                    Some(state) => list(state.clone(), move |_, _, _| {
                        div().h(height).into_any_element()
                    })
                    .size_full()
                    .into_any_element(),
                    None => div().h(height).into_any_element(),
                };
                div()
                    .id("scroller")
                    .size(px(100.))
                    .overflow_y_scroll()
                    .on_click(move |_, _, _| clicks.set(clicks.get() + 1))
                    .child(content)
            }
        }

        for (is_list, content_height, expected_clicks) in [
            (false, px(120.), 1),
            (false, px(9000.), 0),
            (true, px(120.), 1),
            (true, px(9000.), 0),
        ] {
            let clicks = Rc::new(Cell::new(0));
            let (_, mut cx) = cx.add_window_view(|_, _| Scroller {
                list: is_list.then(|| ListState::new(1, ListAlignment::Top, px(0.))),
                content_height,
                clicks: clicks.clone(),
            });
            let cx = &mut cx;
            let start = cx.executor().now() - Duration::from_millis(40);
            let touch = |cx: &mut VisualTestContext, id, phase, y, millis| {
                cx.simulate_event(TouchEvent {
                    id: TouchId(id),
                    phase,
                    position: point(px(50.), px(y)),
                    predicted_position: None,
                    force: None,
                    timestamp: Some(start + Duration::from_millis(millis)),
                });
            };
            touch(cx, 1, TouchPhase::Started, 90., 0);
            touch(cx, 1, TouchPhase::Moved, 60., 10);
            touch(cx, 1, TouchPhase::Moved, 30., 20);
            touch(cx, 1, TouchPhase::Ended, 30., 30);
            cx.advance_clock(Duration::from_millis(16));
            cx.update(|window, cx| {
                window.run_next_frame_callbacks(cx);
                assert!(window.touch_gestures.has_momentum());
            });
            touch(cx, 2, TouchPhase::Started, 50., 40);
            touch(cx, 2, TouchPhase::Ended, 50., 40);
            assert_eq!(
                clicks.get(),
                expected_clicks,
                "list: {is_list}, content height: {content_height:?}"
            );
        }
    }

    #[gpui::test]
    fn a_wheel_or_mouse_press_stops_a_touch_fling(cx: &mut TestAppContext) {
        use crate::{MouseButton, ScrollDelta, ScrollEvent, ScrollSource};

        struct Scroller {
            scrolls: Rc<RefCell<Vec<(ScrollSource, TouchPhase)>>>,
            presses: Rc<Cell<usize>>,
        }

        impl Render for Scroller {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let scrolls = self.scrolls.clone();
                let presses = self.presses.clone();
                div()
                    .id("scroller")
                    .size(px(100.))
                    .overflow_y_scroll()
                    .on_scroll(move |event, _, _| {
                        scrolls.borrow_mut().push((event.source, event.touch_phase))
                    })
                    .on_mouse_down(MouseButton::Left, move |_, _, _| {
                        presses.set(presses.get() + 1)
                    })
                    .child(div().h(px(9000.)))
            }
        }

        let position = point(px(50.), px(50.));
        for press in [false, true] {
            let scrolls = Rc::new(RefCell::new(Vec::new()));
            let presses = Rc::new(Cell::new(0));
            let (_, mut cx) = cx.add_window_view(|_, _| Scroller {
                scrolls: scrolls.clone(),
                presses: presses.clone(),
            });
            let cx = &mut cx;
            let start = cx.executor().now() - Duration::from_millis(40);
            for (phase, y, millis) in [
                (TouchPhase::Started, 90., 0),
                (TouchPhase::Moved, 60., 10),
                (TouchPhase::Moved, 30., 20),
                (TouchPhase::Ended, 30., 30),
            ] {
                cx.simulate_event(TouchEvent {
                    id: TouchId(1),
                    phase,
                    position: point(px(50.), px(y)),
                    predicted_position: None,
                    force: None,
                    timestamp: Some(start + Duration::from_millis(millis)),
                });
            }
            cx.update(|window, cx| window.run_next_frame_callbacks(cx));
            scrolls.borrow_mut().clear();

            let event = if press {
                crate::MouseDownEvent {
                    position,
                    button: MouseButton::Left,
                    ..Default::default()
                }
                .to_platform_input()
            } else {
                ScrollEvent {
                    position,
                    delta: ScrollDelta::Pixels(point(px(0.), px(10.))),
                    ..Default::default()
                }
                .to_platform_input()
            };
            // Simulated input would deliver the fling's next frame first.
            cx.update(|window, cx| window.dispatch_event(event, cx));
            cx.update(|window, cx| window.run_next_frame_callbacks(cx));

            let mut expected = vec![(ScrollSource::Touch, TouchPhase::Ended)];
            if !press {
                expected.push((ScrollSource::Pointer, TouchPhase::Moved));
            }
            assert_eq!(*scrolls.borrow(), expected, "press: {press}");
            assert_eq!(presses.get(), usize::from(press));
        }
    }

    #[gpui::test]
    fn emitting_on_scroll_keeps_touch_fling_momentum_active(cx: &mut TestAppContext) {
        use crate::{Entity, EventEmitter, ScrollEvent, Subscription};

        struct ScrollStep;
        struct ScrollEmitter {
            ended: Rc<Cell<usize>>,
        }
        impl EventEmitter<ScrollStep> for ScrollEmitter {}

        impl Render for ScrollEmitter {
            fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
                div()
                    .id("scroll-emitter")
                    .size(px(100.))
                    .on_scroll(cx.listener(|this, event: &ScrollEvent, _, cx| {
                        match event.touch_phase {
                            TouchPhase::Moved => cx.emit(ScrollStep),
                            TouchPhase::Ended => this.ended.set(this.ended.get() + 1),
                            TouchPhase::Started | TouchPhase::Cancelled => {}
                        }
                    }))
            }
        }

        struct Parent {
            child: Entity<ScrollEmitter>,
            received: Rc<Cell<usize>>,
            _subscription: Subscription,
        }

        impl Render for Parent {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                self.child.clone()
            }
        }

        let ended = Rc::new(Cell::new(0));
        let received = Rc::new(Cell::new(0));
        let (_, mut cx) = cx.add_window_view({
            let ended = ended.clone();
            let received = received.clone();
            move |_, cx| {
                let child = cx.new(|_| ScrollEmitter { ended });
                let subscription =
                    cx.subscribe(&child, |this: &mut Parent, _, _: &ScrollStep, cx| {
                        this.received.set(this.received.get() + 1);
                        cx.notify();
                    });
                Parent {
                    child,
                    received,
                    _subscription: subscription,
                }
            }
        });
        let cx = &mut cx;

        let start = gpui_scheduler::Instant::now() - Duration::from_millis(40);
        for (phase, y, millis) in [
            (TouchPhase::Started, 90., 0),
            (TouchPhase::Moved, 60., 10),
            (TouchPhase::Moved, 30., 20),
            (TouchPhase::Ended, 30., 30),
        ] {
            cx.simulate_event(TouchEvent {
                id: TouchId(1),
                phase,
                position: point(px(50.), px(y)),
                predicted_position: None,
                force: None,
                timestamp: Some(start + Duration::from_millis(millis)),
            });
        }

        let started = cx.update(|window, _| {
            window
                .touch_gestures
                .momentum_curve()
                .expect("flick should start touch momentum")
                .0
        });
        ended.set(0);
        received.set(0);

        for n in 1..=10 {
            cx.update(|window, cx| {
                window.tick_touch_momentum(started + Duration::from_millis(16) * n, cx);
            });
        }

        assert!(
            cx.update(|window, _| window.touch_gestures.has_momentum()),
            "touch fling should remain active when on_scroll emits events"
        );
        assert_eq!(ended.get(), 0);
        assert_eq!(received.get(), 10);
    }

    #[gpui::test]
    fn tap_carries_the_held_modifiers(cx: &mut TestAppContext) {
        use crate::Modifiers;

        struct TapTarget {
            clicks: Rc<RefCell<Vec<Modifiers>>>,
        }

        impl Render for TapTarget {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let clicks = self.clicks.clone();
                div()
                    .id("target")
                    .size_full()
                    .on_click(move |event, _, _| clicks.borrow_mut().push(event.modifiers()))
            }
        }

        let clicks = Rc::new(RefCell::new(Vec::new()));
        let window = cx.add_window({
            let clicks = clicks.clone();
            move |_, _| TapTarget { clicks }
        });
        for modifiers in [Modifiers::shift(), Modifiers::default()] {
            window
                .update(cx, |_, window, cx| {
                    window.dispatch_event(
                        crate::ModifiersChangedEvent {
                            modifiers,
                            capslock: crate::Capslock::default(),
                        }
                        .to_platform_input(),
                        cx,
                    );
                })
                .unwrap();
            dispatch_touch(window, cx, TouchId(1), TouchPhase::Started, 10.);
            dispatch_touch(window, cx, TouchId(1), TouchPhase::Ended, 10.);
        }
        assert_eq!(*clicks.borrow(), [Modifiers::shift(), Modifiers::default()]);
    }

    #[gpui::test]
    fn pan_carries_the_held_modifiers(cx: &mut TestAppContext) {
        use crate::{Modifiers, ScrollEvent};

        struct PanTarget {
            scrolls: Rc<RefCell<Vec<Modifiers>>>,
        }

        impl Render for PanTarget {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let scrolls = self.scrolls.clone();
                canvas(
                    |_, _, _| {},
                    move |_, _, window, _| {
                        window.on_mouse_event(move |event: &ScrollEvent, phase, _, _| {
                            if phase == DispatchPhase::Bubble {
                                scrolls.borrow_mut().push(event.modifiers);
                            }
                        });
                    },
                )
                .size_full()
            }
        }

        let scrolls = Rc::new(RefCell::new(Vec::new()));
        let window = cx.add_window({
            let scrolls = scrolls.clone();
            move |_, _| PanTarget { scrolls }
        });
        window
            .update(cx, |_, window, cx| {
                window.dispatch_event(
                    crate::ModifiersChangedEvent {
                        modifiers: Modifiers::shift(),
                        capslock: crate::Capslock::default(),
                    }
                    .to_platform_input(),
                    cx,
                );
            })
            .unwrap();
        dispatch_touch(window, cx, TouchId(1), TouchPhase::Started, 10.);
        dispatch_touch(window, cx, TouchId(1), TouchPhase::Moved, 40.);
        dispatch_touch(window, cx, TouchId(1), TouchPhase::Ended, 40.);

        assert_eq!(*scrolls.borrow(), [Modifiers::shift(); 2]);
    }

    #[gpui::test]
    fn back_gesture_is_claimed_by_the_innermost_listener(cx: &mut TestAppContext) {
        let claims = Rc::new(RefCell::new(Vec::new()));
        let window = cx.add_window({
            let claims = claims.clone();
            move |_, _| BackListeners { claims }
        });
        let dispatch_back = |cx: &mut TestAppContext, x: f32| {
            window
                .update(cx, |_, window, cx| {
                    window
                        .dispatch_event(
                            BackGestureEvent {
                                phase: BackGesturePhase::Started,
                                start_position: point(px(x), px(10.)),
                                progress: 0.,
                            }
                            .to_platform_input(),
                            cx,
                        )
                        .default_prevented
                })
                .unwrap()
        };
        assert!(dispatch_back(cx, 10.));
        assert!(dispatch_back(cx, 80.));
        assert!(!dispatch_back(cx, 150.));
        assert_eq!(claims.borrow().as_slice(), ["inner", "outer"]);
    }

    struct BackListeners {
        claims: Rc<RefCell<Vec<&'static str>>>,
    }

    impl Render for BackListeners {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            let claim = |name: &'static str| {
                let claims = self.claims.clone();
                move |_: &BackGestureEvent, _: &mut Window, _: &mut crate::App| {
                    claims.borrow_mut().push(name)
                }
            };
            div().size_full().child(
                div()
                    .w(px(100.))
                    .h_full()
                    .on_back_gesture(claim("outer"))
                    .child(div().w(px(50.)).h_full().on_back_gesture(claim("inner"))),
            )
        }
    }

    struct TouchDragListener {
        events: Rc<RefCell<Vec<(TouchPhase, Pixels)>>>,
    }

    impl Render for TouchDragListener {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            let events = self.events.clone();
            canvas(
                |_, _, _| {},
                move |_, _, window, _| {
                    window.on_mouse_event(move |event: &TouchDragEvent, phase, window, _cx| {
                        if phase != DispatchPhase::Bubble {
                            return;
                        }
                        events.borrow_mut().push((event.phase, event.position.x));
                        if event.phase == TouchPhase::Started {
                            window.prevent_default();
                        }
                    });
                },
            )
        }
    }

    #[gpui::test]
    fn long_press_is_claimed_only_when_started_prevents_default(cx: &mut TestAppContext) {
        for response in [
            LongPressResponse::PreventDefault,
            LongPressResponse::StopPropagation,
            LongPressResponse::None,
        ] {
            let phases = Rc::new(RefCell::new(Vec::new()));
            let window = cx.add_window({
                let phases = phases.clone();
                move |_, _| LongPressListener { phases, response }
            });
            dispatch_touch(window, cx, TouchId(1), TouchPhase::Started, 0.);
            cx.advance_clock(Duration::from_millis(501));
            cx.run_until_parked();
            window
                .update(cx, |_, window, _| {
                    assert_eq!(
                        window.long_press_capture.is_some(),
                        response == LongPressResponse::PreventDefault
                    );
                })
                .unwrap();
            dispatch_touch(window, cx, TouchId(1), TouchPhase::Moved, 2.);
            dispatch_touch(window, cx, TouchId(1), TouchPhase::Ended, 2.);
            window
                .update(cx, |_, window, _| {
                    assert!(window.long_press_capture.is_none());
                })
                .unwrap();

            let phases = phases.borrow();
            if response == LongPressResponse::PreventDefault {
                assert_eq!(
                    phases.as_slice(),
                    [TouchPhase::Started, TouchPhase::Moved, TouchPhase::Ended]
                );
            } else {
                assert_eq!(phases.as_slice(), [TouchPhase::Started]);
            }
        }
    }

    #[gpui::test]
    fn tap_release_is_not_prevented_by_its_press(cx: &mut TestAppContext) {
        struct TapTarget {
            focus_handle: FocusHandle,
            releases: Rc<RefCell<Vec<bool>>>,
        }

        impl Render for TapTarget {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let releases = self.releases.clone();
                div()
                    .size_full()
                    .track_focus(&self.focus_handle)
                    .on_mouse_up(MouseButton::Left, move |_, window, _| {
                        releases.borrow_mut().push(window.default_prevented())
                    })
            }
        }

        let releases = Rc::new(RefCell::new(Vec::new()));
        let (_, mut cx) = cx.add_window_view(|_, cx| TapTarget {
            focus_handle: cx.focus_handle(),
            releases: releases.clone(),
        });

        let position = point(px(10.), px(10.));
        cx.simulate_click(position, Default::default());
        for phase in [TouchPhase::Started, TouchPhase::Ended] {
            cx.simulate_event(TouchEvent {
                id: TouchId(1),
                phase,
                position,
                ..Default::default()
            });
        }
        assert_eq!(*releases.borrow(), [false, false]);
    }

    #[gpui::test]
    fn a_fling_step_is_not_prevented_before_it_is_dispatched(cx: &mut TestAppContext) {
        struct Page(Rc<RefCell<Vec<bool>>>);

        impl Render for Page {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let scrolls = self.0.clone();
                div().size_full().on_scroll(move |_, window, _| {
                    scrolls.borrow_mut().push(window.default_prevented());
                    window.prevent_default();
                    window.refresh();
                })
            }
        }

        let scrolls = Rc::new(RefCell::new(Vec::new()));
        let (_, mut cx) = cx.add_window_view(|_, _| Page(scrolls.clone()));
        let started = cx.executor().now() - Duration::from_millis(80);
        for (step, y) in [300., 267., 234., 201., 200.].into_iter().enumerate() {
            cx.simulate_event(TouchEvent {
                id: TouchId(1),
                phase: match step {
                    0 => TouchPhase::Started,
                    4 => TouchPhase::Ended,
                    _ => TouchPhase::Moved,
                },
                position: point(px(100.), px(y)),
                timestamp: Some(started + Duration::from_millis(20) * step as u32),
                ..Default::default()
            });
        }
        let dragged = scrolls.take();
        assert!(!dragged.is_empty() && !dragged.contains(&true));

        cx.advance_clock(Duration::from_millis(16));
        cx.update(|window, cx| {
            for callback in window.next_frame_callbacks.take() {
                callback(window, cx);
            }
        });
        assert_eq!(scrolls.take(), [false]);
    }

    #[gpui::test]
    fn stale_default_prevention_does_not_claim_long_press(cx: &mut TestAppContext) {
        let phases = Rc::new(RefCell::new(Vec::new()));
        let window = cx.add_window({
            let phases = phases.clone();
            move |_, _| LongPressListener {
                phases,
                response: LongPressResponse::None,
            }
        });
        window
            .update(cx, |_, window, _| {
                window.prevent_default();
            })
            .unwrap();

        dispatch_touch(window, cx, TouchId(1), TouchPhase::Started, 0.);
        cx.advance_clock(Duration::from_millis(501));
        cx.run_until_parked();
        dispatch_touch(window, cx, TouchId(1), TouchPhase::Moved, 2.);

        assert_eq!(phases.borrow().as_slice(), [TouchPhase::Started]);
    }

    #[gpui::test]
    fn releasing_a_captured_pointer_updates_hover(cx: &mut TestAppContext) {
        struct Thumb {
            painted_hovered: Rc<Cell<bool>>,
        }

        impl Render for Thumb {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let painted_hovered = self.painted_hovered.clone();
                canvas(
                    |bounds, window, _| window.insert_hitbox(bounds, crate::HitboxBehavior::Normal),
                    move |_, hitbox, window, _| {
                        // Every frame has a new hitbox.
                        if window.captured_hitbox().is_some() {
                            window.capture_pointer(hitbox.id);
                        }
                        painted_hovered.set(hitbox.is_hovered(window));
                        window.on_mouse_event(move |_: &MouseDownEvent, phase, window, _| {
                            if phase.bubble() && hitbox.is_hovered(window) {
                                window.capture_pointer(hitbox.id);
                            }
                        });
                    },
                )
                .size(px(50.))
            }
        }

        let painted_hovered = Rc::new(Cell::new(false));
        let (view, mut cx) = cx.add_window_view(|_, _| Thumb {
            painted_hovered: painted_hovered.clone(),
        });
        let inside = point(px(10.), px(10.));
        let outside = point(px(200.), px(10.));
        let none = crate::Modifiers::none();

        for release_early in [false, true] {
            cx.simulate_mouse_move(inside, None, none);
            cx.simulate_mouse_down(inside, MouseButton::Left, none);
            cx.simulate_mouse_move(outside, Some(MouseButton::Left), none);
            view.update(&mut cx, |_, cx| cx.notify());
            cx.run_until_parked_with_frame();
            assert!(painted_hovered.get());

            if release_early {
                cx.update(|window, _| window.release_pointer());
            } else {
                cx.simulate_mouse_up(outside, MouseButton::Left, none);
            }
            cx.run_until_parked_with_frame();
            assert!(!painted_hovered.get(), "release_early: {release_early}");
            cx.simulate_mouse_up(outside, MouseButton::Left, none);
        }
    }

    #[gpui::test]
    fn resolved_touch_cancels_scheduled_long_press(cx: &mut TestAppContext) {
        for (id, phase, position) in [
            (1, TouchPhase::Ended, 0.),
            (1, TouchPhase::Cancelled, 0.),
            (1, TouchPhase::Moved, 20.),
            (2, TouchPhase::Started, 20.),
        ] {
            let phases = Rc::new(RefCell::new(Vec::new()));
            let window = cx.add_window({
                let phases = phases.clone();
                move |_, _| LongPressListener {
                    phases,
                    response: LongPressResponse::PreventDefault,
                }
            });
            dispatch_touch(window, cx, TouchId(1), TouchPhase::Started, 0.);
            dispatch_touch(window, cx, TouchId(id), phase, position);
            cx.advance_clock(Duration::from_millis(501));
            cx.run_until_parked();

            assert!(phases.borrow().is_empty(), "{phase:?} allowed long press");
        }
    }

    #[gpui::test]
    fn long_press_deadline_does_not_wait_for_the_first_task_poll(cx: &mut TestAppContext) {
        let phases = Rc::new(RefCell::new(Vec::new()));
        let window = cx.add_window({
            let phases = phases.clone();
            move |_, _| LongPressListener {
                phases,
                response: LongPressResponse::PreventDefault,
            }
        });
        cx.run_until_parked();
        dispatch_touch(window, cx, TouchId(1), TouchPhase::Started, 0.0);

        let clock = cx
            .executor()
            .as_ref()
            .scheduler()
            .as_test()
            .expect("test scheduler")
            .clock();
        clock.advance(Duration::from_millis(250));
        cx.run_until_parked();
        assert!(phases.borrow().is_empty());

        clock.advance(Duration::from_millis(250));
        cx.run_until_parked();
        assert_eq!(phases.borrow().as_slice(), [TouchPhase::Started]);
    }

    #[gpui::test]
    fn stale_long_press_timer_cannot_affect_replacement_touch(cx: &mut TestAppContext) {
        let phases = Rc::new(RefCell::new(Vec::new()));
        let window = cx.add_window({
            let phases = phases.clone();
            move |_, _| LongPressListener {
                phases,
                response: LongPressResponse::PreventDefault,
            }
        });
        let first_touch = TouchId(1);
        dispatch_touch(window, cx, first_touch, TouchPhase::Started, 0.);
        cx.advance_clock(Duration::from_millis(250));
        dispatch_touch(window, cx, first_touch, TouchPhase::Cancelled, 0.);
        dispatch_touch(window, cx, TouchId(2), TouchPhase::Started, 10.);

        cx.advance_clock(Duration::from_millis(251));
        cx.run_until_parked();
        assert!(phases.borrow().is_empty());

        cx.advance_clock(Duration::from_millis(250));
        cx.run_until_parked();
        assert_eq!(phases.borrow().as_slice(), [TouchPhase::Started]);
    }

    #[gpui::test]
    fn test_underline_exclusions_preserve_device_geometry(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            let (numerator, denominator) = match window.scale_factor() {
                1.0 => (1, 1),
                1.25 => (5, 4),
                1.5 => (3, 2),
                2.0 => (2, 1),
                3.0 => (3, 1),
                scale => panic!("unexpected scale {scale}"),
            };
            let snap = |quarters: i32| {
                let scaled = quarters * numerator;
                let divisor = 4 * denominator;
                let rounded =
                    scaled.abs() / divisor + i32::from(2 * (scaled.abs() % divisor) > divisor);
                ScaledPixels((scaled.signum() * rounded) as f32)
            };
            let stroke = |quarters| {
                if quarters == 0 {
                    ScaledPixels(0.)
                } else {
                    snap(quarters).max(ScaledPixels(1.))
                }
            };

            for origin in [-101, -3, -2, -1, 0, 1, 2, 3, 101] {
                for width in [0, 1, 3, 84] {
                    for thickness in [0, 1, 4, 7] {
                        for wavy in [false, true] {
                            let style = UnderlineStyle {
                                thickness: px(thickness as f32 / 4.),
                                color: Some(hsla(0.25, 0.5, 0.75, 0.5)),
                                wavy,
                            };
                            let bounds = Bounds::new(
                                point(snap(origin), snap(-origin)),
                                size(
                                    stroke(width),
                                    if wavy {
                                        ScaledPixels(thickness as f32 / 4. * window.scale_factor())
                                            * 3.
                                    } else {
                                        stroke(thickness)
                                    },
                                ),
                            );
                            let origin = point(px(origin as f32 / 4.), px(-origin as f32 / 4.));
                            let width = px(width as f32 / 4.);
                            assert_eq!(window.underline_bounds(origin, width, &style), bounds);
                            let original = paint_test_underlines(window, |window| {
                                window.paint_underline(origin, width, &style);
                            })
                            .to_vec();
                            assert_eq!(original.len(), usize::from(!bounds.is_empty()));
                            if let Some(underline) = original.first() {
                                assert_eq!(underline.bounds, bounds);
                                assert_eq!(underline.thickness, stroke(thickness));
                                assert_eq!(underline.wavy, wavy.into());
                                assert_eq!(underline.color, hsla(0.25, 0.5, 0.75, 0.5));
                            }

                            let underlines = paint_test_underlines(window, |window| {
                                window.paint_underline_with_exclusions(origin, width, &style, &[]);
                            });
                            assert_eq!(underlines.len(), original.len());
                            for (actual, original) in underlines.iter().zip(&original) {
                                assert_same_underline_geometry(actual, original);
                                assert_eq!(actual.content_mask, original.content_mask);
                            }

                            let left = bounds.left().0 as i32;
                            let right = bounds.right().0 as i32;
                            let exclusions = [
                                (15, 25),
                                (3, 7),
                                (5, 10),
                                (10, 12),
                                (0, 0),
                                (4, 2),
                                (-50, -1),
                                (70, 100),
                            ]
                            .map(|(start, end)| {
                                ScaledPixels((left + start) as f32)
                                    ..ScaledPixels((left + end) as f32)
                            });
                            let underlines = paint_test_underlines(window, |window| {
                                window.paint_underline_with_exclusions(
                                    origin,
                                    width,
                                    &style,
                                    &exclusions,
                                );
                            });
                            let expected = (left..right)
                                .filter(|column| {
                                    !bounds.is_empty()
                                        && !exclusions.iter().any(|span| {
                                            span.contains(&ScaledPixels(*column as f32))
                                        })
                                })
                                .collect::<Vec<_>>();
                            assert_eq!(underline_device_columns(underlines), expected);
                            for underline in underlines {
                                assert_same_underline_geometry(underline, &original[0]);
                            }
                        }
                    }
                }
            }
        });
    }

    #[gpui::test]
    fn test_wavy_underline_wave_does_not_depend_on_scale_factor(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            let scale_factor = window.scale_factor();
            for thickness in [1., 1.5, 2., 3.] {
                let style = UnderlineStyle {
                    thickness: px(thickness),
                    color: None,
                    wavy: true,
                };
                let underlines = paint_test_underlines(window, |window| {
                    window.paint_underline(point(px(10.), px(20.)), px(100.), &style);
                });
                let [underline] = underlines else {
                    panic!("expected one underline, got {underlines:?}");
                };
                let WavyUnderlineWave { period, amplitude } = wavy_underline_wave(underline);
                let period = period / scale_factor;
                let amplitude = amplitude / scale_factor;
                assert!(
                    (period - 9. * thickness).abs() < 1e-3,
                    "period {period} for thickness {thickness} at scale {scale_factor}",
                );
                assert!(
                    (amplitude - 0.8 * thickness).abs() < 1e-3,
                    "amplitude {amplitude} for thickness {thickness} at scale {scale_factor}",
                );
            }
        });
    }

    #[gpui::test]
    fn test_underline_exclusions_preserve_helvetica_warning_edge(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            if window.scale_factor() != 2.0 {
                return;
            }
            let style = UnderlineStyle {
                thickness: px(1.),
                color: None,
                wavy: true,
            };
            let origin = point(px(2.888_183_8), px(15.357_917));
            let width = px(23.848_145) - origin.x;
            let original = paint_test_underlines(window, |window| {
                window.paint_underline(origin, width, &style);
            })[0];
            assert_eq!(original.bounds.left(), ScaledPixels(6.));
            assert_eq!(original.bounds.right(), ScaledPixels(48.));
            let point_bounds = window.underline_bounds(origin, px(10.829_102), &style);
            assert_eq!(point_bounds.left(), ScaledPixels(6.));
            assert_eq!(point_bounds.right(), ScaledPixels(28.));

            let underlines = paint_test_underlines(window, |window| {
                window.paint_underline_with_exclusions(
                    origin,
                    width,
                    &style,
                    &[point_bounds.left()..point_bounds.right()],
                );
            });
            assert_eq!(underlines.len(), 1);
            assert_same_underline_geometry(&underlines[0], &original);
            assert_eq!(
                underline_device_columns(underlines),
                (28..48).collect::<Vec<_>>()
            );
        });
    }

    #[gpui::test]
    fn test_underline_exclusions_preserve_content_mask_and_opacity(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            let scale = window.scale_factor();
            let original_mask = window.content_mask();
            let original_opacity = window.element_opacity();
            let mask = ContentMask {
                bounds: Bounds::from_corners(point(px(4.), px(10.)), point(px(16.), px(12.))),
            };
            let style = UnderlineStyle {
                thickness: px(2.),
                color: Some(hsla(0.25, 0.5, 0.75, 0.5)),
                wavy: true,
            };
            let origin = point(px(-1.25), px(9.25));
            let width = px(24.);
            window.with_content_mask(Some(mask), |window| {
                window.with_element_opacity(Some(0.5), |window| {
                    window.with_element_opacity(Some(0.5), |window| {
                        let original = paint_test_underlines(window, |window| {
                            window.paint_underline(origin, width, &style);
                        })[0];
                        assert_eq!(original.color, hsla(0.25, 0.5, 0.75, 0.125));
                        let underlines = paint_test_underlines(window, |window| {
                            window.paint_underline_with_exclusions(
                                origin,
                                width,
                                &style,
                                &[ScaledPixels(6. * scale)..ScaledPixels(8. * scale)],
                            );
                        });
                        assert_eq!(underlines.len(), 2);
                        let expected = [(4. * scale, 6. * scale), (8. * scale, 16. * scale)].map(
                            |(left, right)| {
                                Bounds::from_corners(
                                    point(ScaledPixels(left), ScaledPixels((10. * scale).floor())),
                                    point(ScaledPixels(right), ScaledPixels((12. * scale).ceil())),
                                )
                            },
                        );
                        assert_eq!(
                            underlines
                                .iter()
                                .map(|underline| underline.content_mask.bounds)
                                .collect::<Vec<_>>(),
                            expected
                        );
                        for underline in underlines {
                            assert_same_underline_geometry(underline, &original);
                        }
                    });
                });
            });
            assert_eq!(window.content_mask(), original_mask);
            assert_eq!(window.element_opacity(), original_opacity);
        });
    }

    #[gpui::test]
    fn cached_paint_layer_keeps_its_composite_bounds(cx: &mut TestAppContext) {
        let renders = Rc::new(Cell::new(0));
        let window = cx.add_window(|_, cx| {
            let renders = renders.clone();
            let child = fn_view(cx, move |_, _| {
                renders.set(renders.get() + 1);
                canvas(
                    |_, _, _| {},
                    |bounds, _, window, _| {
                        window.paint_layer(|window| {
                            window.paint_quad(crate::fill(bounds, crate::red()));
                        });
                    },
                )
                .size_full()
                .into_any_element()
            });
            FnView(Box::new(move |_, _| {
                div()
                    .size(px(8.))
                    .overflow_hidden()
                    .opacity(0.5)
                    .child(cached_box(&child, 16.))
                    .into_any_element()
            }))
        });

        cx.update_window(window.into(), |_, window, cx| {
            window.rendered_frame.scene.set_composite_recording(true);
            for _ in 0..2 {
                window.draw(cx).clear(cx);
                let groups = window.rendered_frame.scene.composite_groups();
                assert_eq!(groups.len(), 3, "{groups:?}");
                assert_eq!(groups[2].parent, Some(1));
                assert_eq!(groups[2].opacity, 0.5);
                let expected_size = size(px(8.), px(8.)).scale(window.scale_factor());
                for group in groups {
                    assert!(!group.hidden);
                    assert_eq!(group.visible_bounds.size, expected_size);
                }
            }
        })
        .unwrap();
        assert_eq!(renders.get(), 1);
    }

    #[gpui::test]
    fn recorded_opacity_is_not_squared_by_paint_layer(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| {
            PaintTestView(Rc::new(|window| {
                let bounds = Bounds::new(point(px(4.), px(4.)), size(px(16.), px(16.)));
                window.with_element_opacity(Some(0.5), |window| {
                    window.paint_layer(|window| {
                        window.paint_quad(crate::fill(bounds, crate::red()));
                    });
                });
                window.with_element_opacity(Some(0.5), |window| {
                    window.with_element_opacity(Some(0.5), |window| {
                        window.paint_quad(crate::fill(bounds, crate::blue()));
                    });
                });
            }))
        });
        cx.update_window(window.into(), |_, window, cx| {
            window.draw(cx).clear(cx);
            assert!(
                window.rendered_frame.scene.composite_groups().is_empty(),
                "a normal frame must not record composite groups"
            );

            window.rendered_frame.scene.set_composite_recording(true);
            window.draw(cx).clear(cx);
            let groups = window.rendered_frame.scene.composite_groups();
            let opacities = groups.iter().map(|group| group.opacity).collect::<Vec<_>>();
            assert_eq!(opacities, vec![0.5, 0.5, 0.5, 0.25]);
            let inner_layer = groups
                .iter()
                .find(|group| group.parent.is_some() && group.opacity == 0.5)
                .expect("paint_layer inside opacity 0.5");
            assert_eq!(inner_layer.opacity, 0.5);
        })
        .unwrap();
    }

    #[gpui::test]
    fn test_underline_exclusions_adversarial_permutations(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            let style = UnderlineStyle {
                thickness: px(1.),
                color: None,
                wavy: true,
            };
            let origin = point(px(-4.), px(-1.));
            let width = px(8.);
            let left = (-4. * window.scale_factor()) as i32;
            let right = (4. * window.scale_factor()) as i32;
            let endpoints = [-16, -8, -1, 0, 1, 8, 16];
            for first_start in endpoints {
                for first_end in endpoints {
                    for second_start in endpoints {
                        for second_end in endpoints {
                            let exclusions = [first_start..first_end, second_start..second_end];
                            let expected = (left..right)
                                .filter(|column| {
                                    !exclusions.iter().any(|span| span.contains(column))
                                })
                                .collect::<Vec<_>>();
                            let exclusions = exclusions.map(|span| {
                                ScaledPixels(span.start as f32)..ScaledPixels(span.end as f32)
                            });
                            let underlines = paint_test_underlines(window, |window| {
                                window.paint_underline_with_exclusions(
                                    origin,
                                    width,
                                    &style,
                                    &exclusions,
                                );
                            });
                            assert_eq!(
                                underline_device_columns(underlines),
                                expected,
                                "{exclusions:?}"
                            );
                        }
                    }
                }
            }
        });
    }

    #[gpui::test]
    fn hovering_the_snapped_tooltip_edge_keeps_it_open(cx: &mut TestAppContext) {
        let (_, ref mut cx) = cx.add_window_view(|_, _| {
            FnView(Box::new(|_, _| {
                div()
                    .id("hover-target")
                    .size(px(50.))
                    .hoverable_tooltip(|_, cx| {
                        fn_view(cx, |_, _| {
                            div()
                                .size(px(100.))
                                .debug_selector(|| "tooltip".into())
                                .into_any_element()
                        })
                        .into()
                    })
                    .into_any_element()
            }))
        });
        cx.update(|window, _| window.set_scale_factor(1.5));
        cx.simulate_mouse_move(point(px(40.), px(40.)), None, crate::Modifiers::default());
        cx.advance_clock(Duration::from_secs(1));
        cx.run_until_parked();
        cx.update(|window, cx| window.draw(cx).clear(cx));
        let bounds = cx.debug_bounds("tooltip").unwrap();

        cx.simulate_mouse_move(
            point(bounds.left(), px(80.)),
            None,
            crate::Modifiers::default(),
        );
        cx.advance_clock(Duration::from_secs(1));
        cx.run_until_parked();
        cx.update(|window, cx| window.draw(cx).clear(cx));
        assert_eq!(cx.debug_bounds("tooltip"), Some(bounds));
    }

    #[gpui::test]
    fn test_empty_content_masks_remain_empty_when_snapped(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            let viewport = ContentMask {
                bounds: Bounds::from_corners(point(px(20.), px(20.)), point(px(100.), px(100.))),
            };
            for fraction in [0., 0.25, 0.5, 0.75] {
                for bounds in [
                    Bounds::new(point(px(30.), px(120. + fraction)), size(px(40.), px(20.))),
                    Bounds::new(point(px(120. + fraction), px(30.)), size(px(20.), px(40.))),
                    Bounds::new(
                        point(px(120. + fraction), px(120. + fraction)),
                        size(px(20.), px(20.)),
                    ),
                    Bounds::new(
                        point(px(30. + fraction), px(40. + fraction)),
                        size(px(0.), px(20.)),
                    ),
                    Bounds::new(
                        point(px(30. + fraction), px(40. + fraction)),
                        size(px(20.), px(0.)),
                    ),
                ] {
                    window.with_content_mask(Some(viewport), |window| {
                        window.with_content_mask(Some(ContentMask { bounds }), |window| {
                            assert!(window.content_mask().bounds.is_empty());
                            assert!(
                                window.snapped_content_mask().bounds.is_empty(),
                                "scale={}, bounds={bounds:?}",
                                window.scale_factor(),
                            );
                            let count = window.flatten_painted_scene().len();
                            window.paint_quad(crate::fill(bounds, crate::red()));
                            window.paint_quad(crate::outline(
                                bounds,
                                crate::red(),
                                Default::default(),
                            ));
                            assert_eq!(window.flatten_painted_scene().len(), count);
                        });
                    });
                }
            }
        });
    }

    #[gpui::test]
    fn a11y_focus_reports_the_innermost_of_elements_sharing_a_handle(cx: &mut TestAppContext) {
        struct Field(crate::FocusHandle);

        impl Render for Field {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div()
                    .id("field")
                    .role(accesskit::Role::Group)
                    .track_focus(&self.0)
                    .child(
                        div()
                            .id("input")
                            .role(accesskit::Role::TextInput)
                            .track_focus(&self.0),
                    )
            }
        }

        let (view, ref mut cx) = cx.add_window_view(|_, cx| Field(cx.focus_handle()));
        cx.update(|window, cx| {
            let handle = view.read(cx).0.clone();
            window.focus(&handle, cx);
        });
        cx.simulate_accessibility_activation();
        cx.update(|window, cx| {
            window.refresh();
            window.draw(cx).clear(cx);
        });

        cx.update(|window, _| {
            let update = window.last_a11y_tree_update().unwrap();
            let (_, focused) = update
                .nodes
                .iter()
                .find(|(id, _)| *id == update.focus)
                .unwrap();
            assert_eq!(focused.role(), accesskit::Role::TextInput);
        });
    }

    #[gpui::test]
    fn test_nonempty_content_masks_keep_covering_fractional_edges(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            let bounds = Bounds::new(point(px(30.25), px(40.25)), size(px(0.125), px(0.125)));
            window.with_content_mask(Some(ContentMask { bounds }), |window| {
                let snapped = window.snapped_content_mask().bounds;
                let scale = window.scale_factor();
                assert_eq!(snapped, window.cover_bounds(bounds));
                assert!(!snapped.is_empty());
                assert_eq!(snapped.left().0, (30.25 * scale).floor());
                assert_eq!(snapped.top().0, (40.25 * scale).floor());
                assert_eq!(snapped.right().0, (30.375 * scale).ceil());
                assert_eq!(snapped.bottom().0, (40.375 * scale).ceil());
            });
        });
    }

    #[gpui::test]
    fn test_paths_and_quads_share_a_fractional_content_mask(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            let square = Bounds::new(point(px(20.), px(20.)), size(px(40.), px(40.)));
            let mask = Bounds::new(point(px(30.3), px(30.3)), size(px(10.1), px(10.1)));
            window.with_content_mask(Some(ContentMask { bounds: mask }), |window| {
                let mut path = crate::PathBuilder::fill();
                path.add_polygon(
                    &[
                        square.origin,
                        square.top_right(),
                        square.bottom_right(),
                        square.bottom_left(),
                    ],
                    true,
                );
                window.paint_quad(crate::fill(square, crate::red()));
                window.paint_path(path.build().unwrap(), crate::red());
            });
            let scene = window.flatten_painted_scene();
            assert_eq!(
                scene.paths.last().unwrap().content_mask(),
                &scene.quads.last().unwrap().content_mask,
            );
        });
    }

    #[gpui::test]
    fn test_content_masks_ignore_float_error_at_fractional_scales(cx: &mut TestAppContext) {
        let cx = &mut cx.add_empty_window();
        cx.update(|window, _| window.set_scale_factor(1.5));
        cx.draw(Point::default(), size(px(100.), px(100.)), |_, _| {
            div().size_full().child(
                div()
                    .absolute()
                    .left(px(9.))
                    .top(px(9.))
                    .size(px(10.))
                    .overflow_hidden()
                    .child(div().size(px(20.)).bg(crate::red())),
            )
        });
        let quads = cx.update(|window, _| window.painted_quads());
        assert_eq!(quads.len(), 1);
        // Layout puts the clipping div on device pixels 13 to 28.
        assert_eq!(
            quads[0].content_mask.bounds,
            Bounds::from_corners(
                point(ScaledPixels(13.), ScaledPixels(13.)),
                point(ScaledPixels(28.), ScaledPixels(28.)),
            )
        );
    }

    #[gpui::test]
    fn test_nested_fractional_clips_keep_exact_hitbox_edges(cx: &mut TestAppContext) {
        assert_eq!(
            size_of::<super::RecordedHitbox>(),
            size_of::<super::Hitbox>()
        );
        let window = &mut cx.add_empty_window();
        window.update(|window, _| window.set_scale_factor(1.25));
        let viewport = size(px(100.), px(100.));
        window.draw(Point::default(), viewport, |_, _| {
            canvas(
                move |bounds, window, _| {
                    let mut style = crate::Style::default();
                    style.overflow.y = crate::Overflow::Hidden;
                    style.border_color = Some(crate::white());
                    style.border_widths.right = px(0.8).into();
                    let border_bounds =
                        Bounds::new(point(px(5.6), px(0.)), size(px(10.4), px(50.)));
                    let border_clip = window.overflow_clip(border_bounds, &style);
                    let left = ContentMask {
                        bounds: Bounds::from_corners(point(px(5.7), px(0.)), bounds.bottom_right()),
                    };
                    let right = ContentMask {
                        bounds: Bounds::from_corners(Point::default(), point(px(15.17), px(50.))),
                    };
                    let outer = window.content_clip();
                    window.with_content_mask(Some(left), |window| {
                        let parent = window.content_clip();
                        window.with_content_clip(border_clip, |window| {
                            let inside_border = window.content_clip();
                            window.with_content_mask(Some(right), |window| {
                                let mask = window.snapped_content_mask();
                                assert_eq!(mask.bounds.left(), ScaledPixels(7.));
                                assert_eq!(mask.bounds.right(), ScaledPixels(19.));
                                window.insert_hitbox(bounds, crate::HitboxBehavior::Normal);
                            });
                            assert_eq!(window.content_clip(), inside_border);
                            assert!(window.content_clip().contains(point(px(15.18), px(20.))));
                        });
                        assert_eq!(window.content_clip(), parent);
                        assert!(window.content_clip().contains(point(px(75.), px(20.))));
                    });
                    assert_eq!(window.content_clip(), outer);
                },
                |_, _, _, _| {},
            )
            .size_full()
        });
        window.update(|window, _| {
            for (x, expected) in [(5.65, false), (5.7, true), (15.16, true), (15.17, false)] {
                let hit_test = window.rendered_frame.hit_test(point(px(x), px(20.)));
                assert_eq!(!hit_test.ids.is_empty(), expected, "{x}");
            }
        });
    }

    #[gpui::test]
    fn test_empty_shadow_bounds_are_not_painted(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            let shadow = crate::BoxShadow::new(px(0.25), px(0.5), crate::red()).blur_radius(px(4.));
            for origin in [point(px(30.25), px(40.25)), point(px(-30.25), px(-40.25))] {
                for size in [
                    size(px(20.), px(0.)),
                    size(px(0.), px(20.)),
                    size(px(0.), px(0.)),
                ] {
                    let bounds = Bounds::new(origin, size);
                    let count = window.flatten_painted_scene().len();
                    window.paint_drop_shadows(
                        bounds,
                        Default::default(),
                        std::slice::from_ref(&shadow),
                    );
                    assert_eq!(
                        window.flatten_painted_scene().len(),
                        count,
                        "scale={}, bounds={bounds:?}",
                        window.scale_factor()
                    );
                    assert!(window.cover_bounds(bounds).is_empty());
                }
            }
            let bounds = Bounds::new(point(px(30.25), px(40.25)), size(px(20.), px(20.)));
            let collapsed_shadow = shadow.clone().spread_radius(px(-10.));
            let shape_bounds =
                (bounds + collapsed_shadow.offset).dilate(collapsed_shadow.spread_radius);
            let count = window.flatten_painted_scene().len();
            window.paint_drop_shadows(bounds, Default::default(), &[collapsed_shadow]);
            assert_eq!(window.flatten_painted_scene().len(), count);
            assert!(window.cover_bounds(shape_bounds).is_empty());

            window.paint_drop_shadows(bounds, Default::default(), &[shadow]);
            assert_eq!(window.flatten_painted_scene().len(), count + 1);
        });
    }

    #[gpui::test]
    fn test_shadow_corners_follow_the_spread(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            let bounds = Bounds::new(point(px(30.), px(40.)), size(px(40.), px(40.)));
            for (radius, spread_radius, expected) in [
                // The shadow of a circle is a circle.
                (px(20.), px(4.), px(24.)),
                (px(20.), px(-12.), px(8.)),
                (px(8.), px(-12.), px(0.)),
                (px(8.), px(0.), px(8.)),
                // A sharp corner stays sharp, and an almost sharp one grows less.
                (px(0.), px(8.), px(0.)),
                (px(4.), px(8.), px(11.)),
            ] {
                let shadow = crate::BoxShadow::new(px(1.), px(0.), crate::red());
                window.clear_painted_scene();
                window.paint_drop_shadows(
                    bounds,
                    Corners::all(radius),
                    &[shadow.clone().spread_radius(spread_radius)],
                );
                // An inset shadow's spread shrinks the hole in it.
                window.paint_inset_shadows(
                    bounds,
                    Corners::all(radius),
                    &[shadow.spread_radius(-spread_radius).inset()],
                );
                let scale = window.scale_factor();
                let shadows = &window.flatten_painted_scene().shadows;
                assert_eq!(shadows.len(), 2);
                for shadow in shadows {
                    assert_eq!(
                        shadow.shape_corner_radii,
                        Corners::all(expected).scale(scale),
                        "scale={scale}, radius={radius:?}, spread={spread_radius:?}, inset={:?}",
                        shadow.inset
                    );
                }
            }
        });
    }

    #[gpui::test]
    fn test_collapsed_inset_shadow_hole_is_an_empty_point_on_the_pixel_grid(
        cx: &mut TestAppContext,
    ) {
        test_paint_at_scales(cx, |window| {
            let bounds = Bounds::new(point(px(30.25), px(40.25)), size(px(20.), px(20.)));
            for blur_radius in [px(0.), px(4.)] {
                for spread_radius in [px(10.), px(12.3), px(15.), px(30.)] {
                    let shadow = crate::BoxShadow::new(px(0.), px(0.), crate::red())
                        .blur_radius(blur_radius)
                        .spread_radius(spread_radius)
                        .inset();
                    window.clear_painted_scene();
                    window.paint_inset_shadows(bounds, Default::default(), &[shadow]);
                    let scale = window.scale_factor();
                    let shadows = &window.flatten_painted_scene().shadows;
                    assert_eq!(shadows.len(), 1);
                    let hole = shadows[0].shape_bounds;
                    let message = format!(
                        "scale={scale}, blur={blur_radius:?}, spread={spread_radius:?}, hole={hole:?}"
                    );
                    assert_eq!(hole.size, crate::Size::default(), "{message}");
                    assert_eq!(hole.origin.x.0.fract(), 0., "{message}");
                    assert_eq!(hole.origin.y.0.fract(), 0., "{message}");
                }
            }
        });
    }

    #[gpui::test]
    fn test_inset_shadow_stays_inside_its_background(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            let bounds = Bounds::new(point(px(10.6), px(20.6)), size(px(17.1), px(17.1)));
            let corner_radii = Corners::all(px(8.55));
            let shadow = crate::BoxShadow::new(px(0.), px(0.), crate::red())
                .spread_radius(px(1.))
                .inset();
            window.clear_painted_scene();
            window.paint_quad(crate::fill(bounds, crate::blue()).corner_radii(corner_radii));
            window.paint_inset_shadows(bounds, corner_radii, &[shadow]);

            let scale = window.scale_factor();
            let scene = window.flatten_painted_scene();
            let background = scene.quads.last().unwrap();
            let shadow = &scene.shadows[0];
            assert_eq!(shadow.bounds, background.bounds, "scale={scale}");
            assert_eq!(
                shadow.corner_radii, background.corner_radii,
                "scale={scale}"
            );

            let ring_widths = [
                shadow.shape_bounds.left() - shadow.bounds.left(),
                shadow.shape_bounds.top() - shadow.bounds.top(),
                shadow.bounds.right() - shadow.shape_bounds.right(),
                shadow.bounds.bottom() - shadow.shape_bounds.bottom(),
            ];
            assert_eq!(
                ring_widths,
                [ScaledPixels(scale.floor()); 4],
                "scale={scale}"
            );
        });
    }

    #[gpui::test]
    fn test_drop_shadow_is_as_wide_on_opposite_sides_of_its_background(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            let scale = window.scale_factor();
            for origin in [point(px(10.6), px(20.6)), point(px(-10.3), px(20.4))] {
                let bounds = Bounds::new(origin, size(px(17.1), px(17.1)));
                let corner_radii = Corners::all(px(8.55));
                let shadow =
                    crate::BoxShadow::new(px(0.), px(0.), crate::red()).spread_radius(px(1.));
                window.clear_painted_scene();
                window.paint_drop_shadows(bounds, corner_radii, &[shadow]);
                window.paint_quad(crate::fill(bounds, crate::blue()).corner_radii(corner_radii));

                let scene = window.flatten_painted_scene();
                let background = scene.quads.last().unwrap();
                let shadow = &scene.shadows[0];
                let ring_widths = [
                    background.bounds.left() - shadow.shape_bounds.left(),
                    background.bounds.top() - shadow.shape_bounds.top(),
                    shadow.shape_bounds.right() - background.bounds.right(),
                    shadow.shape_bounds.bottom() - background.bounds.bottom(),
                ];
                assert_eq!(
                    ring_widths,
                    [ScaledPixels(scale.ceil()); 4],
                    "scale={scale}, bounds={bounds:?}"
                );
                assert!(
                    shadow.shape_corner_radii.top_left <= shadow.shape_bounds.size.width / 2.,
                    "scale={scale}, bounds={bounds:?}"
                );
            }

            // A line that rounds to nothing still casts its shadow.
            let line = Bounds::new(point(px(10.1), px(20.)), size(px(0.1), px(17.)));
            let shadow = crate::BoxShadow::new(px(0.), px(0.), crate::red()).blur_radius(px(4.));
            window.clear_painted_scene();
            window.paint_drop_shadows(line, Corners::default(), &[shadow]);
            assert_eq!(window.flatten_painted_scene().shadows.len(), 1);
        });
    }

    #[gpui::test]
    fn test_shadow_spread_keeps_the_shape_of_corners(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            let bounds = Bounds::new(point(px(30.), px(40.)), size(px(80.), px(80.)));
            // Each case is the element's radius, how far the spread moves the edge
            // outward, and the radius CSS gives the shadow.
            for (radius, outward, expected) in [
                (px(12.), px(0.), px(12.)),
                (px(12.), px(8.), px(20.)),
                (px(12.), px(-8.), px(4.)),
                (px(12.), px(-16.), px(0.)),
                (px(4.), px(8.), px(11.)),
                (px(0.), px(8.), px(0.)),
                (px(0.), px(-8.), px(0.)),
            ] {
                let radii = Corners::all(radius);
                let shadow = crate::BoxShadow::new(px(1.), px(0.), crate::red());
                window.clear_painted_scene();
                window.paint_drop_shadows(bounds, radii, &[shadow.clone().spread_radius(outward)]);
                window.paint_inset_shadows(
                    bounds,
                    radii,
                    &[shadow.spread_radius(-outward).inset()],
                );
                let scale = window.scale_factor();
                let shadows = &window.flatten_painted_scene().shadows;
                assert_eq!(shadows.len(), 2);
                for shadow in shadows {
                    assert_eq!(
                        shadow.shape_corner_radii,
                        Corners::all(expected.scale(scale)),
                        "scale={scale}, radius={radius:?}, outward={outward:?}, inset={}",
                        shadow.inset.as_bool()
                    );
                }
            }
        });
    }

    #[gpui::test]
    fn test_clamped_quad_radii_fit_snapped_bounds(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            window.clear_painted_scene();
            for (offset, size) in [
                (px(0.), size(px(17.), px(17.))),
                (px(0.3), size(px(17.), px(17.))),
                (px(0.1), size(px(9.3), px(9.3))),
                (px(0.6), size(px(13.), px(13.))),
                (px(0.2), size(px(17.3), px(40.))),
                (px(0.45), size(px(40.), px(11.1))),
            ] {
                let bounds = Bounds::new(point(offset, offset), size);
                let corner_radii = Corners::all(px(100.)).clamp_radii_for_quad_size(bounds.size);
                window.paint_quad(crate::fill(bounds, crate::red()).corner_radii(corner_radii));
                window.paint_quad(
                    crate::outline(bounds, crate::blue(), Default::default())
                        .corner_radii(corner_radii),
                );
            }
            let scale = window.scale_factor();
            let quads = &window.flatten_painted_scene().quads;
            assert!(!quads.is_empty());
            for quad in quads {
                assert_eq!(
                    quad.corner_radii,
                    quad.corner_radii
                        .clamp_radii_for_quad_size(quad.bounds.size),
                    "scale={scale}, bounds={:?}",
                    quad.bounds,
                );
            }
        });
    }

    #[gpui::test]
    fn test_unclamped_quad_radii_are_kept(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            window.clear_painted_scene();
            let bounds = Bounds::new(point(px(0.3), px(0.3)), size(px(17.), px(17.)));
            window.paint_quad(crate::fill(bounds, crate::red()).corner_radii(px(12.)));
            let expected = Corners::all(px(12.)).scale(window.scale_factor());
            let rounded = window
                .flatten_painted_scene()
                .quads
                .iter()
                .filter(|quad| quad.corner_radii != Corners::default())
                .collect::<Vec<_>>();
            assert!(!rounded.is_empty());
            for quad in rounded {
                assert_eq!(quad.corner_radii, expected);
            }
        });
    }

    #[gpui::test]
    fn nothing_is_painted_without_opacity(cx: &mut TestAppContext) {
        use crate::{BoxShadow, FontId, GlyphId, TextSystem, WindowTextSystem};
        use std::sync::{Arc, atomic::Ordering};

        let text_system =
            Arc::new(crate::text_system::font_resolution_tests::CountingTextSystem::new(1));
        let opacity = Rc::new(Cell::new(0.));
        let window = cx.add_window(|window, _| {
            window.text_system = Rc::new(WindowTextSystem::new(Arc::new(TextSystem::new(
                text_system.clone(),
            ))));
            let opacity = opacity.clone();
            PaintTestView(Rc::new(move |window| {
                let color = crate::red();
                let area = Bounds::new(point(px(10.), px(10.)), size(px(40.), px(20.)));
                let origin = area.origin;
                window.with_element_opacity(Some(opacity.get()), |window| {
                    let shadow = BoxShadow::new(px(0.), px(2.), color).blur_radius(px(4.));
                    let shadows = [shadow.clone(), shadow.inset()];
                    window.paint_drop_shadows(area, Corners::default(), &shadows);
                    window.paint_inset_shadows(area, Corners::default(), &shadows);

                    let mut path = crate::PathBuilder::fill();
                    path.move_to(origin);
                    path.line_to(area.top_right());
                    path.line_to(area.bottom_right());
                    path.close();
                    window.paint_path(path.build().unwrap(), color);

                    window
                        .paint_glyph(origin, FontId(1), GlyphId(1), px(12.), color)
                        .unwrap();
                    window
                        .paint_emoji(origin, FontId(1), GlyphId(2), px(12.))
                        .unwrap();
                });
            }))
        });
        for (value, count) in [(0., 0), (0.5, 1)] {
            opacity.set(value);
            cx.update_window(window.into(), |_, window, cx| {
                window.refresh();
                window.draw(cx).clear(cx);
                let scene = &window.rendered_frame.scene;
                let mut paths = Vec::new();
                for path in &scene.paths {
                    path.append_to(&mut paths, &mut Vec::new(), &mut Vec::new());
                }
                let shadows = scene.shadows.iter().map(|shadow| shadow.color);
                let glyphs = scene.monochrome_sprites.iter().map(|sprite| sprite.color);
                let paths = paths.iter().map(|path| path.color.as_solid().unwrap());
                let colors: Vec<_> = shadows.chain(glyphs).chain(paths).collect();
                assert_eq!(colors, vec![crate::red().alpha(value); 4 * count]);
                let emoji = scene.polychrome_sprites.iter().map(|sprite| sprite.opacity);
                assert_eq!(emoji.collect::<Vec<_>>(), vec![value; count]);
                assert_eq!(
                    text_system.rasterize_calls.load(Ordering::SeqCst),
                    2 * count
                );
            })
            .unwrap();
        }
    }

    #[gpui::test]
    fn only_quads_outside_the_clip_are_dropped(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            let scale = window.scale_factor();
            let clip = Bounds::new(point(px(30.3), px(40.3)), size(px(20.), px(20.)));
            window.with_content_mask(Some(ContentMask { bounds: clip }), |window| {
                let mask = window.snapped_content_mask().bounds;
                let mut hidden = 0;
                for (x, y) in [(-1., 0.), (1., 0.), (0., -1.), (0., 1.), (1., 1.)] {
                    for half_pixels in -5..=5 {
                        // Over an edge of the clip, or up to three device pixels beside it.
                        let distance = 20. + half_pixels as f32 * 0.5 / scale;
                        let bounds = clip + point(px(x * distance), px(y * distance));
                        let snapped = window.snap_bounds(bounds);
                        let is_visible = snapped.left() < mask.right()
                            && snapped.right() > mask.left()
                            && snapped.top() < mask.bottom()
                            && snapped.bottom() > mask.top();
                        for quad in [
                            crate::fill(bounds, crate::red()),
                            crate::fill(bounds, crate::red()).corner_radii(px(4.)),
                            crate::fill(bounds, crate::red())
                                .border_widths(px(2.))
                                .border_color(crate::blue()),
                            crate::outline(bounds, crate::blue(), Default::default())
                                .corner_radii(px(4.)),
                        ] {
                            window.clear_painted_scene();
                            window.paint_quad(quad);
                            let scene = window.flatten_painted_scene();
                            let message = format!("scale={scale}, bounds={snapped:?}, {mask:?}");
                            assert_eq!(!scene.quads.is_empty(), is_visible, "{message}");
                            let mut quads = scene.quads.iter();
                            assert!(
                                quads.all(|quad| !quad.background.is_transparent()
                                    || !quad.border_color.is_transparent()),
                                "{message}"
                            );
                            hidden += usize::from(!is_visible);
                        }
                    }
                }
                assert!(hidden > 40);
            });
        });
    }

    #[gpui::test]
    fn tooltip_with_a_margin_stays_inside_the_window(cx: &mut TestAppContext) {
        use crate::StatefulInteractiveElement as _;

        let window = cx.add_window(|_, _| {
            FnView(Box::new(|_, _| {
                div()
                    .id("hover-target")
                    .size_full()
                    .tooltip(|_, cx| {
                        fn_view(cx, |_, _| {
                            div()
                                .m(px(20.))
                                .size(px(100.))
                                .debug_selector(|| "tooltip".into())
                                .into_any_element()
                        })
                        .into()
                    })
                    .into_any_element()
            }))
        });
        let mut cx = crate::VisualTestContext::from_window(window.into(), cx);
        cx.simulate_resize(size(px(800.), px(600.)));
        cx.simulate_mouse_move(point(px(790.), px(590.)), None, crate::Modifiers::default());
        cx.advance_clock(Duration::from_secs(1));
        cx.run_until_parked();
        cx.update(|window, cx| window.draw(cx).clear(cx));
        assert_eq!(
            cx.debug_bounds("tooltip").unwrap().origin,
            point(px(669.), px(469.))
        );
    }

    pub(super) struct PaintTestView(pub(super) Rc<dyn Fn(&mut Window)>);

    impl Render for PaintTestView {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let paint = self.0.clone();
            canvas(
                |_, _, _| {},
                move |_, _, window, _| {
                    window.content_mask_stack.push(ContentMask {
                        bounds: Bounds::from_corners(
                            point(px(-1000.), px(-1000.)),
                            point(px(1000.), px(1000.)),
                        ),
                    });
                    paint(window);
                    window.content_mask_stack.pop();
                },
            )
            .size_full()
        }
    }

    fn test_paint_at_scales(cx: &mut TestAppContext, paint: impl Fn(&mut Window) + 'static) {
        let window = cx.add_window(move |_, _| PaintTestView(Rc::new(paint)));
        for scale in [1., 1.25, 1.5, 2., 3.] {
            cx.platform()
                .expect_window(window.into())
                .simulate_scale_factor_change(scale);
            cx.update_window(window.into(), |_, window, cx| window.draw(cx).clear(cx))
                .unwrap();
        }
    }

    #[gpui::test]
    fn zero_inset_shadow_does_not_paint_a_corner_outline(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            let bounds = Bounds::new(point(px(0.), px(0.)), size(px(40.), px(40.)));
            let radii = Corners::all(px(8.));
            for (x, y, blur, spread, expected) in [
                (0., 0., 0., 0., 0),
                (2., 0., 0., 0., 1),
                (0., 2., 0., 0., 1),
                (0., 0., 2., 0., 1),
                (0., 0., 0., 2., 1),
            ] {
                let shadow = crate::BoxShadow::new(px(x), px(y), crate::red())
                    .blur_radius(px(blur))
                    .spread_radius(px(spread))
                    .inset();
                window.clear_painted_scene();
                window.paint_inset_shadows(bounds, radii, &[shadow]);
                assert_eq!(
                    window.flatten_painted_scene().shadows.len(),
                    expected,
                    "offset=({x}, {y}), blur={blur}, spread={spread}"
                );
            }
        });
    }

    #[derive(Clone, Copy, PartialEq)]
    enum LongPressResponse {
        PreventDefault,
        StopPropagation,
        None,
    }

    struct LongPressListener {
        phases: Rc<RefCell<Vec<TouchPhase>>>,
        response: LongPressResponse,
    }

    impl Render for LongPressListener {
        fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
            let entity = cx.entity();
            let phases = self.phases.clone();
            let response = self.response;
            canvas(
                |_, _, _| {},
                move |_, _, window, _| {
                    window.on_mouse_event(move |event: &LongPressEvent, phase, window, cx| {
                        if phase != DispatchPhase::Bubble {
                            return;
                        }
                        phases.borrow_mut().push(event.phase);
                        match response {
                            LongPressResponse::PreventDefault => {
                                window.capture_long_press(&entity);
                                window.prevent_default();
                            }
                            LongPressResponse::StopPropagation => cx.stop_propagation(),
                            LongPressResponse::None => {}
                        }
                    });
                },
            )
        }
    }

    fn paint_test_underlines(window: &mut Window, paint: impl FnOnce(&mut Window)) -> &[Underline] {
        window.clear_painted_scene();
        paint(window);
        &window.flatten_painted_scene().underlines
    }

    fn assert_same_underline_geometry(actual: &Underline, expected: &Underline) {
        assert_eq!(actual.bounds, expected.bounds);
        assert_eq!(actual.thickness, expected.thickness);
        assert_eq!(actual.wavy, expected.wavy);
        assert_eq!(actual.color, expected.color);
        assert_eq!(actual.wave_thickness, expected.wave_thickness);
    }

    #[gpui::test]
    fn patterns_grow_with_the_scale_factor(cx: &mut TestAppContext) {
        let ink = crate::red();
        let gradient = crate::linear_gradient(
            90.,
            crate::linear_color_stop(crate::red(), 0.),
            crate::linear_color_stop(crate::blue(), 1.),
        );
        let cx = &mut cx.add_empty_window();
        cx.simulate_scale_factor_change(1.5);
        cx.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, _| {
            canvas(
                |_, _, _| (),
                move |bounds, _, window, _| {
                    window.clear_painted_scene();
                    for background in [
                        crate::pattern_slash(ink, 4., 2.),
                        crate::checkerboard(ink, 5.),
                        gradient,
                    ] {
                        window.paint_quad(crate::fill(bounds, background));
                    }
                    let mut path = crate::PathBuilder::fill();
                    path.move_to(bounds.origin);
                    path.line_to(bounds.top_right());
                    path.line_to(bounds.bottom_right());
                    path.close();
                    window.paint_path(path.build().unwrap(), crate::checkerboard(ink, 5.));

                    let scene = window.flatten_painted_scene();
                    assert_eq!(
                        scene
                            .quads
                            .iter()
                            .map(|quad| quad.background)
                            .collect::<Vec<_>>(),
                        [
                            crate::pattern_slash(ink, 6., 3.),
                            crate::checkerboard(ink, 7.5),
                            gradient,
                        ]
                    );
                    let mut paints = Vec::new();
                    scene.paths[0].append_to(&mut paints, &mut Vec::new(), &mut Vec::new());
                    assert_eq!(paints[0].color, crate::checkerboard(ink, 7.5));
                },
            )
            .size_full()
        });
    }

    struct WavyUnderlineWave {
        period: f32,
        amplitude: f32,
    }

    /// The device-pixel period and amplitude of the sine that `underline_fragment` draws.
    fn wavy_underline_wave(underline: &Underline) -> WavyUnderlineWave {
        const WAVE_FREQUENCY: f32 = 2.;
        const WAVE_HEIGHT_RATIO: f32 = 0.8;
        let height = underline.bounds.size.height.0;
        let thickness = underline.wave_thickness.0;
        let frequency = std::f32::consts::PI * WAVE_FREQUENCY * thickness / height;
        let amplitude = thickness * WAVE_HEIGHT_RATIO / height;
        WavyUnderlineWave {
            period: std::f32::consts::TAU / frequency * height,
            amplitude: amplitude * height,
        }
    }

    fn underline_device_columns(underlines: &[Underline]) -> Vec<i32> {
        underlines
            .iter()
            .flat_map(|underline| {
                let bounds = underline.bounds.intersect(&underline.content_mask.bounds);
                bounds.left().0 as i32..bounds.right().0 as i32
            })
            .collect()
    }

    actions!(window_test, [StandaloneModifierAction]);

    struct StandaloneModifierView {
        focus_handle: FocusHandle,
        action_count: usize,
    }

    impl Render for StandaloneModifierView {
        fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
            div()
                .key_context("StandaloneModifier")
                .track_focus(&self.focus_handle)
                .on_action(cx.listener(|this, _: &StandaloneModifierAction, _, _| {
                    this.action_count += 1;
                }))
        }
    }

    #[gpui::test]
    fn simulated_action_uses_the_current_focus_path(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, cx| StandaloneModifierView {
            focus_handle: cx.focus_handle(),
            action_count: 0,
        });
        window
            .update(cx, |view, window, cx| {
                view.focus_handle = cx.focus_handle();
                view.focus_handle.focus(window, cx);
                cx.notify();
            })
            .unwrap();

        cx.dispatch_action(window.into(), StandaloneModifierAction);
        window
            .read_with(cx, |view, _| assert_eq!(view.action_count, 1))
            .unwrap();
    }

    #[gpui::test]
    fn global_action_propagation(cx: &mut TestAppContext) {
        actions!(window_test, [TraceGlobalAction]);

        let calls = Rc::new(RefCell::new(Vec::new()));
        cx.update(|cx| {
            let first = calls.clone();
            cx.on_action(move |_: &TraceGlobalAction, _| first.borrow_mut().push(1));
            let second = calls.clone();
            cx.on_action(move |_: &TraceGlobalAction, cx| {
                second.borrow_mut().push(2);
                let third = second.clone();
                cx.on_action(move |_: &TraceGlobalAction, cx| {
                    third.borrow_mut().push(3);
                    cx.propagate();
                });
            });
            cx.dispatch_action(&TraceGlobalAction);
        });
        assert_eq!(calls.take(), [2, 1]);

        let window = cx.add_window(|_, _| EmptyView);
        cx.dispatch_action(window.into(), TraceGlobalAction);
        assert_eq!(calls.take(), [3, 2]);
    }

    #[gpui::test]
    fn test_action_availability_includes_global_listeners(cx: &mut TestAppContext) {
        actions!(window_test, [GlobalListenerAction]);

        let window = cx.add_window(|_, cx| StandaloneModifierView {
            focus_handle: cx.focus_handle(),
            action_count: 0,
        });
        window
            .update(cx, |view, window, cx| window.focus(&view.focus_handle, cx))
            .expect("window exists");
        cx.run_until_parked();

        let assert_available = |expected: bool, cx: &mut TestAppContext| {
            window
                .update(cx, |view, window, cx| {
                    assert_eq!(
                        window.is_action_available(&GlobalListenerAction, cx),
                        expected
                    );
                    assert_eq!(
                        window.is_action_available_in(
                            &GlobalListenerAction,
                            &view.focus_handle,
                            cx
                        ),
                        expected
                    );
                })
                .expect("window exists");
        };
        assert_available(false, cx);

        let handled = Rc::new(Cell::new(0));
        cx.update(|cx| {
            let handled = handled.clone();
            cx.on_action(move |_: &GlobalListenerAction, _| handled.set(handled.get() + 1));
        });
        assert_available(true, cx);

        let unrendered_handle = cx.update(|cx| cx.focus_handle());
        window
            .update(cx, |_, window, cx| {
                assert!(!window.is_action_available_in(
                    &GlobalListenerAction,
                    &unrendered_handle,
                    cx
                ));
            })
            .expect("window exists");

        window
            .update(cx, |_, window, cx| {
                window.dispatch_action(Box::new(GlobalListenerAction), cx)
            })
            .expect("window exists");
        cx.run_until_parked();
        assert_eq!(handled.get(), 1);
    }

    #[gpui::test]
    fn test_standalone_modifier_sequence_timeout_and_recovery(cx: &mut TestAppContext) {
        use crate::{KeyBinding, Modifiers};

        cx.update(|cx| {
            cx.bind_keys([KeyBinding::new(
                "shift shift",
                StandaloneModifierAction,
                Some("StandaloneModifier"),
            )]);
        });
        let (view, mut cx) = cx.add_window_view(|window, cx| {
            let focus_handle = cx.focus_handle();
            window.focus(&focus_handle, cx);
            window.activate_window();
            StandaloneModifierView {
                focus_handle,
                action_count: 0,
            }
        });
        cx.run_until_parked();
        let shift = Modifiers {
            shift: true,
            ..Modifiers::default()
        };
        cx.simulate_modifiers_change(shift);
        cx.simulate_modifiers_change(Modifiers::default());
        cx.update(|window, _| {
            assert_eq!(
                window.pending_input_keystrokes(),
                Some([Keystroke::parse("shift").expect("valid keystroke")].as_slice())
            );
        });
        cx.advance_clock(Duration::from_secs(2));
        cx.run_until_parked();
        cx.update(|window, cx| {
            assert!(!window.has_pending_keystrokes());
            assert_eq!(view.read(cx).action_count, 0);
        });

        cx.simulate_modifiers_change(shift);
        cx.simulate_modifiers_change(Modifiers::default());
        cx.update(|window, cx| {
            assert!(window.has_pending_keystrokes());
            assert_eq!(view.read(cx).action_count, 0);
        });

        cx.simulate_modifiers_change(shift);
        cx.simulate_modifiers_change(Modifiers::default());
        cx.update(|window, cx| {
            assert!(!window.has_pending_keystrokes());
            assert_eq!(view.read(cx).action_count, 1);
        });
    }

    #[gpui::test]
    fn test_standalone_modifier_sequence_dispatches_before_timeout(cx: &mut TestAppContext) {
        use crate::{KeyBinding, Modifiers};

        cx.update(|cx| {
            cx.bind_keys([KeyBinding::new(
                "shift shift",
                StandaloneModifierAction,
                Some("StandaloneModifier"),
            )]);
        });
        let (view, mut cx) = cx.add_window_view(|window, cx| {
            let focus_handle = cx.focus_handle();
            window.focus(&focus_handle, cx);
            window.activate_window();
            StandaloneModifierView {
                focus_handle,
                action_count: 0,
            }
        });
        cx.run_until_parked();
        let shift = Modifiers {
            shift: true,
            ..Modifiers::default()
        };
        cx.simulate_modifiers_change(shift);
        cx.simulate_modifiers_change(Modifiers::default());
        cx.advance_clock(Duration::from_millis(500));
        cx.update(|window, cx| {
            assert!(window.has_pending_keystrokes());
            assert_eq!(view.read(cx).action_count, 0);
        });
        cx.simulate_modifiers_change(shift);
        cx.simulate_modifiers_change(Modifiers::default());
        cx.update(|window, cx| {
            assert!(!window.has_pending_keystrokes());
            assert_eq!(view.read(cx).action_count, 1);
        });
        cx.advance_clock(Duration::from_secs(2));
        cx.run_until_parked();
        cx.update(|window, cx| {
            assert!(!window.has_pending_keystrokes());
            assert_eq!(view.read(cx).action_count, 1);
        });
    }

    /// A page with a scroller of 40 rows of 50 px in 400 px: a list, or a div
    /// holding the same rows. Each row counts its clicks.
    enum FlingScroller {
        List(crate::ListState),
        Div(crate::ScrollHandle),
    }

    struct FlingPage {
        scroller: FlingScroller,
        clicks: Rc<Cell<usize>>,
        rows_block_mouse: bool,
    }

    impl Render for FlingPage {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let clicks = self.clicks.clone();
            let rows_block_mouse = self.rows_block_mouse;
            let row = move |ix: usize| {
                let clicks = clicks.clone();
                div()
                    .id(("row", ix))
                    .w(px(200.))
                    .h(px(50.))
                    .when(rows_block_mouse, |row| row.block_mouse_except_scroll())
                    .on_click(move |_, _, _| clicks.set(clicks.get() + 1))
            };
            match &self.scroller {
                FlingScroller::List(state) => {
                    crate::list(state.clone(), move |ix, _, _| row(ix).into_any_element())
                        .w(px(200.))
                        .h(px(400.))
                        .into_any_element()
                }
                FlingScroller::Div(handle) => div()
                    .id("scroller")
                    .overflow_y_scroll()
                    .track_scroll(handle)
                    .w(px(200.))
                    .h(px(400.))
                    .children((0..40).map(row))
                    .into_any_element(),
            }
        }
    }

    struct TapCounter {
        click_counts: Rc<RefCell<Vec<usize>>>,
    }

    impl Render for TapCounter {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let click_counts = self.click_counts.clone();
            div()
                .id("target")
                .size_full()
                .on_click(move |event, _, _| click_counts.borrow_mut().push(event.click_count()))
        }
    }

    fn fling_page(list: bool) -> (FlingPage, Rc<Cell<usize>>) {
        let clicks = Rc::new(Cell::new(0));
        let scroller = if list {
            FlingScroller::List(
                crate::ListState::new(40, crate::ListAlignment::Top, px(100.))
                    .with_uniform_item_height(px(50.)),
            )
        } else {
            FlingScroller::Div(crate::ScrollHandle::new())
        };
        let page = FlingPage {
            scroller,
            clicks: clicks.clone(),
            rows_block_mouse: false,
        };
        (page, clicks)
    }

    fn fling_window(
        cx: &mut TestAppContext,
        list: bool,
    ) -> (crate::WindowHandle<FlingPage>, Rc<Cell<usize>>) {
        let (page, clicks) = fling_page(list);
        (cx.add_window(|_, _| page), clicks)
    }

    /// One event of the test's finger at `y` on the page.
    fn fling_touch<T: 'static>(
        window: crate::WindowHandle<T>,
        cx: &mut TestAppContext,
        phase: TouchPhase,
        y: f32,
        sampled_at: std::time::Instant,
    ) {
        cx.update_window(window.into(), |_, window, cx| {
            window.dispatch_event(
                TouchEvent {
                    id: TouchId(1),
                    phase,
                    position: point(px(100.), px(y)),
                    predicted_position: None,
                    force: None,
                    timestamp: Some(sampled_at),
                }
                .to_platform_input(),
                cx,
            );
        })
        .unwrap();
    }

    /// A hard flick of about 2000 px/s, 100 px down or up the page, which leaves
    /// its momentum running.
    fn fling_flick<T: 'static>(window: crate::WindowHandle<T>, cx: &mut TestAppContext, up: bool) {
        let ys = if up {
            [300., 267., 234., 201., 200.]
        } else {
            [100., 133., 166., 199., 200.]
        };
        let start = cx.executor().now() - Duration::from_millis(80);
        let at = |ms| start + Duration::from_millis(ms);
        fling_touch(window, cx, TouchPhase::Started, ys[0], at(0));
        fling_touch(window, cx, TouchPhase::Moved, ys[1], at(16));
        fling_touch(window, cx, TouchPhase::Moved, ys[2], at(32));
        fling_touch(window, cx, TouchPhase::Moved, ys[3], at(48));
        fling_touch(window, cx, TouchPhase::Ended, ys[4], at(64));
        assert!(has_fling(window, cx), "the flick leaves a fling running");
    }

    fn has_fling<T: 'static>(window: crate::WindowHandle<T>, cx: &mut TestAppContext) -> bool {
        window
            .update(cx, |_, window, _| window.touch_gestures.has_momentum())
            .unwrap()
    }

    /// Steps the fling's curve to its `n`th 16 ms frame, as the frame loop does.
    fn fling_frame<T: 'static>(window: crate::WindowHandle<T>, cx: &mut TestAppContext, n: u32) {
        cx.update_window(window.into(), |_, window, cx| {
            let (started, _) = window.touch_gestures.momentum_curve().expect("a fling");
            window.tick_touch_momentum(started + Duration::from_millis(16) * n, cx);
        })
        .unwrap();
    }

    /// A touch down and up at `y` on the page, without movement.
    fn fling_tap<T: 'static>(window: crate::WindowHandle<T>, cx: &mut TestAppContext, y: f32) {
        let now = cx.executor().now();
        fling_touch(window, cx, TouchPhase::Started, y, now);
        fling_touch(window, cx, TouchPhase::Ended, y, now);
    }

    #[gpui::test]
    fn taps_a_second_apart_on_the_executor_clock_count_separately(cx: &mut TestAppContext) {
        let click_counts = Rc::new(RefCell::new(Vec::new()));
        let taps = cx.add_window({
            let click_counts = click_counts.clone();
            move |_, _| TapCounter { click_counts }
        });
        let touch = TouchId(1);
        for pause in [Duration::ZERO, Duration::from_secs(1)] {
            cx.advance_clock(pause);
            dispatch_touch(taps, cx, touch, TouchPhase::Started, 10.);
            dispatch_touch(taps, cx, touch, TouchPhase::Ended, 10.);
        }
        assert_eq!(*click_counts.borrow(), [1, 1]);
    }

    #[gpui::test]
    fn a_fling_follows_the_executor_clock(cx: &mut TestAppContext) {
        let (window, _) = fling_window(cx, false);
        fling_flick(window, cx, true);
        cx.advance_clock(Duration::from_secs(60));
        window
            .update(cx, |_, window, cx| window.run_next_frame_callbacks(cx))
            .unwrap();
        assert!(!has_fling(window, cx), "the fling is over after a minute");
    }

    /// A fling towards the end the content is already at moves nothing, so it
    /// ends after three of its steps, and a tap after it is a tap, not a catch.
    /// A fling whose steps move the content keeps its whole curve.
    #[gpui::test]
    fn a_fling_into_the_end_it_is_at_ends_and_the_next_tap_clicks(cx: &mut TestAppContext) {
        for list in [true, false] {
            let name = if list { "list" } else { "div" };

            // Down the page, towards the top it is at.
            let (window, clicks) = fling_window(cx, list);
            fling_flick(window, cx, false);
            fling_frame(window, cx, 1);
            fling_frame(window, cx, 2);
            assert!(
                has_fling(window, cx),
                "{name}: two steps that move nothing do not end it"
            );
            fling_frame(window, cx, 3);
            assert!(
                !has_fling(window, cx),
                "{name}: three steps that move nothing end it"
            );
            fling_tap(window, cx, 25.);
            assert_eq!(clicks.get(), 1, "{name}: a tap after the fling stopped");

            // Up the page: every step moves the content, so the fling runs on,
            // and a touch on it catches it rather than clicking.
            let (window, clicks) = fling_window(cx, list);
            fling_flick(window, cx, true);
            for n in 1..=10 {
                fling_frame(window, cx, n);
            }
            assert!(
                has_fling(window, cx),
                "{name}: steps that move content keep the fling"
            );
            fling_tap(window, cx, 25.);
            assert_eq!(
                clicks.get(),
                0,
                "{name}: a touch on a running fling catches it"
            );
        }
    }

    /// Only a touch on the content that a fling moves catches it, also if the rows block the
    /// pointer. A button below the scroller, or one in front of it, gets the tap.
    #[gpui::test]
    fn a_tap_beside_a_running_fling_clicks(cx: &mut TestAppContext) {
        struct Page {
            fling: Entity<FlingPage>,
            button_clicks: Rc<Cell<usize>>,
            is_covered: bool,
        }

        impl Render for Page {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let button = |name, y: f32| {
                    let clicks = self.button_clicks.clone();
                    div()
                        .id(name)
                        .absolute()
                        .top(px(y))
                        .w(px(200.))
                        .h(px(50.))
                        .on_click(move |_, _, _| clicks.set(clicks.get() + 1))
                };
                div()
                    .size_full()
                    .child(
                        div()
                            .relative()
                            .w(px(200.))
                            .h(px(400.))
                            .overflow_hidden()
                            .child(self.fling.clone())
                            .child(button("sibling", 100.).block_mouse_except_scroll()),
                    )
                    .child(crate::deferred(button("deferred", 150.).occlude()))
                    .child(button("covering", 350.).occlude())
                    .child(button("below", 400.))
                    .when(self.is_covered, |page| {
                        page.child(button("covering all", 0.).h(px(400.)).occlude())
                    })
            }
        }

        for (list, rows_block_mouse) in [(true, false), (true, true), (false, false), (false, true)]
        {
            let name = if list { "list" } else { "div" };
            for (y, is_covered, expected) in [
                (425., false, (1, 0)),
                (375., false, (1, 0)),
                (175., false, (1, 0)),
                (125., false, (1, 0)),
                (25., true, (1, 0)),
                (25., false, (0, 0)),
            ] {
                let button_clicks = Rc::new(Cell::new(0));
                let (mut page, row_clicks) = fling_page(list);
                page.rows_block_mouse = rows_block_mouse;
                let window = cx.add_window({
                    let button_clicks = button_clicks.clone();
                    move |_, cx| Page {
                        fling: cx.new(|_| page),
                        button_clicks,
                        is_covered: false,
                    }
                });
                fling_flick(window, cx, true);
                window
                    .update(cx, |page, _, cx| {
                        page.is_covered = is_covered;
                        cx.notify();
                    })
                    .unwrap();
                cx.run_until_parked_with_frame();
                fling_frame(window, cx, 1);
                assert!(has_fling(window, cx));
                fling_tap(window, cx, y);
                assert!(!has_fling(window, cx), "{name}: a touch stops the fling");
                assert_eq!(
                    (button_clicks.get(), row_clicks.get()),
                    expected,
                    "{name}: tap at {y}, covered: {is_covered}, rows block: {rows_block_mouse}"
                );
            }
        }
    }

    /// Where the bounds of the container change with its scroll position, a touch on a row
    /// still catches the fling.
    #[gpui::test]
    fn a_touch_catches_the_fling_under_a_shrinking_header(cx: &mut TestAppContext) {
        struct Page {
            scroll: crate::ScrollHandle,
            clicks: Rc<Cell<usize>>,
        }

        impl Render for Page {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let clicks = self.clicks.clone();
                div()
                    .w(px(200.))
                    .child(div().h(px(100.) + self.scroll.offset().y * 0.1))
                    .child(
                        div()
                            .id("scroller")
                            .h(px(400.))
                            .overflow_y_scroll()
                            .track_scroll(&self.scroll)
                            .child(
                                div()
                                    .id("content")
                                    .h(px(2000.))
                                    .on_click(move |_, _, _| clicks.set(clicks.get() + 1)),
                            ),
                    )
            }
        }

        let clicks = Rc::new(Cell::new(0));
        let window = cx.add_window({
            let clicks = clicks.clone();
            move |_, _| Page {
                scroll: crate::ScrollHandle::new(),
                clicks,
            }
        });
        fling_flick(window, cx, true);
        fling_frame(window, cx, 1);
        fling_tap(window, cx, 200.);
        assert!(!has_fling(window, cx));
        assert_eq!(clicks.get(), 0);
    }

    /// Content that a listener moves has no scroll container, so a touch on it still catches
    /// its fling, also in front of a container that was flung before.
    #[gpui::test]
    fn a_touch_catches_the_fling_of_content_that_a_listener_moves(cx: &mut TestAppContext) {
        #[derive(Default)]
        struct Page {
            shows_picture: bool,
            offset: Pixels,
            clicks: usize,
        }

        impl Render for Page {
            fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
                div()
                    .w(px(200.))
                    .h(px(400.))
                    .child(
                        div()
                            .id("scroller")
                            .size_full()
                            .overflow_y_scroll()
                            .child(div().h(px(2000.))),
                    )
                    .when(self.shows_picture, |page| {
                        let picture = div().id("picture").absolute().top_0().size_full();
                        page.child(
                            picture
                                .occlude()
                                .on_scroll(cx.listener(
                                    |this, event: &crate::ScrollEvent, window, cx| {
                                        this.offset += event
                                            .delta
                                            .pixel_delta(px(20.), window.viewport_size())
                                            .y;
                                        cx.notify();
                                    },
                                ))
                                .on_click(cx.listener(|this, _, _, _| this.clicks += 1)),
                        )
                    })
            }
        }

        let window = cx.add_window(|_, _| Page::default());
        for shows_picture in [false, true] {
            window
                .update(cx, |page, _, cx| {
                    page.shows_picture = shows_picture;
                    cx.notify();
                })
                .unwrap();
            cx.run_until_parked_with_frame();
            fling_flick(window, cx, true);
            fling_frame(window, cx, 1);
            assert!(has_fling(window, cx));
        }
        fling_tap(window, cx, 25.);
        window
            .update(cx, |page, _, _| {
                assert!(page.offset < px(-100.), "the listener moved the content");
                assert_eq!(page.clicks, 0);
            })
            .unwrap();
        assert!(!has_fling(window, cx));
    }

    #[gpui::test]
    fn touch_momentum_continues_when_scroll_listener_calls_refresh_windows(
        cx: &mut TestAppContext,
    ) {
        struct RefreshOnScroll {
            momentum_steps: Rc<Cell<usize>>,
        }

        impl Render for RefreshOnScroll {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let momentum_steps = self.momentum_steps.clone();
                div()
                    .id("refresh-on-scroll")
                    .w(px(200.))
                    .h(px(400.))
                    .on_scroll(move |event, _, cx| {
                        if event.touch_phase == TouchPhase::Moved {
                            momentum_steps.set(momentum_steps.get() + 1);
                        }
                        cx.refresh_windows();
                    })
            }
        }

        let momentum_steps = Rc::new(Cell::new(0));
        let window = cx.add_window({
            let momentum_steps = momentum_steps.clone();
            move |_, _| RefreshOnScroll { momentum_steps }
        });

        let start = std::time::Instant::now() - Duration::from_millis(80);
        let at = |ms| start + Duration::from_millis(ms);
        for (phase, y, ms) in [
            (TouchPhase::Started, 300., 0),
            (TouchPhase::Moved, 267., 16),
            (TouchPhase::Moved, 234., 32),
            (TouchPhase::Moved, 201., 48),
            (TouchPhase::Ended, 200., 64),
        ] {
            cx.update_window(window.into(), |_, window, cx| {
                window.dispatch_event(
                    TouchEvent {
                        id: TouchId(1),
                        phase,
                        position: point(px(100.), px(y)),
                        predicted_position: None,
                        force: None,
                        timestamp: Some(at(ms)),
                    }
                    .to_platform_input(),
                    cx,
                );
            })
            .unwrap();
        }
        assert!(
            window
                .update(cx, |_, window, _| window.touch_gestures.has_momentum())
                .unwrap(),
            "the flick leaves a fling running"
        );

        let steps_before_momentum = momentum_steps.get();
        for n in 1..=10 {
            cx.update_window(window.into(), |_, window, cx| {
                let Some((started, _)) = window.touch_gestures.momentum_curve() else {
                    return;
                };
                window.tick_touch_momentum(started + Duration::from_millis(16) * n, cx);
            })
            .unwrap();
        }

        let has_momentum = window
            .update(cx, |_, window, _| window.touch_gestures.has_momentum())
            .unwrap();
        assert_eq!(
            (has_momentum, momentum_steps.get() - steps_before_momentum),
            (true, 10),
            "refresh_windows in a scroll listener should keep touch momentum running across all 10 frames"
        );
    }

    fn dispatch_touch<T: 'static>(
        window: crate::WindowHandle<T>,
        cx: &mut TestAppContext,
        id: TouchId,
        phase: TouchPhase,
        x: f32,
    ) {
        window
            .update(cx, |_, window, cx| {
                window.dispatch_event(
                    TouchEvent {
                        id,
                        phase,
                        position: point(px(x), px(0.)),
                        predicted_position: None,
                        force: None,
                        timestamp: None,
                    }
                    .to_platform_input(),
                    cx,
                );
            })
            .unwrap();
    }

    struct CachedControl;

    impl Render for CachedControl {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div()
                .size_full()
                .bg(crate::rgb(0xff0000))
                .window_control_area(crate::WindowControlArea::Close)
        }
    }

    struct ControlRoot {
        hidden: bool,
        child: Entity<CachedControl>,
    }

    impl Render for ControlRoot {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div().when(self.hidden, |div| div.invisible()).child(
                self.child
                    .clone()
                    .cached(crate::StyleRefinement::default().size(px(100.))),
            )
        }
    }

    #[gpui::test]
    fn cached_view_replay_after_hidden_ancestor(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, cx| ControlRoot {
            hidden: false,
            child: cx.new(|_| CachedControl),
        });
        for hidden in [false, true, false] {
            window
                .update(cx, |root, _, cx| {
                    root.hidden = hidden;
                    cx.notify();
                })
                .unwrap();
            cx.update_window(window.into(), |_, window, cx| {
                window.draw(cx).clear(cx);
                assert_eq!(
                    window.rendered_frame.scene.quads.len(),
                    usize::from(!hidden)
                );
            })
            .unwrap();
        }
    }

    #[gpui::test]
    fn cached_view_replay_after_ancestor_stops_caching(cx: &mut TestAppContext) {
        struct Root {
            background: bool,
            cached: bool,
            parent: Entity<ControlRoot>,
        }

        impl Render for Root {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let root = div()
                    .size_full()
                    .when(self.background, |div| div.bg(crate::black()));
                if self.cached {
                    root.child(
                        self.parent
                            .clone()
                            .cached(crate::StyleRefinement::default().size_full()),
                    )
                } else {
                    root.child(self.parent.clone())
                }
            }
        }

        let window = cx.add_window(|_, cx| Root {
            background: true,
            cached: true,
            parent: cx.new(|cx| ControlRoot {
                hidden: false,
                child: cx.new(|_| CachedControl),
            }),
        });
        for (background, cached) in [(true, true), (false, true), (false, false)] {
            window
                .update(cx, |root, _, cx| {
                    root.background = background;
                    root.cached = cached;
                    cx.notify();
                })
                .unwrap();
            cx.update_window(window.into(), |_, window, cx| {
                window.draw(cx).clear(cx);
                assert_eq!(
                    window.rendered_frame.scene.quads.len(),
                    1 + usize::from(background)
                );
            })
            .unwrap();
        }
    }

    #[gpui::test]
    fn a_window_without_a_renderer_supports_no_backdrop_effects(cx: &mut TestAppContext) {
        let window = &mut cx.add_empty_window();
        window.update(|window, _| assert!(!window.supports_backdrop_effects()));
    }

    #[gpui::test]
    fn cached_view_replay_keeps_backdrop_effects(cx: &mut TestAppContext) {
        struct Glass {
            renders: usize,
        }

        impl Render for Glass {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                self.renders += 1;
                crate::canvas(
                    |_, _, _| {},
                    |_, _, window, _| {
                        window.paint_backdrop_effect(std::rc::Rc::new(
                            crate::test_effects::inversion([0., 0., 20., 20.], [100, 100]),
                        ));
                    },
                )
                .size_full()
            }
        }

        struct Root(Entity<Glass>);

        impl Render for Root {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div().size_full().child(
                    self.0
                        .clone()
                        .cached(crate::StyleRefinement::default().size(px(100.))),
                )
            }
        }

        let glass = cx.new(|_| Glass { renders: 0 });
        let window = cx.add_window(|_, _| Root(glass.clone()));
        for _ in 0..2 {
            window.update(cx, |_, _, cx| cx.notify()).unwrap();
            cx.update_window(window.into(), |_, window, cx| {
                window.draw(cx).clear(cx);
                let customs = &window.rendered_frame.scene.customs;
                assert_eq!(customs.len(), 1);
                assert!(customs[0].effect().is_some() && customs[0].reads_target);
            })
            .unwrap();
        }
        assert_eq!(glass.read_with(cx, |glass, _| glass.renders), 1);
    }

    #[gpui::test]
    fn a_cached_view_shown_twice_paints_and_handles_events_once_per_place(cx: &mut TestAppContext) {
        let clicks = Rc::new(Cell::new(0));
        let (_, mut cx) = cx.add_window_view({
            let clicks = clicks.clone();
            move |_, cx| {
                let button = fn_view(cx, move |_, _| {
                    let clicks = clicks.clone();
                    div()
                        .size_full()
                        .bg(crate::red())
                        .on_mouse_down(crate::MouseButton::Left, move |_, _, _| {
                            clicks.set(clicks.get() + 1)
                        })
                        .into_any_element()
                });
                FnView(Box::new(move |_, _| {
                    div()
                        .child(div().opacity(0.5).child(cached_box(&button, 100.)))
                        .child(div().opacity(0.25).child(cached_box(&button, 100.)))
                        .into_any_element()
                }))
            }
        });
        let cx = &mut cx;

        for frame in 0..2 {
            let painted = cx.update(|window, cx| {
                window.draw(cx).clear(cx);
                let quads = &window.rendered_frame.scene.quads;
                quads
                    .iter()
                    .map(|quad| {
                        (
                            quad.bounds.origin.y.0 / window.scale_factor(),
                            quad.background,
                        )
                    })
                    .collect::<Vec<_>>()
            });
            assert_eq!(
                painted,
                [
                    (0., crate::red().opacity(0.5).into()),
                    (100., crate::red().opacity(0.25).into()),
                ],
                "frame {frame}"
            );
            for y in [50., 150.] {
                clicks.set(0);
                let at = point(px(50.), px(y));
                cx.simulate_mouse_down(at, crate::MouseButton::Left, crate::Modifiers::default());
                cx.simulate_mouse_up(at, crate::MouseButton::Left, crate::Modifiers::default());
                assert_eq!(clicks.get(), 1, "a click at {y} in frame {frame}");
            }
        }
    }

    #[gpui::test]
    fn cached_view_replay_after_prepaint_retry(cx: &mut TestAppContext) {
        struct RetryRoot(Entity<CachedControl>);

        impl Render for RetryRoot {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let child = self.0.clone();
                canvas(
                    move |bounds, window, cx| {
                        let mut prepaint = |window: &mut Window| {
                            let mut element = child
                                .clone()
                                .cached(crate::StyleRefinement::default().size(px(100.)))
                                .into_any_element();
                            element.prepaint_as_root(bounds.origin, bounds.size.into(), window, cx);
                            element
                        };
                        let _ = window.transact(|window| {
                            prepaint(window);
                            Err::<(), _>(())
                        });
                        prepaint(window)
                    },
                    |_, mut element, window, cx| element.paint(window, cx),
                )
                .size_full()
            }
        }

        let window = cx.add_window(|_, cx| RetryRoot(cx.new(|_| CachedControl)));
        cx.update_window(window.into(), |_, window, cx| {
            for _ in 0..2 {
                window.draw(cx).clear(cx);
                assert_eq!(window.rendered_frame.scene.quads.len(), 1);
                assert_eq!(window.rendered_frame.window_control_hitboxes.len(), 1);
            }
        })
        .unwrap();
    }

    #[gpui::test]
    fn cached_deferred_draw_follows_inherited_opacity(cx: &mut TestAppContext) {
        let mounted = Rc::new(Cell::new(false));
        let (root, mut cx) = cx.add_window_view({
            let mounted = mounted.clone();
            move |_, cx| {
                let child = fn_view(cx, |_, _| {
                    crate::deferred(div().size_full().bg(crate::red())).into_any_element()
                });
                FnView(Box::new(move |_, _| {
                    if !mounted.get() {
                        return div().into_any_element();
                    }
                    div()
                        .id("panel")
                        .size(px(100.))
                        .opacity(0.25)
                        .hover(|style| style.opacity(1.))
                        .child(cached_box(&child, 100.))
                        .into_any_element()
                }))
            }
        });
        let cx = &mut cx;
        cx.simulate_mouse_move(point(px(10.), px(10.)), None, crate::Modifiers::default());
        mounted.set(true);
        root.update(cx, |_, cx| cx.notify());
        cx.run_until_parked();

        cx.simulate_mouse_move(point(px(11.), px(10.)), None, crate::Modifiers::default());
        cx.run_frame();
        assert_eq!(
            cx.update(|window, _| window.rendered_frame.scene.quads[0].background),
            crate::red().into()
        );
    }

    #[gpui::test]
    fn cached_view_follows_inherited_opacity(cx: &mut TestAppContext) {
        struct Child {
            renders: usize,
        }

        impl Render for Child {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                self.renders += 1;
                div().size_full().bg(crate::rgb(0xff0000))
            }
        }

        struct Root {
            opacity: f32,
            width: Pixels,
            child: crate::Entity<Child>,
        }

        impl Render for Root {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div()
                    .w(self.width)
                    .h(px(200.))
                    .opacity(self.opacity)
                    .hover(|style| style.opacity(1.))
                    .child(
                        self.child
                            .clone()
                            .cached(crate::StyleRefinement::default().size(px(100.))),
                    )
            }
        }

        /// Updates the root, draws until no more frames are requested, and returns the
        /// child's painted alpha and how many times it has rendered.
        fn update_and_draw(
            window: crate::WindowHandle<Root>,
            child: &crate::Entity<Child>,
            cx: &mut TestAppContext,
            update: impl FnOnce(&mut Root, &mut Window, &mut Context<Root>),
        ) -> (f32, usize) {
            window
                .update(cx, |root, window, cx| {
                    update(root, window, cx);
                    cx.notify();
                })
                .expect("update root");
            for _ in 0..3 {
                let (alpha, renders, requested_frames) = cx
                    .update_window(window.into(), |_, window, cx| {
                        window.draw(cx).clear(cx);
                        let quads = &window.rendered_frame.scene.quads;
                        assert_eq!(quads.len(), 1);
                        let alpha = quads.first().expect("child quad").background.solid.a;
                        (
                            alpha,
                            child.read(cx).renders,
                            window.run_next_frame_callbacks(cx),
                        )
                    })
                    .expect("draw window");
                if requested_frames == 0 {
                    return (alpha, renders);
                }
            }
            panic!("cached child kept requesting frames");
        }

        let child = cx.new(|_| Child { renders: 0 });
        let window = cx.add_window(|_, _| Root {
            opacity: 1.,
            width: px(200.),
            child: child.clone(),
        });
        let outside = point(px(500.), px(500.));
        let inside = point(px(50.), px(50.));
        let beside = point(px(250.), px(50.));

        // Changing the wrapper's opacity redraws the child; unchanged opacity reuses it.
        let move_outside = |_: &mut Root, window: &mut Window, cx: &mut Context<Root>| {
            window.dispatch_mouse_move(outside, cx)
        };
        assert_eq!(update_and_draw(window, &child, cx, move_outside), (1., 1));
        assert_eq!(update_and_draw(window, &child, cx, |_, _, _| {}), (1., 1));
        let fade = |root: &mut Root, _: &mut Window, _: &mut Context<Root>| root.opacity = 0.5;
        assert_eq!(update_and_draw(window, &child, cx, fade), (0.5, 2));
        assert_eq!(update_and_draw(window, &child, cx, |_, _, _| {}), (0.5, 2));

        // Hover opacity applies when the mouse enters and leaves.
        let move_inside = |_: &mut Root, window: &mut Window, cx: &mut Context<Root>| {
            window.dispatch_mouse_move(inside, cx)
        };
        assert_eq!(update_and_draw(window, &child, cx, move_inside).0, 1.);
        let move_beside = |_: &mut Root, window: &mut Window, cx: &mut Context<Root>| {
            window.dispatch_mouse_move(beside, cx)
        };
        assert_eq!(update_and_draw(window, &child, cx, move_beside).0, 0.5);

        // Widening the wrapper puts it under a still mouse, so only paint's hit test sees
        // the hover.
        let widen = |root: &mut Root, _: &mut Window, _: &mut Context<Root>| root.width = px(300.);
        assert_eq!(update_and_draw(window, &child, cx, widen).0, 1.);
    }

    #[gpui::test]
    fn window_control_in_front_wins_over_the_drag_area_behind_it(cx: &mut TestAppContext) {
        use crate::WindowControlArea;

        struct TitleBar;

        impl Render for TitleBar {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div()
                    .w(px(200.))
                    .h(px(32.))
                    .window_control_area(WindowControlArea::Drag)
                    .child(
                        div()
                            .size(px(32.))
                            .window_control_area(WindowControlArea::Close),
                    )
            }
        }

        let window = cx.add_window(|_, _| TitleBar);
        let platform_window = cx.platform().expect_window(window.into());
        for (position, expected) in [
            (point(px(16.), px(16.)), WindowControlArea::Close),
            (point(px(100.), px(16.)), WindowControlArea::Drag),
        ] {
            platform_window.place_pointer(position);
            assert_eq!(
                platform_window.simulate_window_control_hit_test(),
                Some(expected)
            );
        }
    }

    #[gpui::test]
    fn window_controls_behind_a_blocking_overlay_are_not_hit(cx: &mut TestAppContext) {
        use crate::WindowControlArea;

        struct TitleBar;

        impl Render for TitleBar {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div()
                    .size_full()
                    .child(
                        div()
                            .w(px(200.))
                            .h(px(32.))
                            .window_control_area(WindowControlArea::Drag)
                            .child(
                                div()
                                    .size(px(32.))
                                    .window_control_area(WindowControlArea::Close),
                            ),
                    )
                    .child(
                        div()
                            .absolute()
                            .top_0()
                            .left_0()
                            .w(px(120.))
                            .h(px(32.))
                            .block_mouse_except_scroll(),
                    )
                    .child(
                        div()
                            .absolute()
                            .top_0()
                            .left(px(168.))
                            .size(px(32.))
                            .window_control_area(WindowControlArea::Min)
                            .block_mouse_except_scroll(),
                    )
            }
        }

        let window = cx.add_window(|_, _| TitleBar);
        let platform_window = cx.platform().expect_window(window.into());
        for (position, expected) in [
            (point(px(16.), px(16.)), None),
            (point(px(60.), px(16.)), None),
            (point(px(140.), px(16.)), Some(WindowControlArea::Drag)),
            (point(px(180.), px(16.)), Some(WindowControlArea::Min)),
        ] {
            platform_window.simulate_input(PlatformInput::MouseMove(MouseMoveEvent {
                position,
                pressed_button: None,
                modifiers: Default::default(),
            }));
            assert_eq!(
                platform_window.simulate_window_control_hit_test(),
                expected,
                "at {position:?}"
            );
        }
    }

    #[gpui::test]
    fn cached_view_preserves_window_control_hitboxes(cx: &mut TestAppContext) {
        use crate::{StyleRefinement, WindowControlArea};

        #[derive(Default)]
        struct CloseButton {
            renders: usize,
        }

        impl Render for CloseButton {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                self.renders += 1;
                div()
                    .size_full()
                    .window_control_area(WindowControlArea::Close)
            }
        }

        struct Root {
            button: Entity<CloseButton>,
        }

        impl Render for Root {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div().size_full().child(
                    self.button
                        .clone()
                        .cached(StyleRefinement::default().size(px(32.))),
                )
            }
        }

        let button = cx.new(|_| CloseButton::default());
        let window = cx.add_window(|_, _| Root {
            button: button.clone(),
        });
        let platform_window = cx.platform().expect_window(window.into());
        platform_window.simulate_input(PlatformInput::MouseMove(MouseMoveEvent {
            position: point(px(16.), px(16.)),
            pressed_button: None,
            modifiers: Default::default(),
        }));
        assert_eq!(
            platform_window.simulate_window_control_hit_test(),
            Some(WindowControlArea::Close),
            "the initial paint registers the close button"
        );
        // Entering the window redraws it without the cache.
        cx.run_frame();
        let initial_renders = button.read_with(cx, |button, _| button.renders);

        // Redraw the root without invalidating the cached button. Repeat to
        // check that the hitbox is available to the following frame too.
        for _ in 0..2 {
            window
                .update(cx, |_, _, cx| cx.notify())
                .expect("invalidate the root");
            cx.update_window(window.into(), |_, window, cx| {
                window.draw(cx).clear(cx);
                assert_eq!(
                    button.read(cx).renders,
                    initial_renders,
                    "the close button is reused"
                );
            })
            .expect("redraw the window");
            assert_eq!(
                platform_window.simulate_window_control_hit_test(),
                Some(WindowControlArea::Close),
                "reusing the paint preserves the close button"
            );
        }
    }

    #[gpui::test]
    fn changing_the_rem_size_redraws_an_idle_window(cx: &mut TestAppContext) {
        let renders = Rc::new(Cell::new(0));
        let (_, mut cx) = cx.add_window_view({
            let renders = renders.clone();
            move |_, _| {
                FnView(Box::new(move |_, _| {
                    renders.set(renders.get() + 1);
                    div()
                        .w(crate::rems(2.))
                        .h(px(10.))
                        .bg(crate::rgb(0xff0000))
                        .into_any_element()
                }))
            }
        });
        let cx = &mut cx;
        cx.run_until_parked();
        let initial = renders.get();

        for _ in 0..2 {
            // Nothing is notified, so only the setter can ask for a frame.
            cx.update(|window, _| window.set_rem_size(px(20.)));
            cx.run_until_parked_with_frame();
            assert_eq!(renders.get(), initial + 1);
        }
        cx.update(|window, _| {
            let quad = window.rendered_frame.scene.quads[0];
            assert_eq!(quad.bounds.size.width.0 / window.scale_factor(), 40.);
        });
    }

    #[gpui::test]
    fn cached_view_follows_rem_size(cx: &mut TestAppContext) {
        struct Child;

        impl Render for Child {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div().w(crate::rems(2.)).h(px(10.)).bg(crate::rgb(0xff0000))
            }
        }

        struct Root {
            child: crate::Entity<Child>,
        }

        impl Render for Root {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div().size(px(200.)).child(
                    self.child
                        .clone()
                        .cached(crate::StyleRefinement::default().size(px(100.))),
                )
            }
        }

        fn child_width(
            window: crate::WindowHandle<Root>,
            cx: &mut TestAppContext,
            update: impl FnOnce(&mut Window),
        ) -> Pixels {
            window
                .update(cx, |_, window, cx| {
                    update(window);
                    cx.notify();
                })
                .expect("update root");
            cx.update_window(window.into(), |_, window, cx| {
                window.draw(cx).clear(cx);
                let quads = &window.rendered_frame.scene.quads;
                assert_eq!(quads.len(), 1);
                px(quads.first().expect("child quad").bounds.size.width.0 / window.scale_factor())
            })
            .expect("draw window")
        }

        let child = cx.new(|_| Child);
        let window = cx.add_window(|_, _| Root { child });

        assert_eq!(
            child_width(window, cx, |window| window.set_rem_size(px(16.))),
            px(32.)
        );
        // Only the root is notified, so the cached child is redrawn only if the rem
        // size is part of its reuse key.
        assert_eq!(
            child_width(window, cx, |window| window.set_rem_size(px(20.))),
            px(40.)
        );
    }

    #[gpui::test]
    fn cached_view_follows_added_fonts(cx: &mut TestAppContext) {
        let renders = Rc::new(Cell::new(0));
        let (root, mut cx) = cx.add_window_view({
            let renders = renders.clone();
            move |_, cx| {
                let child = fn_view(cx, move |_, _| {
                    renders.set(renders.get() + 1);
                    div().size_full().child("text").into_any_element()
                });
                FnView(Box::new(move |_, _| cached_box(&child, 40.)))
            }
        });
        let cx = &mut cx;
        // Notifies the root, so the child is drawn again only if it can't be reused.
        let draw = |cx: &mut crate::VisualTestContext| {
            root.update(cx, |_, cx| cx.notify());
            cx.run_until_parked();
            renders.get()
        };
        let initial = draw(cx);
        assert_eq!(draw(cx), initial);

        cx.update(|_, cx| cx.text_system().add_fonts(Vec::new()))
            .unwrap();
        cx.run_frame();
        assert_eq!(draw(cx), initial + 1);
        assert_eq!(draw(cx), initial + 1);
    }

    #[gpui::test]
    fn cached_view_follows_the_text_rendering_mode(cx: &mut TestAppContext) {
        let renders = Rc::new(Cell::new(0));
        let (root, mut cx) = cx.add_window_view({
            let renders = renders.clone();
            move |_, cx| {
                let child = fn_view(cx, move |_, _| {
                    renders.set(renders.get() + 1);
                    div().size_full().child("text").into_any_element()
                });
                FnView(Box::new(move |_, _| cached_box(&child, 40.)))
            }
        });
        let cx = &mut cx;
        let handle = cx.update(|window, _| window.window_handle());
        cx.platform()
            .expect_window(handle)
            .simulate_subpixel_rendering_support(true);
        // Notifies the root, so the child is drawn again only if it can't be reused.
        let draw = |cx: &mut crate::VisualTestContext| {
            root.update(cx, |_, cx| cx.notify());
            cx.run_until_parked_with_frame();
            renders.get()
        };
        let initial = draw(cx);
        assert_eq!(draw(cx), initial);

        cx.update(|window, _| {
            window.set_background_appearance(crate::WindowBackgroundAppearance::Transparent);
        });
        assert_eq!(draw(cx), initial + 1);
        assert_eq!(draw(cx), initial + 1);

        cx.update(|_, cx| cx.set_text_rendering_mode(crate::TextRenderingMode::Grayscale));
        assert_eq!(draw(cx), initial + 2);
        assert_eq!(draw(cx), initial + 2);
    }

    #[gpui::test]
    fn changing_the_text_rendering_mode_redraws_an_idle_window(cx: &mut TestAppContext) {
        let renders = Rc::new(Cell::new(0));
        let (_, mut cx) = cx.add_window_view({
            let renders = renders.clone();
            move |_, _| {
                FnView(Box::new(move |_, _| {
                    renders.set(renders.get() + 1);
                    div().child("text").into_any_element()
                }))
            }
        });
        let cx = &mut cx;
        cx.run_until_parked();
        let initial = renders.get();

        for _ in 0..2 {
            // Nothing is notified, so only the setter can ask for a frame.
            cx.update(|_, cx| cx.set_text_rendering_mode(crate::TextRenderingMode::Grayscale));
            cx.run_until_parked_with_frame();
            assert_eq!(renders.get(), initial + 1);
        }
    }

    #[gpui::test]
    fn changing_the_background_appearance_redraws_subpixel_text(cx: &mut TestAppContext) {
        use crate::WindowBackgroundAppearance::{Opaque, Transparent};

        let renders = Rc::new(Cell::new(0));
        let background = Rc::new(Cell::new(None));
        let (_, mut cx) = cx.add_window_view({
            let (renders, background) = (renders.clone(), background.clone());
            move |_, _| {
                FnView(Box::new(move |window, _| {
                    renders.set(renders.get() + 1);
                    if let Some(background) = background.get() {
                        window.set_background_appearance(background);
                    }
                    div().child("text").into_any_element()
                }))
            }
        });
        let cx = &mut cx;
        cx.platform_window()
            .simulate_subpixel_rendering_support(true);
        cx.update(|window, _| window.refresh());
        let initial = renders.get();

        // Nothing is notified, so only the setter can ask for a frame.
        for _ in 0..2 {
            cx.update(|window, _| window.set_background_appearance(Transparent));
            cx.run_frame();
            assert_eq!(renders.get(), initial + 1);
        }

        // A view that changes the appearance has text from before the change in its frame.
        background.set(Some(Opaque));
        cx.update(|window, _| window.refresh());
        cx.run_frame();
        for _ in 0..2 {
            // Tests have no frame loop: the next update draws whatever is still dirty.
            cx.update(|_, _| {});
            cx.run_frame();
            assert_eq!(renders.get(), initial + 3);
        }
    }

    #[gpui::test]
    fn test_drag_cursor_applies_before_next_paint(cx: &mut TestAppContext) {
        struct ResizeHandle;

        impl Render for ResizeHandle {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div().size_full().cursor_text().child(
                    div()
                        .id("resize-handle")
                        .w(px(4.))
                        .h_full()
                        .cursor_col_resize()
                        .on_drag((), |_, _, _, cx| cx.new(|_| Empty)),
                )
            }
        }

        let window = cx.add_window(|_, _| ResizeHandle);
        let handle_position = point(px(1.), px(10.));
        let drag_position = point(px(20.), px(10.));
        let cursor_observer = cx.clone();
        cx.platform()
            .expect_window(window.into())
            .simulate_input(PlatformInput::MouseMove(MouseMoveEvent {
                position: handle_position,
                ..Default::default()
            }));

        let update_result = cx.update_window(window.into(), |_, window, cx| {
            window.active.set(true);
            window.draw(cx).clear(cx);
            window.dispatch_event(
                MouseMoveEvent {
                    position: handle_position,
                    ..Default::default()
                }
                .to_platform_input(),
                cx,
            );
            window.dispatch_event(
                MouseDownEvent {
                    position: handle_position,
                    button: MouseButton::Left,
                    ..Default::default()
                }
                .to_platform_input(),
                cx,
            );
            window.dispatch_event(
                MouseMoveEvent {
                    position: drag_position,
                    pressed_button: Some(MouseButton::Left),
                    ..Default::default()
                }
                .to_platform_input(),
                cx,
            );
            assert!(cx.has_active_drag());
            // Asserted here because leaving this update flushes effects, which paints a frame.
            assert_eq!(
                cursor_observer.platform().cursor_style(),
                CursorStyle::ResizeColumn
            );

            window.draw(cx).clear(cx);
            window.dispatch_event(
                MouseUpEvent {
                    position: drag_position,
                    button: MouseButton::Left,
                    ..Default::default()
                }
                .to_platform_input(),
                cx,
            );
            window.draw(cx).clear(cx);
        });
        assert!(
            update_result.is_ok(),
            "failed to run drag: {update_result:?}"
        );
        assert_eq!(
            cursor_observer.platform().cursor_style(),
            CursorStyle::IBeam
        );
    }

    struct FnView(Box<dyn FnMut(&mut Window, &mut Context<Self>) -> crate::AnyElement>);

    impl crate::Render for FnView {
        fn render(
            &mut self,
            window: &mut Window,
            cx: &mut Context<Self>,
        ) -> impl crate::IntoElement {
            (self.0)(window, cx)
        }
    }

    fn fn_view(
        cx: &mut crate::App,
        f: impl FnMut(&mut Window, &mut Context<FnView>) -> crate::AnyElement + 'static,
    ) -> crate::Entity<FnView> {
        cx.new(|_| FnView(Box::new(f)))
    }

    fn cached_box<V: crate::Render>(view: &crate::Entity<V>, px_size: f32) -> crate::AnyElement {
        view.clone()
            .cached(crate::StyleRefinement::default().size(px(px_size)))
            .into_any_element()
    }

    #[gpui::test]
    fn overlapping_hitboxes_respect_hover_and_scroll_boundaries(cx: &mut TestAppContext) {
        use crate::HitboxBehavior::{BlockMouse, BlockMouseExceptScroll, Normal};

        const HITBOX_COUNT: usize = 320;
        const BLOCK_MOUSE: usize = 16;
        const BLOCK_MOUSE_EXCEPT_SCROLL: usize = 129;

        let hitboxes = Rc::new(RefCell::new(Vec::new()));
        let (_, mut cx) = cx.add_window_view({
            let hitboxes = hitboxes.clone();
            move |_, _| {
                FnView(Box::new(move |_, _| {
                    let hitboxes = hitboxes.clone();
                    canvas(
                        move |bounds, window, _| {
                            *hitboxes.borrow_mut() = (0..HITBOX_COUNT)
                                .map(|index| {
                                    let behavior = match index {
                                        BLOCK_MOUSE => BlockMouse,
                                        BLOCK_MOUSE_EXCEPT_SCROLL => BlockMouseExceptScroll,
                                        _ => Normal,
                                    };
                                    let mut bounds = bounds;
                                    if index % 2 == 1 {
                                        bounds.size.width = px(10.);
                                    }
                                    window.insert_hitbox(bounds, behavior)
                                })
                                .collect();
                        },
                        |_, _, _, _| {},
                    )
                    .size(px(20.))
                    .into_any_element()
                }))
            }
        });
        let cx = &mut cx;

        for (x, query_x) in [(5., 15.), (15., 25.), (25., 5.), (5., 15.)] {
            cx.simulate_mouse_move(point(px(x), px(10.)), None, Default::default());
            cx.update(|window, _| {
                let hitboxes = hitboxes.borrow();
                assert_eq!(hitboxes.len(), HITBOX_COUNT);
                let query = point(px(query_x), px(10.));
                let hits = window.rendered_frame.hit_test(query);
                let hovered = &hits.ids[..hits.hover_hitbox_count];
                let hover_start = if x < 10. {
                    BLOCK_MOUSE_EXCEPT_SCROLL
                } else {
                    BLOCK_MOUSE
                };
                for (index, hitbox) in hitboxes.iter().enumerate() {
                    assert_eq!(
                        hitbox.is_hovered_at(query, window),
                        hovered.contains(&hitbox.id),
                        "hitbox {index}: наведение в точке {query:?}"
                    );
                    let inside = x < 10. || (x < 20. && index % 2 == 0);
                    assert_eq!(
                        hitbox.is_hovered(window),
                        inside && index >= hover_start,
                        "hitbox {index}: наведение при x={x}"
                    );
                    assert_eq!(
                        hitbox.should_handle_scroll(window),
                        inside && index >= BLOCK_MOUSE,
                        "hitbox {index}: прокрутка при x={x}"
                    );
                }
            });
        }
    }

    /// Mimics `List` rolling back a first prepaint pass via `Window::transact`
    /// and retrying with an optional second element.
    struct TransactRollbackElement {
        attempt: Option<crate::AnyElement>,
        retry: Option<crate::AnyElement>,
    }

    impl crate::Element for TransactRollbackElement {
        type RequestLayoutState = ();
        type PrepaintState = Option<crate::AnyElement>;
        fn id(&self) -> Option<crate::ElementId> {
            None
        }
        fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
            None
        }
        fn request_layout(
            &mut self,
            _: Option<&crate::GlobalElementId>,
            _: Option<&crate::InspectorElementId>,
            window: &mut Window,
            cx: &mut crate::App,
        ) -> (crate::LayoutId, ()) {
            (window.request_layout(crate::Style::default(), [], cx), ())
        }
        fn prepaint(
            &mut self,
            _: Option<&crate::GlobalElementId>,
            _: Option<&crate::InspectorElementId>,
            bounds: Bounds<Pixels>,
            _: &mut (),
            window: &mut Window,
            cx: &mut crate::App,
        ) -> Option<crate::AnyElement> {
            if let Some(mut attempt) = self.attempt.take() {
                let _: Result<(), ()> = window.transact(|window| {
                    attempt.layout_as_root(crate::AvailableSpace::min_size(), window, cx);
                    attempt.prepaint_at(bounds.origin, window, cx);
                    Err(())
                });
            }
            self.retry.take().map(|mut retry| {
                retry.layout_as_root(crate::AvailableSpace::min_size(), window, cx);
                retry.prepaint_at(bounds.origin, window, cx);
                retry
            })
        }
        fn paint(
            &mut self,
            _: Option<&crate::GlobalElementId>,
            _: Option<&crate::InspectorElementId>,
            _: Bounds<Pixels>,
            _: &mut (),
            child: &mut Option<crate::AnyElement>,
            window: &mut Window,
            cx: &mut crate::App,
        ) {
            if let Some(child) = child.as_mut() {
                child.paint(window, cx);
            }
        }
    }

    #[test]
    fn shadows_end_where_they_no_longer_change_a_pixel() {
        assert_eq!(super::visible_blur_reach(0.), 0.);
        let reaches = [0.01, 0.05, 0.15, 0.5, 1.].map(super::visible_blur_reach);
        assert!(reaches.is_sorted(), "{reaches:?}");
        for (alpha, reach) in [0.01, 0.05, 0.15, 0.5].into_iter().zip(reaches) {
            // The tail of a normal distribution, integrated numerically.
            let tail: f32 = (0..6000)
                .map(|step| reach + (step as f32 + 0.5) * 0.001)
                .map(|x| 0.001 * (-0.5 * x * x).exp() / std::f32::consts::TAU.sqrt())
                .sum();
            assert!(alpha * tail * 255. < 0.5, "{alpha} {reach} {tail}");
        }
    }

    #[gpui::test]
    fn cached_view_survives_transact_rollback(cx: &mut TestAppContext) {
        let renders = Rc::new(Cell::new(0));
        let rollback = Rc::new(Cell::new(false));
        let keep = Rc::new(Cell::new(true));
        let (root, ref mut cx) = cx.add_window_view({
            let (renders, rollback, keep) = (renders.clone(), rollback.clone(), keep.clone());
            move |_, cx| {
                let leaf = fn_view(cx, move |_, _| {
                    renders.set(renders.get() + 1);
                    div()
                        .size(px(40.))
                        .bg(crate::red())
                        .child("leaf")
                        .into_any_element()
                });
                FnView(Box::new(move |_, _| {
                    TransactRollbackElement {
                        attempt: rollback.get().then(|| cached_box(&leaf, 40.)),
                        retry: keep.get().then(|| cached_box(&leaf, 40.)),
                    }
                    .into_any_element()
                }))
            }
        });
        cx.run_frame();
        assert_eq!(renders.get(), 1);
        cx.update(|window, _| {
            assert_eq!(window.rendered_frame.scene.quads.len(), 1);
            let _ = window.rendered_frame.oracle_snapshot();
        });

        // Roll back a pass that reused `leaf`, then re-attach it on retry (must reuse without re-rendering).
        rollback.set(true);
        root.update(cx, |_, cx| cx.notify());
        cx.run_frame();
        assert_eq!(renders.get(), 1);
        cx.update(|window, _| {
            assert_eq!(window.rendered_frame.scene.quads.len(), 1);
            let _ = window.rendered_frame.oracle_snapshot();
        });

        // Another reuse frame must not panic with stale LineLayoutIndex ranges.
        rollback.set(false);
        root.update(cx, |_, cx| cx.notify());
        cx.run_frame();
        assert_eq!(renders.get(), 1);
        cx.update(|window, _| {
            assert_eq!(window.rendered_frame.scene.quads.len(), 1);
            let _ = window.rendered_frame.oracle_snapshot();
        });

        // Roll back a pass that reused `leaf` and omit it on retry: record and dispatch nodes sweep cleanly.
        rollback.set(true);
        keep.set(false);
        root.update(cx, |_, cx| cx.notify());
        cx.run_frame();
        cx.update(|window, _| {
            assert_eq!(window.rendered_frame.scene.quads.len(), 0);
            let _ = window.rendered_frame.oracle_snapshot();
        });
    }

    /// Two sliders in the way an application draws them, each `50px` high. The upper one can be
    /// told to take the pointer from the other while it's drawn.
    #[derive(Default)]
    struct Sliders {
        values: [Pixels; 2],
        named: bool,
        unnamed: bool,
        take_over: bool,
    }

    impl Render for Sliders {
        fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
            let area = || {
                canvas(
                    |bounds, window, _| window.insert_hitbox(bounds, crate::HitboxBehavior::Normal),
                    |_, _, _, _| {},
                )
                .size(px(50.))
            };
            div()
                .children([0, 1].map(|index| {
                    let sliders = cx.weak_entity();
                    let take_over = self.take_over && index == 0;
                    canvas(
                        move |bounds, window, _| {
                            let hitbox =
                                window.insert_hitbox(bounds, crate::HitboxBehavior::Normal);
                            if take_over {
                                window.capture_pointer(hitbox.id);
                            }
                            hitbox
                        },
                        move |_, hitbox, window, _| {
                            let pressed = hitbox.id;
                            window.on_mouse_event(move |_: &MouseDownEvent, phase, window, _| {
                                if phase.bubble() && pressed.is_hovered(window) {
                                    window.capture_pointer(pressed);
                                }
                            });
                            window.on_mouse_event(
                                move |event: &crate::MouseMoveEvent, phase, window, cx| {
                                    if phase.bubble()
                                        && event.dragging()
                                        && hitbox.is_hovered(window)
                                    {
                                        sliders
                                            .update(cx, |sliders, cx| {
                                                sliders.values[index] = event.position.x;
                                                cx.notify();
                                            })
                                            .unwrap();
                                    }
                                },
                            );
                        },
                    )
                    .size(px(50.))
                }))
                .when(self.named, |this| {
                    this.child(div().id("named").child(area()))
                })
                .when(self.unnamed, |this| this.child(area()))
        }
    }

    #[gpui::test]
    fn captured_pointer_follows_an_element_that_is_drawn_again(cx: &mut TestAppContext) {
        let (sliders, mut cx) = cx.add_window_view(|_, _| Sliders::default());
        let cx: &mut crate::VisualTestContext = &mut cx;
        let none = crate::Modifiers::none();
        let captured =
            |cx: &mut crate::VisualTestContext| cx.update(|window, _| window.captured_hitbox());

        for (index, y) in [(0, 10.), (1, 60.)] {
            sliders.update(cx, |sliders, _| sliders.values = Default::default());
            cx.simulate_mouse_down(point(px(10.), px(y)), MouseButton::Left, none);
            let pressed = captured(cx);
            assert!(pressed.is_some());
            for x in [200., 210., 220.] {
                cx.simulate_mouse_move(point(px(x), px(300.)), Some(MouseButton::Left), none);
                let mut expected = [px(0.); 2];
                expected[index] = px(x);
                assert_eq!(sliders.read_with(cx, |sliders, _| sliders.values), expected);

                // An application can go on with the hitbox that it captured the pointer for.
                assert_eq!(captured(cx), pressed);
                assert!(cx.update(|window, _| pressed.unwrap().is_hovered(window)));
            }

            // It can also capture the pointer again, for the hitbox that the element has now.
            cx.simulate_mouse_down(point(px(220.), px(300.)), MouseButton::Left, none);
            assert!(captured(cx).is_some_and(|hitbox| Some(hitbox) != pressed));

            // Another element, whose hitbox has an ID of its own around it.
            sliders.update(cx, |sliders, cx| {
                sliders.named = !sliders.named;
                cx.notify();
            });
            cx.simulate_mouse_move(point(px(230.), px(300.)), Some(MouseButton::Left), none);
            assert_eq!(
                sliders.read_with(cx, |sliders, _| sliders.values[index]),
                px(230.)
            );

            cx.simulate_mouse_up(point(px(230.), px(300.)), MouseButton::Left, none);
            assert!(captured(cx).is_none());
            cx.simulate_mouse_move(point(px(240.), px(300.)), Some(MouseButton::Left), none);
            assert_eq!(
                sliders.read_with(cx, |sliders, _| sliders.values[index]),
                px(230.)
            );
        }
    }

    #[gpui::test]
    fn captured_pointer_stays_away_from_other_elements(cx: &mut TestAppContext) {
        let (sliders, mut cx) = cx.add_window_view(|_, _| Sliders::default());
        let cx: &mut crate::VisualTestContext = &mut cx;
        let none = crate::Modifiers::none();
        let outside = |x: f32| point(px(x), px(300.));
        let values =
            |cx: &mut crate::VisualTestContext| sliders.read_with(cx, |sliders, _| sliders.values);

        // Which of the three hitboxes belongs to the slider can't be told.
        cx.simulate_mouse_down(point(px(10.), px(10.)), MouseButton::Left, none);
        cx.simulate_mouse_move(outside(200.), Some(MouseButton::Left), none);
        sliders.update(cx, |sliders, cx| {
            sliders.unnamed = true;
            cx.notify();
        });
        cx.simulate_mouse_move(outside(210.), Some(MouseButton::Left), none);
        assert_eq!(values(cx), [px(200.), px(0.)]);
        cx.simulate_mouse_up(outside(210.), MouseButton::Left, none);

        // An element can capture the pointer while it's drawn, too.
        cx.simulate_mouse_down(point(px(10.), px(60.)), MouseButton::Left, none);
        sliders.update(cx, |sliders, cx| {
            sliders.take_over = true;
            cx.notify();
        });
        cx.simulate_mouse_move(outside(220.), Some(MouseButton::Left), none);
        assert_eq!(values(cx), [px(220.), px(0.)]);
    }

    #[gpui::test]
    fn cached_view_retains_taffy_layout_nodes_across_reuse(cx: &mut TestAppContext) {
        let renders = Rc::new(Cell::new(0));
        let show_panel = Rc::new(Cell::new(true));
        let tick = Rc::new(Cell::new(0usize));
        let (root, ref mut cx) = cx.add_window_view({
            let (renders, show_panel, tick) = (renders.clone(), show_panel.clone(), tick.clone());
            move |_, cx| {
                let panel = fn_view(cx, move |_, _| {
                    renders.set(renders.get() + 1);
                    div()
                        .size_full()
                        .flex()
                        .children((0..6).map(|_| div().size(px(10.))))
                        .into_any_element()
                });
                FnView(Box::new(move |_, _| {
                    let mut root = div().size_full().bg(if tick.get().is_multiple_of(2) {
                        crate::white()
                    } else {
                        crate::black()
                    });
                    if show_panel.get() {
                        root = root.child(cached_box(&panel, 100.));
                    }
                    root.into_any_element()
                }))
            }
        });
        cx.run_frame();
        let initial_nodes = cx.update(|window, _| window.layout_node_count());
        assert!(initial_nodes >= 8);

        for next_tick in 1..=3 {
            tick.set(next_tick);
            root.update(cx, |_, cx| cx.notify());
            cx.run_frame();
            assert_eq!(renders.get(), 1);
            assert_eq!(
                cx.update(|window, _| window.layout_node_count()),
                initial_nodes
            );
        }

        // Unmounting evicts inner Taffy nodes over two frames (free_nodes -> removal).
        show_panel.set(false);
        for _ in 0..2 {
            tick.set(tick.get() + 1);
            root.update(cx, |_, cx| cx.notify());
            cx.run_frame();
        }
        assert!(cx.update(|window, _| window.layout_node_count()) < initial_nodes);
    }

    #[gpui::test]
    fn nested_cached_view_keeps_line_layouts_after_its_parent_was_reused(cx: &mut TestAppContext) {
        fn shape(text: &'static str, window: &Window) {
            let run = window.text_style().to_run(text.len());
            window
                .text_system()
                .shape_line(text.into(), px(16.), &[run], None);
        }

        let text_system = std::sync::Arc::new(
            crate::text_system::font_resolution_tests::CountingTextSystem::new(1),
        );
        let mut cx = cx
            .new_app_builder()
            .with_text_system(text_system.clone())
            .build();
        let views: Rc<RefCell<Vec<crate::Entity<FnView>>>> = Rc::default();
        let (root, mut window_cx) = cx.add_window_view({
            let views = views.clone();
            move |_, cx| {
                let child = fn_view(cx, |_, _| {
                    canvas(
                        |_, window, _| shape("prepaint", window),
                        |_, _, window, _| shape("paint", window),
                    )
                    .size_full()
                    .into_any_element()
                });
                let parent = fn_view(cx, {
                    let child = child.clone();
                    move |_, _| cached_box(&child, 20.)
                });
                *views.borrow_mut() = vec![parent.clone(), child];
                FnView(Box::new(move |_, _| cached_box(&parent, 40.)))
            }
        });
        let window_cx = &mut window_cx;
        window_cx.run_until_parked();
        let shaped_lines = || {
            text_system
                .layout_line_calls
                .load(std::sync::atomic::Ordering::SeqCst)
        };
        let initial = shaped_lines();
        assert_eq!(initial, 2);

        // Reuse the parent, then only the child, then draw the child again.
        let views = views.take();
        for view in [&root, &views[0], &views[1]] {
            view.update(window_cx, |_, cx| cx.notify());
            window_cx.run_until_parked();
        }
        assert_eq!(shaped_lines(), initial);
        cx.quit();
    }

    #[gpui::test]
    fn dispatch_queries_during_render_and_prepaint_see_committed_frame(cx: &mut TestAppContext) {
        let (root, mut win_cx) = cx.add_window_view(|_, _| {
            FnView(Box::new(|window, _| {
                let _ = window.context_stack();
                div()
                    .size(px(20.))
                    .key_context("RootCtx")
                    .into_any_element()
            }))
        });
        win_cx.run_frame();
        root.update(&mut win_cx, |_, cx| cx.notify());
        win_cx.run_frame();

        // Focused window: render- and prepaint-time queries still see the committed frame's
        // focus chain, key context, and context-scoped keybindings.
        crate::actions!(dispatch_query_test, [ScopedAction]);
        cx.update(|cx| {
            cx.bind_keys([crate::KeyBinding::new(
                "ctrl-k",
                ScopedAction,
                Some("ParentCtx"),
            )]);
        });
        let saw_contains_focused = Rc::new(Cell::new(false));
        let saw_context = Rc::new(Cell::new(false));
        let saw_bindings = Rc::new(Cell::new(false));
        let (focused_root, mut focused_cx) = cx.add_window_view({
            let (saw_contains, saw_context, saw_bindings) = (
                saw_contains_focused.clone(),
                saw_context.clone(),
                saw_bindings.clone(),
            );
            move |window, cx| {
                let parent_focus = cx.focus_handle();
                let child_focus = cx.focus_handle();
                window.focus(&child_focus, cx);
                FnView(Box::new(move |window, _| {
                    saw_bindings.set(
                        !window.bindings_for_action(&ScopedAction).is_empty()
                            && window
                                .highest_precedence_binding_for_action(&ScopedAction)
                                .is_some(),
                    );
                    let (pf, sc, sctx) = (
                        parent_focus.clone(),
                        saw_contains.clone(),
                        saw_context.clone(),
                    );
                    div()
                        .track_focus(&parent_focus)
                        .key_context(crate::KeyContext::parse("ParentCtx").unwrap())
                        .child(crate::canvas(
                            move |_, window, cx| {
                                sc.set(pf.contains_focused(window, cx));
                                sctx.set(!window.context_stack().is_empty());
                            },
                            |_, (), _, _| {},
                        ))
                        .child(
                            div()
                                .track_focus(&child_focus)
                                .key_context(crate::KeyContext::parse("ChildCtx").unwrap())
                                .size(px(10.)),
                        )
                        .into_any_element()
                }))
            }
        });
        focused_cx.run_frame();
        focused_root.update(&mut focused_cx, |_, cx| cx.notify());
        focused_cx.run_frame();
        assert!(saw_contains_focused.get());
        assert!(saw_context.get());
        assert!(saw_bindings.get());
    }

    #[gpui::test]
    fn a_nested_keystroke_does_not_resume_the_outer_event(cx: &mut TestAppContext) {
        struct NestedKeyView {
            focus_handle: FocusHandle,
            seen_by_parent: Rc<RefCell<Vec<String>>>,
        }

        impl Render for NestedKeyView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let seen_by_parent = self.seen_by_parent.clone();
                div()
                    .on_key_down(move |event, _, _| {
                        seen_by_parent
                            .borrow_mut()
                            .push(event.keystroke.key.to_string());
                    })
                    .child(div().track_focus(&self.focus_handle).on_key_down(
                        |event, window, cx| {
                            if event.keystroke.key == "f2" {
                                cx.stop_propagation();
                                window.dispatch_keystroke(Keystroke::parse("f3").unwrap(), cx);
                            }
                        },
                    ))
            }
        }

        let seen_by_parent = Rc::new(RefCell::new(Vec::new()));
        let window = cx.add_window({
            let seen_by_parent = seen_by_parent.clone();
            move |window, cx| {
                let focus_handle = cx.focus_handle();
                focus_handle.focus(window, cx);
                NestedKeyView {
                    focus_handle,
                    seen_by_parent,
                }
            }
        });
        cx.run_until_parked();
        cx.platform()
            .expect_window(window.into())
            .simulate_scheduled_frame();
        cx.simulate_keystrokes(window.into(), "f2");
        assert_eq!(*seen_by_parent.borrow(), ["f3"]);
    }

    #[gpui::test]
    fn hidden_cached_view_clears_actions_and_reuploads_evicted_image(cx: &mut TestAppContext) {
        crate::actions!(hidden_cached_test, [Ping]);
        let image = std::sync::Arc::new(crate::RenderImage::for_test(1, 8, 8));
        let pings = Rc::new(Cell::new(0));
        let hidden = Rc::new(Cell::new(false));
        let (root, ref mut cx) = cx.add_window_view({
            let (image, pings, hidden) = (image.clone(), pings.clone(), hidden.clone());
            move |window, cx| {
                let focus = cx.focus_handle();
                window.focus(&focus, cx);
                let child = fn_view(cx, move |_, _| {
                    let pings = pings.clone();
                    div()
                        .size(px(20.))
                        .track_focus(&focus)
                        .on_action(move |_: &Ping, _, _| pings.set(pings.get() + 1))
                        .child(crate::img(image.clone()).size(px(8.)))
                        .into_any_element()
                });
                FnView(Box::new(move |_, _| {
                    let mut container = div().size(px(40.));
                    if hidden.get() {
                        container = container.invisible();
                    }
                    container.child(cached_box(&child, 20.)).into_any_element()
                }))
            }
        });
        cx.run_frame();
        cx.dispatch_action(Ping);
        assert_eq!(pings.get(), 1);
        assert!(cx.update(|window, _| window.has_image_atlas_entry(&image)));

        // Hiding the ancestor must clear cached action listeners and re-upload dropped images on show.
        hidden.set(true);
        root.update(cx, |_, cx| cx.notify());
        cx.run_frame();
        cx.dispatch_action(Ping);
        assert_eq!(pings.get(), 1);

        cx.update(|window, _| window.drop_image(image.clone()).unwrap());
        root.update(cx, |_, cx| cx.notify());
        cx.run_frame();
        assert!(!cx.update(|window, _| window.has_image_atlas_entry(&image)));

        hidden.set(false);
        root.update(cx, |_, cx| cx.notify());
        cx.run_frame();
        assert!(cx.update(|window, _| window.has_image_atlas_entry(&image)));
    }

    #[gpui::test]
    fn rollback_preserves_surviving_cached_state_and_focus(cx: &mut TestAppContext) {
        let inits = Rc::new(Cell::new(0));
        let speculate = Rc::new(Cell::new(false));
        let focus_holder: Rc<RefCell<Option<FocusHandle>>> = Rc::default();
        let leaf_holder: Rc<RefCell<Option<crate::Entity<FnView>>>> = Rc::default();
        let (root, ref mut cx) = cx.add_window_view({
            let (inits, speculate) = (inits.clone(), speculate.clone());
            let (focus_holder, leaf_holder) = (focus_holder.clone(), leaf_holder.clone());
            move |window, cx| {
                let focus = cx.focus_handle();
                window.focus(&focus, cx);
                *focus_holder.borrow_mut() = Some(focus.clone());
                let leaf = fn_view(cx, move |window, cx| {
                    let inits = inits.clone();
                    let _ = window.use_keyed_state("leaf-state", cx, |_, _| {
                        inits.set(inits.get() + 1);
                    });
                    div()
                        .size_full()
                        .track_focus(&focus)
                        .bg(crate::red())
                        .into_any_element()
                });
                *leaf_holder.borrow_mut() = Some(leaf.clone());
                FnView(Box::new(move |_, _| {
                    TransactRollbackElement {
                        attempt: speculate.get().then(|| leaf.clone().into_any_element()),
                        retry: Some(cached_box(&leaf, 40.)),
                    }
                    .into_any_element()
                }))
            }
        });
        cx.run_frame();
        assert_eq!(inits.get(), 1);

        speculate.set(true);
        root.update(cx, |_, cx| cx.notify());
        cx.run_frame();
        let focus = focus_holder.borrow().clone().unwrap();
        assert!(cx.update(|window, cx| focus.contains_focused(window, cx)));

        let leaf = leaf_holder.borrow().clone().unwrap();
        leaf.update(cx, |_, cx| cx.notify());
        cx.run_frame();
        assert_eq!(inits.get(), 1);
    }

    // Regression test for #686 by Vadim Lazuk (@Inf1mum), from GPUI PR #748.
    #[gpui::test]
    fn notifying_a_shared_view_refreshes_every_cached_copy(cx: &mut TestAppContext) {
        struct SharedChild {
            renders: usize,
        }

        impl Render for SharedChild {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                self.renders += 1;
                div().size_full().bg(crate::rgb(0x00ff00))
            }
        }

        struct SharedParent {
            child: Entity<SharedChild>,
        }

        impl Render for SharedParent {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div().size_full().child(self.child.clone())
            }
        }

        struct IdleSibling {
            renders: usize,
        }

        impl Render for IdleSibling {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                self.renders += 1;
                div().size_full().bg(crate::rgb(0x0000ff))
            }
        }

        struct SharedViewRoot {
            first: Entity<SharedParent>,
            second: Entity<SharedParent>,
            sibling: Entity<IdleSibling>,
        }

        impl Render for SharedViewRoot {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div()
                    .size_full()
                    .flex()
                    .flex_col()
                    .child(
                        self.first
                            .clone()
                            .cached(crate::StyleRefinement::default().size(px(100.))),
                    )
                    .child(
                        self.second
                            .clone()
                            .cached(crate::StyleRefinement::default().size(px(100.))),
                    )
                    .child(
                        self.sibling
                            .clone()
                            .cached(crate::StyleRefinement::default().size(px(100.))),
                    )
            }
        }

        let child = cx.new(|_| SharedChild { renders: 0 });
        let sibling = cx.new(|_| IdleSibling { renders: 0 });
        let window = cx.add_window(|_, cx| SharedViewRoot {
            first: cx.new(|_| SharedParent {
                child: child.clone(),
            }),
            second: cx.new(|_| SharedParent {
                child: child.clone(),
            }),
            sibling: sibling.clone(),
        });

        cx.update_window(window.into(), |_, window, cx| {
            window.draw(cx).clear(cx);
            assert_eq!(child.read(cx).renders, 2, "both copies render once");
            assert_eq!(sibling.read(cx).renders, 1);
        })
        .unwrap();

        // Notifying the root replays every cache without re-rendering any copy.
        window.update(cx, |_, _, cx| cx.notify()).unwrap();
        cx.update_window(window.into(), |_, window, cx| {
            window.draw(cx).clear(cx);
            assert_eq!(child.read(cx).renders, 2, "root notify replays both caches");
            assert_eq!(sibling.read(cx).renders, 1);
        })
        .unwrap();

        // Notifying the shared child must refresh both copies while the
        // unrelated sibling stays cached.
        cx.update(|cx| child.update(cx, |_, cx| cx.notify()));
        cx.update_window(window.into(), |_, window, cx| {
            window.draw(cx).clear(cx);
            assert_eq!(
                child.read(cx).renders,
                4,
                "notifying the shared view must refresh every copy"
            );
            assert_eq!(
                sibling.read(cx).renders,
                1,
                "the unrelated sibling must stay cached"
            );
        })
        .unwrap();
    }

    #[gpui::test]
    fn cached_view_notified_while_an_ancestor_renders_is_redrawn(cx: &mut TestAppContext) {
        struct Badge {
            color: crate::Hsla,
        }

        impl Render for Badge {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div().size_full().bg(self.color)
            }
        }

        let color = Rc::new(Cell::new(crate::blue()));
        let panel_renders = Rc::new(Cell::new(0));
        let (root, mut cx) = cx.add_window_view({
            let (color, panel_renders) = (color.clone(), panel_renders.clone());
            move |_, cx| {
                let badge = cx.new(|_| Badge { color: color.get() });
                let panel = fn_view(cx, {
                    let badge = badge.clone();
                    move |_, _| {
                        panel_renders.set(panel_renders.get() + 1);
                        div().child(cached_box(&badge, 20.)).into_any_element()
                    }
                });
                FnView(Box::new(move |_, cx| {
                    badge.update(cx, |badge, cx| {
                        if badge.color != color.get() {
                            badge.color = color.get();
                            cx.notify();
                        }
                    });
                    cached_box(&panel, 30.)
                }))
            }
        });
        let cx = &mut cx;
        let badge_color = |cx: &mut crate::VisualTestContext| {
            cx.update(|window, _| window.rendered_frame.scene.quads[0].background)
        };
        cx.run_until_parked();
        assert_eq!(badge_color(cx), crate::blue().into());

        root.update(cx, |_, cx| cx.notify());
        cx.run_until_parked();
        assert_eq!(panel_renders.get(), 1, "an unchanged badge stays cached");

        color.set(crate::red());
        root.update(cx, |_, cx| cx.notify());
        cx.run_until_parked_with_frame();
        assert_eq!(badge_color(cx), crate::red().into());
    }

    #[gpui::test]
    fn cached_views_process_notifications_from_multiple_prepaint_callbacks(
        cx: &mut TestAppContext,
    ) {
        struct Tile {
            renders: usize,
        }

        impl Render for Tile {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                self.renders += 1;
                div().size_full()
            }
        }

        let tiles = [(); 4].map(|()| cx.new(|_| Tile { renders: 0 }));
        let notify_during_prepaint = Rc::new(Cell::new(false));
        let window = cx.add_window({
            let [early, first, second, idle] = tiles.clone();
            let notify_during_prepaint = notify_during_prepaint.clone();
            move |_, _| {
                FnView(Box::new(move |_, _| {
                    let notify = notify_during_prepaint.replace(false);
                    let first_target = first.clone();
                    let (early_target, second_target) = (early.clone(), second.clone());
                    div()
                        .flex()
                        .child(cached_box(&early, 20.))
                        .child(canvas(
                            move |_, _, cx| {
                                if notify {
                                    first_target.update(cx, |_, cx| cx.notify());
                                }
                            },
                            |_, (), _, _| {},
                        ))
                        .child(cached_box(&first, 20.))
                        .child(canvas(
                            move |_, _, cx| {
                                if notify {
                                    early_target.update(cx, |_, cx| cx.notify());
                                    second_target.update(cx, |_, cx| cx.notify());
                                }
                            },
                            |_, (), _, _| {},
                        ))
                        .child(cached_box(&second, 20.))
                        .child(cached_box(&idle, 20.))
                        .into_any_element()
                }))
            }
        });
        let draw = |cx: &mut TestAppContext| {
            cx.update_window(window.into(), |_, window, cx| {
                window.draw(cx).clear(cx);
                tiles.each_ref().map(|tile| tile.read(cx).renders)
            })
            .unwrap()
        };
        assert_eq!(draw(cx), [1, 1, 1, 1]);

        notify_during_prepaint.set(true);
        assert_eq!(
            draw(cx),
            [1, 2, 2, 1],
            "обе порции уведомлений обновляют кэши, до которых дошёл prepaint"
        );

        // Уведомление раннего соседа должно пережить обработку второй порции.
        let [early, _, _, idle] = draw(cx);
        assert_eq!(early, 2, "ранний сосед обновляется в следующем кадре");
        assert_eq!(idle, 1, "чистый кэш сохраняется между кадрами");
    }

    #[gpui::test]
    fn removing_duplicate_view_mount_preserves_cached_invalidation(cx: &mut TestAppContext) {
        let color = Rc::new(Cell::new(crate::blue()));
        let show_second = Rc::new(Cell::new(true));
        let leaf_holder: Rc<RefCell<Option<crate::Entity<FnView>>>> = Rc::default();
        let (root, ref mut cx) = cx.add_window_view({
            let (color, show_second, leaf_holder) =
                (color.clone(), show_second.clone(), leaf_holder.clone());
            move |_, cx| {
                let leaf = fn_view(cx, move |_, _| {
                    div().size(px(20.)).bg(color.get()).into_any_element()
                });
                *leaf_holder.borrow_mut() = Some(leaf.clone());
                let panel = fn_view(cx, {
                    let leaf = leaf.clone();
                    move |_, _| div().size(px(30.)).child(leaf.clone()).into_any_element()
                });
                FnView(Box::new(move |_, _| {
                    let mut root = div().child(cached_box(&panel, 30.));
                    if show_second.get() {
                        root = root.child(leaf.clone());
                    }
                    root.into_any_element()
                }))
            }
        });
        cx.run_frame();

        show_second.set(false);
        root.update(cx, |_, cx| cx.notify());
        cx.run_frame();

        color.set(crate::red());
        leaf_holder
            .borrow()
            .clone()
            .unwrap()
            .update(cx, |_, cx| cx.notify());
        cx.run_frame();
        assert_eq!(
            cx.update(|window, _| window.rendered_frame.scene.quads[0].background),
            crate::red().into()
        );
    }

    #[gpui::test]
    fn reused_view_keeps_the_focus_target_it_shares_with_its_container(cx: &mut TestAppContext) {
        crate::actions!(shared_focus_test, [Ping]);
        let pings = Rc::new(Cell::new(0));
        let (root, mut cx) = cx.add_window_view({
            let pings = pings.clone();
            move |window, cx| {
                let focus = cx.focus_handle();
                window.focus(&focus, cx);
                let child = fn_view(cx, {
                    let focus = focus.clone();
                    move |_, _| {
                        let pings = pings.clone();
                        div()
                            .size(px(20.))
                            .track_focus(&focus)
                            .on_action(move |_: &Ping, _, _| pings.set(pings.get() + 1))
                            .into_any_element()
                    }
                });
                FnView(Box::new(move |_, _| {
                    div()
                        .track_focus(&focus)
                        .child(cached_box(&child, 20.))
                        .into_any_element()
                }))
            }
        });
        let cx = &mut cx;
        cx.run_until_parked();
        cx.dispatch_action(Ping);
        assert_eq!(pings.get(), 1);

        // The container registers the handle again, while the reused child does not.
        root.update(cx, |_, cx| cx.notify());
        cx.run_until_parked();
        cx.dispatch_action(Ping);
        assert_eq!(pings.get(), 2);
    }

    #[gpui::test]
    fn cached_hover_follows_a_scroll_event_without_a_mouse_move(cx: &mut TestAppContext) {
        let (root, mut cx) = cx.add_window_view(|_, cx| {
            let row = fn_view(cx, |_, _| {
                div()
                    .size_full()
                    .bg(crate::red())
                    .hover(|style| style.bg(crate::blue()))
                    .into_any_element()
            });
            FnView(Box::new(move |_, _| cached_box(&row, 100.)))
        });
        let cx = &mut cx;
        cx.simulate_mouse_move(point(px(120.), px(120.)), None, crate::Modifiers::default());
        cx.run_frame();
        assert_eq!(
            cx.update(|window, _| window.rendered_frame.scene.quads[0].background),
            crate::red().into()
        );

        root.update(cx, |_, cx| cx.notify());
        cx.simulate_event(crate::ScrollEvent {
            position: point(px(48.), px(48.)),
            delta: crate::ScrollDelta::Pixels(point(px(0.), px(-32.5))),
            ..Default::default()
        });
        cx.run_frame();
        assert_eq!(
            cx.update(|window, _| window.rendered_frame.scene.quads[0].background),
            crate::blue().into()
        );
    }

    #[gpui::test]
    fn nested_cached_child_updates_when_ancestor_group_changes(cx: &mut TestAppContext) {
        let child_renders = Rc::new(Cell::new(0));
        let unrelated_renders = Rc::new(Cell::new(0));
        let has_group = Rc::new(Cell::new(false));
        let cache_parent = Rc::new(Cell::new(true));
        let parent_holder: Rc<RefCell<Option<crate::Entity<FnView>>>> = Rc::default();
        let (root, ref mut cx) = cx.add_window_view({
            let (child_renders, unrelated_renders, has_group, cache_parent, parent_holder) = (
                child_renders.clone(),
                unrelated_renders.clone(),
                has_group.clone(),
                cache_parent.clone(),
                parent_holder.clone(),
            );
            move |_, cx| {
                let child = fn_view(cx, move |_, _| {
                    child_renders.set(child_renders.get() + 1);
                    div()
                        .size(px(20.))
                        .bg(crate::red())
                        .group_hover("g", |style| style.bg(crate::blue()))
                        .into_any_element()
                });
                let unrelated = fn_view(cx, move |_, _| {
                    unrelated_renders.set(unrelated_renders.get() + 1);
                    div().size(px(10.)).into_any_element()
                });
                let parent = fn_view(cx, move |_, _| {
                    let mut el = div().size(px(40.));
                    if has_group.get() {
                        el = el.group("g");
                    }
                    el.child(cached_box(&child, 20.))
                        .child(cached_box(&unrelated, 10.))
                        .into_any_element()
                });
                *parent_holder.borrow_mut() = Some(parent.clone());
                FnView(Box::new(move |_, _| {
                    if cache_parent.get() {
                        cached_box(&parent, 40.)
                    } else {
                        div().size(px(40.)).child(parent.clone()).into_any_element()
                    }
                }))
            }
        });
        // Entering the window redraws it without the cache.
        cx.simulate_mouse_move(point(px(100.), px(100.)), None, crate::Modifiers::default());
        cx.run_frame();
        let initial_unrelated_renders = unrelated_renders.get();

        // 1. Absent -> present: adding `.group("g")` on the parent invalidates `child` so it binds.
        has_group.set(true);
        parent_holder
            .borrow()
            .clone()
            .unwrap()
            .update(cx, |_, cx| cx.notify());
        cx.run_frame();
        assert_eq!(unrelated_renders.get(), initial_unrelated_renders);
        let child_renders_after_bind = child_renders.get();

        // 2. Parent redraws with a fresh group HitboxId: `child` reuses & rebinds in place.
        parent_holder
            .borrow()
            .clone()
            .unwrap()
            .update(cx, |_, cx| cx.notify());
        cx.run_frame();
        assert_eq!(unrelated_renders.get(), initial_unrelated_renders);
        assert_eq!(child_renders.get(), child_renders_after_bind);

        cx.simulate_mouse_move(point(px(10.), px(10.)), None, crate::Modifiers::default());
        cx.run_frame();
        assert_eq!(
            cx.update(|window, _| window.rendered_frame.scene.quads[0].background),
            crate::blue().into()
        );

        // 3. Cached -> uncached parent at identical bounds: `child` still rebinds its listener.
        cx.simulate_mouse_move(point(px(100.), px(100.)), None, crate::Modifiers::default());
        cx.run_frame();
        cache_parent.set(false);
        root.update(cx, |_, cx| cx.notify());
        cx.run_frame();

        cx.simulate_mouse_move(point(px(10.), px(10.)), None, crate::Modifiers::default());
        cx.run_frame();
        assert_eq!(
            cx.update(|window, _| window.rendered_frame.scene.quads[0].background),
            crate::blue().into()
        );
    }

    #[gpui::test]
    fn an_appearance_change_draws_the_window_again(cx: &mut TestAppContext) {
        struct AppearanceView(Rc<Cell<Option<WindowAppearance>>>);

        impl Render for AppearanceView {
            fn render(&mut self, window: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                self.0.set(Some(window.appearance()));
                div()
            }
        }

        let drawn = Rc::new(Cell::new(None));
        let window = cx.add_window({
            let drawn = drawn.clone();
            move |_, _| AppearanceView(drawn)
        });
        let test_window = cx.platform().expect_window(window.into());
        test_window.simulate_scheduled_frame();
        cx.run_until_parked();
        assert_eq!(drawn.get(), Some(WindowAppearance::Light));

        test_window.simulate_appearance_change(WindowAppearance::Dark);
        cx.run_until_parked();
        test_window.simulate_scheduled_frame();
        assert_eq!(drawn.get(), Some(WindowAppearance::Dark));
    }

    #[gpui::test]
    fn cached_view_preserves_a11y_nodes_when_active(cx: &mut TestAppContext) {
        let parent_holder: Rc<RefCell<Option<crate::Entity<FnView>>>> = Rc::default();
        let (_, ref mut cx) = cx.add_window_view({
            let parent_holder = parent_holder.clone();
            move |_, cx| {
                let child = fn_view(cx, |_, _| {
                    div()
                        .id("cached-btn")
                        .size(px(20.))
                        .role(accesskit::Role::Button)
                        .aria_label("Save")
                        .into_any_element()
                });
                let parent = fn_view(cx, move |_, _| {
                    div()
                        .size(px(40.))
                        .child(cached_box(&child, 20.))
                        .into_any_element()
                });
                *parent_holder.borrow_mut() = Some(parent.clone());
                FnView(Box::new(move |_, _| cached_box(&parent, 40.)))
            }
        });
        cx.simulate_accessibility_activation();
        cx.update(|window, cx| {
            window.refresh();
            window.draw(cx).clear(cx);
        });
        let initial_count =
            cx.update(|window, _| window.last_a11y_tree_update().unwrap().nodes.len());
        assert!(initial_count >= 2);

        parent_holder
            .borrow()
            .clone()
            .unwrap()
            .update(cx, |_, cx| cx.notify());
        cx.run_until_parked();
        assert_eq!(
            cx.update(|window, _| window.last_a11y_tree_update().unwrap().nodes.len()),
            initial_count
        );
    }

    #[gpui::test]
    fn deferred_draw_inside_tooltip_does_not_panic(cx: &mut TestAppContext) {
        let (_, mut cx) = cx.add_window_view(|_, _| {
            FnView(Box::new(|_, _| {
                div()
                    .id("hover-target")
                    .size(px(40.))
                    .tooltip(|_, cx| {
                        fn_view(cx, |_, _| {
                            div()
                                .size(px(20.))
                                .child(crate::deferred(div().size(px(10.)).bg(crate::red())))
                                .into_any_element()
                        })
                        .into()
                    })
                    .into_any_element()
            }))
        });
        cx.simulate_mouse_move(point(px(10.), px(10.)), None, crate::Modifiers::default());
        cx.advance_clock(Duration::from_secs(1));
        cx.run_until_parked();
        cx.run_frame();
        assert_eq!(
            cx.update(|window, _| window.rendered_frame.scene.quads.len()),
            1
        );
    }

    fn window_with_tooltip(cx: &mut TestAppContext) -> crate::VisualTestContext {
        let (_, cx) = cx.add_window_view(|_, _| {
            FnView(Box::new(|_, _| {
                div()
                    .id("hover-target")
                    .size_full()
                    .tooltip(|_, cx| {
                        fn_view(cx, |_, _| {
                            div()
                                .w(px(500.))
                                .h(px(400.))
                                .debug_selector(|| "tooltip".into())
                                .into_any_element()
                        })
                        .into()
                    })
                    .into_any_element()
            }))
        });
        cx
    }

    #[gpui::test]
    fn tooltip_stays_inside_the_window_as_it_shrinks_and_grows(cx: &mut TestAppContext) {
        let mut cx = window_with_tooltip(cx);
        let cx = &mut cx;
        let large = size(px(1600.), px(1200.));
        cx.simulate_resize(large);
        cx.update(|window, _| window.set_client_inset(px(10.)));
        cx.simulate_mouse_move(
            point(px(1500.), px(1100.)),
            None,
            crate::Modifiers::default(),
        );
        cx.advance_clock(Duration::from_secs(1));
        cx.run_until_parked_with_frame();
        let original = cx.debug_bounds("tooltip").unwrap();
        assert_eq!(original.origin, point(px(999.), px(699.)));

        // Moving within the target keeps the tooltip at the position where it opened.
        cx.simulate_mouse_move(point(px(100.), px(100.)), None, crate::Modifiers::default());
        assert_eq!(cx.debug_bounds("tooltip"), Some(original));
        for (viewport, expected) in [
            (size(px(800.), px(600.)), point(px(290.), px(190.))),
            (size(px(400.), px(300.)), point(px(10.), px(10.))),
            (large, original.origin),
        ] {
            cx.simulate_resize(viewport);
            cx.run_frame();
            assert_eq!(
                cx.debug_bounds("tooltip"),
                Some(Bounds::new(expected, original.size))
            );
        }
    }

    #[gpui::test]
    fn tooltip_respects_a_new_client_inset_at_the_top_left(cx: &mut TestAppContext) {
        let mut cx = window_with_tooltip(cx);
        let cx = &mut cx;
        cx.simulate_resize(size(px(800.), px(600.)));
        cx.simulate_mouse_move(point(px(3.), px(4.)), None, crate::Modifiers::default());
        cx.advance_clock(Duration::from_secs(1));
        cx.run_until_parked_with_frame();
        assert_eq!(
            cx.debug_bounds("tooltip").unwrap().origin,
            point(px(4.), px(5.))
        );

        cx.simulate_mouse_move(point(px(650.), px(500.)), None, crate::Modifiers::default());
        cx.update(|window, _| window.set_client_inset(px(10.)));
        cx.simulate_resize(size(px(900.), px(700.)));
        cx.run_frame();
        assert_eq!(
            cx.debug_bounds("tooltip").unwrap().origin,
            point(px(10.), px(10.))
        );
    }

    #[gpui::test]
    fn tooltip_stays_out_of_the_client_inset(cx: &mut TestAppContext) {
        let mut cx = window_with_tooltip(cx);
        let cx = &mut cx;
        cx.simulate_resize(size(px(800.), px(600.)));
        cx.update(|window, _| window.set_client_inset(px(10.)));
        cx.simulate_mouse_move(point(px(400.), px(300.)), None, crate::Modifiers::default());
        cx.advance_clock(Duration::from_secs(1));
        cx.run_until_parked_with_frame();
        assert_eq!(
            cx.debug_bounds("tooltip"),
            Some(Bounds::new(
                point(px(290.), px(190.)),
                size(px(500.), px(400.))
            ))
        );
    }

    #[gpui::test]
    fn tooltip_that_fits_neither_side_stays_against_the_far_window_edges(cx: &mut TestAppContext) {
        let mut cx = window_with_tooltip(cx);
        let cx = &mut cx;
        cx.simulate_resize(size(px(800.), px(600.)));
        cx.simulate_mouse_move(point(px(400.), px(300.)), None, crate::Modifiers::default());
        cx.advance_clock(Duration::from_secs(1));
        cx.run_until_parked_with_frame();
        assert_eq!(
            cx.debug_bounds("tooltip"),
            Some(Bounds::new(
                point(px(300.), px(200.)),
                size(px(500.), px(400.))
            ))
        );
    }

    #[gpui::test]
    fn notified_view_buffers_shrink_after_sustained_low_usage(cx: &mut TestAppContext) {
        cx.add_empty_window().update(|window, cx| {
            let invalidator = window.invalidator.clone();
            let capacities = || {
                let inner = invalidator.inner.borrow();
                (
                    inner.notified_views.capacity(),
                    inner.notified_view_ids.capacity(),
                )
            };
            for id in 1..=4_096 {
                invalidator.invalidate_view_locally(id.into(), cx);
            }
            window.draw(cx).clear(cx);
            let peak = capacities();

            for frame in 0..63 {
                let count = if frame == 0 { 28 } else { 1 };
                for id in 1..=count {
                    invalidator.invalidate_view_locally(id.into(), cx);
                }
                window.draw(cx).clear(cx);
            }
            assert_eq!(capacities(), peak);

            invalidator.invalidate_view_locally(1.into(), cx);
            window.draw(cx).clear(cx);
            let (views, ids) = capacities();
            assert!(views == 56 && (56..112).contains(&ids), "{views}, {ids}");

            for id in [2, 1, 2] {
                invalidator.invalidate_view_locally(id.into(), cx);
            }
            let inner = invalidator.inner.borrow();
            assert_eq!(inner.notified_views, [2.into(), 1.into()]);
            assert_eq!(inner.notified_view_ids.len(), 2);
        });
    }

    #[gpui::test]
    fn frame_per_frame_buffers_shrink_after_sustained_low_usage(cx: &mut TestAppContext) {
        use crate::{EntityId, HitboxId, WindowControlArea};
        let window = &mut cx.add_empty_window();
        let (peak_deferred, peak_images, peak_controls, peak_dirty) = window.update(|window, _| {
            window.rendered_frame.active_deferred_draws.reserve(4_096);
            window.rendered_frame.painted_images.reserve(4_096);
            window.rendered_frame.window_control_hitboxes.reserve(4_096);
            window.dirty_views.reserve(4_096);

            let peak_deferred = window.rendered_frame.active_deferred_draws.capacity();
            let peak_images = window.rendered_frame.painted_images.capacity();
            let peak_controls = window.rendered_frame.window_control_hitboxes.capacity();
            let peak_dirty = window.dirty_views.capacity();

            assert!(peak_deferred * size_of::<super::DeferredDrawId>() > 16 * 1024);
            assert!(peak_images * size_of::<super::ImageTileKey>() > 16 * 1024);
            assert!(peak_controls * size_of::<(WindowControlArea, HitboxId)>() > 16 * 1024);
            assert!(peak_dirty * size_of::<EntityId>() > 16 * 1024);

            (peak_deferred, peak_images, peak_controls, peak_dirty)
        });

        window.update(|window, cx| {
            for _ in 0..63 {
                window.draw(cx).clear(cx);
            }
            assert_eq!(
                window.rendered_frame.active_deferred_draws.capacity(),
                peak_deferred
            );
            assert_eq!(window.rendered_frame.painted_images.capacity(), peak_images);
            assert_eq!(
                window.rendered_frame.window_control_hitboxes.capacity(),
                peak_controls
            );
            assert_eq!(window.dirty_views.capacity(), peak_dirty);

            window.draw(cx).clear(cx);
            assert!(window.rendered_frame.active_deferred_draws.capacity() < peak_deferred / 4);
            assert!(window.rendered_frame.painted_images.capacity() < peak_images / 4);
            assert!(window.rendered_frame.window_control_hitboxes.capacity() < peak_controls / 4);
            assert!(window.dirty_views.capacity() < peak_dirty / 4);
        });
    }

    #[gpui::test]
    fn element_state_ids_shrinks_after_sustained_low_usage(cx: &mut TestAppContext) {
        use crate::{ElementId, GlobalElementId};
        use smallvec::SmallVec;
        use std::any::TypeId;

        struct StatefulList {
            count: Rc<Cell<usize>>,
            kept_draws: Rc<Cell<usize>>,
        }

        impl Render for StatefulList {
            fn render(
                &mut self,
                _window: &mut Window,
                _cx: &mut Context<Self>,
            ) -> impl IntoElement {
                let count = self.count.get();
                let kept_draws = self.kept_draws.clone();
                canvas(
                    |_, _, _| {},
                    move |_, _, window, _| {
                        window.with_global_id(ElementId::from("kept"), |global_id, window| {
                            let next =
                                window.with_element_state::<usize, _>(global_id, |state, _| {
                                    let next = state.unwrap_or(0) + 1;
                                    (next, next)
                                });
                            kept_draws.set(next);
                        });
                        for index in 0..count {
                            window.with_global_id(ElementId::from(index), |global_id, window| {
                                window.with_element_state::<usize, _>(global_id, |state, _| {
                                    ((), state.unwrap_or(index))
                                });
                            });
                        }
                    },
                )
                .size_full()
            }
        }

        let count = Rc::new(Cell::new(512));
        let kept_draws = Rc::new(Cell::new(0));
        let (view, mut cx) = cx.add_window_view(|_, _| StatefulList {
            count: count.clone(),
            kept_draws: kept_draws.clone(),
        });
        let cx = &mut cx;
        view.update(cx, |_, cx| cx.notify());

        let entry_size = size_of::<(
            GlobalElementId,
            SmallVec<[(TypeId, super::ElementStateId); 1]>,
        )>();
        let peak_capacity = cx.update(|window, cx| {
            window.draw(cx).clear(cx);
            assert!(window.rendered_frame.element_state_ids.len() >= 512);
            let peak_capacity = window.rendered_frame.element_state_ids.capacity();
            assert!(
                peak_capacity * entry_size > 16 * 1024,
                "expected element_state_ids bytes > 16 KiB, got {}",
                peak_capacity * entry_size
            );
            peak_capacity
        });

        count.set(0);
        cx.update(|window, cx| {
            // Drain the 512 removed entries on the first low-usage frame; tombstones may lower
            // hashbrown's reported `capacity()` even though the underlying bucket table is intact.
            window.draw(cx).clear(cx);
            assert_eq!(window.rendered_frame.element_state_ids.len(), 1);
            let retained_capacity = window.rendered_frame.element_state_ids.capacity();
            assert!(
                retained_capacity * entry_size > 16 * 1024,
                "expected retained bytes > 16 KiB, got {}",
                retained_capacity * entry_size
            );
            assert!(retained_capacity <= peak_capacity);

            for _ in 0..62 {
                window.draw(cx).clear(cx);
            }
            assert_eq!(window.rendered_frame.element_state_ids.len(), 1);
            assert_eq!(
                window.rendered_frame.element_state_ids.capacity(),
                retained_capacity
            );

            window.draw(cx).clear(cx);
            assert_eq!(window.rendered_frame.element_state_ids.len(), 1);
            assert!(
                window.rendered_frame.element_state_ids.capacity() < retained_capacity / 4,
                "expected capacity < {}, got {}",
                retained_capacity / 4,
                window.rendered_frame.element_state_ids.capacity()
            );

            let draws_before_next = kept_draws.get();
            window.draw(cx).clear(cx);
            assert_eq!(kept_draws.get(), draws_before_next + 1);
        });
        assert!(kept_draws.get() >= 66);
    }

    #[test]
    fn deferred_draw_stores_element_ids_out_of_line() {
        assert!(
            size_of::<super::DeferredDraw>() <= 320,
            "DeferredDraw grew to {} bytes",
            size_of::<super::DeferredDraw>()
        );

        let cases: &[&[crate::ElementId]] = &[
            &[],
            &[crate::ElementId::from("single")],
            &[
                crate::ElementId::from("root"),
                crate::ElementId::from(42usize),
                crate::ElementId::from(("item", 7usize)),
            ],
        ];
        for ids in cases {
            let mut original = super::ElementIdStack::default();
            for id in *ids {
                original.push(id.clone());
            }
            let boxed = original.to_boxed_slice();
            let mut restored = super::ElementIdStack::default();
            restored.push(crate::ElementId::from("stale"));
            restored.restore_from_slice(&boxed);
            assert_eq!(restored.global_id(), original.global_id());
            assert_eq!(&*restored, &*original);
        }
    }

    #[test]
    fn compact_slot_map_rejects_stale_keys_after_tail_truncation() {
        let mut map = super::CompactSlotMap::<super::ElementStateId, [u8; 64]>::new();
        let keys: Vec<_> = (0..5_000).map(|i| map.insert([i as u8; 64])).collect();
        let peak_cap = map.capacity();
        assert!(
            peak_cap * size_of::<super::CompactSlot<[u8; 64]>>()
                > super::COMPACT_SLOT_MIN_IDLE_BYTES
        );
        assert!(
            map.free_indices_capacity() * size_of::<std::cmp::Reverse<u32>>()
                <= super::COMPACT_SLOT_MIN_IDLE_BYTES
        );

        for &key in &keys[1..] {
            assert!(map.remove(key).is_some());
        }
        assert!(
            map.free_indices_capacity() * size_of::<std::cmp::Reverse<u32>>()
                > super::COMPACT_SLOT_MIN_IDLE_BYTES
        );
        assert_eq!(map.len(), 1);
        let stale_tail_key = keys[1];
        assert!(map.get(stale_tail_key).is_none());

        for _ in 0..63 {
            map.compact_after_frame();
        }
        assert_eq!(map.capacity(), peak_cap);

        map.compact_after_frame();
        assert!(
            map.capacity() < peak_cap / 4,
            "expected capacity {} < {}",
            map.capacity(),
            peak_cap / 4
        );
        assert!(
            map.free_indices_capacity() < peak_cap / 4,
            "expected free_indices capacity {} < {}",
            map.free_indices_capacity(),
            peak_cap / 4
        );
        assert_eq!(map.get(keys[0]), Some(&[0u8; 64]));

        let replacement = map.insert([255u8; 64]);
        assert_eq!(replacement.index, stale_tail_key.index);
        assert_ne!(replacement.generation, stale_tail_key.generation);
        assert!(map.get(stale_tail_key).is_none());
        assert!(map.get_mut(stale_tail_key).is_none());
        assert!(map.remove(stale_tail_key).is_none());
        assert_eq!(map.get(replacement), Some(&[255u8; 64]));
        assert!(map.get_pair(keys[0], stale_tail_key).is_none());
        assert!(map.get_pair(stale_tail_key, keys[0]).is_none());
        assert!(map.get_pair(replacement, replacement).is_none());
        assert_eq!(
            map.get_pair(keys[0], replacement),
            Some((&[0u8; 64], &mut [255u8; 64]))
        );
    }

    #[gpui::test]
    fn frame_element_states_and_deferred_draws_shrink_after_sustained_low_usage(
        cx: &mut TestAppContext,
    ) {
        use crate::{ElementId, deferred};

        struct BurstView {
            state_count: Rc<Cell<usize>>,
            deferred_count: Rc<Cell<usize>>,
            kept_draws: Rc<Cell<usize>>,
            deferred_saw_id: Rc<Cell<usize>>,
        }

        impl Render for BurstView {
            fn render(
                &mut self,
                _window: &mut Window,
                _cx: &mut Context<Self>,
            ) -> impl IntoElement {
                let state_count = self.state_count.get();
                let deferred_count = self.deferred_count.get();
                let kept_draws = self.kept_draws.clone();
                let deferred_saw_id = self.deferred_saw_id.clone();

                let state_canvas = canvas(
                    |_, _, _| {},
                    move |_, _, window, _| {
                        window.with_global_id(ElementId::from("kept"), |global_id, window| {
                            let next =
                                window.with_element_state::<usize, _>(global_id, |state, _| {
                                    let next = state.unwrap_or(0) + 1;
                                    (next, next)
                                });
                            kept_draws.set(next);
                        });
                        for index in 0..state_count {
                            window.with_global_id(ElementId::from(index), |global_id, window| {
                                window.with_element_state::<usize, _>(global_id, |state, _| {
                                    ((), state.unwrap_or(index))
                                });
                            });
                        }
                    },
                )
                .size_full();

                div()
                    .id("burst-root")
                    .size_full()
                    .child(state_canvas)
                    .children((0..deferred_count).map(|index| {
                        let deferred_saw_id = deferred_saw_id.clone();
                        div().id(("deferred-parent", index)).child(deferred(
                            canvas(
                                |_, _, _| {},
                                move |_, _, window, _| {
                                    if index == 0 && !window.element_id_stack.is_empty() {
                                        deferred_saw_id.set(window.element_id_stack.len());
                                    }
                                },
                            )
                            .size(px(1.)),
                        ))
                    }))
            }
        }

        let state_count = Rc::new(Cell::new(512));
        let deferred_count = Rc::new(Cell::new(128));
        let kept_draws = Rc::new(Cell::new(0));
        let deferred_saw_id = Rc::new(Cell::new(0));
        let (view, mut cx) = cx.add_window_view(|_, _| BurstView {
            state_count: state_count.clone(),
            deferred_count: deferred_count.clone(),
            kept_draws: kept_draws.clone(),
            deferred_saw_id: deferred_saw_id.clone(),
        });
        let cx = &mut cx;
        view.update(cx, |_, cx| cx.notify());

        let (peak_states_cap, peak_deferred_cap) = cx.update(|window, cx| {
            window.draw(cx).clear(cx);
            let peak_states_cap = window.rendered_frame.element_states.capacity();
            let peak_deferred_cap = window.rendered_frame.deferred_draws.capacity();
            assert!(
                peak_states_cap * size_of::<super::CompactSlot<super::ElementStateSlot>>()
                    > super::COMPACT_SLOT_MIN_IDLE_BYTES,
                "element_states peak bytes too small: {}",
                peak_states_cap * size_of::<super::CompactSlot<super::ElementStateSlot>>()
            );
            assert!(
                peak_deferred_cap * size_of::<super::CompactSlot<super::DeferredDraw>>()
                    > super::COMPACT_SLOT_MIN_IDLE_BYTES,
                "deferred_draws peak bytes too small: {}",
                peak_deferred_cap * size_of::<super::CompactSlot<super::DeferredDraw>>()
            );
            assert!(deferred_saw_id.get() >= 2);
            (peak_states_cap, peak_deferred_cap)
        });

        state_count.set(0);
        deferred_count.set(0);
        view.update(cx, |_, cx| cx.notify());
        cx.run_frame();
        cx.update(|window, cx| {
            // `view.update` auto-drew low-usage frame 1 in `flush_effects`, sweeping the burst.
            for _ in 0..62 {
                window.draw(cx).clear(cx);
            }
            assert_eq!(
                window.rendered_frame.element_states.capacity(),
                peak_states_cap
            );
            assert_eq!(
                window.rendered_frame.deferred_draws.capacity(),
                peak_deferred_cap
            );

            // Frame 64 truncates unused tails and shrinks both slot maps.
            window.draw(cx).clear(cx);
            assert!(
                window.rendered_frame.element_states.capacity() < peak_states_cap / 4,
                "element_states did not shrink: {} vs {}",
                window.rendered_frame.element_states.capacity(),
                peak_states_cap
            );
            assert!(
                window.rendered_frame.deferred_draws.capacity() < peak_deferred_cap / 4,
                "deferred_draws did not shrink: {} vs {}",
                window.rendered_frame.deferred_draws.capacity(),
                peak_deferred_cap
            );

            let draws_before_next = kept_draws.get();
            window.draw(cx).clear(cx);
            assert_eq!(kept_draws.get(), draws_before_next + 1);
        });
    }
}

#[cfg(all(test, any(feature = "inspector", debug_assertions)))]
mod inspector_tests {
    use super::*;
    use crate::{
        DivInspectorState, InspectorElementId, MouseDownEvent, ScrollDelta, ScrollEvent,
        StyleRefinement, TestAppContext, div,
    };

    #[gpui::test]
    fn inspector_only_tracks_its_open_window(cx: &mut TestAppContext) {
        let windows = [
            cx.add_window(|_, cx| InspectorTestRoot {
                child: cx.new(|_| InspectorTestView::default()),
            }),
            cx.add_window(|_, cx| InspectorTestRoot {
                child: cx.new(|_| InspectorTestView::default()),
            }),
        ];
        for window in windows {
            assert_closed_inspector(window.into(), cx);
        }
        for _ in 0..2 {
            cx.update_window(windows[0].into(), |root, window, cx| {
                let root = root.downcast::<InspectorTestRoot>().expect("test root");
                let child_widths = root.read(cx).child.read(cx).child_widths.clone();
                window.toggle_inspector(cx);
                window.draw(cx).clear(cx);
                assert_eq!(child_widths.borrow().as_slice(), &[px(10.); 3]);
                let path = window
                    .rendered_frame
                    .next_inspector_instance_ids
                    .iter()
                    .find_map(|(path, count)| (*count == 3).then(|| path.clone()))
                    .expect("anonymous siblings share an inspector path");
                let selected_id = InspectorElementId {
                    path,
                    instance_id: 1,
                };
                let position = window
                    .rendered_frame
                    .records
                    .hitboxes()
                    .into_iter()
                    .find(|hitbox| {
                        window.rendered_frame.inspector_hitboxes.get(&hitbox.id)
                            == Some(&selected_id)
                    })
                    .expect("middle sibling is pickable")
                    .bounds
                    .center();
                window.dispatch_mouse_move(position, cx);
                window.dispatch_event(
                    PlatformInput::MouseDown(MouseDownEvent {
                        position,
                        button: MouseButton::Left,
                        modifiers: Modifiers::default(),
                        click_count: 1,
                        first_mouse: false,
                    }),
                    cx,
                );
                window.dispatch_event(
                    PlatformInput::MouseUp(MouseUpEvent {
                        position,
                        button: MouseButton::Left,
                        modifiers: Modifiers::default(),
                        click_count: 1,
                    }),
                    cx,
                );
                assert!(!window.is_inspector_picking(cx));
                assert_eq!(
                    window
                        .inspector
                        .as_ref()
                        .expect("open inspector")
                        .read(cx)
                        .active_element_id(),
                    Some(&selected_id)
                );
                window.draw(cx).clear(cx);
                window.with_inspector_state::<DivInspectorState, _>(
                    Some(&selected_id),
                    cx,
                    |state, _| {
                        let state = state.as_mut().expect("selected div has style state");
                        assert_eq!(
                            state.base_style.size.width,
                            Some(crate::Length::from(px(10.)))
                        );
                        state.base_style.size.width = Some(crate::Length::from(px(25.)));
                    },
                );
                window.refresh();
                window.draw(cx).clear(cx);
                assert_eq!(
                    child_widths.borrow().as_slice(),
                    &[px(10.), px(25.), px(10.)]
                );
            })
            .expect("pick and edit a cached child");
            assert_closed_inspector(windows[1].into(), cx);
            windows[0]
                .update(cx, |_, window, cx| window.toggle_inspector(cx))
                .expect("close inspector");
            assert_closed_inspector(windows[0].into(), cx);
        }
    }

    #[gpui::test]
    fn inspector_shows_the_content_size_of_an_element_without_children(cx: &mut TestAppContext) {
        struct Boxes;

        impl Render for Boxes {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div()
                    .child(div().size(px(40.)))
                    .child(div().size(px(40.)).child(div().size(px(10.))))
            }
        }

        let shown = Rc::new(std::cell::Cell::new(None));
        cx.update(|cx| {
            let shown = shown.clone();
            cx.set_inspector_renderer(Box::new(|inspector, window, cx| {
                div()
                    .children(inspector.render_inspector_states(window, cx))
                    .into_any_element()
            }));
            cx.register_inspector_element(move |_, _| {
                let shown = shown.clone();
                move |_, state: &DivInspectorState, _: &mut Window, _: &mut App| {
                    shown.set(Some((state.bounds.size, state.content_size)));
                    div()
                }
            });
        });
        let (_, mut cx) = cx.add_window_view(|_, _| Boxes);
        let cx = &mut cx;

        for (position, content_size) in [
            (point(px(20.), px(20.)), size(px(40.), px(40.))),
            (point(px(20.), px(60.)), size(px(10.), px(10.))),
        ] {
            cx.update(|window, cx| window.toggle_inspector(cx));
            cx.simulate_click(position, Modifiers::none());
            assert_eq!(shown.take(), Some((size(px(40.), px(40.)), content_size)));
            cx.update(|window, cx| window.toggle_inspector(cx));
        }
    }

    #[gpui::test]
    fn picking_an_element_removes_its_highlight(cx: &mut TestAppContext) {
        let (_, mut cx) = cx.add_window_view(|_, cx| InspectorTestRoot {
            child: cx.new(|_| InspectorTestView::default()),
        });
        let cx = &mut cx;
        cx.update(|window, cx| window.toggle_inspector(cx));
        cx.run_until_parked();
        let highlighted = |cx: &mut crate::VisualTestContext| {
            cx.update(|window, _| {
                let highlight = crate::Background::from(crate::rgba(0x61afef4d));
                window
                    .rendered_frame
                    .scene
                    .quads
                    .iter()
                    .any(|quad| quad.background == highlight)
            })
        };

        let position = point(px(5.), px(5.));
        cx.simulate_mouse_move(position, None, Modifiers::default());
        assert!(highlighted(cx), "hovering highlights the element");

        cx.simulate_click(position, Modifiers::default());
        cx.update(|window, cx| assert!(!window.is_inspector_picking(cx)));
        assert!(!highlighted(cx), "the picked element is not highlighted");
    }

    #[gpui::test]
    fn hovering_after_scrolling_to_a_parent_activates_the_highlighted_element(
        cx: &mut TestAppContext,
    ) {
        struct Boxes;

        impl Render for Boxes {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div()
                    .child(div().size(px(40.)).child(div().size(px(40.))))
                    .child(div().size(px(40.)).child(div().size(px(40.))))
            }
        }

        let (_, mut cx) = cx.add_window_view(|_, _| Boxes);
        let cx = &mut cx;
        cx.update(|window, cx| window.toggle_inspector(cx));
        cx.run_until_parked();
        let ids = |cx: &mut crate::VisualTestContext| {
            cx.update(|window, cx| {
                let inspector = window.inspector.as_ref().expect("open inspector").read(cx);
                let highlighted = window
                    .hovered_inspector_hitbox(inspector, &window.rendered_frame)
                    .map(|(_, id)| id);
                (inspector.active_element_id().cloned(), highlighted)
            })
        };

        let position = point(px(20.), px(20.));
        cx.simulate_mouse_move(position, None, Modifiers::default());
        let (child, _) = ids(cx);
        cx.simulate_event(ScrollEvent {
            position,
            delta: ScrollDelta::Pixels(point(px(0.), px(36.))),
            ..Default::default()
        });
        let (parent, highlighted) = ids(cx);
        assert_ne!(parent, child);
        assert_eq!(parent, highlighted);

        cx.simulate_mouse_move(point(px(20.), px(60.)), None, Modifiers::default());
        let (active, highlighted) = ids(cx);
        assert!(active.is_some());
        assert_eq!(active, highlighted);
    }

    #[gpui::test]
    fn page_scroll_picks_one_layer_per_page(cx: &mut TestAppContext) {
        struct NestedLayers;

        impl Render for NestedLayers {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                (0..6).fold(div().size(px(50.)), |child, _| {
                    div().size(px(50.)).child(child)
                })
            }
        }

        let window = cx.add_window(|_, _| NestedLayers);
        cx.update_window(window.into(), |_, window, cx| {
            window.toggle_inspector(cx);
            window.draw(cx).clear(cx);
            let position = point(px(25.), px(25.));
            window.dispatch_mouse_move(position, cx);
            for (pages, expected_depth) in [(1., 1.), (1., 2.), (-1., 1.)] {
                window.dispatch_event(
                    PlatformInput::Scroll(crate::ScrollEvent {
                        position,
                        delta: crate::ScrollDelta::Pages(point(0., pages)),
                        ..Default::default()
                    }),
                    cx,
                );
                let inspector = window.inspector.as_ref().expect("open inspector");
                assert_eq!(inspector.read(cx).pick_depth, Some(expected_depth));
            }
        })
        .expect("scroll through the layers under the cursor");
    }

    struct InspectorTestRoot {
        child: Entity<InspectorTestView>,
    }

    impl Render for InspectorTestRoot {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            self.child
                .clone()
                .cached(StyleRefinement::default().size(px(100.)))
        }
    }

    #[derive(Default)]
    struct InspectorTestView {
        child_widths: Rc<RefCell<Vec<Pixels>>>,
    }

    impl Render for InspectorTestView {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            let child_widths = self.child_widths.clone();
            div()
                .on_children_prepainted(move |bounds, _, _| {
                    *child_widths.borrow_mut() =
                        bounds.iter().map(|bounds| bounds.size.width).collect();
                })
                .with_dynamic_prepaint_order(|_, _| SmallVec::from_iter([2, 0, 1]))
                .id("inspector-root")
                .flex()
                .children((0..3).map(|_| div().size(px(10.)).flex_shrink_0()))
        }
    }

    #[gpui::test]
    fn removing_the_hovered_element_clears_inspector_state(cx: &mut TestAppContext) {
        struct Target(bool);

        impl Render for Target {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                if self.0 {
                    div().id("target").size(px(40.)).into_any_element()
                } else {
                    crate::Empty.into_any_element()
                }
            }
        }

        let state_count = Rc::new(std::cell::Cell::new(0));
        cx.update(|cx| {
            let state_count = state_count.clone();
            cx.set_inspector_renderer(Box::new(move |inspector, window, cx| {
                let states = inspector.render_inspector_states(window, cx);
                state_count.set(states.len());
                div().children(states).into_any_element()
            }));
            cx.register_inspector_element(|_, _| {
                |_, _: &DivInspectorState, _: &mut Window, _: &mut App| div()
            });
        });

        let (target, mut cx) = cx.add_window_view(|_, _| Target(true));
        cx.update(|window, cx| window.toggle_inspector(cx));
        cx.run_until_parked_with_frame();
        cx.simulate_mouse_move(point(px(20.), px(20.)), None, Modifiers::none());
        cx.run_until_parked_with_frame();
        assert_eq!(state_count.get(), 1);

        cx.simulate_mouse_move(point(px(60.), px(20.)), None, Modifiers::none());
        cx.update(|window, _| window.refresh());
        cx.run_until_parked_with_frame();
        assert_eq!(state_count.get(), 1);

        cx.simulate_mouse_move(point(px(20.), px(20.)), None, Modifiers::none());
        cx.update(|_, cx| {
            target.update(cx, |target, cx| {
                target.0 = false;
                cx.notify();
            });
        });
        cx.run_until_parked_with_frame();

        cx.update(|window, cx| {
            let inspector = window.inspector.as_ref().expect("open inspector").read(cx);
            assert!(inspector.is_picking());
            assert_eq!(inspector.active_element_id(), None);
        });
        cx.run_until_parked_with_frame();
        assert_eq!(state_count.get(), 0);
    }

    fn assert_closed_inspector(window: AnyWindowHandle, cx: &mut TestAppContext) {
        cx.update_window(window, |root, window, cx| {
            window.draw(cx).clear(cx);
            window.draw(cx).clear(cx);
            let root = root.downcast::<InspectorTestRoot>().expect("test root");
            assert_eq!(
                root.read(cx)
                    .child
                    .read(cx)
                    .child_widths
                    .borrow()
                    .as_slice(),
                &[px(10.); 3]
            );
            assert_eq!(
                window.rendered_frame.next_inspector_instance_ids.capacity(),
                0
            );
            assert_eq!(window.rendered_frame.inspector_hitboxes.capacity(), 0);
        })
        .expect("closed inspector has no bookkeeping and no style overrides");
    }
}

#[cfg(test)]
mod window_handle_root_tests {
    use crate::{
        App, AppAccessError, AppContext as _, Context, Empty, Render, TestAppContext, Window,
        WindowHandle,
    };

    struct Root(u32);

    impl Render for Root {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl crate::IntoElement {
            Empty
        }
    }

    fn assert_root_lookup_fails<V: Render + 'static>(handle: WindowHandle<V>, cx: &mut App) {
        assert!(handle.read(cx).is_err());
        assert!(handle.entity(cx).is_err());
        assert!(
            handle
                .read_with(cx, |_, _| panic!("unexpected root read"))
                .is_err()
        );
        assert!(handle.root(cx).is_err());
    }

    #[gpui::test]
    fn root_reads_without_updating(cx: &mut TestAppContext) {
        let handle = cx.add_window(|_, _| Root(42));
        let mut async_cx = cx.to_async();
        cx.read(|cx| {
            let entity = handle.entity(&async_cx).unwrap();
            assert_eq!(handle.root(&mut async_cx).unwrap(), entity);
            assert!(std::ptr::eq(handle.read(cx).unwrap(), entity.read(cx)));
            assert_eq!(handle.read_with(&async_cx, |root, _| root.0).unwrap(), 42);
        });
        cx.update(|_| {
            let error = handle.root(&mut async_cx).unwrap_err();
            assert!(matches!(
                error.downcast_ref::<AppAccessError>(),
                Some(AppAccessError::Borrowed { .. })
            ));
        });
    }

    #[gpui::test]
    fn root_reads_fail_while_window_is_on_stack(cx: &mut TestAppContext) {
        let handle = cx.add_window(|_, _| Root(42));
        cx.update_window(handle.into(), |_, _, cx| {
            assert_root_lookup_fails(handle, cx)
        })
        .unwrap();
        assert_eq!(handle.read_with(cx, |root, _| root.0).unwrap(), 42);
    }

    #[gpui::test]
    fn root_reads_fail_after_window_closes(cx: &mut TestAppContext) {
        let handle = cx.add_window(|_, _| Root(42));
        let _other = cx.add_window(|_, _| Empty);
        cx.update_window(handle.into(), |_, window, _| window.remove_window())
            .unwrap();
        cx.update(|cx| assert_root_lookup_fails(handle, cx));
    }

    #[gpui::test]
    fn root_reads_use_the_current_root_type(cx: &mut TestAppContext) {
        let handle = cx.add_window(|_, _| Empty);
        let root = cx
            .update_window(handle.into(), |_, window, cx| {
                window.replace_root(cx, |_, _| Root(42))
            })
            .unwrap();
        cx.update(|cx| {
            assert_root_lookup_fails(handle, cx);
            let handle = WindowHandle::<Root>::new(handle.window_id());
            assert_eq!(handle.entity(cx).unwrap(), root);
            assert_eq!(handle.read(cx).unwrap().0, 42);
        });
    }
}
