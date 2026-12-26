use crate::{
    AnyElement, AnyView, App, AppContext, AvailableSpace, Context, CursorStyle, DragPicture, Empty,
    ExternalContent, ExternalDragPayload, ExternalPaths, IntoElement, Pixels, Point, Render,
    Window, WindowId,
};
use std::{any::Any, mem, sync::Arc};

/// Contains state associated with an active drag operation, started by dragging an element
/// within the window or by dragging into the app from the underlying platform.
pub struct AnyDrag {
    /// The view used to render this drag
    pub view: AnyView,

    /// The value of the dragged item, to be dropped
    pub value: Arc<dyn Any>,

    /// This is used to render the dragged item in the same place
    /// on the original element that the drag was initiated
    pub cursor_offset: Point<Pixels>,

    /// The cursor style to use while dragging
    pub cursor_style: Option<CursorStyle>,

    /// Resolves the payload to offer the platform if the drag leaves the window.
    /// Invoked at most once per drag gesture, at promotion time.
    pub external_payload_source: Option<ExternalDragPayloadSource>,
}

/// Lazily resolves the payload handed to the platform when an internal drag is
/// promoted to a native drag session.
pub type ExternalDragPayloadSource =
    Box<dyn FnOnce(&mut Window, &mut App) -> Option<ExternalDragPayload> + 'static>;

#[derive(Default)]
pub(super) struct DragState {
    active: Option<ActiveDrag>,
    /// Whether a callback runs that the active drag is hidden from. Stopping the drag clears it.
    hidden: bool,
    platform: Option<PlatformDrag>,
    /// The window that last received the pointer. Other windows only know where it used to be.
    pointer_window: Option<WindowId>,
    /// Incremented whenever a local or external drag activates.
    generation: u64,
}

struct ActiveDrag {
    owner: DragOwner,
    item: AnyDrag,
    /// Whether the source delivers what it offers only after the drop.
    is_undelivered: bool,
}

/// Decides which window's closing ends an active drag.
#[derive(Clone, Copy)]
enum DragOwner {
    /// The window that the item was dragged from.
    Source(WindowId),
    /// The window that files from another application were last dragged into.
    ExternalTarget(WindowId),
    /// Once promoted, the platform session tracks its own source window.
    PlatformSession,
}

impl DragOwner {
    fn window(self, platform: Option<&PlatformDrag>) -> Option<WindowId> {
        match self {
            Self::Source(window) | Self::ExternalTarget(window) => Some(window),
            Self::PlatformSession => platform.map(|drag| drag.source_window),
        }
    }
}

struct PlatformDrag {
    source_window: WindowId,
    state: PlatformDragState,
    /// Whether the platform draws the picture of the drag, over the source window too.
    shows_picture: bool,
}

enum PlatformDragState {
    Suspended(AnyDrag),
    /// A drop can consume the active drag before the platform ends the session.
    RestoredInSourceWindow,
}

impl Render for ExternalPaths {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        // the platform will render icons for the dragged files
        Empty
    }
}

impl Render for ExternalContent {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        Empty
    }
}

#[cfg(test)]
mod typed_drag_tests;

impl App {
    /// Is there currently something being dragged?
    pub fn has_active_drag(&self) -> bool {
        self.drag.active.is_some()
    }

    /// Whether GPUI draws something at the pointer for the active drag. The platform draws the
    /// files that another application drags, and the picture that a drag of ours gave it.
    pub(crate) fn draws_drag_preview(&self) -> bool {
        let platform_shows_picture = || {
            let platform = self.drag.platform.as_ref();
            platform.is_some_and(|drag| drag.shows_picture)
        };
        self.drag
            .active
            .as_ref()
            .is_some_and(|drag| match drag.owner {
                DragOwner::Source(_) => true,
                DragOwner::ExternalTarget(_) => false,
                DragOwner::PlatformSession => !platform_shows_picture(),
            })
    }

    /// Gets the cursor style of the currently active drag operation.
    pub fn active_drag_cursor_style(&self) -> Option<CursorStyle> {
        self.drag
            .active
            .as_ref()
            .and_then(|drag| drag.item.cursor_style)
    }

    /// Stops active drag and clears any related effects.
    pub fn stop_active_drag(&mut self, window: &mut Window) -> bool {
        let was_hidden = mem::take(&mut self.drag.hidden);
        if self.drag.active.take().is_none() && !was_hidden {
            return false;
        }
        if self.drag.platform.as_ref().is_some_and(|drag| {
            drag.source_window == window.window_handle().window_id()
                && matches!(&drag.state, PlatformDragState::RestoredInSourceWindow)
        }) {
            self.drag.platform = None;
        }
        self.refresh_drag_windows(window);
        true
    }

    /// Ends a drag that began in one of the app's windows, without a drop.
    pub(crate) fn cancel_local_drag(&mut self, window: &mut Window) {
        if let Some(ActiveDrag {
            owner: DragOwner::Source(source_window),
            ..
        }) = self.drag.active
        {
            self.stop_active_drag(window);
            if let Some(Some(source_window)) = self.windows.get_mut(source_window) {
                source_window.forget_pressed_buttons();
            }
        }
    }

    /// Sets the cursor style for the currently active drag operation.
    pub fn set_active_drag_cursor_style(
        &mut self,
        cursor_style: CursorStyle,
        window: &mut Window,
    ) -> bool {
        // Drag move listeners set the style on every event, mostly the one it already has.
        if self.active_drag_cursor_style() == Some(cursor_style) {
            return true;
        }
        let Some(drag) = &mut self.drag.active else {
            return false;
        };
        drag.item.cursor_style = Some(cursor_style);
        self.refresh_drag_windows(window);
        true
    }

    /// Redraws `window` and the window that shows the drag, which can be another one.
    fn refresh_drag_windows(&mut self, window: &mut Window) {
        window.refresh();
        let window_id = window.window_handle().window_id();
        if let Some(pointer_window) = self.drag.pointer_window.filter(|id| *id != window_id)
            && let Some(Some(pointer_window)) = self.windows.get_mut(pointer_window)
        {
            pointer_window.refresh();
        }
    }

    pub(crate) fn active_drag_value(&self) -> Option<&Arc<dyn Any>> {
        self.drag.active.as_ref().map(|drag| &drag.item.value)
    }

    pub(crate) fn drag_generation(&self) -> u64 {
        self.drag.generation
    }

    pub(crate) fn start_local_drag(&mut self, source_window: WindowId, item: AnyDrag) {
        self.drag.generation = self.drag.generation.wrapping_add(1);
        self.drag.active = Some(ActiveDrag {
            owner: DragOwner::Source(source_window),
            item,
            is_undelivered: false,
        });
    }

    pub(super) fn close_drag_window(&mut self, window_id: WindowId) {
        let platform = self.drag.platform.as_ref();
        if self
            .drag
            .active
            .as_ref()
            .is_some_and(|drag| drag.owner.window(platform) == Some(window_id))
        {
            self.drag.active = None;
            self.refresh_windows();
        }
        self.drag
            .platform
            .take_if(|drag| drag.source_window == window_id);
    }

    pub(crate) fn move_drag_pointer(&mut self, window_id: WindowId) {
        let previous = self.drag.pointer_window.replace(window_id);
        if self.has_active_drag()
            && let Some(previous) = previous.filter(|previous| *previous != window_id)
            && let Some(Some(window)) = self.windows.get_mut(previous)
        {
            window.refresh();
        }
    }

    pub(crate) fn prepaint_drag_preview(&mut self, window: &mut Window) -> Option<AnyElement> {
        let window_id = window.window_handle().window_id();
        if window.pointer_left || self.drag.pointer_window.is_some_and(|id| id != window_id) {
            return None;
        }
        let draws_preview = self.draws_drag_preview();
        self.with_active_drag_hidden(|drag, cx| {
            let mut element = if draws_preview {
                drag.view.clone().into_any_element()
            } else {
                Empty.into_any_element()
            };
            let offset = window.mouse_position() - drag.cursor_offset;
            element.prepaint_as_root(offset, AvailableSpace::min_size(), window, cx);
            element
        })
    }

    /// Evaluates drag-over styles with the drag hidden from callbacks, then restores it.
    pub(crate) fn style_drag_over(
        &mut self,
        style: impl FnOnce(&dyn Any, &mut App),
    ) -> Option<Option<CursorStyle>> {
        self.with_active_drag_hidden(|drag, cx| {
            style(drag.value.as_ref(), cx);
            drag.cursor_style
        })
    }

    pub(crate) fn with_active_drag_hidden<R>(
        &mut self,
        callback: impl FnOnce(&AnyDrag, &mut Self) -> R,
    ) -> Option<R> {
        let drag = self.drag.active.take()?;
        self.drag.hidden = true;
        let result = callback(&drag.item, self);
        let was_stopped = !mem::take(&mut self.drag.hidden);
        // The callback can stop the drag or start another one, which stays.
        if was_stopped || self.drag.active.is_some() {
            return None;
        }
        // The window can close or the platform session can end while the drag is hidden.
        if drag
            .owner
            .window(self.drag.platform.as_ref())
            .is_none_or(|id| !self.windows.contains_key(id))
        {
            self.refresh_windows();
            return None;
        }
        self.drag.active = Some(drag);
        Some(result)
    }

    /// Consumes the drag before dispatching drop listeners.
    /// The platform session, if any, remains until the platform ends it.
    pub(crate) fn dispatch_drag_drop(
        &mut self,
        dispatch: impl FnOnce(&dyn Any, &mut Self),
    ) -> Option<()> {
        let drag = self.drag.active.take()?;
        dispatch(drag.item.value.as_ref(), self);
        Some(())
    }

    pub(crate) fn finish_mouse_drag(&mut self, window: &mut Window) {
        if self.has_active_drag() {
            self.drag.active = None;
            window.refresh();
        }
    }

    pub(crate) fn promote_active_drag(
        &mut self,
        window: &mut Window,
        start_platform_drag: impl FnOnce(&mut Window, &ExternalDragPayload) -> bool,
    ) {
        let Some(payload_source) = self
            .drag
            .active
            .as_mut()
            .and_then(|drag| drag.item.external_payload_source.take())
        else {
            return;
        };
        let Some(payload) = payload_source(window, self) else {
            return;
        };
        if !start_platform_drag(window, &payload) {
            return;
        }
        let Some(drag) = self.drag.active.take() else {
            return;
        };
        self.drag.platform = Some(PlatformDrag {
            source_window: window.window_handle().window_id(),
            state: PlatformDragState::Suspended(drag.item),
            shows_picture: payload.picture().is_some_and(DragPicture::can_be_shown),
        });
        window.refresh();
    }

    /// Ends a drag that was dropped, but whose source has not delivered it yet. The next drag can
    /// begin before it does, and the mouse is free for something else.
    pub(crate) fn abandon_undelivered_drag(&mut self) -> bool {
        self.drag
            .active
            .take_if(|drag| {
                matches!(drag.owner, DragOwner::ExternalTarget(_)) && drag.is_undelivered
            })
            .is_some()
    }

    /// Whether another application drags a value of the type over a window.
    pub(crate) fn is_external_drag<T: 'static>(&self) -> bool {
        self.drag.active.as_ref().is_some_and(|drag| {
            matches!(drag.owner, DragOwner::ExternalTarget(_)) && drag.item.value.is::<T>()
        })
    }

    /// Starts an external drag of something that its source delivers only after the drop.
    pub(crate) fn enter_undelivered_drag<T: Render + Clone>(
        &mut self,
        window_id: WindowId,
        position: Point<Pixels>,
        value: T,
    ) {
        self.enter_platform_file_drag(window_id, position, value);
        if let Some(drag) = &mut self.drag.active {
            drag.is_undelivered = matches!(drag.owner, DragOwner::ExternalTarget(_));
        }
    }

    /// `value` is what an external drag carries, [`ExternalPaths`] or [`ExternalContent`].
    ///
    /// [`ExternalPaths`]: crate::ExternalPaths
    pub(crate) fn enter_platform_file_drag<T: Render + Clone>(
        &mut self,
        window_id: WindowId,
        position: Point<Pixels>,
        value: T,
    ) {
        self.abandon_undelivered_drag();
        // The platform can enter another window before it reports the source exit.
        if let Some(platform) = &self.drag.platform
            && platform.source_window != window_id
            && self
                .drag
                .active
                .as_ref()
                .is_some_and(|drag| matches!(drag.owner, DragOwner::PlatformSession))
        {
            self.exit_platform_file_drag(platform.source_window);
        }

        let (owner, item) = if let Some(drag) = self.restore_platform_drag(window_id) {
            (DragOwner::PlatformSession, drag)
        } else if let Some(drag) = &mut self.drag.active {
            match &mut drag.owner {
                DragOwner::ExternalTarget(target) => *target = window_id,
                DragOwner::Source(_) | DragOwner::PlatformSession => {}
            }
            return;
        } else {
            (
                DragOwner::ExternalTarget(window_id),
                AnyDrag {
                    value: Arc::new(value.clone()),
                    view: self.new(|_| value).into(),
                    cursor_offset: position,
                    cursor_style: None,
                    external_payload_source: None,
                },
            )
        };
        self.drag.generation = self.drag.generation.wrapping_add(1);
        self.drag.active = Some(ActiveDrag {
            owner,
            item,
            is_undelivered: false,
        });
    }

    fn restore_platform_drag(&mut self, window_id: WindowId) -> Option<AnyDrag> {
        let platform_drag = self
            .drag
            .platform
            .as_mut()
            .filter(|drag| drag.source_window == window_id)?;
        match mem::replace(
            &mut platform_drag.state,
            PlatformDragState::RestoredInSourceWindow,
        ) {
            PlatformDragState::Suspended(drag) => Some(drag),
            PlatformDragState::RestoredInSourceWindow => None,
        }
    }

    pub(crate) fn exit_platform_file_drag(&mut self, window_id: WindowId) {
        match self.drag.active.as_ref().map(|drag| drag.owner) {
            Some(DragOwner::ExternalTarget(target)) if target == window_id => {
                self.drag.active = None;
            }
            Some(DragOwner::PlatformSession) => {
                if let Some(platform_drag) = &mut self.drag.platform
                    && platform_drag.source_window == window_id
                    && matches!(
                        platform_drag.state,
                        PlatformDragState::RestoredInSourceWindow
                    )
                    && let Some(drag) = self.drag.active.take()
                {
                    platform_drag.state = PlatformDragState::Suspended(drag.item);
                }
            }
            _ => {}
        }
    }

    pub(crate) fn end_platform_drag(&mut self, source_window: WindowId) -> bool {
        if !self
            .drag
            .platform
            .as_ref()
            .is_some_and(|drag| drag.source_window == source_window)
        {
            return false;
        }
        self.drag.platform = None;
        self.drag.active = None;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        AnyWindowHandle, Bounds, DevicePixels, FileDragPaths, FileDropEvent, ImageFrame,
        InteractiveElement, RenderImage, Styled, TestAppContext, div, point, px, size,
    };
    use std::{cell::Cell, path::PathBuf, rc::Rc};

    #[gpui::test]
    fn closing_source_during_drag_over_discards_restored_drag(cx: &mut TestAppContext) {
        let source = cx.add_window(|_, _| Empty);
        cx.update(|cx| {
            let source_window = source.window_id();
            cx.drag.platform = Some(PlatformDrag {
                source_window,
                state: PlatformDragState::Suspended(AnyDrag {
                    view: cx.new(|_| Empty).into(),
                    value: Arc::new(()),
                    cursor_offset: Point::default(),
                    cursor_style: None,
                    external_payload_source: None,
                }),
                shows_picture: false,
            });
            cx.enter_platform_file_drag(source_window, Point::default(), ExternalPaths::default());
            assert!(cx.has_active_drag());

            cx.style_drag_over(|_, cx| {
                source
                    .update(cx, |_, window, _| window.remove_window())
                    .unwrap();
            });
            assert!(!cx.has_active_drag());
        });
    }

    #[gpui::test]
    fn stopping_hidden_drag_during_callback_is_not_restored(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| Empty);
        cx.update(|cx| {
            let source_window = window.window_id();
            let window_handle: AnyWindowHandle = window.into();
            let make_drag = |cx: &mut App, value: u32| AnyDrag {
                view: cx.new(|_| Empty).into(),
                value: Arc::new(value),
                cursor_offset: Point::default(),
                cursor_style: None,
                external_payload_source: None,
            };

            let drag = make_drag(cx, 1);
            cx.start_local_drag(source_window, drag);
            let result = cx.style_drag_over(|_, cx| {
                assert!(!cx.has_active_drag());
                assert!(
                    window_handle
                        .update(cx, |_, window, cx| cx.stop_active_drag(window))
                        .unwrap()
                );
                assert!(!cx.has_active_drag());
            });
            assert!(result.is_none());
            assert!(!cx.has_active_drag());

            let drag = make_drag(cx, 2);
            cx.start_local_drag(source_window, drag);
            cx.with_active_drag_hidden(|_, cx| {
                let drag = make_drag(cx, 3);
                cx.start_local_drag(source_window, drag);
            });
            assert!(cx.has_active_drag());
            assert_eq!(
                cx.active_drag_value()
                    .and_then(|value| value.downcast_ref::<u32>().copied()),
                Some(3)
            );
        });
    }

    #[gpui::test]
    fn a_drag_that_comes_back_shows_either_its_view_or_its_picture(cx: &mut TestAppContext) {
        struct Preview(Rc<Cell<usize>>);

        impl Render for Preview {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                self.0.set(self.0.get() + 1);
                Empty
            }
        }

        let cx = &mut cx.add_empty_window();
        let pictured = |width| DragPicture {
            image: RenderImage::from_frames([ImageFrame::from_bgra(
                1,
                1,
                vec![255; 4],
                Default::default(),
            )
            .unwrap()])
            .into(),
            bounds: Bounds::new(point(0, 0), size(width, 1)).map(DevicePixels),
        };
        for (picture, draws_view) in [
            (None, true),
            (Some(pictured(1)), false),
            // The platform can't show it.
            (Some(pictured(0)), true),
        ] {
            let views = Rc::new(Cell::new(0));
            cx.update(|window, cx| {
                let files = FileDragPaths::new([("/file.txt".into(), false)]);
                let files = match picture {
                    Some(picture) => files.with_picture(picture),
                    None => files,
                };
                let item = AnyDrag {
                    view: cx.new(|_| Preview(views.clone())).into(),
                    value: Arc::new(()),
                    cursor_offset: Point::default(),
                    cursor_style: None,
                    external_payload_source: Some(Box::new(|_, _| {
                        Some(ExternalDragPayload::Files(files))
                    })),
                };
                cx.start_local_drag(window.window_handle().window_id(), item);
                assert!(cx.draws_drag_preview());
                window.draw(cx).clear(cx);
                assert_eq!(views.take(), 1);
                cx.promote_active_drag(window, |_, _| true);
                assert!(!cx.draws_drag_preview());
            });
            cx.simulate_event(FileDropEvent::Entered {
                position: point(px(20.), px(20.)),
                paths: ExternalPaths::default(),
            });
            cx.update(|window, cx| {
                assert!(cx.has_active_drag());
                assert_eq!(cx.draws_drag_preview(), draws_view);
                views.take();
                window.draw(cx).clear(cx);
                assert_eq!(views.take(), usize::from(draws_view));
            });
            cx.simulate_event(FileDropEvent::Ended);
        }
    }

    #[gpui::test]
    fn promoted_drag_enters_target_before_source_exit(cx: &mut TestAppContext) {
        struct Target(Option<ExternalPaths>);

        impl Render for Target {
            fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
                div()
                    .size_full()
                    .on_drop(cx.listener(|this, paths: &ExternalPaths, _, _| {
                        this.0 = Some(paths.clone());
                    }))
            }
        }

        let mut source_cx = cx.clone();
        let source = &mut source_cx.add_empty_window();
        let (view, mut target) = cx.add_window_view(|_, _| Target(None));
        let target = &mut target;
        let path = "file.txt";
        let paths = ExternalPaths([PathBuf::from(path)].into_iter().collect());
        let position = point(px(20.), px(20.));
        let enter = || FileDropEvent::Entered {
            position,
            paths: paths.clone(),
        };
        source.update(|window, cx| {
            let item = AnyDrag {
                view: cx.new(|_| Empty).into(),
                value: Arc::new(path),
                cursor_offset: position,
                cursor_style: None,
                external_payload_source: Some(Box::new(move |_, _| {
                    let files = FileDragPaths::new([(path.into(), false)]);
                    Some(ExternalDragPayload::Files(files))
                })),
            };
            cx.start_local_drag(window.window_handle().window_id(), item);
            cx.promote_active_drag(window, |_, _| true);
        });

        source.simulate_event(enter());
        target.simulate_event(enter());
        source.simulate_event(FileDropEvent::Exited);
        target.update(|_, cx| {
            assert!(cx.has_active_drag());
            assert_eq!(cx.active_drag_value().unwrap().downcast_ref(), Some(&paths));
        });

        source.simulate_event(enter());
        source.update(|_, cx| {
            assert_eq!(cx.active_drag_value().unwrap().downcast_ref(), Some(&path));
        });
        target.simulate_event(enter());
        source.simulate_event(FileDropEvent::Exited);
        target.simulate_event(FileDropEvent::Submit { position });
        target.update(|_, cx| assert_eq!(view.read(cx).0.as_ref(), Some(&paths)));
    }
}
