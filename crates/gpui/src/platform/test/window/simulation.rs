//! Controls and inspection of simulated windows for tests. Benchmarks don't compile this.

use super::{TestWindow, TestWindowState};
use crate::{
    Bounds, Decorations, DisplayId, FileDropEvent, Pixels, PlatformInput, PlatformWindow as _,
    Point, RequestFrameOptions, WindowVisibility, platform::test::TestDisplay,
};
#[cfg(test)]
use crate::{
    KeyDownEvent, NativeViewId, Size, TextInputConfiguration, TextInputStateChange,
    WindowAppearance, WindowControlArea, WindowInsets,
};
use std::{path::PathBuf, rc::Rc};

impl TestWindowState {
    /// Remembers the pointer and modifier state that native windows can query
    /// from the OS at any time.
    fn track_input(&mut self, event: &PlatformInput) {
        let (position, modifiers) = match event {
            PlatformInput::MouseDown(event) => (event.position, event.modifiers),
            PlatformInput::MouseUp(event) => (event.position, event.modifiers),
            PlatformInput::MousePressure(event) => (event.position, event.modifiers),
            PlatformInput::MouseMove(event) => (event.position, event.modifiers),
            PlatformInput::MouseExited(event) => (event.position, event.modifiers),
            PlatformInput::Scroll(event) => (event.position, event.modifiers),
            PlatformInput::Pinch(event) => (event.position, event.modifiers),
            PlatformInput::FileDrop(
                FileDropEvent::Entered { position, paths: _ }
                | FileDropEvent::ContentEntered { position, kinds: _ }
                | FileDropEvent::Pending { position }
                | FileDropEvent::Submit { position }
                | FileDropEvent::ContentSubmit { position, item: _ }
                | FileDropEvent::PromiseEntered { position, paths: _ }
                | FileDropEvent::PromiseSubmit { position, paths: _ },
            ) => (*position, self.modifiers),
            PlatformInput::ModifiersChanged(event) => {
                self.capslock = event.capslock;
                (self.mouse_position, event.modifiers)
            }
            PlatformInput::KeyDown(_)
            | PlatformInput::KeyUp(_)
            | PlatformInput::FileDrop(FileDropEvent::Exited | FileDropEvent::Ended)
            | PlatformInput::LongPress(_)
            | PlatformInput::TouchDrag(_)
            | PlatformInput::BackGesture(_)
            | PlatformInput::Touch(_) => return,
        };
        self.mouse_position = position;
        self.modifiers = modifiers;
    }
}

impl TestWindow {
    pub(crate) fn title(&self) -> Option<String> {
        self.0.lock().title.clone()
    }

    pub(crate) fn document_path(&self) -> Option<PathBuf> {
        self.0.lock().document_path.clone()
    }

    pub(crate) fn previewed_file(&self) -> Option<(PathBuf, Vec<crate::KeybindingKeystroke>)> {
        self.0.lock().previewed_file.clone()
    }

    pub(crate) fn simulate_should_close(&self) -> bool {
        let callbacks = self.callbacks();
        callbacks
            .should_close
            .with(|callback| callback())
            .unwrap_or(true)
    }

    /// Requests an immediate redraw and presentation even when no frame is scheduled.
    /// Call between app updates. This does not drain tasks or advance virtual time.
    pub fn force_frame(&self) {
        self.simulate_frame_request(RequestFrameOptions {
            force_render: true,
            require_presentation: true,
            ..Default::default()
        });
    }

    /// Deliver one pending tick, bypassing only the inactive-window interval.
    /// Returns whether a tick was delivered, not whether the window needed a redraw.
    /// Call between updates. This does not drain tasks or advance virtual time.
    pub fn simulate_scheduled_frame(&self) -> bool {
        self.frame_scheduled()
            && self.simulate_frame_request(RequestFrameOptions {
                bypass_inactive_throttling: true,
                ..Default::default()
            })
    }

    /// Changes the window's visibility and notifies the application.
    pub fn simulate_visibility_change(&self, visibility: WindowVisibility) {
        self.0.lock().visibility = visibility;
        self.callbacks()
            .visibility_change
            .with(|callback| callback(visibility));
    }

    /// The display that the platform was asked to open the window on.
    #[cfg(test)]
    pub(crate) fn requested_display_id(&self) -> Option<DisplayId> {
        self.0.lock().requested_display_id
    }

    /// The placement that the platform was asked for, if the window is an anchored popup.
    #[cfg(test)]
    pub(crate) fn requested_popup(&self) -> Option<crate::popup::PopupOptions> {
        self.0.lock().requested_popup.clone()
    }

    /// Where the input method was last told that the caret is.
    #[cfg(test)]
    pub(crate) fn ime_position(&self) -> Option<Bounds<Pixels>> {
        self.0.lock().ime_position
    }

    /// The region the application last limited input to.
    #[cfg(test)]
    pub(crate) fn input_region(&self) -> Option<Vec<Bounds<Pixels>>> {
        self.0.lock().input_region.clone()
    }

    /// The width of the invisible decorations the application last asked for.
    #[cfg(test)]
    pub(crate) fn client_inset(&self) -> Option<Pixels> {
        self.0.lock().client_inset
    }

    /// The minimum content size the application last asked for.
    #[cfg(test)]
    pub(crate) fn min_size(&self) -> Option<Size<Pixels>> {
        self.0.lock().min_size
    }

    /// The corner radii the application last asked for.
    #[cfg(all(
        test,
        any(target_os = "linux", target_os = "freebsd"),
        feature = "wayland"
    ))]
    pub(crate) fn client_corner_radii(&self) -> Option<crate::Corners<Pixels>> {
        self.0.lock().client_corner_radii
    }

    /// The exclusive zone the application last asked for.
    #[cfg(all(
        test,
        any(target_os = "linux", target_os = "freebsd"),
        feature = "wayland"
    ))]
    pub(crate) fn exclusive_zone(&self) -> Option<Pixels> {
        self.0.lock().exclusive_zone
    }

    /// Moves the window to the display with the given ID.
    pub fn simulate_move_to_display(&self, display_id: DisplayId) {
        self.0.lock().display = Rc::new(TestDisplay::with_id(display_id));
        self.callbacks().display_changed.with(|callback| callback());
    }

    /// Changes the visible viewport without resizing the window.
    pub fn simulate_visual_viewport_change(&self, bounds: Bounds<Pixels>) {
        self.0.lock().visual_viewport = Some(bounds);
        self.callbacks()
            .visual_viewport_changed
            .with(|callback| callback());
    }

    /// Simulates a display scale change through the resize callback, preserving logical bounds.
    pub fn simulate_scale_factor_change(&self, scale_factor: f32) {
        let size = {
            let mut lock = self.0.lock();
            lock.scale_factor = scale_factor;
            lock.bounds.size
        };
        self.simulate_resize(size);
    }

    /// Moves the pointer without an event, as when the window moves under it.
    #[cfg(test)]
    pub(crate) fn place_pointer(&self, position: Point<Pixels>) {
        self.0.lock().mouse_position = position;
    }

    /// Maximizes the window without a new size, which backends report as a move.
    #[cfg(test)]
    pub(crate) fn maximize_in_place(&self) {
        self.0.lock().is_maximized = true;
        self.callbacks().moved.with(|callback| callback());
    }

    /// Changes the window decorations and notifies the application.
    pub fn simulate_decorations_change(&self, decorations: Decorations) {
        self.0.lock().decorations = decorations;
        self.callbacks()
            .appearance_changed
            .with(|callback| callback());
    }

    /// Returns how many times [`PlatformWindow::draw`] has been called on this window.
    pub fn draw_count(&self) -> usize {
        self.0.lock().draw_count
    }

    /// Returns how many times the application asked to minimize this window.
    pub fn minimize_count(&self) -> usize {
        self.0.lock().minimize_count
    }

    /// Returns how many times the application handed a window move to the platform.
    pub fn window_move_count(&self) -> usize {
        self.0.lock().window_move_count
    }

    /// Returns where the application last asked to open the native window menu.
    pub fn window_menu_position(&self) -> Option<Point<Pixels>> {
        self.0.lock().window_menu_position
    }

    /// Reports a hover transition to the application. Does nothing if the state is unchanged.
    fn set_hovered(&self, hovered: bool) {
        {
            let mut state = self.0.lock();
            if state.hovered == hovered {
                return;
            }
            state.hovered = hovered;
        }
        self.callbacks()
            .hover_status_change
            .with(|callback| callback(hovered));
    }

    /// Updates the window's hover state from mouse moves and exits, then delivers the event.
    pub(crate) fn simulate_input(&self, event: PlatformInput) -> bool {
        match &event {
            PlatformInput::MouseMove(_) => self.set_hovered(true),
            PlatformInput::MouseExited(_) => self.set_hovered(false),
            // Native windows are entered by moving the pointer, before any other pointer input.
            PlatformInput::MouseDown(_)
            | PlatformInput::MouseUp(_)
            | PlatformInput::Scroll(_)
            | PlatformInput::Pinch(_)
            | PlatformInput::MousePressure(_)
            | PlatformInput::FileDrop(_)
            | PlatformInput::KeyDown(_)
            | PlatformInput::KeyUp(_)
            | PlatformInput::ModifiersChanged(_)
            | PlatformInput::Touch(_)
            | PlatformInput::LongPress(_)
            | PlatformInput::TouchDrag(_)
            | PlatformInput::BackGesture(_) => {}
        }
        let mut lock = self.0.lock();
        if let PlatformInput::MouseMove(_) = &event
            && let Some(platform) = lock.platform.upgrade()
        {
            platform.restore_cursor_visibility();
        }
        lock.track_input(&event);
        drop(lock);
        self.callbacks().dispatch_input(event)
    }
}

#[cfg(test)]
impl TestWindow {
    pub(crate) fn a11y_window_bounds(&self) -> Option<Bounds<Pixels>> {
        self.0.lock().a11y_window_bounds
    }

    pub(crate) fn simulate_subpixel_rendering_support(&self, supported: bool) {
        self.0.lock().supports_subpixel_rendering = supported;
    }

    pub(crate) fn simulate_close(&self) {
        let callback = self.callbacks().close.take();
        if let Some(callback) = callback {
            callback();
        }
    }

    pub(crate) fn simulate_insets_change(&self, insets: WindowInsets) {
        self.0.lock().insets = insets.clone();
        self.callbacks()
            .insets_changed
            .with(|callback| callback(insets));
    }

    pub(crate) fn virtual_keyboard_requests(&self) -> usize {
        self.0.lock().virtual_keyboard_requests
    }

    pub(crate) fn virtual_keyboard_dismissals(&self) -> usize {
        self.0.lock().virtual_keyboard_dismissals
    }

    /// Every [`TextInputConfiguration`] forwarded to this window, in order.
    pub(crate) fn text_input_configurations(&self) -> Vec<TextInputConfiguration> {
        self.0.lock().text_input_configurations.clone()
    }

    pub(crate) fn text_input_state_changes(&self) -> Vec<TextInputStateChange> {
        self.0.lock().text_input_state_changes.clone()
    }

    /// How many native views are attached to the window.
    pub(crate) fn attached_native_view_count(&self) -> usize {
        self.0.lock().attached_native_views.get()
    }

    /// The native view the window last gave keyboard input to.
    pub(crate) fn focused_native_view(&self) -> Option<NativeViewId> {
        self.0.lock().focused_native_view
    }

    /// Asks the window which native view a mouse event at `position` reaches.
    pub(crate) fn hit_test_native_view(&self, position: Point<Pixels>) -> Option<NativeViewId> {
        let callbacks = self.callbacks();
        callbacks
            .hit_test_native_view
            .with(|callback| callback(position))?
    }

    /// Acts as if the user pressed a key while a native view had keyboard input,
    /// and returns whether the window used the key before the view saw it.
    pub(crate) fn simulate_key_down_before_native_view(&self, event: KeyDownEvent) -> bool {
        let callbacks = self.callbacks();
        callbacks
            .key_down_before_native_view
            .with(|callback| callback(event))
            .unwrap_or(false)
    }

    /// Acts as if the user moved keyboard input to a native view through the platform.
    pub(crate) fn simulate_native_view_focused(&self, id: NativeViewId) {
        self.0.lock().focused_native_view = Some(id);
        self.callbacks()
            .native_view_focused
            .with(|callback| callback(id));
    }

    pub(crate) fn simulate_appearance_change(&self, appearance: WindowAppearance) {
        self.0.lock().appearance = appearance;
        self.callbacks()
            .appearance_changed
            .with(|callback| callback());
    }

    /// Returns how many times this window's frame waker has been invoked.
    pub(crate) fn frame_wake_count(&self) -> usize {
        self.0.lock().frame_wake_count.get()
    }

    /// Returns the window control under the pointer using the platform hit-test callback.
    pub(crate) fn simulate_window_control_hit_test(&self) -> Option<WindowControlArea> {
        let callbacks = self.callbacks();
        callbacks
            .hit_test_window_control
            .with(|callback| callback(self.mouse_position()))?
    }

    pub(crate) fn external_drag_files(&self) -> Vec<(PathBuf, bool)> {
        self.0.lock().external_drag_files.clone()
    }

    pub(crate) fn external_drag_text(&self) -> Option<crate::TextDrag> {
        self.0.lock().external_drag_text.clone()
    }

    pub(crate) fn set_start_external_drag_result(&self, result: bool) {
        self.0.lock().start_external_drag_result = result;
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
#[gpui::test]
fn accessibility_callbacks_refresh_the_window_and_deliver_actions_once(
    cx: &mut crate::TestAppContext,
) {
    use accesskit::Action::{Decrement, Increment};

    let (_, mut cx) = cx.add_window_view(|_, _| crate::EmptyView);
    cx.run_until_parked_with_frame();
    let callbacks = cx.platform_window().0.lock().a11y_callbacks.take().unwrap();
    let tree = (callbacks.activation)().unwrap();
    cx.run_until_parked_with_frame();
    let received = Rc::new(std::cell::RefCell::new(Vec::new()));
    cx.update(|window, _| {
        assert!(window.is_a11y_active());
        for action in [Increment, Decrement] {
            let received = received.clone();
            window.on_a11y_action(tree.focus, action, move |_, _, _| {
                received.borrow_mut().push(action);
            });
        }
    });
    let actions = [Increment, Decrement, Increment];
    for action in actions {
        (callbacks.action)(accesskit::ActionRequest {
            action,
            target_tree: tree.tree_id,
            target_node: tree.focus,
            data: None,
        });
    }
    assert!(received.borrow().is_empty());
    cx.run_until_parked();
    assert_eq!(*received.borrow(), actions);
    (callbacks.deactivation)();
    cx.run_until_parked_with_frame();
    cx.update(|window, _| assert!(!window.is_a11y_active()));
}
