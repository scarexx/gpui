use crate::{
    AnyWindowHandle, BackdropEffect, Bounds, Capslock, Decorations, DevicePixels, DisplayId,
    DrawOutcome, EffectBuild, EffectState, GpuSpecs, HeadlessAtlas, Modifiers, NativeViewId,
    Pixels, Platform, PlatformAtlas, PlatformDisplay, PlatformHeadlessRenderer, PlatformWindow,
    Point, PromptButton, RequestFrameOptions, Scene, Size, TextInputConfiguration,
    TextInputStateChange, WindowAppearance, WindowBackgroundAppearance, WindowBounds,
    WindowCallbacks, WindowInsets, WindowParams, WindowVisibility, platform::test::TestPlatform,
};
use gpui_util::ResultExt as _;
use parking_lot::Mutex;
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use std::{
    cell::Cell,
    path::PathBuf,
    rc::{Rc, Weak},
};

#[cfg(any(test, feature = "test-support"))]
mod simulation;

pub(super) struct TestWindowState {
    a11y_callbacks: Option<crate::A11yCallbacks>,
    a11y_window_bounds: Option<Bounds<Pixels>>,
    #[cfg(any(test, feature = "bench-support"))]
    a11y_tree_updates: usize,
    #[cfg(any(test, feature = "bench-support"))]
    last_a11y_tree_nodes: usize,
    bounds: Bounds<Pixels>,
    handle: AnyWindowHandle,
    display: Rc<dyn PlatformDisplay>,
    #[cfg(test)]
    requested_display_id: Option<DisplayId>,
    #[cfg(test)]
    requested_popup: Option<crate::popup::PopupOptions>,
    #[cfg(test)]
    ime_position: Option<Bounds<Pixels>>,
    #[cfg(test)]
    input_region: Option<Vec<Bounds<Pixels>>>,
    #[cfg(test)]
    client_inset: Option<Pixels>,
    #[cfg(test)]
    min_size: Option<Size<Pixels>>,
    #[cfg(all(
        test,
        any(target_os = "linux", target_os = "freebsd"),
        feature = "wayland"
    ))]
    client_corner_radii: Option<crate::Corners<Pixels>>,
    #[cfg(all(
        test,
        any(target_os = "linux", target_os = "freebsd"),
        feature = "wayland"
    ))]
    exclusive_zone: Option<Pixels>,
    title: Option<String>,
    #[cfg(target_os = "macos")]
    edited: bool,
    #[cfg(any(target_os = "macos", test, feature = "test-support"))]
    document_path: Option<std::path::PathBuf>,
    previewed_file: Option<(std::path::PathBuf, Vec<crate::KeybindingKeystroke>)>,
    platform: Weak<TestPlatform>,
    sprite_atlas: Rc<dyn PlatformAtlas>,
    renderer: Option<Box<dyn PlatformHeadlessRenderer>>,
    callbacks: Rc<WindowCallbacks>,
    attached_native_views: Rc<Cell<usize>>,
    focused_native_view: Option<NativeViewId>,
    visibility: WindowVisibility,
    hovered: bool,
    visual_viewport: Option<Bounds<Pixels>>,
    insets: WindowInsets,
    virtual_keyboard_requests: usize,
    virtual_keyboard_dismissals: usize,
    frame_wake_count: Rc<Cell<usize>>,
    frame_scheduled: Rc<Cell<bool>>,
    next_draw_outcome: Option<DrawOutcome>,
    keep_unchanged_frames: bool,
    draw_count: usize,
    text_input_configurations: Vec<TextInputConfiguration>,
    text_input_state_changes: Vec<TextInputStateChange>,
    /// Kept while fullscreen, so that leaving fullscreen returns to the maximized state.
    is_maximized: bool,
    is_fullscreen: bool,
    is_active: bool,
    mouse_position: Point<Pixels>,
    modifiers: Modifiers,
    capslock: Capslock,
    minimize_count: usize,
    window_move_count: usize,
    window_menu_position: Option<Point<Pixels>>,
    scale_factor: f32,
    appearance: WindowAppearance,
    background_appearance: WindowBackgroundAppearance,
    supports_subpixel_rendering: bool,
    decorations: Decorations,
    external_drag_files: Vec<(PathBuf, bool)>,
    external_drag_text: Option<crate::TextDrag>,
    start_external_drag_result: bool,
}

/// A simulated window. Only the original platform window owns the registration;
/// inspection handles share the state without extending the registration's lifetime.
pub struct TestWindow(
    pub(super) Rc<Mutex<TestWindowState>>,
    Option<(Weak<TestPlatform>, crate::WindowId)>,
);

impl Clone for TestWindow {
    fn clone(&self) -> Self {
        Self::from_state(self.0.clone())
    }
}

impl Drop for TestWindow {
    fn drop(&mut self) {
        if let Some((platform, id)) = self.1.take()
            && let Some(platform) = platform.upgrade()
        {
            platform.remove_window(id);
        }
    }
}

// Test windows are not backed by a real platform window, so there is no raw
// handle to report; `NotSupported` is `raw_window_handle`'s variant for exactly this.
impl HasWindowHandle for TestWindow {
    fn window_handle(
        &self,
    ) -> Result<raw_window_handle::WindowHandle<'_>, raw_window_handle::HandleError> {
        Err(raw_window_handle::HandleError::NotSupported)
    }
}

impl HasDisplayHandle for TestWindow {
    fn display_handle(
        &self,
    ) -> Result<raw_window_handle::DisplayHandle<'_>, raw_window_handle::HandleError> {
        Err(raw_window_handle::HandleError::NotSupported)
    }
}

impl TestWindow {
    pub(super) fn from_state(state: Rc<Mutex<TestWindowState>>) -> Self {
        Self(state, None)
    }

    #[cfg(feature = "bench-support")]
    pub(crate) fn take_gpu_stats(&self) -> anyhow::Result<crate::GpuStats> {
        match self.0.lock().renderer.as_mut() {
            Some(renderer) => renderer.take_gpu_stats(),
            None => Err(crate::GpuStatsUnsupported.into()),
        }
    }

    pub(crate) fn new(
        handle: AnyWindowHandle,
        params: WindowParams,
        platform: Weak<TestPlatform>,
        display: Rc<dyn PlatformDisplay>,
        renderer: Option<Box<dyn PlatformHeadlessRenderer>>,
    ) -> Self {
        let sprite_atlas: Rc<dyn PlatformAtlas> = match &renderer {
            Some(r) => r.sprite_atlas(),
            None => Rc::new(HeadlessAtlas::default()),
        };
        let registration = (platform.clone(), handle.window_id());
        let (is_maximized, is_fullscreen) = match params.window_bounds {
            WindowBounds::Windowed(_) => (false, false),
            WindowBounds::Maximized(_) => (true, false),
            WindowBounds::Fullscreen(_) => (false, true),
        };
        let state = TestWindowState {
            a11y_callbacks: None,
            a11y_window_bounds: None,
            #[cfg(any(test, feature = "bench-support"))]
            a11y_tree_updates: 0,
            #[cfg(any(test, feature = "bench-support"))]
            last_a11y_tree_nodes: 0,
            bounds: params.window_bounds.get_bounds(),
            display,
            #[cfg(test)]
            requested_display_id: params.display_id,
            #[cfg(test)]
            requested_popup: match params.kind {
                crate::WindowKind::AnchoredPopup(options) => Some(options),
                _ => None,
            },
            #[cfg(test)]
            ime_position: None,
            #[cfg(test)]
            input_region: None,
            #[cfg(test)]
            client_inset: None,
            #[cfg(test)]
            min_size: params.window_min_size,
            #[cfg(all(
                test,
                any(target_os = "linux", target_os = "freebsd"),
                feature = "wayland"
            ))]
            client_corner_radii: None,
            #[cfg(all(
                test,
                any(target_os = "linux", target_os = "freebsd"),
                feature = "wayland"
            ))]
            exclusive_zone: None,
            platform,
            handle,
            sprite_atlas,
            renderer,
            callbacks: Rc::default(),
            title: params
                .titlebar
                .and_then(|bar| bar.title)
                .map(|title| title.to_string()),
            #[cfg(target_os = "macos")]
            edited: false,
            #[cfg(any(target_os = "macos", test, feature = "test-support"))]
            document_path: None,
            previewed_file: None,
            visibility: WindowVisibility::Visible,
            hovered: false,
            visual_viewport: None,
            insets: WindowInsets::default(),
            virtual_keyboard_requests: 0,
            virtual_keyboard_dismissals: 0,
            attached_native_views: Rc::new(Cell::new(0)),
            focused_native_view: None,
            frame_wake_count: Rc::new(Cell::new(0)),
            frame_scheduled: Rc::default(),
            next_draw_outcome: None,
            keep_unchanged_frames: false,
            draw_count: 0,
            text_input_configurations: Vec::new(),
            text_input_state_changes: Vec::new(),
            is_maximized,
            is_fullscreen,
            is_active: false,
            mouse_position: Point::default(),
            modifiers: Modifiers::default(),
            capslock: Capslock::default(),
            minimize_count: 0,
            window_move_count: 0,
            window_menu_position: None,
            // Preserve the test platform's historical 2x default.
            scale_factor: 2.0,
            appearance: WindowAppearance::Light,
            background_appearance: WindowBackgroundAppearance::Opaque,
            supports_subpixel_rendering: false,
            decorations: Decorations::default(),
            external_drag_files: Vec::new(),
            external_drag_text: None,
            start_external_drag_result: false,
        };
        Self(Rc::new(Mutex::new(state)), Some(registration))
    }

    #[cfg(feature = "bench-support")]
    pub(crate) fn a11y_tree_update_stats(&self) -> (usize, usize) {
        let state = self.0.lock();
        (state.a11y_tree_updates, state.last_a11y_tree_nodes)
    }

    #[cfg(any(test, feature = "test-support", feature = "bench-support"))]
    pub(crate) fn simulate_accessibility_activation(&self) {
        let callbacks = self.0.lock().a11y_callbacks.take();
        if let Some(callbacks) = callbacks {
            (callbacks.activation)();
            self.0.lock().a11y_callbacks = Some(callbacks);
        }
    }

    /// Deliver a platform tick even without a pending request. Use default
    /// options to exercise normal frame pacing. Call between updates.
    pub fn simulate_frame_request(&self, options: RequestFrameOptions) -> bool {
        let requested = self.callbacks().request_frame.with(|callback| {
            self.0.lock().frame_scheduled.set(false);
            callback(options);
        });
        requested.is_some()
    }

    /// Returns whether a display tick is pending, even if no redraw is needed.
    pub fn frame_scheduled(&self) -> bool {
        self.0.lock().frame_scheduled.get()
    }

    /// Resizes the window in logical pixels and notifies the application.
    pub fn simulate_resize(&self, size: Size<Pixels>) {
        let scale_factor = self.scale_factor();
        self.0.lock().bounds.size = size;
        let callbacks = self.callbacks();
        callbacks
            .resize
            .with(|callback| callback(size, scale_factor));
    }

    pub(crate) fn simulate_active_status_change(&self, active: bool) {
        self.0.lock().is_active = active;
        let callbacks = self.callbacks();
        callbacks
            .active_status_change
            .with(|callback| callback(active));
    }

    /// Sets the [`DrawOutcome`] returned by the next [`PlatformWindow::draw`] call.
    #[cfg(all(test, feature = "profiler"))]
    pub(crate) fn set_next_draw_outcome(&self, outcome: DrawOutcome) {
        self.0.lock().next_draw_outcome = Some(outcome);
    }

    /// Makes every scene that isn't required to be presented count as already on screen.
    #[cfg(all(test, feature = "profiler"))]
    pub(crate) fn keep_unchanged_frames(&self, keep: bool) {
        self.0.lock().keep_unchanged_frames = keep;
    }

    /// Applies an application's request to change the window's geometry and
    /// notifies it from the foreground executor, as the native backends do.
    fn change_bounds(&self, bounds: Bounds<Pixels>, display: Option<Rc<dyn PlatformDisplay>>) {
        let (platform, size_changed, origin_changed, display_changed) = {
            let mut lock = self.0.lock();
            let display_changed = display.is_some_and(|display| {
                let changed = lock.display.id() != display.id();
                lock.display = display;
                changed
            });
            let prev = std::mem::replace(&mut lock.bounds, bounds);
            (
                lock.platform.upgrade(),
                prev.size != bounds.size,
                prev.origin != bounds.origin,
                display_changed,
            )
        };
        if !(size_changed || origin_changed || display_changed) {
            return;
        }
        let Some(platform) = platform else {
            return;
        };
        let state = Rc::downgrade(&self.0);
        platform
            .foreground_executor()
            .spawn(async move {
                let Some(state) = state.upgrade() else {
                    return;
                };
                let callbacks = state.lock().callbacks.clone();
                if display_changed {
                    callbacks.display_changed.with(|callback| callback());
                }
                if size_changed {
                    let (size, scale) = {
                        let lock = state.lock();
                        (lock.bounds.size, lock.scale_factor)
                    };
                    callbacks.resize.with(|callback| callback(size, scale));
                } else if origin_changed {
                    callbacks.moved.with(|callback| callback());
                }
            })
            .detach();
    }

    fn report_size_later(&self) {
        let Some(platform) = self.0.lock().platform.upgrade() else {
            return;
        };
        let window = self.clone();
        platform
            .foreground_executor()
            .spawn(async move {
                let size = window.bounds().size;
                window.simulate_resize(size);
            })
            .detach();
    }
}

impl PlatformWindow for TestWindow {
    fn a11y_init(&self, callbacks: crate::A11yCallbacks) {
        self.0.lock().a11y_callbacks = Some(callbacks);
    }

    #[cfg(any(test, feature = "bench-support"))]
    fn a11y_tree_update(&self, tree_update: accesskit::TreeUpdate) {
        let mut state = self.0.lock();
        state.a11y_tree_updates += 1;
        state.last_a11y_tree_nodes = tree_update.nodes.len();
    }

    fn a11y_update_window_bounds(&self) {
        let mut state = self.0.lock();
        state.a11y_window_bounds = Some(state.bounds);
    }

    fn visual_viewport_bounds(&self) -> Bounds<Pixels> {
        let state = self.0.lock();
        state
            .visual_viewport
            .unwrap_or_else(|| Bounds::new(Point::default(), state.bounds.size))
    }

    fn insets(&self) -> WindowInsets {
        self.0.lock().insets.clone()
    }

    fn show_soft_keyboard(&self) {
        self.0.lock().virtual_keyboard_requests += 1;
    }

    fn hide_soft_keyboard(&self) {
        self.0.lock().virtual_keyboard_dismissals += 1;
    }

    fn bounds(&self) -> Bounds<Pixels> {
        self.0.lock().bounds
    }

    fn window_bounds(&self) -> WindowBounds {
        let state = self.0.lock();
        if state.is_fullscreen {
            WindowBounds::Fullscreen(state.bounds)
        } else if state.is_maximized {
            WindowBounds::Maximized(state.bounds)
        } else {
            WindowBounds::Windowed(state.bounds)
        }
    }

    fn is_maximized(&self) -> bool {
        let state = self.0.lock();
        state.is_maximized && !state.is_fullscreen
    }

    fn content_size(&self) -> Size<Pixels> {
        self.bounds().size
    }

    fn resize(&mut self, size: Size<Pixels>) {
        let origin = self.bounds().origin;
        self.change_bounds(Bounds { origin, size }, None);
    }

    fn set_bounds(&mut self, bounds: Bounds<Pixels>, display_id: Option<DisplayId>) {
        if self.is_fullscreen() || self.is_maximized() {
            return;
        }
        let display = match display_id {
            Some(display_id) => {
                let platform = self.0.lock().platform.upgrade();
                let Some(display) =
                    platform.and_then(|p| p.displays().into_iter().find(|d| d.id() == display_id))
                else {
                    return;
                };
                Some(display)
            }
            None => None,
        };
        self.change_bounds(bounds, display);
    }

    fn scale_factor(&self) -> f32 {
        self.0.lock().scale_factor
    }

    fn appearance(&self) -> WindowAppearance {
        self.0.lock().appearance
    }

    fn display(&self) -> Option<std::rc::Rc<dyn crate::PlatformDisplay>> {
        Some(self.0.lock().display.clone())
    }

    fn mouse_position(&self) -> Point<Pixels> {
        self.0.lock().mouse_position
    }

    fn modifiers(&self) -> Modifiers {
        self.0.lock().modifiers
    }

    fn capslock(&self) -> Capslock {
        self.0.lock().capslock
    }

    fn set_text_input_configuration(&mut self, configuration: TextInputConfiguration) {
        self.0.lock().text_input_configurations.push(configuration);
    }

    fn text_input_state_changed(&self, change: TextInputStateChange) {
        self.0.lock().text_input_state_changes.push(change);
    }

    fn prompt(
        &self,
        _level: crate::PromptLevel,
        msg: &str,
        detail: Option<&str>,
        answers: &[PromptButton],
    ) -> Option<futures::channel::oneshot::Receiver<usize>> {
        Some(
            self.0
                .lock()
                .platform
                .upgrade()
                .expect("platform dropped")
                .prompt(msg, detail, answers),
        )
    }

    fn activate(&self) {
        let state = self.0.lock();
        if let Some(platform) = state.platform.upgrade()
            && platform.window(state.handle).is_some()
        {
            platform.set_active_window(Some(state.handle));
        }
    }

    fn is_active(&self) -> bool {
        self.0.lock().is_active
    }

    fn visibility(&self) -> WindowVisibility {
        self.0.lock().visibility
    }

    fn is_hovered(&self) -> bool {
        self.0.lock().hovered
    }

    fn background_appearance(&self) -> WindowBackgroundAppearance {
        self.0.lock().background_appearance
    }

    fn is_subpixel_rendering_supported(&self) -> bool {
        self.0.lock().supports_subpixel_rendering
    }

    fn get_title(&self) -> String {
        self.0.lock().title.clone().unwrap_or_default()
    }

    fn set_title(&mut self, title: &str) {
        self.0.lock().title = Some(title.to_owned());
    }

    fn set_background_appearance(&self, background: WindowBackgroundAppearance) {
        self.0.lock().background_appearance = background;
    }

    #[cfg(target_os = "macos")]
    fn set_edited(&mut self, edited: bool) {
        self.0.lock().edited = edited;
    }

    #[cfg(target_os = "macos")]
    fn set_document_path(&self, path: Option<&std::path::Path>) {
        self.0.lock().document_path = path.map(|p| p.to_path_buf());
    }

    #[cfg(target_os = "macos")]
    fn toggle_simple_fullscreen(&self) {}

    #[cfg(target_os = "macos")]
    fn is_simple_fullscreen(&self) -> bool {
        false
    }

    #[cfg(target_os = "macos")]
    fn set_traffic_light_position(&self, _position: Point<Pixels>) {}

    #[cfg(target_os = "macos")]
    fn tabbed_windows(&self) -> Option<Vec<crate::SystemWindowTab>> {
        None
    }

    #[cfg(target_os = "macos")]
    fn tab_bar_visible(&self) -> bool {
        false
    }

    #[cfg(target_os = "macos")]
    fn merge_all_windows(&self) {}

    #[cfg(target_os = "macos")]
    fn move_tab_to_new_window(&self) {}

    #[cfg(target_os = "macos")]
    fn toggle_window_tab_overview(&self) {}

    #[cfg(target_os = "macos")]
    fn set_tabbing_identifier(&self, _identifier: Option<String>) {}

    fn can_preview_files(&self) -> bool {
        true
    }

    fn preview_file(
        &self,
        path: &std::path::Path,
        dismiss_keystrokes: Vec<crate::KeybindingKeystroke>,
    ) {
        self.0.lock().previewed_file = Some((path.to_path_buf(), dismiss_keystrokes));
    }

    #[cfg(target_os = "macos")]
    fn show_character_palette(&self) {}

    fn minimize(&self) {
        self.0.lock().minimize_count += 1;
    }

    /// Like [`Self::toggle_fullscreen`], keeps the bounds and reports a resize later.
    fn zoom(&self) {
        {
            let mut state = self.0.lock();
            if state.is_fullscreen {
                return;
            }
            state.is_maximized = !state.is_maximized;
        }
        self.report_size_later();
    }

    fn toggle_fullscreen(&self) {
        {
            let mut state = self.0.lock();
            state.is_fullscreen = !state.is_fullscreen;
        }
        self.report_size_later();
    }

    fn is_fullscreen(&self) -> bool {
        self.0.lock().is_fullscreen
    }

    fn frame_waker(&self) -> Option<Rc<dyn Fn()>> {
        let state = self.0.lock();
        let frame_wake_count = state.frame_wake_count.clone();
        let frame_scheduled = state.frame_scheduled.clone();
        Some(Rc::new(move || {
            frame_wake_count.set(frame_wake_count.get() + 1);
            frame_scheduled.set(true);
        }))
    }

    fn callbacks(&self) -> Rc<WindowCallbacks> {
        self.0.lock().callbacks.clone()
    }

    fn schedule_frame(&self) {
        self.0.lock().frame_scheduled.set(true);
    }

    /// Counts the view as attached without ever reading `_view`, so tests may
    /// pass a dangling pointer.
    unsafe fn attach_native_view(
        &self,
        _id: NativeViewId,
        _view: std::ptr::NonNull<std::ffi::c_void>,
    ) -> Option<Box<dyn std::any::Any>> {
        struct Attachment(Rc<Cell<usize>>);

        impl Drop for Attachment {
            fn drop(&mut self) {
                self.0.set(self.0.get() - 1);
            }
        }

        let attached_native_views = self.0.lock().attached_native_views.clone();
        attached_native_views.set(attached_native_views.get() + 1);
        Some(Box::new(Attachment(attached_native_views)))
    }

    fn set_focused_native_view(&self, id: Option<NativeViewId>) {
        self.0.lock().focused_native_view = id;
    }

    fn draw_if_changed(&self, scene: &Scene) -> DrawOutcome {
        if self.0.lock().keep_unchanged_frames {
            return DrawOutcome::Unchanged;
        }
        self.draw(scene)
    }

    fn draw(&self, scene: &Scene) -> DrawOutcome {
        let scale_factor = self.scale_factor();
        let mut state = self.0.lock();
        state.draw_count += 1;
        if let Some(outcome) = state.next_draw_outcome.take()
            && outcome != DrawOutcome::Presented
        {
            return outcome;
        }
        // A successful presentation is followed by a compositor callback.
        state.frame_scheduled.set(true);
        let device_size: Size<DevicePixels> = state.bounds.size.to_device_pixels(scale_factor);
        if let Some(renderer) = &mut state.renderer {
            renderer.render_scene(scene, device_size).warn_on_err();
        }
        DrawOutcome::Presented
    }

    fn sprite_atlas(&self) -> Rc<dyn PlatformAtlas> {
        self.0.lock().sprite_atlas.clone()
    }

    #[cfg(any(test, feature = "test-support"))]
    fn render_to_image(&self, scene: &Scene) -> anyhow::Result<crate::BgraImage> {
        let scale_factor = self.scale_factor();
        let mut state = self.0.lock();
        let size = state.bounds.size;
        if let Some(renderer) = &mut state.renderer {
            let device_size: Size<DevicePixels> = size.to_device_pixels(scale_factor);
            renderer.render_scene_to_image(scene, device_size)
        } else {
            anyhow::bail!("render_to_image not available: no HeadlessRenderer configured")
        }
    }

    #[cfg(target_os = "windows")]
    fn get_raw_handle(&self) -> windows::Win32::Foundation::HWND {
        unimplemented!()
    }

    fn show_window_menu(&self, position: Point<Pixels>) {
        self.0.lock().window_menu_position = Some(position);
    }

    fn start_window_move(&self) {
        self.0.lock().window_move_count += 1;
    }

    fn can_start_external_drag(&self) -> bool {
        true
    }

    fn start_external_drag(&self, payload: &crate::ExternalDragPayload) -> bool {
        let mut state = self.0.lock();
        match payload {
            crate::ExternalDragPayload::Files(paths) => {
                state.external_drag_files.extend_from_slice(paths.entries());
            }
            crate::ExternalDragPayload::Text(text) => {
                state.external_drag_text = Some(text.clone());
            }
        }
        state.start_external_drag_result
    }

    fn update_ime_position(&self, _bounds: Bounds<Pixels>) {
        #[cfg(test)]
        {
            self.0.lock().ime_position = Some(_bounds);
        }
    }

    #[cfg(test)]
    fn set_input_region(&self, region: Option<&[Bounds<Pixels>]>) {
        self.0.lock().input_region = region.map(<[_]>::to_vec);
    }

    #[cfg(test)]
    fn set_client_inset(&self, inset: Pixels) {
        self.0.lock().client_inset = Some(inset);
    }

    #[cfg(test)]
    fn set_min_size(&mut self, size: Option<Size<Pixels>>) {
        self.0.lock().min_size = size;
    }

    fn supports_backdrop_effects(&self) -> bool {
        self.0
            .lock()
            .renderer
            .as_ref()
            .is_some_and(|renderer| renderer.supports_backdrop_effects())
    }

    fn prepare_backdrop_effect(
        &self,
        effect: &BackdropEffect,
    ) -> (EffectState, Option<EffectBuild>) {
        match &self.0.lock().renderer {
            Some(renderer) => renderer.prepare_backdrop_effect(effect),
            None => (EffectState::unsupported(), None),
        }
    }

    fn gpu_specs(&self) -> Option<GpuSpecs> {
        None
    }

    fn window_decorations(&self) -> Decorations {
        self.0.lock().decorations
    }

    #[cfg(any(target_os = "linux", target_os = "freebsd"))]
    fn request_decorations(&self, _decorations: crate::WindowDecorations) {}

    if_x11! {
        fn map_window(&mut self) -> anyhow::Result<()> {
            Ok(())
        }
    }

    if_wayland! {
        fn set_exclusive_zone(&self, _zone: Pixels) {
            #[cfg(test)]
            {
                self.0.lock().exclusive_zone = Some(_zone);
            }
        }

        fn set_exclusive_edge(&self, _edge: crate::layer_shell::Anchor) {}

        fn set_client_corner_radii(&self, _radii: crate::Corners<Pixels>) {
            #[cfg(test)]
            {
                self.0.lock().client_corner_radii = Some(_radii);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        AppContext as _, Bounds, Empty, TestAppContext, WindowBounds, WindowOptions, point, px,
        size,
    };
    use std::{cell::Cell, rc::Rc};

    #[gpui::test]
    fn window_management_requests_do_not_panic(cx: &mut TestAppContext) {
        let cx = &mut cx.add_empty_window();

        cx.update(|window, cx| {
            window.minimize_window();
            window.start_window_move();
            window.show_window_menu(point(px(1.), px(1.)));
            cx.reveal_path(std::path::Path::new("file.txt"));
        });
    }

    #[gpui::test]
    async fn maximized_window_opens_and_restores(cx: &mut TestAppContext) {
        let bounds = Bounds::new(point(px(10.), px(20.)), size(px(400.), px(300.)));
        let window = cx
            .update(|cx| {
                cx.open_window(
                    WindowOptions {
                        window_bounds: Some(WindowBounds::Maximized(bounds)),
                        ..Default::default()
                    },
                    |_, cx| cx.new(|_| Empty),
                )
            })
            .await
            .unwrap();
        cx.run_until_parked();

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
        let state = |cx: &mut TestAppContext| {
            window
                .update(cx, |_, window, _| {
                    (window.is_maximized(), window.window_bounds())
                })
                .unwrap()
        };
        assert_eq!(state(cx), (true, WindowBounds::Maximized(bounds)));

        window
            .update(cx, |_, window, _| window.zoom_window())
            .unwrap();
        cx.run_until_parked();

        assert_eq!(state(cx), (false, WindowBounds::Windowed(bounds)));
        assert_eq!(notifications.get(), 1);
    }

    #[gpui::test]
    async fn fullscreen_window_reports_fullscreen_bounds(cx: &mut TestAppContext) {
        let bounds = Bounds::new(point(px(10.), px(20.)), size(px(400.), px(300.)));
        let window = cx
            .update(|cx| {
                cx.open_window(
                    WindowOptions {
                        window_bounds: Some(WindowBounds::Fullscreen(bounds)),
                        ..Default::default()
                    },
                    |_, cx| cx.new(|_| Empty),
                )
            })
            .await
            .unwrap();
        cx.run_until_parked();
        let window_bounds = |cx: &mut TestAppContext| {
            window
                .update(cx, |_, window, _| window.window_bounds())
                .unwrap()
        };
        assert_eq!(window_bounds(cx), WindowBounds::Fullscreen(bounds));

        window
            .update(cx, |_, window, _| window.toggle_fullscreen())
            .unwrap();
        cx.run_until_parked();

        assert_eq!(window_bounds(cx), WindowBounds::Windowed(bounds));
    }
}
