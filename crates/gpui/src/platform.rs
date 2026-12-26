mod app_menu;
mod buffer_release;
mod deprecated;
mod dispatcher;
mod keyboard;
mod keystroke;
mod platform_callbacks;
mod platform_info;
mod promised_files;
mod timer_queue;
mod window_callbacks;

cfg_select! {
    all(any(target_os = "linux", target_os = "freebsd"), feature = "x11") => {
        /// Includes items when GPUI requires X11 methods on [`PlatformWindow`].
        /// Cargo can enable GPUI's `x11` feature through another dependency.
        #[macro_export]
        macro_rules! if_x11 {
            ($($item:item)*) => { $($item)* };
        }
    }
    _ => {
        /// Includes items when GPUI requires X11 methods on [`PlatformWindow`].
        #[macro_export]
        macro_rules! if_x11 {
            ($($item:item)*) => {};
        }
    }
}

cfg_select! {
    all(any(target_os = "linux", target_os = "freebsd"), feature = "wayland") => {
        /// Includes items when GPUI requires Wayland methods on [`PlatformWindow`].
        /// Cargo can enable GPUI's `wayland` feature through another dependency.
        #[macro_export]
        macro_rules! if_wayland {
            ($($item:item)*) => { $($item)* };
        }
    }
    _ => {
        /// Includes items when GPUI requires Wayland methods on [`PlatformWindow`].
        #[macro_export]
        macro_rules! if_wayland {
            ($($item:item)*) => {};
        }
    }
}

#[cfg(all(any(target_os = "linux", target_os = "freebsd"), feature = "wayland"))]
#[expect(missing_docs)]
pub mod layer_shell;

mod headless;

/// Types for configuring parent-anchored popup windows such as menus, dropdowns and tooltips.
pub mod popup;

#[cfg(any(test, feature = "test-support", feature = "bench-support"))]
mod threaded_dispatcher;

#[cfg(any(test, feature = "test-support", feature = "bench-support"))]
#[cfg_attr(
    not(any(test, feature = "test-support")),
    expect(
        unreachable_pub,
        reason = "benchmarks use the simulated backend internally without exporting its test interface"
    )
)]
mod test;

#[cfg(all(not(target_family = "wasm"), any(test, feature = "test-support")))]
mod visual_test;

pub use app_menu::*;
pub use buffer_release::BufferRelease;
pub use dispatcher::{WakeQueueReceiver, WakeQueueSender, run_runnable, spawn_background_threads};
pub use headless::HeadlessWindows;
pub use keyboard::*;
pub use keystroke::*;
pub use platform_callbacks::PlatformCallbacks;
pub use platform_info::{OperatingSystem, PlatformInfo, PlatformTarget};
pub use promised_files::{PromisedFile, PromisedFileWriter, PromisedFiles};
#[cfg(all(feature = "bench-support", not(any(test, feature = "test-support"))))]
pub(crate) use test::TestPlatform;
#[cfg(any(test, feature = "test-support"))]
pub use test::{TestPlatform, TestWindow};
#[cfg(any(test, feature = "test-support", feature = "bench-support"))]
pub use threaded_dispatcher::ThreadedDispatcher;
pub use timer_queue::TimerQueue;
#[cfg(all(not(target_family = "wasm"), any(test, feature = "test-support")))]
pub use visual_test::VisualTestPlatform;
pub use window_callbacks::{CallbackSlot, WindowCallbacks};

use crate::{
    Action, AnyWindowHandle, App, AsyncWindowContext, AtlasTextureId, AtlasTextureKind, AtlasTile,
    BackdropEffect, BackgroundExecutor, Bounds, Corners, DEFAULT_WINDOW_SIZE, DevicePixels,
    DispatchEventResult, Edges, EffectBuild, EffectEntryPoints, EffectShader, EffectState,
    ExternalDragPayload, Font, FontId, FontMetrics, FontRun, ForegroundExecutor, GlyphId, GpuSpecs,
    Hsla, Image, Keymap, LineLayout, MissingGlyphSink, Pixels, PlatformGestures, PlatformInput,
    Point, Priority, RenderGlyphParams, RenderImageParams, RenderSvgParams, Scene, ShapedGlyph,
    ShapedRun, SharedString, Size, Task, TileId, Window, point, px, size,
};
#[cfg(test)]
use anyhow::Context as _;
use anyhow::Result;
#[cfg(any(target_os = "linux", target_os = "freebsd", target_os = "illumos"))]
use anyhow::bail;
use futures::StreamExt as _;
use futures::channel::{mpsc, oneshot};
use gpui_scheduler::{Instant, Runnable, RunnableMeta};
use gpui_util::collections::FxHashMap;
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use schemars::JsonSchema;
use seahash::SeaHasher;
use serde::{Deserialize, Serialize};
#[cfg(target_os = "windows")]
use smallvec::SmallVec;
use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::collections::hash_map::Entry;
use std::hash::{Hash, Hasher};
use std::ops;
use std::time::Duration;
use std::{
    ffi::OsString,
    fmt::{self, Debug},
    ops::Range,
    path::{Path, PathBuf},
    rc::Rc,
    sync::Arc,
};
use strum::EnumIter;
use uuid::Uuid;

/// Whether the platform is presenting a window's frames.
///
/// This is about presentation, not the window's shown/hidden state: a shown
/// window that is fully covered by other windows, minimized, on another
/// Space or virtual desktop, or on a display that is asleep is `Hidden`. A
/// window only partly covered by other windows is `Visible`.
///
/// Each platform reports from a single source, and what that source can see
/// differs:
///
/// * macOS: `NSWindow.occlusionState`. Covers all of the cases above.
/// * Windows: `WS_VISIBLE`, the minimized state and display sleep. Windows
///   keeps compositing covered windows for thumbnails and Alt-Tab and offers
///   no occlusion notification, so a fully covered window stays `Visible`.
///   GPUI looks for such windows itself and draws them about once per second.
/// * Wayland: the `xdg_toplevel` `suspended` state (xdg-shell v6). Compositors
///   that don't support it never report `Hidden`.
/// * X11: mapped state, `_NET_WM_STATE_HIDDEN` and `VisibilityNotify`.
///   Compositing window managers generally never report a window as fully
///   obscured, so covering is only detected without compositing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowVisibility {
    /// At least part of the window is being presented; frames drawn for it
    /// will be shown.
    Visible,
    /// No part of the window is being presented. The platform will not
    /// request frames for it until it becomes visible again.
    Hidden,
}

impl WindowVisibility {
    /// Whether frames drawn for the window will be shown.
    pub fn is_visible(self) -> bool {
        self == Self::Visible
    }
}

/// A change to the connected displays, reported through
/// [`App::observe_displays`](crate::App::observe_displays).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DisplayEvent {
    /// A display was connected.
    Added(DisplayId),
    /// A display was disconnected. Windows on it are moved to another
    /// display by the platform.
    Removed(DisplayId),
    /// A connected display's properties changed.
    Changed {
        /// The display that changed.
        id: DisplayId,
        /// Which of its properties changed.
        changes: DisplayChanges,
    },
}

bitflags::bitflags! {
    /// The properties of a display that a [`DisplayEvent::Changed`] reports.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct DisplayChanges: u8 {
        /// [`PlatformDisplay::bounds`] or [`PlatformDisplay::visible_bounds`] changed.
        const BOUNDS = 1 << 0;
        /// [`PlatformDisplay::refresh_interval`] changed.
        const REFRESH_INTERVAL = 1 << 1;
    }
}

/// Converts a refresh rate in hertz to the time between refreshes, rejecting
/// the zero, negative, and non-finite rates platforms use to mean "unknown".
pub fn refresh_interval_from_hz(hertz: f64) -> Option<Duration> {
    (hertz.is_finite() && hertz > 0.0).then(|| Duration::from_secs_f64(1.0 / hertz))
}

/// Controls whether the application participates in the system's foreground UI.
///
/// Only has an effect on macOS; other platforms ignore this setting. There,
/// [`App::request_windowing`] sets it: `Accessory` while headless and `Regular` while windowed.
/// Set it directly with [`App::set_activation_policy`] for the one case that doesn't cover: an
/// accessory app that shows windows, such as a menu bar utility.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(
    not(target_os = "macos"),
    deprecated(since = "0.4.0", note = "use ActivationPolicy only on macOS instead")
)]
pub enum ActivationPolicy {
    /// Participate in foreground application UI, such as the Dock and menu bar on macOS.
    Regular,
    /// Run without foreground application UI while retaining the ability to open windows.
    Accessory,
}

#[cfg_attr(not(target_os = "macos"), expect(deprecated))]
#[expect(
    clippy::derivable_impls,
    reason = "derive(Default) references the deprecated Regular variant outside the enum's lint scope on non-macOS targets"
)]
impl Default for ActivationPolicy {
    fn default() -> Self {
        Self::Regular
    }
}

#[cfg(any(test, feature = "test-support", feature = "bench-support"))]
pub(crate) type HeadlessRendererFn =
    dyn Fn() -> anyhow::Result<Option<Box<dyn PlatformHeadlessRenderer>>>;

/// Creates an optional renderer for each simulated window as it opens.
#[cfg(any(test, feature = "test-support", feature = "bench-support"))]
pub type HeadlessRendererFactory = Box<HeadlessRendererFn>;

/// Keeps an operating system activity, such as an idle sleep inhibitor, alive until dropped.
pub struct ActivityGuard {
    _release: gpui_util::Deferred<Box<dyn FnOnce() + Send>>,
}

impl ActivityGuard {
    /// Runs `release` when the guard is dropped.
    pub fn new(release: impl FnOnce() + Send + 'static) -> Self {
        Self {
            _release: gpui_util::defer(Box::new(release)),
        }
    }

    /// A guard for platforms without a corresponding activity.
    pub fn noop() -> Self {
        Self::new(|| {})
    }
}

cfg_select! {
    any(target_os = "linux", target_os = "freebsd", target_os = "illumos") => {
        /// The graphical session to connect to: the variables that locate its display server, as
        /// some process sees them.
        ///
        /// A long-running process can outlive the graphical session it was started in, so a
        /// platform that attaches to a display server later can be given a fresher environment than
        /// its own. While connected, programs the platform launches (for example to open a URL) get
        /// these variables instead of the ones this process started with. Apply
        /// [`App::graphical_environment`] to the programs an app launches, for the same reason.
        #[derive(Clone, Debug, Default)]
        pub struct GraphicalEnvironment {
            /// `WAYLAND_DISPLAY`: a socket name relative to `xdg_runtime_dir`, or an absolute path.
            pub wayland_display: Option<OsString>,
            /// `DISPLAY`: the X11 display name.
            pub x11_display: Option<OsString>,
            /// `XDG_RUNTIME_DIR`: the directory containing Wayland sockets.
            pub xdg_runtime_dir: Option<OsString>,
            /// `XDG_CURRENT_DESKTOP`: the session's desktop environment, such as `ubuntu:GNOME`.
            ///
            /// Only reported by [`GraphicalEnvironment::desktop_environment`];
            /// [`GraphicalEnvironment::apply_to`] leaves it alone.
            pub current_desktop: Option<OsString>,
            /// `XDG_ACTIVATION_TOKEN`: lets the first window take focus on Wayland.
            ///
            /// A platform takes this process's token from its environment when it's created, and
            /// uses it if it starts windowed. Pass one here to switch to windowed mode later, for
            /// example the token of the process that asked for a window.
            pub activation_token: Option<String>,
        }

        impl GraphicalEnvironment {
            /// Reads the display variables from this process's environment.
            ///
            /// This only reads environment variables: whether they name a reachable display server
            /// is checked when a platform connects. Leaves `activation_token` unset: see its
            /// documentation.
            pub fn detect() -> Self {
                Self {
                    wayland_display: std::env::var_os("WAYLAND_DISPLAY"),
                    x11_display: std::env::var_os("DISPLAY"),
                    xdg_runtime_dir: std::env::var_os("XDG_RUNTIME_DIR"),
                    current_desktop: std::env::var_os("XDG_CURRENT_DESKTOP"),
                    activation_token: None,
                }
            }

            /// Sets this environment's display variables on `command`, and removes the ones it
            /// doesn't set, so the program connects to this graphical session rather than the one
            /// this process started in. Leaves `XDG_ACTIVATION_TOKEN` alone.
            pub fn apply_to(&self, command: &mut std::process::Command) {
                for (name, value) in [
                    ("WAYLAND_DISPLAY", &self.wayland_display),
                    ("DISPLAY", &self.x11_display),
                    ("XDG_RUNTIME_DIR", &self.xdg_runtime_dir),
                ] {
                    match value {
                        Some(value) => command.env(name, value),
                        None => command.env_remove(name),
                    };
                }
            }

            /// Returns the session's desktop environment, if `XDG_CURRENT_DESKTOP` names one.
            ///
            /// The value is a colon-separated list ordered from most to least specific,
            /// such as `ubuntu:GNOME`.
            pub fn desktop_environment(&self) -> Option<String> {
                self.current_desktop
                    .as_ref()
                    .and_then(|desktop| desktop.to_str())
                    .filter(|desktop| !desktop.is_empty())
                    .map(str::to_owned)
            }
        }
    }
    target_os = "windows" => {
        /// The graphical session to connect to: the Windows session whose desktop windows appear
        /// on.
        ///
        /// A process can only show windows in its own session, so switching to windowed mode fails
        /// if this names another one, for example when a process started over SSH is asked to show
        /// a window on the desktop.
        #[derive(Clone, Debug, Default)]
        pub struct GraphicalEnvironment {
            /// The session ID, as `ProcessIdToSessionId` reports it. `None` means this process's
            /// own session.
            pub session_id: Option<u32>,
        }

        impl GraphicalEnvironment {
            /// Returns the environment of this process's session.
            pub fn detect() -> Self {
                let mut session_id = 0;
                // SAFETY: `session_id` is a valid pointer for the call's duration.
                let result = unsafe {
                    windows::Win32::System::RemoteDesktop::ProcessIdToSessionId(
                        windows::Win32::System::Threading::GetCurrentProcessId(),
                        &mut session_id,
                    )
                };
                Self {
                    session_id: result.is_ok().then_some(session_id),
                }
            }

            /// Does nothing on this platform: programs inherit the session of the process that
            /// starts them.
            pub fn apply_to(&self, _command: &mut std::process::Command) {}

            /// Returns `None`: this platform has no desktop environments to tell apart.
            pub fn desktop_environment(&self) -> Option<String> {
                None
            }
        }
    }
    _ => {
        /// The graphical session to connect to. Carries nothing yet on this platform.
        #[derive(Clone, Debug, Default)]
        pub struct GraphicalEnvironment;

        impl GraphicalEnvironment {
            /// Returns the environment of this process's graphical session.
            pub fn detect() -> Self {
                Self
            }

            /// Does nothing on this platform.
            pub fn apply_to(&self, _command: &mut std::process::Command) {}

            /// Returns `None`: this platform has no desktop environments to tell apart.
            pub fn desktop_environment(&self) -> Option<String> {
                None
            }
        }
    }
}

/// A display mode for [`App::request_windowing`] to switch to.
#[derive(Clone, Debug)]
pub enum WindowingRequest {
    /// No display server. Windows lay out and run frames but show nothing.
    Headless,
    /// Connected to the display server that the environment names.
    Windowed(GraphicalEnvironment),
}

#[cfg(any(target_os = "linux", target_os = "freebsd", target_os = "illumos"))]
bitflags::bitflags! {
    /// The windowing modes a platform may start in or switch to.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct WindowingModes: u8 {
        /// Connected to a Wayland compositor.
        const WAYLAND = 1 << 0;
        /// Connected to an X server.
        const X11 = 1 << 1;
        /// No display server. Windows lay out and run frames but show nothing.
        const HEADLESS = 1 << 2;
    }
}

#[expect(missing_docs)]
pub trait Platform: 'static {
    // region: Shared

    /// Returns the host OS and application target reported by this backend.
    fn platform_info(&self) -> PlatformInfo;

    /// GPUI derives background work from [`Self::foreground_executor`] even if this is overridden.
    #[deprecated(
        since = "0.4.0",
        note = "use foreground_executor().background_executor() instead"
    )]
    fn background_executor(&self) -> BackgroundExecutor {
        self.foreground_executor().background_executor()
    }

    /// Returns the UI executor from which the app derives its background executor.
    fn foreground_executor(&self) -> ForegroundExecutor;
    fn text_system(&self) -> Arc<dyn PlatformTextSystem>;

    fn run(&self, on_finish_launching: Box<dyn 'static + FnOnce()>);
    fn quit(&self);
    /// Returns whether [`QuitMode::Default`](crate::QuitMode::Default) quits the
    /// application when its last window closes. By default it keeps running.
    fn quits_after_last_window_by_default(&self) -> bool {
        false
    }
    /// Returns the callbacks that the `on_*` methods below fill in.
    fn callbacks(&self) -> Rc<PlatformCallbacks>;
    /// Switches a capable platform between headless and windowed modes. See
    /// [`App::request_windowing`].
    /// Sets the windowing mode the platform starts in. Called before `run`. See
    /// [`Application::with_windowing`].
    fn set_initial_windowing(&self, _request: WindowingRequest) {}
    fn request_windowing(&self, _request: WindowingRequest) -> Task<anyhow::Result<()>> {
        Task::ready(Err(anyhow::anyhow!(
            "this platform cannot switch between headless and windowed modes"
        )))
    }
    fn restart(&self, binary_path: Option<PathBuf>, arguments: Vec<OsString>);
    fn activate(&self, ignoring_other_apps: bool);

    fn displays(&self) -> Vec<Rc<dyn PlatformDisplay>>;
    fn primary_display(&self) -> Option<Rc<dyn PlatformDisplay>>;
    /// Registers the callback invoked when displays may have been added or
    /// removed, or a display's properties may have changed. GPUI rereads
    /// [`Self::displays`] to find out what changed, so calls may be spurious.
    /// The callback runs on the main thread outside of any window update.
    fn on_displays_changed(&self, callback: Box<dyn FnMut()>) {
        self.callbacks().displays_changed.set(callback);
    }
    fn active_window(&self) -> Option<AnyWindowHandle>;
    fn window_stack(&self) -> Option<Vec<AnyWindowHandle>> {
        None
    }

    fn open_window(
        &self,
        handle: AnyWindowHandle,
        options: WindowParams,
    ) -> anyhow::Result<Box<dyn PlatformWindow>>;

    /// Returns the appearance of the application's windows.
    fn window_appearance(&self) -> WindowAppearance;

    /// Overrides the appearance (light/dark) applied to the app's windows, independent
    /// of the OS-wide setting. Pass `None` to clear the override and follow the system
    /// again. The override is reflected by [`Platform::window_appearance`].
    ///
    /// Supported on macOS, Windows and Linux. Other platforms ignore the override.
    fn set_window_appearance(&self, _appearance: Option<WindowAppearance>) {}

    /// Returns the window button layout configuration when supported.
    fn button_layout(&self) -> Option<WindowButtonLayout> {
        None
    }

    /// Returns the factor by which text should be scaled, on top of the window's scale factor.
    fn text_scale_factor(&self) -> f32 {
        1.0
    }

    fn on_text_scale_factor_change(&self, callback: Box<dyn FnMut()>) {
        self.callbacks().text_scale_factor_change.set(callback);
    }

    fn open_url(&self, url: &str);
    fn on_open_urls(&self, callback: Box<dyn FnMut(Vec<String>)>) {
        self.callbacks().open_urls.set(callback);
    }
    /// Makes this application open links with the scheme. By default nothing happens, as on iOS,
    /// which reads the schemes from `Info.plist`.
    fn register_url_scheme(&self, _url: &str) -> Task<Result<()>> {
        Task::ready(Ok(()))
    }

    fn prompt_for_paths(
        &self,
        options: PathPromptOptions,
    ) -> oneshot::Receiver<Result<Option<Vec<PathBuf>>>>;
    fn prompt_for_new_path(
        &self,
        directory: &Path,
        suggested_name: Option<&str>,
    ) -> oneshot::Receiver<Result<Option<PathBuf>>>;
    /// Whether a single path prompt can select both files and directories.
    fn can_select_mixed_files_and_dirs(&self) -> bool {
        false
    }
    fn reveal_path(&self, path: &Path);
    fn open_with_system(&self, path: &Path);
    fn add_recent_document(&self, _path: &Path) {}

    fn on_quit(&self, callback: Box<dyn FnMut() -> bool>) {
        self.callbacks().quit.set(callback);
    }
    fn on_reopen(&self, callback: Box<dyn FnMut()>) {
        self.callbacks().reopen.set(callback);
    }
    /// Registers the callback invoked when the system is about to sleep.
    fn on_system_sleep(&self, callback: Box<dyn FnMut()>) {
        self.callbacks().system_sleep.set(callback);
    }
    /// Registers the callback invoked when the system resumes from sleep.
    fn on_system_wake(&self, callback: Box<dyn FnMut()>) {
        self.callbacks().system_wake.set(callback);
    }

    /// Registers a callback for OS-managed application lifecycle transitions.
    /// See [`AppLifecyclePhase`] for the mapping onto iOS and Android.
    fn on_app_lifecycle(&self, callback: Box<dyn FnMut(AppLifecyclePhase)>) {
        self.callbacks().app_lifecycle.set(callback);
    }

    /// Registers a callback invoked when the OS signals memory pressure.
    fn on_memory_warning(&self, callback: Box<dyn FnMut()>) {
        self.callbacks().memory_warning.set(callback);
    }

    /// Installs the application's menu bar on platforms with native menus.
    fn install_menus(&self, _menus: &[Menu], _keymap: &Keymap) {}

    #[deprecated(
        since = "0.4.0",
        note = "use App::set_menus or implement Platform::install_menus"
    )]
    fn set_menus(&self, menus: Vec<Menu>, keymap: &Keymap) {
        self.install_menus(&menus, keymap);
    }

    #[deprecated(
        since = "0.4.0",
        note = "menus are now stored by App; use App::get_menus"
    )]
    fn get_menus(&self) -> Option<Vec<Menu>> {
        None
    }

    /// Sets the application icon's menu on platforms that support it.
    fn set_dock_menu(&self, _menu: Vec<MenuItem>, _keymap: &Keymap) {}
    fn on_app_menu_action(&self, callback: Box<dyn FnMut(&dyn Action)>) {
        self.callbacks().app_menu_action.set(callback);
    }
    fn on_will_open_app_menu(&self, callback: Box<dyn FnMut()>) {
        self.callbacks().will_open_app_menu.set(callback);
    }
    /// Validates a native command. `None` means the app is unavailable or already updating.
    fn on_validate_app_menu_command(
        &self,
        callback: Box<dyn FnMut(&dyn Action) -> Option<MenuCommandState>>,
    ) {
        self.callbacks().validate_app_menu_command.set(callback);
    }

    /// Platform-specific diagnostic state, for [`App::debug_state`].
    fn debug_state(&self) -> serde_json::Value {
        serde_json::Value::Null
    }

    /// Returns the system's thermal state, or [`ThermalState::Nominal`] if unavailable.
    fn thermal_state(&self) -> ThermalState {
        ThermalState::Nominal
    }
    /// Registers the callback invoked when the system's thermal state changes.
    fn on_thermal_state_change(&self, _callback: Box<dyn FnMut()>) {}
    /// Prevents App Nap-style throttling without inhibiting idle sleep.
    fn prevent_app_nap(&self, _reason: &str) -> ActivityGuard {
        ActivityGuard::noop()
    }
    fn prevent_idle_sleep(&self, reason: &str) -> Task<Result<ActivityGuard>>;

    /// Returns the operating system's power mode, or [`PowerMode::Unknown`]
    /// when the platform cannot determine it.
    fn power_mode(&self) -> PowerMode {
        PowerMode::Unknown
    }
    /// Registers a callback invoked when the reported power mode changes.
    fn on_power_mode_change(&self, callback: Box<dyn FnMut()>) {
        self.callbacks().power_mode_change.set(callback);
    }

    /// Sets the application's process-wide identity and user-visible name.
    ///
    /// The identifier is used for platform identity mechanisms such as the
    /// Windows AppUserModelID. The name is used wherever the operating system
    /// presents the application to the user. Call this once, early in startup,
    /// before opening windows or posting notifications.
    fn set_app_identity(&self, identifier: &str, name: &str) {
        _ = (identifier, name);
    }

    /// Keeps compiled effect shaders in this directory between runs, where the
    /// platform compiles them at run time.
    fn set_shader_cache_directory(&self, _directory: PathBuf) {}

    /// Posts a notification to the operating system's notification center.
    ///
    /// Posting a notification whose [`SystemNotification::tag`] matches an
    /// earlier one replaces that notification where the platform supports it.
    /// No-op on platforms without notification support, or when delivery is
    /// unavailable (e.g. authorization was denied).
    fn show_system_notification(&self, notification: SystemNotification) {
        _ = notification;
    }

    /// Removes the delivered or pending notification with this tag.
    ///
    /// Best-effort: some platforms cannot retract a notification once shown,
    /// in which case it ages out of the notification center on its own.
    /// The task completes after the platform calls return, not after any
    /// asynchronous work inside the operating system. Dropping it does not
    /// cancel dismissal.
    fn dismiss_system_notification(&self, tag: &str) -> Task<()> {
        _ = tag;
        Task::ready(())
    }

    /// Registers the callback invoked when the user activates a system
    /// notification, either by clicking its body or one of its action
    /// buttons.
    ///
    /// Implementations must invoke the callback on the main thread.
    fn on_system_notification_response(
        &self,
        callback: Box<dyn FnMut(SystemNotificationResponse)>,
    ) {
        _ = callback;
    }

    fn compositor_name(&self) -> &'static str {
        ""
    }
    /// The environment of the display server a platform that can switch windowing modes is
    /// connected to. See [`App::graphical_environment`].
    fn graphical_environment(&self) -> Option<GraphicalEnvironment> {
        None
    }
    fn app_path(&self) -> Result<PathBuf>;
    fn path_for_auxiliary_executable(&self, name: &str) -> Result<PathBuf> {
        gpui_util::sibling_executable(name)
    }

    fn set_cursor_style(&self, style: CursorStyle);

    /// Hides the mouse cursor until the user moves the mouse over one of
    /// this application's windows.
    fn hide_cursor_until_mouse_moves(&self);

    /// Returns whether the mouse cursor is currently visible.
    fn is_cursor_visible(&self) -> bool;

    fn should_auto_hide_scrollbars(&self) -> bool;

    /// Reads the current contents of the given clipboard.
    fn read_clipboard(&self, kind: ClipboardKind) -> Option<ClipboardItem>;
    /// Replaces the contents of the given clipboard.
    fn write_clipboard(&self, kind: ClipboardKind, item: ClipboardItem);

    /// Sets the order for choosing between representations of one clipboard image.
    fn set_clipboard_image_preferences(&self, _preferences: crate::ClipboardImagePreferences) {}

    /// Reads the given clipboard, resolving once its contents are available.
    ///
    /// Most platforms read synchronously and return a ready task. Platforms
    /// whose clipboard access is inherently asynchronous and permission-gated
    /// (e.g. the browser's async clipboard API) override this method; on those
    /// platforms [`Platform::read_clipboard`] cannot return the clipboard
    /// contents, so callers that can await should prefer this method.
    fn read_clipboard_async(
        &self,
        kind: ClipboardKind,
    ) -> Task<Result<Option<ClipboardItem>, ClipboardReadError>> {
        Task::ready(Ok(self.read_clipboard(kind)))
    }

    /// Stores credentials under an application-supplied key.
    fn write_credentials(&self, key: &str, username: &str, password: &[u8]) -> Task<Result<()>>;

    /// Atomically writes credentials unless an item with this key and username exists.
    ///
    /// Returns `true` if written, `false` if the existing item was left unchanged,
    /// or an error if the platform cannot guarantee an atomic write.
    fn write_credentials_if_not_exists(
        &self,
        _key: &str,
        _username: &str,
        _password: &[u8],
    ) -> Task<Result<bool>> {
        Task::ready(Err(anyhow::anyhow!(
            "this platform does not support atomic credential writes"
        )))
    }

    fn read_credentials(&self, key: &str) -> Task<Result<Option<(String, Vec<u8>)>>>;
    fn delete_credentials(&self, key: &str) -> Task<Result<()>>;

    fn keyboard_layout(&self) -> Box<dyn PlatformKeyboardLayout>;
    #[deprecated(since = "0.4.0", note = "use keyboard_layout().mapper() instead")]
    fn keyboard_mapper(&self) -> Rc<dyn PlatformKeyboardMapper> {
        self.keyboard_layout().mapper()
    }
    fn on_keyboard_layout_change(&self, callback: Box<dyn FnMut()>) {
        self.callbacks().keyboard_layout_change.set(callback);
    }

    /// The platform's gesture recognition services, if it provides any
    /// beyond gpui's portable recognizers. See
    /// [`PlatformGestures`](crate::PlatformGestures).
    fn gestures(&self) -> Option<Rc<dyn PlatformGestures>> {
        None
    }

    // endregion: Shared

    // region: macOS

    /// Sets the initial or current activation policy. Has no effect outside macOS.
    #[cfg(target_os = "macos")]
    fn set_activation_policy(&self, policy: ActivationPolicy);
    #[cfg(target_os = "macos")]
    fn hide(&self);
    /// Hides other applications on platforms that support it.
    #[cfg(target_os = "macos")]
    fn hide_other_apps(&self);
    /// Shows hidden applications on platforms that support it.
    #[cfg(target_os = "macos")]
    fn unhide_other_apps(&self);

    // endregion: macOS

    // region: Windows

    #[cfg(target_os = "windows")]
    fn perform_dock_menu_action(&self, action: usize);
    #[cfg(target_os = "windows")]
    fn update_jump_list(
        &self,
        menus: Vec<MenuItem>,
        entries: Vec<SmallVec<[PathBuf; 2]>>,
    ) -> Task<Vec<SmallVec<[PathBuf; 2]>>>;

    // endregion: Windows
}

/// A handle to a platform's display, e.g. a monitor or laptop screen.
pub trait PlatformDisplay: Debug {
    /// Get the ID for this display
    fn id(&self) -> DisplayId;

    /// Returns a stable identifier for this display that can be persisted and used
    /// across system restarts.
    fn uuid(&self) -> Result<Uuid>;

    /// Get the bounds for this display
    fn bounds(&self) -> Bounds<Pixels>;

    /// The time between the display's refreshes. Variable refresh rate
    /// displays report their maximum rate. `None` when the platform doesn't
    /// report it.
    ///
    /// May query the operating system; GPUI caches it per display, see
    /// [`Window::refresh_interval`](crate::Window::refresh_interval).
    fn refresh_interval(&self) -> Option<Duration>;

    /// Get the visible bounds for this display, excluding taskbar/dock areas.
    /// This is the usable area where windows can be placed without being obscured.
    /// Defaults to the full display bounds if not overridden.
    fn visible_bounds(&self) -> Bounds<Pixels> {
        self.bounds()
    }

    /// Get the default bounds for this display to place a window
    fn default_bounds(&self) -> Bounds<Pixels> {
        let bounds = self.visible_bounds();
        let center = bounds.center();
        let clipped_window_size = DEFAULT_WINDOW_SIZE.min(&bounds.size);

        let offset = clipped_window_size / 2.0;
        let origin = point(center.x - offset.width, center.y - offset.height);
        Bounds::new(origin, clipped_window_size)
    }
}

/// A notification posted to the operating system's notification center,
/// rather than rendered as in-app UI.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SystemNotification {
    /// Stable identity for the notification. Posting a new notification with
    /// the same tag replaces the previous one where the platform supports it,
    /// and responses carry the tag back to the application.
    pub tag: SharedString,
    /// The notification's headline.
    pub title: SharedString,
    /// Additional plain text displayed below the title. Markup is shown as written.
    pub body: SharedString,
    /// Buttons offered on the notification. Platforms that cannot display
    /// action buttons show the notification without them.
    pub actions: Vec<SystemNotificationAction>,
}

/// A button offered on a [`SystemNotification`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SystemNotificationAction {
    /// Identifies the action in [`SystemNotificationResponse::action_id`]
    /// when the user presses this button.
    pub id: SharedString,
    /// The button's user-visible label.
    pub label: SharedString,
}

/// The user's activation of a [`SystemNotification`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SystemNotificationResponse {
    /// The [`SystemNotification::tag`] of the activated notification.
    pub tag: SharedString,
    /// The pressed action button's [`SystemNotificationAction::id`], or
    /// `None` when the user activated the notification body itself.
    pub action_id: Option<SharedString>,
}

/// Hands the responses that a backend gets on other threads to the app's callback on the main
/// thread. Those that arrive before [`Self::start`] wait. `T` is what the backend sends.
#[doc(hidden)]
pub struct SystemNotificationResponses<T = SystemNotificationResponse> {
    sender: mpsc::UnboundedSender<T>,
    receiver: Option<mpsc::UnboundedReceiver<T>>,
    callback: Rc<RefCell<Option<Box<dyn FnMut(SystemNotificationResponse)>>>>,
    task: Option<Task<()>>,
}

impl<T> Default for SystemNotificationResponses<T> {
    fn default() -> Self {
        let (sender, receiver) = mpsc::unbounded();
        Self {
            sender,
            receiver: Some(receiver),
            callback: Rc::default(),
            task: None,
        }
    }
}

impl<T> SystemNotificationResponses<T> {
    pub fn sender(&self) -> mpsc::UnboundedSender<T> {
        self.sender.clone()
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn take_receiver(&mut self) -> Option<mpsc::UnboundedReceiver<T>> {
        self.receiver.take()
    }

    pub fn set_callback(&mut self, callback: Box<dyn FnMut(SystemNotificationResponse)>) {
        *self.callback.borrow_mut() = Some(callback);
    }

    /// Starts to deliver the responses, unless that has already begun.
    pub fn start(&mut self, executor: &ForegroundExecutor)
    where
        T: Into<SystemNotificationResponse> + 'static,
    {
        self.start_with(executor, Into::into);
    }

    /// Like [`Self::start`]. `on_item` runs before the callback.
    pub fn start_with(
        &mut self,
        executor: &ForegroundExecutor,
        mut on_item: impl FnMut(T) -> SystemNotificationResponse + 'static,
    ) where
        T: 'static,
    {
        let Some(mut receiver) = self.receiver.take() else {
            return;
        };
        let callback = self.callback.clone();
        self.task = Some(executor.spawn(async move {
            while let Some(item) = receiver.next().await {
                let response = on_item(item);
                // Take the callback out for the call: it may re-enter the platform (e.g. to
                // dismiss the notification it was told about) or replace itself.
                let taken = callback.borrow_mut().take();
                if let Some(mut taken) = taken {
                    taken(response);
                    callback.borrow_mut().get_or_insert(taken);
                }
            }
        }));
    }
}

/// The operating system's preference for energy use versus performance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PowerMode {
    /// The platform cannot determine the mode, or cannot distinguish the
    /// active mode from other non-low-power modes.
    Unknown,
    /// The system prioritizes reducing energy use.
    LowPower,
    /// The system balances energy use and performance.
    Balanced,
    /// The system prioritizes performance over energy use.
    HighPower,
}

/// Thermal state of the system
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThermalState {
    /// System has no thermal constraints
    Nominal,
    /// System is slightly constrained, reduce discretionary work
    Fair,
    /// System is moderately constrained, reduce CPU/GPU intensive work
    Serious,
    /// System is critically constrained, minimize all resource usage
    Critical,
}

/// An opaque identifier for a hardware display
#[derive(PartialEq, Eq, Hash, Copy, Clone)]
pub struct DisplayId(pub(crate) u64);

impl DisplayId {
    /// Create a new `DisplayId` from a raw platform display identifier.
    pub fn new(id: u64) -> Self {
        Self(id)
    }
}

impl From<u64> for DisplayId {
    fn from(id: u64) -> Self {
        Self(id)
    }
}

impl From<DisplayId> for u64 {
    fn from(id: DisplayId) -> Self {
        id.0
    }
}

impl Debug for DisplayId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "DisplayId({})", self.0)
    }
}

impl Bounds<Pixels> {
    /// Generate a centered bounds for the given display or primary display if none is provided
    pub fn centered(display_id: Option<DisplayId>, size: Size<Pixels>, cx: &App) -> Self {
        let display = display_id
            .and_then(|id| cx.find_display(id))
            .or_else(|| cx.primary_display());

        display
            .map(|display| {
                let visible_bounds = display.visible_bounds();
                Bounds::centered_at(visible_bounds.center(), size.min(&visible_bounds.size))
            })
            .unwrap_or_else(|| Bounds {
                origin: point(px(0.), px(0.)),
                size,
            })
    }

    /// Generate maximized bounds for the given display or primary display if none is provided
    pub fn maximized(display_id: Option<DisplayId>, cx: &App) -> Self {
        let display = display_id
            .and_then(|id| cx.find_display(id))
            .or_else(|| cx.primary_display());

        display
            .map(|display| display.bounds())
            .unwrap_or_else(|| Bounds {
                origin: point(px(0.), px(0.)),
                size: size(px(1024.), px(768.)),
            })
    }
}

/// Which part of the window to resize
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResizeEdge {
    /// The top edge
    Top,
    /// The top right corner
    TopRight,
    /// The right edge
    Right,
    /// The bottom right corner
    BottomRight,
    /// The bottom edge
    Bottom,
    /// The bottom left corner
    BottomLeft,
    /// The left edge
    Left,
    /// The top left corner
    TopLeft,
}

/// A type to describe the appearance of a window
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash, Default)]
pub enum WindowDecorations {
    #[default]
    /// Server side decorations
    Server,
    /// Client side decorations
    Client,
}

/// A type to describe how this window is currently configured
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash, Default)]
pub enum Decorations {
    /// The window is configured to use server side decorations
    #[default]
    Server,
    /// The window is configured to use client side decorations
    Client {
        /// The edge tiling state
        tiling: Tiling,
    },
}

/// The area of a window that receives pointer and touch input.
///
/// Platforms that install a native input shape use [`Self::scaled_bounds`] so adjacent
/// rectangles meet at the same pixel edge; platforms that filter hits in their own
/// hit-test callback use [`Self::is_empty`], [`Self::contains`], and
/// [`Self::contains_device_point`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct InputRegion {
    rects: Option<Vec<Bounds<Pixels>>>,
}

impl InputRegion {
    /// Converts a [`PlatformWindow::set_input_region`] argument into a stored region.
    ///
    /// `None` accepts input across the whole window. `Some(rects)` restricts input to the
    /// non-empty rectangles in `rects`; when none remain, [`Self::is_empty`] is true.
    pub fn from_bounds(region: Option<&[Bounds<Pixels>]>) -> Self {
        Self {
            rects: region.map(|rects| {
                rects
                    .iter()
                    .copied()
                    .filter(|rect| !rect.is_empty())
                    .collect()
            }),
        }
    }

    /// Whether no part of the window accepts pointer or touch input.
    pub fn is_empty(&self) -> bool {
        self.rects.as_ref().is_some_and(Vec::is_empty)
    }

    /// Whether input is restricted to a list of rectangles rather than the whole window.
    pub fn is_restricted(&self) -> bool {
        self.rects.is_some()
    }

    /// Whether `point`, in window coordinates, lies inside the input region.
    pub fn contains(&self, point: Point<Pixels>) -> bool {
        match &self.rects {
            None => true,
            Some(rects) => rects.iter().any(|rect| rect.contains(&point)),
        }
    }

    /// Scales and rounds `rect` by `scale` at both corners so adjacent rectangles
    /// share an edge without leaving a one-pixel gap.
    pub fn rounded_bounds(rect: Bounds<Pixels>, scale: f32) -> Bounds<DevicePixels> {
        let edge = |value: Pixels| (f32::from(value) * scale).round();
        Bounds::from_corners(rect.origin.map(edge), rect.bottom_right().map(edge))
            .map(|value| DevicePixels(value as i32))
    }

    /// Whether `point`, in client device pixels at `scale`, lies inside the input region.
    pub fn contains_device_point(&self, point: Point<DevicePixels>, scale: f32) -> bool {
        match &self.rects {
            None => true,
            Some(rects) => rects.iter().any(|rect| {
                let device = Self::rounded_bounds(*rect, scale);
                !device.is_empty() && device.contains(&point)
            }),
        }
    }

    /// Returns the non-empty device-pixel rectangles for `scale`, or `None` when the
    /// whole window receives input.
    pub fn scaled_bounds(&self, scale: f32) -> Option<Vec<Bounds<DevicePixels>>> {
        self.rects.as_ref().map(|rects| {
            rects
                .iter()
                .map(|rect| Self::rounded_bounds(*rect, scale))
                .filter(|rect| !rect.is_empty())
                .collect()
        })
    }
}

/// What window controls this platform supports
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct WindowControls {
    /// Whether this platform supports fullscreen
    pub fullscreen: bool,
    /// Whether this platform supports maximize
    pub maximize: bool,
    /// Whether this platform supports minimize
    pub minimize: bool,
    /// Whether this platform supports a window menu
    pub window_menu: bool,
}

impl Default for WindowControls {
    fn default() -> Self {
        // Assume that we can do anything, unless told otherwise
        Self {
            fullscreen: true,
            maximize: true,
            minimize: true,
            window_menu: true,
        }
    }
}

/// A window control button type used in [`WindowButtonLayout`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WindowButton {
    /// The minimize button
    Minimize,
    /// The maximize button
    Maximize,
    /// The close button
    Close,
}

impl WindowButton {
    /// Returns a stable element ID for rendering this button.
    pub fn id(&self) -> &'static str {
        match self {
            WindowButton::Minimize => "minimize",
            WindowButton::Maximize => "maximize",
            WindowButton::Close => "close",
        }
    }

    #[cfg(any(target_os = "linux", target_os = "freebsd", target_os = "illumos"))]
    fn index(&self) -> usize {
        match self {
            WindowButton::Minimize => 0,
            WindowButton::Maximize => 1,
            WindowButton::Close => 2,
        }
    }
}

/// Maximum number of [`WindowButton`]s per side in the titlebar.
pub const MAX_BUTTONS_PER_SIDE: usize = 3;

/// Describes which [`WindowButton`]s appear on each side of the titlebar.
///
/// On Linux, this is read from the desktop environment's configuration
/// (e.g. GNOME's `gtk-decoration-layout` gsetting) via [`WindowButtonLayout::parse`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowButtonLayout {
    /// Buttons on the left side of the titlebar.
    pub left: [Option<WindowButton>; MAX_BUTTONS_PER_SIDE],
    /// Buttons on the right side of the titlebar.
    pub right: [Option<WindowButton>; MAX_BUTTONS_PER_SIDE],
}

#[cfg(any(target_os = "linux", target_os = "freebsd", target_os = "illumos"))]
impl WindowButtonLayout {
    /// Returns the fallback button layout for Linux titlebars.
    pub fn linux_default() -> Self {
        Self {
            left: [None; MAX_BUTTONS_PER_SIDE],
            right: [
                Some(WindowButton::Minimize),
                Some(WindowButton::Maximize),
                Some(WindowButton::Close),
            ],
        }
    }

    /// Parses a GNOME-style `button-layout` string (e.g. `"close,minimize:maximize"`).
    pub fn parse(layout_string: &str) -> Result<Self> {
        fn parse_side(
            s: &str,
            seen_buttons: &mut [bool; MAX_BUTTONS_PER_SIDE],
            unrecognized: &mut Vec<String>,
        ) -> [Option<WindowButton>; MAX_BUTTONS_PER_SIDE] {
            let mut result = [None; MAX_BUTTONS_PER_SIDE];
            let mut i = 0;
            for name in s.split(',') {
                let trimmed = name.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let button = match trimmed {
                    "minimize" => Some(WindowButton::Minimize),
                    "maximize" => Some(WindowButton::Maximize),
                    "close" => Some(WindowButton::Close),
                    // Valid GNOME and GTK names that GPUI doesn't draw.
                    "appmenu" | "menu" | "icon" | "spacer" => None,
                    other => {
                        unrecognized.push(other.to_string());
                        None
                    }
                };
                if let Some(button) = button {
                    if seen_buttons[button.index()] {
                        continue;
                    }
                    if let Some(slot) = result.get_mut(i) {
                        *slot = Some(button);
                        seen_buttons[button.index()] = true;
                        i += 1;
                    }
                }
            }
            result
        }

        let (left_str, right_str) = layout_string.split_once(':').unwrap_or(("", layout_string));
        let mut unrecognized = Vec::new();
        let mut seen_buttons = [false; MAX_BUTTONS_PER_SIDE];
        let layout = Self {
            left: parse_side(left_str, &mut seen_buttons, &mut unrecognized),
            right: parse_side(right_str, &mut seen_buttons, &mut unrecognized),
        };

        if !unrecognized.is_empty()
            && layout.left.iter().all(Option::is_none)
            && layout.right.iter().all(Option::is_none)
        {
            bail!(
                "button layout string {:?} contains no valid buttons (unrecognized: {})",
                layout_string,
                unrecognized.join(", ")
            );
        }

        Ok(layout)
    }

    /// Formats the layout back into a GNOME-style `button-layout` string.
    #[cfg(test)]
    pub fn format(&self) -> String {
        fn format_side(buttons: &[Option<WindowButton>; MAX_BUTTONS_PER_SIDE]) -> String {
            buttons
                .iter()
                .flatten()
                .map(|button| match button {
                    WindowButton::Minimize => "minimize",
                    WindowButton::Maximize => "maximize",
                    WindowButton::Close => "close",
                })
                .collect::<Vec<_>>()
                .join(",")
        }

        format!("{}:{}", format_side(&self.left), format_side(&self.right))
    }
}

/// A type to describe which sides of the window are currently tiled in some way
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash, Default)]
pub struct Tiling {
    /// Whether the top edge is tiled
    pub top: bool,
    /// Whether the left edge is tiled
    pub left: bool,
    /// Whether the right edge is tiled
    pub right: bool,
    /// Whether the bottom edge is tiled
    pub bottom: bool,
}

impl Tiling {
    /// Initializes a [`Tiling`] type with all sides tiled
    pub fn tiled() -> Self {
        Self {
            top: true,
            left: true,
            right: true,
            bottom: true,
        }
    }

    /// Whether any edge is tiled
    pub fn is_tiled(&self) -> bool {
        self.top || self.left || self.right || self.bottom
    }
}

/// Callbacks for the accessibility adapter.
pub struct A11yCallbacks {
    /// Called when the adapter is activated (a screen reader connects).
    pub activation: Box<dyn Fn() -> Option<accesskit::TreeUpdate> + Send + 'static>,
    /// Called when an action is requested by the screen reader.
    pub action: Box<dyn Fn(accesskit::ActionRequest) + Send + 'static>,
    /// Called when the adapter is deactivated (screen reader disconnects).
    pub deactivation: Box<dyn Fn() + Send + 'static>,
}

impl A11yCallbacks {
    /// The callbacks as the handlers that the AccessKit adapter of each platform takes.
    pub fn into_handlers(
        self,
    ) -> (
        A11yActivationHandler,
        A11yActionHandler,
        A11yDeactivationHandler,
    ) {
        (
            A11yActivationHandler(self.activation),
            A11yActionHandler(self.action),
            A11yDeactivationHandler(self.deactivation),
        )
    }
}

/// Calls [`A11yCallbacks::activation`].
pub struct A11yActivationHandler(Box<dyn Fn() -> Option<accesskit::TreeUpdate> + Send + 'static>);

impl accesskit::ActivationHandler for A11yActivationHandler {
    fn request_initial_tree(&mut self) -> Option<accesskit::TreeUpdate> {
        (self.0)()
    }
}

/// Calls [`A11yCallbacks::action`].
pub struct A11yActionHandler(Box<dyn Fn(accesskit::ActionRequest) + Send + 'static>);

impl accesskit::ActionHandler for A11yActionHandler {
    fn do_action(&mut self, request: accesskit::ActionRequest) {
        (self.0)(request);
    }
}

/// Calls [`A11yCallbacks::deactivation`].
pub struct A11yDeactivationHandler(Box<dyn Fn() + Send + 'static>);

impl accesskit::DeactivationHandler for A11yDeactivationHandler {
    fn deactivate_accessibility(&mut self) {
        (self.0)();
    }
}

/// The source of a platform frame request's timestamp.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Default)]
pub enum FrameRequestSource {
    /// An OS callback or compositor-paced frame request.
    #[default]
    NativeCallback,
    /// A refresh timer, retry, queued wakeup, or fallback sleep paced by the app.
    LocalSchedule,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Default)]
#[expect(missing_docs)]
pub struct RequestFrameOptions {
    /// Ignore the inactive-window interval for this tick without forcing presentation.
    /// Power, thermal and animation limits still apply.
    pub bypass_inactive_throttling: bool,
    /// Whether a presentation is required.
    pub require_presentation: bool,
    /// Force refresh of all rendering states when true.
    pub force_render: bool,
    /// When the platform first requested this frame, before main-thread dispatch.
    ///
    /// `None` means the captured request time is unavailable.
    /// Coalesced requests carry their first request time, not their delivery time.
    /// Built-in backends collect timestamps only with the `profiler` feature.
    pub signal_at: Option<Instant>,
    /// Distinguishes native callbacks from local scheduling requests.
    pub signal_source: FrameRequestSource,
}

/// Preserves the first platform frame request time across coalesced notifications.
///
/// Producers may record from a platform thread without waiting for the UI thread.
/// The consumer drains the timestamp before dispatching the request on the UI thread.
/// The timestamp offset and source share one atomic word so coalescing cannot
/// mix a request's time with another request's source. The low bit encodes the
/// source; the remaining bits encode signed nanoseconds from `origin`. `i64::MAX` is empty.
/// Without the `profiler` feature, this accumulator has no timestamp storage.
pub struct PlatformFrameSignal {
    #[cfg(feature = "profiler")]
    origin: Instant,
    #[cfg(feature = "profiler")]
    first_signal: std::sync::atomic::AtomicI64,
}

impl Default for PlatformFrameSignal {
    fn default() -> Self {
        Self::new()
    }
}

impl PlatformFrameSignal {
    /// Creates an empty signal accumulator.
    pub fn new() -> Self {
        Self {
            #[cfg(feature = "profiler")]
            origin: Instant::now(),
            #[cfg(feature = "profiler")]
            first_signal: std::sync::atomic::AtomicI64::new(i64::MAX),
        }
    }

    /// Captures a platform request timestamp only when profiling is enabled.
    ///
    /// The closure is not invoked in profiler-disabled builds.
    #[inline]
    pub fn capture(capture: impl FnOnce() -> Instant) -> Option<Instant> {
        if cfg!(feature = "profiler") {
            Some(capture())
        } else {
            None
        }
    }

    /// Records a platform frame request, retaining the first undrained timestamp.
    #[inline]
    #[cfg_attr(not(feature = "profiler"), expect(unused_variables))]
    pub fn record(&self, at: Instant, source: FrameRequestSource) {
        #[cfg(feature = "profiler")]
        {
            let nanos =
                |duration: Duration| duration.as_nanos().min(((i64::MAX >> 1) - 1) as u128) as i64;
            let nanoseconds = if at < self.origin {
                -nanos(self.origin - at)
            } else {
                nanos(at - self.origin)
            };
            let source_bit = match source {
                FrameRequestSource::NativeCallback => 0,
                FrameRequestSource::LocalSchedule => 1,
            };
            self.first_signal.fetch_min(
                (nanoseconds << 1) | source_bit,
                std::sync::atomic::Ordering::Relaxed,
            );
        }
    }

    /// Drains the first platform frame request time and source, leaving the accumulator empty.
    #[inline]
    pub fn take(&self) -> Option<(Instant, FrameRequestSource)> {
        #[cfg(feature = "profiler")]
        {
            let signal = self
                .first_signal
                .swap(i64::MAX, std::sync::atomic::Ordering::Relaxed);
            (signal != i64::MAX).then(|| {
                let source = match signal & 1 {
                    0 => FrameRequestSource::NativeCallback,
                    _ => FrameRequestSource::LocalSchedule,
                };
                let offset = signal >> 1;
                let duration = Duration::from_nanos(offset.unsigned_abs());
                let at = if offset < 0 {
                    self.origin - duration
                } else {
                    self.origin + duration
                };
                (at, source)
            })
        }
        #[cfg(not(feature = "profiler"))]
        {
            None
        }
    }
}

/// The application's lifecycle phase, as reported by the operating system.
///
/// `Inactive` means visible but not receiving input (a system dialog on
/// top), while `Background` means not visible at all, with process death
/// possible at any time thereafter.
///
/// | Phase        | iOS                          | Android      |
/// |--------------|------------------------------|--------------|
/// | `Active`     | `didBecomeActive`            | `onResume`   |
/// | `Inactive`   | `willResignActive`           | `onPause`    |
/// | `Background` | `didEnterBackground`         | `onStop`     |
/// | `Foreground` | `willEnterForeground`        | `onStart`    |
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub enum AppLifecyclePhase {
    /// Foreground and receiving input.
    Active,
    /// Foreground (visible) but not receiving input.
    Inactive,
    /// Not visible. The GPU surface may be destroyed while backgrounded and
    /// the process may be killed without further notice.
    Background,
    /// Becoming visible again, before input is restored.
    Foreground,
    /// The native scene has disconnected. Its windows may reconnect later.
    /// This is not a process-termination notification or a guaranteed final
    /// opportunity to save state.
    Disconnected,
}

/// Regions of a window that are obscured or reserved by the system.
///
/// Mobile applications often share space in their window with system-specific
/// geometry, from keyboards to camera notches. In GPUI, all this is abstracted
/// into a single "inset" which should be overlaid on the window's bounds.
/// It is up to the application develop to determine how to handle these cases.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WindowInsets {
    /// Regions covered by system UI or hardware: status bar, display
    /// cutouts/notch, home indicator, navigation bars.
    /// (iOS: `safeAreaInsets`. Android: `WindowInsets` of types
    /// `systemBars() | displayCutout()`.)
    pub safe_area: Edges<Pixels>,
    /// The region covered by the keyboard, when present.
    /// (iOS: derived from `keyboardWillShow`/frame-change notifications.
    /// Android: `WindowInsets.Type.ime()`.)
    pub ime: Edges<Pixels>,
    /// The radii of the window's visible corners where the display rounds
    /// them, and zero where corners are square or the platform can't say.
    /// Content inset from an edge by `d` lines up with the display by using a
    /// radius of `radius - d`. (iOS 26+: a concentric `UICornerConfiguration`.)
    pub corner_radii: Corners<Pixels>,
}

impl WindowInsets {
    /// The combined inset content should avoid.
    pub fn effective(&self) -> Edges<Pixels> {
        Edges {
            top: self.safe_area.top.max(self.ime.top),
            right: self.safe_area.right.max(self.ime.right),
            bottom: self.safe_area.bottom.max(self.ime.bottom),
            left: self.safe_area.left.max(self.ime.left),
        }
    }

    /// The height of `view` below the top of a `keyboard` attached to its bottom edge.
    ///
    /// The keyboard can extend past the view, as it does on iOS with a hardware keyboard
    /// connected. One that ends more than `gap` above the edge floats and covers nothing.
    pub fn keyboard_height(view: Bounds<Pixels>, keyboard: Bounds<Pixels>, gap: Pixels) -> Pixels {
        let beside = keyboard.right() <= view.left() || keyboard.left() >= view.right();
        if beside || keyboard.bottom() < view.bottom() - gap {
            return Pixels::ZERO;
        }
        (view.bottom() - keyboard.top())
            .max(Pixels::ZERO)
            .min(view.size.height)
    }
}

/// A change in the state of the focused text input.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub enum TextInputStateChange {
    /// The window changed from having no active text input to having one.
    FocusGained,
    /// The window no longer has an active text input.
    FocusLost,
    /// The selection or caret moved
    SelectionChanged,
    /// The document content changed outside of platform-initiated edits.
    ContentChanged,
}

/// The result of [`PlatformWindow::draw`].
#[non_exhaustive]
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub enum DrawOutcome {
    /// The scene was submitted for presentation.
    Presented,
    /// Presentation could not proceed yet (for example, no swapchain drawable
    /// was ready). GPUI keeps the built scene pending and retries on a later
    /// frame request.
    Deferred,
    /// The screen already shows the scene, so nothing was submitted.
    Unchanged,
}

#[expect(missing_docs)]
pub trait PlatformWindow: HasWindowHandle + HasDisplayHandle {
    // region: Shared

    /// Returns the window's bounds; see [`crate::Window::bounds`] for what they
    /// cover on each platform.
    fn bounds(&self) -> Bounds<Pixels>;
    fn is_maximized(&self) -> bool;
    fn window_bounds(&self) -> WindowBounds;
    fn inner_window_bounds(&self) -> WindowBounds {
        self.window_bounds()
    }
    /// Returns the size of the area GPUI lays out and draws into.
    ///
    /// This differs from the size of [`Self::bounds`] when the bounds include a
    /// frame, such as a native titlebar on macOS or Windows.
    fn content_size(&self) -> Size<Pixels>;
    /// Requests a new size for the content area without requesting a move.
    ///
    /// The size has the same meaning as [`Self::content_size`].
    fn resize(&mut self, size: Size<Pixels>);
    /// Requests new bounds (origin and size) in the same terms as
    /// [`Self::bounds`]; see [`crate::Window::set_bounds`] for how each
    /// platform uses `display_id`.
    ///
    /// Bounds updates are asynchronous on native desktop backends and subject
    /// to platform and window-manager constraints. On backends that honor
    /// `display_id` (macOS, Windows, and `TestWindow`), ignored when an
    /// explicit `Some(display_id)` is not currently connected. Ignored while
    /// the window is fullscreen (and while maximized or minimized on Windows,
    /// or maximized on X11). Platforms that cannot position top-level windows
    /// (such as Wayland, web, and iOS) inherit the default implementation,
    /// which ignores the origin and `display_id` and delegates to
    /// [`Self::resize`] when not fullscreen. That may itself be a no-op (for
    /// example on iOS).
    fn set_bounds(&mut self, bounds: Bounds<Pixels>, _display_id: Option<DisplayId>) {
        if self.is_fullscreen() {
            return;
        }
        // `bounds` is in `Self::bounds` terms, which may include a window frame,
        // while `resize` takes a content size, so remove the current frame insets.
        let frame = self.bounds().size;
        let content = self.content_size();
        self.resize(size(
            bounds.size.width - (frame.width - content.width),
            bounds.size.height - (frame.height - content.height),
        ));
    }
    /// Sets the window's minimum content size in display pixels, like
    /// [`WindowOptions::window_min_size`], or removes the limit with `None`.
    fn set_min_size(&mut self, _size: Option<Size<Pixels>>) {}
    fn scale_factor(&self) -> f32;
    fn appearance(&self) -> WindowAppearance;
    fn display(&self) -> Option<Rc<dyn PlatformDisplay>>;
    fn mouse_position(&self) -> Point<Pixels>;
    fn modifiers(&self) -> Modifiers;
    fn capslock(&self) -> Capslock;
    fn set_input_handler(&mut self, input_handler: PlatformInputHandler) {
        self.callbacks().input_handler.set(input_handler);
    }
    fn take_input_handler(&mut self) -> Option<PlatformInputHandler> {
        self.callbacks().input_handler.take()
    }
    /// Shows a dialog of the system. GPUI draws the prompt itself where this returns `None`.
    fn prompt(
        &self,
        _level: PromptLevel,
        _msg: &str,
        _detail: Option<&str>,
        _answers: &[PromptButton],
    ) -> Option<oneshot::Receiver<usize>> {
        None
    }
    fn activate(&self);
    /// Requests that the operating system draw attention to this window.
    fn request_attention(&self) {}
    fn is_active(&self) -> bool;
    /// The current [`WindowVisibility`]. Read once when the window is created;
    /// afterwards changes arrive through [`Self::on_visibility_change`].
    fn visibility(&self) -> WindowVisibility;
    fn is_hovered(&self) -> bool;
    fn background_appearance(&self) -> WindowBackgroundAppearance;
    fn set_background_appearance(&self, background_appearance: WindowBackgroundAppearance);
    fn get_title(&self) -> String {
        String::new()
    }
    fn set_title(&mut self, title: &str);
    fn set_native_titlebar_visibility(&self, _visible: bool) {}
    fn titlebar_double_click(&self, _is_resizable: bool, _is_minimizable: bool) {}
    fn minimize(&self);
    fn zoom(&self);
    fn toggle_fullscreen(&self);
    fn is_fullscreen(&self) -> bool;
    /// Platform-specific diagnostic state, for [`App::debug_state`].
    fn debug_state(&self) -> serde_json::Value {
        serde_json::Value::Null
    }
    fn frame_waker(&self) -> Option<Rc<dyn Fn()>> {
        None
    }
    /// Returns where the window keeps the callbacks that the methods below register.
    fn callbacks(&self) -> Rc<WindowCallbacks>;
    fn on_request_frame(&self, callback: Box<dyn FnMut(RequestFrameOptions)>) {
        self.callbacks().request_frame.set(callback);
    }
    fn on_input(&self, callback: Box<dyn FnMut(PlatformInput) -> DispatchEventResult>) {
        self.callbacks().input.set(callback);
    }
    fn on_active_status_change(&self, callback: Box<dyn FnMut(bool)>) {
        self.callbacks().active_status_change.set(callback);
    }
    /// Registers the callback invoked when [`Self::visibility`] may have changed.
    /// It runs on the main thread outside of any window update.
    fn on_visibility_change(&self, callback: Box<dyn FnMut(WindowVisibility)>) {
        self.callbacks().visibility_change.set(callback);
    }
    fn on_hover_status_change(&self, callback: Box<dyn FnMut(bool)>) {
        self.callbacks().hover_status_change.set(callback);
    }
    fn on_resize(&self, callback: Box<dyn FnMut(Size<Pixels>, f32)>) {
        self.callbacks().resize.set(callback);
    }
    fn on_moved(&self, callback: Box<dyn FnMut()>) {
        self.callbacks().moved.set(callback);
    }
    /// Registers the callback invoked when the window moves to another
    /// display. Calls may be spurious. The callback runs on the main thread
    /// outside of any window update.
    fn on_display_changed(&self, callback: Box<dyn FnMut()>) {
        self.callbacks().display_changed.set(callback);
    }
    fn on_should_close(&self, callback: Box<dyn FnMut() -> bool>) {
        self.callbacks().should_close.set(callback);
    }
    fn on_close(&self, callback: Box<dyn FnOnce()>) {
        self.callbacks().close.set(callback);
    }
    fn on_appearance_changed(&self, callback: Box<dyn FnMut()>) {
        self.callbacks().appearance_changed.set(callback);
    }

    fn draw(&self, scene: &Scene) -> DrawOutcome;
    /// Draws a rebuilt scene that doesn't have to be presented for its own sake. A platform
    /// that knows the screen already shows it can return [`DrawOutcome::Unchanged`].
    fn draw_if_changed(&self, scene: &Scene) -> DrawOutcome {
        self.draw(scene)
    }
    fn schedule_frame(&self) {}
    fn sprite_atlas(&self) -> Rc<dyn PlatformAtlas>;
    fn is_subpixel_rendering_supported(&self) -> bool {
        false
    }
    fn gpu_specs(&self) -> Option<GpuSpecs>;

    /// Whether the window's renderer draws [`crate::BackdropEffect`]s. If that changes, the window has to be drawn
    /// again with [`RequestFrameOptions::force_render`].
    fn supports_backdrop_effects(&self) -> bool;

    /// Compiles a shader of [`crate::BackdropEffect`]s before one needs it, without blocking. Renderers that don't
    /// compile in the background ignore it.
    fn prepare_effect_shader(&self, _shader: EffectShader, _entry_points: EffectEntryPoints) {}

    /// Whether `effect` can be drawn without building anything, and what still has to run on another thread for that.
    /// See [`Window::prepare_backdrop_effect`].
    fn prepare_backdrop_effect(
        &self,
        _effect: &BackdropEffect,
    ) -> (EffectState, Option<EffectBuild>) {
        (EffectState::unsupported(), None)
    }

    fn show_window_menu(&self, _position: Point<Pixels>) {}
    fn window_controls(&self) -> WindowControls {
        WindowControls::default()
    }
    /// Registers the callback that identifies the window control under the pointer.
    fn on_hit_test_window_control(
        &self,
        callback: Box<dyn FnMut(Point<Pixels>) -> Option<crate::WindowControlArea>>,
    ) {
        self.callbacks().hit_test_window_control.set(callback);
    }
    fn start_window_move(&self) {}
    fn start_window_resize(&self, _edge: ResizeEdge) {}
    fn can_start_external_drag(&self) -> bool {
        false
    }
    /// Sets the content other than files that other applications can drop on the window.
    fn accept_external_content(&self, _kinds: crate::ExternalContentKinds) {}
    fn start_external_drag(&self, _payload: &ExternalDragPayload) -> bool {
        false
    }

    fn update_ime_position(&self, _bounds: Bounds<Pixels>);
    fn play_system_bell(&self) {}

    /// Initialize the accessibility adapter with callbacks.
    fn a11y_init(&self, _callbacks: A11yCallbacks) {}

    /// Provide a TreeUpdate to the accessibility adapter.
    fn a11y_tree_update(&self, _tree_update: accesskit::TreeUpdate) {}

    /// Inform the adapter of updated window bounds.
    fn a11y_update_window_bounds(&self) {}

    /// Adds a platform view beneath the window's rendered content, hidden
    /// until a drawn scene contains a [`PaintNativeView`](crate::PaintNativeView)
    /// for it. Dropping the returned value removes the view from the window.
    /// Returns `None` when the platform cannot composite native views.
    ///
    /// # Safety
    ///
    /// `view` must point to a live view of the kind this platform embeds,
    /// which is not in another view hierarchy.
    unsafe fn attach_native_view(
        &self,
        _id: crate::NativeViewId,
        _view: std::ptr::NonNull<std::ffi::c_void>,
    ) -> Option<Box<dyn std::any::Any>> {
        None
    }
    /// Gives keyboard input to the native view, or back to the window's own
    /// content for `None`.
    fn set_focused_native_view(&self, _id: Option<crate::NativeViewId>) {}
    /// Registers the callback that decides whether a mouse event at a
    /// position belongs to a native view instead of the window's content.
    fn on_hit_test_native_view(
        &self,
        callback: Box<dyn FnMut(Point<Pixels>) -> Option<crate::NativeViewId>>,
    ) {
        self.callbacks().hit_test_native_view.set(callback);
    }
    /// Registers the callback invoked when the user moves keyboard input to
    /// a native view through the platform, such as by clicking in it.
    fn on_native_view_focused(&self, callback: Box<dyn FnMut(crate::NativeViewId)>) {
        self.callbacks().native_view_focused.set(callback);
    }
    /// Registers the callback offered each key press before the native view
    /// that has keyboard input, which returns whether it used the key.
    ///
    /// The native view receives the keys it doesn't use, and the ones the
    /// view doesn't use either arrive afterwards as ordinary input.
    fn on_key_down_before_native_view(
        &self,
        callback: Box<dyn FnMut(crate::KeyDownEvent) -> bool>,
    ) {
        self.callbacks().key_down_before_native_view.set(callback);
    }

    fn can_preview_files(&self) -> bool {
        false
    }
    fn preview_file(&self, _path: &Path, _dismiss_keystrokes: Vec<KeybindingKeystroke>) {}

    fn native_window_state(&self) -> Option<Vec<u8>> {
        None
    }
    fn restore_native_window_state(&self, _state: &[u8]) {}

    fn window_decorations(&self) -> Decorations {
        Decorations::Server
    }
    fn on_button_layout_changed(&self, callback: Box<dyn FnMut()>) {
        self.callbacks().button_layout_changed.set(callback);
    }
    fn set_client_inset(&self, _inset: Pixels) {}
    fn set_app_id(&mut self, _app_id: &str) {}
    fn set_input_region(&self, _region: Option<&[Bounds<Pixels>]>) {}

    /// The regions of this window currently obscured or reserved by the
    /// system. Zero on platforms without such regions.
    fn insets(&self) -> WindowInsets {
        WindowInsets::default()
    }

    /// Registers a callback invoked whenever [`Self::insets`] change.
    ///
    /// Contract: fires continuously during animated transitions (Android
    /// `WindowInsetsAnimation` progress; on iOS the platform interpolates
    /// the keyboard animation curve on frame ticks) and is exact at rest.
    fn on_insets_changed(&self, callback: Box<dyn FnMut(WindowInsets)>) {
        self.callbacks().insets_changed.set(callback);
    }

    /// Requests that the soft keyboard be shown.
    fn show_soft_keyboard(&self) {}

    /// Requests that the soft keyboard be hidden.
    fn hide_soft_keyboard(&self) {}

    /// Apply the focused text region's [`TextInputConfiguration`] to the
    /// platform's text input session (e.g. attributes of the hidden editable
    /// element on web). Called only when the configuration changes, because
    /// reconfiguring a live input session can restart the IME connection.
    fn set_text_input_configuration(&mut self, _configuration: TextInputConfiguration) {}

    /// Inform the operating system that the text input state has changed
    fn text_input_state_changed(&self, _change: TextInputStateChange) {}

    /// Sets the handler for the system back action (Android back
    /// button/gesture; no source on iOS or desktop).
    fn set_back_handler(&self, _callback: Box<dyn FnMut()>) {}

    /// Declares whether the application would currently handle the system
    /// back action (e.g. navigation depth > 0).
    fn set_back_enabled(&self, _enabled: bool) {}

    /// Returns the visible viewport in logical pixels relative to the content origin.
    ///
    /// This may be smaller or offset when a keyboard or zoom obscures content;
    /// it must not change the full layout size returned by `content_size`.
    /// Implementations should return a frame snapshot, not query platform layout here.
    fn visual_viewport_bounds(&self) -> Bounds<Pixels> {
        Bounds::new(Point::default(), self.content_size())
    }
    /// Registers a callback when visible geometry may have changed.
    ///
    /// This requests a frame; backends can sample the new viewport and safe-area
    /// geometry in `prepare_frame` rather than updating it inside the callback.
    fn on_visual_viewport_changed(&self, callback: Box<dyn FnMut()>) {
        self.callbacks().visual_viewport_changed.set(callback);
    }
    /// Samples platform geometry before a draw, returning whether view caches must be invalidated.
    ///
    /// Geometry getters must remain consistent throughout the ensuing draw.
    /// Do not invoke callbacks here: GPUI is already updating this window.
    fn prepare_frame(&self) -> bool {
        false
    }

    // endregion: Shared

    // region: macOS

    #[cfg(target_os = "macos")]
    fn set_edited(&mut self, edited: bool);
    #[cfg(target_os = "macos")]
    fn set_document_path(&self, path: Option<&std::path::Path>);
    #[cfg(target_os = "macos")]
    fn toggle_simple_fullscreen(&self);
    #[cfg(target_os = "macos")]
    fn is_simple_fullscreen(&self) -> bool;
    #[cfg(target_os = "macos")]
    fn set_traffic_light_position(&self, position: Point<Pixels>);
    #[cfg(target_os = "macos")]
    fn show_character_palette(&self);

    #[cfg(target_os = "macos")]
    fn tabbed_windows(&self) -> Option<Vec<crate::SystemWindowTab>>;
    #[cfg(target_os = "macos")]
    fn tab_bar_visible(&self) -> bool;
    #[cfg(target_os = "macos")]
    fn on_move_tab_to_new_window(&self, callback: Box<dyn FnMut()>) {
        self.callbacks().move_tab_to_new_window.set(callback);
    }
    #[cfg(target_os = "macos")]
    fn on_merge_all_windows(&self, callback: Box<dyn FnMut()>) {
        self.callbacks().merge_all_windows.set(callback);
    }
    #[cfg(target_os = "macos")]
    fn on_select_previous_tab(&self, callback: Box<dyn FnMut()>) {
        self.callbacks().select_previous_tab.set(callback);
    }
    #[cfg(target_os = "macos")]
    fn on_select_next_tab(&self, callback: Box<dyn FnMut()>) {
        self.callbacks().select_next_tab.set(callback);
    }
    #[cfg(target_os = "macos")]
    fn on_toggle_tab_bar(&self, callback: Box<dyn FnMut()>) {
        self.callbacks().toggle_tab_bar.set(callback);
    }
    #[cfg(target_os = "macos")]
    fn merge_all_windows(&self);
    #[cfg(target_os = "macos")]
    fn move_tab_to_new_window(&self);
    #[cfg(target_os = "macos")]
    fn toggle_window_tab_overview(&self);
    #[cfg(target_os = "macos")]
    fn set_tabbing_identifier(&self, identifier: Option<String>);

    // endregion: macOS

    // region: Windows

    #[cfg(target_os = "windows")]
    fn get_raw_handle(&self) -> windows::Win32::Foundation::HWND;

    // endregion: Windows

    // region: Linux and FreeBSD

    #[cfg(any(target_os = "linux", target_os = "freebsd"))]
    fn request_decorations(&self, decorations: WindowDecorations);

    // endregion: Linux and FreeBSD

    // region: X11

    #[doc(hidden)]
    #[cfg(all(any(target_os = "linux", target_os = "freebsd"), feature = "x11"))]
    fn set_initial_position_hint(&self) -> anyhow::Result<()> {
        Ok(())
    }

    #[cfg(all(any(target_os = "linux", target_os = "freebsd"), feature = "x11"))]
    fn map_window(&mut self) -> anyhow::Result<()>;

    // endregion: X11

    // region: Wayland

    #[cfg(all(any(target_os = "linux", target_os = "freebsd"), feature = "wayland"))]
    fn set_exclusive_zone(&self, zone: Pixels);
    #[cfg(all(any(target_os = "linux", target_os = "freebsd"), feature = "wayland"))]
    fn set_exclusive_edge(&self, edge: layer_shell::Anchor);
    #[cfg(all(any(target_os = "linux", target_os = "freebsd"), feature = "wayland"))]
    fn set_client_corner_radii(&self, radii: Corners<Pixels>);

    // endregion: Wayland

    // region: Testing

    /// Renders the given scene to a texture and returns the pixel data as a BGRA image.
    /// This does not present the frame to screen - useful for visual testing where we want
    /// to capture what would be rendered without displaying it or requiring the window to be visible.
    #[cfg(any(test, feature = "test-support"))]
    fn render_to_image(&self, _scene: &Scene) -> Result<crate::BgraImage> {
        anyhow::bail!("render_to_image not implemented for this platform")
    }

    // endregion: Testing
}

/// A renderer for headless windows that can produce real rendered output.
#[cfg(any(test, feature = "headless-renderer"))]
pub trait PlatformHeadlessRenderer {
    /// Render a scene and return the result as a BGRA image.
    fn render_scene_to_image(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> Result<crate::BgraImage>;

    /// Render a scene to an offscreen target without reading the result back.
    ///
    /// This is the headless analogue of presenting a frame: it performs the
    /// same CPU-side scene encoding and GPU submission as drawing to a real
    /// window, but doesn't block on GPU completion or copy pixels back.
    fn render_scene(&mut self, scene: &Scene, size: Size<DevicePixels>) -> Result<()>;

    /// Returns the sprite atlas used by this renderer.
    fn sprite_atlas(&self) -> Rc<dyn PlatformAtlas>;

    /// Whether this renderer draws [`crate::BackdropEffect`]s.
    fn supports_backdrop_effects(&self) -> bool;

    /// Whether `effect` can be drawn without building anything, and what still has to run on another thread for that.
    /// See [`Window::prepare_backdrop_effect`].
    fn prepare_backdrop_effect(
        &self,
        _effect: &BackdropEffect,
    ) -> (EffectState, Option<EffectBuild>) {
        (EffectState::unsupported(), None)
    }

    /// Waits for frames submitted by [`Self::render_scene`] since the last call to
    /// finish, then returns their GPU statistics. Fails with [`GpuStatsUnsupported`]
    /// when this renderer can't measure GPU work.
    #[cfg(feature = "bench-support")]
    fn take_gpu_stats(&mut self) -> Result<GpuStats> {
        Err(GpuStatsUnsupported.into())
    }
}

/// GPU statistics for frames submitted by [`PlatformHeadlessRenderer::render_scene`].
#[cfg(feature = "bench-support")]
#[derive(Clone, Debug, Default)]
pub struct GpuStats {
    /// How long the GPU spent executing each frame, in submission order.
    pub frame_times: Vec<std::time::Duration>,
    /// How many times vertex shaders ran for each frame, in submission order.
    /// Unlike frame times, this doesn't depend on GPU clocks or load.
    pub vertex_shader_invocations: Vec<u64>,
    /// How many times fragment shaders ran for each frame, in submission order.
    /// Unlike frame times, this doesn't depend on GPU clocks or load.
    pub fragment_shader_invocations: Vec<u64>,
}

/// Returned by [`PlatformHeadlessRenderer::take_gpu_stats`] when the renderer
/// can't measure GPU work.
#[cfg(feature = "bench-support")]
#[derive(Debug, thiserror::Error)]
#[error("this renderer can't measure GPU work")]
pub struct GpuStatsUnsupported;

/// Type alias for runnables with metadata.
/// Previously an enum with a single variant, now simplified to a direct type alias.
#[doc(hidden)]
pub type RunnableVariant = Runnable<RunnableMeta>;

#[cfg(not(target_family = "wasm"))]
fn run_blocking(runnable: RunnableVariant) {
    let _timing = crate::profiler::profile_blocking_task(runnable.metadata());
    runnable.run();
}

#[doc(hidden)]
pub type TimerResolutionGuard = gpui_util::Deferred<Box<dyn FnOnce() + Send>>;

#[doc(hidden)]
pub enum TasksIncluded {
    OnlyCompleted,
    CompletedAndRunning,
}

/// Native dispatch primitives used by GPUI's platform scheduler.
#[doc(hidden)]
pub trait PlatformDispatcher: Send + Sync {
    fn is_main_thread(&self) -> bool;
    fn dispatch(&self, runnable: RunnableVariant, priority: Priority);

    /// Runs synchronous work separately from cooperative workers on native platforms.
    fn dispatch_blocking(&self, runnable: RunnableVariant) {
        cfg_select! {
            target_family = "wasm" => self.dispatch(runnable, Priority::default()),
            _ => blocking::unblock(move || run_blocking(runnable)).detach(),
        }
    }

    fn dispatch_on_main_thread(&self, runnable: RunnableVariant, priority: Priority);
    fn dispatch_after(&self, duration: Duration, runnable: RunnableVariant);

    fn dispatch_on_main_thread_when_idle(
        &self,
        runnable: RunnableVariant,
        timeout: Option<Duration>,
    ) {
        let _ = timeout;
        self.dispatch_on_main_thread(runnable, Priority::Low);
    }

    fn idle_time_remaining(&self) -> Option<Duration> {
        None
    }

    /// Starts `body` on a new named thread without blocking the caller.
    /// Apply `priority` before running the body where the platform supports it.
    fn spawn_dedicated_thread(
        &self,
        name: String,
        priority: crate::ThreadPriority,
        body: Box<dyn FnOnce() + Send>,
    ) -> Result<()>;

    fn now(&self) -> Instant {
        Instant::now()
    }

    fn increase_timer_resolution(&self) -> TimerResolutionGuard {
        gpui_util::defer(Box::new(|| {}))
    }
}

/// A generic family whose concrete font name is chosen by the text backend.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GenericFontFamily {
    /// A face with serifs.
    Serif,
    /// A face without serifs.
    SansSerif,
    /// A fixed-width face.
    Monospace,
    /// A handwriting or script face.
    Cursive,
    /// A decorative face.
    Fantasy,
}

/// A font file and the index of the selected face within it.
#[derive(Clone)]
pub struct FontData {
    /// Complete font bytes, shared across consumers and faces of a collection.
    pub data: Arc<dyn AsRef<[u8]> + Send + Sync>,
    /// Zero for a standalone font.
    pub index: u32,
}

#[expect(missing_docs)]
pub trait PlatformTextSystem: Send + Sync {
    fn add_fonts(&self, fonts: Vec<Cow<'static, [u8]>>) -> Result<()>;
    /// Installs a nonblocking sink for unresolved grapheme clusters.
    fn set_missing_glyph_sink(&self, _sink: Option<Arc<dyn MissingGlyphSink>>) {}
    /// Get all available font names.
    fn all_font_names(&self) -> Vec<String>;
    /// Get the font ID for a font descriptor.
    fn font_id(&self, descriptor: &Font) -> Result<FontId>;
    /// Returns the platform's preferred name for a generic family, if available.
    fn generic_font_family(&self, _family: GenericFontFamily) -> Option<SharedString> {
        None
    }
    /// Returns the selected face for consumers that need outlines, such as SVG text.
    /// Backends that copy or reconstruct font files should reuse the bytes across calls.
    /// Returns `None` when the platform does not expose the font file.
    fn font_data(&self, _font_id: FontId) -> Option<FontData> {
        None
    }
    /// Selects a face covering `character` in the style of `font_id`, skipping
    /// faces already tried. The result must be loadable through [`Self::font_data`].
    fn fallback_font(
        &self,
        _font_id: FontId,
        _character: char,
        _excluded: &[FontId],
    ) -> Option<FontId> {
        None
    }
    /// Prewarm any system font caches needed to shape text.
    fn prewarm_fonts(&self, _font_ids: &[FontId]) {}
    /// Get metrics for a font.
    fn font_metrics(&self, font_id: FontId) -> FontMetrics;
    /// Get the glyph's ink bounds in unscaled font units, with y increasing
    /// upward from the baseline. The origin is the lower-left corner.
    fn typographic_bounds(&self, font_id: FontId, glyph_id: GlyphId) -> Result<Bounds<f32>>;
    /// Get the advance width for a glyph.
    fn advance(&self, font_id: FontId, glyph_id: GlyphId) -> Result<Size<f32>>;
    /// Get the glyph ID for a character.
    fn glyph_for_char(&self, font_id: FontId, ch: char) -> Option<GlyphId>;
    /// The font size in which to rasterize a glyph. It can differ from the one in `params` if both
    /// give the same bounds and pixels, so that such sizes share a tile.
    fn glyph_raster_size(&self, params: &RenderGlyphParams) -> Pixels {
        params.font_size
    }
    /// Get raster bounds for a glyph.
    fn glyph_raster_bounds(&self, params: &RenderGlyphParams) -> Result<Bounds<DevicePixels>>;
    /// Rasterize a glyph.
    fn rasterize_glyph(
        &self,
        params: &RenderGlyphParams,
        raster_bounds: Bounds<DevicePixels>,
    ) -> Result<(Size<DevicePixels>, Vec<u8>)>;
    /// Layout a line of text with the given font runs.
    fn layout_line(&self, text: &str, font_size: Pixels, runs: &[FontRun]) -> LineLayout;
    /// Returns the recommended text rendering mode for the given font and size.
    fn recommended_rendering_mode(&self, _font_id: FontId, _font_size: Pixels)
    -> TextRenderingMode;
    /// Returns the dilation level to use for a glyph painted in the given color.
    fn glyph_dilation_for_color(&self, _color: Hsla) -> u8 {
        0
    }
}

#[expect(missing_docs)]
pub struct NoopTextSystem;

#[expect(missing_docs)]
impl NoopTextSystem {
    #[allow(dead_code)]
    pub fn new() -> Self {
        Self
    }
}

impl PlatformTextSystem for NoopTextSystem {
    fn add_fonts(&self, _fonts: Vec<Cow<'static, [u8]>>) -> Result<()> {
        Ok(())
    }

    fn all_font_names(&self) -> Vec<String> {
        Vec::new()
    }

    fn font_id(&self, _descriptor: &Font) -> Result<FontId> {
        Ok(FontId(1))
    }

    fn font_metrics(&self, _font_id: FontId) -> FontMetrics {
        FontMetrics {
            units_per_em: 1000,
            ascent: 1025.0,
            descent: -275.0,
            line_gap: 0.0,
            underline_position: -95.0,
            underline_thickness: 60.0,
            cap_height: 698.0,
            x_height: 516.0,
            bounding_box: Bounds {
                origin: Point {
                    x: -260.0,
                    y: -245.0,
                },
                size: Size {
                    width: 1501.0,
                    height: 1364.0,
                },
            },
        }
    }

    fn typographic_bounds(&self, _font_id: FontId, _glyph_id: GlyphId) -> Result<Bounds<f32>> {
        Ok(Bounds {
            origin: Point { x: 54.0, y: 0.0 },
            size: size(392.0, 528.0),
        })
    }

    fn advance(&self, _font_id: FontId, glyph_id: GlyphId) -> Result<Size<f32>> {
        Ok(size(600.0 * glyph_id.0 as f32, 0.0))
    }

    fn glyph_for_char(&self, _font_id: FontId, ch: char) -> Option<GlyphId> {
        Some(GlyphId(ch.len_utf16() as u32))
    }

    fn glyph_raster_bounds(&self, _params: &RenderGlyphParams) -> Result<Bounds<DevicePixels>> {
        Ok(Default::default())
    }

    fn rasterize_glyph(
        &self,
        _params: &RenderGlyphParams,
        raster_bounds: Bounds<DevicePixels>,
    ) -> Result<(Size<DevicePixels>, Vec<u8>)> {
        Ok((raster_bounds.size, Vec::new()))
    }

    fn layout_line(&self, text: &str, font_size: Pixels, _runs: &[FontRun]) -> LineLayout {
        let mut position = px(0.);
        let metrics = self.font_metrics(FontId(0));
        let em_width = font_size
            * self
                .advance(FontId(0), self.glyph_for_char(FontId(0), 'm').unwrap())
                .unwrap()
                .width
            / metrics.units_per_em as f32;
        let mut glyphs = crate::ShapedGlyphs::default();
        for (ix, c) in text.char_indices() {
            if let Some(glyph) = self.glyph_for_char(FontId(0), c) {
                glyphs.push(ShapedGlyph {
                    id: glyph,
                    position: point(position, px(0.)),
                    index: ix,
                    is_emoji: glyph.0 == 2,
                });
                if glyph.0 == 2 {
                    position += em_width * 2.0;
                } else {
                    position += em_width;
                }
            } else {
                position += em_width
            }
        }
        let mut runs = Vec::default();
        if !glyphs.is_empty() {
            runs.push(ShapedRun {
                font_id: FontId(0),
                glyphs,
            });
        } else {
            position = px(0.);
        }

        LineLayout {
            font_size,
            width: position,
            ascent: font_size * (metrics.ascent / metrics.units_per_em as f32),
            descent: font_size * (-metrics.descent / metrics.units_per_em as f32),
            runs,
            len: text.len(),
        }
    }

    fn recommended_rendering_mode(
        &self,
        _font_id: FontId,
        _font_size: Pixels,
    ) -> TextRenderingMode {
        TextRenderingMode::Grayscale
    }
}

// Adapted from https://github.com/microsoft/terminal/blob/1283c0f5b99a2961673249fa77c6b986efb5086c/src/renderer/atlas/dwrite.cpp
// Copyright (c) Microsoft Corporation.
// Licensed under the MIT license.
/// Compute gamma correction ratios for subpixel text rendering.
#[allow(dead_code)]
pub fn get_gamma_correction_ratios(gamma: f32) -> [f32; 4] {
    const GAMMA_INCORRECT_TARGET_RATIOS: [[f32; 4]; 13] = [
        [0.0000 / 4.0, 0.0000 / 4.0, 0.0000 / 4.0, 0.0000 / 4.0], // gamma = 1.0
        [0.0166 / 4.0, -0.0807 / 4.0, 0.2227 / 4.0, -0.0751 / 4.0], // gamma = 1.1
        [0.0350 / 4.0, -0.1760 / 4.0, 0.4325 / 4.0, -0.1370 / 4.0], // gamma = 1.2
        [0.0543 / 4.0, -0.2821 / 4.0, 0.6302 / 4.0, -0.1876 / 4.0], // gamma = 1.3
        [0.0739 / 4.0, -0.3963 / 4.0, 0.8167 / 4.0, -0.2287 / 4.0], // gamma = 1.4
        [0.0933 / 4.0, -0.5161 / 4.0, 0.9926 / 4.0, -0.2616 / 4.0], // gamma = 1.5
        [0.1121 / 4.0, -0.6395 / 4.0, 1.1588 / 4.0, -0.2877 / 4.0], // gamma = 1.6
        [0.1300 / 4.0, -0.7649 / 4.0, 1.3159 / 4.0, -0.3080 / 4.0], // gamma = 1.7
        [0.1469 / 4.0, -0.8911 / 4.0, 1.4644 / 4.0, -0.3234 / 4.0], // gamma = 1.8
        [0.1627 / 4.0, -1.0170 / 4.0, 1.6051 / 4.0, -0.3347 / 4.0], // gamma = 1.9
        [0.1773 / 4.0, -1.1420 / 4.0, 1.7385 / 4.0, -0.3426 / 4.0], // gamma = 2.0
        [0.1908 / 4.0, -1.2652 / 4.0, 1.8650 / 4.0, -0.3476 / 4.0], // gamma = 2.1
        [0.2031 / 4.0, -1.3864 / 4.0, 1.9851 / 4.0, -0.3501 / 4.0], // gamma = 2.2
    ];

    const NORM13: f32 = ((0x10000 as f64) / (255.0 * 255.0) * 4.0) as f32;
    const NORM24: f32 = ((0x100 as f64) / (255.0) * 4.0) as f32;

    let index = ((gamma * 10.0).round() as usize).clamp(10, 22) - 10;
    let ratios = GAMMA_INCORRECT_TARGET_RATIOS[index];

    [
        ratios[0] * NORM13,
        ratios[1] * NORM24,
        ratios[2] * NORM13,
        ratios[3] * NORM24,
    ]
}

/// Validates an RFC 3986 URL scheme name such as `myapp` for `myapp://` links.
///
/// A valid scheme is non-empty, starts with an ASCII letter, and contains only
/// ASCII letters, digits, `+`, `-`, and `.`.
pub fn validate_url_scheme(scheme: &str) -> Result<()> {
    let is_scheme = scheme.starts_with(|first: char| first.is_ascii_alphabetic())
        && scheme
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"+-.".contains(&byte));
    anyhow::ensure!(is_scheme, "{scheme:?} is not a valid URL scheme");
    Ok(())
}

/// How the renderers for Linux and the web correct the contrast and gamma of glyphs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlyphCorrection {
    /// The result of [`get_gamma_correction_ratios`].
    pub gamma_ratios: [f32; 4],
    /// How much to raise the contrast of glyphs with one coverage per pixel.
    pub grayscale_enhanced_contrast: f32,
    /// How much to raise the contrast of glyphs with a coverage for each subpixel.
    pub subpixel_enhanced_contrast: f32,
}

impl GlyphCorrection {
    /// Reads the variables `GPUI_FONTS_GAMMA`, `GPUI_FONTS_GRAYSCALE_ENHANCED_CONTRAST` and
    /// `GPUI_FONTS_SUBPIXEL_ENHANCED_CONTRAST`, which all have defaults.
    pub fn from_env() -> Self {
        let read = |name: &str, default: f32| {
            std::env::var(name)
                .ok()
                .and_then(|value| value.parse().ok())
                .unwrap_or(default)
        };
        let gamma = read("GPUI_FONTS_GAMMA", 1.8).clamp(1.0, 2.2);
        Self {
            gamma_ratios: get_gamma_correction_ratios(gamma),
            grayscale_enhanced_contrast: read("GPUI_FONTS_GRAYSCALE_ENHANCED_CONTRAST", 1.0)
                .max(0.0),
            subpixel_enhanced_contrast: read("GPUI_FONTS_SUBPIXEL_ENHANCED_CONTRAST", 0.5).max(0.0),
        }
    }
}

#[derive(PartialEq, Eq, Hash, Clone)]
#[expect(missing_docs)]
pub enum AtlasKey {
    Glyph(RenderGlyphParams),
    Svg(RenderSvgParams),
    Image(RenderImageParams),
}

impl AtlasKey {
    /// Returns the texture kind for this atlas key.
    pub fn texture_kind(&self) -> AtlasTextureKind {
        match self {
            AtlasKey::Glyph(params) => {
                if params.is_emoji {
                    AtlasTextureKind::Polychrome
                } else if params.subpixel_rendering {
                    AtlasTextureKind::Subpixel
                } else {
                    AtlasTextureKind::Monochrome
                }
            }
            AtlasKey::Svg(_) => AtlasTextureKind::Monochrome,
            AtlasKey::Image(_) => AtlasTextureKind::Polychrome,
        }
    }
}

impl From<RenderGlyphParams> for AtlasKey {
    fn from(params: RenderGlyphParams) -> Self {
        Self::Glyph(params)
    }
}

impl From<RenderSvgParams> for AtlasKey {
    fn from(params: RenderSvgParams) -> Self {
        Self::Svg(params)
    }
}

impl From<RenderImageParams> for AtlasKey {
    fn from(params: RenderImageParams) -> Self {
        Self::Image(params)
    }
}

/// CPU-side information stored with a sprite atlas allocation.
#[derive(Clone, Copy)]
pub struct AtlasEntry {
    /// The allocation used by the renderer.
    pub tile: AtlasTile,
    /// Original SVG dimensions, if supplied when the tile was built.
    pub svg_size: Option<Size<f32>>,
}

#[expect(missing_docs)]
pub trait PlatformAtlas {
    /// Maximum supported tile width or height, in device pixels.
    fn max_texture_dimension(&self) -> DevicePixels {
        DevicePixels(i32::MAX)
    }

    /// The builder runs with the atlas mutably borrowed and must not re-enter the same atlas.
    fn get_or_insert_with<'a>(
        &self,
        key: AtlasKey,
        build: &mut dyn FnMut() -> Result<Option<(Size<DevicePixels>, Cow<'a, [u8]>)>>,
    ) -> Result<Option<AtlasTile>>;

    /// Cache an SVG mask together with its intrinsic dimensions. The builder must not
    /// re-enter the atlas. Backends using the default re-read SVG dimensions on hits.
    fn get_or_insert_svg_with(
        &self,
        key: RenderSvgParams,
        build: &mut dyn FnMut() -> Result<Option<crate::SvgAlphaMask>>,
    ) -> Result<Option<AtlasEntry>> {
        let mut svg_size = None;
        let tile = self.get_or_insert_with(key.into(), &mut || {
            let Some(mask) = build()? else {
                return Ok(None);
            };
            svg_size = Some(mask.intrinsic_size);
            Ok(Some((mask.size, Cow::Owned(mask.bytes))))
        })?;
        Ok(tile.map(|tile| AtlasEntry { tile, svg_size }))
    }

    /// The tile of a BGRA image, which is drawn from `pixels` themselves if it isn't cached yet.
    /// Returns `None` if the atlas can't read them where they are or their colors still have to be
    /// multiplied by their alpha. Then [`Self::get_or_insert_with`] copies the image.
    #[doc(hidden)]
    fn share_image(
        &self,
        _key: RenderImageParams,
        _size: Size<DevicePixels>,
        _pixels: &Arc<Vec<u8>>,
        _is_premultiplied: bool,
    ) -> Result<Option<AtlasTile>> {
        Ok(None)
    }

    fn remove(&self, key: &AtlasKey);

    fn remove_where(&self, predicate: &mut dyn FnMut(&AtlasKey) -> bool);

    fn texture_bytes(&self, texture_id: AtlasTextureId) -> usize;

    /// Sample tile index usage once per window draw, outside eviction batches.
    #[doc(hidden)]
    fn trim_tile_index(&self) {}

    /// Release the textures that were kept for the next frame, because none follows soon.
    #[doc(hidden)]
    fn release_spare_textures(&self) {}

    /// Returns `true` if the atlas was cleared or any glyph tile was removed
    /// since the last call.
    fn take_glyphs_invalidated(&self) -> bool;

    #[cfg(any(test, feature = "test-support", feature = "bench-support"))]
    fn contains(&self, _key: &AtlasKey) -> bool {
        false
    }
}

#[doc(hidden)]
pub trait AtlasBackend {
    fn max_texture_dimension(&self) -> DevicePixels {
        DevicePixels(i32::MAX)
    }

    fn is_available(&self) -> bool {
        true
    }

    fn insert(
        &mut self,
        kind: AtlasTextureKind,
        is_image: bool,
        size: Size<DevicePixels>,
        bytes: &[u8],
    ) -> Result<AtlasTile>;

    fn can_share_image(&self, _pixels: &[u8]) -> bool {
        false
    }

    fn share_image(
        &mut self,
        _size: Size<DevicePixels>,
        _pixels: &Arc<Vec<u8>>,
        _is_premultiplied: bool,
    ) -> Result<Option<AtlasTile>> {
        Ok(None)
    }

    fn remove(&mut self, tile: AtlasTile);

    fn texture_bytes(&self, texture_id: AtlasTextureId) -> usize;

    fn trim(&mut self) {}

    fn release_spare_textures(&mut self) {}
}

#[doc(hidden)]
pub struct AtlasState<Backend> {
    tiles_by_key: FxHashMap<AtlasKey, AtlasEntry>,
    tile_index_retention: crate::buffer_retention::BufferRetention,
    glyphs_invalidated: Rc<Cell<bool>>,
    pub backend: Backend,
}

impl<Backend> AtlasState<Backend> {
    pub fn new(backend: Backend) -> Self {
        Self {
            tiles_by_key: FxHashMap::default(),
            tile_index_retention: crate::buffer_retention::BufferRetention::default(),
            glyphs_invalidated: Rc::default(),
            backend,
        }
    }

    fn glyphs_invalidated_flag(&self) -> Rc<Cell<bool>> {
        self.glyphs_invalidated.clone()
    }

    pub fn contains(&self, key: &AtlasKey) -> bool {
        self.tiles_by_key.contains_key(key)
    }

    pub fn clear(&mut self, reset_backend: impl FnOnce(&mut Backend)) {
        self.tiles_by_key.clear();
        reset_backend(&mut self.backend);
        self.glyphs_invalidated.set(true);
    }
}

impl<Backend: Default> Default for AtlasState<Backend> {
    fn default() -> Self {
        Self::new(Backend::default())
    }
}

impl<Backend: AtlasBackend> AtlasState<Backend> {
    pub fn get_or_insert_with<'a>(
        &mut self,
        key: AtlasKey,
        build: &mut dyn FnMut() -> Result<Option<(Size<DevicePixels>, Cow<'a, [u8]>)>>,
    ) -> Result<Option<AtlasTile>> {
        if !self.backend.is_available() {
            return Ok(None);
        }
        let entry =
            self.get_or_insert_entry(
                key,
                || Ok(build()?.map(|(size, bytes)| (size, bytes, None))),
            )?;
        Ok(entry.map(|entry| entry.tile))
    }

    pub fn share_image(
        &mut self,
        key: RenderImageParams,
        size: Size<DevicePixels>,
        pixels: &Arc<Vec<u8>>,
        is_premultiplied: bool,
    ) -> Result<Option<AtlasTile>> {
        if !self.backend.is_available() || !self.backend.can_share_image(pixels) {
            return Ok(None);
        }
        match self.tiles_by_key.entry(key.into()) {
            Entry::Occupied(entry) => Ok(Some(entry.get().tile)),
            Entry::Vacant(entry) => {
                let tile = self.backend.share_image(size, pixels, is_premultiplied)?;
                if let Some(tile) = tile {
                    entry.insert(AtlasEntry {
                        tile,
                        svg_size: None,
                    });
                }
                Ok(tile)
            }
        }
    }

    pub fn get_or_insert_svg_with(
        &mut self,
        key: RenderSvgParams,
        build: &mut dyn FnMut() -> Result<Option<crate::SvgAlphaMask>>,
    ) -> Result<Option<AtlasEntry>> {
        if !self.backend.is_available() {
            return Ok(None);
        }
        self.get_or_insert_entry(key.into(), || {
            Ok(build()?.map(|mask| (mask.size, Cow::Owned(mask.bytes), Some(mask.intrinsic_size))))
        })
    }

    fn get_or_insert_entry<'a>(
        &mut self,
        key: AtlasKey,
        build: impl FnOnce() -> Result<Option<(Size<DevicePixels>, Cow<'a, [u8]>, Option<Size<f32>>)>>,
    ) -> Result<Option<AtlasEntry>> {
        match self.tiles_by_key.entry(key) {
            Entry::Occupied(entry) => Ok(Some(*entry.get())),
            Entry::Vacant(entry) => {
                profiling::scope!("new tile");
                let _stage = crate::enter_frame_stage(crate::FrameStage::Tiles);
                let Some((size, bytes, svg_size)) = build()? else {
                    return Ok(None);
                };
                let is_image = matches!(entry.key(), AtlasKey::Image(_));
                let tile =
                    self.backend
                        .insert(entry.key().texture_kind(), is_image, size, &bytes)?;
                Ok(Some(*entry.insert(AtlasEntry { tile, svg_size })))
            }
        }
    }

    pub fn remove(&mut self, key: &AtlasKey) {
        if let Some(entry) = self.tiles_by_key.remove(key) {
            self.backend.remove(entry.tile);
            if matches!(key, AtlasKey::Glyph(_)) {
                self.glyphs_invalidated.set(true);
            }
        }
    }

    pub fn remove_where(&mut self, mut predicate: impl FnMut(&AtlasKey) -> bool) {
        let backend = &mut self.backend;
        let mut removed_glyph = false;
        self.tiles_by_key.retain(|key, entry| {
            if predicate(key) {
                removed_glyph |= matches!(key, AtlasKey::Glyph(_));
                backend.remove(entry.tile);
                false
            } else {
                true
            }
        });
        if removed_glyph {
            self.glyphs_invalidated.set(true);
        }
    }

    pub fn texture_bytes(&self, texture_id: AtlasTextureId) -> usize {
        self.backend.texture_bytes(texture_id)
    }

    /// Keep room for scrolling through full pages, but release a gallery's
    /// high-water allocation once the smaller working set has settled.
    pub fn trim_tile_index(&mut self) {
        let used = self.tiles_by_key.len();
        crate::buffer_retention::shrink_map(
            &mut self.tiles_by_key,
            &mut self.tile_index_retention,
            used,
        );
        self.backend.trim();
    }

    pub fn release_spare_textures(&mut self) {
        self.backend.release_spare_textures();
    }
}

/// Shared cell and glyph-invalidation tracking backing a [`PlatformAtlas`] implementation.
#[doc(hidden)]
pub struct SharedAtlas<Backend> {
    state: RefCell<AtlasState<Backend>>,
    glyphs_invalidated: Rc<Cell<bool>>,
}

impl<Backend> SharedAtlas<Backend> {
    pub fn new(backend: Backend) -> Self {
        let state = AtlasState::new(backend);
        let glyphs_invalidated = state.glyphs_invalidated_flag();
        Self {
            state: RefCell::new(state),
            glyphs_invalidated,
        }
    }

    pub fn borrow(&self) -> std::cell::Ref<'_, AtlasState<Backend>> {
        self.state.borrow()
    }

    pub fn borrow_mut(&self) -> std::cell::RefMut<'_, AtlasState<Backend>> {
        self.state.borrow_mut()
    }

    pub fn get_mut(&mut self) -> &mut AtlasState<Backend> {
        self.state.get_mut()
    }

    pub fn take_glyphs_invalidated(&self) -> bool {
        self.glyphs_invalidated.take()
    }
}

impl<Backend: Default> Default for SharedAtlas<Backend> {
    fn default() -> Self {
        Self::new(Backend::default())
    }
}

/// Implements [`PlatformAtlas`] for a wrapper type whose `$field` is a [`SharedAtlas`].
#[doc(hidden)]
#[macro_export]
macro_rules! delegate_platform_atlas {
    (
        $type:ty,
        $field:ident,
        remove: |$remove_this:ident, $key:ident| $remove_body:expr,
        remove_where: |$where_this:ident, $predicate:ident| $where_body:expr,
        $($extra:item)*
    ) => {
        impl $crate::PlatformAtlas for $type {
            fn max_texture_dimension(&self) -> $crate::DevicePixels {
                $crate::AtlasBackend::max_texture_dimension(&self.$field.borrow().backend)
            }

            fn get_or_insert_with<'a>(
                &self,
                key: $crate::AtlasKey,
                build: &mut dyn FnMut() -> $crate::Result<
                    Option<(
                        $crate::Size<$crate::DevicePixels>,
                        std::borrow::Cow<'a, [u8]>,
                    )>,
                >,
            ) -> $crate::Result<Option<$crate::AtlasTile>> {
                self.$field.borrow_mut().get_or_insert_with(key, build)
            }

            fn get_or_insert_svg_with(
                &self,
                key: $crate::RenderSvgParams,
                build: &mut dyn FnMut() -> $crate::Result<Option<$crate::SvgAlphaMask>>,
            ) -> $crate::Result<Option<$crate::AtlasEntry>> {
                self.$field.borrow_mut().get_or_insert_svg_with(key, build)
            }

            fn share_image(
                &self,
                key: $crate::RenderImageParams,
                size: $crate::Size<$crate::DevicePixels>,
                pixels: &std::sync::Arc<Vec<u8>>,
                is_premultiplied: bool,
            ) -> $crate::Result<Option<$crate::AtlasTile>> {
                self.$field
                    .borrow_mut()
                    .share_image(key, size, pixels, is_premultiplied)
            }

            fn remove(&self, $key: &$crate::AtlasKey) {
                let $remove_this = self;
                $remove_body;
            }

            fn remove_where(&self, $predicate: &mut dyn FnMut(&$crate::AtlasKey) -> bool) {
                let $where_this = self;
                $where_body;
            }

            fn texture_bytes(&self, texture_id: $crate::AtlasTextureId) -> usize {
                self.$field.borrow().texture_bytes(texture_id)
            }

            fn trim_tile_index(&self) {
                self.$field.borrow_mut().trim_tile_index();
            }

            fn release_spare_textures(&self) {
                self.$field.borrow_mut().release_spare_textures();
            }

            fn take_glyphs_invalidated(&self) -> bool {
                self.$field.take_glyphs_invalidated()
            }

            $($extra)*
        }
    };
    ($type:ty, $field:ident $(, $($extra:item)*)?) => {
        $crate::delegate_platform_atlas!(
            $type,
            $field,
            remove: |this, key| this.$field.borrow_mut().remove(key),
            remove_where: |this, predicate| this.$field.borrow_mut().remove_where(predicate),
            $( $($extra)* )?
        );
    };
}

/// A sprite atlas for windows without a GPU. It hands out uniquely identified
/// tiles without uploading any pixels, so glyph, SVG, and image painting can
/// run to completion in tests and headless platforms.
#[derive(Default)]
pub struct HeadlessAtlas {
    state: SharedAtlas<HeadlessAtlasBackend>,
}

#[doc(hidden)]
#[derive(Default)]
pub struct HeadlessAtlasBackend {
    next_id: u32,
    texture_bytes: FxHashMap<AtlasTextureId, usize>,
}

impl AtlasBackend for HeadlessAtlasBackend {
    fn insert(
        &mut self,
        kind: AtlasTextureKind,
        _is_image: bool,
        size: Size<DevicePixels>,
        _bytes: &[u8],
    ) -> Result<AtlasTile> {
        self.next_id += 1;
        let texture_id = AtlasTextureId {
            index: self.next_id,
            kind,
        };
        self.next_id += 1;
        let tile_id = self.next_id;
        let bytes = crate::atlas::atlas_texture_byte_size(kind, size);
        self.texture_bytes.insert(texture_id, bytes);
        Ok(AtlasTile {
            texture_id,
            tile_id: TileId(tile_id),
            padding: 0,
            bounds: Bounds {
                origin: Point::default(),
                size,
            },
        })
    }

    fn remove(&mut self, tile: AtlasTile) {
        self.texture_bytes.remove(&tile.texture_id);
    }

    fn texture_bytes(&self, texture_id: AtlasTextureId) -> usize {
        self.texture_bytes.get(&texture_id).copied().unwrap_or(0)
    }
}

crate::delegate_platform_atlas!(
    HeadlessAtlas,
    state,
    #[cfg(any(test, feature = "test-support", feature = "bench-support"))]
    fn contains(&self, key: &AtlasKey) -> bool {
        self.state.borrow().contains(key)
    }
);

#[doc(hidden)]
pub struct AtlasTextureList<T> {
    pub textures: Vec<Option<T>>,
    pub free_list: Vec<usize>,
}

impl<T> Default for AtlasTextureList<T> {
    fn default() -> Self {
        Self {
            textures: Vec::default(),
            free_list: Vec::default(),
        }
    }
}

impl<T> ops::Index<usize> for AtlasTextureList<T> {
    type Output = Option<T>;

    fn index(&self, index: usize) -> &Self::Output {
        &self.textures[index]
    }
}

impl<T> AtlasTextureList<T> {
    #[allow(unused)]
    pub fn drain(&mut self) -> std::vec::Drain<'_, Option<T>> {
        self.free_list.clear();
        self.textures.drain(..)
    }

    /// Iterates over every live texture in slot order.
    pub fn iter(&self) -> impl DoubleEndedIterator<Item = &T> {
        self.textures.iter().flatten()
    }

    #[allow(dead_code)]
    pub fn iter_mut(&mut self) -> impl DoubleEndedIterator<Item = &mut T> {
        self.textures.iter_mut().flatten()
    }

    /// Returns a reference to the live texture at `index`, if present.
    pub fn get(&self, index: usize) -> Option<&T> {
        self.textures.get(index)?.as_ref()
    }

    /// Returns a mutable reference to the live texture at `index`, if present.
    pub fn get_mut(&mut self, index: usize) -> Option<&mut T> {
        self.textures.get_mut(index)?.as_mut()
    }

    /// Returns the slot index that [`Self::insert_at_next_index`] will occupy next.
    pub fn next_index(&self) -> usize {
        self.free_list
            .last()
            .copied()
            .unwrap_or(self.textures.len())
    }

    /// Stores `texture` in the slot reported by [`Self::next_index`] and returns a mutable
    /// reference to it.
    pub fn insert_at_next_index(&mut self, texture: T) -> &mut T {
        if let Some(index) = self.free_list.pop() {
            self.textures[index].insert(texture)
        } else {
            self.textures.push(Some(texture));
            self.textures
                .last_mut()
                .and_then(Option::as_mut)
                .expect("just pushed")
        }
    }

    /// Removes the live texture at `index` and returns its slot to the free list.
    pub fn remove_slot(&mut self, index: usize) -> Option<T> {
        let texture = self.textures.get_mut(index)?.take()?;
        self.free_list.push(index);
        Some(texture)
    }
}

/// Per-kind atlas texture lists indexed by [`AtlasTextureKind`] or [`AtlasTextureId`].
#[doc(hidden)]
pub struct AtlasTextureStorage<T> {
    lists: [AtlasTextureList<T>; 3],
    next_generation: u64,
}

impl<T> Default for AtlasTextureStorage<T> {
    fn default() -> Self {
        Self {
            lists: std::array::from_fn(|_| AtlasTextureList::default()),
            next_generation: 0,
        }
    }
}

impl<T> ops::Index<AtlasTextureKind> for AtlasTextureStorage<T> {
    type Output = AtlasTextureList<T>;

    fn index(&self, kind: AtlasTextureKind) -> &Self::Output {
        &self.lists[kind as usize]
    }
}

impl<T> ops::IndexMut<AtlasTextureKind> for AtlasTextureStorage<T> {
    fn index_mut(&mut self, kind: AtlasTextureKind) -> &mut Self::Output {
        &mut self.lists[kind as usize]
    }
}

impl<T> AtlasTextureStorage<T> {
    /// Returns a reference to the live texture identified by `id`, if present.
    pub fn get(&self, id: AtlasTextureId) -> Option<&T> {
        self[id.kind].get(id.index as usize)
    }

    /// Returns a mutable reference to the live texture identified by `id`, if present.
    pub fn get_mut(&mut self, id: AtlasTextureId) -> Option<&mut T> {
        self[id.kind].get_mut(id.index as usize)
    }

    /// Removes the live texture identified by `id` and returns its slot to the free list.
    pub fn remove_slot(&mut self, id: AtlasTextureId) -> Option<T> {
        self[id.kind].remove_slot(id.index as usize)
    }

    /// Drops all live textures and resets slot indices while preserving the monotonic generation
    /// counter so textures created after a clear or device reset never collide with prior ones.
    pub fn clear(&mut self) {
        self.lists = std::array::from_fn(|_| AtlasTextureList::default());
    }

    /// Creates an [`crate::AtlasPage`] bound to the next available slot for `kind` and a new
    /// monotonic generation.
    pub fn new_page(
        &mut self,
        kind: AtlasTextureKind,
        size: Size<DevicePixels>,
        dedicated: bool,
        is_image: bool,
        vertical_shelves: bool,
    ) -> crate::AtlasPage {
        let id = AtlasTextureId {
            index: self[kind].next_index() as u32,
            kind,
        };
        let generation = self.next_generation;
        self.next_generation = self.next_generation.wrapping_add(1);
        crate::AtlasPage::new(id, generation, size, dedicated, is_image, vertical_shelves)
    }

    /// Returns whether any slot across all texture kinds holds a live texture.
    pub fn has_live_textures(&self) -> bool {
        self.lists
            .iter()
            .any(|list| list.textures.iter().any(Option::is_some))
    }

    /// Returns the total number of freed slots waiting for reuse across all texture kinds.
    pub fn free_slot_count(&self) -> usize {
        self.lists.iter().map(|list| list.free_list.len()).sum()
    }
}

#[expect(missing_docs)]
pub struct PlatformInputHandler {
    cx: AsyncWindowContext,
    handler: Box<dyn InputHandler>,
    focus_id: Option<crate::FocusId>,
}

/// IME input can arrive without a character-producing key press.
fn hide_cursor_for_text_input(text: &str, cx: &App) {
    if !text.is_empty() && cx.cursor_hide_mode.hides_on_typing() {
        cx.platform.hide_cursor_until_mouse_moves();
    }
}

#[expect(missing_docs)]
#[cfg_attr(
    all(
        any(target_os = "linux", target_os = "freebsd"),
        not(any(feature = "x11", feature = "wayland"))
    ),
    allow(dead_code)
)]
impl PlatformInputHandler {
    pub fn new(cx: AsyncWindowContext, handler: Box<dyn InputHandler>) -> Self {
        Self {
            cx,
            handler,
            focus_id: None,
        }
    }

    pub(crate) fn with_focus(mut self, focus_id: crate::FocusId) -> Self {
        self.focus_id = Some(focus_id);
        self
    }

    /// Identifies the input field registered through [`Window::handle_input`].
    ///
    /// This identity survives adapter replacement during repaint. Backends can
    /// use it to detect a field change without restarting the keyboard session.
    pub fn focus_id(&self) -> Option<crate::FocusId> {
        self.focus_id
    }

    pub fn selected_text_range(&mut self, ignore_disabled_input: bool) -> Option<UTF16Selection> {
        self.cx
            .update(|window, cx| {
                self.handler
                    .selected_text_range(ignore_disabled_input, window, cx)
            })
            .ok()
            .flatten()
    }

    #[cfg_attr(target_os = "windows", allow(dead_code))]
    pub fn marked_text_range(&mut self) -> Option<Range<usize>> {
        self.cx
            .update(|window, cx| self.handler.marked_text_range(window, cx))
            .ok()
            .flatten()
    }

    #[cfg_attr(
        any(target_os = "linux", target_os = "freebsd", target_os = "windows"),
        allow(dead_code)
    )]
    pub fn text_for_range(
        &mut self,
        range_utf16: Range<usize>,
        adjusted: &mut Option<Range<usize>>,
    ) -> Option<String> {
        self.cx
            .update(|window, cx| {
                self.handler
                    .text_for_range(range_utf16, adjusted, window, cx)
            })
            .ok()
            .flatten()
    }

    /// Types characters that wait for the rest of a multi-key binding, so that
    /// new text goes after them.
    fn type_waiting_text(&mut self) {
        self.cx
            .update(|window, cx| {
                if !self.handler.accepts_text_input(window, cx) {
                    return;
                }
                let text = window.take_waiting_text(cx);
                if !text.is_empty() {
                    self.handler.replace_text_in_range(None, &text, window, cx);
                }
            })
            .ok();
    }

    pub fn replace_text_in_range(&mut self, replacement_range: Option<Range<usize>>, text: &str) {
        if replacement_range.is_none() && !text.is_empty() {
            self.type_waiting_text();
        }
        self.cx
            .update(|window, cx| {
                window.cancel_modifier_tap();
                hide_cursor_for_text_input(text, cx);
                self.handler
                    .replace_text_in_range(replacement_range, text, window, cx);
            })
            .ok();
    }

    /// Commits an existing composition in response to a pointer press, without
    /// treating the pending text as new typing.
    pub fn commit_text_on_pointer_press(&mut self, text: &str) {
        self.cx
            .update(|window, cx| self.handler.replace_text_in_range(None, text, window, cx))
            .ok();
    }

    pub fn replace_and_mark_text_in_range(
        &mut self,
        range_utf16: Option<Range<usize>>,
        new_text: &str,
        new_selected_range: Option<Range<usize>>,
    ) {
        if range_utf16.is_none() && !new_text.is_empty() {
            self.type_waiting_text();
        }
        self.cx
            .update(|window, cx| {
                window.cancel_modifier_tap();
                hide_cursor_for_text_input(new_text, cx);
                self.handler.replace_and_mark_text_in_range(
                    range_utf16,
                    new_text,
                    new_selected_range,
                    window,
                    cx,
                )
            })
            .ok();
    }

    #[cfg_attr(target_os = "windows", allow(dead_code))]
    pub fn unmark_text(&mut self) {
        self.cx
            .update(|window, cx| self.handler.unmark_text(window, cx))
            .ok();
    }

    pub fn paste(&mut self, item: ClipboardItem) {
        self.cx
            .update(|window, cx| self.handler.paste(item, window, cx))
            .ok();
    }

    pub fn bounds_for_range(&mut self, range_utf16: Range<usize>) -> Option<Bounds<Pixels>> {
        self.cx
            .update(|window, cx| {
                let bounds = self.handler.bounds_for_range(range_utf16, window, cx)?;
                Some(bounds.map(|value| value * window.content_scale()))
            })
            .ok()
            .flatten()
    }

    pub fn selection_bounds_for_range(&mut self, range_utf16: Range<usize>) -> Vec<Bounds<Pixels>> {
        self.cx
            .update(|window, cx| {
                let mut bounds = self
                    .handler
                    .selection_bounds_for_range(range_utf16, window, cx);
                for bounds in &mut bounds {
                    *bounds = bounds.map(|value| value * window.content_scale());
                }
                bounds
            })
            .unwrap_or_default()
    }

    #[allow(dead_code)]
    pub fn apple_press_and_hold_enabled(&mut self) -> bool {
        self.handler.apple_press_and_hold_enabled()
    }

    /// Ends a composition from inside an update, where [`Self::unmark_text`]
    /// cannot borrow the app.
    pub(crate) fn unmark_text_during_update(&mut self, window: &mut Window, cx: &mut App) {
        self.handler.unmark_text(window, cx);
    }

    pub fn dispatch_input(&mut self, input: &str, window: &mut Window, cx: &mut App) {
        self.handler.replace_text_in_range(None, input, window, cx);
    }

    /// The caret, or the start of the clause selected inside a composition.
    fn ime_caret(selection: &UTF16Selection) -> Range<usize> {
        let offset = if selection.reversed {
            selection.range.start
        } else {
            selection.range.end
        };
        offset..offset
    }

    fn ime_anchor(marked: Option<Range<usize>>, selection: &UTF16Selection) -> Range<usize> {
        match marked {
            Some(_) if !selection.range.is_empty() => selection.range.start..selection.range.start,
            _ => Self::ime_caret(selection),
        }
    }

    pub fn selected_bounds(&mut self, window: &mut Window, cx: &mut App) -> Option<Bounds<Pixels>> {
        let marked_range = self.handler.marked_text_range(window, cx);
        let selection = self.handler.selected_text_range(true, window, cx)?;
        let anchor = Self::ime_anchor(marked_range, &selection);
        let bounds = self.handler.bounds_for_range(anchor, window, cx)?;
        Some(bounds.map(|value| value * window.content_scale()))
    }

    /// The caret rectangle to report to an input method.
    pub fn ime_candidate_bounds(&mut self) -> Option<Bounds<Pixels>> {
        let marked_range = self.marked_text_range();
        let selection = self.selected_text_range(true)?;
        self.bounds_for_range(Self::ime_anchor(marked_range, &selection))
    }

    fn surrounding_text_bounds(
        &mut self,
        selection: &Range<usize>,
        around: &Range<usize>,
        fallback_end: Option<usize>,
    ) -> Option<Range<usize>> {
        let length = self.text_length_utf16();
        let bounds = match self.text_input_editable_range() {
            Some(range) => range.start..range.end.min(length.unwrap_or(range.end)),
            None => 0..length.or(fallback_end)?,
        };
        // Neither a selection nor a composition can be clipped without
        // changing which text the input method is replacing.
        let contains = |range: &Range<usize>| {
            bounds.start <= range.start && range.start <= range.end && range.end <= bounds.end
        };
        (contains(selection) && contains(around)).then_some(bounds)
    }

    fn surrounding_text_slice(
        &mut self,
        range: Range<usize>,
        bounds: &Range<usize>,
    ) -> Option<String> {
        let mut adjusted = None;
        let text = self.text_for_range(
            range.start.max(bounds.start)..range.end.min(bounds.end),
            &mut adjusted,
        )?;
        if adjusted.is_some_and(|actual| actual.start < bounds.start || actual.end > bounds.end) {
            return None;
        }
        Some(text)
    }

    /// Replaces the bytes `before` and `after` the selection, which may include
    /// marked text, with `text`. Lengths that split a character are rounded
    /// towards the selection.
    pub fn replace_surrounding_text(&mut self, before: usize, after: usize, text: &str) {
        let Some(selection) = self.selected_text_range(true) else {
            return;
        };
        let marked = self.marked_text_range();
        let around = marked.as_ref().unwrap_or(&selection.range);
        let Some(bounds) = self.surrounding_text_bounds(&selection.range, around, Some(around.end))
        else {
            return;
        };
        let head = self
            .surrounding_text_slice(around.start.saturating_sub(before)..around.start, &bounds)
            .unwrap_or_default();
        let tail = self
            .surrounding_text_slice(around.end..around.end.saturating_add(after), &bounds)
            .unwrap_or_default();
        let start = around
            .start
            .saturating_sub(utf16_units_within(head.chars().rev(), before))
            .max(bounds.start);
        let end = around
            .end
            .saturating_add(utf16_units_within(tail.chars(), after))
            .min(bounds.end);
        self.replace_text_in_range(Some(start..end), text);
    }

    /// Text around the selection without marked text, at most `limit` bytes,
    /// with the byte offsets of the caret and of the selection anchor.
    pub fn surrounding_text(&mut self, limit: usize) -> Option<(String, usize, usize)> {
        let selection = self.selected_text_range(true)?;
        let marked = self.marked_text_range();
        let around = marked.as_ref().unwrap_or(&selection.range);
        let bounds = self.surrounding_text_bounds(&selection.range, around, None)?;
        let selected = if marked.is_some() {
            String::new()
        } else {
            self.surrounding_text_slice(around.clone(), &bounds)?
        };
        let room = limit.checked_sub(selected.len())? / 2;
        let head =
            self.surrounding_text_slice(around.start.saturating_sub(room)..around.start, &bounds)?;
        let tail =
            self.surrounding_text_slice(around.end..around.end.saturating_add(room), &bounds)?;
        let mut skip = head.len().saturating_sub(room);
        while !head.is_char_boundary(skip) {
            skip += 1;
        }
        let mut keep = tail.len().min(room);
        while !tail.is_char_boundary(keep) {
            keep -= 1;
        }
        let head = &head[skip..];
        let (start, end) = (head.len(), head.len() + selected.len());
        // Input methods take a C string. A space keeps the byte offsets valid.
        let text = [head, &selected, &tail[..keep]].concat().replace('\0', " ");
        Some(if selection.reversed && marked.is_none() {
            (text, start, end)
        } else {
            (text, end, start)
        })
    }

    #[allow(unused)]
    pub fn character_index_for_point(&mut self, point: Point<Pixels>) -> Option<usize> {
        self.cx
            .update(|window, cx| {
                let point = point / window.content_scale();
                self.handler.character_index_for_point(point, window, cx)
            })
            .ok()
            .flatten()
    }

    /// See [`InputHandler::writing_direction_for_offset`].
    #[allow(unused)]
    pub fn writing_direction_for_offset(
        &mut self,
        offset_utf16: usize,
    ) -> Option<crate::WritingDirection> {
        self.cx
            .update(|window, cx| {
                self.handler
                    .writing_direction_for_offset(offset_utf16, window, cx)
            })
            .ok()
            .flatten()
    }

    /// See [`InputHandler::offset_for_visual_move`].
    #[allow(unused)]
    pub fn offset_for_visual_move(
        &mut self,
        offset_utf16: usize,
        direction: crate::VisualCaretDirection,
        count: usize,
    ) -> Option<usize> {
        self.cx
            .update(|window, cx| {
                self.handler
                    .offset_for_visual_move(offset_utf16, direction, count, window, cx)
            })
            .ok()
            .flatten()
    }

    /// See [`InputHandler::set_selected_text_range`].
    pub fn set_selected_text_range(&mut self, range_utf16: Range<usize>) {
        self.cx
            .update(|window, cx| {
                self.handler
                    .set_selected_text_range(range_utf16, window, cx)
            })
            .ok();
    }

    /// See [`InputHandler::element_bounds`].
    pub fn element_bounds(&mut self) -> Option<Bounds<Pixels>> {
        self.cx
            .update(|window, cx| {
                let bounds = self.handler.element_bounds(window, cx)?;
                Some(bounds.map(|value| value * window.content_scale()))
            })
            .ok()
            .flatten()
    }

    /// Whether a tap at `position` asks for the on-screen keyboard, because the focused element is
    /// there and takes text.
    pub fn accepts_text_at(&mut self, position: Point<Pixels>) -> bool {
        self.query_accepts_text_input()
            && self
                .element_bounds()
                .is_some_and(|bounds| bounds.contains(&position))
    }

    /// See [`InputHandler::text_length_utf16`].
    pub fn text_length_utf16(&mut self) -> Option<usize> {
        self.cx
            .update(|window, cx| self.handler.text_length_utf16(window, cx))
            .ok()
            .flatten()
    }

    #[allow(dead_code)]
    pub fn accepts_text_input(&mut self, window: &mut Window, cx: &mut App) -> bool {
        self.handler.accepts_text_input(window, cx)
    }

    /// Whether the input method gets the next key. It doesn't while a multi-key binding such as
    /// `ctrl-k m` waits, because it would compose the key that completes the binding.
    #[allow(dead_code)]
    pub fn query_accepts_text_input(&mut self) -> bool {
        self.cx
            .update(|window, cx| {
                !window.binding_waits_after_shortcut(cx)
                    && self.handler.accepts_text_input(window, cx)
            })
            .unwrap_or(true)
    }

    /// Queries the focused input field, whether it accepts text input, and whether it currently
    /// has marked (composing) text. Returns `None` if the app or window cannot be borrowed now
    /// (for example during a re-entrant platform paint callback).
    pub fn try_query_ime_state(&mut self) -> Option<(Option<crate::FocusId>, bool, bool)> {
        let focus_id = self.focus_id;
        self.cx
            .update(|window, cx| {
                let accepts = !window.binding_waits_after_shortcut(cx)
                    && self.handler.accepts_text_input(window, cx);
                let marked = self.handler.marked_text_range(window, cx).is_some();
                (focus_id, accepts, marked)
            })
            .ok()
    }

    /// Checks eligibility against the current focus, including before the next frame is drawn.
    ///
    /// Unlike the legacy acceptance query, this fails closed when the window cannot
    /// be updated and requires registration through `Window::handle_input`.
    pub fn query_accepts_focused_text_input(&mut self) -> bool {
        let focus_id = self.focus_id;
        self.cx
            .update(|window, cx| {
                focus_id.is_some_and(|id| id.is_focused(window))
                    && self.handler.accepts_text_input(window, cx)
            })
            .unwrap_or(false)
    }

    /// See [`InputHandler::prefers_ime_for_printable_keys`].
    ///
    /// This is not a pure delegation to the handler: while a multi-stroke binding is pending this
    /// returns `false` regardless of the handler's preference, because the next printable key may
    /// complete a binding whose prefix already bypassed the IME.
    pub fn query_prefers_ime_for_printable_keys(&mut self) -> bool {
        self.prefers_ime(None)
    }

    /// Like [`Self::query_prefers_ime_for_printable_keys`], but gives a complete
    /// binding priority over the IME. The platform decides which printable keys
    /// qualify as shortcut candidates outside composition.
    pub fn query_prefers_ime_for_keystroke(&mut self, keystroke: &Keystroke) -> bool {
        self.prefers_ime(Some(keystroke))
    }

    fn prefers_ime(&mut self, keystroke: Option<&Keystroke>) -> bool {
        self.cx
            .update(|window, cx| {
                if window.has_pending_keystrokes()
                    || !self.handler.prefers_ime_for_printable_keys(window, cx)
                {
                    return false;
                }
                let Some(key) = keystroke else {
                    return true;
                };
                // Focus may have moved before the next paint installed a new handler.
                // Let normal key dispatch refresh the window once this handler is back.
                if self.focus_id.is_some_and(|id| !id.is_focused(window)) {
                    return false;
                }
                let (bindings, _) = cx
                    .keymap
                    .borrow()
                    .bindings_for_input(&[key], &window.context_stack());
                bindings.is_empty()
            })
            .unwrap_or(false)
    }

    /// See [`InputHandler::text_input_configuration`].
    pub fn text_input_configuration(
        &mut self,
        window: &mut Window,
        cx: &mut App,
    ) -> TextInputConfiguration {
        self.handler.text_input_configuration(window, cx)
    }

    /// See [`InputHandler::text_input_editable_range`].
    pub fn text_input_editable_range(&mut self) -> Option<Range<usize>> {
        self.cx
            .update(|window, cx| self.handler.text_input_editable_range(window, cx))
            .ok()
            .flatten()
    }
}

fn utf16_units_within(chars: impl Iterator<Item = char>, bytes: usize) -> usize {
    let mut left = bytes;
    let mut units = 0;
    for c in chars {
        let Some(rest) = left.checked_sub(c.len_utf8()) else {
            break;
        };
        left = rest;
        units += c.len_utf16();
    }
    units
}

/// A struct representing a selection in a text buffer, in UTF16 characters.
/// This is different from a range because the head may be before the tail.
#[derive(Debug)]
pub struct UTF16Selection {
    /// The range of text in the document this selection corresponds to
    /// in UTF16 characters.
    pub range: Range<usize>,
    /// Whether the head of this selection is at the start (true), or end (false)
    /// of the range
    pub reversed: bool,
}

/// GPUI's interface for native text input, IME composition, and selection.
/// Platform backends translate their native text protocols into these operations.
///
/// Text offsets and ranges use UTF-16 code units unless stated otherwise.
pub trait InputHandler: 'static {
    /// Get the range of the user's currently selected text, if any
    /// Corresponds to [selectedRange()](https://developer.apple.com/documentation/appkit/nstextinputclient/1438242-selectedrange)
    ///
    /// Return value is in terms of UTF-16 characters, from 0 to the length of the document
    fn selected_text_range(
        &mut self,
        ignore_disabled_input: bool,
        window: &mut Window,
        cx: &mut App,
    ) -> Option<UTF16Selection>;

    /// Get the range of the currently marked text, if any
    /// Corresponds to [markedRange()](https://developer.apple.com/documentation/appkit/nstextinputclient/1438250-markedrange)
    ///
    /// Return value is in terms of UTF-16 characters, from 0 to the length of the document
    fn marked_text_range(&mut self, window: &mut Window, cx: &mut App) -> Option<Range<usize>>;

    /// Get the text for the given document range in UTF-16 characters
    /// Corresponds to [attributedSubstring(forProposedRange: actualRange:)](https://developer.apple.com/documentation/appkit/nstextinputclient/1438238-attributedsubstring)
    ///
    /// range_utf16 is in terms of UTF-16 characters
    fn text_for_range(
        &mut self,
        range_utf16: Range<usize>,
        adjusted_range: &mut Option<Range<usize>>,
        window: &mut Window,
        cx: &mut App,
    ) -> Option<String>;

    /// Replace the text in the given document range with the given text
    /// Corresponds to [insertText(_:replacementRange:)](https://developer.apple.com/documentation/appkit/nstextinputclient/1438258-inserttext)
    ///
    /// replacement_range is in terms of UTF-16 characters
    fn replace_text_in_range(
        &mut self,
        replacement_range: Option<Range<usize>>,
        text: &str,
        window: &mut Window,
        cx: &mut App,
    );

    /// Replace the text in the given document range with the given text,
    /// and mark the given text as part of an IME 'composing' state
    /// Corresponds to [setMarkedText(_:selectedRange:replacementRange:)](https://developer.apple.com/documentation/appkit/nstextinputclient/1438246-setmarkedtext)
    ///
    /// range_utf16 is in terms of UTF-16 characters
    /// new_selected_range is in terms of UTF-16 characters
    fn replace_and_mark_text_in_range(
        &mut self,
        range_utf16: Option<Range<usize>>,
        new_text: &str,
        new_selected_range: Option<Range<usize>>,
        window: &mut Window,
        cx: &mut App,
    );

    /// Remove the IME 'composing' state from the document
    /// Corresponds to [unmarkText()](https://developer.apple.com/documentation/appkit/nstextinputclient/1438239-unmarktext)
    fn unmark_text(&mut self, window: &mut Window, cx: &mut App);

    /// Insert a platform-initiated paste at the current selection.
    ///
    /// Platforms that deliver paste as an input event rather than through an
    /// application-defined action (e.g. the DOM `paste` event on web) call
    /// this with the full clipboard contents. The default implementation
    /// inserts only the plain-text portion of the item.
    fn paste(&mut self, item: ClipboardItem, window: &mut Window, cx: &mut App) {
        if let Some(text) = item.text() {
            self.replace_text_in_range(None, &text, window, cx);
        }
    }

    /// Get the bounds of the given document range in window coordinates.
    /// Corresponds to [firstRect(forCharacterRange:actualRange:)](https://developer.apple.com/documentation/appkit/nstextinputclient/1438240-firstrect)
    ///
    /// This is used for positioning the IME candidate window
    fn bounds_for_range(
        &mut self,
        range_utf16: Range<usize>,
        window: &mut Window,
        cx: &mut App,
    ) -> Option<Bounds<Pixels>>;

    /// Returns selection rectangles in document order, in window coordinates.
    ///
    /// Return line or shaped-run fragments, not one rectangle per character. The
    /// first and last rectangles contain the range's start and end respectively.
    /// Empty means native selection geometry is unavailable; caret/IME geometry can
    /// still be supplied by `bounds_for_range`.
    fn selection_bounds_for_range(
        &mut self,
        _range_utf16: Range<usize>,
        _window: &mut Window,
        _cx: &mut App,
    ) -> Vec<Bounds<Pixels>> {
        Vec::new()
    }

    /// Get the character offset for the given point in terms of UTF16 characters
    ///
    /// Corresponds to [characterIndexForPoint:](https://developer.apple.com/documentation/appkit/nstextinputclient/characterindex(for:))
    fn character_index_for_point(
        &mut self,
        point: Point<Pixels>,
        window: &mut Window,
        cx: &mut App,
    ) -> Option<usize>;

    /// Writing direction of the shaped run at `offset_utf16`.
    ///
    /// Offsets are UTF-16 code units. Return `None` when the handler cannot
    /// derive a direction from its current shaped layout. Platforms that need
    /// a run direction should query this instead of inferring direction from
    /// the source string.
    fn writing_direction_for_offset(
        &mut self,
        _offset_utf16: usize,
        _window: &mut Window,
        _cx: &mut App,
    ) -> Option<crate::WritingDirection> {
        None
    }

    /// Move a caret visually from `offset_utf16` by `count` cluster steps.
    ///
    /// The result is a UTF-16 document offset. Return `None` when the handler
    /// cannot derive visual movement from its current shaped layout, or when
    /// the caret would leave the document.
    fn offset_for_visual_move(
        &mut self,
        _offset_utf16: usize,
        _direction: crate::VisualCaretDirection,
        _count: usize,
        _window: &mut Window,
        _cx: &mut App,
    ) -> Option<usize> {
        None
    }

    /// Set the range of the user's currently selected text.
    ///
    /// This is the reverse data-flow direction from [`Self::selected_text_range`]:
    /// platforms call it when the system text machinery moves the selection on the
    /// application's behalf — e.g. the user drags a system selection handle or
    /// invokes Select All from system UI (iOS `UITextInput setSelectedTextRange:`,
    /// Android `InputConnection.setSelection`).
    ///
    /// range_utf16 is in terms of UTF-16 characters, from 0 to the length of the document
    fn set_selected_text_range(
        &mut self,
        _range_utf16: Range<usize>,
        _window: &mut Window,
        _cx: &mut App,
    ) {
    }

    /// Get the bounds of the focused text element in window coordinates, if known.
    ///
    /// This is the pull counterpart to the [`PlatformWindow::update_ime_position`]
    /// push: mobile platforms ask for the focused element's geometry when they
    /// need it (e.g. to frame system text-interaction UI overlaid on the focused
    /// element).
    fn element_bounds(&mut self, _window: &mut Window, _cx: &mut App) -> Option<Bounds<Pixels>> {
        None
    }

    /// Get the length of the document in UTF-16 characters, if known.
    fn text_length_utf16(&mut self, _window: &mut Window, _cx: &mut App) -> Option<usize> {
        None
    }

    /// Allows a given input context to opt into getting raw key repeats instead of
    /// sending these to the platform.
    /// TODO: Ideally we should be able to set ApplePressAndHoldEnabled in NSUserDefaults
    /// (which is how iTerm does it) but it doesn't seem to work for me.
    #[allow(dead_code)]
    fn apple_press_and_hold_enabled(&mut self) -> bool {
        true
    }

    /// Returns whether this handler is accepting text input to be inserted.
    fn accepts_text_input(&mut self, _window: &mut Window, _cx: &mut App) -> bool {
        true
    }

    /// The contiguous range of text, in UTF-16 code units, that platform text
    /// input may read and edit around the current selection.
    ///
    /// Platforms that mirror document text into an IME-editable buffer clamp
    /// the mirrored window to this range, so multi-step IME edit gestures
    /// (word deletion, autocorrect rewrites, suggestion picks) cannot reach
    /// content outside it. The range should contain the current selection;
    /// when it cannot (a selection spanning a region boundary), platforms
    /// degrade the mirrored IME context rather than widening the range.
    /// `None` places no bound.
    fn text_input_editable_range(
        &mut self,
        _window: &mut Window,
        _cx: &mut App,
    ) -> Option<Range<usize>> {
        None
    }

    /// Returns whether printable keys should be routed to the IME before keybinding
    /// matching when a non-ASCII input source (e.g. Japanese, Korean, Chinese IME)
    /// is active. This prevents multi-stroke keybindings like `jj` from intercepting
    /// keys that the IME should compose.
    ///
    /// Defaults to `false`. The editor overrides this based on whether it expects
    /// character input (e.g. Vim insert mode returns `true`, normal mode returns `false`).
    /// The terminal keeps the default `false` so that raw keys reach the terminal process.
    fn prefers_ime_for_printable_keys(&mut self, _window: &mut Window, _cx: &mut App) -> bool {
        false
    }

    /// Get this handler's preferences for platform text assistance.
    ///
    /// GPUI re-queries this every frame and forwards it to the platform window
    /// only when it changes, so implementations must be cheap and may vary the
    /// result with application state (e.g. with the cursor's position).
    fn text_input_configuration(
        &mut self,
        _window: &mut Window,
        _cx: &mut App,
    ) -> TextInputConfiguration {
        TextInputConfiguration::default()
    }
}

/// Platform text-assistance preferences for the focused text region.
///
/// Returned by [`InputHandler::text_input_configuration`] and forwarded to the
/// platform whenever it changes; the platform maps the fields onto its native
/// input-session attributes (on web, DOM attributes of the hidden editable
/// element such as `autocorrect` and `enterkeyhint`).
///
/// The default disables all text assistance and requests no particular action
/// key presentation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TextInputConfiguration {
    /// Whether the platform may automatically correct entered text.
    pub autocorrect: bool,
    /// How software keyboards automatically capitalize entered text.
    pub autocapitalize: Autocapitalize,
    /// Whether software keyboards may offer word suggestions and spellcheck.
    pub suggestions: bool,
    /// The action advertised on a software keyboard's confirm ("enter") key.
    pub input_action: TextInputAction,
}

/// Automatic capitalization applied by software keyboards.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Autocapitalize {
    /// No automatic capitalization.
    #[default]
    None,
    /// Capitalize the first letter of each word.
    Words,
    /// Capitalize the first letter of each sentence.
    Sentences,
    /// Capitalize every letter.
    Characters,
}

/// The action a software keyboard advertises on its confirm ("enter") key.
///
/// This affects only how the key is presented (icon or label); pressing it is
/// still delivered as ordinary input.
///
/// The variants are the HTML `enterkeyhint` attribute's value set
/// (<https://html.spec.whatwg.org/multipage/interaction.html#input-modalities:-the-enterkeyhint-attribute>),
/// which also maps onto Android's `IME_ACTION_*` constants and iOS's
/// `UIReturnKeyType`; [`TextInputAction::Unspecified`] means "emit no hint".
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TextInputAction {
    /// Let the platform choose its default presentation.
    #[default]
    Unspecified,
    /// Inserting a line break.
    Enter,
    /// Committing the field's value.
    Done,
    /// Navigating to the typed target.
    Go,
    /// Moving to the next field.
    Next,
    /// Moving to the previous field.
    Previous,
    /// Executing a search.
    Search,
    /// Sending a message.
    Send,
}

/// The variables that can be configured when creating a new window
#[derive(Debug)]
pub struct WindowOptions {
    /// Specifies the state and bounds of the window in screen coordinates.
    /// - `None`: Inherit the bounds.
    /// - `Some(WindowBounds)`: Open a window with corresponding state and its restore position and size.
    pub window_bounds: Option<WindowBounds>,

    /// The titlebar configuration of the window
    pub titlebar: Option<TitlebarOptions>,

    /// Whether the window should be focused when created
    pub focus: bool,

    /// Whether the window should be shown when created
    pub show: bool,

    /// The kind of window to create
    pub kind: WindowKind,

    /// Whether the window can be moved by the user. When `false`, the user cannot drag
    /// the window (on macOS this sets `NSWindow.isMovable`, which also disables the
    /// Window-menu tiling items); programmatic moves are still allowed.
    pub is_movable: bool,

    /// Whether the application owns dragging of the (custom) titlebar, rather than
    /// AppKit. Only has an effect on macOS.
    ///
    /// Set this to `true` for windows that draw their own titlebar and move the window
    /// themselves via [`Window::start_window_move`]. It marks the whole content view as
    /// app-owned titlebar content, so AppKit neither drags the window from the titlebar
    /// nor delays titlebar clicks while disambiguating double-clicks (a delay first
    /// observed on macOS 27). It is independent of `is_movable`, so such windows stay
    /// user-movable (via their own drag) and keep the Window-menu tiling items enabled.
    ///
    /// Leave this `false` for windows that rely on AppKit's native titlebar dragging.
    pub app_owns_titlebar_drag: bool,

    /// The minimum frame interval while inactive without sustained high-rate input.
    ///
    /// Defaults to approximately 30 fps. Set to `None` to disable this limit.
    /// The longest applicable interval wins; mandatory platform presentations bypass all limits.
    pub inactive_frame_interval: Option<Duration>,

    /// The minimum frame interval while the platform reports Low Power Mode.
    ///
    /// Defaults to approximately 30 fps. Set to `None` to disable this limit.
    /// The longest applicable interval wins; mandatory platform presentations bypass all limits.
    pub low_power_frame_interval: Option<Duration>,

    /// The minimum frame interval under serious or critical thermal pressure.
    ///
    /// Defaults to approximately 60 fps. Set to `None` to disable this limit.
    /// The longest applicable interval wins; mandatory platform presentations bypass all limits.
    pub thermal_frame_interval: Option<Duration>,

    /// Whether the window should be resizable by the user
    pub is_resizable: bool,

    /// Whether the window should be minimized by the user
    pub is_minimizable: bool,

    /// The display to create the window on. If neither this nor `window_bounds` is set, the window
    /// is created on the active window's display. Otherwise, it falls back to the primary display,
    /// or on Windows and X11 to the display that `window_bounds` are on. Set it if you can: on
    /// Windows, displays with different scales can share coordinates, and then the primary display
    /// is preferred.
    pub display_id: Option<DisplayId>,

    /// The appearance of the window background.
    pub window_background: WindowBackgroundAppearance,

    /// Application identifier of the window. Can by used by desktop environments to group applications together.
    pub app_id: Option<String>,

    /// Window minimum size
    pub window_min_size: Option<Size<Pixels>>,

    /// Whether to use client or server-side decorations on X11 and Wayland.
    /// The platform may ignore requests it cannot satisfy.
    pub window_decorations: Option<WindowDecorations>,

    /// Window icon in BGRA order (X11 only).
    pub icon: Option<Arc<crate::BgraImage>>,

    /// Tab group name, allows opening the window as a native tab on macOS 10.12+. Windows with the same tabbing identifier will be grouped together.
    pub tabbing_identifier: Option<String>,

    /// Whether to render the window using the Display P3 color space on macOS.
    pub use_display_p3: bool,
}

/// The variables that can be configured when creating a new window
#[derive(Debug)]
#[cfg_attr(
    all(
        any(target_os = "linux", target_os = "freebsd"),
        not(any(feature = "x11", feature = "wayland"))
    ),
    allow(dead_code)
)]
#[allow(missing_docs)]
pub struct WindowParams {
    /// Whether the window opens windowed, maximized or fullscreen, and its
    /// bounds when windowed or restored.
    pub window_bounds: WindowBounds,

    /// The titlebar configuration of the window
    #[cfg_attr(feature = "wayland", allow(dead_code))]
    pub titlebar: Option<TitlebarOptions>,

    /// The kind of window to create
    #[cfg_attr(any(target_os = "linux", target_os = "freebsd"), allow(dead_code))]
    pub kind: WindowKind,

    /// Whether the window should be movable by the user
    #[cfg_attr(any(target_os = "linux", target_os = "freebsd"), allow(dead_code))]
    pub is_movable: bool,

    /// Whether the application owns dragging of the (custom) titlebar (macOS only)
    #[cfg_attr(
        any(target_os = "linux", target_os = "freebsd", target_os = "windows"),
        allow(dead_code)
    )]
    pub app_owns_titlebar_drag: bool,

    /// Whether the window should be resizable by the user
    #[cfg_attr(any(target_os = "linux", target_os = "freebsd"), allow(dead_code))]
    pub is_resizable: bool,

    /// Whether the window should be minimized by the user
    #[cfg_attr(any(target_os = "linux", target_os = "freebsd"), allow(dead_code))]
    pub is_minimizable: bool,

    #[cfg_attr(
        any(target_os = "linux", target_os = "freebsd", target_os = "windows"),
        allow(dead_code)
    )]
    pub focus: bool,

    #[cfg_attr(any(target_os = "linux", target_os = "freebsd"), allow(dead_code))]
    pub show: bool,

    /// An image to set as the window icon (x11 only)
    #[cfg_attr(feature = "wayland", allow(dead_code))]
    pub icon: Option<Arc<crate::BgraImage>>,

    #[cfg_attr(feature = "wayland", allow(dead_code))]
    pub display_id: Option<DisplayId>,

    #[cfg_attr(feature = "wayland", allow(dead_code))]
    pub app_id: Option<String>,

    pub window_min_size: Option<Size<Pixels>>,

    #[cfg(target_os = "macos")]
    pub tabbing_identifier: Option<String>,

    #[cfg(target_os = "macos")]
    pub use_display_p3: bool,
}

/// Represents the status of how a window should be opened.
///
/// The bounds use the same terms as [`crate::Window::bounds`], so bounds saved
/// from [`crate::Window::window_bounds`] reopen the window where it was.
#[derive(Debug, Copy, Clone, PartialEq)]
pub enum WindowBounds {
    /// Indicates that the window should open in a windowed state with the given bounds.
    Windowed(Bounds<Pixels>),
    /// Indicates that the window should open in a maximized state.
    /// The bounds provided here represent the restore position and size of the window.
    Maximized(Bounds<Pixels>),
    /// Indicates that the window should open in fullscreen mode.
    /// The bounds provided here represent the restore position and size of the window.
    Fullscreen(Bounds<Pixels>),
}

impl Default for WindowBounds {
    fn default() -> Self {
        WindowBounds::Windowed(Bounds::default())
    }
}

impl WindowBounds {
    /// Retrieve the inner bounds
    pub fn get_bounds(&self) -> Bounds<Pixels> {
        match self {
            WindowBounds::Windowed(bounds) => *bounds,
            WindowBounds::Maximized(bounds) => *bounds,
            WindowBounds::Fullscreen(bounds) => *bounds,
        }
    }

    /// Creates window bounds centered on the given display, or the primary display if none is
    /// provided.
    pub fn centered(display_id: Option<DisplayId>, size: Size<Pixels>, cx: &App) -> Self {
        WindowBounds::Windowed(Bounds::centered(display_id, size, cx))
    }
}

impl Default for WindowOptions {
    fn default() -> Self {
        Self {
            window_bounds: None,
            titlebar: Some(TitlebarOptions {
                title: Default::default(),
                appears_transparent: Default::default(),
                traffic_light_position: Default::default(),
            }),
            focus: true,
            show: true,
            kind: WindowKind::Normal,
            is_movable: true,
            app_owns_titlebar_drag: false,
            inactive_frame_interval: Some(Duration::from_micros(33_333)),
            low_power_frame_interval: Some(Duration::from_micros(33_333)),
            thermal_frame_interval: Some(Duration::from_micros(16_667)),
            is_resizable: true,
            is_minimizable: true,
            display_id: None,
            window_background: WindowBackgroundAppearance::default(),
            icon: None,
            app_id: None,
            window_min_size: None,
            window_decorations: None,
            tabbing_identifier: None,
            use_display_p3: false,
        }
    }
}

/// The options that can be configured for a window's titlebar
#[derive(Debug, Default)]
pub struct TitlebarOptions {
    /// The initial title of the window
    pub title: Option<SharedString>,

    /// Should the default system titlebar be hidden to allow for a custom-drawn titlebar? (macOS and Windows only)
    /// Refer to [`WindowOptions::window_decorations`] on Linux
    pub appears_transparent: bool,

    /// The position of the macOS traffic light buttons
    pub traffic_light_position: Option<Point<Pixels>>,
}

/// The kind of window to create
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WindowKind {
    /// A normal application window
    Normal,

    /// A window that appears above all other windows, usually used for alerts or popups
    /// use sparingly!
    PopUp,

    /// A parent-anchored, platform-native popup window for menus, comboboxes, context menus and
    /// tooltips. Unlike [`WindowKind::PopUp`], it is positioned relative to a parent window.
    ///
    /// The popup's size comes from [`WindowOptions::window_bounds`], whose origin is ignored.
    /// See [`popup::PopupOptions`] for the placement options. Platforms without a native
    /// implementation reject it with [`popup::PopupNotSupportedError`].
    AnchoredPopup(popup::PopupOptions),

    /// A floating window that appears on top of its parent window
    Floating,

    /// A Wayland LayerShell window, used to draw overlays or backgrounds for applications such as
    /// docks, notifications or wallpapers.
    #[cfg(all(any(target_os = "linux", target_os = "freebsd"), feature = "wayland"))]
    LayerShell(layer_shell::LayerShellOptions),

    /// A window that appears on top of its parent window and blocks interaction with it
    /// until the modal window is closed
    Dialog,
}

/// The appearance of the window, as defined by the operating system.
///
/// On macOS, this corresponds to named [`NSAppearance`](https://developer.apple.com/documentation/appkit/nsappearance)
/// values.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum WindowAppearance {
    /// A light appearance.
    ///
    /// On macOS, this corresponds to the `aqua` appearance.
    #[default]
    Light,

    /// A light appearance with vibrant colors.
    ///
    /// On macOS, this corresponds to the `NSAppearanceNameVibrantLight` appearance.
    VibrantLight,

    /// A dark appearance.
    ///
    /// On macOS, this corresponds to the `darkAqua` appearance.
    Dark,

    /// A dark appearance with vibrant colors.
    ///
    /// On macOS, this corresponds to the `NSAppearanceNameVibrantDark` appearance.
    VibrantDark,
}

/// The appearance of the background of the window itself, when there is
/// no content or the content is transparent.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub enum WindowBackgroundAppearance {
    /// Opaque.
    ///
    /// This lets the window manager know that content behind this
    /// window does not need to be drawn.
    ///
    /// Actual color depends on the system and themes should define a fully
    /// opaque background color instead.
    #[default]
    Opaque,
    /// Plain alpha transparency.
    Transparent,
    /// Transparency, but the contents behind the window are blurred.
    ///
    /// Not always supported.
    Blurred,
    /// The Mica backdrop material, supported on Windows 11.
    MicaBackdrop,
    /// The Mica Alt backdrop material, supported on Windows 11.
    MicaAltBackdrop,
}

/// The text rendering mode to use for drawing glyphs.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum TextRenderingMode {
    /// Use the platform's default text rendering mode.
    #[default]
    PlatformDefault,
    /// Use subpixel (ClearType-style) text rendering.
    Subpixel,
    /// Use grayscale text rendering.
    Grayscale,
}

/// The options that can be configured for a file dialog prompt
#[derive(Clone, Debug)]
pub struct PathPromptOptions {
    /// Should the prompt allow files to be selected?
    pub files: bool,
    /// Should the prompt allow directories to be selected?
    pub directories: bool,
    /// Should the prompt allow multiple files to be selected?
    pub multiple: bool,
    /// The prompt to show to a user when selecting a path
    pub prompt: Option<SharedString>,
}

/// What kind of prompt styling to show
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum PromptLevel {
    /// A prompt that is shown when the user should be notified of something
    Info,

    /// A prompt that is shown when the user needs to be warned of a potential problem
    Warning,

    /// A prompt that is shown when a critical problem has occurred
    Critical,
}

/// Prompt Button
#[derive(Clone, Debug, PartialEq)]
pub enum PromptButton {
    /// Ok button
    Ok(SharedString),
    /// Cancel button
    Cancel(SharedString),
    /// Other button
    Other(SharedString),
}

impl PromptButton {
    /// Create a button with label
    pub fn new(label: impl Into<SharedString>) -> Self {
        PromptButton::Other(label.into())
    }

    /// Create an Ok button
    pub fn ok(label: impl Into<SharedString>) -> Self {
        PromptButton::Ok(label.into())
    }

    /// Create a Cancel button
    pub fn cancel(label: impl Into<SharedString>) -> Self {
        PromptButton::Cancel(label.into())
    }

    /// Returns true if this button is a cancel button.
    #[allow(dead_code)]
    pub fn is_cancel(&self) -> bool {
        matches!(self, PromptButton::Cancel(_))
    }

    /// Returns the label of the button
    pub fn label(&self) -> &SharedString {
        match self {
            PromptButton::Ok(label) => label,
            PromptButton::Cancel(label) => label,
            PromptButton::Other(label) => label,
        }
    }
}

impl From<&str> for PromptButton {
    fn from(value: &str) -> Self {
        match value.to_lowercase().as_str() {
            "ok" => PromptButton::Ok("OK".into()),
            "cancel" => PromptButton::Cancel("Cancel".into()),
            _ => PromptButton::Other(SharedString::from(value.to_owned())),
        }
    }
}

/// The style of the cursor (pointer)
#[derive(
    Copy, Clone, Default, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema, EnumIter,
)]
pub enum CursorStyle {
    /// The default cursor
    #[default]
    Arrow,

    /// A text input cursor
    /// corresponds to the CSS cursor value `text`
    IBeam,

    /// A crosshair cursor
    /// corresponds to the CSS cursor value `crosshair`
    Crosshair,

    /// A closed hand cursor
    /// corresponds to the CSS cursor value `grabbing`
    ClosedHand,

    /// An open hand cursor
    /// corresponds to the CSS cursor value `grab`
    OpenHand,

    /// A pointing hand cursor
    /// corresponds to the CSS cursor value `pointer`
    PointingHand,

    /// A resize left cursor
    /// corresponds to the CSS cursor value `w-resize`
    ResizeLeft,

    /// A resize right cursor
    /// corresponds to the CSS cursor value `e-resize`
    ResizeRight,

    /// A resize cursor to the left and right
    /// corresponds to the CSS cursor value `ew-resize`
    ResizeLeftRight,

    /// A resize up cursor
    /// corresponds to the CSS cursor value `n-resize`
    ResizeUp,

    /// A resize down cursor
    /// corresponds to the CSS cursor value `s-resize`
    ResizeDown,

    /// A resize cursor directing up and down
    /// corresponds to the CSS cursor value `ns-resize`
    ResizeUpDown,

    /// A resize cursor directing up-left and down-right
    /// corresponds to the CSS cursor value `nwse-resize`
    ResizeUpLeftDownRight,

    /// A resize cursor directing up-right and down-left
    /// corresponds to the CSS cursor value `nesw-resize`
    ResizeUpRightDownLeft,

    /// A cursor indicating that the item/column can be resized horizontally.
    /// corresponds to the CSS cursor value `col-resize`
    ResizeColumn,

    /// A cursor indicating that the item/row can be resized vertically.
    /// corresponds to the CSS cursor value `row-resize`
    ResizeRow,

    /// A text input cursor for vertical layout
    /// corresponds to the CSS cursor value `vertical-text`
    IBeamCursorForVerticalLayout,

    /// A cursor indicating that the operation is not allowed
    /// corresponds to the CSS cursor value `not-allowed`
    OperationNotAllowed,

    /// A cursor indicating that the operation will result in a link
    /// corresponds to the CSS cursor value `alias`
    DragLink,

    /// A cursor indicating that the operation will result in a copy
    /// corresponds to the CSS cursor value `copy`
    DragCopy,

    /// A cursor indicating that the operation will result in a context menu
    /// corresponds to the CSS cursor value `context-menu`
    ContextualMenu,
}

/// A clipboard provided by the operating system.
///
/// Variants exist only on the targets that provide them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ClipboardKind {
    /// The clipboard used by explicit cut, copy and paste commands.
    Standard,
    /// The primary selection, which holds the most recently selected text and is
    /// usually pasted with a middle click.
    #[cfg(any(target_os = "linux", target_os = "freebsd", target_os = "illumos"))]
    Primary,
    /// The [find pasteboard], which shares the current search string between apps.
    ///
    /// [find pasteboard]: https://developer.apple.com/documentation/appkit/nspasteboard/name-swift.struct/find
    #[cfg(target_os = "macos")]
    Find,
}

/// A clipboard item that should be copied to the clipboard
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ClipboardItem {
    /// The entries in this clipboard item.
    pub entries: Vec<ClipboardEntry>,
}

/// An error produced by [`Platform::read_clipboard_async`].
///
/// Callers surface these failures to users, so the variants distinguish
/// conditions that call for different user-facing guidance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ClipboardReadError {
    /// The platform clipboard is not available in this context, e.g. the
    /// browser does not expose the async clipboard API or the page is not a
    /// secure context.
    Unavailable,
    /// The platform refused access, e.g. the user declined the browser's
    /// clipboard permission prompt or paste confirmation.
    Denied(String),
    /// The clipboard contents could not be converted into a
    /// [`ClipboardItem`].
    UnsupportedContent,
}

impl std::fmt::Display for ClipboardReadError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unavailable => formatter.write_str("the clipboard is unavailable"),
            Self::Denied(message) => {
                write!(formatter, "clipboard access was denied: {message}")
            }
            Self::UnsupportedContent => {
                formatter.write_str("the clipboard contents are unsupported")
            }
        }
    }
}

impl std::error::Error for ClipboardReadError {}

/// Either a ClipboardString or a ClipboardImage
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ClipboardEntry {
    /// A string entry
    String(ClipboardString),
    /// An image entry
    Image(Image),
    /// A file entry
    ExternalPaths(crate::ExternalPaths),
}

impl ClipboardItem {
    /// Create a new ClipboardItem::String with no associated metadata
    pub fn new_string(text: String) -> Self {
        Self {
            entries: vec![ClipboardEntry::String(ClipboardString::new(text))],
        }
    }

    /// Create a new ClipboardItem::String with the given text and associated metadata
    pub fn new_string_with_metadata(text: String, metadata: String) -> Self {
        Self {
            entries: vec![ClipboardEntry::String(ClipboardString {
                text,
                metadata: Some(metadata),
            })],
        }
    }

    /// Create a new ClipboardItem::String with the given text and associated metadata
    pub fn new_string_with_json_metadata<T: Serialize>(text: String, metadata: T) -> Self {
        Self {
            entries: vec![ClipboardEntry::String(
                ClipboardString::new(text).with_json_metadata(metadata),
            )],
        }
    }

    /// Create a new ClipboardItem::Image with the given image with no associated metadata
    pub fn new_image(image: &Image) -> Self {
        Self {
            entries: vec![ClipboardEntry::Image(image.clone())],
        }
    }

    /// Concatenates the item's string entries. If the result is empty, returns
    /// the file paths separated by newlines, or `None` if there are no paths.
    pub fn text(&self) -> Option<String> {
        if let [ClipboardEntry::ExternalPaths(paths)] = self.entries.as_slice()
            && let [path] = paths.paths()
        {
            return (!path.as_os_str().is_empty()).then(|| path.display().to_string());
        }

        let mut answer = String::new();

        for entry in self.entries.iter() {
            if let ClipboardEntry::String(ClipboardString { text, metadata: _ }) = entry {
                answer.push_str(text);
            }
        }

        if answer.is_empty() {
            let paths = self.entries.iter().flat_map(|entry| match entry {
                ClipboardEntry::ExternalPaths(paths) => paths.paths(),
                _ => &[],
            });
            let bytes = paths.clone().fold(0, |bytes, path| {
                bytes + usize::from(bytes != 0) + path.as_os_str().len()
            });
            answer.reserve(bytes);
            for path in paths {
                if !answer.is_empty() {
                    answer.push('\n');
                }
                let bytes = path.as_os_str().as_encoded_bytes();
                if bytes.is_ascii() {
                    answer.push_str(path.to_str().unwrap());
                    continue;
                }
                #[cfg(unix)]
                for chunk in bytes.utf8_chunks() {
                    answer.push_str(chunk.valid());
                    if !chunk.invalid().is_empty() {
                        answer.push(char::REPLACEMENT_CHARACTER);
                    }
                }
                #[cfg(not(unix))]
                {
                    use std::fmt::Write as _;
                    _ = write!(answer, "{}", path.display());
                }
            }
        }

        if !answer.is_empty() {
            Some(answer)
        } else {
            None
        }
    }

    /// If this item is one ClipboardEntry::String, returns its metadata.
    #[cfg_attr(not(target_os = "windows"), allow(dead_code))]
    pub fn metadata(&self) -> Option<&String> {
        match self.entries().first() {
            Some(ClipboardEntry::String(clipboard_string)) if self.entries.len() == 1 => {
                clipboard_string.metadata.as_ref()
            }
            _ => None,
        }
    }

    /// Get the item's entries
    pub fn entries(&self) -> &[ClipboardEntry] {
        &self.entries
    }

    /// Get owned versions of the item's entries
    pub fn into_entries(self) -> impl Iterator<Item = ClipboardEntry> {
        self.entries.into_iter()
    }
}

impl From<ClipboardString> for ClipboardEntry {
    fn from(value: ClipboardString) -> Self {
        Self::String(value)
    }
}

impl From<String> for ClipboardEntry {
    fn from(value: String) -> Self {
        Self::from(ClipboardString::from(value))
    }
}

impl From<Image> for ClipboardEntry {
    fn from(value: Image) -> Self {
        Self::Image(value)
    }
}

impl From<ClipboardEntry> for ClipboardItem {
    fn from(value: ClipboardEntry) -> Self {
        Self {
            entries: vec![value],
        }
    }
}

impl From<String> for ClipboardItem {
    fn from(value: String) -> Self {
        Self::from(ClipboardEntry::from(value))
    }
}

impl From<Image> for ClipboardItem {
    fn from(value: Image) -> Self {
        Self::from(ClipboardEntry::from(value))
    }
}

/// A clipboard item that should be copied to the clipboard
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ClipboardString {
    /// The text content.
    pub text: String,
    /// Optional metadata associated with this clipboard string.
    pub metadata: Option<String>,
}

impl ClipboardString {
    /// Create a new clipboard string with the given text
    pub fn new(text: String) -> Self {
        Self {
            text,
            metadata: None,
        }
    }

    /// Return a new clipboard item with the metadata replaced by the given metadata,
    /// after serializing it as JSON.
    pub fn with_json_metadata<T: Serialize>(mut self, metadata: T) -> Self {
        self.metadata = Some(serde_json::to_string(&metadata).unwrap());
        self
    }

    /// Get the text of the clipboard string
    pub fn text(&self) -> &String {
        &self.text
    }

    /// Get the owned text of the clipboard string
    pub fn into_text(self) -> String {
        self.text
    }

    /// Get the metadata of the clipboard string, formatted as JSON
    pub fn metadata_json<T>(&self) -> Option<T>
    where
        T: for<'a> Deserialize<'a>,
    {
        self.metadata
            .as_ref()
            .and_then(|m| serde_json::from_str(m).ok())
    }

    #[cfg_attr(any(target_os = "linux", target_os = "freebsd"), allow(dead_code))]
    /// Compute a hash of the given text for clipboard change detection.
    pub fn text_hash(text: &str) -> u64 {
        let mut hasher = SeaHasher::new();
        text.hash(&mut hasher);
        hasher.finish()
    }
}

impl From<String> for ClipboardString {
    fn from(value: String) -> Self {
        Self {
            text: value,
            metadata: None,
        }
    }
}

#[cfg(test)]
mod clipboard_tests {
    use crate::{App, ClipboardEntry, ClipboardItem, ClipboardKind, ExternalPaths};

    #[cfg(unix)]
    #[test]
    fn clipboard_paths_keep_display_order_and_yield_to_text() {
        use std::os::unix::ffi::OsStrExt;

        let paths = ExternalPaths(smallvec::smallvec![
            "".into(),
            "/café".into(),
            std::ffi::OsStr::from_bytes(b"/bad\xff").into(),
        ]);
        let mut item = ClipboardItem::from(ClipboardEntry::ExternalPaths(paths));
        let more = ExternalPaths(smallvec::smallvec!["".into(), "/last".into()]);
        item.entries.push(ClipboardEntry::ExternalPaths(more));
        assert_eq!(item.text().as_deref(), Some("/café\n/bad�\n\n/last"));
        item.entries.push(String::from("label").into());
        assert_eq!(item.text().as_deref(), Some("label"));
    }

    #[gpui::test]
    fn pasting_files_as_text_separates_paths(cx: &App) {
        let files = |paths: &[&str]| {
            ClipboardEntry::ExternalPaths(ExternalPaths(
                paths.iter().copied().map(Into::into).collect(),
            ))
        };
        let paste = |entries| {
            cx.write_clipboard(ClipboardKind::Standard, ClipboardItem { entries });
            cx.read_clipboard(ClipboardKind::Standard)
                .and_then(|item| item.text())
        };

        assert_eq!(
            paste(vec![files(&["/one file"])]).as_deref(),
            Some("/one file")
        );
        assert_eq!(
            paste(vec![files(&["/one file", "/資料/two"]), files(&["/three"])]).as_deref(),
            Some("/one file\n/資料/two\n/three")
        );
        assert_eq!(
            paste(vec![
                files(&["/one", "/two"]),
                "custom text".to_owned().into()
            ])
            .as_deref(),
            Some("custom text")
        );
    }
}

#[cfg(test)]
mod atlas_tests {
    use super::*;

    const TILE_SIZE: Size<DevicePixels> = Size {
        width: DevicePixels(1),
        height: DevicePixels(1),
    };

    #[derive(Default)]
    struct RecordingAtlasBackend {
        insert_calls: u32,
        fail_next_insert: bool,
        removed_tiles: Vec<AtlasTile>,
    }

    impl AtlasBackend for RecordingAtlasBackend {
        fn insert(
            &mut self,
            kind: AtlasTextureKind,
            _is_image: bool,
            size: Size<DevicePixels>,
            _bytes: &[u8],
        ) -> Result<AtlasTile> {
            self.insert_calls += 1;
            if std::mem::take(&mut self.fail_next_insert) {
                anyhow::bail!("backend failed");
            }
            Ok(AtlasTile {
                texture_id: AtlasTextureId { index: 0, kind },
                tile_id: TileId(self.insert_calls),
                padding: 0,
                bounds: Bounds {
                    origin: Point::default(),
                    size,
                },
            })
        }

        fn remove(&mut self, tile: AtlasTile) {
            self.removed_tiles.push(tile);
        }

        fn texture_bytes(&self, _texture_id: AtlasTextureId) -> usize {
            0
        }
    }

    fn image_key(image_id: usize) -> AtlasKey {
        AtlasKey::Image(RenderImageParams {
            image_id: crate::ImageId(image_id),
            frame_index: 0,
        })
    }

    fn build_tile() -> Result<Option<(Size<DevicePixels>, Cow<'static, [u8]>)>> {
        Ok(Some((TILE_SIZE, Cow::Borrowed(&[0, 0, 0, 255]))))
    }

    #[test]
    fn only_successful_inserts_are_cached() -> Result<()> {
        let mut state = AtlasState::new(RecordingAtlasBackend::default());
        let key = image_key(1);

        assert_eq!(
            state.get_or_insert_with(key.clone(), &mut || Ok(None))?,
            None
        );
        state
            .get_or_insert_with(key.clone(), &mut || anyhow::bail!("builder failed"))
            .expect_err("builder error should propagate");
        assert!(!state.contains(&key));
        assert_eq!(state.backend.insert_calls, 0);

        state.backend.fail_next_insert = true;
        state
            .get_or_insert_with(key.clone(), &mut build_tile)
            .expect_err("backend error should propagate");
        assert!(!state.contains(&key));
        assert_eq!(state.backend.insert_calls, 1);

        let tile = state
            .get_or_insert_with(key.clone(), &mut build_tile)?
            .context("builder should produce a tile")?;
        assert_eq!(tile.texture_id.kind, key.texture_kind());
        assert_eq!(
            state.get_or_insert_with(key.clone(), &mut || {
                anyhow::bail!("cache hit must not call the builder")
            })?,
            Some(tile)
        );
        assert!(state.contains(&key));
        assert_eq!(state.backend.insert_calls, 2);
        Ok(())
    }

    #[test]
    fn remove_and_clear_invalidate_keys() -> Result<()> {
        let mut state = AtlasState::new(RecordingAtlasBackend::default());
        let key = image_key(1);
        let other_key = image_key(2);
        let tile = state
            .get_or_insert_with(key.clone(), &mut build_tile)?
            .context("builder should produce a tile")?;
        state
            .get_or_insert_with(other_key.clone(), &mut build_tile)?
            .context("builder should produce another tile")?;

        state.remove(&key);
        state.remove(&key);
        assert!(!state.contains(&key));
        assert!(state.contains(&other_key));
        assert_eq!(state.backend.removed_tiles, vec![tile]);

        let mut reset_calls = 0;
        state.clear(|_| reset_calls += 1);
        assert_eq!(reset_calls, 1);
        assert!(!state.contains(&other_key));
        assert_eq!(state.backend.removed_tiles, vec![tile]);
        Ok(())
    }

    #[test]
    fn tile_index_shrinks_only_after_sustained_low_usage() -> Result<()> {
        let atlas = HeadlessAtlas::default();
        let capacity = || atlas.state.borrow().tiles_by_key.capacity();
        let first = atlas.get_or_insert_with(image_key(0), &mut build_tile)?;
        assert!(first.is_some());
        for id in 1..4096 {
            atlas.get_or_insert_with(image_key(id), &mut build_tile)?;
        }
        atlas.trim_tile_index();

        for id in 1..4096 {
            atlas.remove(&image_key(id));
        }
        let retained = capacity();
        for _ in 0..63 {
            atlas.trim_tile_index();
        }
        assert_eq!(capacity(), retained);

        // A refill interrupts the quiet period even if the next eviction is immediate.
        for id in 1..4096 {
            atlas.get_or_insert_with(image_key(id), &mut build_tile)?;
        }
        atlas.trim_tile_index();
        atlas.remove_where(&mut |key| *key != image_key(0));
        let retained = capacity();
        for _ in 0..63 {
            atlas.trim_tile_index();
        }
        assert_eq!(capacity(), retained);
        atlas.trim_tile_index();
        assert!(capacity() < retained / 2);
        assert_eq!(
            atlas.get_or_insert_with(image_key(0), &mut || anyhow::bail!("lost the live tile"))?,
            first
        );
        Ok(())
    }

    #[test]
    fn remove_where_evicts_matching_entries() -> Result<()> {
        let mut state = AtlasState::new(RecordingAtlasBackend::default());
        let key_one = image_key(1);
        let key_two = image_key(2);
        let key_three = image_key(3);
        let tile_one = state
            .get_or_insert_with(key_one.clone(), &mut build_tile)?
            .context("builder should produce a tile")?;
        state
            .get_or_insert_with(key_two.clone(), &mut build_tile)?
            .context("builder should produce a tile")?;
        let tile_three = state
            .get_or_insert_with(key_three.clone(), &mut build_tile)?
            .context("builder should produce a tile")?;

        state.remove_where(|key| match key {
            AtlasKey::Image(params) => params.image_id.0 % 2 == 1,
            _ => false,
        });

        assert!(!state.contains(&key_one));
        assert!(state.contains(&key_two));
        assert!(!state.contains(&key_three));
        assert_eq!(state.backend.removed_tiles.len(), 2);
        assert!(state.backend.removed_tiles.contains(&tile_one));
        assert!(state.backend.removed_tiles.contains(&tile_three));
        Ok(())
    }

    #[test]
    fn glyph_invalidation_flag_tracks_clears_and_glyph_removals_only() -> Result<()> {
        let mut state = AtlasState::new(RecordingAtlasBackend::default());
        let invalidated = state.glyphs_invalidated_flag();
        let image = image_key(1);
        let glyph = AtlasKey::Glyph(RenderGlyphParams {
            font_id: FontId(1),
            glyph_id: GlyphId(42),
            font_size: px(14.),
            subpixel_variant: Point::default(),
            scale_factor: 2.0,
            is_emoji: false,
            subpixel_rendering: false,
            dilation: 0,
        });

        state.get_or_insert_with(image.clone(), &mut build_tile)?;
        state.get_or_insert_with(glyph.clone(), &mut build_tile)?;
        assert!(!invalidated.take());

        state.remove(&image);
        assert!(!invalidated.take());

        state.remove(&glyph);
        assert!(invalidated.take());
        assert!(!invalidated.take());

        state.get_or_insert_with(image.clone(), &mut build_tile)?;
        state.get_or_insert_with(glyph.clone(), &mut build_tile)?;
        state.remove_where(|key| matches!(key, AtlasKey::Image(_)));
        assert!(!invalidated.take());

        state.remove_where(|key| matches!(key, AtlasKey::Glyph(_)));
        assert!(invalidated.take());
        assert!(!invalidated.take());

        state.clear(|_| {});
        assert!(invalidated.take());
        assert!(!invalidated.take());
        Ok(())
    }

    #[test]
    fn shared_atlas_delegates_hooks_availability_and_sharing() -> Result<()> {
        #[derive(Default)]
        struct HookBackend {
            max_dim: i32,
            available: bool,
            allow_share: bool,
            share_returns_tile: bool,
            share_calls: usize,
            trim_calls: usize,
            release_calls: usize,
            next_id: u32,
            bytes: FxHashMap<AtlasTextureId, usize>,
        }

        impl AtlasBackend for HookBackend {
            fn max_texture_dimension(&self) -> DevicePixels {
                DevicePixels(self.max_dim)
            }

            fn is_available(&self) -> bool {
                self.available
            }

            fn insert(
                &mut self,
                kind: AtlasTextureKind,
                _is_image: bool,
                size: Size<DevicePixels>,
                bytes: &[u8],
            ) -> Result<AtlasTile> {
                self.next_id += 1;
                let texture_id = AtlasTextureId {
                    index: self.next_id,
                    kind,
                };
                self.bytes.insert(texture_id, bytes.len());
                Ok(AtlasTile {
                    texture_id,
                    tile_id: TileId(self.next_id),
                    padding: 0,
                    bounds: Bounds {
                        origin: Point::default(),
                        size,
                    },
                })
            }

            fn can_share_image(&self, pixels: &[u8]) -> bool {
                self.allow_share && pixels.len() >= 16
            }

            fn share_image(
                &mut self,
                size: Size<DevicePixels>,
                pixels: &Arc<Vec<u8>>,
                _is_premultiplied: bool,
            ) -> Result<Option<AtlasTile>> {
                self.share_calls += 1;
                if !self.share_returns_tile {
                    return Ok(None);
                }
                Ok(Some(self.insert(
                    AtlasTextureKind::Polychrome,
                    true,
                    size,
                    pixels,
                )?))
            }

            fn remove(&mut self, tile: AtlasTile) {
                self.bytes.remove(&tile.texture_id);
            }

            fn texture_bytes(&self, texture_id: AtlasTextureId) -> usize {
                self.bytes.get(&texture_id).copied().unwrap_or(0)
            }

            fn trim(&mut self) {
                self.trim_calls += 1;
            }

            fn release_spare_textures(&mut self) {
                self.release_calls += 1;
            }
        }

        struct CustomRemoveAtlas {
            state: SharedAtlas<HookBackend>,
            remove_hooks: Cell<usize>,
            remove_where_hooks: Cell<usize>,
        }

        crate::delegate_platform_atlas!(
            CustomRemoveAtlas,
            state,
            remove: |this, key| {
                this.remove_hooks.set(this.remove_hooks.get() + 1);
                this.state.borrow_mut().remove(key);
            },
            remove_where: |this, predicate| {
                this.remove_where_hooks.set(this.remove_where_hooks.get() + 1);
                this.state.borrow_mut().remove_where(predicate);
            },
        );

        let atlas = CustomRemoveAtlas {
            state: SharedAtlas::new(HookBackend {
                max_dim: 4096,
                available: false,
                allow_share: true,
                share_returns_tile: true,
                ..Default::default()
            }),
            remove_hooks: Cell::new(0),
            remove_where_hooks: Cell::new(0),
        };
        assert_eq!(atlas.max_texture_dimension(), DevicePixels(4096));

        let params = RenderImageParams {
            image_id: crate::ImageId(7),
            frame_index: 0,
        };
        let svg_params = RenderSvgParams {
            path: "icon.svg".into(),
            size: TILE_SIZE,
        };
        let large_pixels = Arc::new(vec![0xff; 16]);
        let small_pixels = Arc::new(vec![0xff; 4]);

        // Unavailable backends short-circuit inserts, SVGs, and shared images without calling builders.
        assert_eq!(
            atlas.get_or_insert_with(params.into(), &mut || anyhow::bail!("must not run"))?,
            None
        );
        assert!(
            atlas
                .get_or_insert_svg_with(svg_params.clone(), &mut || anyhow::bail!("must not run"))?
                .is_none()
        );
        assert_eq!(
            atlas.share_image(params, TILE_SIZE, &large_pixels, true)?,
            None
        );
        assert_eq!(atlas.state.borrow().backend.share_calls, 0);

        atlas.state.borrow_mut().backend.available = true;

        // `can_share_image` filters before hitting the backend; `Ok(None)` does not cache.
        assert_eq!(
            atlas.share_image(params, TILE_SIZE, &small_pixels, true)?,
            None
        );
        assert_eq!(atlas.state.borrow().backend.share_calls, 0);
        atlas.state.borrow_mut().backend.share_returns_tile = false;
        assert_eq!(
            atlas.share_image(params, TILE_SIZE, &large_pixels, true)?,
            None
        );
        assert_eq!(atlas.state.borrow().backend.share_calls, 1);

        // Successful share caches the tile and serves repeat requests without calling backend again.
        atlas.state.borrow_mut().backend.share_returns_tile = true;
        let shared = atlas
            .share_image(params, TILE_SIZE, &large_pixels, true)?
            .context("shared image tile")?;
        assert_eq!(atlas.texture_bytes(shared.texture_id), 16);
        assert_eq!(
            atlas.share_image(params, TILE_SIZE, &large_pixels, true)?,
            Some(shared)
        );
        assert_eq!(atlas.state.borrow().backend.share_calls, 2);

        let svg = atlas
            .get_or_insert_svg_with(svg_params.clone(), &mut || {
                Ok(Some(crate::SvgAlphaMask {
                    size: TILE_SIZE,
                    bytes: vec![255],
                    intrinsic_size: size(12.0, 8.0),
                }))
            })?
            .context("svg entry")?;
        assert_eq!(svg.svg_size, Some(size(12.0, 8.0)));
        let svg_hit = atlas
            .get_or_insert_svg_with(svg_params, &mut || anyhow::bail!("svg hit must not build"))?
            .context("cached svg entry")?;
        assert_eq!(svg_hit.tile, svg.tile);
        assert_eq!(svg_hit.svg_size, svg.svg_size);

        // `can_share_image` filters before hitting the cache even when the key is already resident.
        let cached_small_params = RenderImageParams {
            image_id: crate::ImageId(8),
            frame_index: 0,
        };
        atlas.get_or_insert_with(cached_small_params.into(), &mut build_tile)?;
        assert_eq!(
            atlas.share_image(cached_small_params, TILE_SIZE, &small_pixels, true)?,
            None
        );

        let glyph = AtlasKey::Glyph(RenderGlyphParams {
            font_id: FontId(1),
            glyph_id: GlyphId(9),
            font_size: px(12.),
            subpixel_variant: Point::default(),
            scale_factor: 1.0,
            is_emoji: false,
            subpixel_rendering: false,
            dilation: 0,
        });
        atlas.get_or_insert_with(glyph.clone(), &mut build_tile)?;
        assert!(!atlas.take_glyphs_invalidated());

        atlas.trim_tile_index();
        atlas.release_spare_textures();
        assert_eq!(atlas.state.borrow().backend.trim_calls, 1);
        assert_eq!(atlas.state.borrow().backend.release_calls, 1);

        atlas.remove(&params.into());
        assert_eq!(atlas.remove_hooks.get(), 1);
        assert_eq!(atlas.texture_bytes(shared.texture_id), 0);
        assert!(!atlas.take_glyphs_invalidated());

        atlas.remove_where(&mut |key| *key == glyph);
        assert_eq!(atlas.remove_where_hooks.get(), 1);
        assert!(atlas.take_glyphs_invalidated());
        assert!(!atlas.take_glyphs_invalidated());
        Ok(())
    }
}

#[cfg(test)]
mod mapped_keystroke_tests;

#[cfg(test)]
mod frame_signal_tests {
    use super::*;

    #[cfg(feature = "profiler")]
    #[test]
    fn coalesced_signals_retain_the_earliest_until_drained() {
        for (first_source, later_source) in [
            (
                FrameRequestSource::NativeCallback,
                FrameRequestSource::LocalSchedule,
            ),
            (
                FrameRequestSource::LocalSchedule,
                FrameRequestSource::NativeCallback,
            ),
        ] {
            let signal = PlatformFrameSignal::new();
            let first =
                PlatformFrameSignal::capture(Instant::now).expect("profiling captures requests");
            assert_eq!(signal.take(), None);
            signal.record(first + Duration::from_millis(16), later_source);
            signal.record(first, first_source);
            signal.record(first + Duration::from_millis(32), later_source);
            assert_eq!(signal.take(), Some((first, first_source)));
            assert_eq!(signal.take(), None);
            let earlier = signal.origin - Duration::from_millis(1);
            signal.record(first, later_source);
            signal.record(earlier, first_source);
            assert_eq!(signal.take(), Some((earlier, first_source)));
            let next = first + Duration::from_millis(48);
            signal.record(next, later_source);
            assert_eq!(signal.take(), Some((next, later_source)));
        }
    }

    #[cfg(not(feature = "profiler"))]
    #[test]
    fn disabled_profiling_does_not_capture_or_store_timestamps() {
        let captured = PlatformFrameSignal::capture(|| {
            panic!("profiler-disabled builds must not evaluate the capture closure");
        });
        assert_eq!(captured, None);
        let signal = PlatformFrameSignal::new();
        signal.record(Instant::now(), FrameRequestSource::LocalSchedule);
        assert_eq!(signal.take(), None);
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "freebsd")))]
mod tests {
    use super::*;
    use gpui_util::collections::FxHashSet;

    #[test]
    fn a_keyboard_covers_the_window_only_from_its_bottom_edge() {
        let area = |left: f32, top: f32, right: f32, bottom: f32| {
            Bounds::from_corners(point(px(left), px(top)), point(px(right), px(bottom)))
        };
        let window = area(100., 100., 500., 700.);
        for (keyboard, gap, covered) in [
            (area(0., 450., 800., 700.), 0.5, 250.),
            (area(200., 450., 300., 900.), 0.5, 250.),
            (area(0., 450., 800., 676.), 0.5, 0.),
            (area(0., 450., 800., 676.), 48., 250.),
            (area(0., 200., 800., 450.), 48., 0.),
            (area(0., 0., 800., 900.), 48., 600.),
            (area(0., 700., 800., 900.), 48., 0.),
            (area(500., 450., 800., 700.), 48., 0.),
            (area(0., 450., 100., 700.), 48., 0.),
        ] {
            let height = WindowInsets::keyboard_height(window, keyboard, px(gap));
            assert_eq!(height, px(covered), "{keyboard:?} with a gap of {gap}");
        }
    }

    #[test]
    fn test_refresh_interval_from_hz() {
        assert_eq!(
            refresh_interval_from_hz(50.0),
            Some(Duration::from_millis(20))
        );
        assert_eq!(
            refresh_interval_from_hz(120.0),
            Some(Duration::from_secs(1) / 120)
        );
        for unknown in [0.0, -60.0, f64::NAN, f64::INFINITY] {
            assert_eq!(refresh_interval_from_hz(unknown), None);
        }
    }

    #[test]
    fn test_window_button_layout_parse_standard() {
        let layout = WindowButtonLayout::parse("close,minimize:maximize").unwrap();
        assert_eq!(
            layout.left,
            [
                Some(WindowButton::Close),
                Some(WindowButton::Minimize),
                None
            ]
        );
        assert_eq!(layout.right, [Some(WindowButton::Maximize), None, None]);
    }

    #[test]
    fn test_window_button_layout_parse_right_only() {
        let layout = WindowButtonLayout::parse("minimize,maximize,close").unwrap();
        assert_eq!(layout.left, [None, None, None]);
        assert_eq!(
            layout.right,
            [
                Some(WindowButton::Minimize),
                Some(WindowButton::Maximize),
                Some(WindowButton::Close)
            ]
        );
    }

    #[test]
    fn test_window_button_layout_parse_left_only() {
        let layout = WindowButtonLayout::parse("close,minimize,maximize:").unwrap();
        assert_eq!(
            layout.left,
            [
                Some(WindowButton::Close),
                Some(WindowButton::Minimize),
                Some(WindowButton::Maximize)
            ]
        );
        assert_eq!(layout.right, [None, None, None]);
    }

    #[test]
    fn test_window_button_layout_parse_with_whitespace() {
        let layout = WindowButtonLayout::parse(" close , minimize : maximize ").unwrap();
        assert_eq!(
            layout.left,
            [
                Some(WindowButton::Close),
                Some(WindowButton::Minimize),
                None
            ]
        );
        assert_eq!(layout.right, [Some(WindowButton::Maximize), None, None]);
    }

    #[test]
    fn test_window_button_layout_parse_empty() {
        let layout = WindowButtonLayout::parse("").unwrap();
        assert_eq!(layout.left, [None, None, None]);
        assert_eq!(layout.right, [None, None, None]);
    }

    #[test]
    fn test_window_button_layout_parse_intentionally_empty() {
        let layout = WindowButtonLayout::parse(":").unwrap();
        assert_eq!(layout.left, [None, None, None]);
        assert_eq!(layout.right, [None, None, None]);
    }

    #[test]
    fn test_window_button_layout_parse_invalid_buttons() {
        let layout = WindowButtonLayout::parse("close,invalid,minimize:maximize,foo").unwrap();
        assert_eq!(
            layout.left,
            [
                Some(WindowButton::Close),
                Some(WindowButton::Minimize),
                None
            ]
        );
        assert_eq!(layout.right, [Some(WindowButton::Maximize), None, None]);
    }

    #[test]
    fn test_window_button_layout_parse_deduplicates_same_side_buttons() {
        let layout = WindowButtonLayout::parse("close,close,minimize").unwrap();
        assert_eq!(
            layout.right,
            [
                Some(WindowButton::Close),
                Some(WindowButton::Minimize),
                None
            ]
        );
        assert_eq!(layout.format(), ":close,minimize");
    }

    #[test]
    fn test_window_button_layout_parse_deduplicates_buttons_across_sides() {
        let layout = WindowButtonLayout::parse("close:maximize,close,minimize").unwrap();
        assert_eq!(layout.left, [Some(WindowButton::Close), None, None]);
        assert_eq!(
            layout.right,
            [
                Some(WindowButton::Maximize),
                Some(WindowButton::Minimize),
                None
            ]
        );

        let button_ids: Vec<_> = layout
            .left
            .iter()
            .chain(layout.right.iter())
            .flatten()
            .map(WindowButton::id)
            .collect();
        let unique_button_ids = button_ids.iter().copied().collect::<FxHashSet<_>>();
        assert_eq!(unique_button_ids.len(), button_ids.len());
        assert_eq!(layout.format(), "close:maximize,minimize");
    }

    #[test]
    fn test_window_button_layout_parse_gnome_style() {
        let layout = WindowButtonLayout::parse("close").unwrap();
        assert_eq!(layout.left, [None, None, None]);
        assert_eq!(layout.right, [Some(WindowButton::Close), None, None]);
    }

    #[test]
    fn test_window_button_layout_parse_elementary_style() {
        let layout = WindowButtonLayout::parse("close:maximize").unwrap();
        assert_eq!(layout.left, [Some(WindowButton::Close), None, None]);
        assert_eq!(layout.right, [Some(WindowButton::Maximize), None, None]);
    }

    #[test]
    fn test_window_button_layout_round_trip() {
        let cases = [
            "close:minimize,maximize",
            "minimize,maximize,close:",
            ":close",
            "close:",
            "close:maximize",
            ":",
        ];

        for case in cases {
            let layout = WindowButtonLayout::parse(case).unwrap();
            assert_eq!(layout.format(), case, "Round-trip failed for: {}", case);
        }
    }

    #[test]
    fn test_window_button_layout_linux_default() {
        let layout = WindowButtonLayout::linux_default();
        assert_eq!(layout.left, [None, None, None]);
        assert_eq!(
            layout.right,
            [
                Some(WindowButton::Minimize),
                Some(WindowButton::Maximize),
                Some(WindowButton::Close)
            ]
        );

        let round_tripped = WindowButtonLayout::parse(&layout.format()).unwrap();
        assert_eq!(round_tripped, layout);
    }

    #[test]
    fn test_window_button_layout_parse_all_invalid() {
        assert!(WindowButtonLayout::parse("asdfghjkl").is_err());
    }

    #[test]
    fn test_window_button_layout_parse_only_undrawn_gnome_buttons() {
        for case in ["appmenu:", "menu:spacer", "icon:appmenu"] {
            let layout = WindowButtonLayout::parse(case).unwrap();
            assert_eq!(layout.left, [None, None, None], "{case}");
            assert_eq!(layout.right, [None, None, None], "{case}");
        }
    }

    #[test]
    fn test_window_button_layout_parse_undrawn_left_with_drawn_right() {
        let layout = WindowButtonLayout::parse("appmenu:close").unwrap();
        assert_eq!(layout.left, [None, None, None]);
        assert_eq!(layout.right, [Some(WindowButton::Close), None, None]);
    }

    #[test]
    fn atlas_texture_storage_and_list_manage_slots_lifo_per_kind() {
        use AtlasTextureKind::{Monochrome, Polychrome, Subpixel};
        let mut storage = AtlasTextureStorage::default();
        assert!(!storage.has_live_textures() && storage.free_slot_count() == 0);
        for (tag, kind) in [("m", Monochrome), ("p", Polychrome), ("s", Subpixel)] {
            let id = AtlasTextureId { index: 0, kind };
            assert_eq!(storage[kind].next_index(), 0);
            assert_eq!(storage.get(id), None);
            assert_eq!(storage.remove_slot(id), None);
            assert_eq!(*storage[kind].insert_at_next_index(tag), tag);
            assert!(storage.has_live_textures() && storage.get(id) == Some(&tag));
            *storage.get_mut(id).unwrap() = "mut";
            assert_eq!(storage.remove_slot(id), Some("mut"));
            assert_eq!(storage.remove_slot(id), None);
            assert!(!storage.has_live_textures());
        }
        assert_eq!(storage.free_slot_count(), 3);
        let list = &mut storage[Polychrome];
        for (ix, v) in [(0, "a"), (1, "b"), (2, "c")] {
            assert_eq!(list.next_index(), ix);
            assert_eq!(*list.insert_at_next_index(v), v);
        }
        assert_eq!(list.remove_slot(0), Some("a"));
        assert_eq!(list.remove_slot(99), None);
        assert_eq!(list.remove_slot(2), Some("c"));
        for (ix, v) in [(2, "c2"), (0, "a2"), (3, "d")] {
            assert_eq!(list.next_index(), ix);
            assert_eq!(*list.insert_at_next_index(v), v);
        }
        assert_eq!(
            list.textures,
            [Some("a2"), Some("b"), Some("c2"), Some("d")]
        );
        assert_eq!(
            list.iter().copied().collect::<Vec<_>>(),
            ["a2", "b", "c2", "d"]
        );
        assert!(list.free_list.is_empty());

        let page_size = crate::size(DevicePixels(64), DevicePixels(64));
        let first_page = storage.new_page(Polychrome, page_size, false, true, true);
        assert_eq!(
            first_page.id,
            AtlasTextureId {
                index: 4,
                kind: Polychrome
            }
        );
        assert_eq!(first_page.generation, 0);
        storage.clear();
        assert!(!storage.has_live_textures());
        assert_eq!(storage.free_slot_count(), 0);
        let after_clear = storage.new_page(Polychrome, page_size, false, true, false);
        assert_eq!(
            after_clear.id,
            AtlasTextureId {
                index: 0,
                kind: Polychrome
            }
        );
        assert_eq!(after_clear.generation, 1);
    }

    #[test]
    fn input_region_distinguishes_unrestricted_empty_and_rect_sets() {
        let all = InputRegion::from_bounds(None);
        assert!(!all.is_restricted());
        assert!(!all.is_empty());
        assert!(all.contains(point(px(0.), px(0.))));
        assert!(all.contains_device_point(point(DevicePixels(0), DevicePixels(0)), 1.5));
        assert_eq!(all.scaled_bounds(1.0), None);

        let empty = InputRegion::from_bounds(Some(&[]));
        assert!(empty.is_restricted());
        assert!(empty.is_empty());
        assert!(!empty.contains(point(px(0.), px(0.))));
        assert!(!empty.contains_device_point(point(DevicePixels(0), DevicePixels(0)), 1.0));
        assert_eq!(empty.scaled_bounds(1.0), Some(vec![]));

        let only_degenerate = InputRegion::from_bounds(Some(&[
            Bounds::new(point(px(10.), px(10.)), size(px(0.), px(20.))),
            Bounds::new(point(px(10.), px(10.)), size(px(20.), px(-5.))),
        ]));
        assert!(only_degenerate.is_restricted());
        assert!(only_degenerate.is_empty());
        assert_eq!(only_degenerate.scaled_bounds(1.5), Some(vec![]));

        let rect = Bounds::new(point(px(10.), px(20.)), size(px(30.), px(40.)));
        let restricted = InputRegion::from_bounds(Some(&[rect]));
        assert!(restricted.is_restricted());
        assert!(!restricted.is_empty());
        assert!(restricted.contains(point(px(10.), px(20.))));
        assert!(restricted.contains(point(px(39.5), px(59.5))));
        assert!(!restricted.contains(point(px(40.), px(20.))));
        assert!(!restricted.contains(point(px(10.), px(60.))));
        assert!(restricted.contains_device_point(point(DevicePixels(15), DevicePixels(30)), 1.5));
        assert!(!restricted.contains_device_point(point(DevicePixels(14), DevicePixels(30)), 1.5));
        assert!(restricted.contains_device_point(point(DevicePixels(59), DevicePixels(89)), 1.5));
        assert!(!restricted.contains_device_point(point(DevicePixels(60), DevicePixels(30)), 1.5));
    }

    #[test]
    fn adjacent_input_rectangles_share_their_device_edges() {
        for scale in [1., 1.25, 1.5, 2.] {
            for start in [0.5, 1., 2., -6.] {
                let rect = |x, y| {
                    InputRegion::rounded_bounds(
                        Bounds::new(point(px(x), px(y)), size(px(5.5), px(5.5))),
                        scale,
                    )
                };
                let left = rect(start, start);
                let right = rect(start + 5.5, start);
                let below = rect(start, start + 5.5);
                assert_eq!(
                    left.right(),
                    right.left(),
                    "horizontal gap at scale {scale}"
                );
                assert_eq!(left.bottom(), below.top(), "vertical gap at scale {scale}");
            }
        }
    }

    #[test]
    fn empty_input_rectangles_stay_empty_at_fractional_scales() {
        for scale in [1.25, 1.5] {
            for (width, height) in [(0., 8.), (8., 0.), (-1., 8.), (8., -1.)] {
                let rect = Bounds::new(point(px(-1.), px(5.)), size(px(width), px(height)));
                assert!(InputRegion::rounded_bounds(rect, scale).is_empty());
            }
        }
    }
}

#[cfg(test)]
mod system_notification_tests {
    use super::*;

    #[gpui::test]
    fn system_notification_responses_queue_restore_replace_and_drain(
        cx: &mut crate::TestAppContext,
    ) {
        let resp = |tag: &'static str, action: Option<&'static str>| SystemNotificationResponse {
            tag: tag.into(),
            action_id: action.map(Into::into),
        };
        let state = Rc::new(RefCell::new(SystemNotificationResponses::default()));
        let sender = state.borrow().sender();
        for tag in ["first", "second"] {
            sender.unbounded_send(resp(tag, None)).unwrap();
        }

        let seen = Rc::new(RefCell::new(Vec::new()));
        let executor = cx.foreground_executor().clone();
        let cb1 = {
            let (state, seen, executor) = (state.clone(), seen.clone(), executor.clone());
            move |response: SystemNotificationResponse| {
                seen.borrow_mut().push(("cb1", response.tag.clone()));
                if response.tag == "second" {
                    let seen = seen.clone();
                    let mut state = state.borrow_mut();
                    state.set_callback(Box::new(move |r| seen.borrow_mut().push(("cb2", r.tag))));
                    state.start(&executor);
                }
            }
        };
        state.borrow_mut().set_callback(Box::new(cb1));
        state.borrow_mut().start(&executor);
        cx.run_until_parked();
        sender.unbounded_send(resp("third", None)).unwrap();
        cx.run_until_parked();
        assert_eq!(
            *seen.borrow(),
            [
                ("cb1", "first".into()),
                ("cb1", "second".into()),
                ("cb2", "third".into()),
            ]
        );

        let mut silent = SystemNotificationResponses::default();
        let silent_tx = silent.sender();
        silent.start(&executor);
        silent_tx.unbounded_send(resp("dropped", None)).unwrap();
        cx.run_until_parked();
        let later = Rc::new(RefCell::new(Vec::new()));
        let out = later.clone();
        silent.set_callback(Box::new(move |r| out.borrow_mut().push(r.tag)));
        silent_tx.unbounded_send(resp("after", None)).unwrap();
        cx.run_until_parked();
        assert_eq!(*later.borrow(), ["after"]);

        let mut hooked =
            SystemNotificationResponses::<(SystemNotificationResponse, Option<&str>)>::default();
        let hook_tx = hooked.sender();
        hook_tx
            .unbounded_send((resp("chat", Some("reply")), Some("tok1")))
            .unwrap();
        hook_tx.unbounded_send((resp("chat", None), None)).unwrap();
        let token = Rc::new(Cell::new(None));
        let got = Rc::new(RefCell::new(Vec::new()));
        let (tok_cb, got_cb, tok_hook) = (token.clone(), got.clone(), token.clone());
        hooked.set_callback(Box::new(move |r| {
            got_cb
                .borrow_mut()
                .push((r.tag, r.action_id, tok_cb.take()))
        }));
        hooked.start_with(&executor, move |(r, tok)| {
            tok_hook.set(tok);
            r
        });
        cx.run_until_parked();
        assert_eq!(
            *got.borrow(),
            [
                ("chat".into(), Some("reply".into()), Some("tok1")),
                ("chat".into(), None, None),
            ]
        );

        let mut direct = SystemNotificationResponses::default();
        direct.sender().unbounded_send(resp("raw", None)).unwrap();
        let mut rx = direct.take_receiver().expect("receiver");
        assert!(direct.take_receiver().is_none());
        assert_eq!(rx.try_recv().unwrap(), resp("raw", None));
    }
}

#[cfg(test)]
mod url_scheme_tests {
    use super::validate_url_scheme;

    #[test]
    fn test_validate_url_scheme() {
        for valid in ["a", "tg", "TG", "gpui-test", "coap+ws", "custom.scheme-1+2"] {
            assert!(validate_url_scheme(valid).is_ok(), "{valid:?}");
        }
        for invalid in [
            "", ".txt", "1st", "a b", "a/b", r"a\b", "myapp:", "a\0b", "a\nb", "мой",
        ] {
            let err = validate_url_scheme(invalid).unwrap_err();
            assert_eq!(
                err.to_string(),
                format!("{invalid:?} is not a valid URL scheme")
            );
        }
    }
}
